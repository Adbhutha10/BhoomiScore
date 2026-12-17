"""Synthetic farmer alternative-data generator & ML training pipeline.

Trains:
1. Calibrated LightGBM classifier (primary credit default risk model + TreeSHAP)
2. Logistic Regression baseline (for benchmark comparison)
3. Isolation Forest anomaly detector (for turnover / application fraud screening)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.features import (
    FEATURE_COLUMNS,
    build_feature_dataframe,
    compute_expected_benchmark_turnover,
)
from app.schemas import CROP_MULTIPLIERS, IRRIGATION_MULTIPLIERS, REGIONAL_BENCHMARKS


def generate_synthetic_farmer_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic thin-file farmer records with latent default risk & anomalies."""
    rng = np.random.default_rng(seed)
    regions = list(REGIONAL_BENCHMARKS.keys())
    crops = list(CROP_MULTIPLIERS.keys())
    irrigations = list(IRRIGATION_MULTIPLIERS.keys())

    raw_rows: list[dict[str, Any]] = []
    targets: list[int] = []

    for _ in range(n_samples):
        region = str(rng.choice(regions))
        crop = str(rng.choice(crops))
        irrigation = str(rng.choice(irrigations, p=[0.30, 0.15, 0.25, 0.30]))

        gov_verified = bool(rng.random() < 0.88)
        dbt_installments = int(np.clip(rng.poisson(5.2 if gov_verified else 1.5), 0, 12))
        has_insurance = bool(rng.random() < 0.58)

        land_acres = float(np.round(np.clip(rng.lognormal(mean=1.1, sigma=0.65), 0.5, 25.0), 2))
        crops_per_year = int(rng.choice([1, 2, 3], p=[0.32, 0.53, 0.15]))

        expected_turn = compute_expected_benchmark_turnover(
            region, crop, irrigation, land_acres, crops_per_year
        )
        # Normal variation around regional benchmark
        productivity_noise = rng.normal(1.0, 0.24)
        turnover = float(np.round(np.clip(expected_turn * productivity_noise, 18000.0, 4500000.0), -2))

        livestock_asset = float(np.round(np.clip(rng.gamma(2.0, 32000.0), 0.0, 600000.0), -2))
        mandi_receipts = int(np.clip(rng.poisson(6.0 if turnover > 150000 else 3.0), 0, 40))
        upi_txns = int(np.clip(rng.poisson(16.0), 0, 120))
        util_ontime = float(np.round(np.clip(rng.beta(5.5, 1.8), 0.15, 1.0), 2))
        shg_score = float(np.round(np.clip(rng.beta(5.0, 1.9), 0.10, 1.0), 2))

        informal_debt = float(
            np.round(np.clip(turnover * rng.uniform(0.02, 0.55) * (1.25 - 0.5 * shg_score), 0.0, 1200000.0), -2)
        )
        requested_loan = float(
            np.round(np.clip(turnover * rng.uniform(0.18, 0.95), 15000.0, 1500000.0), -2)
        )

        # True latent probability of default with realistic nonlinear agri-credit interactions
        reg_meta = REGIONAL_BENCHMARKS[region]
        debt_ratio = informal_debt / max(turnover, 10000.0)
        loan_ratio = requested_loan / max(turnover, 10000.0)
        climate_penalty = float(reg_meta["climate_risk_index"]) * (1.55 if irrigation == "Rain-fed" else 0.55)
        if has_insurance:
            climate_penalty *= 0.45

        # Nonlinear compounding risk: unverified ID + zero mandi trail + high loan request
        opacity_risk = 1.4 if (not gov_verified and mandi_receipts <= 2) else 0.0
        climate_shock_interaction = 1.8 if (irrigation == "Rain-fed" and not has_insurance and reg_meta["climate_risk_index"] > 0.45) else 0.0
        leverage_spike = 2.6 * (max(debt_ratio - 0.25, 0.0) ** 1.2) + 2.2 * (max(loan_ratio - 0.50, 0.0) ** 1.2)

        logit = (
            -0.55
            - 1.05 * (1.0 if gov_verified else 0.0)
            - 0.16 * min(dbt_installments, 8)
            - 0.65 * (1.0 if has_insurance else 0.0)
            - 2.85 * (shg_score - 0.65)
            - 1.95 * (util_ontime - 0.70)
            - 0.08 * min(mandi_receipts, 15)
            - 0.02 * min(upi_txns, 40)
            + leverage_spike
            + 1.95 * climate_penalty
            + opacity_risk
            + climate_shock_interaction
            - 0.55 * min(livestock_asset / max(requested_loan, 10000.0), 1.5)
        )
        prob_default = 1.0 / (1.0 + np.exp(-logit))
        defaulted = int(rng.random() < prob_default)

        raw_rows.append(
            {
                "region": region,
                "primary_crop": crop,
                "irrigation_type": irrigation,
                "gov_id_verified": gov_verified,
                "dbt_installments_received": dbt_installments,
                "has_crop_insurance": has_insurance,
                "land_acres": land_acres,
                "crops_per_year": crops_per_year,
                "annual_farming_turnover_inr": turnover,
                "livestock_asset_value_inr": livestock_asset,
                "mandi_digital_receipts_count": mandi_receipts,
                "upi_monthly_txns": upi_txns,
                "utility_bill_ontime_ratio": util_ontime,
                "shg_coop_repayment_score": shg_score,
                "existing_informal_debt_inr": informal_debt,
                "requested_loan_inr": requested_loan,
            }
        )
        targets.append(defaulted)

    df = build_feature_dataframe(raw_rows)
    df["default_flag"] = targets
    return df


def train_and_save_artifacts(model_dir: str | Path = "artifacts", n_samples: int = 5000) -> dict[str, Any]:
    """Train credit scoring + anomaly models and persist artifacts + evaluation metrics."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_farmer_dataset(n_samples=n_samples, seed=42)
    X = df[FEATURE_COLUMNS]
    y = df["default_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 1. Baseline Logistic Regression
    baseline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    baseline.fit(X_train, y_train)
    baseline_probs = baseline.predict_proba(X_test)[:, 1]

    # 2. Primary LightGBM model (kept raw for exact TreeSHAP via pred_contrib=True)
    lgbm_raw = lgb.LGBMClassifier(
        n_estimators=160,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=40,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1,
    )
    lgbm_raw.fit(X_train, y_train)

    # Calibrated wrapper on top of the fitted LightGBM for well-calibrated PD
    calibrated_lgbm = CalibratedClassifierCV(lgbm_raw, method="sigmoid", cv=3)
    calibrated_lgbm.fit(X_train, y_train)

    lgbm_probs = calibrated_lgbm.predict_proba(X_test)[:, 1]

    # 3. IsolationForest trained on clean non-anomalous feature distributions
    iso_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "iso",
                IsolationForest(
                    n_estimators=150,
                    contamination=0.04,
                    random_state=42,
                ),
            ),
        ]
    )
    iso_pipeline.fit(X_train)

    metrics = {
        "n_samples": int(n_samples),
        "default_rate": float(round(y.mean(), 4)),
        "baseline_logistic_roc_auc": float(round(roc_auc_score(y_test, baseline_probs), 4)),
        "lightgbm_roc_auc": float(round(roc_auc_score(y_test, lgbm_probs), 4)),
        "lightgbm_pr_auc": float(round(average_precision_score(y_test, lgbm_probs), 4)),
        "lightgbm_brier_score": float(round(brier_score_loss(y_test, lgbm_probs), 4)),
        "feature_count": len(FEATURE_COLUMNS),
    }

    joblib.dump(lgbm_raw, out_dir / "lgbm_raw.joblib")
    joblib.dump(calibrated_lgbm, out_dir / "lgbm_calibrated.joblib")
    joblib.dump(iso_pipeline, out_dir / "isolation_forest.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    results = train_and_save_artifacts()
    print("Trained BhoomiScore models:", json.dumps(results, indent=2))
