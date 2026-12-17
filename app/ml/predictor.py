"""ML inference service: Credit scoring, TreeSHAP attribution, and Fraud/Anomaly checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.ml.features import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    build_feature_dataframe,
    build_feature_row,
)
from app.ml.train import train_and_save_artifacts
from app.schemas import FarmerApplicationInput, FraudCheckResult, ShapDriver


class CreditRiskPredictor:
    """Loads calibrated LightGBM, raw LightGBM (TreeSHAP), and IsolationForest models."""

    def __init__(self, model_dir: str | Path = "artifacts") -> None:
        self.model_dir = Path(model_dir)
        self._ensure_models_exist()
        self.lgbm_raw = joblib.load(self.model_dir / "lgbm_raw.joblib")
        self.lgbm_calibrated = joblib.load(self.model_dir / "lgbm_calibrated.joblib")
        self.iso_pipeline = joblib.load(self.model_dir / "isolation_forest.joblib")
        metrics_path = self.model_dir / "metrics.json"
        self.metrics: dict[str, Any] = (
            json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        )

    def _ensure_models_exist(self) -> None:
        required = [
            self.model_dir / "lgbm_raw.joblib",
            self.model_dir / "lgbm_calibrated.joblib",
            self.model_dir / "isolation_forest.joblib",
        ]
        if not all(p.exists() for p in required):
            train_and_save_artifacts(self.model_dir)

    def predict_credit_risk(self, payload: FarmerApplicationInput) -> dict[str, Any]:
        """Compute PD, 300-900 credit score, risk tier, credit limit, and top TreeSHAP drivers."""
        df = build_feature_dataframe([payload])
        feat_row = build_feature_row(payload)

        pd_prob = float(np.clip(self.lgbm_calibrated.predict_proba(df)[0, 1], 0.01, 0.99))

        # Map probability of default to familiar 300-900 Indian credit score scale
        # PD=0.03 -> ~860, PD=0.25 -> ~680, PD=0.60 -> ~460
        credit_score = int(np.clip(round(900 - 600 * (pd_prob ** 0.72)), 300, 900))

        if credit_score >= 740:
            risk_tier = "Low Risk"
        elif credit_score >= 650:
            risk_tier = "Moderate Risk"
        elif credit_score >= 560:
            risk_tier = "Elevated Risk"
        else:
            risk_tier = "High Risk"

        # Exact TreeSHAP log-odds contributions from LightGBM (positive log-odds => higher default risk)
        contribs = self.lgbm_raw.predict_proba(df, pred_contrib=True)
        # Last column is bias term
        shap_vals = np.asarray(contribs[0][:-1], dtype=float)

        drivers: list[ShapDriver] = []
        ranked_idx = np.argsort(np.abs(shap_vals))[::-1][:6]
        for idx in ranked_idx:
            fname = FEATURE_COLUMNS[int(idx)]
            raw_val = feat_row[fname]
            impact = float(shap_vals[int(idx)])
            # Positive SHAP on default probability means it pushes default risk UP (negative credit effect).
            # Flip sign for user-facing credit score impact so positive => helps credit score.
            score_impact = round(-impact, 3)
            drivers.append(
                ShapDriver(
                    feature=fname,
                    label=FEATURE_LABELS.get(fname, fname),
                    value=round(raw_val, 2) if isinstance(raw_val, float) else raw_val,
                    shap_impact=score_impact,
                    direction="positive" if score_impact >= 0 else "negative",
                )
            )

        # Safe credit limit based on turnover, asset cover, and PD
        turnover = payload.annual_farming_turnover_inr
        safe_multiplier = max(0.20, 0.85 * (1.0 - pd_prob))
        recommended_limit = float(round(min(turnover * safe_multiplier + 0.35 * payload.livestock_asset_value_inr, 2500000.0), -2))

        return {
            "probability_of_default": round(pd_prob, 4),
            "credit_score": credit_score,
            "risk_tier": risk_tier,
            "recommended_credit_limit_inr": recommended_limit,
            "top_drivers": drivers,
            "engineered_features": feat_row,
        }

    def check_fraud_and_anomalies(self, payload: FarmerApplicationInput) -> FraudCheckResult:
        """Combine IsolationForest anomaly score with agronomy & financial sanity rules."""
        df = build_feature_dataframe([payload])
        feats = build_feature_row(payload)

        # IsolationForest decision_function: negative values indicate outliers
        raw_decision = float(self.iso_pipeline.decision_function(df)[0])
        anomaly_score = float(np.clip(round(0.5 - raw_decision, 4), 0.0, 1.0))

        expected_bench = feats["expected_benchmark_turnover"]
        upper_bound = round(expected_bench * 2.1, -2)
        flags: list[str] = []

        if payload.annual_farming_turnover_inr > upper_bound:
            flags.append(
                f"Declared turnover (INR {payload.annual_farming_turnover_inr:,.0f}) exceeds 2.1x "
                f"regional crop benchmark (INR {upper_bound:,.0f})."
            )
        if not payload.gov_id_verified:
            flags.append("Centrally governed social security / PM-KISAN ID is unverified.")
        if payload.annual_farming_turnover_inr > 300000 and payload.mandi_digital_receipts_count == 0:
            flags.append("High declared turnover with zero digital mandi sale receipts.")
        if payload.requested_loan_inr > max(payload.annual_farming_turnover_inr * 1.35, 100000):
            flags.append("Requested loan exceeds 1.35x declared annual farming turnover.")
        if anomaly_score >= 0.62:
            flags.append(
                f"Multivariate IsolationForest outlier detected (anomaly index {anomaly_score:.2f})."
            )

        if len(flags) >= 2 or anomaly_score >= 0.72 or payload.annual_farming_turnover_inr > expected_bench * 2.8:
            level = "High"
        elif len(flags) == 1 or anomaly_score >= 0.54:
            level = "Medium"
        else:
            level = "Low"

        return FraudCheckResult(
            fraud_risk_level=level,
            anomaly_score=round(anomaly_score, 3),
            expected_turnover_upper_inr=upper_bound,
            flags=flags,
        )
