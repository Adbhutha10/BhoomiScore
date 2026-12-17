"""Shared feature engineering for training and live inference (prevents train-serve skew)."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from app.schemas import (
    CROP_MULTIPLIERS,
    IRRIGATION_MULTIPLIERS,
    REGIONAL_BENCHMARKS,
    FarmerApplicationInput,
)

FEATURE_COLUMNS: list[str] = [
    "gov_id_verified",
    "dbt_installments_received",
    "has_crop_insurance",
    "land_acres",
    "crops_per_year",
    "annual_farming_turnover_inr",
    "livestock_asset_value_inr",
    "mandi_digital_receipts_count",
    "upi_monthly_txns",
    "utility_bill_ontime_ratio",
    "shg_coop_repayment_score",
    "existing_informal_debt_inr",
    "requested_loan_inr",
    "regional_climate_risk",
    "regional_mandi_access",
    "crop_value_multiplier",
    "irrigation_multiplier",
    "turnover_per_acre",
    "expected_benchmark_turnover",
    "turnover_to_benchmark_ratio",
    "debt_to_turnover_ratio",
    "loan_to_turnover_ratio",
    "asset_coverage_ratio",
    "digital_engagement_index",
]

FEATURE_LABELS: dict[str, str] = {
    "gov_id_verified": "Gov Social Security / PM-KISAN Verification",
    "dbt_installments_received": "DBT / Subsidy Consistency (24m)",
    "has_crop_insurance": "Crop Insurance (PMFBY) Coverage",
    "land_acres": "Cultivable Land Size (Acres)",
    "crops_per_year": "Cropping Intensity (Cycles/Yr)",
    "annual_farming_turnover_inr": "Annual Farming Turnover (INR)",
    "livestock_asset_value_inr": "Livestock & Equipment Assets (INR)",
    "mandi_digital_receipts_count": "Verified Digital Mandi Receipts",
    "upi_monthly_txns": "Monthly UPI / Digital Transactions",
    "utility_bill_ontime_ratio": "Utility & Recharge On-Time Ratio",
    "shg_coop_repayment_score": "Cooperative / SHG Repayment Track Record",
    "existing_informal_debt_inr": "Existing Informal Debt (INR)",
    "requested_loan_inr": "Requested Loan Amount (INR)",
    "regional_climate_risk": "Regional Climate & Monsoon Risk",
    "regional_mandi_access": "Regional Mandi Infrastructure Access",
    "crop_value_multiplier": "Crop Revenue Resilience Factor",
    "irrigation_multiplier": "Irrigation Security Factor",
    "turnover_per_acre": "Turnover per Acre (INR/Acre)",
    "expected_benchmark_turnover": "Regional Expected Turnover (INR)",
    "turnover_to_benchmark_ratio": "Declared vs. Regional Benchmark Turnover",
    "debt_to_turnover_ratio": "Informal Debt-to-Turnover Burden",
    "loan_to_turnover_ratio": "Requested Loan-to-Turnover Ratio",
    "asset_coverage_ratio": "Livestock/Asset Loan Coverage",
    "digital_engagement_index": "Composite Digital & Scheme Trust Index",
}


def compute_expected_benchmark_turnover(
    region: str,
    primary_crop: str,
    irrigation_type: str,
    land_acres: float,
    crops_per_year: int,
) -> float:
    """Estimate realistic annual farming turnover from regional yield, crop, and irrigation."""
    reg = REGIONAL_BENCHMARKS.get(region, REGIONAL_BENCHMARKS["Madhya Pradesh - Malwa"])
    base_yield = float(reg["avg_yield_per_acre_inr"])
    crop_mult = CROP_MULTIPLIERS.get(primary_crop, 1.0)
    irr_mult = IRRIGATION_MULTIPLIERS.get(irrigation_type, 1.0)
    cycle_mult = 1.0 + 0.35 * max(0, crops_per_year - 1)
    return float(land_acres * base_yield * crop_mult * irr_mult * cycle_mult)


def build_feature_row(payload: FarmerApplicationInput | dict[str, Any]) -> dict[str, float]:
    """Convert raw farmer application input into the exact 24-feature numeric dictionary."""
    data = payload.model_dump() if isinstance(payload, FarmerApplicationInput) else dict(payload)

    region = str(data.get("region", "Madhya Pradesh - Malwa"))
    crop = str(data.get("primary_crop", "Soybean"))
    irrigation = str(data.get("irrigation_type", "Mixed"))

    reg_meta = REGIONAL_BENCHMARKS.get(region, REGIONAL_BENCHMARKS["Madhya Pradesh - Malwa"])
    land = max(float(data["land_acres"]), 0.2)
    crops_yr = int(data["crops_per_year"])
    turnover = max(float(data["annual_farming_turnover_inr"]), 1.0)
    assets = float(data["livestock_asset_value_inr"])
    informal_debt = float(data["existing_informal_debt_inr"])
    req_loan = max(float(data["requested_loan_inr"]), 1000.0)

    expected_bench = compute_expected_benchmark_turnover(region, crop, irrigation, land, crops_yr)
    turnover_per_acre = turnover / land
    turnover_ratio = turnover / max(expected_bench, 1.0)
    debt_ratio = informal_debt / max(turnover, 10000.0)
    loan_ratio = req_loan / max(turnover, 10000.0)
    asset_cov = assets / req_loan

    gov_verified = 1.0 if bool(data["gov_id_verified"]) else 0.0
    dbt_count = float(data["dbt_installments_received"])
    has_ins = 1.0 if bool(data["has_crop_insurance"]) else 0.0
    mandi_cnt = float(data["mandi_digital_receipts_count"])
    upi_cnt = float(data["upi_monthly_txns"])
    util_ratio = float(data["utility_bill_ontime_ratio"])
    shg_score = float(data["shg_coop_repayment_score"])

    digital_idx = (
        0.25 * gov_verified
        + 0.20 * min(dbt_count / 8.0, 1.0)
        + 0.20 * min(mandi_cnt / 10.0, 1.0)
        + 0.15 * min(upi_cnt / 30.0, 1.0)
        + 0.20 * util_ratio
    )

    return {
        "gov_id_verified": gov_verified,
        "dbt_installments_received": dbt_count,
        "has_crop_insurance": has_ins,
        "land_acres": land,
        "crops_per_year": float(crops_yr),
        "annual_farming_turnover_inr": turnover,
        "livestock_asset_value_inr": assets,
        "mandi_digital_receipts_count": mandi_cnt,
        "upi_monthly_txns": upi_cnt,
        "utility_bill_ontime_ratio": util_ratio,
        "shg_coop_repayment_score": shg_score,
        "existing_informal_debt_inr": informal_debt,
        "requested_loan_inr": req_loan,
        "regional_climate_risk": float(reg_meta["climate_risk_index"]),
        "regional_mandi_access": float(reg_meta["mandi_access_score"]),
        "crop_value_multiplier": float(CROP_MULTIPLIERS.get(crop, 1.0)),
        "irrigation_multiplier": float(IRRIGATION_MULTIPLIERS.get(irrigation, 1.0)),
        "turnover_per_acre": turnover_per_acre,
        "expected_benchmark_turnover": expected_bench,
        "turnover_to_benchmark_ratio": turnover_ratio,
        "debt_to_turnover_ratio": debt_ratio,
        "loan_to_turnover_ratio": loan_ratio,
        "asset_coverage_ratio": asset_cov,
        "digital_engagement_index": digital_idx,
    }


def build_feature_dataframe(rows: list[FarmerApplicationInput | dict[str, Any]]) -> pd.DataFrame:
    """Build ordered DataFrame matching FEATURE_COLUMNS."""
    engineered = [build_feature_row(r) for r in rows]
    df = pd.DataFrame(engineered)
    return df[FEATURE_COLUMNS].astype(np.float64)
