"""Domain schemas, regional crop benchmarks, and Pydantic models for BhoomiScore."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# Regional agricultural & climate benchmark reference table (India proxy profiles)
REGIONAL_BENCHMARKS: dict[str, dict[str, Any]] = {
    "Maharashtra - Vidarbha": {
        "rainfall_deviation_pct": -12.0,
        "climate_risk_index": 0.62,
        "mandi_access_score": 0.72,
        "avg_yield_per_acre_inr": 42000.0,
    },
    "Punjab - Doaba": {
        "rainfall_deviation_pct": 4.0,
        "climate_risk_index": 0.18,
        "mandi_access_score": 0.94,
        "avg_yield_per_acre_inr": 78000.0,
    },
    "Uttar Pradesh - Awadh": {
        "rainfall_deviation_pct": -3.0,
        "climate_risk_index": 0.34,
        "mandi_access_score": 0.79,
        "avg_yield_per_acre_inr": 54000.0,
    },
    "Madhya Pradesh - Malwa": {
        "rainfall_deviation_pct": -5.5,
        "climate_risk_index": 0.38,
        "mandi_access_score": 0.81,
        "avg_yield_per_acre_inr": 58000.0,
    },
    "Karnataka - Mandya": {
        "rainfall_deviation_pct": -8.0,
        "climate_risk_index": 0.44,
        "mandi_access_score": 0.83,
        "avg_yield_per_acre_inr": 65000.0,
    },
    "Odisha - Coastal": {
        "rainfall_deviation_pct": 14.0,
        "climate_risk_index": 0.56,
        "mandi_access_score": 0.68,
        "avg_yield_per_acre_inr": 46000.0,
    },
}

CROP_MULTIPLIERS: dict[str, float] = {
    "Wheat": 1.05,
    "Rice (Paddy)": 1.00,
    "Cotton": 1.18,
    "Sugarcane": 1.45,
    "Soybean": 0.95,
    "Pulses": 0.90,
    "Horticulture / Vegetables": 1.60,
}

IRRIGATION_MULTIPLIERS: dict[str, float] = {
    "Canal / Tube-well": 1.20,
    "Drip / Sprinkler": 1.30,
    "Mixed": 1.05,
    "Rain-fed": 0.75,
}


class FarmerApplicationInput(BaseModel):
    """Structured alternative-data payload for evaluating a thin-file farmer."""

    farmer_name: str = Field(..., min_length=2, max_length=100, examples=["Ramesh Patel"])
    social_security_id_masked: str = Field(
        default="PMK-XXXX-4821",
        description="Masked centrally governed social security / PM-KISAN / Aadhaar token",
    )
    region: str = Field(default="Madhya Pradesh - Malwa")
    primary_crop: str = Field(default="Soybean")
    irrigation_type: str = Field(default="Mixed")

    # Identity & Government Scheme Signals
    gov_id_verified: bool = Field(default=True, description="Centrally governed ID verified")
    dbt_installments_received: int = Field(
        default=5, ge=0, le=12, description="Consistent DBT/PM-KISAN installments in past 2 yrs"
    )
    has_crop_insurance: bool = Field(default=True, description="Enrolled in PMFBY or crop cover")

    # Farming & Turnover Signals
    land_acres: float = Field(default=3.5, ge=0.2, le=100.0)
    crops_per_year: int = Field(default=2, ge=1, le=3)
    annual_farming_turnover_inr: float = Field(default=240000.0, ge=0.0, le=20000000.0)
    livestock_asset_value_inr: float = Field(default=65000.0, ge=0.0, le=5000000.0)
    mandi_digital_receipts_count: int = Field(default=6, ge=0, le=60)

    # Financial & Behavioral Signals (non-bureau)
    upi_monthly_txns: int = Field(default=18, ge=0, le=300)
    utility_bill_ontime_ratio: float = Field(default=0.88, ge=0.0, le=1.0)
    shg_coop_repayment_score: float = Field(
        default=0.85, ge=0.0, le=1.0, description="Cooperative / SHG repayment track record"
    )
    existing_informal_debt_inr: float = Field(default=25000.0, ge=0.0, le=5000000.0)
    requested_loan_inr: float = Field(default=120000.0, ge=5000.0, le=5000000.0)
    loan_purpose: str = Field(default="Seasonal Crop Inputs & Drip Irrigation")

    # Unstructured field notes / receipt text for the GenAI Extraction Agent
    unstructured_notes: str = Field(
        default="",
        description="Optional field agent notes, mandi receipt summary, or vernacular transcript",
    )


class ParseNotesRequest(BaseModel):
    """Request to parse unstructured text into structured farmer alternative data."""

    raw_text: str = Field(..., min_length=5)


class AgentStepTrace(BaseModel):
    """Single step executed by the Underwriting Orchestrator Agent."""

    step_number: int
    agent_or_tool: str
    status: Literal["completed", "warning", "flagged"]
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int


class ShapDriver(BaseModel):
    """Human-readable feature attribution from TreeSHAP."""

    feature: str
    label: str
    value: Any
    shap_impact: float
    direction: Literal["positive", "negative"]


class FraudCheckResult(BaseModel):
    """Result from domain rules + IsolationForest anomaly detection."""

    fraud_risk_level: Literal["Low", "Medium", "High"]
    anomaly_score: float
    expected_turnover_upper_inr: float
    flags: list[str] = Field(default_factory=list)


class ProductRecommendation(BaseModel):
    """Personalized banking product & repayment plan."""

    product_name: str
    recommended_amount_inr: float
    estimated_interest_rate_pct: float
    tenure_months: int
    repayment_structure: str
    rationale: str


class EvaluationResult(BaseModel):
    """Complete output of the Hybrid Agentic BFSI Platform."""

    application_id: str
    created_at: datetime
    farmer_name: str
    region: str
    primary_crop: str
    requested_loan_inr: float

    # Predictive ML Outputs
    credit_score: int = Field(..., ge=300, le=900)
    probability_of_default: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["Low Risk", "Moderate Risk", "Elevated Risk", "High Risk"]
    decision: Literal["Auto-Approve", "Approve with Conditions", "Manual Review", "Decline / Micro-Start"]
    recommended_credit_limit_inr: float

    # Explainability & Fraud
    top_drivers: list[ShapDriver]
    fraud_check: FraudCheckResult

    # GenAI Outputs
    underwriting_memo: str
    farmer_advisory: str
    improvement_actions: list[str]
    recommendations: list[ProductRecommendation]

    # Agent Execution Trace
    agent_trace: list[AgentStepTrace]

    # Echo normalized input for what-if simulation
    normalized_input: FarmerApplicationInput


class CopilotQueryRequest(BaseModel):
    """Conversational question or what-if simulation sent to the AgriCredit Co-Pilot Agent."""

    application_id: str
    message: str = Field(..., min_length=2, max_length=1000)


class CopilotQueryResponse(BaseModel):
    """Co-Pilot Agent response including any tools invoked during reasoning."""

    application_id: str
    reply: str
    tools_used: list[str] = Field(default_factory=list)
    simulation_delta: Optional[dict[str, Any]] = None


class WhatIfSimulationRequest(BaseModel):
    """Structured What-If parameter adjustments for live interactive sliders."""

    application_id: str
    has_crop_insurance: Optional[bool] = None
    irrigation_type: Optional[str] = None
    gov_id_verified: Optional[bool] = None
    existing_informal_debt_inr: Optional[float] = Field(default=None, ge=0.0)
    upi_monthly_txns: Optional[int] = Field(default=None, ge=0, le=300)
    mandi_digital_receipts_count: Optional[int] = Field(default=None, ge=0, le=60)
    requested_loan_inr: Optional[float] = Field(default=None, ge=5000.0)


class UnderwriterActionRequest(BaseModel):
    """Human-in-the-loop bank officer final override/approval."""

    officer_name: str = Field(default="A. Sharma (Branch Underwriter)")
    final_decision: Literal["Approved", "Conditional Approval", "Rejected"]
    approved_amount_inr: float = Field(..., ge=0.0)
    notes: str = Field(default="")
