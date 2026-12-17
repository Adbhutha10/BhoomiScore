"""FastAPI application entrypoint for BhoomiScore (Agentic Hybrid BFSI Platform)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agents.genai import (
    extract_fields_from_unstructured_notes,
    extract_text_from_uploaded_bytes,
    get_active_llm_status,
)
from app.agents.orchestrator import AgriCreditCopilotAgent, UnderwritingOrchestratorAgent
from app.db import ApplicationStore
from app.ml.predictor import CreditRiskPredictor
from app.schemas import (
    CROP_MULTIPLIERS,
    IRRIGATION_MULTIPLIERS,
    REGIONAL_BENCHMARKS,
    CopilotQueryRequest,
    CopilotQueryResponse,
    EvaluationResult,
    FarmerApplicationInput,
    ParseNotesRequest,
    UnderwriterActionRequest,
    WhatIfSimulationRequest,
)

load_dotenv()

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _seed_demo_cases(orchestrator: UnderwritingOrchestratorAgent, store: ApplicationStore) -> None:
    """Populate 3 realistic BFSI showcase applications if the database is empty."""
    if store.count() > 0:
        return

    demo_cases = [
        FarmerApplicationInput(
            farmer_name="Gurpreet Singh",
            social_security_id_masked="PMK-PB-9104",
            region="Punjab - Doaba",
            primary_crop="Wheat",
            irrigation_type="Canal / Tube-well",
            gov_id_verified=True,
            dbt_installments_received=8,
            has_crop_insurance=True,
            land_acres=5.5,
            crops_per_year=2,
            annual_farming_turnover_inr=620000.0,
            livestock_asset_value_inr=140000.0,
            mandi_digital_receipts_count=11,
            upi_monthly_txns=34,
            utility_bill_ontime_ratio=0.95,
            shg_coop_repayment_score=0.93,
            existing_informal_debt_inr=20000.0,
            requested_loan_inr=250000.0,
            loan_purpose="Rabi Wheat Inputs & Laser Land Leveling",
            unstructured_notes="Farmer: Gurpreet Singh, 5.5 acres wheat in Punjab Doaba, PM-KISAN verified, 8 DBT installments, PMFBY insured.",
        ),
        FarmerApplicationInput(
            farmer_name="Kavita Deshmukh",
            social_security_id_masked="PMK-MH-3342",
            region="Maharashtra - Vidarbha",
            primary_crop="Cotton",
            irrigation_type="Rain-fed",
            gov_id_verified=True,
            dbt_installments_received=4,
            has_crop_insurance=False,
            land_acres=3.0,
            crops_per_year=1,
            annual_farming_turnover_inr=135000.0,
            livestock_asset_value_inr=42000.0,
            mandi_digital_receipts_count=3,
            upi_monthly_txns=10,
            utility_bill_ontime_ratio=0.78,
            shg_coop_repayment_score=0.76,
            existing_informal_debt_inr=55000.0,
            requested_loan_inr=95000.0,
            loan_purpose="Kharif Cotton Seeds & Drip Irrigation Setup",
            unstructured_notes="Rain-fed cotton in Vidarbha, 3 acres, no insurance currently, active in local SHG.",
        ),
        FarmerApplicationInput(
            farmer_name="Mahesh Yadav",
            social_security_id_masked="UNV-OD-0091",
            region="Odisha - Coastal",
            primary_crop="Rice (Paddy)",
            irrigation_type="Rain-fed",
            gov_id_verified=False,
            dbt_installments_received=0,
            has_crop_insurance=False,
            land_acres=1.8,
            crops_per_year=1,
            annual_farming_turnover_inr=680000.0,
            livestock_asset_value_inr=15000.0,
            mandi_digital_receipts_count=0,
            upi_monthly_txns=3,
            utility_bill_ontime_ratio=0.52,
            shg_coop_repayment_score=0.45,
            existing_informal_debt_inr=190000.0,
            requested_loan_inr=450000.0,
            loan_purpose="Working Capital & Equipment",
            unstructured_notes="Claims 6.8 lakh turnover on 1.8 acres rain-fed paddy with zero mandi receipts.",
        ),
    ]
    for case in demo_cases:
        res = orchestrator.evaluate_application(case)
        store.save_evaluation(res)


def create_app() -> FastAPI:
    model_dir = os.getenv("MODEL_DIR", "artifacts")
    db_path = os.getenv("DATABASE_PATH", "data/kisancredit.db")

    predictor = CreditRiskPredictor(model_dir=model_dir)
    orchestrator = UnderwritingOrchestratorAgent(predictor=predictor)
    copilot = AgriCreditCopilotAgent(predictor=predictor)
    store = ApplicationStore(db_path=db_path)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        _seed_demo_cases(orchestrator, store)
        yield

    app = FastAPI(
        title="BhoomiScore — Agri-Finance Underwriting & Intelligence",
        description=(
            "Alternative credit-worthiness evaluation for thin-file farmers + "
            "GenAI underwriting, fraud screening, personalized recommendations, and Co-Pilot agent."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.predictor = predictor
    app.state.orchestrator = orchestrator
    app.state.copilot = copilot
    app.state.store = store

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_metrics": predictor.metrics,
            "applications_stored": store.count(),
            "llm_status": get_active_llm_status(),
        }

    @app.get("/api/metadata")
    def metadata() -> dict[str, Any]:
        return {
            "regions": list(REGIONAL_BENCHMARKS.keys()),
            "crops": list(CROP_MULTIPLIERS.keys()),
            "irrigations": list(IRRIGATION_MULTIPLIERS.keys()),
            "regional_benchmarks": REGIONAL_BENCHMARKS,
            "model_metrics": predictor.metrics,
            "llm_status": get_active_llm_status(),
        }

    @app.post("/api/intake/parse-notes")
    def parse_notes(req: ParseNotesRequest) -> dict[str, Any]:
        return extract_fields_from_unstructured_notes(req.raw_text)

    @app.post("/api/intake/parse-document")
    async def parse_document(file: UploadFile = File(...)) -> dict[str, Any]:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        extracted_text = extract_text_from_uploaded_bytes(file.filename or "document.txt", raw_bytes)
        if len(extracted_text.strip()) < 4:
            raise HTTPException(
                status_code=422,
                detail="Could not extract readable text from file. Upload a .txt, .csv, .json, or text-based .pdf.",
            )
        parsed = extract_fields_from_unstructured_notes(extracted_text)
        parsed["raw_text_preview"] = extracted_text[:600]
        parsed["filename"] = file.filename
        return parsed

    @app.post("/api/applications/evaluate", response_model=EvaluationResult)
    def evaluate_application(payload: FarmerApplicationInput) -> EvaluationResult:
        result = orchestrator.evaluate_application(payload)
        store.save_evaluation(result)
        return result

    @app.get("/api/applications")
    def list_applications() -> dict[str, Any]:
        items = store.list_evaluations()
        total = len(items)
        avg_score = round(sum(i["credit_score"] for i in items) / total, 1) if total else 0
        flagged = sum(1 for i in items if i["fraud_risk_level"] == "High")
        auto_approved = sum(1 for i in items if i["decision"] == "Auto-Approve")
        return {
            "summary": {
                "total_applications": total,
                "average_credit_score": avg_score,
                "auto_approved_count": auto_approved,
                "high_fraud_flagged_count": flagged,
            },
            "applications": items,
        }

    @app.get("/api/applications/{application_id}")
    def get_application(application_id: str) -> dict[str, Any]:
        data = store.get_evaluation(application_id)
        if not data:
            raise HTTPException(status_code=404, detail="Application not found")
        return data

    @app.post("/api/applications/{application_id}/decision")
    def submit_officer_decision(
        application_id: str, action: UnderwriterActionRequest
    ) -> dict[str, Any]:
        saved = store.save_officer_action(application_id, action)
        if not saved:
            raise HTTPException(status_code=404, detail="Application not found")
        return saved

    @app.delete("/api/applications/{application_id}")
    def delete_application(application_id: str) -> dict[str, Any]:
        deleted = store.delete_evaluation(application_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Application not found")
        return {"deleted": True, "application_id": application_id}

    @app.post("/api/copilot/chat", response_model=CopilotQueryResponse)
    def copilot_chat(req: CopilotQueryRequest) -> CopilotQueryResponse:
        raw = store.get_evaluation(req.application_id)
        if not raw:
            raise HTTPException(status_code=404, detail="Application not found")
        evaluation = EvaluationResult.model_validate(raw)
        return copilot.answer_query(evaluation, req.message)

    @app.post("/api/copilot/simulate")
    def copilot_simulate(req: WhatIfSimulationRequest) -> dict[str, Any]:
        raw = store.get_evaluation(req.application_id)
        if not raw:
            raise HTTPException(status_code=404, detail="Application not found")
        evaluation = EvaluationResult.model_validate(raw)
        sim_input = evaluation.normalized_input.model_copy(deep=True)
        for field in (
            "has_crop_insurance",
            "irrigation_type",
            "gov_id_verified",
            "existing_informal_debt_inr",
            "upi_monthly_txns",
            "mandi_digital_receipts_count",
            "requested_loan_inr",
        ):
            val = getattr(req, field)
            if val is not None:
                setattr(sim_input, field, val)
        new_ml = predictor.predict_credit_risk(sim_input)
        new_fraud = predictor.check_fraud_and_anomalies(sim_input)
        return {
            "application_id": evaluation.application_id,
            "original_score": evaluation.credit_score,
            "simulated_score": new_ml["credit_score"],
            "score_delta": new_ml["credit_score"] - evaluation.credit_score,
            "original_pd": evaluation.probability_of_default,
            "simulated_pd": new_ml["probability_of_default"],
            "original_limit_inr": evaluation.recommended_credit_limit_inr,
            "simulated_limit_inr": new_ml["recommended_credit_limit_inr"],
            "simulated_risk_tier": new_ml["risk_tier"],
            "simulated_fraud_risk": new_fraud.fraud_risk_level,
        }

    @app.get("/api/analytics/fairness")
    def fairness_audit() -> dict[str, Any]:
        apps = store.list_evaluations(limit=500)
        buckets: dict[str, list[dict[str, Any]]] = {
            "Smallholder (< 2.5 acres)": [],
            "Medium Farm (2.5 - 6 acres)": [],
            "Large Farm (> 6 acres)": [],
        }
        regional: dict[str, list[dict[str, Any]]] = {}
        for a in apps:
            acres = float(a.get("land_acres") or 0.0)
            if acres < 2.5:
                buckets["Smallholder (< 2.5 acres)"].append(a)
            elif acres <= 6.0:
                buckets["Medium Farm (2.5 - 6 acres)"].append(a)
            else:
                buckets["Large Farm (> 6 acres)"].append(a)
            reg = str(a.get("region") or "Unknown")
            regional.setdefault(reg, []).append(a)

        def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(group)
            if n == 0:
                return {"count": 0, "avg_score": 0, "approval_rate_pct": 0.0, "high_fraud_count": 0}
            approved = sum(
                1 for x in group if x["decision"] in ("Auto-Approve", "Approve with Conditions")
            )
            return {
                "count": n,
                "avg_score": round(sum(x["credit_score"] for x in group) / n, 1),
                "approval_rate_pct": round((approved / n) * 100.0, 1),
                "high_fraud_count": sum(1 for x in group if x["fraud_risk_level"] == "High"),
            }

        return {
            "farm_size_segments": {k: summarize(v) for k, v in buckets.items()},
            "regional_segments": {k: summarize(v) for k, v in regional.items()},
        }

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
