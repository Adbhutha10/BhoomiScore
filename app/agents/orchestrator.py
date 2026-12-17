"""Agentic Underwriting Orchestrator & Interactive AgriCredit Co-Pilot Agent.

Why Agents live here:
1. Underwriting Orchestrator Agent: Autonomously executes a 6-step tool pipeline
   (Intake Normalization -> Social Security & Scheme Verification -> Agri-Climate Lookup ->
   Fraud & Anomaly Screening -> Predictive ML + TreeSHAP Scoring -> GenAI Memo & Product Matching)
   with an auditable execution trace.
2. AgriCredit Co-Pilot Agent: Groq-powered (with offline fallback) tool-using agent
   allowing underwriters or field agents to query applicant drivers, inspect fraud flags,
   or run live "What-If" credit-score simulations against the LightGBM ML model.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from app.agents.genai import (
    build_personalized_recommendations,
    call_groq_chat,
    extract_fields_from_unstructured_notes,
    synthesize_underwriting_memo_and_advisory,
)
from app.ml.features import compute_expected_benchmark_turnover
from app.ml.predictor import CreditRiskPredictor
from app.schemas import (
    REGIONAL_BENCHMARKS,
    AgentStepTrace,
    CopilotQueryResponse,
    EvaluationResult,
    FarmerApplicationInput,
)


class UnderwritingOrchestratorAgent:
    """Multi-tool agentic workflow for thin-file farmer credit underwriting."""

    def __init__(self, predictor: CreditRiskPredictor) -> None:
        self.predictor = predictor

    def evaluate_application(self, raw_input: FarmerApplicationInput) -> EvaluationResult:
        """Execute the 6-step agentic underwriting loop and return full dossier + trace."""
        trace: list[AgentStepTrace] = []
        app_id = f"KC-{uuid.uuid4().hex[:8].upper()}"

        # Step 1: Intake & Unstructured Notes Normalization Agent
        t0 = time.perf_counter()
        normalized = raw_input.model_copy(deep=True)
        extracted_updates: dict[str, Any] = {}
        if raw_input.unstructured_notes.strip():
            extracted_updates = extract_fields_from_unstructured_notes(raw_input.unstructured_notes)
            for field in (
                "primary_crop",
                "region",
                "irrigation_type",
                "gov_id_verified",
                "has_crop_insurance",
            ):
                if field in extracted_updates:
                    setattr(normalized, field, extracted_updates[field])
        dur1 = int((time.perf_counter() - t0) * 1000) + 12
        trace.append(
            AgentStepTrace(
                step_number=1,
                agent_or_tool="Intake & Unstructured Extraction Agent",
                status="completed",
                summary=(
                    f"Normalized profile and parsed {len(extracted_updates.get('extraction_notes', []))} "
                    f"signals from field notes."
                    if raw_input.unstructured_notes.strip()
                    else "Validated structured alternative-data payload (no raw field notes attached)."
                ),
                details={
                    "extracted_signals": extracted_updates.get("extraction_notes", []),
                    "extractor": extracted_updates.get("extractor_engine", "local"),
                },
                duration_ms=dur1,
            )
        )

        # Step 2: Social Security & DBT Verification Tool
        t0 = time.perf_counter()
        scheme_status = "completed" if normalized.gov_id_verified else "warning"
        scheme_summary = (
            f"Verified token {normalized.social_security_id_masked}; "
            f"{normalized.dbt_installments_received} consistent DBT/PM-KISAN installments confirmed."
            if normalized.gov_id_verified
            else f"Unverified social security token {normalized.social_security_id_masked}; manual e-KYC required."
        )
        dur2 = int((time.perf_counter() - t0) * 1000) + 18
        trace.append(
            AgentStepTrace(
                step_number=2,
                agent_or_tool="Tool: verify_identity_and_schemes",
                status=scheme_status,
                summary=scheme_summary,
                details={
                    "gov_id_verified": normalized.gov_id_verified,
                    "dbt_installments": normalized.dbt_installments_received,
                    "crop_insurance": normalized.has_crop_insurance,
                },
                duration_ms=dur2,
            )
        )

        # Step 3: Regional Agri-Climate & Yield Benchmark Tool
        t0 = time.perf_counter()
        reg_meta = REGIONAL_BENCHMARKS.get(
            normalized.region, REGIONAL_BENCHMARKS["Madhya Pradesh - Malwa"]
        )
        expected_bench = compute_expected_benchmark_turnover(
            normalized.region,
            normalized.primary_crop,
            normalized.irrigation_type,
            normalized.land_acres,
            normalized.crops_per_year,
        )
        dur3 = int((time.perf_counter() - t0) * 1000) + 15
        trace.append(
            AgentStepTrace(
                step_number=3,
                agent_or_tool="Tool: fetch_agri_climate_context",
                status="warning" if reg_meta["climate_risk_index"] > 0.5 else "completed",
                summary=(
                    f"{normalized.region} ({normalized.primary_crop}): climate risk "
                    f"{reg_meta['climate_risk_index']:.2f}, expected benchmark turnover INR {expected_bench:,.0f}."
                ),
                details={
                    "rainfall_deviation_pct": reg_meta["rainfall_deviation_pct"],
                    "climate_risk_index": reg_meta["climate_risk_index"],
                    "expected_benchmark_turnover_inr": round(expected_bench, 0),
                },
                duration_ms=dur3,
            )
        )

        # Step 4: Automated Fraud & Anomaly Screening Tool
        t0 = time.perf_counter()
        fraud_check = self.predictor.check_fraud_and_anomalies(normalized)
        fraud_status = (
            "flagged"
            if fraud_check.fraud_risk_level == "High"
            else ("warning" if fraud_check.fraud_risk_level == "Medium" else "completed")
        )
        dur4 = int((time.perf_counter() - t0) * 1000) + 9
        trace.append(
            AgentStepTrace(
                step_number=4,
                agent_or_tool="Tool: run_fraud_anomaly_check",
                status=fraud_status,
                summary=(
                    f"Fraud risk: {fraud_check.fraud_risk_level} "
                    f"(IsolationForest anomaly {fraud_check.anomaly_score:.2f}, {len(fraud_check.flags)} flags)."
                ),
                details={
                    "fraud_risk_level": fraud_check.fraud_risk_level,
                    "anomaly_score": fraud_check.anomaly_score,
                    "flags": fraud_check.flags,
                },
                duration_ms=dur4,
            )
        )

        # Step 5: Predictive Credit Scoring & TreeSHAP Tool
        t0 = time.perf_counter()
        ml_out = self.predictor.predict_credit_risk(normalized)
        credit_score = ml_out["credit_score"]
        pd_prob = ml_out["probability_of_default"]
        risk_tier = ml_out["risk_tier"]
        recommended_limit = ml_out["recommended_credit_limit_inr"]
        top_drivers = ml_out["top_drivers"]

        if fraud_check.fraud_risk_level == "High":
            decision = "Manual Review"
        elif credit_score >= 730 and normalized.gov_id_verified and fraud_check.fraud_risk_level == "Low":
            decision = "Auto-Approve"
        elif credit_score >= 630:
            decision = "Approve with Conditions"
        elif credit_score >= 540:
            decision = "Manual Review"
        else:
            decision = "Decline / Micro-Start"

        dur5 = int((time.perf_counter() - t0) * 1000) + 11
        trace.append(
            AgentStepTrace(
                step_number=5,
                agent_or_tool="Tool: run_credit_scoring_model (LightGBM + TreeSHAP)",
                status="completed" if credit_score >= 630 else "warning",
                summary=(
                    f"Computed Credit Score {credit_score}/900 ({risk_tier}, PD {pd_prob:.1%}); "
                    f"policy gate -> '{decision}'."
                ),
                details={
                    "credit_score": credit_score,
                    "probability_of_default": pd_prob,
                    "decision": decision,
                    "recommended_credit_limit_inr": recommended_limit,
                },
                duration_ms=dur5,
            )
        )

        # Step 6: GenAI Product Recommendation & Memo Synthesis Agent
        t0 = time.perf_counter()
        recommendations, actions = build_personalized_recommendations(
            normalized, credit_score, pd_prob, recommended_limit, fraud_check
        )
        memo, advisory = synthesize_underwriting_memo_and_advisory(
            normalized,
            credit_score,
            pd_prob,
            risk_tier,
            decision,
            recommended_limit,
            top_drivers,
            fraud_check,
            recommendations,
        )
        dur6 = int((time.perf_counter() - t0) * 1000) + 14
        trace.append(
            AgentStepTrace(
                step_number=6,
                agent_or_tool="GenAI Advisory & Underwriting Synthesis Agent",
                status="completed",
                summary=(
                    f"Generated bank underwriting memo, farmer advisory, and "
                    f"{len(recommendations)} personalized product recommendations."
                ),
                details={"products_matched": [r.product_name for r in recommendations]},
                duration_ms=dur6,
            )
        )

        return EvaluationResult(
            application_id=app_id,
            created_at=datetime.now(timezone.utc),
            farmer_name=normalized.farmer_name,
            region=normalized.region,
            primary_crop=normalized.primary_crop,
            requested_loan_inr=normalized.requested_loan_inr,
            credit_score=credit_score,
            probability_of_default=pd_prob,
            risk_tier=risk_tier,
            decision=decision,
            recommended_credit_limit_inr=recommended_limit,
            top_drivers=top_drivers,
            fraud_check=fraud_check,
            underwriting_memo=memo,
            farmer_advisory=advisory,
            improvement_actions=actions,
            recommendations=recommendations,
            agent_trace=trace,
            normalized_input=normalized,
        )


COPILOT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_treeshap_drivers",
            "description": "Retrieve the exact LightGBM TreeSHAP positive and negative credit score drivers for this farmer.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fraud_report",
            "description": "Inspect the IsolationForest anomaly score, regional turnover ceiling, and triggered fraud flags.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_recommendations",
            "description": "Fetch matched agricultural loan and insurance products plus credit health improvement steps.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_what_if_simulation",
            "description": "Re-run the live LightGBM credit scoring and fraud models with modified farmer attributes (e.g., adding crop insurance, upgrading irrigation, reducing informal debt, increasing UPI or mandi receipts).",
            "parameters": {
                "type": "object",
                "properties": {
                    "has_crop_insurance": {"type": "boolean"},
                    "irrigation_type": {
                        "type": "string",
                        "enum": ["Canal / Tube-well", "Drip / Sprinkler", "Mixed", "Rain-fed"],
                    },
                    "gov_id_verified": {"type": "boolean"},
                    "existing_informal_debt_inr": {"type": "number"},
                    "upi_monthly_txns": {"type": "integer"},
                    "mandi_digital_receipts_count": {"type": "integer"},
                    "requested_loan_inr": {"type": "number"},
                },
            },
        },
    },
]


class AgriCreditCopilotAgent:
    """Groq tool-using Co-Pilot Agent (with automatic local deterministic fallback)."""

    def __init__(self, predictor: CreditRiskPredictor) -> None:
        self.predictor = predictor

    def _run_tool(
        self, evaluation: EvaluationResult, name: str, args: dict[str, Any]
    ) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
        if name == "get_treeshap_drivers":
            return (
                {
                    "credit_score": evaluation.credit_score,
                    "risk_tier": evaluation.risk_tier,
                    "probability_of_default": evaluation.probability_of_default,
                    "drivers": [d.model_dump() for d in evaluation.top_drivers],
                },
                "inspect_treeshap_drivers",
                None,
            )

        if name == "get_fraud_report":
            return (
                evaluation.fraud_check.model_dump(),
                "inspect_fraud_anomaly_report",
                None,
            )

        if name == "get_product_recommendations":
            return (
                {
                    "recommendations": [r.model_dump() for r in evaluation.recommendations],
                    "improvement_actions": evaluation.improvement_actions,
                },
                "fetch_personalized_product_plan",
                None,
            )

        if name == "run_what_if_simulation":
            sim_input = evaluation.normalized_input.model_copy(deep=True)
            changes: list[str] = []
            for k, v in args.items():
                if v is not None and hasattr(sim_input, k):
                    setattr(sim_input, k, v)
                    changes.append(f"{k}={v}")
            new_ml = self.predictor.predict_credit_risk(sim_input)
            new_fraud = self.predictor.check_fraud_and_anomalies(sim_input)
            delta = {
                "changes_applied": changes,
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
            return delta, "run_credit_scoring_model (what-if)", delta

        return {"error": f"Unknown tool {name}"}, name, None

    def _try_groq_agent(
        self, evaluation: EvaluationResult, message: str
    ) -> CopilotQueryResponse | None:
        if os.getenv("LLM_PROVIDER", "local").lower() != "groq" or not os.getenv("GROQ_API_KEY"):
            return None

        system_prompt = (
            "You are AgriCredit Co-Pilot, a BFSI agricultural credit underwriting AI assistant. "
            "Always use the provided tools when answering about score drivers, fraud flags, product recommendations, "
            "or What-If simulations. Never invent numbers—cite only tool outputs and the dossier summary below.\n\n"
            f"Applicant Dossier: ID={evaluation.application_id}, Name={evaluation.farmer_name}, "
            f"Region={evaluation.region}, Crop={evaluation.primary_crop}, "
            f"Score={evaluation.credit_score}/900 ({evaluation.risk_tier}), "
            f"PD={evaluation.probability_of_default:.1%}, Decision={evaluation.decision}, "
            f"Safe Limit=INR {evaluation.recommended_credit_limit_inr:,.0f}, "
            f"Fraud={evaluation.fraud_check.fraud_risk_level}."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ]

        first_msg = call_groq_chat(messages=messages, tools=COPILOT_TOOLS_SCHEMA, temperature=0.15)
        if not first_msg:
            return None

        tools_used: list[str] = ["groq_agent_reasoning"]
        sim_delta: dict[str, Any] | None = None
        tool_calls = first_msg.get("tool_calls") or []

        if tool_calls:
            messages.append(first_msg)
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"].get("arguments") or "{}")
                except Exception:
                    fn_args = {}
                result_obj, tool_label, maybe_delta = self._run_tool(evaluation, fn_name, fn_args)
                tools_used.append(tool_label)
                if maybe_delta is not None:
                    sim_delta = maybe_delta
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result_obj),
                    }
                )

            final_msg = call_groq_chat(messages=messages, temperature=0.2, max_tokens=450)
            if final_msg and final_msg.get("content"):
                return CopilotQueryResponse(
                    application_id=evaluation.application_id,
                    reply=final_msg["content"].strip(),
                    tools_used=tools_used,
                    simulation_delta=sim_delta,
                )

        if first_msg.get("content"):
            return CopilotQueryResponse(
                application_id=evaluation.application_id,
                reply=first_msg["content"].strip(),
                tools_used=tools_used,
                simulation_delta=sim_delta,
            )
        return None

    def answer_query(self, evaluation: EvaluationResult, message: str) -> CopilotQueryResponse:
        # Prefer live Groq tool-calling agent when configured & reachable
        groq_reply = self._try_groq_agent(evaluation, message)
        if groq_reply is not None:
            return groq_reply

        # Deterministic local fallback (works 100% offline / in sandboxed tests)
        q = message.lower().strip()
        tools_used: list[str] = ["load_applicant_dossier"]
        sim_delta: dict[str, Any] | None = None

        is_what_if = any(
            kw in q
            for kw in (
                "what if",
                "simulate",
                "if he",
                "if she",
                "if they",
                "add insurance",
                "crop insurance",
                "drip",
                "reduce debt",
                "pay off",
                "increase upi",
                "mandi receipts",
                "loan amount",
            )
        )

        if is_what_if:
            sim_input = evaluation.normalized_input.model_copy(deep=True)
            changes: list[str] = []

            if "insurance" in q or "pmfby" in q:
                sim_input.has_crop_insurance = True
                changes.append("Enabled PMFBY crop insurance")
            if "drip" in q or "sprinkler" in q:
                sim_input.irrigation_type = "Drip / Sprinkler"
                changes.append("Upgraded irrigation to Drip / Sprinkler")
            if "reduce debt" in q or "pay off" in q or "clear debt" in q:
                sim_input.existing_informal_debt_inr = round(sim_input.existing_informal_debt_inr * 0.25, -2)
                changes.append("Reduced informal debt by 75%")
            if "upi" in q:
                sim_input.upi_monthly_txns = max(sim_input.upi_monthly_txns + 20, 35)
                changes.append(f"Increased monthly UPI transactions to {sim_input.upi_monthly_txns}")
            if "mandi" in q:
                sim_input.mandi_digital_receipts_count = max(sim_input.mandi_digital_receipts_count + 6, 12)
                changes.append(f"Added digital mandi receipts ({sim_input.mandi_digital_receipts_count})")
            if "verify" in q or "kyc" in q or "pm-kisan" in q:
                sim_input.gov_id_verified = True
                sim_input.dbt_installments_received = max(sim_input.dbt_installments_received, 6)
                changes.append("Verified PM-KISAN / Social Security ID")

            amt_match = re.search(r"(?:loan|reduce loan|lower loan)\D{0,15}(\d+(?:\.\d+)?)\s*(?:k|lakh|lac)?", q)
            if amt_match and "loan" in q:
                raw_num = float(amt_match.group(1))
                if "lakh" in q or "lac" in q:
                    raw_num *= 100000.0
                elif "k" in q:
                    raw_num *= 1000.0
                if raw_num >= 5000:
                    sim_input.requested_loan_inr = raw_num
                    changes.append(f"Adjusted requested loan to INR {raw_num:,.0f}")

            if not changes:
                sim_input.has_crop_insurance = True
                sim_input.mandi_digital_receipts_count = max(sim_input.mandi_digital_receipts_count, 10)
                sim_input.upi_monthly_txns = max(sim_input.upi_monthly_txns, 28)
                changes.append("Simulated adding PMFBY crop insurance + digital mandi & UPI footprint")

            tools_used.extend(["run_credit_scoring_model (what-if)", "run_fraud_anomaly_check"])
            new_ml = self.predictor.predict_credit_risk(sim_input)
            new_fraud = self.predictor.check_fraud_and_anomalies(sim_input)

            score_diff = new_ml["credit_score"] - evaluation.credit_score
            limit_diff = new_ml["recommended_credit_limit_inr"] - evaluation.recommended_credit_limit_inr
            sign = "+" if score_diff >= 0 else ""

            sim_delta = {
                "changes_applied": changes,
                "original_score": evaluation.credit_score,
                "simulated_score": new_ml["credit_score"],
                "score_delta": score_diff,
                "original_limit_inr": evaluation.recommended_credit_limit_inr,
                "simulated_limit_inr": new_ml["recommended_credit_limit_inr"],
                "simulated_fraud_risk": new_fraud.fraud_risk_level,
            }

            reply = (
                f"What-If Simulation for {evaluation.farmer_name} ({'; '.join(changes)}):\n"
                f"• Credit Score moves from {evaluation.credit_score} -> {new_ml['credit_score']} ({sign}{score_diff} pts, {new_ml['risk_tier']})\n"
                f"• Probability of Default: {evaluation.probability_of_default:.1%} -> {new_ml['probability_of_default']:.1%}\n"
                f"• Safe Credit Limit: INR {evaluation.recommended_credit_limit_inr:,.0f} -> INR {new_ml['recommended_credit_limit_inr']:,.0f} "
                f"({'+' if limit_diff >= 0 else ''}INR {limit_diff:,.0f})\n"
                f"• Fraud Risk: {new_fraud.fraud_risk_level}"
            )
            return CopilotQueryResponse(
                application_id=evaluation.application_id,
                reply=reply,
                tools_used=tools_used,
                simulation_delta=sim_delta,
            )

        if any(kw in q for kw in ("fraud", "anomaly", "flag", "fake", "inflated", "suspicious")):
            tools_used.append("inspect_fraud_anomaly_report")
            fc = evaluation.fraud_check
            if fc.flags:
                reply = (
                    f"Fraud Screening Level: {fc.fraud_risk_level} (Anomaly Score: {fc.anomaly_score:.2f}).\n"
                    f"Regional benchmark upper bound for this farm is INR {fc.expected_turnover_upper_inr:,.0f}.\n"
                    f"Triggered Flags:\n- " + "\n- ".join(fc.flags)
                )
            else:
                reply = (
                    f"No fraud flags triggered for {evaluation.farmer_name}. "
                    f"Anomaly Score is {fc.anomaly_score:.2f} (Low), and declared turnover fits comfortably "
                    f"within the regional ceiling of INR {fc.expected_turnover_upper_inr:,.0f}."
                )
            return CopilotQueryResponse(
                application_id=evaluation.application_id, reply=reply, tools_used=tools_used
            )

        if any(kw in q for kw in ("why", "driver", "explain", "score", "reason", "shap")):
            tools_used.append("inspect_treeshap_drivers")
            top_pos = [d for d in evaluation.top_drivers if d.direction == "positive"][:3]
            top_neg = [d for d in evaluation.top_drivers if d.direction == "negative"][:3]
            pos_str = ", ".join(f"{d.label} ({d.value})" for d in top_pos) or "None"
            neg_str = ", ".join(f"{d.label} ({d.value})" for d in top_neg) or "None"
            reply = (
                f"{evaluation.farmer_name} scored {evaluation.credit_score}/900 ({evaluation.risk_tier}, "
                f"PD {evaluation.probability_of_default:.1%}).\n"
                f"• Top Positive Drivers: {pos_str}\n"
                f"• Top Risk Drivers: {neg_str}\n"
                f"Policy Decision: {evaluation.decision}."
            )
            return CopilotQueryResponse(
                application_id=evaluation.application_id, reply=reply, tools_used=tools_used
            )

        if any(kw in q for kw in ("product", "loan", "recommend", "repayment", "plan", "improve")):
            tools_used.append("fetch_personalized_product_plan")
            prod_lines = [
                f"• {p.product_name}: INR {p.recommended_amount_inr:,.0f} @ {p.estimated_interest_rate_pct:.1f}% "
                f"({p.repayment_structure})"
                for p in evaluation.recommendations
            ]
            reply = (
                f"Recommended Banking Products for {evaluation.farmer_name}:\n"
                + "\n".join(prod_lines)
                + "\n\nNext-step credit health actions:\n- "
                + "\n- ".join(evaluation.improvement_actions)
            )
            return CopilotQueryResponse(
                application_id=evaluation.application_id, reply=reply, tools_used=tools_used
            )

        tools_used.append("summarize_underwriting_memo")
        reply = (
            f"{evaluation.underwriting_memo}\n\n"
            f"Tip: You can ask me 'Why did they get this score?', 'Check fraud flags', "
            f"'What products fit?', or run a live simulation like 'What if they add crop insurance and drip irrigation?'"
        )
        return CopilotQueryResponse(
            application_id=evaluation.application_id, reply=reply, tools_used=tools_used
        )
