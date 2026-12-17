"""End-to-end pytest suite for BhoomiScore (ML, Fraud, Agents, and FastAPI)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def _build_test_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test_kisancredit.db"))
    monkeypatch.setenv("MODEL_DIR", "artifacts")
    monkeypatch.setenv("LLM_PROVIDER", "local")
    app = create_app()
    return TestClient(app)


def test_health_and_seeded_queue(tmp_path: Path, monkeypatch) -> None:
    with _build_test_client(tmp_path, monkeypatch) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["applications_stored"] == 3
        assert body["model_metrics"]["lightgbm_roc_auc"] >= 0.75

        queue = client.get("/api/applications")
        assert queue.status_code == 200
        q_data = queue.json()
        assert q_data["summary"]["total_applications"] == 3
        assert q_data["summary"]["high_fraud_flagged_count"] >= 1


def test_unstructured_note_extraction(tmp_path: Path, monkeypatch) -> None:
    with _build_test_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/intake/parse-notes",
            json={
                "raw_text": (
                    "Farmer: Sunita Pawar, 4.2 acres cotton in Vidarbha, "
                    "PM-KISAN verified, 6 DBT installments, PMFBY insured, "
                    "turnover 2.5 lakh, needs loan 1.1 lakh, 8 mandi receipts"
                )
            },
        )
        assert resp.status_code == 200
        parsed = resp.json()
        assert parsed["farmer_name"] == "Sunita Pawar"
        assert parsed["land_acres"] == 4.2
        assert parsed["primary_crop"] == "Cotton"
        assert parsed["region"] == "Maharashtra - Vidarbha"
        assert parsed["annual_farming_turnover_inr"] == 250000.0
        assert parsed["requested_loan_inr"] == 110000.0
        assert parsed["gov_id_verified"] is True
        assert parsed["has_crop_insurance"] is True


def test_evaluate_strong_vs_fraud_farmer_and_copilot_simulation(tmp_path: Path, monkeypatch) -> None:
    with _build_test_client(tmp_path, monkeypatch) as client:
        # 1. Strong farmer evaluation
        strong_resp = client.post(
            "/api/applications/evaluate",
            json={
                "farmer_name": "Baldev Singh",
                "social_security_id_masked": "PMK-PB-8812",
                "region": "Punjab - Doaba",
                "primary_crop": "Wheat",
                "irrigation_type": "Canal / Tube-well",
                "gov_id_verified": True,
                "dbt_installments_received": 8,
                "has_crop_insurance": False,
                "land_acres": 5.0,
                "crops_per_year": 2,
                "annual_farming_turnover_inr": 540000,
                "livestock_asset_value_inr": 120000,
                "mandi_digital_receipts_count": 10,
                "upi_monthly_txns": 28,
                "utility_bill_ontime_ratio": 0.94,
                "shg_coop_repayment_score": 0.91,
                "existing_informal_debt_inr": 15000,
                "requested_loan_inr": 180000,
            },
        )
        assert strong_resp.status_code == 200
        strong = strong_resp.json()
        assert strong["credit_score"] >= 700
        assert strong["fraud_check"]["fraud_risk_level"] == "Low"
        assert len(strong["agent_trace"]) == 6
        assert len(strong["top_drivers"]) == 6
        assert len(strong["recommendations"]) >= 1

        # 2. What-if simulation via AgriCredit Co-Pilot Agent
        sim_resp = client.post(
            "/api/copilot/chat",
            json={
                "application_id": strong["application_id"],
                "message": "What if they add crop insurance and drip irrigation?",
            },
        )
        assert sim_resp.status_code == 200
        sim_data = sim_resp.json()
        assert "run_credit_scoring_model (what-if)" in sim_data["tools_used"]
        assert sim_data["simulation_delta"] is not None
        assert sim_data["simulation_delta"]["simulated_score"] >= sim_data["simulation_delta"]["original_score"]

        # 3. Suspicious inflated turnover application
        fraud_resp = client.post(
            "/api/applications/evaluate",
            json={
                "farmer_name": "Suspicious Applicant",
                "social_security_id_masked": "UNV-001",
                "region": "Odisha - Coastal",
                "primary_crop": "Rice (Paddy)",
                "irrigation_type": "Rain-fed",
                "gov_id_verified": False,
                "dbt_installments_received": 0,
                "has_crop_insurance": False,
                "land_acres": 1.2,
                "crops_per_year": 1,
                "annual_farming_turnover_inr": 750000,
                "livestock_asset_value_inr": 5000,
                "mandi_digital_receipts_count": 0,
                "upi_monthly_txns": 1,
                "utility_bill_ontime_ratio": 0.45,
                "shg_coop_repayment_score": 0.40,
                "existing_informal_debt_inr": 250000,
                "requested_loan_inr": 500000,
            },
        )
        assert fraud_resp.status_code == 200
        fraud = fraud_resp.json()
        assert fraud["fraud_check"]["fraud_risk_level"] == "High"
        assert fraud["decision"] == "Manual Review"
        assert len(fraud["fraud_check"]["flags"]) >= 2

        # 4. Human-in-the-loop officer decision override
        dec_resp = client.post(
            f"/api/applications/{strong['application_id']}/decision",
            json={
                "officer_name": "M. Verma",
                "final_decision": "Approved",
                "approved_amount_inr": 180000,
                "notes": "Verified land and mandi slips.",
            },
        )
        assert dec_resp.status_code == 200
        assert dec_resp.json()["final_decision"] == "Approved"


def test_dashboard_served(tmp_path: Path, monkeypatch) -> None:
    with _build_test_client(tmp_path, monkeypatch) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "BhoomiScore" in page.text


def test_groq_copilot_tool_calling_loop(tmp_path: Path, monkeypatch) -> None:
    import app.agents.orchestrator as orch_mod

    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test_groq.db"))
    monkeypatch.setenv("MODEL_DIR", "artifacts")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    calls = {"n": 0}

    def fake_groq_chat(messages, tools=None, response_format=None, temperature=0.2, max_tokens=550):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "run_what_if_simulation",
                            "arguments": '{"has_crop_insurance": true, "irrigation_type": "Drip / Sprinkler"}',
                        },
                    }
                ],
            }
        return {
            "role": "assistant",
            "content": "Simulated upgrading to crop insurance and drip irrigation using the live LightGBM model.",
        }

    monkeypatch.setattr(orch_mod, "call_groq_chat", fake_groq_chat)

    app = create_app()
    with TestClient(app) as client:
        q = client.get("/api/applications").json()
        app_id = q["applications"][0]["application_id"]
        resp = client.post(
            "/api/copilot/chat",
            json={"application_id": app_id, "message": "What if they add crop insurance and drip?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "groq_agent_reasoning" in body["tools_used"]
        assert "run_credit_scoring_model (what-if)" in body["tools_used"]
        assert body["simulation_delta"] is not None


def test_document_upload_simulate_delete_and_fairness(tmp_path: Path, monkeypatch) -> None:
    with _build_test_client(tmp_path, monkeypatch) as client:
        # 1. Upload document (.txt mandi receipt / note)
        sample_receipt = (
            b"Farmer: Meena Devi, 3.0 acres soybean in Malwa, PM-KISAN verified, "
            b"5 DBT installments, 8 mandi receipts, turnover 2.1 lakh, needs loan 95000"
        )
        up = client.post(
            "/api/intake/parse-document",
            files={"file": ("mandi_receipt.txt", sample_receipt, "text/plain")},
        )
        assert up.status_code == 200
        parsed = up.json()
        assert parsed["farmer_name"] == "Meena Devi"
        assert parsed["primary_crop"] == "Soybean"
        assert parsed["annual_farming_turnover_inr"] == 210000.0

        # 2. Live What-If Sandbox simulator endpoint
        apps = client.get("/api/applications").json()["applications"]
        target_id = apps[0]["application_id"]
        sim = client.post(
            "/api/copilot/simulate",
            json={
                "application_id": target_id,
                "has_crop_insurance": True,
                "irrigation_type": "Drip / Sprinkler",
                "upi_monthly_txns": 45,
                "existing_informal_debt_inr": 0.0,
            },
        )
        assert sim.status_code == 200
        sim_body = sim.json()
        assert sim_body["application_id"] == target_id
        assert 300 <= sim_body["simulated_score"] <= 900

        # 3. Fairness & parity audit endpoint
        fair = client.get("/api/analytics/fairness")
        assert fair.status_code == 200
        fair_body = fair.json()
        assert "Smallholder (< 2.5 acres)" in fair_body["farm_size_segments"]
        assert len(fair_body["regional_segments"]) >= 1

        # 4. Delete an application from the queue
        del_resp = client.delete(f"/api/applications/{target_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert client.get(f"/api/applications/{target_id}").status_code == 404

