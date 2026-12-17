# BhoomiScore — Agentic Hybrid BFSI Platform

Built for **EY Techathon 4.0 — Problem Statement 2 (BFSI)**: evaluating creditworthiness of thin-file farmers without traditional credit histories using alternative data, predictive ML, fraud screening, personalized recommendations, and autonomous AI agents.

## Architecture & Where Agents Live

1. **Intake & Unstructured Extraction Agent (`app/agents/genai.py`)**
   - Parses messy field-agent notes, mandi summaries, and transcripts into structured alternative-data signals (land acres, crop, region, PM-KISAN/DBT verification, turnover, requested loan).
2. **6-Step Underwriting Orchestrator Agent (`app/agents/orchestrator.py`)**
   - Executes an auditable tool pipeline for every applicant:
     1. `Intake & Unstructured Extraction Agent` — normalizes inputs
     2. `verify_identity_and_schemes` — checks centrally governed social security / PM-KISAN & DBT track record
     3. `fetch_agri_climate_context` — pulls regional rainfall, climate risk, and crop yield benchmarks
     4. `run_fraud_anomaly_check` — combines **IsolationForest** multivariate outlier detection with agronomy sanity rules (e.g., declared turnover vs. land × crop ceiling)
     5. `run_credit_scoring_model` — runs calibrated **LightGBM** (`artifacts/lgbm_calibrated.joblib`) + exact **TreeSHAP** (`pred_contrib=True`) to produce a 300–900 credit score, Probability of Default, and policy gate
     6. `GenAI Advisory & Underwriting Synthesis Agent` — generates the Bank Underwriting Memo, Farmer Advisory, and harvest-aligned financial products
3. **AgriCredit Co-Pilot Agent (`app/agents/orchestrator.py`)**
   - Interactive tool-using agent inside the dossier view enabling underwriters/field agents to inspect TreeSHAP drivers, verify fraud triggers, or run live **"What-If" ML simulations** (e.g., adding PMFBY crop insurance or drip irrigation).

## Quickstart

```powershell
# 1. (Optional) Train / refresh ML & anomaly artifacts
python -m app.ml.train

# 2. Run automated tests
python -m pytest -v

# 3. Start the web platform & API
python -m uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser (or `http://127.0.0.1:8000/docs` for Swagger API docs).
