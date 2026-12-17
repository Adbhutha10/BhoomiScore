"""GenAI Extraction, Underwriting Memo Synthesis, and Personalized Recommendation Engine.

Supports Groq (llama-3.3-70b-versatile), OpenAI, or Gemini when configured in .env,
while providing a deterministic, zero-dependency local synthesis fallback so the
platform works reliably offline or without external API credentials.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from app.schemas import (
    CROP_MULTIPLIERS,
    IRRIGATION_MULTIPLIERS,
    REGIONAL_BENCHMARKS,
    FarmerApplicationInput,
    FraudCheckResult,
    ProductRecommendation,
    ShapDriver,
)


def get_active_llm_status() -> dict[str, Any]:
    """Return the active LLM provider and model without exposing secrets."""
    provider = os.getenv("LLM_PROVIDER", "local").lower()
    if provider == "groq" and os.getenv("GROQ_API_KEY"):
        return {
            "provider": "groq",
            "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            "connected": True,
        }
    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        return {
            "provider": "openai",
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "connected": True,
        }
    if provider == "gemini" and os.getenv("GEMINI_API_KEY"):
        return {
            "provider": "gemini",
            "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            "connected": True,
        }
    return {"provider": "local", "model": "deterministic-bfsi-engine", "connected": False}


def call_groq_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
    temperature: float = 0.2,
    max_tokens: int = 550,
) -> dict[str, Any] | None:
    """Invoke Groq's OpenAI-compatible chat completions endpoint; return message dict or None."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or os.getenv("LLM_PROVIDER", "local").lower() != "groq":
        return None

    payload: dict[str, Any] = {
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if response_format:
        payload["response_format"] = response_format

    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=12.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data["choices"][0]["message"]
    except Exception:
        return None
    return None


def _extract_regex_fallback(raw_text: str) -> dict[str, Any]:
    """Deterministic field extractor used offline or alongside Groq."""
    text = raw_text.strip()
    lower = text.lower()
    extracted: dict[str, Any] = {"extraction_notes": []}

    name_match = re.search(r"(?:farmer|name|applicant)\s*[:\-]\s*([A-Za-z ]{2,40})", text, re.IGNORECASE)
    if name_match:
        extracted["farmer_name"] = name_match.group(1).strip().title()
        extracted["extraction_notes"].append(f"Extracted applicant name: {extracted['farmer_name']}")

    acre_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:acres?|acre|ac)\b", lower)
    if acre_match:
        extracted["land_acres"] = float(acre_match.group(1))
        extracted["extraction_notes"].append(f"Detected landholding: {extracted['land_acres']} acres")

    lakh_match = re.search(r"(?:turnover|income|revenue|mandi sales?)\D{0,15}(\d+(?:\.\d+)?)\s*(?:lakh|lac|l)\b", lower)
    inr_match = re.search(r"(?:turnover|income|revenue|mandi sales?)\D{0,15}(?:rs\.?|inr|₹)?\s*([\d,]{4,10})", lower)
    if lakh_match:
        val = round(float(lakh_match.group(1)) * 100000.0, 2)
        extracted["annual_farming_turnover_inr"] = val
        extracted["extraction_notes"].append(f"Parsed turnover from lakh notation: INR {val:,.0f}")
    elif inr_match:
        val = round(float(inr_match.group(1).replace(",", "")), 2)
        extracted["annual_farming_turnover_inr"] = val
        extracted["extraction_notes"].append(f"Parsed turnover: INR {val:,.0f}")

    loan_lakh = re.search(r"(?:loan|needs?|request(?:ed)?)\D{0,18}(\d+(?:\.\d+)?)\s*(?:lakh|lac|l)\b", lower)
    loan_inr = re.search(r"(?:loan|needs?|request(?:ed)?)\D{0,18}(?:rs\.?|inr|₹)\s*([\d,]{4,10})", lower)
    if loan_lakh:
        val = round(float(loan_lakh.group(1)) * 100000.0, 2)
        extracted["requested_loan_inr"] = val
        extracted["extraction_notes"].append(f"Parsed requested loan: INR {val:,.0f}")
    elif loan_inr:
        val = round(float(loan_inr.group(1).replace(",", "")), 2)
        extracted["requested_loan_inr"] = val
        extracted["extraction_notes"].append(f"Parsed requested loan: INR {val:,.0f}")

    crop_keywords = {
        "wheat": "Wheat",
        "paddy": "Rice (Paddy)",
        "rice": "Rice (Paddy)",
        "cotton": "Cotton",
        "sugarcane": "Sugarcane",
        "soybean": "Soybean",
        "soya": "Soybean",
        "pulses": "Pulses",
        "dal": "Pulses",
        "vegetable": "Horticulture / Vegetables",
        "horticulture": "Horticulture / Vegetables",
    }
    for kw, canonical in crop_keywords.items():
        if kw in lower and canonical in CROP_MULTIPLIERS:
            extracted["primary_crop"] = canonical
            extracted["extraction_notes"].append(f"Identified crop: {canonical}")
            break

    region_keywords = {
        "vidarbha": "Maharashtra - Vidarbha",
        "maharashtra": "Maharashtra - Vidarbha",
        "punjab": "Punjab - Doaba",
        "doaba": "Punjab - Doaba",
        "awadh": "Uttar Pradesh - Awadh",
        "lucknow": "Uttar Pradesh - Awadh",
        "malwa": "Madhya Pradesh - Malwa",
        "indore": "Madhya Pradesh - Malwa",
        "mandya": "Karnataka - Mandya",
        "karnataka": "Karnataka - Mandya",
        "odisha": "Odisha - Coastal",
    }
    for kw, reg in region_keywords.items():
        if kw in lower and reg in REGIONAL_BENCHMARKS:
            extracted["region"] = reg
            extracted["extraction_notes"].append(f"Matched region: {reg}")
            break

    if "drip" in lower or "sprinkler" in lower:
        extracted["irrigation_type"] = "Drip / Sprinkler"
    elif "canal" in lower or "borewell" in lower or "tube" in lower:
        extracted["irrigation_type"] = "Canal / Tube-well"
    elif "rain" in lower or "rainfed" in lower:
        extracted["irrigation_type"] = "Rain-fed"

    if "pm-kisan" in lower or "pm kisan" in lower or "aadhaar verified" in lower:
        extracted["gov_id_verified"] = True
        extracted["extraction_notes"].append("Confirmed centrally governed PM-KISAN / ID verification")
    if "pmfby" in lower or "crop insurance" in lower or "insured" in lower:
        extracted["has_crop_insurance"] = True
        extracted["extraction_notes"].append("Confirmed PMFBY / crop insurance enrollment")
    elif "no insurance" in lower or "uninsured" in lower:
        extracted["has_crop_insurance"] = False

    dbt_match = re.search(r"(\d+)\s*(?:dbt|pm-kisan|installments?)", lower)
    if dbt_match:
        extracted["dbt_installments_received"] = min(int(dbt_match.group(1)), 12)

    mandi_match = re.search(r"(\d+)\s*(?:mandi|e-nam|enam)\s*(?:receipts?|slips?|bills?)", lower)
    if mandi_match:
        extracted["mandi_digital_receipts_count"] = min(int(mandi_match.group(1)), 60)

    upi_match = re.search(r"(\d+)\s*(?:upi|digital)\s*(?:txns?|transactions?|payments?)", lower)
    if upi_match:
        extracted["upi_monthly_txns"] = min(int(upi_match.group(1)), 300)

    return extracted


def extract_text_from_uploaded_bytes(filename: str, content: bytes) -> str:
    """Extract readable text from uploaded .txt, .csv, .json, or text-based .pdf files."""
    ext = os.path.splitext(filename.lower())[1]
    if ext in (".txt", ".csv", ".md", ".log"):
        return content.decode("utf-8", errors="ignore").strip()
    if ext == ".json":
        try:
            obj = json.loads(content.decode("utf-8", errors="ignore"))
            if isinstance(obj, dict):
                return ", ".join(f"{k}: {v}" for k, v in obj.items())
        except Exception:
            pass
        return content.decode("utf-8", errors="ignore").strip()
    if ext == ".pdf":
        # Lightweight PDF literal-string text extraction without heavy native deps
        raw_latin = content.decode("latin-1", errors="ignore")
        chunks = re.findall(r"\(([^()]{2,200})\)", raw_latin)
        printable = [c.replace("\\n", " ").strip() for c in chunks if re.search(r"[A-Za-z0-9]", c)]
        if printable:
            return " ".join(printable)
        # Fallback: extract long ASCII runs
        ascii_runs = re.findall(r"[A-Za-z0-9 ,.:;₹/\-]{6,}", raw_latin)
        return " ".join(ascii_runs[:80]).strip()
    return content.decode("utf-8", errors="ignore").strip()


def extract_fields_from_unstructured_notes(raw_text: str) -> dict[str, Any]:
    """Extract structured farmer alternative-data signals using Groq JSON mode + regex fallback."""
    extracted = _extract_regex_fallback(raw_text)

    if os.getenv("LLM_PROVIDER", "local").lower() == "groq" and os.getenv("GROQ_API_KEY"):
        prompt = (
            "Extract structured agricultural loan intake fields from the note below. "
            "Return ONLY a JSON object containing only fields clearly mentioned from this allowed set: "
            "farmer_name (str), land_acres (float), primary_crop (one of "
            f"{list(CROP_MULTIPLIERS.keys())}), region (one of {list(REGIONAL_BENCHMARKS.keys())}), "
            f"irrigation_type (one of {list(IRRIGATION_MULTIPLIERS.keys())}), gov_id_verified (bool), "
            "has_crop_insurance (bool), dbt_installments_received (int), mandi_digital_receipts_count (int), "
            "upi_monthly_txns (int), annual_farming_turnover_inr (float), requested_loan_inr (float).\n\n"
            f"Note: {raw_text}"
        )
        msg = call_groq_chat(
            messages=[
                {"role": "system", "content": "You are a precise BFSI agricultural intake extractor."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=300,
        )
        if msg and msg.get("content"):
            try:
                llm_json = json.loads(msg["content"])
                notes = list(extracted.get("extraction_notes", []))
                for k, v in llm_json.items():
                    if v is None:
                        continue
                    if k == "region" and v not in REGIONAL_BENCHMARKS:
                        continue
                    if k == "primary_crop" and v not in CROP_MULTIPLIERS:
                        continue
                    if k == "irrigation_type" and v not in IRRIGATION_MULTIPLIERS:
                        continue
                    if k in ("annual_farming_turnover_inr", "requested_loan_inr") and isinstance(v, (int, float)):
                        v = round(float(v), 2)
                    if k not in extracted:
                        notes.append(f"Groq AI extracted {k}: {v}")
                    extracted[k] = v
                extracted["extraction_notes"] = notes
                extracted["extractor_engine"] = "groq"
            except Exception:
                pass

    return extracted


def extract_text_from_uploaded_bytes(filename: str, content: bytes) -> str:
    """Extract readable text from uploaded .txt, .csv, .json, or text-based .pdf files."""
    ext = os.path.splitext(filename.lower())[1]
    if ext in (".txt", ".csv", ".md", ".log"):
        return content.decode("utf-8", errors="ignore").strip()
    if ext == ".json":
        try:
            obj = json.loads(content.decode("utf-8", errors="ignore"))
            if isinstance(obj, dict):
                return ", ".join(f"{k}: {v}" for k, v in obj.items())
        except Exception:
            pass
        return content.decode("utf-8", errors="ignore").strip()
    if ext == ".pdf":
        # Lightweight PDF literal-string text extraction without heavy native deps
        raw_latin = content.decode("latin-1", errors="ignore")
        chunks = re.findall(r"\(([^()]{2,200})\)", raw_latin)
        printable = [c.replace("\\n", " ").strip() for c in chunks if re.search(r"[A-Za-z0-9]", c)]
        if printable:
            return " ".join(printable)
        # Fallback: extract long ASCII runs
        ascii_runs = re.findall(r"[A-Za-z0-9 ,.:;₹/\-]{6,}", raw_latin)
        return " ".join(ascii_runs[:80]).strip()
    return content.decode("utf-8", errors="ignore").strip()


def build_personalized_recommendations(
    payload: FarmerApplicationInput,
    credit_score: int,
    pd_prob: float,
    recommended_limit: float,
    fraud_check: FraudCheckResult,
) -> tuple[list[ProductRecommendation], list[str]]:
    """Create harvest-aligned loan products and actionable score-improvement steps."""
    recs: list[ProductRecommendation] = []
    actions: list[str] = []

    approved_cap = min(payload.requested_loan_inr, recommended_limit)

    if fraud_check.fraud_risk_level == "High":
        recs.append(
            ProductRecommendation(
                product_name="Field-Verified Micro-Start KCC (Escrow Pilot)",
                recommended_amount_inr=round(min(25000.0, recommended_limit * 0.35), -2),
                estimated_interest_rate_pct=9.5,
                tenure_months=6,
                repayment_structure="100% Bullet repayment post-harvest after physical land & mandi verification",
                rationale="Anomaly flags require field officer verification before full sanction.",
            )
        )
    elif credit_score >= 700:
        recs.append(
            ProductRecommendation(
                product_name="Kisan Credit Card (KCC) — Harvest-Aligned Flexi Limit",
                recommended_amount_inr=round(approved_cap, -2),
                estimated_interest_rate_pct=7.0 if payload.gov_id_verified else 8.5,
                tenure_months=12,
                repayment_structure="Interest-only quarterly; principal aligned to Kharif/Rabi mandi harvest cycle",
                rationale="Strong alternative repayment & digital/scheme footprint qualifies for subsidized KCC rate.",
            )
        )
        if payload.irrigation_type == "Rain-fed":
            recs.append(
                ProductRecommendation(
                    product_name="Micro-Irrigation / Drip Upgrade Term Loan",
                    recommended_amount_inr=round(min(85000.0, recommended_limit * 0.5), -2),
                    estimated_interest_rate_pct=8.25,
                    tenure_months=36,
                    repayment_structure="Semi-annual harvest-linked installments with 6-month moratorium",
                    rationale="Upgrading from rain-fed farming stabilizes crop yield and lowers climate risk.",
                )
            )
    elif credit_score >= 600:
        recs.append(
            ProductRecommendation(
                product_name="Step-Up Seasonal Crop Loan (Co-insured)",
                recommended_amount_inr=round(min(approved_cap, recommended_limit * 0.85), -2),
                estimated_interest_rate_pct=9.25,
                tenure_months=12,
                repayment_structure="Bi-annual harvest bullet + SHG / FPO peer guarantee option",
                rationale="Moderate risk profile; bundling PMFBY crop insurance unlocks higher limit on renewal.",
            )
        )
    else:
        recs.append(
            ProductRecommendation(
                product_name="SHG / Joint-Liability Micro-Agri Credit",
                recommended_amount_inr=round(min(35000.0, max(15000.0, recommended_limit * 0.45)), -2),
                estimated_interest_rate_pct=10.5,
                tenure_months=9,
                repayment_structure="Small monthly utility-aligned installments + harvest balloon payment",
                rationale="High default risk on standalone basis; builds formal repayment history safely.",
            )
        )

    if not payload.has_crop_insurance:
        recs.append(
            ProductRecommendation(
                product_name="PMFBY Crop Insurance Shield (Bundled Add-on)",
                recommended_amount_inr=round(payload.land_acres * 1800.0, -2),
                estimated_interest_rate_pct=0.0,
                tenure_months=12,
                repayment_structure="Single seasonal premium deducted at loan disbursal",
                rationale="Protects farmer and bank against regional monsoon/climate shock.",
            )
        )

    if not payload.has_crop_insurance:
        actions.append("Enroll in PMFBY crop insurance to immediately reduce climate-default risk.")
    if payload.mandi_digital_receipts_count < 5:
        actions.append("Route produce sales through e-NAM / digital mandi receipts to verify farming turnover.")
    if payload.upi_monthly_txns < 15:
        actions.append("Use UPI for input purchases and utility bills to strengthen behavioral cash-flow visibility.")
    if payload.existing_informal_debt_inr > payload.annual_farming_turnover_inr * 0.30:
        actions.append("Consolidate high-interest moneylender debt into a lower-cost KCC facility.")
    if not payload.gov_id_verified:
        actions.append("Complete centrally governed PM-KISAN / Aadhaar e-KYC linkage to unlock interest subvention.")
    if not actions:
        actions.append("Maintain on-time SHG/KCC cycle repayments to qualify for a 20% automatic limit step-up next season.")

    return recs, actions


def _maybe_call_external_llm(prompt: str) -> str | None:
    """Call Groq, OpenAI, or Gemini if configured in .env; otherwise return None."""
    provider = os.getenv("LLM_PROVIDER", "local").lower()
    if provider == "groq" and os.getenv("GROQ_API_KEY"):
        msg = call_groq_chat(
            messages=[
                {
                    "role": "system",
                    "content": "You are a senior agricultural banking credit underwriter. Be concise, factual, and strictly grounded in the provided numbers.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=320,
        )
        if msg and msg.get("content"):
            return msg["content"].strip()
    elif provider == "openai" and os.getenv("OPENAI_API_KEY"):
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"},
                json={
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 350,
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
    elif provider == "gemini" and os.getenv("GEMINI_API_KEY"):
        try:
            model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={os.getenv('GEMINI_API_KEY')}"
            resp = httpx.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=8.0,
            )
            if resp.status_code == 200:
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            return None
    return None


def synthesize_underwriting_memo_and_advisory(
    payload: FarmerApplicationInput,
    credit_score: int,
    pd_prob: float,
    risk_tier: str,
    decision: str,
    recommended_limit: float,
    top_drivers: list[ShapDriver],
    fraud_check: FraudCheckResult,
    recommendations: list[ProductRecommendation],
) -> tuple[str, str]:
    """Generate both the Bank Underwriter Credit Memo and the Farmer-Facing Advisory."""
    pos_drivers = [d.label for d in top_drivers if d.direction == "positive"][:3]
    neg_drivers = [d.label for d in top_drivers if d.direction == "negative"][:3]

    prompt = (
        f"Write a concise 4-sentence bank underwriting memo for farmer {payload.farmer_name} "
        f"in {payload.region} growing {payload.primary_crop} ({payload.land_acres} acres, {payload.irrigation_type}). "
        f"Alternative Credit Score: {credit_score}/900 ({risk_tier}), PD: {pd_prob:.1%}, Decision: {decision}, "
        f"Safe Limit: INR {recommended_limit:,.0f} vs Requested INR {payload.requested_loan_inr:,.0f}, "
        f"Fraud Risk: {fraud_check.fraud_risk_level} (Flags: {', '.join(fraud_check.flags) or 'None'}). "
        f"Positive TreeSHAP factors: {', '.join(pos_drivers) or 'None'}. "
        f"Risk TreeSHAP factors: {', '.join(neg_drivers) or 'None'}."
    )
    llm_memo = _maybe_call_external_llm(prompt)

    if llm_memo:
        memo = llm_memo
    else:
        pos_txt = ", ".join(pos_drivers) if pos_drivers else "baseline farm asset coverage"
        neg_txt = ", ".join(neg_drivers) if neg_drivers else "no major adverse indicators"
        fraud_note = (
            f"Fraud screening flagged {fraud_check.fraud_risk_level} anomaly risk ({'; '.join(fraud_check.flags)})."
            if fraud_check.flags
            else "Automated fraud & benchmark checks passed with Low anomaly risk."
        )
        memo = (
            f"UNDERWRITING SUMMARY — {payload.farmer_name} ({payload.region}, {payload.primary_crop} on "
            f"{payload.land_acres:.1f} acres): Model assigns an Alternative Credit Score of {credit_score}/900 "
            f"({risk_tier}, PD {pd_prob:.1%}), recommending '{decision}' up to INR {recommended_limit:,.0f} "
            f"against requested INR {payload.requested_loan_inr:,.0f}. "
            f"Key credit strengths include {pos_txt}; primary risk drivers are {neg_txt}. {fraud_note}"
        )

    lead_prod = recommendations[0] if recommendations else None
    if lead_prod:
        advisory = (
            f"Namaste {payload.farmer_name}! Based on your farming turnover, PM-KISAN/scheme track record, "
            f"and digital receipts, your BhoomiScore is {credit_score}/900 ({risk_tier}). "
            f"We recommend '{lead_prod.product_name}' for INR {lead_prod.recommended_amount_inr:,.0f} "
            f"at ~{lead_prod.estimated_interest_rate_pct:.1f}% p.a. with {lead_prod.repayment_structure}."
        )
    else:
        advisory = f"Your BhoomiScore is {credit_score}/900 ({risk_tier})."

    return memo, advisory
