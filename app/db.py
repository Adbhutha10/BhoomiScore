"""SQLite persistence layer for farmer evaluations and underwriter audit actions."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas import EvaluationResult, UnderwriterActionRequest


class ApplicationStore:
    """Thread-safe SQLite store for KisanCredit AI dossiers and officer decisions."""

    def __init__(self, db_path: str | Path = "data/kisancredit.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS applications (
                    application_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    farmer_name TEXT NOT NULL,
                    region TEXT NOT NULL,
                    credit_score INTEGER NOT NULL,
                    risk_tier TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    fraud_risk_level TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    officer_action_json TEXT
                )
                """
            )
            conn.commit()

    def save_evaluation(self, result: EvaluationResult) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO applications (
                    application_id, created_at, farmer_name, region,
                    credit_score, risk_tier, decision, fraud_risk_level,
                    payload_json, officer_action_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    result.application_id,
                    result.created_at.isoformat(),
                    result.farmer_name,
                    result.region,
                    result.credit_score,
                    result.risk_tier,
                    result.decision,
                    result.fraud_check.fraud_risk_level,
                    result.model_dump_json(),
                ),
            )
            conn.commit()

    def get_evaluation(self, application_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, officer_action_json FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            if not row:
                return None
            data = json.loads(row["payload_json"])
            data["officer_action"] = (
                json.loads(row["officer_action_json"]) if row["officer_action_json"] else None
            )
            return data

    def list_evaluations(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT application_id, created_at, farmer_name, region,
                       credit_score, risk_tier, decision, fraud_risk_level,
                       payload_json, officer_action_json
                FROM applications
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            items: list[dict[str, Any]] = []
            for r in rows:
                payload = json.loads(r["payload_json"])
                norm = payload.get("normalized_input") or {}
                items.append(
                    {
                        "application_id": r["application_id"],
                        "created_at": r["created_at"],
                        "farmer_name": r["farmer_name"],
                        "region": r["region"],
                        "primary_crop": payload.get("primary_crop"),
                        "land_acres": norm.get("land_acres"),
                        "requested_loan_inr": payload.get("requested_loan_inr"),
                        "recommended_credit_limit_inr": payload.get("recommended_credit_limit_inr"),
                        "credit_score": r["credit_score"],
                        "risk_tier": r["risk_tier"],
                        "decision": r["decision"],
                        "fraud_risk_level": r["fraud_risk_level"],
                        "officer_action": (
                            json.loads(r["officer_action_json"]) if r["officer_action_json"] else None
                        ),
                    }
                )
            return items

    def delete_evaluation(self, application_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM applications WHERE application_id = ?",
                (application_id,),
            )
            conn.commit()
            return cur.rowcount > 0

    def save_officer_action(
        self, application_id: str, action: UnderwriterActionRequest
    ) -> dict[str, Any] | None:
        record = {
            "officer_name": action.officer_name,
            "final_decision": action.final_decision,
            "approved_amount_inr": action.approved_amount_inr,
            "notes": action.notes,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE applications SET officer_action_json = ? WHERE application_id = ?",
                (json.dumps(record), application_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        return record

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM applications").fetchone()
            return int(row["cnt"]) if row else 0
