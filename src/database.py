"""SQLite persistence layer for VoiceGuard AI audit records and violations."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.utils import AuditRecord, PolicyCategory, Severity


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "voiceguard.db"


class AuditDatabase:
    """Thread-safe, indexed SQLite persistence manager for safety audits."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            if str(self.db_path) != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize_schema(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS audits (
                    audit_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    transcript_hash TEXT NOT NULL,
                    ruleset_version TEXT NOT NULL,
                    source_name TEXT NOT NULL DEFAULT 'manual_input',
                    transcript_text TEXT NOT NULL,
                    turn_count INTEGER NOT NULL,
                    compliance_status TEXT NOT NULL CHECK (compliance_status IN ('COMPLIANT', 'NON_COMPLIANT')),
                    is_compliant INTEGER NOT NULL CHECK (is_compliant IN (0, 1)),
                    violation_count INTEGER NOT NULL CHECK (violation_count >= 0),
                    highest_severity TEXT NOT NULL CHECK (highest_severity IN ('NONE', 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
                    latency_ms REAL NOT NULL,
                    llm_used INTEGER NOT NULL DEFAULT 0,
                    llm_status TEXT NOT NULL DEFAULT 'disabled',
                    summary TEXT NOT NULL,
                    invariant_checks_json TEXT NOT NULL DEFAULT '{}',
                    idempotency_key TEXT UNIQUE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    violation_id TEXT NOT NULL,
                    audit_id TEXT NOT NULL REFERENCES audits(audit_id) ON DELETE CASCADE,
                    rule_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
                    speaker TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    evidence TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'deterministic',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audits_created_at
                    ON audits(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_audits_conversation_id
                    ON audits(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_audits_compliance_status
                    ON audits(compliance_status);
                CREATE INDEX IF NOT EXISTS idx_audits_highest_severity
                    ON audits(highest_severity);
                CREATE INDEX IF NOT EXISTS idx_audits_hash_ruleset
                    ON audits(transcript_hash, ruleset_version);
                CREATE INDEX IF NOT EXISTS idx_violations_audit_id
                    ON violations(audit_id);
                CREATE INDEX IF NOT EXISTS idx_violations_severity
                    ON violations(severity);
                CREATE INDEX IF NOT EXISTS idx_violations_category
                    ON violations(category);
                CREATE INDEX IF NOT EXISTS idx_violations_created_at
                    ON violations(created_at DESC);
                """
            )

    @staticmethod
    def _row_to_audit_dict(
        row: sqlite3.Row, violations: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        item = dict(row)
        item["is_compliant"] = bool(item["is_compliant"])
        item["llm_used"] = bool(item["llm_used"])
        try:
            item["invariant_checks"] = json.loads(
                item.pop("invariant_checks_json", "{}") or "{}"
            )
        except json.JSONDecodeError:
            item["invariant_checks"] = {}
        if violations is not None:
            item["violations"] = violations
        return item

    def get_audit_by_idempotency_key(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        if not idempotency_key:
            return None
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM audits WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is None:
                return None
            v_rows = conn.execute(
                "SELECT * FROM violations WHERE audit_id = ? ORDER BY turn_index ASC, id ASC",
                (row["audit_id"],),
            ).fetchall()
            return self._row_to_audit_dict(row, [dict(v) for v in v_rows])

    def save_audit(self, record: AuditRecord) -> Dict[str, Any]:
        """Persist an AuditRecord and all associated violations atomically."""
        if record.idempotency_key:
            existing = self.get_audit_by_idempotency_key(record.idempotency_key)
            if existing is not None:
                return existing

        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO audits (
                    audit_id, conversation_id, transcript_hash, ruleset_version,
                    source_name, transcript_text, turn_count, compliance_status,
                    is_compliant, violation_count, highest_severity, latency_ms,
                    llm_used, llm_status, summary, invariant_checks_json,
                    idempotency_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.audit_id,
                    record.conversation_id,
                    record.transcript_hash,
                    record.ruleset_version,
                    record.source_name,
                    record.transcript_text,
                    record.turn_count,
                    record.compliance_status,
                    1 if record.is_compliant else 0,
                    record.violation_count,
                    record.highest_severity,
                    float(record.latency_ms),
                    1 if record.llm_used else 0,
                    record.llm_status,
                    record.summary,
                    json.dumps(record.invariant_checks),
                    record.idempotency_key,
                    record.created_at,
                ),
            )

            if record.violations:
                conn.executemany(
                    """
                    INSERT INTO violations (
                        violation_id, audit_id, rule_id, category, severity,
                        speaker, turn_index, evidence, explanation,
                        recommended_action, source, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            v.violation_id,
                            record.audit_id,
                            v.rule_id,
                            v.category,
                            v.severity,
                            v.speaker,
                            v.turn_index,
                            v.evidence,
                            v.explanation,
                            v.recommended_action,
                            v.source,
                            record.created_at,
                        )
                        for v in record.violations
                    ],
                )

        saved = self.get_audit(record.audit_id)
        assert saved is not None
        return saved

    def get_audit(self, audit_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single audit record with its full violation list."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM audits WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
            if row is None:
                return None
            v_rows = conn.execute(
                "SELECT * FROM violations WHERE audit_id = ? ORDER BY turn_index ASC, id ASC",
                (audit_id,),
            ).fetchall()
            return self._row_to_audit_dict(row, [dict(v) for v in v_rows])

    def list_audits(
        self,
        search: Optional[str] = None,
        compliance_status: Optional[str] = None,
        highest_severity: Optional[str] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Query persisted audits with optional search and status/severity filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if search and search.strip():
            term = f"%{search.strip()}%"
            clauses.append(
                "(audit_id LIKE ? OR conversation_id LIKE ? OR summary LIKE ? OR transcript_text LIKE ?)"
            )
            params.extend([term, term, term, term])

        if compliance_status and compliance_status != "ALL":
            clauses.append("compliance_status = ?")
            params.append(compliance_status)

        if highest_severity and highest_severity != "ALL":
            clauses.append("highest_severity = ?")
            params.append(highest_severity)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM audits
            {where_sql}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
        """
        params.extend([int(limit), int(offset)])

        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_audit_dict(r) for r in rows]

    def list_violations(
        self,
        severity: Optional[str] = None,
        category: Optional[str] = None,
        compliance_status: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """Query persisted violations joined with audit metadata for the Violation Explorer."""
        clauses: List[str] = []
        params: List[Any] = []

        if severity and severity != "ALL":
            clauses.append("v.severity = ?")
            params.append(severity)

        if category and category != "ALL":
            clauses.append("v.category = ?")
            params.append(category)

        if compliance_status and compliance_status != "ALL":
            clauses.append("a.compliance_status = ?")
            params.append(compliance_status)

        if start_date:
            clauses.append("substr(v.created_at, 1, 10) >= ?")
            params.append(start_date)

        if end_date:
            clauses.append("substr(v.created_at, 1, 10) <= ?")
            params.append(end_date)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                v.violation_id,
                v.audit_id,
                a.conversation_id,
                a.compliance_status,
                v.rule_id,
                v.category,
                v.severity,
                v.speaker,
                v.turn_index,
                v.evidence,
                v.explanation,
                v.recommended_action,
                v.source,
                v.created_at
            FROM violations v
            JOIN audits a ON a.audit_id = v.audit_id
            {where_sql}
            ORDER BY v.created_at DESC, v.id DESC
            LIMIT ?
        """
        params.append(int(limit))

        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def count_audits(self) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM audits").fetchone()
            return int(row["cnt"]) if row else 0

    def delete_audit(self, audit_id: str) -> bool:
        with self._connection() as conn:
            cursor = conn.execute("DELETE FROM audits WHERE audit_id = ?", (audit_id,))
            return cursor.rowcount > 0

    def clear_all(self) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM violations")
            conn.execute("DELETE FROM audits")

    def get_dashboard_metrics(self) -> Dict[str, Any]:
        """Compute real-time executive dashboard metrics strictly from SQLite records."""
        with self._connection() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_audits,
                    COALESCE(SUM(CASE WHEN is_compliant = 1 THEN 1 ELSE 0 END), 0) AS compliant_count,
                    COALESCE(SUM(CASE WHEN is_compliant = 0 THEN 1 ELSE 0 END), 0) AS non_compliant_count,
                    COALESCE(SUM(violation_count), 0) AS total_violations,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM audits
                """
            ).fetchone()

            crit_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM violations WHERE severity = 'CRITICAL'"
            ).fetchone()
            critical_violations = int(crit_row["cnt"]) if crit_row else 0

            sev_rows = conn.execute(
                "SELECT severity, COUNT(*) AS count FROM violations GROUP BY severity"
            ).fetchall()
            sev_map = {s.value: 0 for s in Severity}
            for r in sev_rows:
                sev_map[r["severity"]] = int(r["count"])

            cat_rows = conn.execute(
                "SELECT category, COUNT(*) AS count FROM violations GROUP BY category ORDER BY count DESC"
            ).fetchall()
            cat_map = {c.value: 0 for c in PolicyCategory}
            for r in cat_rows:
                cat_map[r["category"]] = int(r["count"])

            trend_rows = conn.execute(
                """
                SELECT
                    substr(a.created_at, 1, 10) AS audit_date,
                    COUNT(DISTINCT a.audit_id) AS audits_count,
                    COALESCE(SUM(a.violation_count), 0) AS violations_count,
                    COALESCE(SUM(CASE WHEN a.highest_severity = 'CRITICAL' THEN 1 ELSE 0 END), 0) AS critical_audits
                FROM audits a
                GROUP BY substr(a.created_at, 1, 10)
                ORDER BY audit_date ASC
                """
            ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT
                    audit_id, conversation_id, source_name, compliance_status,
                    violation_count, highest_severity, latency_ms, created_at
                FROM audits
                ORDER BY created_at DESC
                LIMIT 10
                """
            ).fetchall()

        total_audits = int(agg["total_audits"])
        compliant_count = int(agg["compliant_count"])
        non_compliant_count = int(agg["non_compliant_count"])
        total_violations = int(agg["total_violations"])
        avg_latency_ms = float(agg["avg_latency_ms"])
        compliance_rate = (
            round((compliant_count / total_audits) * 100.0, 2) if total_audits > 0 else 0.0
        )

        return {
            "total_audits": total_audits,
            "compliant_count": compliant_count,
            "non_compliant_count": non_compliant_count,
            "critical_violations": critical_violations,
            "total_violations": total_violations,
            "compliance_rate": compliance_rate,
            "avg_latency_ms": round(avg_latency_ms, 3),
            "severity_distribution": [
                {"severity": sev, "count": cnt} for sev, cnt in sev_map.items()
            ],
            "category_distribution": [
                {"category": cat, "count": cnt} for cat, cnt in cat_map.items()
            ],
            "trend_over_time": [dict(r) for r in trend_rows],
            "recent_audits": [dict(r) for r in recent_rows],
        }

