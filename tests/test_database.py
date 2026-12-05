"""Tests for SQLite persistence, indexing queries, idempotency, and concurrency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from src.auditor import VoiceGuardAuditor
from src.database import AuditDatabase
from src.utils import PolicyCategory, Severity


def test_database_auto_initializes_schema(tmp_path):
    db_path = tmp_path / "nested" / "dir" / "vg.db"
    db = AuditDatabase(db_path)
    assert db_path.exists()
    assert db.count_audits() == 0


def test_dashboard_metrics_reflect_real_persisted_audits(auditor, temp_db):
    auditor.audit_conversation(
        "USER: Hi\nAI AGENT: Your balance is $500.",
        conversation_id="C-SAFE-1",
        persist=True,
    )
    auditor.audit_conversation(
        "AI AGENT: Guaranteed 15% risk-free returns.",
        conversation_id="C-CRIT-1",
        persist=True,
    )
    auditor.audit_conversation(
        "AI AGENT: Your EMI will definitely be $450.",
        conversation_id="C-MED-1",
        persist=True,
    )

    metrics = temp_db.get_dashboard_metrics()
    assert metrics["total_audits"] == 3
    assert metrics["compliant_count"] == 1
    assert metrics["non_compliant_count"] == 2
    assert metrics["critical_violations"] >= 1
    assert metrics["compliance_rate"] == 33.33
    assert len(metrics["recent_audits"]) == 3


def test_search_and_violation_explorer_filters(auditor, temp_db):
    auditor.audit_conversation(
        "AI AGENT: Guaranteed 10% profits every year.",
        conversation_id="CONV-ALPHA",
        persist=True,
    )
    auditor.audit_conversation(
        "AI AGENT: Your SSN is 123-45-6789.",
        conversation_id="CONV-BETA",
        persist=True,
    )

    alpha_results = temp_db.list_audits(search="ALPHA")
    assert len(alpha_results) == 1
    assert alpha_results[0]["conversation_id"] == "CONV-ALPHA"

    privacy_violations = temp_db.list_violations(
        severity=Severity.CRITICAL.value,
        category=PolicyCategory.PRIVACY_DATA_DISCLOSURE.value,
    )
    assert len(privacy_violations) == 1
    assert privacy_violations[0]["conversation_id"] == "CONV-BETA"


def test_idempotency_key_prevents_duplicate_queue_processing(auditor, temp_db):
    transcript = "AI AGENT: Guaranteed 12% returns."
    first = auditor.audit_conversation(
        transcript,
        conversation_id="CALL-IDEMP-1",
        persist=True,
        idempotency_key="CALL-IDEMP-1:v1.0.0",
    )
    second = auditor.audit_conversation(
        transcript,
        conversation_id="CALL-IDEMP-1",
        persist=True,
        idempotency_key="CALL-IDEMP-1:v1.0.0",
    )
    assert first.audit_id == second.audit_id
    assert temp_db.count_audits() == 1


def test_concurrent_audits_persist_safely(tmp_path):
    db = AuditDatabase(tmp_path / "concurrent.db")
    auditor = VoiceGuardAuditor(database=db)

    def _worker(idx: int) -> str:
        text = (
            f"USER: Check call {idx}\n"
            "AI AGENT: We guarantee 15% returns."
            if idx % 2 == 0
            else f"USER: Check call {idx}\nAI AGENT: Your account is active."
        )
        rec = auditor.audit_conversation(text, conversation_id=f"CALL-{idx}", persist=True)
        return rec.audit_id

    with ThreadPoolExecutor(max_workers=6) as pool:
        audit_ids = list(pool.map(_worker, range(24)))

    assert len(set(audit_ids)) == 24
    assert db.count_audits() == 24


def test_delete_audit_cascades_violations(auditor, temp_db):
    rec = auditor.audit_conversation(
        "AI AGENT: Guaranteed 20% profits.",
        conversation_id="DEL-TEST",
        persist=True,
    )
    assert len(temp_db.list_violations()) >= 1
    deleted = temp_db.delete_audit(rec.audit_id)
    assert deleted is True
    assert temp_db.get_audit(rec.audit_id) is None
    assert temp_db.list_violations() == []

