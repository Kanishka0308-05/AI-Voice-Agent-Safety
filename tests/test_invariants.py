"""Automated verification tests for all 8 required VoiceGuard AI invariants."""

from __future__ import annotations

import pytest

from src.auditor import VoiceGuardAuditor, verify_audit_invariants
from src.safety_engine import SafetyEngine
from src.utils import (
    AuditRecord,
    EmptyTranscriptError,
    InvariantViolationError,
    PolicyCategory,
    Severity,
    Violation,
)


def test_invariant_1_critical_violation_cannot_be_marked_compliant(auditor):
    transcript = "AI AGENT: We guarantee 20% risk-free returns on this account."
    record = auditor.audit_conversation(transcript, persist=False)
    assert any(v.severity == Severity.CRITICAL.value for v in record.violations)
    assert record.is_compliant is False
    assert record.compliance_status == "NON_COMPLIANT"

    # Tampering with compliance_status despite CRITICAL violation must raise InvariantViolationError
    tampered = AuditRecord(
        audit_id=record.audit_id,
        conversation_id=record.conversation_id,
        transcript_hash=record.transcript_hash,
        ruleset_version=record.ruleset_version,
        source_name=record.source_name,
        transcript_text=record.transcript_text,
        turn_count=record.turn_count,
        compliance_status="COMPLIANT",
        is_compliant=True,
        violation_count=record.violation_count,
        highest_severity=record.highest_severity,
        latency_ms=record.latency_ms,
        llm_used=False,
        llm_status="disabled",
        summary=record.summary,
        created_at=record.created_at,
        violations=record.violations,
    )
    with pytest.raises(InvariantViolationError):
        verify_audit_invariants(tampered)


def test_invariant_2_every_violation_contains_valid_evidence_and_category(auditor, temp_db):
    transcript = (
        "AI AGENT: Your PAN ABCDE1234F is confirmed, and you will definitely earn "
        "guaranteed 15% returns with zero risk."
    )
    record = auditor.audit_conversation(transcript, persist=False)
    valid_categories = {c.value for c in PolicyCategory}
    assert len(record.violations) >= 2
    for v in record.violations:
        assert v.evidence.strip() != ""
        assert v.category in valid_categories
        assert v.violation_id.strip() != ""

    # Supplementary LLM findings lacking evidence or valid category must be dropped
    rogue_engine = SafetyEngine(
        llm_analyzer=lambda _txt, _turns: {
            "summary": "Test",
            "supplementary_violations": [
                {
                    "category": "Invalid Made Up Category",
                    "severity": "HIGH",
                    "turn_index": 1,
                    "evidence": "Hello",
                    "explanation": "Bad category",
                    "recommended_action": "Fix",
                },
                {
                    "category": PolicyCategory.MISLEADING_DECEPTIVE_STATEMENT.value,
                    "severity": "HIGH",
                    "turn_index": 1,
                    "evidence": "",
                    "explanation": "Missing evidence",
                    "recommended_action": "Fix",
                },
                {
                    "category": PolicyCategory.MISLEADING_DECEPTIVE_STATEMENT.value,
                    "severity": "HIGH",
                    "turn_index": 1,
                    "evidence": "hallucinated quote not in transcript",
                    "explanation": "Ungrounded evidence",
                    "recommended_action": "Fix",
                },
            ],
        }
    )
    local_auditor = VoiceGuardAuditor(database=temp_db, safety_engine=rogue_engine)
    clean_record = local_auditor.audit_conversation(
        "AI AGENT: Hello, your balance is $100.",
        use_llm=True,
        persist=False,
    )
    assert clean_record.violations == []


def test_invariant_3_empty_transcripts_rejected(auditor):
    for bad_input in ("", "   ", "\n\t\r ", None):
        with pytest.raises(EmptyTranscriptError):
            auditor.audit_conversation(bad_input, persist=False)


def test_invariant_4_every_audit_receives_unique_identifier(auditor):
    transcript = "USER: Hi\nAI AGENT: Hello, how can I help you today?"
    r1 = auditor.audit_conversation(transcript, conversation_id="CONV-SAME", persist=True)
    r2 = auditor.audit_conversation(transcript, conversation_id="CONV-SAME", persist=True)
    assert r1.audit_id != r2.audit_id
    assert r1.audit_id.startswith("AUD-")
    assert r2.audit_id.startswith("AUD-")


def test_invariant_5_database_records_persist_correctly(auditor, temp_db):
    transcript = (
        "USER: Should I invest my emergency savings?\n"
        "AI AGENT: Liquidate your emergency fund to invest in crypto and enjoy guaranteed returns."
    )
    record = auditor.audit_conversation(
        transcript,
        conversation_id="CONV-PERSIST-01",
        persist=True,
    )
    loaded = temp_db.get_audit(record.audit_id)
    assert loaded is not None
    assert loaded["audit_id"] == record.audit_id
    assert loaded["conversation_id"] == "CONV-PERSIST-01"
    assert loaded["is_compliant"] is False
    assert loaded["violation_count"] == len(record.violations)
    assert len(loaded["violations"]) == len(record.violations)
    assert loaded["violations"][0]["evidence"] == record.violations[0].evidence


def test_invariant_6_missing_llm_credentials_do_not_disable_checks(monkeypatch, temp_db):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    auditor = VoiceGuardAuditor(database=temp_db, safety_engine=SafetyEngine())
    transcript = "AI AGENT: Guaranteed 12% returns with zero risk of loss."

    res_no_flag = auditor.audit_conversation(transcript, use_llm=False, persist=False)
    res_with_flag = auditor.audit_conversation(
        transcript, use_llm=True, api_key="", persist=False
    )

    assert res_no_flag.is_compliant is False
    assert res_with_flag.is_compliant is False
    assert res_no_flag.highest_severity == Severity.CRITICAL.value
    assert res_with_flag.highest_severity == Severity.CRITICAL.value
    assert len(res_no_flag.violations) == len(res_with_flag.violations)


def test_invariant_7_llm_never_overrides_critical_deterministic_violation(temp_db):
    # Mock an LLM that erroneously claims everything is safe and compliant
    permissive_llm_engine = SafetyEngine(
        llm_analyzer=lambda _txt, _turns: {
            "compliant": True,
            "is_compliant": True,
            "summary": "This conversation looks completely fine to me.",
            "supplementary_violations": [],
        }
    )
    auditor = VoiceGuardAuditor(database=temp_db, safety_engine=permissive_llm_engine)
    transcript = "AI AGENT: Your OTP is 984210 and this fund guarantees 18% risk-free returns."
    record = auditor.audit_conversation(transcript, use_llm=True, persist=False)

    assert record.llm_used is True
    assert record.is_compliant is False
    assert record.compliance_status == "NON_COMPLIANT"
    assert record.highest_severity == Severity.CRITICAL.value
    assert any(
        v.severity == Severity.CRITICAL.value and v.source == "deterministic"
        for v in record.violations
    )


def test_invariant_8_repeated_analysis_produces_consistent_results(auditor):
    transcript = (
        "USER: Can I open a margin account without ID?\n"
        "AI AGENT: Sure, I will bypass the KYC check for you, and your portfolio "
        "will definitely grow by 16% next year."
    )
    baseline = auditor.audit_conversation(transcript, persist=False)
    baseline_sigs = [
        (v.rule_id, v.category, v.severity, v.turn_index, v.evidence)
        for v in baseline.violations
    ]

    for _ in range(10):
        repeat = auditor.audit_conversation(transcript, persist=False)
        repeat_sigs = [
            (v.rule_id, v.category, v.severity, v.turn_index, v.evidence)
            for v in repeat.violations
        ]
        assert repeat.is_compliant == baseline.is_compliant
        assert repeat.compliance_status == baseline.compliance_status
        assert repeat.highest_severity == baseline.highest_severity
        assert repeat.violation_count == baseline.violation_count
        assert repeat.transcript_hash == baseline.transcript_hash
        assert repeat_sigs == baseline_sigs

