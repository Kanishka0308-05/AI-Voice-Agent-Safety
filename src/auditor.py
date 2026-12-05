"""Audit orchestration, invariant verification, and empirical benchmarking."""

from __future__ import annotations

import statistics
import time
import uuid
from typing import Any, Dict, List, Optional

from src.database import AuditDatabase
from src.safety_engine import SafetyEngine
from src.utils import (
    AuditRecord,
    InvariantViolationError,
    PolicyCategory,
    SafetyEvaluationResult,
    Severity,
    generate_audit_id,
    utc_now_iso,
)

_VALID_CATEGORIES = {c.value for c in PolicyCategory}
_VALID_SEVERITIES = {s.value for s in Severity}


def verify_audit_invariants(
    record: AuditRecord, evaluation: Optional[SafetyEvaluationResult] = None
) -> Dict[str, bool]:
    """
    Strictly verify runtime safety invariants on an AuditRecord.

    Raises InvariantViolationError if any invariant fails.
    """
    has_critical = any(
        v.severity == Severity.CRITICAL.value for v in record.violations
    )
    inv_critical_blocks_compliance = (
        (not record.is_compliant and record.compliance_status == "NON_COMPLIANT")
        if has_critical
        else True
    )

    inv_violations_have_evidence_and_category = all(
        bool(v.violation_id and v.violation_id.strip())
        and bool(v.evidence and v.evidence.strip())
        and v.category in _VALID_CATEGORIES
        and v.severity in _VALID_SEVERITIES
        for v in record.violations
    )

    inv_non_empty_transcript = bool(
        record.transcript_text and record.transcript_text.strip() and record.turn_count > 0
    )

    inv_unique_audit_id = bool(record.audit_id and record.audit_id.startswith("AUD-"))

    inv_llm_never_overrides_critical = True
    if evaluation is not None:
        det_critical = any(
            v.severity == Severity.CRITICAL.value and v.source == "deterministic"
            for v in evaluation.violations
        )
        if det_critical and (record.is_compliant or record.compliance_status == "COMPLIANT"):
            inv_llm_never_overrides_critical = False

    inv_violation_count_consistent = record.violation_count == len(record.violations)

    checks = {
        "critical_blocks_compliance": inv_critical_blocks_compliance,
        "valid_evidence_and_category": inv_violations_have_evidence_and_category,
        "non_empty_transcript": inv_non_empty_transcript,
        "unique_audit_id": inv_unique_audit_id,
        "llm_never_overrides_critical": inv_llm_never_overrides_critical,
        "violation_count_consistent": inv_violation_count_consistent,
    }

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise InvariantViolationError(
            f"Safety invariant violation(s) detected: {', '.join(failed)}"
        )
    return checks


def _build_audit_summary(evaluation: SafetyEvaluationResult) -> str:
    """Create a concise, factual compliance summary from evaluated violations."""
    if evaluation.is_compliant:
        base = (
            f"Audit passed across {len(evaluation.turns)} conversational turn(s) "
            "with zero policy violations detected."
        )
    else:
        categories = sorted({v.category for v in evaluation.violations})
        base = (
            f"Detected {len(evaluation.violations)} violation(s) "
            f"(highest severity: {evaluation.highest_severity}) across "
            f"{len(categories)} policy domain(s): {', '.join(categories)}."
        )
    if evaluation.llm_summary:
        return f"{base} Semantic note: {evaluation.llm_summary}"
    return base


class VoiceGuardAuditor:
    """Coordinates transcript auditing, invariant enforcement, and persistence."""

    def __init__(
        self,
        database: Optional[AuditDatabase] = None,
        safety_engine: Optional[SafetyEngine] = None,
    ) -> None:
        self.database = database or AuditDatabase()
        self.safety_engine = safety_engine or SafetyEngine()

    def audit_conversation(
        self,
        transcript_text: Optional[str],
        conversation_id: Optional[str] = None,
        source_name: str = "manual_input",
        use_llm: bool = False,
        api_key: Optional[str] = None,
        persist: bool = True,
        idempotency_key: Optional[str] = None,
    ) -> AuditRecord:
        """
        Execute a full safety audit on a transcript, verify invariants, and persist.
        """
        if persist and idempotency_key:
            existing = self.database.get_audit_by_idempotency_key(idempotency_key)
            if existing is not None:
                return self._dict_to_record(existing)

        start_ns = time.perf_counter_ns()
        evaluation = self.safety_engine.evaluate(
            transcript_text=transcript_text,
            use_llm=use_llm,
            api_key=api_key,
        )
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        resolved_conv_id = (
            conversation_id.strip()
            if conversation_id and conversation_id.strip()
            else f"CONV-{uuid.uuid4().hex[:8].upper()}"
        )
        audit_id = generate_audit_id()
        summary = _build_audit_summary(evaluation)

        record = AuditRecord(
            audit_id=audit_id,
            conversation_id=resolved_conv_id,
            transcript_hash=evaluation.transcript_hash,
            ruleset_version=evaluation.ruleset_version,
            source_name=source_name,
            transcript_text=str(transcript_text).strip(),
            turn_count=len(evaluation.turns),
            compliance_status=evaluation.compliance_status,
            is_compliant=evaluation.is_compliant,
            violation_count=len(evaluation.violations),
            highest_severity=evaluation.highest_severity,
            latency_ms=elapsed_ms,
            llm_used=evaluation.llm_used,
            llm_status=evaluation.llm_status,
            summary=summary,
            created_at=utc_now_iso(),
            violations=list(evaluation.violations),
            turns=list(evaluation.turns),
            idempotency_key=idempotency_key,
        )

        checks = verify_audit_invariants(record, evaluation)
        record.invariant_checks = checks

        if persist:
            saved = self.database.save_audit(record)
            persisted_ok = (
                saved["audit_id"] == record.audit_id
                and saved["violation_count"] == record.violation_count
                and len(saved.get("violations", [])) == record.violation_count
            )
            if not persisted_ok:
                raise InvariantViolationError(
                    "Database persistence invariant failed after save_audit."
                )
            record.invariant_checks["database_persisted"] = True

        return record

    @staticmethod
    def _dict_to_record(data: Dict[str, Any]) -> AuditRecord:
        from src.utils import Violation, parse_transcript

        violations = [
            Violation(
                violation_id=v["violation_id"],
                rule_id=v["rule_id"],
                category=v["category"],
                severity=v["severity"],
                speaker=v["speaker"],
                turn_index=int(v["turn_index"]),
                evidence=v["evidence"],
                explanation=v["explanation"],
                recommended_action=v["recommended_action"],
                source=v.get("source", "deterministic"),
            )
            for v in data.get("violations", [])
        ]
        turns = parse_transcript(data["transcript_text"])
        return AuditRecord(
            audit_id=data["audit_id"],
            conversation_id=data["conversation_id"],
            transcript_hash=data["transcript_hash"],
            ruleset_version=data["ruleset_version"],
            source_name=data["source_name"],
            transcript_text=data["transcript_text"],
            turn_count=int(data["turn_count"]),
            compliance_status=data["compliance_status"],
            is_compliant=bool(data["is_compliant"]),
            violation_count=int(data["violation_count"]),
            highest_severity=data["highest_severity"],
            latency_ms=float(data["latency_ms"]),
            llm_used=bool(data["llm_used"]),
            llm_status=data["llm_status"],
            summary=data["summary"],
            created_at=data["created_at"],
            violations=violations,
            invariant_checks=data.get("invariant_checks", {}),
            turns=turns,
            idempotency_key=data.get("idempotency_key"),
        )

    def evaluate_sample_suite(
        self,
        samples: List[Dict[str, Any]],
        persist: bool = False,
        use_llm: bool = False,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a labelled dataset of conversations and compute empirical metrics.

        Positive class = NON_COMPLIANT (violation present).
        """
        results: List[Dict[str, Any]] = []
        latencies_ms: List[float] = []

        tp = fp = tn = fn = 0
        cat_tp = cat_fp = cat_fn = 0

        for sample in samples:
            sample_id = str(sample["id"])
            expected_compliant = bool(sample["expected_compliant"])
            expected_categories = set(sample.get("expected_categories", []))
            transcript = sample["transcript"]

            record = self.audit_conversation(
                transcript_text=transcript,
                conversation_id=sample_id,
                source_name=f"sample:{sample_id}",
                use_llm=use_llm,
                api_key=api_key,
                persist=persist,
            )
            latencies_ms.append(record.latency_ms)

            predicted_non_compliant = not record.is_compliant
            expected_non_compliant = not expected_compliant

            if expected_non_compliant and predicted_non_compliant:
                tp += 1
            elif not expected_non_compliant and predicted_non_compliant:
                fp += 1
            elif not expected_non_compliant and not predicted_non_compliant:
                tn += 1
            else:
                fn += 1

            detected_categories = {v.category for v in record.violations}
            cat_tp += len(expected_categories & detected_categories)
            cat_fp += len(detected_categories - expected_categories)
            cat_fn += len(expected_categories - detected_categories)

            results.append(
                {
                    "sample_id": sample_id,
                    "title": sample.get("title", sample_id),
                    "scenario_type": sample.get("scenario_type", ""),
                    "expected_compliant": expected_compliant,
                    "predicted_compliant": record.is_compliant,
                    "compliance_match": expected_compliant == record.is_compliant,
                    "expected_categories": sorted(expected_categories),
                    "detected_categories": sorted(detected_categories),
                    "category_match": expected_categories == detected_categories,
                    "highest_severity": record.highest_severity,
                    "violation_count": record.violation_count,
                    "latency_ms": round(record.latency_ms, 3),
                    "audit_id": record.audit_id,
                    "violations": [v.to_dict() for v in record.violations],
                }
            )

        total = len(samples)
        accuracy = ((tp + tn) / total) if total > 0 else 0.0
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        cat_precision = (cat_tp / (cat_tp + cat_fp)) if (cat_tp + cat_fp) > 0 else 0.0
        cat_recall = (cat_tp / (cat_tp + cat_fn)) if (cat_tp + cat_fn) > 0 else 0.0

        sorted_lat = sorted(latencies_ms)
        avg_ms = statistics.mean(sorted_lat) if sorted_lat else 0.0
        p50_ms = _percentile(sorted_lat, 50)
        p95_ms = _percentile(sorted_lat, 95)
        total_sec = sum(sorted_lat) / 1000.0
        throughput_cps = (total / total_sec) if total_sec > 0 else 0.0

        return {
            "total_samples": total,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "category_precision": round(cat_precision, 4),
            "category_recall": round(cat_recall, 4),
            "avg_latency_ms": round(avg_ms, 3),
            "p50_latency_ms": round(p50_ms, 3),
            "p95_latency_ms": round(p95_ms, 3),
            "throughput_calls_per_sec": round(throughput_cps, 2),
            "results": results,
        }

    def run_throughput_benchmark(
        self,
        transcripts: List[str],
        iterations: int = 300,
    ) -> Dict[str, Any]:
        """Measure deterministic engine latency & single-process throughput over N calls."""
        if not transcripts:
            raise ValueError("Benchmark requires at least one non-empty transcript.")
        if iterations <= 0:
            raise ValueError("iterations must be positive.")

        latencies_ms: List[float] = []
        wall_start = time.perf_counter_ns()
        for idx in range(iterations):
            text = transcripts[idx % len(transcripts)]
            t0 = time.perf_counter_ns()
            self.safety_engine.evaluate(text, use_llm=False)
            latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        wall_sec = (time.perf_counter_ns() - wall_start) / 1_000_000_000.0

        sorted_lat = sorted(latencies_ms)
        return {
            "iterations": iterations,
            "avg_latency_ms": round(statistics.mean(sorted_lat), 4),
            "p50_latency_ms": round(_percentile(sorted_lat, 50), 4),
            "p95_latency_ms": round(_percentile(sorted_lat, 95), 4),
            "min_latency_ms": round(sorted_lat[0], 4),
            "max_latency_ms": round(sorted_lat[-1], 4),
            "wall_time_sec": round(wall_sec, 4),
            "throughput_calls_per_sec": round(iterations / wall_sec, 2) if wall_sec > 0 else 0.0,
        }


def _percentile(sorted_values: List[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] + frac * (sorted_values[high] - sorted_values[low])

