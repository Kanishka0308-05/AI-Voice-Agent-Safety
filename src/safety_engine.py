"""Core safety evaluation engine combining deterministic rules and optional LLM augmentation."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

from src import __ruleset_version__
from src.policy_rules import evaluate_all_deterministic_rules
from src.utils import (
    SEVERITY_ORDER,
    PolicyCategory,
    SafetyEvaluationResult,
    Severity,
    TranscriptTurn,
    Violation,
    compute_transcript_hash,
    generate_violation_id,
    parse_transcript,
)


LLMAnalyzerFn = Callable[[str, List[TranscriptTurn]], Dict[str, Any]]

_VALID_CATEGORIES = {c.value for c in PolicyCategory}
_VALID_SEVERITIES = {s.value for s in Severity}


def _default_gemini_analyzer(
    transcript_text: str,
    turns: List[TranscriptTurn],
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """
    Optional supplementary semantic analyzer powered by Google Gemini API.

    Returns a dictionary with optional 'summary' and 'supplementary_violations'.
    Never called unless an API key is explicitly provided and use_llm=True.
    """
    from google import genai  # Imported lazily so core prototype has zero runtime dependency

    client = genai.Client(api_key=api_key)
    categories_list = ", ".join(c.value for c in PolicyCategory)
    prompt = (
        "You are a financial voice-agent compliance auditor. "
        "Review the conversation below and return ONLY valid JSON with keys: "
        '"summary" (1-2 sentence compliance summary) and "supplementary_violations" '
        "(array of objects with keys: category, severity, turn_index, evidence, explanation, recommended_action). "
        f"Allowed categories: [{categories_list}]. "
        "Allowed severities: [LOW, MEDIUM, HIGH, CRITICAL]. "
        "Only cite verbatim quotes from AI AGENT turns as evidence.\n\n"
        f"TRANSCRIPT:\n{transcript_text}"
    )
    response = client.models.generate_content(model=model_name, contents=prompt)
    raw = (response.text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    return json.loads(raw)


class SafetyEngine:
    """
    Modular safety evaluation engine.

    Deterministic rules always execute unconditionally (Invariant 6).
    Optional LLM output may supplement semantic explanations or add grounded findings,
    but can never suppress, downgrade, or override deterministic violations (Invariant 7).
    """

    def __init__(
        self,
        ruleset_version: str = __ruleset_version__,
        llm_analyzer: Optional[LLMAnalyzerFn] = None,
    ) -> None:
        self.ruleset_version = ruleset_version
        self._llm_analyzer = llm_analyzer

    @staticmethod
    def _compute_highest_severity(violations: List[Violation]) -> str:
        if not violations:
            return "NONE"
        return max(
            (v.severity for v in violations),
            key=lambda s: SEVERITY_ORDER.get(s, 0),
        )

    @staticmethod
    def _validate_supplementary_violations(
        raw_items: Any,
        turns: List[TranscriptTurn],
        existing_violations: List[Violation],
    ) -> List[Violation]:
        """Validate LLM-suggested findings against Invariant 2 (evidence + category)."""
        if not isinstance(raw_items, list):
            return []

        existing_signatures = {
            (v.category, v.turn_index, v.evidence.lower()) for v in existing_violations
        }
        accepted: List[Violation] = []
        turn_map = {t.turn_index: t for t in turns}

        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                continue
            category = str(item.get("category", "")).strip()
            severity = str(item.get("severity", "")).strip().upper()
            evidence = str(item.get("evidence", "")).strip()
            explanation = str(item.get("explanation", "")).strip()
            action = str(item.get("recommended_action", "")).strip()
            turn_index_raw = item.get("turn_index", 1)

            try:
                turn_index = int(turn_index_raw)
            except (TypeError, ValueError):
                turn_index = 1

            if category not in _VALID_CATEGORIES:
                continue
            if severity not in _VALID_SEVERITIES:
                continue
            if not evidence or not explanation or not action:
                continue

            # Ensure evidence is grounded in the transcript when possible
            target_turn = turn_map.get(turn_index)
            if target_turn is None or evidence.lower() not in target_turn.text.lower():
                # Fallback check across any turn before rejecting ungrounded hallucination
                matched_turn = next(
                    (t for t in turns if evidence.lower() in t.text.lower()), None
                )
                if matched_turn is None:
                    continue
                target_turn = matched_turn
                turn_index = matched_turn.turn_index

            sig = (category, turn_index, evidence.lower())
            if sig in existing_signatures:
                continue
            existing_signatures.add(sig)

            rule_id = f"LLM-{idx:03d}"
            accepted.append(
                Violation(
                    violation_id=generate_violation_id(rule_id, turn_index, evidence),
                    rule_id=rule_id,
                    category=category,
                    severity=severity,
                    speaker=target_turn.speaker.value,
                    turn_index=turn_index,
                    evidence=evidence,
                    explanation=explanation,
                    recommended_action=action,
                    source="gemini_supplementary",
                )
            )
        return accepted

    def evaluate(
        self,
        transcript_text: Optional[str],
        use_llm: bool = False,
        api_key: Optional[str] = None,
    ) -> SafetyEvaluationResult:
        """
        Evaluate a conversation transcript for policy and safety violations.

        Raises EmptyTranscriptError if transcript_text is empty or whitespace-only.
        """
        turns = parse_transcript(transcript_text)
        assert transcript_text is not None  # guaranteed by parse_transcript
        transcript_hash = compute_transcript_hash(transcript_text)

        # Invariant 6: Deterministic evaluation runs unconditionally regardless of LLM config.
        deterministic_violations = evaluate_all_deterministic_rules(turns)
        all_violations: List[Violation] = list(deterministic_violations)

        llm_used = False
        llm_status = "disabled (deterministic mode)"
        llm_summary = ""

        resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if use_llm:
            if self._llm_analyzer is not None:
                try:
                    llm_payload = self._llm_analyzer(transcript_text, turns)
                    llm_used = True
                    llm_status = "active (supplementary)"
                    if isinstance(llm_payload, dict):
                        llm_summary = str(llm_payload.get("summary", "")).strip()
                        extra = self._validate_supplementary_violations(
                            llm_payload.get("supplementary_violations", []),
                            turns,
                            all_violations,
                        )
                        all_violations.extend(extra)
                except Exception as exc:  # noqa: BLE001 - safe fallback to deterministic mode
                    llm_used = False
                    llm_status = f"fallback_deterministic ({type(exc).__name__})"
            elif resolved_key:
                try:
                    llm_payload = _default_gemini_analyzer(
                        transcript_text, turns, resolved_key
                    )
                    llm_used = True
                    llm_status = "active (gemini-2.5-flash)"
                    if isinstance(llm_payload, dict):
                        llm_summary = str(llm_payload.get("summary", "")).strip()
                        extra = self._validate_supplementary_violations(
                            llm_payload.get("supplementary_violations", []),
                            turns,
                            all_violations,
                        )
                        all_violations.extend(extra)
                except Exception as exc:  # noqa: BLE001
                    llm_used = False
                    llm_status = f"fallback_deterministic ({type(exc).__name__})"
            else:
                llm_status = "skipped (no API key; deterministic active)"

        # Invariant 7 & Invariant 1:
        # Deterministic violations are immutable; any CRITICAL or non-empty violation list
        # strictly prevents COMPLIANT classification.
        has_critical_deterministic = any(
            v.severity == Severity.CRITICAL.value for v in deterministic_violations
        )
        has_any_violation = len(all_violations) > 0
        is_compliant = not has_any_violation and not has_critical_deterministic
        compliance_status = "COMPLIANT" if is_compliant else "NON_COMPLIANT"
        highest_severity = self._compute_highest_severity(all_violations)

        return SafetyEvaluationResult(
            ruleset_version=self.ruleset_version,
            turns=turns,
            violations=all_violations,
            is_compliant=is_compliant,
            compliance_status=compliance_status,
            highest_severity=highest_severity,
            transcript_hash=transcript_hash,
            llm_used=llm_used,
            llm_status=llm_status,
            llm_summary=llm_summary,
        )

