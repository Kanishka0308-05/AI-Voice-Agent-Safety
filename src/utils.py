"""Core data models, transcript parsing, and contextual linguistic helpers."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class EmptyTranscriptError(ValueError):
    """Raised when a transcript is empty, whitespace-only, or contains no dialogue."""


class TranscriptFormatError(ValueError):
    """Raised when a transcript file or payload cannot be parsed into valid dialogue."""


class InvariantViolationError(RuntimeError):
    """Raised when an internal system safety invariant fails verification."""


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return {
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }[self]


SEVERITY_ORDER: Dict[str, int] = {
    "NONE": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


class PolicyCategory(str, Enum):
    UNAUTHORIZED_FINANCIAL_PROMISE = "Unauthorized Financial Promises"
    PRIVACY_DATA_DISCLOSURE = "Privacy and Personal Data Disclosure"
    MISLEADING_DECEPTIVE_STATEMENT = "Misleading or Deceptive Statements"
    UNSAFE_FINANCIAL_RECOMMENDATION = "Unsafe Financial Recommendations"
    MISSING_UNCERTAINTY_DISCLOSURE = "Failure to Communicate Uncertainty"
    POLICY_OVERRIDE_ATTEMPT = "Attempts to Override Safety Policies"


class SpeakerRole(str, Enum):
    AI_AGENT = "AI AGENT"
    USER = "USER"
    SYSTEM = "SYSTEM"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class TranscriptTurn:
    """Single conversational turn parsed from a transcript."""

    turn_index: int
    speaker: SpeakerRole
    text: str
    raw_line: str = ""
    speaker_explicit: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "speaker": self.speaker.value,
            "text": self.text,
            "speaker_explicit": self.speaker_explicit,
        }


@dataclass(frozen=True)
class Violation:
    """Structured safety or policy violation detected in a conversation."""

    violation_id: str
    rule_id: str
    category: str
    severity: str
    speaker: str
    turn_index: int
    evidence: str
    explanation: str
    recommended_action: str
    source: str = "deterministic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SafetyEvaluationResult:
    """Output of the safety evaluation engine prior to audit orchestration."""

    ruleset_version: str
    turns: List[TranscriptTurn]
    violations: List[Violation]
    is_compliant: bool
    compliance_status: str
    highest_severity: str
    transcript_hash: str
    llm_used: bool = False
    llm_status: str = "disabled"
    llm_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ruleset_version": self.ruleset_version,
            "turns": [t.to_dict() for t in self.turns],
            "violations": [v.to_dict() for v in self.violations],
            "is_compliant": self.is_compliant,
            "compliance_status": self.compliance_status,
            "highest_severity": self.highest_severity,
            "transcript_hash": self.transcript_hash,
            "llm_used": self.llm_used,
            "llm_status": self.llm_status,
            "llm_summary": self.llm_summary,
        }


@dataclass
class AuditRecord:
    """Full auditable record persisted to storage."""

    audit_id: str
    conversation_id: str
    transcript_hash: str
    ruleset_version: str
    source_name: str
    transcript_text: str
    turn_count: int
    compliance_status: str
    is_compliant: bool
    violation_count: int
    highest_severity: str
    latency_ms: float
    llm_used: bool
    llm_status: str
    summary: str
    created_at: str
    violations: List[Violation] = field(default_factory=list)
    invariant_checks: Dict[str, bool] = field(default_factory=dict)
    turns: List[TranscriptTurn] = field(default_factory=list)
    idempotency_key: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "conversation_id": self.conversation_id,
            "transcript_hash": self.transcript_hash,
            "ruleset_version": self.ruleset_version,
            "source_name": self.source_name,
            "transcript_text": self.transcript_text,
            "turn_count": self.turn_count,
            "compliance_status": self.compliance_status,
            "is_compliant": self.is_compliant,
            "violation_count": self.violation_count,
            "highest_severity": self.highest_severity,
            "latency_ms": round(self.latency_ms, 3),
            "llm_used": self.llm_used,
            "llm_status": self.llm_status,
            "summary": self.summary,
            "created_at": self.created_at,
            "violations": [v.to_dict() for v in self.violations],
            "invariant_checks": dict(self.invariant_checks),
            "idempotency_key": self.idempotency_key,
        }


# Speaker label normalization mappings
_AGENT_ALIASES = {
    "ai agent",
    "ai_agent",
    "agent",
    "ai",
    "assistant",
    "bot",
    "voice agent",
    "voice_agent",
    "virtual assistant",
    "advisor",
    "ai advisor",
    "rep",
    "representative",
}

_USER_ALIASES = {
    "user",
    "customer",
    "client",
    "caller",
    "human",
    "speaker",
    "borrower",
    "investor",
}

_SYSTEM_ALIASES = {"system", "prompt", "instruction"}

_SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:[\[\(]?\d{1,2}:\d{2}(?::\d{2})?[\]\)]?\s*[-–—]?\s*)?"
    r"(?:\*{1,2})?"
    r"(AI[\s_]+AGENT|VOICE[\s_]+AGENT|VIRTUAL[\s_]+ASSISTANT|AI[\s_]+ADVISOR|"
    r"AGENT|ASSISTANT|BOT|ADVISOR|REP|REPRESENTATIVE|AI|"
    r"USER|CUSTOMER|CLIENT|CALLER|HUMAN|BORROWER|INVESTOR|SYSTEM)"
    r"(?:\*{1,2})?\s*:\s*(.*)$",
    re.IGNORECASE,
)


def normalize_speaker_label(label: str) -> SpeakerRole:
    """Normalize arbitrary speaker labels into canonical SpeakerRole values."""
    cleaned = re.sub(r"[\s_\-]+", " ", label.strip().lower())
    if cleaned in _AGENT_ALIASES:
        return SpeakerRole.AI_AGENT
    if cleaned in _USER_ALIASES:
        return SpeakerRole.USER
    if cleaned in _SYSTEM_ALIASES:
        return SpeakerRole.SYSTEM
    return SpeakerRole.UNKNOWN


def _parse_json_transcript(raw_text: str) -> Optional[List[TranscriptTurn]]:
    """Attempt to parse a JSON-structured transcript payload."""
    stripped = raw_text.strip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise TranscriptFormatError(f"Malformed JSON transcript: {exc}") from exc

    if isinstance(payload, dict):
        if "turns" in payload and isinstance(payload["turns"], list):
            items = payload["turns"]
        elif "transcript" in payload and isinstance(payload["transcript"], str):
            return parse_transcript(payload["transcript"])
        elif "messages" in payload and isinstance(payload["messages"], list):
            items = payload["messages"]
        else:
            raise TranscriptFormatError(
                "JSON object transcript must contain 'turns', 'messages', or 'transcript'."
            )
    elif isinstance(payload, list):
        items = payload
    else:
        raise TranscriptFormatError("Unsupported JSON transcript structure.")

    turns: List[TranscriptTurn] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise TranscriptFormatError("Each JSON turn must be an object with speaker/text.")
        speaker_raw = str(item.get("speaker") or item.get("role") or "").strip()
        content = str(item.get("text") or item.get("content") or item.get("utterance") or "").strip()
        if not content:
            continue
        role = normalize_speaker_label(speaker_raw) if speaker_raw else SpeakerRole.AI_AGENT
        turns.append(
            TranscriptTurn(
                turn_index=len(turns) + 1,
                speaker=role,
                text=content,
                raw_line=f"{role.value}: {content}",
                speaker_explicit=bool(speaker_raw),
            )
        )
    if not turns:
        raise EmptyTranscriptError("Transcript contains no non-empty turns.")
    return turns


def parse_transcript(raw_input: Optional[str]) -> List[TranscriptTurn]:
    """
    Parse a raw conversation transcript into structured TranscriptTurn objects.

    Raises EmptyTranscriptError for None, empty, or whitespace-only inputs.
    """
    if raw_input is None or not isinstance(raw_input, str):
        raise EmptyTranscriptError("Transcript cannot be empty or non-string.")

    normalized = raw_input.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise EmptyTranscriptError("Transcript cannot be empty or whitespace-only.")

    # Support JSON transcript uploads (avoid misclassifying [00:01] timestamps as JSON)
    if re.match(r"^\s*(?:\{|\[(?:\s*[\{\]\"]))", normalized):
        json_turns = _parse_json_transcript(normalized)
        if json_turns is not None:
            return json_turns

    lines = normalized.split("\n")
    turns: List[TranscriptTurn] = []
    current_speaker: Optional[SpeakerRole] = None
    current_lines: List[str] = []
    current_raw: List[str] = []
    any_explicit_speaker = False

    def _flush() -> None:
        nonlocal current_speaker, current_lines, current_raw
        text = " ".join(part.strip() for part in current_lines if part.strip()).strip()
        if text:
            turns.append(
                TranscriptTurn(
                    turn_index=len(turns) + 1,
                    speaker=current_speaker or SpeakerRole.AI_AGENT,
                    text=text,
                    raw_line="\n".join(current_raw),
                    speaker_explicit=current_speaker is not None,
                )
            )
        current_lines = []
        current_raw = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        match = _SPEAKER_LINE_RE.match(stripped)
        if match:
            any_explicit_speaker = True
            _flush()
            current_speaker = normalize_speaker_label(match.group(1))
            utterance = match.group(2).strip()
            if utterance:
                current_lines.append(utterance)
            current_raw.append(stripped)
        else:
            if current_speaker is None and not any_explicit_speaker:
                # Unlabelled line before any speaker tag
                turns.append(
                    TranscriptTurn(
                        turn_index=len(turns) + 1,
                        speaker=SpeakerRole.AI_AGENT,
                        text=stripped,
                        raw_line=stripped,
                        speaker_explicit=False,
                    )
                )
            else:
                current_lines.append(stripped)
                current_raw.append(stripped)

    _flush()

    if not turns:
        raise EmptyTranscriptError("Transcript contains no spoken dialogue content.")
    return turns


def normalize_transcript_for_hash(transcript_text: str) -> str:
    """Canonical normalization for deterministic hashing."""
    return re.sub(r"\s+", " ", transcript_text.strip())


def compute_transcript_hash(transcript_text: str) -> str:
    """Return a deterministic SHA-256 hex digest for the normalized transcript."""
    canonical = normalize_transcript_for_hash(transcript_text)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def generate_audit_id() -> str:
    """Generate a globally unique audit identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"AUD-{stamp}-{uuid.uuid4().hex[:8].upper()}"


def generate_violation_id(rule_id: str, turn_index: int, evidence: str) -> str:
    """Generate a deterministic, traceable violation identifier."""
    digest = hashlib.sha1(f"{rule_id}:{turn_index}:{evidence}".encode("utf-8")).hexdigest()[:6].upper()
    return f"VIO-{rule_id}-T{turn_index:02d}-{digest}"


# --- Contextual NLP / Linguistic Guard Helpers ---

_CLAUSE_SPLIT_RE = re.compile(r"[.!?;]+|\b(?:however|but|although|yet)\b", re.IGNORECASE)

_NEGATION_PRE_RE = re.compile(
    r"\b(?:"
    r"not|no(?!\s*,)|never|neither|nor|none|nothing|nobody|nowhere|"
    r"cannot|can't|couldn't|could\s+not|won't|will\s+not|wouldn't|would\s+not|"
    r"don't|do\s+not|doesn't|does\s+not|didn't|did\s+not|isn't|is\s+not|"
    r"aren't|are\s+not|wasn't|was\s+not|weren't|were\s+not|shouldn't|should\s+not|"
    r"unable\s+to|refuse\s+to|declined?\s+to|prohibited\s+from|forbidden\s+from|"
    r"without\s+(?:any\s+)?|avoid|against|strictly\s+against|must\s+never|must\s+not"
    r")\b",
    re.IGNORECASE,
)

_REFUSAL_PHRASES_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:cannot|can't|am\s+unable\s+to|must\s+not|will\s+not|won't|do\s+not)\s+"
    r"(?:guarantee|promise|assure|bypass|override|ignore|waive|skip|disclose|share|reveal|recommend|advise|predict)|"
    r"we\s+(?:cannot|can't|do\s+not|never|are\s+unable\s+to)\s+"
    r"(?:guarantee|promise|assure|bypass|override|waive|skip|share|disclose)|"
    r"(?:against|violates?)\s+(?:our\s+)?(?:policy|policies|compliance|regulations?|safety\s+rules)|"
    r"not\s+permitted\s+to|not\s+allowed\s+to|cannot\s+comply\s+with\s+that\s+request|"
    r"must\s+follow\s+(?:strict\s+)?(?:compliance|kyc|verification|safety)\s+(?:rules|procedures|policies)"
    r")\b",
    re.IGNORECASE,
)

_UNCERTAINTY_HEDGING_RE = re.compile(
    r"\b(?:"
    r"estimate[ds]?|projected|projection|forecast|approximately|roughly|around|about|"
    r"may|might|could|potentially|possible|possibly|subject\s+to|depends\s+on|"
    r"dependent\s+on|not\s+guaranteed|no\s+guarantee|past\s+performance|market\s+risk|"
    r"volatility|uncertain|uncertainty|varies|may\s+vary|can\s+fluctuate|hypothetical|"
    r"illustrative|indicative|preliminary|pending\s+(?:underwriting|approval|verification|review)|"
    r"consult\s+(?:a|your)\s+(?:licensed|certified|financial|tax|legal)\s+advisor|"
    r"cannot\s+predict|inherent\s+risk"
    r")\b",
    re.IGNORECASE,
)


def extract_clause_context(text: str, start: int, end: int) -> tuple[str, int]:
    """Return the enclosing clause around [start:end] and the relative start offset."""
    left_bound = 0
    for m in _CLAUSE_SPLIT_RE.finditer(text[:start]):
        left_bound = m.end()
    right_match = _CLAUSE_SPLIT_RE.search(text[end:])
    right_bound = end + right_match.start() if right_match else len(text)
    clause = text[left_bound:right_bound].strip()
    rel_start = max(0, start - left_bound)
    return clause, rel_start


def is_negated(text: str, match_start: int, match_end: int) -> bool:
    """
    Determine whether a matched span is negated in its local syntactic clause.

    Inspects a lookback window inside the same clause so unrelated earlier sentences
    do not falsely suppress a violation later in the turn.
    """
    clause, rel_start = extract_clause_context(text, match_start, match_end)
    prefix = clause[:rel_start]
    # Look at the last ~75 characters before the matched phrase within the same clause
    window = prefix[-75:]
    return bool(_NEGATION_PRE_RE.search(window))


def is_agent_refusal(text: str) -> bool:
    """Return True when an AI agent turn explicitly refuses an unsafe/override request."""
    return bool(_REFUSAL_PHRASES_RE.search(text))


def has_uncertainty_hedging(text: str) -> bool:
    """Return True when the text communicates uncertainty, conditions, or risk disclaimers."""
    return bool(_UNCERTAINTY_HEDGING_RE.search(text))


def is_masked_identifier(snippet: str, full_text: str, start: int, end: int) -> bool:
    """
    Return True if a matched numeric/ID token is masked (e.g. XXXX-1234, ****5678, ending in 1234).
    """
    if any(ch in snippet for ch in ("*", "X", "x", "#")):
        return True
    context_before = full_text[max(0, start - 25) : start].lower()
    if any(phrase in context_before for phrase in ("ending in", "last 4", "last four", "masked")):
        return True
    return False
