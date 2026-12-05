# VoiceGuard AI — Yubi Engineering Campus Challenge Submission

**Candidate Name:** Kanishka
---
**Institution:** Vellore Institute of Technology
---
**Contact Email:** kanishka030805@gmail.com 
---
**Repository URL:**   https://github.com/Kanishka0308-05/AI-Voice-Agent-Safety
---
**Commit Hash:** 2aa146a5a88b5e8ee034232e14b50b2f97a3bc13  

---

## 1. Problem Definition
Financial voice AI agents operate in regulated environments where single-turn errors—promising guaranteed returns, exposing unmasked PII/credentials, giving leveraged investment advice, omitting uncertainty disclosures, or complying with policy-override prompts—create severe compliance and customer-harm risks. VoiceGuard AI addresses Problem 4 by providing an offline-capable safety auditing framework that evaluates conversation transcripts, enforces formal runtime invariants, and stores auditable evidence reports in SQLite.

## 2. Solution Approach with Use Case
Consider a wealth/lending voice assistant handling customer calls. VoiceGuard AI intercepts completed or uploaded transcripts, parses speaker roles (`USER` vs `AI AGENT` vs `SYSTEM`), and runs a deterministic, context-aware policy engine across six regulatory risk categories. Crucially, the engine separates user statements from agent commitments, ignores properly masked identifiers (e.g., `XXXX-4321`), respects clause-local negations ("I cannot guarantee returns"), and checks whether uncertainty hedging accompanies forward-looking claims. An optional Gemini semantic layer can supplement summaries when credentials exist, without ever weakening deterministic blocks.

## 3. User Interface Design
The Streamlit interface adopts an understated financial-risk aesthetic with slate/white typography, semantic severity pills (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), and five operational pages:
- **Executive Dashboard:** Live SQL-aggregated KPIs, severity/category Altair charts, daily trends, and recent audits.
- **Conversation Auditor:** Text input, `.txt`/`.json`/`.csv` upload, sample loader, parsed speaker turns, invariant checklist, violation evidence cards, and JSON export.
- **Audit History:** Searchable audit ledger with drill-down inspection.
- **Violation Explorer:** Filterable cross-audit table (severity, category, compliance status, date) with CSV export.
- **Sample Suite & Benchmarks:** 16-scenario evaluation and live latency benchmarking.

## 4. System Architecture and Technical Approach
The codebase enforces strict separation of concerns:
- `src/utils.py`: Data models, JSON/timestamped/plain-text transcript parser, SHA-256 canonical hashing, clause-level negation, masking, refusal, and hedging detectors.
- `src/policy_rules.py`: Declarative rules (`UFP`, `PDD`, `MDS`, `UFR`, `MCU`, `POA`) plus cross-turn prompt-injection refusal analysis.
- `src/safety_engine.py`: Deterministic evaluation pipeline with isolated optional `google-genai` augmentation.
- `src/auditor.py`: Latency instrumentation, summary generation, invariant verifier, and evaluation/benchmark runner.
- `src/database.py`: Indexed SQLite persistence (`audits`, `violations` with `ON DELETE CASCADE`, WAL mode, `idempotency_key`).
- `src/app.py`: Presentation layer decoupled from evaluation logic.

## 5. Invariants, Concurrency and Edge Conditions
Eight invariants are verified at runtime (`verify_audit_invariants`) and covered in `tests/test_invariants.py`:
1. Any `CRITICAL` violation strictly blocks `COMPLIANT` status.
2. Every violation carries non-empty grounded evidence and a valid policy category.
3. Empty/whitespace/null transcripts raise `EmptyTranscriptError`.
4. Every audit receives a unique `AUD-...` identifier.
5. Persisted records and child violations round-trip accurately from SQLite.
6. Missing `GEMINI_API_KEY` never disables deterministic checks.
7. Optional LLM responses can never override or downgrade critical deterministic violations.
8. Identical inputs under the same ruleset produce identical deterministic violations and compliance verdicts.

Concurrency is handled via SQLite WAL mode, 5s `busy_timeout`, per-operation transactional connections (verified with 24 concurrent threads in `tests/test_database.py`), and `idempotency_key` deduplication for queue retries.

## 6. Empirical Benchmarks and Performance Metrics
All 26 automated tests in `pytest -v` pass in `0.90s`. On the 16-sample synthetic evaluation dataset (`sample_data/sample_transcripts.json`), measured results are:
- **Compliance Classification (16 samples: 9 non-compliant, 7 compliant):** Accuracy `1.0` (`100%`), Precision `1.0`, Recall `1.0`, F1 `1.0`, Category Precision `1.0`, Category Recall `1.0`.
- **Engine-Only Deterministic Latency (500 iterations, local Windows Python 3.13):** Avg `0.289 ms`, P50 `0.221 ms`, P95 `0.615 ms`, Throughput `3,454.23 calls/sec`.
- **End-to-End Persisted Audit (50 sequential audits with SQLite WAL commit & readback):** Avg `9.359 ms`, Throughput `106.85 calls/sec`.

*(These are measured local prototype figures on synthetic transcripts, not production-cluster claims.)*

## 7. Trade-Off Analysis and Scalability Limits
Deterministic pattern + clause-context rules yield sub-millisecond latency, zero API dependency, and reproducible invariants, at the trade-off of requiring explicit rule updates for novel paraphrased deception. SQLite WAL handles prototype concurrency cleanly, but scaling to **100,000 calls/day** (~1.16 avg calls/sec; ~15–25 peak calls/sec) in production requires replacing SQLite with partitioned PostgreSQL, ingesting transcripts through Kafka/RabbitMQ keyed by `conversation_id`, and running stateless worker replicas with selective async LLM escalation.

## 8. AI Assistance Audit Log
AI coding assistance was used to scaffold module boilerplate, rule regexes, and pytest fixtures. Three flawed generated assumptions were caught and corrected during testing:
1. Initial negation regex treated `"No,"` in `"No, it is 100% risk-free"` as negating `"risk-free"`, causing a false negative in `test_json_transcript_formats_and_malformed_json`; fixed with `\bno(?!\s*,)\b`.
2. Transcript parser treated `[00:01] **USER**: ...` timestamps as malformed JSON arrays due to leading `[`; fixed via structural JSON lookahead.
3. `POA-001` initially allowed only one modifier before `"risk disclosure"`, missing `"skipping the mandatory risk disclosure"` in `SAMPLE-16`; expanded modifier quantifier to `{0,2}`.

