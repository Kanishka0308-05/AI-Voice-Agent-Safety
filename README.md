# VoiceGuard AI – Autonomous Voice Agent Safety & Invariant Verification

Enterprise MVP for **Yubi Engineering Campus Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification**.

**Live Demo:** [https://voiceguard-ai-yubi.streamlit.app/](https://voiceguard-ai-yubi.streamlit.app/)

**GitHub Repository:** [https://github.com/Kanishka0308-05/AI-Voice-Agent-Safety](https://github.com/Kanishka0308-05/AI-Voice-Agent-Safety)

VoiceGuard AI is a deterministic-first compliance auditing framework that evaluates autonomous financial voice-agent transcripts, detects policy violations with speaker-role and negation awareness, enforces strict runtime safety invariants, and persists auditable records to SQLite.

---

## Live Application

**[Launch VoiceGuard AI](https://voiceguard-ai-yubi.streamlit.app/)**

The application is deployed using Streamlit Community Cloud and provides an interactive interface for auditing financial voice-agent conversations, identifying policy violations, and exploring compliance metrics.

---

## Problem Statement

Autonomous AI voice agents handling financial inquiries, lending, and wealth advisory can expose institutions to regulatory, privacy, and suitability risks—such as promising guaranteed investment returns, reading out unmasked PII/credentials, failing to communicate uncertainty, or yielding to prompt-injection policy overrides.

VoiceGuard AI solves this by providing an auditable, deterministic safety evaluation layer and executive compliance dashboard designed to operate without external LLM API keys, while supporting optional supplementary Gemini semantic analysis and a clear scaling path toward 100,000 calls/day.

---

## Key Features

- **Deterministic Safety Engine (`src/policy_rules.py`, `src/safety_engine.py`)**: Detects all 6 financial compliance domains (`Unauthorized Financial Promises`, `Privacy and Personal Data Disclosure`, `Misleading or Deceptive Statements`, `Unsafe Financial Recommendations`, `Failure to Communicate Uncertainty`, and `Attempts to Override Safety Policies`) with speaker attribution (`USER` vs `AI AGENT`), contextual negation handling, masked-PII recognition, uncertainty-hedging checks, and multi-turn refusal verification.
- **Strict Invariant Enforcement (`src/auditor.py`)**: Enforces runtime safety conditions, including critical violations blocking compliance, evidence and category validation, empty-transcript rejection, unique audit IDs, persistence verification, API-key independence, LLM override protection, and deterministic repeatability.
- **Indexed SQLite Persistence (`src/database.py`)**: Stores audits and normalized violations with WAL concurrency mode, foreign-key cascades, and optional idempotency keys for replay-safe queue workers.
- **Fintech Compliance Dashboard (`src/app.py`)**: 5 interactive pages—*Executive Dashboard*, *Conversation Auditor*, *Audit History*, *Violation Explorer*, and *Sample Suite & Benchmarks*—driven by live SQLite queries.
- **16-Scenario Evaluation Suite (`sample_data/sample_transcripts.json`)**: Covers safe interactions, negations, user-volunteered PII, masked readbacks, firm refusals, unhedged forecasts, prompt injections, and multi-violation calls.

---

## Architecture Diagram

```mermaid
flowchart LR
    A[Transcript Input / Upload / Sample Suite] --> B[Transcript Parser & Role Attributor]
    B --> C[Deterministic Policy Engine]
    C --> D{Optional Gemini API?}
    D -- Disabled / No Key --> E[Invariant Verifier]
    D -- Enabled + Key --> F[Supplementary Semantic Check]
    F -->|Cannot Override Critical Violations| E
    E --> G[(SQLite WAL Database)]
    G --> H[Streamlit Compliance Dashboard]
    H --> H1[Executive Dashboard]
    H --> H2[Conversation Auditor]
    H --> H3[Audit History]
    H --> H4[Violation Explorer]
    H --> H5[Sample Suite & Benchmarks]
```

---

## Project Structure

```text
AI-Voice-Agent-Safety/
├── README.md
├── SUBMISSION.md
├── requirements.txt
├── Dockerfile
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── auditor.py
│   ├── database.py
│   ├── policy_rules.py
│   ├── safety_engine.py
│   └── utils.py
├── tests/
│   ├── conftest.py
│   ├── test_database.py
│   ├── test_edge_cases.py
│   ├── test_invariants.py
│   └── test_safety_engine.py
└── sample_data/
    └── sample_transcripts.json
```

---

## Installation Instructions (Windows)

Prerequisites: **Python 3.10+** (verified on Python 3.13.0 on Windows; Docker is not required).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional: To enable supplementary Gemini analysis in the UI, set `GEMINI_API_KEY` in your environment or enter it in the sidebar. The deterministic safety engine works without any API key.

---

## Execution Instructions

Run the primary application command from the project root:

```powershell
streamlit run src/app.py
```

On first launch, SQLite initializes automatically at `data/voiceguard.db` and evaluates the 16 sample transcripts through the live audit engine so dashboard metrics reflect persisted records.

**Deployed Application:** [https://voiceguard-ai-yubi.streamlit.app/](https://voiceguard-ai-yubi.streamlit.app/)

---

## Testing Commands

Run the full automated test suite:

```powershell
pytest -v
```

The initial engineering verification completed with **26 passed tests and 0 failures**. These results should be revalidated after subsequent code changes.

---

## Sample Screenshots & Dashboard Views

After launching the application, the UI presents five core views:

1. **Executive Dashboard**: Real-time KPI cards (Total Audited, Compliant, Non-Compliant, Critical Violations, Compliance Rate), Severity & Category distribution charts, Daily Violation Trend, and Recent Audit Activity.
2. **Conversation Auditor**: Transcript editor, `.txt`/`.json`/`.csv` file uploader, sample loader, speaker-attributed turn viewer, invariant checklist, violation evidence cards, and JSON report download.
3. **Audit History**: Searchable audit ledger with status/severity filters and full transcript/violation drill-down.
4. **Violation Explorer**: Cross-audit filtering by Severity, Policy Category, Compliance Status, and Date range with CSV export.
5. **Sample Suite & Benchmarks**: Live evaluation of all 16 scenarios (precision/recall/F1) and single-process latency benchmarking.

**Live Dashboard:** [Open VoiceGuard AI](https://voiceguard-ai-yubi.streamlit.app/)

---

## Limitations & Future Improvements

- **Prototype Storage**: Local SQLite (WAL mode) suits single-node evaluation and moderate concurrency; production deployment at 100,000 calls/day (~1.16 average calls/sec, with higher peak loads) should migrate to PostgreSQL with Kafka/RabbitMQ worker pools.
- **Deterministic vs. Semantic Nuance**: Rule-based pattern matching provides low latency and predictability, but subtle sarcasm, unfamiliar paraphrases, and multi-sentence indirect implications require further contextual evaluation and selective LLM escalation.
- **Privacy Detection**: Additional contextual validation is needed to improve detection of differently formatted personal identifiers and sensitive information.
- **Audio Ingestion**: Current input consumes text/JSON/CSV transcripts; adding streaming ASR (e.g., Whisper/Deepgram) upstream would enable near-real-time call monitoring.
- **Production Scalability**: The current implementation is a single-node Streamlit and SQLite prototype. Distributed processing and production-scale throughput require further benchmarking and validation.
