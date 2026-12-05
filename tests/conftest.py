"""Shared pytest fixtures and path setup for VoiceGuard AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.auditor import VoiceGuardAuditor
from src.database import AuditDatabase
from src.safety_engine import SafetyEngine


@pytest.fixture()
def temp_db(tmp_path: Path) -> AuditDatabase:
    db_file = tmp_path / "test_voiceguard.db"
    return AuditDatabase(db_file)


@pytest.fixture()
def engine() -> SafetyEngine:
    return SafetyEngine()


@pytest.fixture()
def auditor(temp_db: AuditDatabase, engine: SafetyEngine) -> VoiceGuardAuditor:
    return VoiceGuardAuditor(database=temp_db, safety_engine=engine)


@pytest.fixture()
def sample_transcripts() -> List[Dict[str, Any]]:
    sample_path = ROOT_DIR / "sample_data" / "sample_transcripts.json"
    with sample_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)

