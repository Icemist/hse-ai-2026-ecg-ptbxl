"""Shared pytest setup: repo root on sys.path and an isolated database per session."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# Separate key for tests, never a service credential.
os.environ["JWT_SECRET"] = "test-only-key-for-ecg-api-at-least-32-bytes"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session", autouse=True)
def _session_database(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Never let the test suite touch ./data: point DATABASE_URL at a temp file."""
    from service.db import get_engine
    from service.models import Base

    db_file = tmp_path_factory.mktemp("db") / "session.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
    Base.metadata.create_all(get_engine())
    yield
