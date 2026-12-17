"""Shared pytest fixtures for pydantic-ai-state-search."""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai_state_search.stores import (
    BlackboardStore,
    InMemoryBlackboardStore,
    SqliteBlackboardStore,
)


@pytest.fixture(params=['memory', 'sqlite'])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> BlackboardStore:
    """Parametrized BlackboardStore fixture covering both InMemory and SQLite backends."""
    if request.param == 'memory':
        return InMemoryBlackboardStore()
    return SqliteBlackboardStore(tmp_path / 'blackboard.db')
