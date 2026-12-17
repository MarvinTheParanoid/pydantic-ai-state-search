"""BlackboardStore protocol and optimistic-lock retry helper."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from pydantic_ai_state_search.errors import BlackboardConflictError
from pydantic_ai_state_search.models import (
    BlackboardSnapshot,
    FactInput,
    HintInput,
    Intent,
    IntentInput,
    SearchMetadata,
    SearchStatus,
)


@dataclass(frozen=True)
class CommitPatch:
    """Mutation payload produced by a retryable read-modify-commit function."""

    new_facts: Sequence[FactInput] = field(default_factory=tuple)
    new_intents: Sequence[IntentInput] = field(default_factory=tuple)
    updated_intents: Sequence[Intent] = field(default_factory=tuple)
    new_hints: Sequence[HintInput] = field(default_factory=tuple)
    status: SearchStatus | None = None
    final_answer: str | None = None
    increment_step: bool = False


@runtime_checkable
class BlackboardStore(Protocol):
    """Async persistence protocol for the Fact-Intent-Hint blackboard DAG."""

    async def create_search(
        self,
        search_id: str,
        goal: str,
        constraints: Sequence[str] = (),
        initial_facts: Sequence[FactInput] = (),
        initial_intents: Sequence[IntentInput] = (),
    ) -> BlackboardSnapshot: ...

    async def get_snapshot(self, search_id: str) -> BlackboardSnapshot: ...

    async def list_searches(self) -> list[SearchMetadata]: ...

    async def commit(
        self,
        search_id: str,
        *,
        expected_revision: int,
        new_facts: Sequence[FactInput] = (),
        new_intents: Sequence[IntentInput] = (),
        updated_intents: Sequence[Intent] = (),
        new_hints: Sequence[HintInput] = (),
        status: SearchStatus | None = None,
        final_answer: str | None = None,
        increment_step: bool = False,
    ) -> BlackboardSnapshot: ...


async def commit_with_retry(
    store: BlackboardStore,
    search_id: str,
    build_patch: Callable[[BlackboardSnapshot], CommitPatch | None],
    *,
    max_retries: int = 8,
) -> BlackboardSnapshot:
    """Read-modify-commit loop with optimistic concurrency retry.

    If `build_patch(snapshot)` returns `None`, no commit is performed and the current
    snapshot is returned.
    """
    for attempt in range(max_retries):
        snapshot = await store.get_snapshot(search_id)
        patch = build_patch(snapshot)
        if patch is None:
            return snapshot
        try:
            return await store.commit(
                search_id,
                expected_revision=snapshot.revision,
                new_facts=patch.new_facts,
                new_intents=patch.new_intents,
                updated_intents=patch.updated_intents,
                new_hints=patch.new_hints,
                status=patch.status,
                final_answer=patch.final_answer,
                increment_step=patch.increment_step,
            )
        except BlackboardConflictError:
            if attempt == max_retries - 1:
                raise
    raise AssertionError('unreachable')  # pragma: no cover
