"""Frontier scheduling and stall-detection policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic_ai_state_search.models import BlackboardSnapshot, Intent


@runtime_checkable
class FrontierPolicy(Protocol):
    """Scheduling, synthesis-trigger, and stall-detection policy for the dispatcher."""

    def select_intents(self, snapshot: BlackboardSnapshot, limit: int) -> list[Intent]: ...

    def should_run_reason(
        self,
        snapshot: BlackboardSnapshot,
        *,
        last_reason_revision: int,
        max_concurrency: int,
    ) -> bool: ...

    def is_stalled(
        self,
        snapshot: BlackboardSnapshot,
        consecutive_empty_rounds: int,
    ) -> bool: ...


@dataclass
class DefaultFrontierPolicy:
    """Default priority + FIFO frontier policy with revision-aware Reason triggers."""

    empty_round_threshold: int = 3

    def select_intents(self, snapshot: BlackboardSnapshot, limit: int) -> list[Intent]:
        """Return up to `limit` open intents sorted by priority desc, then created_at asc."""
        if limit <= 0:
            return []
        open_intents = [intent for intent in snapshot.intents if intent.status == 'open']
        open_intents.sort(key=lambda i: (-i.priority, i.created_at, i.id))
        return open_intents[:limit]

    def should_run_reason(
        self,
        snapshot: BlackboardSnapshot,
        *,
        last_reason_revision: int,
        max_concurrency: int,
    ) -> bool:
        """Run Reason when idle or when new info arrived with spare concurrency."""
        if snapshot.metadata.status != 'running':
            return False
        open_count = sum(1 for intent in snapshot.intents if intent.status == 'open')
        claimed_count = sum(1 for intent in snapshot.intents if intent.status == 'claimed')
        if open_count == 0 and claimed_count == 0:
            return True
        return (
            snapshot.revision > last_reason_revision
            and (open_count + claimed_count) < max_concurrency
        )

    def is_stalled(
        self,
        snapshot: BlackboardSnapshot,
        consecutive_empty_rounds: int,
    ) -> bool:
        """Return True if empty rounds hit threshold or no open/claimed intents remain."""
        if consecutive_empty_rounds >= self.empty_round_threshold:
            return True
        has_active = any(intent.status in ('open', 'claimed') for intent in snapshot.intents)
        return not has_active
