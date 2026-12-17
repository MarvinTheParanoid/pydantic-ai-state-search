"""In-memory BlackboardStore implementation."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic_ai_state_search.errors import (
    BlackboardConflictError,
    SearchAlreadyExistsError,
    SearchNotFoundError,
)
from pydantic_ai_state_search.models import (
    BlackboardSnapshot,
    Fact,
    FactInput,
    Hint,
    HintInput,
    Intent,
    IntentInput,
    SearchMetadata,
    SearchStatus,
)


@dataclass
class _SearchRecord:
    snapshot: BlackboardSnapshot
    lock: asyncio.Lock
    next_fact_seq: int = 1
    next_intent_seq: int = 1
    next_hint_seq: int = 1


class InMemoryBlackboardStore:
    """Thread-safe (asyncio) in-memory blackboard store with optimistic locking."""

    def __init__(self) -> None:
        self._records: dict[str, _SearchRecord] = {}
        self._registry_lock = asyncio.Lock()

    async def create_search(
        self,
        search_id: str,
        goal: str,
        constraints: Sequence[str] = (),
        initial_facts: Sequence[FactInput] = (),
        initial_intents: Sequence[IntentInput] = (),
    ) -> BlackboardSnapshot:
        now = datetime.now(UTC)
        async with self._registry_lock:
            if search_id in self._records:
                raise SearchAlreadyExistsError(search_id)

            facts: list[Fact] = []
            fact_seq = 1
            for item in initial_facts:
                facts.append(
                    Fact(
                        id=f'F{fact_seq}',
                        statement=item.statement,
                        evidence=item.evidence,
                        confidence=item.confidence,
                        source_intent_id=item.source_intent_id,
                        created_at=now,
                    )
                )
                fact_seq += 1

            intents: list[Intent] = []
            intent_seq = 1
            for item in initial_intents:
                intents.append(
                    Intent(
                        id=f'I{intent_seq}',
                        goal=item.goal,
                        source_fact_ids=list(item.source_fact_ids),
                        priority=item.priority,
                        created_at=now,
                    )
                )
                intent_seq += 1

            snapshot = BlackboardSnapshot(
                metadata=SearchMetadata(
                    search_id=search_id,
                    goal=goal,
                    constraints=list(constraints),
                    created_at=now,
                    updated_at=now,
                ),
                revision=1,
                facts=facts,
                intents=intents,
                hints=[],
            )
            self._records[search_id] = _SearchRecord(
                snapshot=snapshot,
                lock=asyncio.Lock(),
                next_fact_seq=fact_seq,
                next_intent_seq=intent_seq,
                next_hint_seq=1,
            )
            return snapshot.model_copy(deep=True)

    async def get_snapshot(self, search_id: str) -> BlackboardSnapshot:
        record = self._records.get(search_id)
        if record is None:
            raise SearchNotFoundError(search_id)
        async with record.lock:
            return record.snapshot.model_copy(deep=True)

    async def list_searches(self) -> list[SearchMetadata]:
        records = list(self._records.values())
        result: list[SearchMetadata] = []
        for record in records:
            async with record.lock:
                result.append(record.snapshot.metadata.model_copy(deep=True))
        result.sort(key=lambda m: m.created_at)
        return result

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
    ) -> BlackboardSnapshot:
        record = self._records.get(search_id)
        if record is None:
            raise SearchNotFoundError(search_id)

        async with record.lock:
            current = record.snapshot
            if current.revision != expected_revision:
                raise BlackboardConflictError(search_id, expected_revision, current.revision)

            now = datetime.now(UTC)
            facts = [f.model_copy(deep=True) for f in current.facts]
            for item in new_facts:
                facts.append(
                    Fact(
                        id=f'F{record.next_fact_seq}',
                        statement=item.statement,
                        evidence=item.evidence,
                        confidence=item.confidence,
                        source_intent_id=item.source_intent_id,
                        created_at=now,
                    )
                )
                record.next_fact_seq += 1

            updates_by_id = {intent.id: intent.model_copy(deep=True) for intent in updated_intents}
            intents = [
                updates_by_id[intent.id]
                if intent.id in updates_by_id
                else intent.model_copy(deep=True)
                for intent in current.intents
            ]
            for item in new_intents:
                intents.append(
                    Intent(
                        id=f'I{record.next_intent_seq}',
                        goal=item.goal,
                        source_fact_ids=list(item.source_fact_ids),
                        priority=item.priority,
                        created_at=now,
                    )
                )
                record.next_intent_seq += 1

            hints = [h.model_copy(deep=True) for h in current.hints]
            for item in new_hints:
                hints.append(
                    Hint(
                        id=f'H{record.next_hint_seq}',
                        text=item.text,
                        author=item.author,
                        created_at=now,
                    )
                )
                record.next_hint_seq += 1

            metadata = current.metadata.model_copy(deep=True)
            if status is not None:
                metadata.status = status
            if final_answer is not None:
                metadata.final_answer = final_answer
            if increment_step:
                metadata.step_count += 1
            metadata.updated_at = now

            next_snapshot = BlackboardSnapshot(
                metadata=metadata,
                revision=current.revision + 1,
                facts=facts,
                intents=intents,
                hints=hints,
            )
            record.snapshot = next_snapshot
            return next_snapshot.model_copy(deep=True)
