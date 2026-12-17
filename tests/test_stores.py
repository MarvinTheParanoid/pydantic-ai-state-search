"""Contract tests for InMemoryBlackboardStore and SqliteBlackboardStore."""

from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai_state_search.errors import (
    BlackboardConflictError,
    SearchAlreadyExistsError,
    SearchNotFoundError,
)
from pydantic_ai_state_search.models import FactInput, HintInput, IntentInput
from pydantic_ai_state_search.stores import (
    BlackboardStore,
    CommitPatch,
    SqliteBlackboardStore,
    commit_with_retry,
)


async def test_create_and_get_snapshot(store: BlackboardStore) -> None:
    snap = await store.create_search(
        's1',
        goal='Find why tests flake',
        constraints=['Do not modify production config'],
        initial_facts=[FactInput(statement='CI fails on ubuntu only', evidence='build #42')],
        initial_intents=[IntentInput(goal='Check timezone handling', priority=80)],
    )
    assert snap.metadata.search_id == 's1'
    assert snap.metadata.goal == 'Find why tests flake'
    assert snap.metadata.constraints == ['Do not modify production config']
    assert snap.metadata.status == 'running'
    assert snap.revision == 1
    assert [f.id for f in snap.facts] == ['F1']
    assert [i.id for i in snap.intents] == ['I1']
    assert snap.hints == []

    fetched = await store.get_snapshot('s1')
    assert fetched == snap


async def test_duplicate_and_missing_search_errors(store: BlackboardStore) -> None:
    await store.create_search('s1', goal='Goal 1')
    with pytest.raises(SearchAlreadyExistsError):
        await store.create_search('s1', goal='Goal 1 duplicate')
    with pytest.raises(SearchNotFoundError):
        await store.get_snapshot('missing')
    with pytest.raises(SearchNotFoundError):
        await store.commit('missing', expected_revision=1)


async def test_multi_field_commit_and_list_searches(store: BlackboardStore) -> None:
    snap1 = await store.create_search(
        's1',
        goal='Investigate latency',
        initial_intents=[IntentInput(goal='Profile DB queries', priority=90)],
    )
    await store.create_search('s2', goal='Audit auth middleware')

    claimed = snap1.intents[0].model_copy(update={'status': 'claimed', 'claimed_by': 'w1'})
    snap2 = await store.commit(
        's1',
        expected_revision=1,
        new_facts=[
            FactInput(
                statement='N+1 query in /orders',
                evidence='sqlalchemy echo log',
                source_intent_id='I1',
            )
        ],
        new_intents=[
            IntentInput(
                goal='Check missing index on orders.user_id',
                source_fact_ids=['F1'],
                priority=75,
            )
        ],
        updated_intents=[claimed],
        new_hints=[HintInput(text='Focus on read path first', author='user')],
        increment_step=True,
    )
    assert snap2.revision == 2
    assert snap2.metadata.step_count == 1
    assert [f.id for f in snap2.facts] == ['F1']
    assert snap2.facts[0].source_intent_id == 'I1'
    assert [i.id for i in snap2.intents] == ['I1', 'I2']
    assert snap2.intents[0].status == 'claimed'
    assert snap2.intents[0].claimed_by == 'w1'
    assert snap2.intents[1].source_fact_ids == ['F1']
    assert [h.id for h in snap2.hints] == ['H1']

    snap3 = await store.commit(
        's1',
        expected_revision=2,
        status='completed',
        final_answer='Missing index on orders.user_id causes full table scan.',
    )
    assert snap3.revision == 3
    assert snap3.metadata.status == 'completed'
    assert snap3.metadata.final_answer == 'Missing index on orders.user_id causes full table scan.'

    searches = await store.list_searches()
    assert [s.search_id for s in searches] == ['s1', 's2']


async def test_optimistic_locking_conflict(store: BlackboardStore) -> None:
    await store.create_search('s1', goal='Race test')
    await store.commit(
        's1',
        expected_revision=1,
        new_hints=[HintInput(text='First write', author='user')],
    )
    with pytest.raises(BlackboardConflictError) as exc_info:
        await store.commit(
            's1',
            expected_revision=1,
            new_hints=[HintInput(text='Stale write', author='parent_agent')],
        )
    assert exc_info.value.expected_revision == 1
    assert exc_info.value.actual_revision == 2


async def test_commit_with_retry(store: BlackboardStore) -> None:
    await store.create_search('s1', goal='Retry helper')
    updated = await commit_with_retry(
        store,
        's1',
        lambda _snap: CommitPatch(new_hints=[HintInput(text='Steer left', author='parent_agent')]),
    )
    assert updated.revision == 2
    assert len(updated.hints) == 1

    # Returning None skips commit
    unchanged = await commit_with_retry(store, 's1', lambda _snap: None)
    assert unchanged.revision == 2


async def test_sqlite_persists_across_store_instances(tmp_path: Path) -> None:
    db_file = tmp_path / 'persist.db'
    store_a = SqliteBlackboardStore(db_file)
    await store_a.create_search(
        'persisted',
        goal='Survive restart',
        constraints=['No mocks'],
        initial_intents=[IntentInput(goal='Check disk state', priority=60)],
    )
    await store_a.commit(
        'persisted',
        expected_revision=1,
        new_facts=[FactInput(statement='WAL enabled', evidence='pragma', source_intent_id='I1')],
        new_hints=[HintInput(text='Keep going', author='user')],
        increment_step=True,
    )

    store_b = SqliteBlackboardStore(db_file)
    reloaded = await store_b.get_snapshot('persisted')
    assert reloaded.revision == 2
    assert reloaded.metadata.step_count == 1
    assert reloaded.facts[0].id == 'F1'
    assert reloaded.intents[0].id == 'I1'
    assert reloaded.hints[0].id == 'H1'

    # Subsequent commit on new instance continues ID sequence cleanly
    after = await store_b.commit(
        'persisted',
        expected_revision=2,
        new_facts=[FactInput(statement='Second fact', evidence='log')],
    )
    assert [f.id for f in after.facts] == ['F1', 'F2']
