"""Tests for FrontierPolicy and SnapshotProjector."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace

from pydantic_ai_state_search.models import (
    BlackboardSnapshot,
    Fact,
    Hint,
    Intent,
    SearchMetadata,
    SearchStatus,
)
from pydantic_ai_state_search.policy import DefaultFrontierPolicy
from pydantic_ai_state_search.snapshot import SnapshotProjector


def _make_snapshot(
    *,
    revision: int = 1,
    facts: list[Fact] | None = None,
    intents: list[Intent] | None = None,
    hints: list[Hint] | None = None,
    status: SearchStatus = 'running',
) -> BlackboardSnapshot:
    return BlackboardSnapshot(
        metadata=SearchMetadata(search_id='s1', goal='Find root cause', status=status),
        revision=revision,
        facts=facts or [],
        intents=intents or [],
        hints=hints or [],
    )


def test_select_intents_priority_and_fifo() -> None:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    intents = [
        Intent(id='I1', goal='Low', priority=10, created_at=t0),
        Intent(id='I2', goal='High later', priority=90, created_at=t0 + timedelta(seconds=5)),
        Intent(id='I3', goal='High earlier', priority=90, created_at=t0),
        Intent(id='I4', goal='Claimed high', priority=100, status='claimed', created_at=t0),
        Intent(id='I5', goal='Dropped', priority=100, status='dropped', created_at=t0),
    ]
    policy = DefaultFrontierPolicy()
    selected = policy.select_intents(_make_snapshot(intents=intents), limit=2)
    assert [i.id for i in selected] == ['I3', 'I2']


def test_should_run_reason_does_not_spin_while_claimed() -> None:
    policy = DefaultFrontierPolicy()

    # Pool is completely idle -> run Reason
    idle = _make_snapshot(revision=1, intents=[])
    assert policy.should_run_reason(idle, last_reason_revision=1, max_concurrency=3) is True

    # Two intents claimed, revision unchanged since Reason -> do NOT spin
    in_flight = _make_snapshot(
        revision=2,
        intents=[
            Intent(id='I1', goal='A', status='claimed'),
            Intent(id='I2', goal='B', status='claimed'),
        ],
    )
    assert policy.should_run_reason(in_flight, last_reason_revision=2, max_concurrency=3) is False

    # New fact/hint bumped revision AND we have spare capacity (2 < 3) -> run Reason
    assert policy.should_run_reason(in_flight, last_reason_revision=1, max_concurrency=3) is True

    # Pool is at full concurrency (3 == 3) -> wait before running Reason
    full = _make_snapshot(
        revision=3,
        intents=[
            Intent(id='I1', goal='A', status='claimed'),
            Intent(id='I2', goal='B', status='claimed'),
            Intent(id='I3', goal='C', status='claimed'),
        ],
    )
    assert policy.should_run_reason(full, last_reason_revision=1, max_concurrency=3) is False


def test_is_stalled() -> None:
    policy = DefaultFrontierPolicy(empty_round_threshold=3)
    with_open = _make_snapshot(intents=[Intent(id='I1', goal='A', status='open')])
    assert policy.is_stalled(with_open, consecutive_empty_rounds=0) is False
    assert policy.is_stalled(with_open, consecutive_empty_rounds=3) is True

    only_done = _make_snapshot(intents=[Intent(id='I1', goal='A', status='done')])
    assert policy.is_stalled(only_done, consecutive_empty_rounds=0) is True


async def test_snapshot_projection_inline_vs_workspace_file(tmp_path: Path) -> None:
    projector = SnapshotProjector(inline_node_threshold=5, recent_facts_count=2)
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))

    small = _make_snapshot(
        facts=[Fact(id='F1', statement='Small fact', evidence='line 12')],
        intents=[Intent(id='I1', goal='Check auth')],
    )
    md, path = await projector.project_for_explore(small, workspace=workspace)
    assert path is None
    assert 'Small fact' in md
    assert 'line 12' in md

    large_facts = [
        Fact(id=f'F{i}', statement=f'Fact number {i}', evidence=f'verbose evidence {i}')
        for i in range(1, 7)
    ]
    large = _make_snapshot(
        facts=large_facts,
        intents=[Intent(id='I1', goal='Check cache', status='dropped', drop_reason='ruled out')],
        hints=[Hint(id='H1', text='Check logs', author='user')],
    )
    md_large, file_path = await projector.project_for_explore(large, workspace=workspace)
    assert file_path == '.state-search/s1/snapshot.json'
    written = tmp_path / '.state-search' / 's1' / 'snapshot.json'
    assert written.exists()
    data = json.loads(written.read_text(encoding='utf-8'))
    assert len(data['facts']) == 6
    assert 'Full Snapshot File' in md_large

    # Reason gets compact inline view (all fact statements, no verbose evidence)
    reason_md = projector.render_for_reason(large)
    assert 'Fact number 1' in reason_md
    assert 'Fact number 6' in reason_md
    assert 'verbose evidence 1' not in reason_md
    assert 'ruled out' in reason_md
