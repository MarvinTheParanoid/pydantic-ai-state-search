"""Single-writer asyncio OODA dispatcher for state-space search."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, AbstractContextManager, asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from opentelemetry import trace
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelSource
from pydantic_ai.workspaces import Workspace

from pydantic_ai_state_search.models import (
    BlackboardSnapshot,
    ExploreResult,
    FactInput,
    Hint,
    Intent,
    IntentInput,
    ReasonDecision,
    SearchProgress,
    WorkerProgress,
)
from pydantic_ai_state_search.parts import MilestoneKind, SearchHintPart, SearchMilestonePart
from pydantic_ai_state_search.policy import DefaultFrontierPolicy, FrontierPolicy
from pydantic_ai_state_search.snapshot import SnapshotProjector
from pydantic_ai_state_search.stores.base import BlackboardStore, CommitPatch, commit_with_retry
from pydantic_ai_state_search.workers import (
    WorkerHandle,
    WorkerRuntimeConfig,
    run_bootstrap,
    run_explore,
    run_reason,
)

_TRACER = trace.get_tracer('pydantic_ai_state_search')

WorkspaceFactory = Callable[[str], Any]
MilestoneCallback = Callable[[SearchMilestonePart], None]
SnapshotCallback = Callable[[BlackboardSnapshot], None]


@dataclass(frozen=True)
class DispatcherConfig:
    """Loop limits and behavior for a SearchDispatcher."""

    max_concurrency: int = 3
    max_steps: int = 30
    skip_bootstrap: bool = False
    checkpoint_every_n_intents: int = 5


@asynccontextmanager
async def _enter_worker_workspace(
    workspace_factory: WorkspaceFactory | None,
    worker_id: str,
) -> AsyncGenerator[list[AbstractCapability[Any]]]:
    """Acquire and cleanly tear down a per-worker workspace capability if configured."""
    if workspace_factory is None:
        yield []
        return

    resource = workspace_factory(worker_id)
    if inspect.isawaitable(resource):
        resource = await resource

    if isinstance(resource, AbstractAsyncContextManager):
        async with resource as cap:
            yield [cap] if isinstance(cap, AbstractCapability) else []
        return

    if isinstance(resource, AbstractContextManager):
        with resource as cap:
            yield [cap] if isinstance(cap, AbstractCapability) else []
        return

    try:
        yield [resource] if isinstance(resource, AbstractCapability) else []
    finally:
        aclose = getattr(resource, 'aclose', None)
        close = getattr(resource, 'close', None)
        if callable(aclose):
            res = aclose()
            if inspect.isawaitable(res):
                await res
        elif callable(close):
            close()


def _format_milestone_content(
    snapshot: BlackboardSnapshot,
    kind: MilestoneKind,
    detail: str | None = None,
) -> str:
    meta = snapshot.metadata
    confirmed = [f for f in snapshot.facts if f.confidence == 'confirmed']
    open_count = sum(1 for i in snapshot.intents if i.status == 'open')
    claimed_count = sum(1 for i in snapshot.intents if i.status == 'claimed')
    dropped_count = sum(1 for i in snapshot.intents if i.status == 'dropped')

    lines = [
        f'State-space search `{meta.search_id}` reached milestone `{kind}` '
        f'(status={meta.status}, step={meta.step_count}).',
        f'Goal: {meta.goal}',
    ]
    if meta.final_answer:
        lines.append(f'Final Answer: {meta.final_answer}')
    if detail:
        lines.append(f'Detail: {detail}')
    if confirmed:
        top_ids = ', '.join(f.id for f in confirmed[-5:])
        lines.append(f'Supporting Facts ({len(confirmed)} confirmed; latest: {top_ids})')
    lines.append(f'Frontier: {open_count} open, {claimed_count} claimed, {dropped_count} dropped.')
    return '\n'.join(lines)


class SearchDispatcher:
    """Runs the three-phase Cairn OODA loop (Bootstrap -> Reason -> Explore) for one search."""

    def __init__(
        self,
        *,
        search_id: str,
        store: BlackboardStore,
        worker_config: WorkerRuntimeConfig,
        dispatcher_config: DispatcherConfig | None = None,
        policy: FrontierPolicy | None = None,
        projector: SnapshotProjector | None = None,
        workspace: Workspace | None = None,
        workspace_factory: WorkspaceFactory | None = None,
        on_milestone: MilestoneCallback | None = None,
        on_snapshot: SnapshotCallback | None = None,
    ) -> None:
        self.search_id = search_id
        self.store = store
        self.worker_config = worker_config
        self.config = dispatcher_config or DispatcherConfig()
        self.policy: FrontierPolicy = policy or DefaultFrontierPolicy()
        self.projector = projector or SnapshotProjector()
        self.workspace = workspace
        self.workspace_factory = workspace_factory
        self._on_milestone = on_milestone
        self._on_snapshot = on_snapshot
        self.stop_event = asyncio.Event()
        self._worker_counter = 0
        self.progress = SearchProgress()
        self._active_handles: dict[str, WorkerHandle] = {}

    def request_stop(self) -> None:
        """Signal the dispatcher to stop cleanly at the next cancellation point."""
        self.stop_event.set()

    def broadcast_hint(self, hint: Hint) -> int:
        """Forward a newly committed Hint with priority='asap' to all running workers."""
        part = SearchHintPart(
            content=hint.text,
            source=ModelSource('state_space_search'),
            search_id=self.search_id,
            hint_id=hint.id,
            author=hint.author,
        )
        nudged = 0
        for handle in list(self._active_handles.values()):
            if handle.steer(part):
                nudged += 1
        return nudged

    def _add_usage(self, tokens: int, cost: Decimal) -> None:
        self.progress.completed_tokens += tokens
        self.progress.completed_cost += cost

    def _emit_snapshot(self, snapshot: BlackboardSnapshot) -> None:
        if self._on_snapshot is not None:
            self._on_snapshot(snapshot)

    def _emit_milestone(
        self,
        snapshot: BlackboardSnapshot,
        kind: MilestoneKind,
        detail: str | None = None,
    ) -> None:
        if self._on_milestone is None:
            return
        part = SearchMilestonePart(
            content=_format_milestone_content(snapshot, kind, detail=detail),
            source=ModelSource('state_space_search'),
            search_id=self.search_id,
            milestone=kind,
        )
        self._on_milestone(part)

    def _shared_workspace_backend(self) -> Any:
        if self.workspace_factory is not None:
            return None
        if self.workspace is not None and self.workspace.attached:
            return self.workspace.backend
        return None

    async def run(self) -> BlackboardSnapshot:
        """Execute the search loop until completion, stall, failure, or cancellation."""
        with _TRACER.start_as_current_span(
            f'state_space_search {self.search_id}',
            attributes={
                'search_id': self.search_id,
                'max_concurrency': self.config.max_concurrency,
                'max_steps': self.config.max_steps,
                'skip_bootstrap': self.config.skip_bootstrap,
            },
        ) as root_span:
            snapshot = await self._run_loop(root_span)
            root_span.set_attribute('status', snapshot.metadata.status)
            root_span.set_attribute('step_count', snapshot.metadata.step_count)
            root_span.set_attribute('facts_count', len(snapshot.facts))
            root_span.set_attribute('intents_count', len(snapshot.intents))
            root_span.set_attribute('total_tokens', self.progress.total_tokens)
            root_span.set_attribute('total_cost_usd', float(self.progress.total_cost))
            return snapshot

    async def _run_loop(self, root_span: trace.Span) -> BlackboardSnapshot:
        active_tasks: dict[asyncio.Task[ExploreResult], Intent] = {}
        last_reason_revision = 0
        consecutive_empty_rounds = 0
        completed_intents = 0

        try:
            snapshot = await self.store.get_snapshot(self.search_id)
            root_span.set_attribute('goal', snapshot.metadata.goal)
            self._emit_snapshot(snapshot)

            # Phase 1: Optional Bootstrap
            should_bootstrap = (
                not self.config.skip_bootstrap
                and not snapshot.intents
                and snapshot.metadata.step_count == 0
                and snapshot.metadata.status == 'running'
            )
            if should_bootstrap:
                snapshot = await self._run_bootstrap_phase(snapshot)
                self._emit_snapshot(snapshot)
                if snapshot.metadata.status != 'running':
                    return snapshot

            # Main OODA loop (Phase 2 Reason <-> Phase 3 Explore)
            while not self.stop_event.is_set():
                snapshot = await self.store.get_snapshot(self.search_id)
                self._emit_snapshot(snapshot)
                if snapshot.metadata.status != 'running':
                    break

                if snapshot.metadata.step_count >= self.config.max_steps and not active_tasks:
                    snapshot = await self._mark_terminal(
                        'stalled', detail=f'Reached max_steps ({self.config.max_steps}).'
                    )
                    return snapshot

                # Phase 2: Reason (pure graph synthesis)
                if (
                    snapshot.metadata.step_count < self.config.max_steps
                    and self.policy.should_run_reason(
                        snapshot,
                        last_reason_revision=last_reason_revision,
                        max_concurrency=self.config.max_concurrency,
                    )
                ):
                    reason_md = self.projector.render_for_reason(snapshot)
                    with _TRACER.start_as_current_span(
                        f'state_space_search.reason (step {snapshot.metadata.step_count + 1})',
                        attributes={
                            'search_id': self.search_id,
                            'step': snapshot.metadata.step_count + 1,
                            'facts_count': len(snapshot.facts),
                        },
                    ) as reason_span:
                        decision = await run_reason(
                            snapshot_markdown=reason_md,
                            config=self.worker_config,
                            on_usage=self._add_usage,
                        )
                        reason_span.set_attribute('outcome', decision.outcome)
                        reason_span.set_attribute('new_intents', len(decision.new_intents))
                        reason_span.set_attribute('dropped_intents', len(decision.drop_intents))
                    snapshot = await self._apply_reason_decision(decision)
                    self._emit_snapshot(snapshot)
                    last_reason_revision = snapshot.revision

                    if snapshot.metadata.status == 'completed':
                        await self._cancel_active_tasks(active_tasks)
                        self._emit_milestone(snapshot, 'completed')
                        return snapshot
                    if snapshot.metadata.status == 'stalled':
                        await self._cancel_active_tasks(active_tasks)
                        self._emit_milestone(
                            snapshot,
                            'stalled',
                            detail=decision.rationale or 'Reason determined goal is unsolvable.',
                        )
                        return snapshot

                # Phase 3: Claim and spawn concurrent Explore workers
                available_slots = self.config.max_concurrency - len(active_tasks)
                if available_slots > 0 and snapshot.metadata.step_count < self.config.max_steps:
                    candidates = self.policy.select_intents(snapshot, available_slots)
                    if candidates:
                        claimed_intents, snapshot = await self._claim_intents(candidates)
                        self._emit_snapshot(snapshot)
                        for intent in claimed_intents:
                            task = asyncio.create_task(
                                self._run_explore_worker(intent, snapshot),
                                name=f'explore-{self.search_id}-{intent.id}',
                            )
                            active_tasks[task] = intent

                if not active_tasks:
                    snapshot = await self.store.get_snapshot(self.search_id)
                    if self.policy.is_stalled(snapshot, consecutive_empty_rounds):
                        snapshot = await self._mark_terminal(
                            'stalled',
                            detail='No viable open intents remain on the frontier.',
                        )
                        return snapshot
                    continue

                # Wait for either a worker to complete or a stop signal
                stop_waiter = asyncio.create_task(self.stop_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        [*active_tasks.keys(), stop_waiter],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not stop_waiter.done():
                        stop_waiter.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await stop_waiter

                if self.stop_event.is_set():
                    break

                finished_workers = [t for t in list(active_tasks) if t in done]
                for task in finished_workers:
                    intent = active_tasks.pop(task)
                    facts_added, snapshot = await self._finalize_explore_worker(intent, task)
                    self._emit_snapshot(snapshot)
                    completed_intents += 1
                    if facts_added > 0:
                        consecutive_empty_rounds = 0
                    else:
                        consecutive_empty_rounds += 1

                    if (
                        self.config.checkpoint_every_n_intents > 0
                        and completed_intents % self.config.checkpoint_every_n_intents == 0
                        and snapshot.metadata.status == 'running'
                    ):
                        self._emit_milestone(
                            snapshot,
                            'progress_checkpoint',
                            detail=f'Completed {completed_intents} exploration intents.',
                        )

            # Clean stop requested via stop_event
            await self._cancel_active_tasks(active_tasks)
            return await self._mark_stopped_safe()
        except asyncio.CancelledError:
            await self._cancel_active_tasks(active_tasks)
            await self._mark_stopped_safe()
            raise
        except Exception as exc:
            await self._cancel_active_tasks(active_tasks)
            snapshot = await self._mark_terminal('failed', detail=str(exc))
            return snapshot
        finally:
            self.progress.ended_at = time.monotonic()

    async def _run_bootstrap_phase(self, snapshot: BlackboardSnapshot) -> BlackboardSnapshot:
        worker_id = self._next_worker_id('bootstrap')
        snapshot_md, _ = await self.projector.project_for_explore(
            snapshot,
            workspace=self.workspace if self.workspace_factory is None else None,
        )
        handle = WorkerHandle(
            progress=WorkerProgress(
                worker_id=worker_id,
                phase='bootstrap',
                request_limit=self.worker_config.worker_request_limit,
            )
        )
        self._active_handles[worker_id] = handle
        self.progress.active_workers[worker_id] = handle.progress
        with _TRACER.start_as_current_span(
            'state_space_search.bootstrap',
            attributes={'search_id': self.search_id, 'worker_id': worker_id},
        ) as span:
            try:
                async with _enter_worker_workspace(self.workspace_factory, worker_id) as extra_caps:
                    result = await run_bootstrap(
                        goal=snapshot.metadata.goal,
                        constraints=snapshot.metadata.constraints,
                        snapshot_markdown=snapshot_md,
                        config=self.worker_config,
                        workspace=self._shared_workspace_backend(),
                        extra_capabilities=extra_caps,
                        handle=handle,
                    )
                span.set_attribute('solved', result.solved)
                span.set_attribute('facts_added', len(result.facts))
                span.set_attribute('requests', handle.progress.requests)
                span.set_attribute('total_tokens', handle.progress.total_tokens)
            finally:
                self._active_handles.pop(worker_id, None)
                self.progress.active_workers.pop(worker_id, None)
                self.progress.completed_tokens += handle.progress.total_tokens
                self.progress.completed_cost += handle.progress.cost

        facts = [
            FactInput(
                statement=f.statement,
                evidence=f.evidence,
                confidence=f.confidence,
                source_intent_id=None,
            )
            for f in result.facts
        ]
        if result.solved:
            updated = await commit_with_retry(
                self.store,
                self.search_id,
                lambda _s: CommitPatch(
                    new_facts=facts,
                    status='completed',
                    final_answer=result.final_answer
                    or result.summary
                    or 'Solved during bootstrap.',
                    increment_step=True,
                ),
            )
            self._emit_milestone(updated, 'completed')
            return updated

        return await commit_with_retry(
            self.store,
            self.search_id,
            lambda _s: CommitPatch(new_facts=facts, increment_step=True),
        )

    async def _apply_reason_decision(self, decision: ReasonDecision) -> BlackboardSnapshot:
        max_new = self.worker_config.max_intents_per_reason

        def _build_patch(snap: BlackboardSnapshot) -> CommitPatch:
            if decision.outcome == 'goal_reached':
                return CommitPatch(
                    status='completed',
                    final_answer=decision.final_answer or decision.rationale or 'Goal reached.',
                    increment_step=True,
                )
            if decision.outcome == 'unsolvable':
                return CommitPatch(status='stalled', increment_step=True)

            valid_fact_ids = {f.id for f in snap.facts} | {'origin'}
            intents_by_id = {i.id: i for i in snap.intents}

            updated_intents: list[Intent] = []
            for drop in decision.drop_intents:
                existing = intents_by_id.get(drop.intent_id)
                if existing is not None and existing.status in ('open', 'claimed'):
                    updated_intents.append(
                        existing.model_copy(
                            update={
                                'status': 'dropped',
                                'drop_reason': drop.reason,
                                'claimed_by': None,
                            }
                        )
                    )

            new_intents: list[IntentInput] = []
            for proposed in decision.new_intents[:max_new]:
                cleaned_sources = [fid for fid in proposed.source_fact_ids if fid in valid_fact_ids]
                if not cleaned_sources:
                    cleaned_sources = ['origin']
                new_intents.append(
                    IntentInput(
                        goal=proposed.goal,
                        source_fact_ids=cleaned_sources,
                        priority=proposed.priority,
                    )
                )

            return CommitPatch(
                new_intents=new_intents,
                updated_intents=updated_intents,
                increment_step=True,
            )

        return await commit_with_retry(self.store, self.search_id, _build_patch)

    async def _claim_intents(
        self, candidates: list[Intent]
    ) -> tuple[list[Intent], BlackboardSnapshot]:
        candidate_ids = [c.id for c in candidates]
        claimed_holder: list[Intent] = []

        def _build_patch(snap: BlackboardSnapshot) -> CommitPatch | None:
            claimed_holder.clear()
            by_id = {i.id: i for i in snap.intents}
            updates: list[Intent] = []
            for cid in candidate_ids:
                current = by_id.get(cid)
                if current is not None and current.status == 'open':
                    worker_id = self._next_worker_id(cid)
                    claimed = current.model_copy(
                        update={'status': 'claimed', 'claimed_by': worker_id}
                    )
                    updates.append(claimed)
                    claimed_holder.append(claimed)
            if not updates:
                return None
            return CommitPatch(updated_intents=updates)

        snapshot = await commit_with_retry(self.store, self.search_id, _build_patch)
        return claimed_holder, snapshot

    async def _run_explore_worker(
        self, intent: Intent, snapshot: BlackboardSnapshot
    ) -> ExploreResult:
        worker_id = intent.claimed_by or self._next_worker_id(intent.id)
        snapshot_md, _ = await self.projector.project_for_explore(
            snapshot,
            workspace=self.workspace if self.workspace_factory is None else None,
        )
        handle = WorkerHandle(
            progress=WorkerProgress(
                worker_id=worker_id,
                phase='explore',
                intent_id=intent.id,
                request_limit=self.worker_config.worker_request_limit,
            )
        )
        self._active_handles[worker_id] = handle
        self.progress.active_workers[worker_id] = handle.progress
        with _TRACER.start_as_current_span(
            f'state_space_search.explore {intent.id}',
            attributes={
                'search_id': self.search_id,
                'intent_id': intent.id,
                'intent_goal': intent.goal,
                'priority': intent.priority,
                'worker_id': worker_id,
            },
        ) as span:
            try:
                async with _enter_worker_workspace(self.workspace_factory, worker_id) as extra_caps:
                    result = await run_explore(
                        intent=intent,
                        snapshot_markdown=snapshot_md,
                        config=self.worker_config,
                        workspace=self._shared_workspace_backend(),
                        extra_capabilities=extra_caps,
                        handle=handle,
                    )
                span.set_attribute('facts_added', len(result.facts))
                span.set_attribute('requests', handle.progress.requests)
                span.set_attribute('total_tokens', handle.progress.total_tokens)
                return result
            finally:
                self._active_handles.pop(worker_id, None)
                self.progress.active_workers.pop(worker_id, None)
                self.progress.completed_tokens += handle.progress.total_tokens
                self.progress.completed_cost += handle.progress.cost

    async def _finalize_explore_worker(
        self,
        intent: Intent,
        task: asyncio.Task[ExploreResult],
    ) -> tuple[int, BlackboardSnapshot]:
        try:
            result = task.result()
        except asyncio.CancelledError:
            snap = await self.store.get_snapshot(self.search_id)
            return 0, snap
        except Exception as exc:
            err_reason = f'worker_error: {type(exc).__name__}: {exc}'
            snap = await commit_with_retry(
                self.store,
                self.search_id,
                lambda s: self._patch_intent_status(
                    s, intent.id, 'dropped', drop_reason=err_reason
                ),
            )
            return 0, snap

        facts = [
            FactInput(
                statement=f.statement,
                evidence=f.evidence,
                confidence=f.confidence,
                source_intent_id=intent.id,
            )
            for f in result.facts
        ]

        def _build_patch(snap: BlackboardSnapshot) -> CommitPatch:
            target = next((i for i in snap.intents if i.id == intent.id), None)
            updates: list[Intent] = []
            if target is not None and target.status == 'claimed':
                if facts:
                    updates.append(target.model_copy(update={'status': 'done', 'claimed_by': None}))
                else:
                    updates.append(
                        target.model_copy(
                            update={
                                'status': 'dropped',
                                'drop_reason': 'no_findings',
                                'claimed_by': None,
                            }
                        )
                    )
            return CommitPatch(new_facts=facts, updated_intents=updates, increment_step=True)

        updated = await commit_with_retry(self.store, self.search_id, _build_patch)
        return len(facts), updated

    @staticmethod
    def _patch_intent_status(
        snap: BlackboardSnapshot,
        intent_id: str,
        status: str,
        *,
        drop_reason: str | None = None,
    ) -> CommitPatch | None:
        target = next((i for i in snap.intents if i.id == intent_id), None)
        if target is None:
            return None
        updated = target.model_copy(
            update={'status': status, 'drop_reason': drop_reason, 'claimed_by': None}
        )
        return CommitPatch(updated_intents=[updated], increment_step=True)

    async def _mark_terminal(
        self,
        status: MilestoneKind,
        *,
        detail: str | None = None,
    ) -> BlackboardSnapshot:
        assert status in ('completed', 'stalled', 'failed', 'stopped')
        updated = await commit_with_retry(
            self.store,
            self.search_id,
            lambda s: CommitPatch(status=status) if s.metadata.status == 'running' else None,
        )
        self._emit_snapshot(updated)
        self._emit_milestone(updated, status, detail=detail)
        return updated

    async def _mark_stopped_safe(self) -> BlackboardSnapshot:
        async def _commit_stop() -> BlackboardSnapshot:
            return await commit_with_retry(
                self.store,
                self.search_id,
                lambda s: CommitPatch(status='stopped') if s.metadata.status == 'running' else None,
            )

        updated = await asyncio.shield(_commit_stop())
        self._emit_snapshot(updated)
        return updated

    async def _cancel_active_tasks(
        self, active_tasks: dict[asyncio.Task[ExploreResult], Intent]
    ) -> None:
        if not active_tasks:
            return
        tasks = list(active_tasks.keys())
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        active_tasks.clear()

    def _next_worker_id(self, suffix: str) -> str:
        self._worker_counter += 1
        return f'w{self._worker_counter}-{suffix}'
