"""StateSpaceSearch AbstractCapability for Pydantic AI agents."""

from __future__ import annotations

import weakref
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Self, cast
from uuid import uuid4

from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentNode,
    NodeResult,
    WrapRunHandler,
    on_event,
)
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.in_flight import InFlightWork
from pydantic_ai.messages import EnqueuedMessagesEvent
from pydantic_ai.models import KnownModelName, Model
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.tools import DeferredToolRequests, RunContext
from pydantic_ai.toolsets import AgentToolset, FunctionToolset
from pydantic_ai_harness._report_delivery import enqueue_while_open

from pydantic_ai_state_search.dispatcher import (
    DispatcherConfig,
    SearchDispatcher,
    WorkspaceFactory,
)
from pydantic_ai_state_search.errors import SearchNotFoundError
from pydantic_ai_state_search.models import FactInput, HintInput, IntentInput
from pydantic_ai_state_search.policy import DefaultFrontierPolicy, FrontierPolicy
from pydantic_ai_state_search.registry import (
    ActiveSearchInfo,
    SearchRegistry,
    SearchRunBinding,
    bind_search_run,
)
from pydantic_ai_state_search.snapshot import SnapshotProjector
from pydantic_ai_state_search.stores.base import BlackboardStore, CommitPatch, commit_with_retry
from pydantic_ai_state_search.stores.memory import InMemoryBlackboardStore
from pydantic_ai_state_search.workers import ResponseCallback, WorkerRuntimeConfig

if TYPE_CHECKING:
    from pydantic_ai import AgentRunResult
    from pydantic_ai._instructions import AgentInstructions

_KIND = 'state_space_search'

_INSTRUCTIONS = """\
You have access to a blackboard-coordinated `StateSpaceSearch` capability (`start_search`, \
`inspect_search`, `inject_hint`, `stop_search`).
Use `start_search` ONLY for high-branching, unknown-topology investigations (root-causing \
flaky/distributed bugs, multi-hypothesis performance tuning, or exploring undocumented \
systems)—never for routine code edits or known-path tasks.
After calling `start_search`, do NOT busy-poll `inspect_search`; continue independent work or end \
your response and wait for `<search_milestone>` wake-ups. Use `inject_hint` to steer an active \
search and `stop_search` to cancel it early.\
"""


@dataclass
class StateSpaceSearch(AbstractCapability[Any]):
    """Blackboard-coordinated multi-worker state-space search capability.

    With `registry=None` (default), searches are scoped to a single `agent.run()` and keep the
    run alive (`keep_run_alive=True`) until completion milestones are delivered. Pass an opened
    `SearchRegistry` to let searches run across user turns in a multi-turn host such as Pax.
    """

    _: KW_ONLY
    store: BlackboardStore = field(default_factory=InMemoryBlackboardStore)
    policy: FrontierPolicy = field(default_factory=DefaultFrontierPolicy)
    projector: SnapshotProjector = field(default_factory=SnapshotProjector)
    registry: SearchRegistry | None = None
    conversation_id: str | None = None
    keep_run_alive: bool | None = None
    worker_model: Model | KnownModelName | str | None = None
    reason_model: Model | KnownModelName | str | None = None
    conclude_model: Model | KnownModelName | str | None = None
    worker_capabilities: Sequence[AbstractCapability[Any]] | None = None
    workspace_factory: WorkspaceFactory | None = None
    spend_limits: AbstractCapability[Any] | None = None
    guardrails: Sequence[AbstractCapability[Any]] = ()
    max_concurrency: int = 3
    max_steps: int = 30
    max_intents_per_reason: int = 2
    explore_timeout_s: float = 300.0
    conclude_timeout_s: float = 60.0
    worker_request_limit: int = 25
    skip_bootstrap: bool = False
    on_worker_response: ResponseCallback | None = None
    id: str | None = 'state_space_search'

    _binding: SearchRunBinding | None = field(default=None, init=False, repr=False, compare=False)
    _draining: dict[InFlightWork[None], Callable[[], None]] = field(
        default_factory=dict[InFlightWork[None], Callable[[], None]],
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise UserError('`StateSpaceSearch.max_concurrency` must be at least 1.')
        if self.max_steps < 1:
            raise UserError('`StateSpaceSearch.max_steps` must be at least 1.')
        if self.max_intents_per_reason < 1:
            raise UserError('`StateSpaceSearch.max_intents_per_reason` must be at least 1.')

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    async def for_run(self, ctx: RunContext[Any]) -> Self:
        """Start each run with its own run-local binding state."""
        return replace(self)

    def get_instructions(self) -> AgentInstructions[Any] | None:
        return _INSTRUCTIONS

    def get_toolset(self) -> AgentToolset[Any] | None:
        return _StateSpaceSearchToolset(self, self._require_registry, id=self.id)

    async def wrap_run(
        self,
        ctx: RunContext[Any],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[object]:
        start = None
        if self.registry is not None:
            registry = self.registry
            if not registry.is_open:
                raise UserError(
                    '`StateSpaceSearch(registry=...)` needs an opened `SearchRegistry`; '
                    'wrap the session in `async with registry.opened():`.'
                )
        else:
            registry = SearchRegistry()
            on_end = 'cancel' if self.keep_run_alive is False else 'drain'

            def start_local(search_id: str, run: Callable[[], Awaitable[None]]) -> None:
                work = ctx.in_flight.start(
                    run,
                    kind=_KIND,
                    name=f'search {search_id}',
                    id=search_id,
                    on_end=on_end,
                )
                if on_end == 'drain':
                    self._hold(work, lambda: None)

            start = start_local

        conv_id = self.conversation_id if self.conversation_id is not None else ctx.conversation_id

        with bind_search_run(
            registry,
            conversation_id=conv_id,
            enqueue=lambda part, priority: enqueue_while_open(ctx, part, priority=priority),
            dequeue=ctx.dequeue,
            track=partial(self._track, ctx),
            start=start,
        ) as binding:
            self._binding = binding
            for info in registry.list_active(conversation_id=conv_id):
                self._track(ctx, info)
            try:
                return await handler()
            finally:
                self._binding = None
                for unsubscribe in self._draining.values():
                    unsubscribe()
                self._draining.clear()

    async def after_node_run(
        self,
        ctx: RunContext[Any],
        *,
        node: AgentNode[Any],
        result: NodeResult[Any],
    ) -> NodeResult[Any]:
        """Stop waiting for background searches when the run pauses for deferred tools."""
        from pydantic_graph import End

        if isinstance(result, End) and isinstance(
            result.data.output, (DeferredToolRequests, PendingModelResponse)
        ):
            for work in list(self._draining):
                work.cancel()
        return result

    @on_event(EnqueuedMessagesEvent)
    async def _delivered(self, ctx: RunContext[Any], event: EnqueuedMessagesEvent) -> None:
        if self._binding is not None:
            self._binding.acknowledge(event.enqueue_id)

    def _track(self, ctx: RunContext[Any], info: ActiveSearchInfo) -> None:
        if self.registry is None:
            return
        assert self._binding is not None
        on_end = 'drain' if self.keep_run_alive else 'detach'
        work = ctx.in_flight.register(
            kind=_KIND,
            name=f'search {info.search_id}',
            id=info.search_id,
            on_end=on_end,
        )
        in_flight_ref, work_ref = weakref.ref(ctx.in_flight), weakref.ref(work)

        def settle() -> None:
            in_flight, live_work = in_flight_ref(), work_ref()
            if in_flight is not None and live_work is not None:
                in_flight.settle(live_work)

        unsubscribe = self._binding.on_settled(info.search_id, settle)
        if on_end == 'drain':
            self._hold(work, unsubscribe)
        else:
            weakref.finalize(work, unsubscribe)

    def _hold(self, work: InFlightWork[None], unsubscribe: Callable[[], None]) -> None:
        self._draining = {w: u for w, u in self._draining.items() if w.state == 'running'}
        self._draining[work] = unsubscribe

    def _require_registry(self) -> SearchRegistry:
        if self._binding is None:
            raise UserError(
                'StateSpaceSearch tools require an active run wrapped by the capability.'
            )
        return self._binding.registry


class _StateSpaceSearchToolset(FunctionToolset[Any]):
    def __init__(
        self,
        capability: StateSpaceSearch,
        get_registry: Callable[[], SearchRegistry],
        *,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.capability = capability
        self._get_registry = get_registry
        self.add_function(self.start_search)
        self.add_function(self.inspect_search)
        self.add_function(self.inject_hint)
        self.add_function(self.stop_search)

    async def start_search(
        self,
        ctx: RunContext[Any],
        goal: str,
        constraints: list[str] | None = None,
        initial_facts: list[str] | None = None,
        initial_intents: list[str] | None = None,
        skip_bootstrap: bool | None = None,
    ) -> str:
        """Start an asynchronous blackboard-coordinated state-space search.

        Args:
            ctx: Current agent run context.
            goal: Clear statement of the investigative goal to solve.
            constraints: Optional guardrails or constraints workers must respect.
            initial_facts: Optional verified facts already known by the parent agent.
            initial_intents: Optional initial hypotheses/targets to seed the frontier.
            skip_bootstrap: Override whether to skip the Phase 1 direct-solve Bootstrap attempt.
        """
        cleaned_goal = goal.strip()
        if not cleaned_goal:
            raise ModelRetry('`goal` must not be empty.')

        cap = self.capability
        search_id = uuid4().hex[:8]
        facts_in = [FactInput(statement=f.strip()) for f in (initial_facts or []) if f.strip()]
        intents_in = [IntentInput(goal=i.strip()) for i in (initial_intents or []) if i.strip()]

        await cap.store.create_search(
            search_id,
            goal=cleaned_goal,
            constraints=constraints or [],
            initial_facts=facts_in,
            initial_intents=intents_in,
        )

        worker_model = cap.worker_model if cap.worker_model is not None else cast(Model, ctx.model)
        reason_model = cap.reason_model if cap.reason_model is not None else cast(Model, ctx.model)

        worker_cfg = WorkerRuntimeConfig(
            worker_model=worker_model,
            reason_model=reason_model,
            conclude_model=cap.conclude_model,
            worker_capabilities=cap.worker_capabilities,
            spend_limits=cap.spend_limits,
            guardrails=cap.guardrails,
            explore_timeout_s=cap.explore_timeout_s,
            conclude_timeout_s=cap.conclude_timeout_s,
            worker_request_limit=cap.worker_request_limit,
            max_intents_per_reason=cap.max_intents_per_reason,
            on_worker_response=cap.on_worker_response,
        )
        dispatcher_cfg = DispatcherConfig(
            max_concurrency=cap.max_concurrency,
            max_steps=cap.max_steps,
            skip_bootstrap=cap.skip_bootstrap if skip_bootstrap is None else skip_bootstrap,
        )
        dispatcher = SearchDispatcher(
            search_id=search_id,
            store=cap.store,
            worker_config=worker_cfg,
            dispatcher_config=dispatcher_cfg,
            policy=cap.policy,
            projector=cap.projector,
            workspace=ctx.workspace,
            workspace_factory=cap.workspace_factory,
        )

        conv_id = cap.conversation_id if cap.conversation_id is not None else ctx.conversation_id
        registry = self._get_registry()
        registry.launch(dispatcher=dispatcher, goal=cleaned_goal, conversation_id=conv_id)
        return (
            f'Started state-space search `{search_id}` (status=running). '
            'End your response or continue other work; you will be woken by `<search_milestone>` '
            'when it completes or reaches a checkpoint.'
        )

    async def inspect_search(
        self,
        ctx: RunContext[Any],
        search_id: str,
        include_dropped: bool = False,
    ) -> str:
        """Inspect the current blackboard DAG for a search."""
        del ctx
        try:
            snapshot = await self.capability.store.get_snapshot(search_id)
        except SearchNotFoundError as exc:
            raise ModelRetry(str(exc)) from exc
        registry = self._get_registry()
        return self.capability.projector.render_inspect_report(
            snapshot,
            include_dropped=include_dropped,
            progress=registry.get_progress(search_id),
        )

    async def inject_hint(
        self,
        ctx: RunContext[Any],
        search_id: str,
        hint: str,
    ) -> str:
        """Inject a steering hint into an active search blackboard."""
        del ctx
        cleaned = hint.strip()
        if not cleaned:
            raise ModelRetry('`hint` must not be empty.')
        try:
            updated = await commit_with_retry(
                self.capability.store,
                search_id,
                lambda _s: CommitPatch(new_hints=[HintInput(text=cleaned, author='parent_agent')]),
            )
        except SearchNotFoundError as exc:
            raise ModelRetry(str(exc)) from exc
        latest = updated.hints[-1]
        nudged = self._get_registry().broadcast_hint(search_id, latest)
        suffix = f'; nudged {nudged} active worker(s)' if nudged else ''
        return (
            f'Injected hint `{latest.id}` into search `{search_id}` '
            f'(revision {updated.revision}{suffix}).'
        )

    async def stop_search(
        self,
        ctx: RunContext[Any],
        search_id: str,
    ) -> str:
        """Cancel an active search cleanly and return its final blackboard summary."""
        del ctx
        registry = self._get_registry()
        snapshot = await registry.stop(search_id)
        if snapshot is None:
            try:
                snapshot = await commit_with_retry(
                    self.capability.store,
                    search_id,
                    lambda s: (
                        CommitPatch(status='stopped') if s.metadata.status == 'running' else None
                    ),
                )
            except SearchNotFoundError as exc:
                raise ModelRetry(str(exc)) from exc
        return self.capability.projector.render_inspect_report(snapshot, include_dropped=True)
