"""SearchRegistry for managing background state-space searches across runs and turns."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from functools import partial

from pydantic_ai._enqueue import PendingMessagePriority

from pydantic_ai_state_search.dispatcher import SearchDispatcher
from pydantic_ai_state_search.models import (
    BlackboardSnapshot,
    Hint,
    SearchProgress,
    format_cost,
    format_elapsed,
    format_tokens,
)
from pydantic_ai_state_search.parts import SearchMilestonePart

_EnqueuePart = Callable[[SearchMilestonePart, PendingMessagePriority], str | None]
_StartSearch = Callable[[str, Callable[[], Awaitable[None]]], None]


@dataclass(frozen=True, kw_only=True)
class ActiveSearchInfo:
    """Lightweight handle for an active search tracked by SearchRegistry."""

    search_id: str
    goal: str
    conversation_id: str | None = None


@dataclass
class _ActiveSearch:
    info: ActiveSearchInfo
    dispatcher: SearchDispatcher
    done_event: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(frozen=True, kw_only=True)
class _RunReceiver:
    enqueue: _EnqueuePart
    dequeue: Callable[[str], bool]
    track: Callable[[ActiveSearchInfo], None]


@dataclass(frozen=True, kw_only=True)
class SearchRunBinding:
    """Package-internal handle binding an active agent run to a SearchRegistry."""

    registry: SearchRegistry
    acknowledge: Callable[[str], None]
    on_settled: Callable[[str, Callable[[], None]], Callable[[], None]]


@dataclass
class _RunState:
    receivers: dict[str | None, _RunReceiver] = field(default_factory=dict)
    pending: dict[str | None, list[SearchMilestonePart]] = field(default_factory=dict)
    in_flight: dict[str, tuple[str | None, SearchMilestonePart]] = field(default_factory=dict)
    settlers: dict[str, list[Callable[[], None]]] = field(default_factory=dict)

    @contextmanager
    def receiving(
        self,
        *,
        conversation_id: str | None,
        enqueue: _EnqueuePart,
        dequeue: Callable[[str], bool],
        track: Callable[[ActiveSearchInfo], None],
        get_on_wakeup: Callable[[], Callable[[str | None], None] | None],
    ) -> Generator[None]:
        receiver = _RunReceiver(enqueue=enqueue, dequeue=dequeue, track=track)
        self.receivers[conversation_id] = receiver
        queued = self.pending.pop(conversation_id, [])
        for part in queued:
            self.enqueue_or_pend(conversation_id, part, enqueue, priority='asap')
        try:
            yield
        finally:
            if self.receivers.get(conversation_id) is receiver:
                del self.receivers[conversation_id]
            remaining = [
                (enqueue_id, part)
                for enqueue_id, (cid, part) in self.in_flight.items()
                if cid == conversation_id
            ]
            for enqueue_id, part in remaining:
                self.in_flight.pop(enqueue_id, None)
                self.pending.setdefault(conversation_id, []).append(part)
            if remaining and (on_wakeup := get_on_wakeup()) is not None:
                on_wakeup(conversation_id)

    def acknowledge(self, enqueue_id: str) -> None:
        self.in_flight.pop(enqueue_id, None)

    def enqueue_or_pend(
        self,
        conversation_id: str | None,
        part: SearchMilestonePart,
        enqueue: _EnqueuePart,
        *,
        priority: PendingMessagePriority,
    ) -> bool:
        enqueue_id = enqueue(part, priority)
        if enqueue_id is not None:
            self.in_flight[enqueue_id] = (conversation_id, part)
            return True
        self.pending.setdefault(conversation_id, []).append(part)
        return False

    def on_settled(self, search_id: str, callback: Callable[[], None]) -> Callable[[], None]:
        callbacks = self.settlers.setdefault(search_id, [])
        callbacks.append(callback)

        def _unsubscribe() -> None:
            if callback in callbacks:
                callbacks.remove(callback)

        return _unsubscribe

    def settle(self, search_id: str) -> None:
        for callback in tuple(self.settlers.pop(search_id, ())):
            callback()


class SearchRegistry:
    """In-process owner for running state-space searches and their milestone wake-ups.

    Open with `async with registry.opened():` for multi-turn hosts (such as Pax) so background
    searches survive across user turns. When `StateSpaceSearch.registry` is `None`, the capability
    creates a run-scoped registry automatically.
    """

    def __init__(
        self,
        *,
        on_wakeup: Callable[[str | None], None] | None = None,
    ) -> None:
        self.on_wakeup = on_wakeup
        self._start: _StartSearch | None = None
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._active: dict[str, _ActiveSearch] = {}
        self._latest_snapshots: dict[str, BlackboardSnapshot] = {}
        self._progress: dict[str, SearchProgress] = {}
        self._state = _RunState()

    @property
    def is_open(self) -> bool:
        """Whether the registry has an active runner."""
        return self._start is not None

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[SearchRegistry]:
        """Run background searches for this context's lifetime; exiting stops active ones."""
        if self._start is not None:
            raise RuntimeError('`SearchRegistry` is already opened.')
        session_context = contextvars.copy_context()

        def _start_task(search_id: str, run: Callable[[], Awaitable[None]]) -> None:
            async def _runner() -> None:
                await run()

            task = asyncio.create_task(
                _runner(),
                name=f'state-search-{search_id}',
                context=session_context.copy(),
            )
            self._tasks[search_id] = task
            task.add_done_callback(lambda _t: self._tasks.pop(search_id, None))

        self._start = _start_task
        try:
            yield self
        finally:
            self._start = None
            for active in list(self._active.values()):
                active.dispatcher.request_stop()
            tasks = list(self._tasks.values())
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._tasks.clear()
            self._active.clear()

    def launch(
        self,
        *,
        dispatcher: SearchDispatcher,
        goal: str,
        conversation_id: str | None = None,
    ) -> ActiveSearchInfo:
        """Register and start a SearchDispatcher."""
        if self._start is None:
            raise RuntimeError(
                '`SearchRegistry` is not opened; enter `async with registry.opened():` first.'
            )
        search_id = dispatcher.search_id
        info = ActiveSearchInfo(search_id=search_id, goal=goal, conversation_id=conversation_id)
        active = _ActiveSearch(info=info, dispatcher=dispatcher)
        self._active[search_id] = active
        self._progress[search_id] = dispatcher.progress

        # Wire registry callbacks onto dispatcher
        orig_milestone = dispatcher._on_milestone
        orig_snapshot = dispatcher._on_snapshot

        def _handle_milestone(part: SearchMilestonePart) -> None:
            if orig_milestone is not None:
                orig_milestone(part)
            self._deliver(conversation_id, part)

        def _handle_snapshot(snap: BlackboardSnapshot) -> None:
            self._latest_snapshots[search_id] = snap
            if orig_snapshot is not None:
                orig_snapshot(snap)

        dispatcher._on_milestone = _handle_milestone
        dispatcher._on_snapshot = _handle_snapshot

        self._start(search_id, partial(self._run_dispatcher, active))
        if (receiver := self._state.receivers.get(conversation_id)) is not None:
            receiver.track(info)
        return info

    async def _run_dispatcher(self, active: _ActiveSearch) -> None:
        search_id = active.info.search_id
        try:
            snapshot = await active.dispatcher.run()
            self._latest_snapshots[search_id] = snapshot
        except asyncio.CancelledError:
            raise
        finally:
            if self._active.get(search_id) is active:
                self._active.pop(search_id, None)
            active.done_event.set()
            self._state.settle(search_id)

    async def stop(self, search_id: str) -> BlackboardSnapshot | None:
        """Stop an active search cleanly and return its final snapshot if available."""
        active = self._active.get(search_id)
        if active is None:
            return self._latest_snapshots.get(search_id)
        active.dispatcher.request_stop()
        task = self._tasks.get(search_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        else:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(active.done_event.wait(), timeout=5.0)
        return self._latest_snapshots.get(search_id)

    def list_active(
        self,
        *,
        conversation_id: str | None = None,
        all_conversations: bool = False,
    ) -> tuple[ActiveSearchInfo, ...]:
        """Return currently running searches."""
        return tuple(
            active.info
            for active in self._active.values()
            if all_conversations or active.info.conversation_id == conversation_id
        )

    def most_recent_search_id(self, *, conversation_id: str | None = None) -> str | None:
        """Return the most recently started active (or known) search ID."""
        active = self.list_active(conversation_id=conversation_id, all_conversations=True)
        if active:
            return active[-1].search_id
        if self._latest_snapshots:
            return list(self._latest_snapshots.keys())[-1]
        return None

    def get_progress(self, search_id: str) -> SearchProgress | None:
        """Return live (or final) SearchProgress telemetry for `search_id`, if known."""
        return self._progress.get(search_id)

    def broadcast_hint(self, search_id: str, hint: Hint) -> int:
        """Broadcast a newly committed hint with priority='asap' to active workers."""
        active = self._active.get(search_id)
        if active is None:
            return 0
        return active.dispatcher.broadcast_hint(hint)

    def get_status_summary(self, *, conversation_id: str | None = None) -> str:
        """Return a compact status-bar indicator without hitting the LLM."""
        active_list = self.list_active(
            conversation_id=conversation_id,
            all_conversations=conversation_id is None,
        )
        if not active_list:
            return ''
        segments: list[str] = []
        for info in active_list:
            snap = self._latest_snapshots.get(info.search_id)
            progress = self._progress.get(info.search_id)
            if snap is None:
                segments.append(f'Search {info.search_id}: starting')
                continue
            fact_count = len(snap.facts)
            active_intents = sum(1 for i in snap.intents if i.status in ('open', 'claimed'))
            dropped = sum(1 for i in snap.intents if i.status == 'dropped')
            seg = (
                f'Search {info.search_id}: '
                f'{fact_count}F / {active_intents} active / {dropped} dropped'
            )
            if progress is not None:
                seg += f' · {format_elapsed(progress.elapsed_seconds())}'
                if progress.total_tokens > 0:
                    seg += f' · {format_tokens(progress.total_tokens)}'
                if progress.total_cost > 0:
                    seg += f' · {format_cost(progress.total_cost)}'
            segments.append(seg)
        return ' | '.join(segments)

    def _deliver(self, conversation_id: str | None, part: SearchMilestonePart) -> None:
        receiver = self._state.receivers.get(conversation_id)
        if receiver is not None and self._state.enqueue_or_pend(
            conversation_id, part, receiver.enqueue, priority='when_idle'
        ):
            return
        if receiver is None:
            self._state.pending.setdefault(conversation_id, []).append(part)
        if self.on_wakeup is not None:
            self.on_wakeup(conversation_id)


@contextmanager
def bind_search_run(
    registry: SearchRegistry,
    *,
    conversation_id: str | None,
    enqueue: _EnqueuePart,
    dequeue: Callable[[str], bool],
    track: Callable[[ActiveSearchInfo], None],
    start: _StartSearch | None = None,
) -> Generator[SearchRunBinding]:
    """Attach an active agent run to `registry`; drains queued milestones as `'asap'`."""
    state = registry._state
    if start is not None:
        registry._start = start
    try:
        with state.receiving(
            conversation_id=conversation_id,
            enqueue=enqueue,
            dequeue=dequeue,
            track=track,
            get_on_wakeup=lambda: registry.on_wakeup,
        ):
            yield SearchRunBinding(
                registry=registry,
                acknowledge=state.acknowledge,
                on_settled=state.on_settled,
            )
    finally:
        if start is not None:
            registry._start = None
