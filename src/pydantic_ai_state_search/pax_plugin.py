"""Optional Pax TUI plugin adapter for StateSpaceSearch.

Provides:
- `StateSpaceSearchPaxPlugin`: Lightweight, Pax-free controller for `/graph`, `/hint`,
  `/search-stop`, and status-bar rendering.
- `StateSpaceSearchSettings` & `StateSpaceSearchPlugin`: Native `pydantic_ai_pax.plugins.Plugin`
  subclass (available when `pydantic-ai-pax` is installed via the `[pax]` extra).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import anyio
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.tools import RunContext

from pydantic_ai_state_search.capability import StateSpaceSearch
from pydantic_ai_state_search.errors import SearchNotFoundError
from pydantic_ai_state_search.models import HintInput
from pydantic_ai_state_search.registry import SearchRegistry
from pydantic_ai_state_search.snapshot import SnapshotProjector
from pydantic_ai_state_search.stores.base import BlackboardStore, CommitPatch, commit_with_retry
from pydantic_ai_state_search.stores.memory import InMemoryBlackboardStore
from pydantic_ai_state_search.stores.sqlite import SqliteBlackboardStore

CommandHandler = Callable[[str], Awaitable[str]]


class StateSpaceSearchSettings(BaseModel):
    """Settings for the `StateSpaceSearchPlugin` in Pax."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    reason_model: str | None = Field(
        default=None,
        description='Model for the tool-free Reason phase (defaults to the parent agent model).',
    )
    worker_model: str | None = Field(
        default=None,
        description='Model for Bootstrap/Explore workers (defaults to the parent agent model).',
    )
    conclude_model: str | None = Field(
        default=None,
        description='Optional model for tool-free conclude extraction (defaults to worker_model).',
    )
    max_concurrency: int = Field(
        default=3,
        ge=1,
        description='Maximum parallel Explore workers.',
    )
    max_steps: int = Field(
        default=30,
        ge=1,
        description='Hard cap on dispatcher cycles.',
    )
    max_intents_per_reason: int = Field(
        default=2,
        ge=1,
        description='Maximum new intents accepted per Reason pass.',
    )
    explore_timeout_s: float = Field(
        default=300.0,
        gt=0.0,
        description='Main timeout in seconds for each Explore/Bootstrap worker.',
    )
    conclude_timeout_s: float = Field(
        default=60.0,
        gt=0.0,
        description='Fallback conclude extraction timeout in seconds.',
    )
    worker_request_limit: int = Field(
        default=25,
        ge=1,
        description='Maximum LLM requests per Explore/Bootstrap worker.',
    )
    skip_bootstrap: bool = Field(
        default=False,
        description='Skip Phase 1 direct-solve Bootstrap attempt.',
    )
    db_path: str | None = Field(
        default=None,
        description='Optional SQLite database path for persistent blackboard storage.',
    )


@dataclass
class StateSpaceSearchPaxPlugin:
    """Session-scoped controller for `/graph`, `/hint`, `/search-stop`, and status bar."""

    store: BlackboardStore = field(default_factory=InMemoryBlackboardStore)
    registry: SearchRegistry = field(default_factory=SearchRegistry)
    projector: SnapshotProjector = field(default_factory=SnapshotProjector)
    capability_kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def capability(self) -> StateSpaceSearch:
        """Build a `StateSpaceSearch` capability bound to this controller's store and registry."""
        return StateSpaceSearch(
            store=self.store,
            registry=self.registry,
            projector=self.projector,
            keep_run_alive=False,
            **self.capability_kwargs,
        )

    @property
    def commands(self) -> dict[str, CommandHandler]:
        """Slash-command handlers."""
        return {
            '/graph': self.handle_graph,
            '/hint': self.handle_hint,
            '/search-stop': self.handle_search_stop,
        }

    def status_bar_segment(self, *, conversation_id: str | None = None) -> str:
        """Compact live status-bar indicator pulled from SearchRegistry without hitting the LLM."""
        return self.registry.get_status_summary(conversation_id=conversation_id)

    async def _resolve_search_id(
        self,
        explicit_id: str | None,
        *,
        conversation_id: str | None = None,
    ) -> str | None:
        cleaned = (explicit_id or '').strip()
        if cleaned:
            return cleaned
        recent = self.registry.most_recent_search_id(conversation_id=conversation_id)
        if recent is not None:
            return recent
        searches = await self.store.list_searches()
        if not searches:
            return None
        return searches[-1].search_id

    async def handle_graph(self, arg: str = '', *, conversation_id: str | None = None) -> str:
        """Render the Fact-Intent-Hint DAG for `/graph [search_id]`."""
        search_id = await self._resolve_search_id(arg, conversation_id=conversation_id)
        if search_id is None:
            return 'No searches found.'
        try:
            snapshot = await self.store.get_snapshot(search_id)
        except SearchNotFoundError:
            return f'Search `{search_id}` not found.'
        return self.projector.render_inspect_report(
            snapshot,
            include_dropped=True,
            progress=self.registry.get_progress(search_id),
        )

    async def handle_hint(self, arg: str, *, conversation_id: str | None = None) -> str:
        """Inject a user hint directly into the store for `/hint <text> [search_id]`."""
        cleaned = arg.strip()
        if not cleaned:
            return 'Usage: /hint <text> [search_id]'

        tokens = cleaned.rsplit(maxsplit=1)
        search_id: str | None = None
        hint_text = cleaned
        if len(tokens) == 2:
            candidate_text, candidate_id = tokens
            try:
                await self.store.get_snapshot(candidate_id)
            except SearchNotFoundError:
                pass
            else:
                search_id = candidate_id
                hint_text = candidate_text.strip()

        if search_id is None:
            search_id = await self._resolve_search_id(None, conversation_id=conversation_id)
        if search_id is None:
            return 'No active or recent search found to attach hint.'
        if not hint_text:
            return 'Usage: /hint <text> [search_id]'

        updated = await commit_with_retry(
            self.store,
            search_id,
            lambda _s: CommitPatch(new_hints=[HintInput(text=hint_text, author='user')]),
        )
        hint = updated.hints[-1]
        nudged = self.registry.broadcast_hint(search_id, hint)
        suffix = f'; nudged {nudged} active worker(s)' if nudged else ''
        return (
            f'Added user hint `{hint.id}` to search `{search_id}` '
            f'(revision {updated.revision}{suffix}).'
        )

    async def handle_search_stop(self, arg: str = '', *, conversation_id: str | None = None) -> str:
        """Cancel an active search cleanly for `/search-stop [search_id]`."""
        search_id = await self._resolve_search_id(arg, conversation_id=conversation_id)
        if search_id is None:
            return 'No active search to stop.'
        snapshot = await self.registry.stop(search_id)
        if snapshot is None:
            try:
                snapshot = await commit_with_retry(
                    self.store,
                    search_id,
                    lambda s: (
                        CommitPatch(status='stopped') if s.metadata.status == 'running' else None
                    ),
                )
            except SearchNotFoundError:
                return f'Search `{search_id}` not found.'
        return f'Stopped search `{search_id}` (status={snapshot.metadata.status}).'


try:
    from pydantic_ai_pax.commands import Command
    from pydantic_ai_pax.config.settings_store import SettingsStore
    from pydantic_ai_pax.plugins import (
        ConversationChanged,
        ConversationDeleted,
        DepsT,
        Plugin,
        PluginHost,
        SessionEnd,
        SessionStart,
    )
    from pydantic_ai_pax.plugins.menus import FieldRow, ModelFieldSource, SettingsMenu
    from pydantic_ai_pax.ui.menus.field_menu import shown
    from pydantic_ai_pax.ui.rendering.status import StatusSegment
except ImportError:  # pragma: no cover - optional [pax] extra not installed
    pass
else:

    def _available_pax_models(host: PluginHost[Any]) -> tuple[str, ...]:
        """Collect already-added Pax models (plus active/configured ones) for settings pickers."""
        candidates: list[str] = []
        with contextlib.suppress(Exception):
            candidates.extend(SettingsStore().models())
        with contextlib.suppress(Exception):
            default_name = host.setting('model')
            if isinstance(default_name, str) and default_name:
                candidates.append(default_name)
        with contextlib.suppress(Exception):
            current = host.settings(StateSpaceSearchSettings)
            for configured in (current.reason_model, current.worker_model, current.conclude_model):
                if configured:
                    candidates.append(configured)
        return tuple(dict.fromkeys(candidates))

    def _build_settings_rows(model_choices: tuple[str, ...] = ()) -> tuple[FieldRow, ...]:
        return (
            FieldRow(
                key='reason_model',
                label='Reason model',
                description=StateSpaceSearchSettings.model_fields['reason_model'].description or '',
                default=shown(None),
                choices=model_choices,
                allow_custom=True,
            ),
            FieldRow(
                key='worker_model',
                label='Worker model (Bootstrap/Explore)',
                description=StateSpaceSearchSettings.model_fields['worker_model'].description or '',
                default=shown(None),
                choices=model_choices,
                allow_custom=True,
            ),
            FieldRow(
                key='conclude_model',
                label='Conclude fallback model',
                description=(
                    StateSpaceSearchSettings.model_fields['conclude_model'].description or ''
                ),
                default=shown(None),
                choices=model_choices,
                allow_custom=True,
            ),
            FieldRow(
                key='max_concurrency',
                label='Max concurrency',
                description=(
                    StateSpaceSearchSettings.model_fields['max_concurrency'].description or ''
                ),
                default='3',
            ),
            FieldRow(
                key='max_steps',
                label='Max steps',
                description=StateSpaceSearchSettings.model_fields['max_steps'].description or '',
                default='30',
            ),
            FieldRow(
                key='max_intents_per_reason',
                label='Max intents per Reason',
                description=(
                    StateSpaceSearchSettings.model_fields['max_intents_per_reason'].description
                    or ''
                ),
                default='2',
            ),
            FieldRow(
                key='explore_timeout_s',
                label='Explore timeout (s)',
                description=(
                    StateSpaceSearchSettings.model_fields['explore_timeout_s'].description or ''
                ),
                default='300.0',
            ),
            FieldRow(
                key='conclude_timeout_s',
                label='Conclude timeout (s)',
                description=(
                    StateSpaceSearchSettings.model_fields['conclude_timeout_s'].description or ''
                ),
                default='60.0',
            ),
            FieldRow(
                key='worker_request_limit',
                label='Worker request limit',
                description=(
                    StateSpaceSearchSettings.model_fields['worker_request_limit'].description or ''
                ),
                default='25',
            ),
            FieldRow(
                key='skip_bootstrap',
                label='Skip Bootstrap',
                description=(
                    StateSpaceSearchSettings.model_fields['skip_bootstrap'].description or ''
                ),
                default='false',
                choices=('false', 'true'),
                allow_custom=False,
            ),
            FieldRow(
                key='db_path',
                label='SQLite DB path',
                description=StateSpaceSearchSettings.model_fields['db_path'].description or '',
                default=shown(None),
            ),
        )

    _SETTINGS_ROWS: tuple[FieldRow, ...] = _build_settings_rows()

    class StateSpaceSearchPlugin(Plugin[StateSpaceSearchSettings, DepsT]):
        """Native Pax plugin providing `StateSpaceSearch`, `/graph`, `/hint`, and `/search-stop`."""

        def __init__(self, host: PluginHost[DepsT], settings: StateSpaceSearchSettings) -> None:
            super().__init__(host, settings)
            store: BlackboardStore = (
                SqliteBlackboardStore(settings.db_path)
                if settings.db_path
                else InMemoryBlackboardStore()
            )
            self.registry = SearchRegistry(on_wakeup=self._on_wakeup)
            self.controller = StateSpaceSearchPaxPlugin(
                store=store,
                registry=self.registry,
            )
            self._conversation_id = host.conversation.conversation_id
            self._stop: anyio.Event | None = None
            self._runner: asyncio.Task[None] | None = None

        def settings_menu(self) -> SettingsMenu:
            """Interactive settings menu for `/plugins configure state_space_search`."""
            return SettingsMenu(
                source=ModelFieldSource(
                    self.host,
                    StateSpaceSearchSettings,
                    title='State Space Search settings',
                    rows=lambda: _build_settings_rows(_available_pax_models(self.host)),
                )
            )

        def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
            return (_RunStateSpaceSearch[DepsT](self),)

        def get_commands(self) -> Sequence[Command]:
            return (
                Command(
                    name='graph',
                    description='Show the current state-space search Fact-Intent-Hint DAG',
                    handler=self._graph_command,
                    during_turn=True,
                    args_during_turn=True,
                ),
                Command(
                    name='hint',
                    description='Inject a steering hint into an active search (/hint <text> [id])',
                    handler=self._hint_command,
                    raw=True,
                    during_turn=True,
                    args_during_turn=True,
                ),
                Command(
                    name='search-stop',
                    description='Cancel an active state-space search (/search-stop [search_id])',
                    handler=self._stop_command,
                    during_turn=True,
                    args_during_turn=True,
                ),
            )

        def get_status_segments(self) -> Sequence[StatusSegment]:
            return (self._status_segment,)

        async def on_session_start(self, event: SessionStart) -> None:
            del event
            if self._runner is not None:
                return
            ready = anyio.Event()
            stop = anyio.Event()
            self._stop = stop

            async def _run() -> None:
                async with self.registry.opened():
                    ready.set()
                    await stop.wait()

            self._runner = asyncio.create_task(_run(), name='pax-state-space-search')
            await ready.wait()

        async def on_session_end(self, event: SessionEnd) -> None:
            del event
            runner, self._runner = self._runner, None
            stop, self._stop = self._stop, None
            if stop is not None:
                stop.set()
            if runner is not None:
                try:
                    await asyncio.wait((runner,))
                except asyncio.CancelledError:
                    runner.cancel()
                    await asyncio.wait((runner,))
                    raise
                if not runner.cancelled():
                    runner.result()

        async def on_conversation_changed(self, event: ConversationChanged) -> None:
            self._conversation_id = event.conversation_id

        async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
            for info in self.registry.list_active(conversation_id=event.conversation_id):
                await self.registry.stop(info.search_id)

        def _on_wakeup(self, conversation_id: str | None) -> None:
            if conversation_id == self.host.conversation.conversation_id:
                self.host.wake()

        def _status_segment(self) -> str:
            return self.controller.status_bar_segment(
                conversation_id=self.host.conversation.conversation_id
            )

        async def _graph_command(self, args: list[str]) -> str:
            search_id = args[0] if args else ''
            return await self.controller.handle_graph(
                search_id, conversation_id=self.host.conversation.conversation_id
            )

        async def _hint_command(self, args: list[str]) -> str:
            text = args[0] if args else ''
            return await self.controller.handle_hint(
                text, conversation_id=self.host.conversation.conversation_id
            )

        async def _stop_command(self, args: list[str]) -> str:
            search_id = args[0] if args else ''
            return await self.controller.handle_search_stop(
                search_id, conversation_id=self.host.conversation.conversation_id
            )

        async def _resolve_optional_model(self, name: str | None) -> Model | str | None:
            if name is None:
                return None
            return await self.host.resolve_model(name)

        async def build_capability(self, ctx: RunContext[DepsT]) -> StateSpaceSearch | None:
            if not self.registry.is_open:
                return None
            conversation_id = self.host.conversation.conversation_id
            if ctx.conversation_id != conversation_id:
                return None

            reason_model = await self._resolve_optional_model(self.settings.reason_model)
            worker_model = await self._resolve_optional_model(self.settings.worker_model)
            conclude_model = await self._resolve_optional_model(self.settings.conclude_model)

            async def _record_usage(phase: str, response: ModelResponse) -> None:
                await self.host.conversation.record_usage(
                    f'state_space_search:{phase}',
                    (response,),
                    conversation_id=conversation_id,
                )

            return StateSpaceSearch(
                store=self.controller.store,
                registry=self.registry,
                projector=self.controller.projector,
                conversation_id=conversation_id,
                keep_run_alive=False,
                reason_model=reason_model,
                worker_model=worker_model,
                conclude_model=conclude_model,
                max_concurrency=self.settings.max_concurrency,
                max_steps=self.settings.max_steps,
                max_intents_per_reason=self.settings.max_intents_per_reason,
                explore_timeout_s=self.settings.explore_timeout_s,
                conclude_timeout_s=self.settings.conclude_timeout_s,
                worker_request_limit=self.settings.worker_request_limit,
                skip_bootstrap=self.settings.skip_bootstrap,
                on_worker_response=_record_usage,
            )

    @dataclass
    class _RunStateSpaceSearch(AbstractCapability[DepsT]):
        """Per-run bridge that resolves Pax models and binds `StateSpaceSearch`."""

        plugin: StateSpaceSearchPlugin[DepsT]

        async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
            cap = await self.plugin.build_capability(ctx)
            if cap is None:
                return self
            return await cap.for_run(ctx)
