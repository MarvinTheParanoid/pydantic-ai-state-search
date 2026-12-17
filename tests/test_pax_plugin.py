"""Unit tests for the optional Pax TUI plugin adapter."""

from __future__ import annotations

import asyncio
import json

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import pydantic_ai_state_search
from pydantic_ai_state_search import (
    DispatcherConfig,
    ExploreResult,
    FactInput,
    InMemoryBlackboardStore,
    IntentInput,
    ReasonDecision,
    SearchDispatcher,
    SearchRegistry,
    WorkerRuntimeConfig,
)
from pydantic_ai_state_search.pax_plugin import StateSpaceSearchPaxPlugin


def _output_tool(info: AgentInfo, payload: dict[str, object]) -> ModelResponse:
    assert info.output_tools
    return ModelResponse(
        parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=json.dumps(payload))]
    )


def test_core_package_imports_without_pax() -> None:
    assert hasattr(pydantic_ai_state_search, 'StateSpaceSearch')
    assert hasattr(pydantic_ai_state_search, 'SearchRegistry')


async def test_pax_plugin_graph_hint_stop_and_status_bar() -> None:
    store = InMemoryBlackboardStore()
    registry = SearchRegistry()
    plugin = StateSpaceSearchPaxPlugin(store=store, registry=registry)

    assert plugin.status_bar_segment() == ''
    assert 'No searches found' in await plugin.handle_graph()

    await store.create_search(
        's1',
        goal='Investigate memory spike',
        initial_facts=[FactInput(statement='RSS grows 10MB/min', evidence='top output')],
        initial_intents=[IntentInput(goal='Profile worker cache', priority=80)],
    )

    started = asyncio.Event()

    async def slow_worker(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        started.set()
        await asyncio.sleep(30.0)
        return _output_tool(info, ExploreResult().model_dump())

    def dummy_reason(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _output_tool(info, ReasonDecision(outcome='continue').model_dump())

    dispatcher = SearchDispatcher(
        search_id='s1',
        store=store,
        worker_config=WorkerRuntimeConfig(
            worker_model=FunctionModel(slow_worker),
            reason_model=FunctionModel(dummy_reason),
            worker_capabilities=(),
        ),
        dispatcher_config=DispatcherConfig(skip_bootstrap=True),
    )

    async with registry.opened():
        registry.launch(dispatcher=dispatcher, goal='Investigate memory spike')
        await started.wait()

        # Status bar segment
        status = plugin.status_bar_segment()
        assert 'Search s1:' in status
        assert '1F' in status

        # /graph
        graph_md = await plugin.handle_graph()
        assert 'Investigate memory spike' in graph_md
        assert 'RSS grows 10MB/min' in graph_md

        # /hint (defaulting to most recent search)
        hint_reply = await plugin.handle_hint('Check Redis TTL settings')
        assert 'H1' in hint_reply
        snap = await store.get_snapshot('s1')
        assert snap.hints[0].text == 'Check Redis TTL settings'
        assert snap.hints[0].author == 'user'

        # /hint with explicit trailing search_id
        hint_reply_2 = await plugin.handle_hint('Also check celery prefork s1')
        assert 'H2' in hint_reply_2
        snap2 = await store.get_snapshot('s1')
        assert snap2.hints[1].text == 'Also check celery prefork'

        # /search-stop
        stop_reply = await plugin.handle_search_stop()
        assert 'Stopped search `s1`' in stop_reply
        final_snap = await store.get_snapshot('s1')
        assert final_snap.metadata.status == 'stopped'
        assert plugin.status_bar_segment() == ''


def test_native_pax_plugin_class_is_valid_pax_plugin() -> None:
    from pydantic_ai_pax.plugins import Plugin

    from pydantic_ai_state_search.pax_plugin import (
        _SETTINGS_ROWS,
        StateSpaceSearchPlugin,
        StateSpaceSearchSettings,
    )

    assert issubclass(StateSpaceSearchPlugin, Plugin)
    settings = StateSpaceSearchSettings(max_concurrency=4, skip_bootstrap=True)
    assert settings.max_concurrency == 4
    assert settings.skip_bootstrap is True
    row_keys = {row.key for row in _SETTINGS_ROWS}
    assert {'reason_model', 'worker_model', 'conclude_model', 'max_concurrency', 'max_steps'} <= (
        row_keys
    )
    assert row_keys == set(StateSpaceSearchSettings.model_fields)
