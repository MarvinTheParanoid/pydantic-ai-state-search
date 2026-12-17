"""End-to-end tests for StateSpaceSearch capability and Agent integration."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from pydantic_ai_state_search import (
    BootstrapResult,
    ExploreResult,
    FactInput,
    InMemoryBlackboardStore,
    ReasonDecision,
    SearchMilestonePart,
    SearchRegistry,
    StateSpaceSearch,
)


def _streaming_model(
    fn: Callable[[list[ModelMessage], AgentInfo], ModelResponse],
) -> FunctionModel:
    async def _stream(
        msgs: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        resp = fn(msgs, info)
        for idx, part in enumerate(resp.parts):
            if isinstance(part, TextPart):
                yield part.content
            elif isinstance(part, ToolCallPart):
                args_str = part.args if isinstance(part.args, str) else json.dumps(part.args or {})
                yield {idx: DeltaToolCall(name=part.tool_name, json_args=args_str)}

    return FunctionModel(fn, stream_function=_stream)


def _output_tool(info: AgentInfo, payload: dict[str, object]) -> ModelResponse:
    assert info.output_tools
    return ModelResponse(
        parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=json.dumps(payload))]
    )


async def test_single_run_mode_keeps_run_alive_and_delivers_milestone(tmp_path: Path) -> None:
    store = InMemoryBlackboardStore()

    async def worker_model(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(0.05)
        return _output_tool(
            info,
            BootstrapResult(
                solved=True,
                final_answer='Bug is in parser.py:42',
                facts=[FactInput(statement='Off-by-one slice', evidence='parser.py:42')],
                summary='Solved in bootstrap',
            ).model_dump(),
        )

    saw_milestone = False
    parent_turns = 0

    def parent_model(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal saw_milestone, parent_turns
        parent_turns += 1
        for msg in msgs:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if (
                        isinstance(part, SearchMilestonePart) and part.milestone == 'completed'
                    ) or 'parser.py:42' in str(getattr(part, 'content', '')):
                        saw_milestone = True
        if parent_turns == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='start_search',
                        args=json.dumps({'goal': 'Find parser bug'}),
                    )
                ]
            )
        if not saw_milestone:
            return ModelResponse(parts=[TextPart(content='Started search, waiting for milestone.')])
        return ModelResponse(parts=[TextPart(content='Search finished: Bug is in parser.py:42')])

    agent = Agent(
        model=_streaming_model(parent_model),
        capabilities=[
            LocalWorkspace(tmp_path),
            StateSpaceSearch(
                store=store,
                worker_model=FunctionModel(worker_model),
                reason_model=FunctionModel(worker_model),
                worker_capabilities=(),
            ),
        ],
    )
    result = await agent.run('Investigate the parser bug')
    assert saw_milestone is True
    assert parent_turns == 3
    milestone_parts = [
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, SearchMilestonePart)
    ]
    assert len(milestone_parts) == 1
    assert milestone_parts[0].milestone == 'completed'
    assert 'parser.py:42' in result.output
    searches = await store.list_searches()
    assert len(searches) == 1
    assert searches[0].status == 'completed'


async def test_multi_turn_mode_returns_immediately_and_supports_inspect_hint_stop(
    tmp_path: Path,
) -> None:
    store = InMemoryBlackboardStore()
    registry = SearchRegistry()
    worker_started = asyncio.Event()

    async def slow_worker(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        worker_started.set()
        await asyncio.sleep(30.0)
        return _output_tool(info, ExploreResult().model_dump())

    def parent_turn_1(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if len(msgs) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='start_search',
                        args=json.dumps(
                            {
                                'goal': 'Long investigation',
                                'initial_intents': ['Check slow endpoint'],
                                'skip_bootstrap': True,
                            }
                        ),
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content='Launched in background.')])

    async with registry.opened():
        cap = StateSpaceSearch(
            store=store,
            registry=registry,
            worker_model=FunctionModel(slow_worker),
            reason_model=FunctionModel(slow_worker),
            worker_capabilities=(),
        )
        agent = Agent(
            model=_streaming_model(parent_turn_1),
            capabilities=[LocalWorkspace(tmp_path), cap],
        )
        # Should return immediately without waiting for the 30s worker
        res1 = await asyncio.wait_for(agent.run('Start investigating'), timeout=3.0)
        assert 'Launched in background' in res1.output
        await asyncio.wait_for(worker_started.wait(), timeout=2.0)

        searches = await store.list_searches()
        assert len(searches) == 1
        sid = searches[0].search_id
        assert len(registry.list_active(all_conversations=True)) == 1

        # Second turn: inspect, inject_hint, and stop_search
        turn2_step = 0

        def parent_turn_2(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal turn2_step
            turn2_step += 1
            if turn2_step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='inspect_search', args=json.dumps({'search_id': sid})
                        )
                    ]
                )
            if turn2_step == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='inject_hint',
                            args=json.dumps({'search_id': sid, 'hint': 'Check DB pool'}),
                        )
                    ]
                )
            if turn2_step == 3:
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='stop_search', args=json.dumps({'search_id': sid}))
                    ]
                )
            return ModelResponse(parts=[TextPart(content='Stopped cleanly.')])

        agent2 = Agent(
            model=_streaming_model(parent_turn_2),
            capabilities=[LocalWorkspace(tmp_path), cap],
        )
        res2 = await agent2.run('Inspect, steer, and stop')
        assert 'Stopped cleanly' in res2.output

        final_snap = await store.get_snapshot(sid)
        assert final_snap.metadata.status == 'stopped'
        assert len(final_snap.hints) == 1
        assert final_snap.hints[0].text == 'Check DB pool'
        assert final_snap.hints[0].author == 'parent_agent'


async def test_workspace_factory_called_per_worker_and_cleaned_up_on_error(tmp_path: Path) -> None:
    store = InMemoryBlackboardStore()
    created: list[str] = []
    cleaned_up: list[str] = []

    @asynccontextmanager
    async def factory(worker_id: str) -> AsyncGenerator[AbstractCapability[object]]:
        created.append(worker_id)
        try:
            yield LocalWorkspace(tmp_path)
        finally:
            cleaned_up.append(worker_id)

    def failing_worker(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise RuntimeError('simulated worker crash')

    def reason_model(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _output_tool(info, ReasonDecision(outcome='unsolvable').model_dump())

    parent_step = 0

    def parent_model(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal parent_step
        parent_step += 1
        if parent_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='start_search',
                        args=json.dumps(
                            {
                                'goal': 'Crash test',
                                'initial_intents': ['Intent A', 'Intent B'],
                                'skip_bootstrap': True,
                            }
                        ),
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content='Done.')])

    agent = Agent(
        model=_streaming_model(parent_model),
        capabilities=[
            StateSpaceSearch(
                store=store,
                worker_model=FunctionModel(failing_worker),
                reason_model=FunctionModel(reason_model),
                worker_capabilities=(),
                workspace_factory=factory,
                max_concurrency=2,
            )
        ],
    )
    await agent.run('Run crash test')
    assert len(created) == 2
    assert set(cleaned_up) == set(created)
