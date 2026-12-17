"""Tests for Bootstrap, Reason, Explore workers and conclude fallback."""

from __future__ import annotations

import asyncio
import json

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from pydantic_ai_state_search.models import (
    BootstrapResult,
    ExploreResult,
    FactInput,
    Intent,
    IntentInput,
    ReasonDecision,
)
from pydantic_ai_state_search.workers import (
    WorkerRuntimeConfig,
    run_bootstrap,
    run_explore,
    run_reason,
    sanitize_message_history,
)


def _output_tool_response(agent_info: AgentInfo, payload: dict[str, object]) -> ModelResponse:
    assert agent_info.output_tools
    tool_name = agent_info.output_tools[0].name
    return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=json.dumps(payload))])


def test_sanitize_message_history_closes_dangling_tool_calls() -> None:
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Investigate')]),
        ModelResponse(
            parts=[ToolCallPart(tool_name='read_file', args='{}', tool_call_id='call-1')]
        ),
    ]
    sanitized = sanitize_message_history(history)
    assert len(sanitized) == 3
    last = sanitized[-1]
    assert isinstance(last, ModelRequest)
    assert isinstance(last.parts[0], ToolReturnPart)
    assert last.parts[0].tool_call_id == 'call-1'
    assert last.parts[0].outcome == 'interrupted'


async def test_run_bootstrap_and_reason_and_explore() -> None:
    def bootstrap_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _output_tool_response(
            info,
            BootstrapResult(
                solved=True,
                final_answer='Found immediately in config.py:12',
                facts=[FactInput(statement='Timeout set to 0', evidence='config.py:12')],
                summary='Solved during bootstrap',
            ).model_dump(),
        )

    def reason_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _output_tool_response(
            info,
            ReasonDecision(
                outcome='continue',
                new_intents=[IntentInput(goal='Check worker pool', priority=80)],
                rationale='Need to verify worker pool size',
            ).model_dump(),
        )

    def explore_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _output_tool_response(
            info,
            ExploreResult(
                facts=[FactInput(statement='Pool size is 1', evidence='pool.py:5')],
                summary='Checked pool.py',
            ).model_dump(),
        )

    boot_cfg = WorkerRuntimeConfig(
        worker_model=FunctionModel(bootstrap_fn),
        reason_model=FunctionModel(reason_fn),
        worker_capabilities=(),
    )
    boot_res = await run_bootstrap(
        goal='Find timeout bug',
        constraints=[],
        snapshot_markdown='# Snapshot',
        config=boot_cfg,
    )
    assert boot_res.solved is True
    assert boot_res.final_answer == 'Found immediately in config.py:12'
    assert len(boot_res.facts) == 1

    reason_res = await run_reason(snapshot_markdown='# Snapshot', config=boot_cfg)
    assert reason_res.outcome == 'continue'
    assert reason_res.new_intents[0].goal == 'Check worker pool'

    explore_cfg = WorkerRuntimeConfig(
        worker_model=FunctionModel(explore_fn),
        reason_model=FunctionModel(reason_fn),
        worker_capabilities=(),
    )
    explore_res = await run_explore(
        intent=Intent(id='I1', goal='Check worker pool'),
        snapshot_markdown='# Snapshot',
        config=explore_cfg,
    )
    assert len(explore_res.facts) == 1
    assert explore_res.facts[0].statement == 'Pool size is 1'


async def test_explore_timeout_triggers_conclude_fallback() -> None:
    calls = 0

    async def slow_then_conclude(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(5.0)
        # Second call is the tool-free conclude recovery call
        assert not info.function_tools
        return _output_tool_response(
            info,
            ExploreResult(
                facts=[
                    FactInput(
                        statement='Recovered partial finding before timeout',
                        evidence='captured trace',
                    )
                ],
                summary='Conclude recovery succeeded',
            ).model_dump(),
        )

    config = WorkerRuntimeConfig(
        worker_model=FunctionModel(slow_then_conclude),
        reason_model=FunctionModel(slow_then_conclude),
        worker_capabilities=(),
        explore_timeout_s=0.05,
        conclude_timeout_s=5.0,
    )
    result = await run_explore(
        intent=Intent(id='I1', goal='Slow investigation'),
        snapshot_markdown='# Snapshot',
        config=config,
    )
    assert calls == 2
    assert len(result.facts) == 1
    assert result.facts[0].statement == 'Recovered partial finding before timeout'


async def test_on_worker_response_callback_records_phases() -> None:
    recorded: list[tuple[str, ModelResponse]] = []

    async def on_response(phase: str, response: ModelResponse) -> None:
        recorded.append((phase, response))

    def reason_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _output_tool_response(info, ReasonDecision(outcome='unsolvable').model_dump())

    def explore_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _output_tool_response(info, ExploreResult().model_dump())

    cfg = WorkerRuntimeConfig(
        worker_model=FunctionModel(explore_fn),
        reason_model=FunctionModel(reason_fn),
        worker_capabilities=(),
        on_worker_response=on_response,
    )
    await run_reason(snapshot_markdown='# Snapshot', config=cfg)
    await run_explore(
        intent=Intent(id='I1', goal='Check'), snapshot_markdown='# Snapshot', config=cfg
    )
    assert [phase for phase, _ in recorded] == ['reason', 'explore']
