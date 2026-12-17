"""End-to-end deterministic tests for SearchDispatcher and SearchRegistry."""

from __future__ import annotations

import asyncio
import json

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from pydantic_ai_state_search.dispatcher import DispatcherConfig, SearchDispatcher
from pydantic_ai_state_search.models import (
    BootstrapResult,
    ExploreResult,
    FactInput,
    HintInput,
    IntentInput,
    ReasonDecision,
)
from pydantic_ai_state_search.parts import SearchMilestonePart
from pydantic_ai_state_search.registry import SearchRegistry
from pydantic_ai_state_search.stores import CommitPatch, InMemoryBlackboardStore, commit_with_retry
from pydantic_ai_state_search.workers import WorkerRuntimeConfig


def _tool_response(info: AgentInfo, payload: dict[str, object]) -> ModelResponse:
    assert info.output_tools
    return ModelResponse(
        parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=json.dumps(payload))]
    )


async def test_bootstrap_solved_in_one_step() -> None:
    store = InMemoryBlackboardStore()
    await store.create_search('s-boot', goal='Find default port')
    reason_called = False

    def boot_model(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _tool_response(
            info,
            BootstrapResult(
                solved=True,
                final_answer='Default port is 8080',
                facts=[FactInput(statement='PORT=8080 in settings.py', evidence='settings.py:3')],
                summary='Solved immediately',
            ).model_dump(),
        )

    def reason_model(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal reason_called
        reason_called = True
        return _tool_response(info, ReasonDecision(outcome='unsolvable').model_dump())

    milestones: list[SearchMilestonePart] = []
    dispatcher = SearchDispatcher(
        search_id='s-boot',
        store=store,
        worker_config=WorkerRuntimeConfig(
            worker_model=FunctionModel(boot_model),
            reason_model=FunctionModel(reason_model),
            worker_capabilities=(),
        ),
        on_milestone=milestones.append,
    )
    snap = await dispatcher.run()
    assert snap.metadata.status == 'completed'
    assert snap.metadata.step_count == 1
    assert snap.metadata.final_answer == 'Default port is 8080'
    assert reason_called is False
    assert len(milestones) == 1
    assert milestones[0].milestone == 'completed'


async def test_multistep_ooda_loop_concurrency_and_truncation() -> None:
    store = InMemoryBlackboardStore()
    await store.create_search('s-ooda', goal='Root-cause memory leak')

    reason_calls = 0
    in_flight_workers = 0
    max_observed_concurrency = 0

    def reason_fn(msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal reason_calls
        reason_calls += 1
        if reason_calls == 1:
            # Propose 4 intents when max_intents_per_reason=2 (must be truncated to 2)
            # Include an invalid source_fact_id to verify sanitization
            return _tool_response(
                info,
                ReasonDecision(
                    outcome='continue',
                    new_intents=[
                        IntentInput(
                            goal='Inspect cache eviction',
                            source_fact_ids=['F999'],
                            priority=90,
                        ),
                        IntentInput(
                            goal='Inspect connection pool',
                            source_fact_ids=['origin'],
                            priority=80,
                        ),
                        IntentInput(
                            goal='Should be truncated 1',
                            priority=70,
                        ),
                        IntentInput(
                            goal='Should be truncated 2',
                            priority=60,
                        ),
                    ],
                    rationale='Branch across top two hypotheses',
                ).model_dump(),
            )
        first_part = msgs[0].parts[0]
        prompt_text = str(first_part.content) if isinstance(first_part, UserPromptPart) else ''
        if '## Facts (2)' not in prompt_text:
            return _tool_response(
                info,
                ReasonDecision(
                    outcome='continue', rationale='Waiting for second worker'
                ).model_dump(),
            )
        return _tool_response(
            info,
            ReasonDecision(
                outcome='goal_reached',
                final_answer='Unbounded LRU cache in cache.py leaks memory.',
                rationale='Confirmed by F1 and F2',
            ).model_dump(),
        )

    async def explore_fn(msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal in_flight_workers, max_observed_concurrency
        in_flight_workers += 1
        max_observed_concurrency = max(max_observed_concurrency, in_flight_workers)
        try:
            await asyncio.sleep(0.03)
            first_part = msgs[0].parts[0]
            prompt_text = str(first_part.content) if isinstance(first_part, UserPromptPart) else ''
            if 'cache eviction' in prompt_text:
                fact = FactInput(statement='Cache has maxsize=None', evidence='cache.py:14')
            else:
                fact = FactInput(
                    statement='Pool is bounded to 10',
                    evidence='pool.py:8',
                    confidence='ruled_out',
                )
            return _tool_response(
                info,
                ExploreResult(facts=[fact], summary='Explored').model_dump(),
            )
        finally:
            in_flight_workers -= 1

    dispatcher = SearchDispatcher(
        search_id='s-ooda',
        store=store,
        worker_config=WorkerRuntimeConfig(
            worker_model=FunctionModel(explore_fn),
            reason_model=FunctionModel(reason_fn),
            worker_capabilities=(),
            max_intents_per_reason=2,
        ),
        dispatcher_config=DispatcherConfig(max_concurrency=2, skip_bootstrap=True),
    )
    snap = await dispatcher.run()

    assert snap.metadata.status == 'completed'
    assert snap.metadata.final_answer == 'Unbounded LRU cache in cache.py leaks memory.'
    assert len(snap.intents) == 2  # Deterministically truncated from 4 -> 2
    assert snap.intents[0].source_fact_ids == ['origin']  # Invalid F999 sanitized
    assert max_observed_concurrency == 2
    assert len(snap.facts) == 2
    assert {f.source_intent_id for f in snap.facts} == {'I1', 'I2'}


async def test_concurrent_hint_injection_during_explore() -> None:
    store = InMemoryBlackboardStore()
    await store.create_search(
        's-hint',
        goal='Find flaky test',
        initial_intents=[IntentInput(goal='Check test_auth.py', priority=80)],
    )

    started = asyncio.Event()
    proceed = asyncio.Event()

    async def explore_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        started.set()
        await proceed.wait()
        return _tool_response(
            info,
            ExploreResult(
                facts=[FactInput(statement='Clock skew in test_auth.py', evidence='line 42')]
            ).model_dump(),
        )

    def reason_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _tool_response(
            info,
            ReasonDecision(
                outcome='goal_reached',
                final_answer='Clock skew in test_auth.py',
            ).model_dump(),
        )

    dispatcher = SearchDispatcher(
        search_id='s-hint',
        store=store,
        worker_config=WorkerRuntimeConfig(
            worker_model=FunctionModel(explore_fn),
            reason_model=FunctionModel(reason_fn),
            worker_capabilities=(),
        ),
        dispatcher_config=DispatcherConfig(max_concurrency=1, skip_bootstrap=True),
    )
    run_task = asyncio.create_task(dispatcher.run())
    await started.wait()

    # Inject multiple hints concurrently while Explore is active
    await asyncio.gather(
        *[
            commit_with_retry(
                store,
                's-hint',
                lambda _s, idx=i: CommitPatch(
                    new_hints=[HintInput(text=f'Hint {idx}', author='user')]
                ),
            )
            for i in range(5)
        ]
    )
    proceed.set()

    final_snap = await run_task
    assert final_snap.metadata.status == 'completed'
    assert len(final_snap.hints) == 5
    assert len(final_snap.facts) == 1


async def test_registry_stop_marks_search_stopped() -> None:
    store = InMemoryBlackboardStore()
    await store.create_search(
        's-cancel',
        goal='Long search',
        initial_intents=[IntentInput(goal='Wait forever', priority=50)],
    )
    started = asyncio.Event()

    async def slow_explore(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        started.set()
        await asyncio.sleep(30.0)
        return _tool_response(info, ExploreResult().model_dump())

    def dummy_reason(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _tool_response(info, ReasonDecision(outcome='continue').model_dump())

    dispatcher = SearchDispatcher(
        search_id='s-cancel',
        store=store,
        worker_config=WorkerRuntimeConfig(
            worker_model=FunctionModel(slow_explore),
            reason_model=FunctionModel(dummy_reason),
            worker_capabilities=(),
        ),
        dispatcher_config=DispatcherConfig(skip_bootstrap=True),
    )

    registry = SearchRegistry()
    async with registry.opened():
        registry.launch(dispatcher=dispatcher, goal='Long search')
        await started.wait()
        assert 'Search s-cancel:' in registry.get_status_summary()
        stopped_snap = await registry.stop('s-cancel')
        assert stopped_snap is not None
        assert stopped_snap.metadata.status == 'stopped'
        assert registry.list_active() == ()


async def test_asap_hint_broadcast_steers_running_worker_and_tracks_progress() -> None:
    store = InMemoryBlackboardStore()
    await store.create_search(
        's-steer',
        goal='Find config bug',
        initial_intents=[IntentInput(goal='Investigate config', priority=80)],
    )

    first_turn_started = asyncio.Event()
    hint_injected = asyncio.Event()
    saw_hint_in_worker = False
    worker_turn = 0

    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.messages import ModelRequest
    from pydantic_ai.toolsets import FunctionToolset

    class _DummyToolCap(AbstractCapability[object]):
        def get_toolset(self) -> FunctionToolset[object]:
            ts: FunctionToolset[object] = FunctionToolset(id='dummy')

            async def probe() -> str:
                first_turn_started.set()
                await hint_injected.wait()
                return 'probe ok'

            ts.add_function(probe)
            return ts

    async def explore_fn(msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal worker_turn, saw_hint_in_worker
        worker_turn += 1
        for msg in msgs:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if 'Check bar.py instead' in str(getattr(part, 'content', '')):
                        saw_hint_in_worker = True
        if worker_turn == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='probe', args='{}')])
        return _tool_response(
            info,
            ExploreResult(
                facts=[FactInput(statement='Found in bar.py', evidence='bar.py:10')]
            ).model_dump(),
        )

    def reason_fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _tool_response(
            info,
            ReasonDecision(outcome='goal_reached', final_answer='Found in bar.py').model_dump(),
        )

    dispatcher = SearchDispatcher(
        search_id='s-steer',
        store=store,
        worker_config=WorkerRuntimeConfig(
            worker_model=FunctionModel(explore_fn),
            reason_model=FunctionModel(reason_fn),
            worker_capabilities=(_DummyToolCap(),),
            worker_request_limit=10,
        ),
        dispatcher_config=DispatcherConfig(max_concurrency=1, skip_bootstrap=True),
    )

    registry = SearchRegistry()
    async with registry.opened():
        registry.launch(dispatcher=dispatcher, goal='Find config bug')
        await asyncio.wait_for(first_turn_started.wait(), timeout=2.0)

        # Verify live progress telemetry while worker is active
        progress = registry.get_progress('s-steer')
        assert progress is not None
        assert len(progress.active_workers) == 1
        worker_prog = progress.worker_for_intent('I1')
        assert worker_prog is not None
        assert 'req 1/10' in worker_prog.format_compact()

        # Commit hint and broadcast with priority='asap' to running worker
        updated = await commit_with_retry(
            store,
            's-steer',
            lambda _s: CommitPatch(
                new_hints=[HintInput(text='Check bar.py instead', author='user')]
            ),
        )
        nudged = registry.broadcast_hint('s-steer', updated.hints[-1])
        assert nudged == 1
        hint_injected.set()

        # Wait for search to complete
        for _ in range(50):
            snap = await store.get_snapshot('s-steer')
            if snap.metadata.status == 'completed':
                break
            await asyncio.sleep(0.02)
        assert snap.metadata.status == 'completed'
        assert saw_hint_in_worker is True
        assert progress.ended_at is not None
