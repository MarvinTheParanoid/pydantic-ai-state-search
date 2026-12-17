"""Bootstrap, Reason, and Explore worker runners with conclude fallback."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from opentelemetry import trace
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Caching
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import KnownModelName, Model, ModelRequestContext
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import UsageLimits
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits

from pydantic_ai_state_search.models import (
    BootstrapResult,
    ExploreResult,
    Intent,
    ReasonDecision,
    WorkerProgress,
)
from pydantic_ai_state_search.parts import SearchHintPart

_TRACER = trace.get_tracer('pydantic_ai_state_search')

_BOOTSTRAP_INSTRUCTIONS = """\
You are a focused investigative worker running the Bootstrap phase of a state-space search.
Try to solve the goal directly if it can be verified quickly with concrete evidence.
If you solve it, set `solved=True` and provide `final_answer` with supporting `facts`.
If deeper multi-branch investigation is needed, set `solved=False` and return any verified
facts discovered so far so the search frontier can build on them.
Only report facts backed by concrete evidence you observed.\
"""

_REASON_INSTRUCTIONS = """\
You are the pure graph synthesizer (Reason phase) of a blackboard state-space search.
You have NO tools. Evaluate the current Fact-Intent-Hint DAG and decide the next step:
- If confirmed facts conclusively answer the goal, set `outcome='goal_reached'` and `final_answer`.
- If the goal is proven impossible or all avenues are exhausted, set `outcome='unsolvable'`.
- Otherwise, set `outcome='continue'`, drop obsolete/invalidated intents in `drop_intents`
  with a clear `reason`, and propose up to `max_intents_per_reason` testable `new_intents`
  citing motivating `source_fact_ids` (or `["origin"]`).
Never re-propose an intent that was already completed or dropped.\
"""

_EXPLORE_INSTRUCTIONS = """\
You are a stateless Explore worker in a blackboard state-space search.
Investigate ONLY your assigned Intent using the available tools and the blackboard context.
Return ONLY verified Facts (confirmed, ruled_out, or tentative) backed by concrete evidence
(file:line, command output, or direct observation). Do not propose new intents.\
"""

_CONCLUDE_PROMPT = (
    'Your execution budget or timeout has been reached. Do not run further actions. '
    'Extract and return only confirmed facts with concrete evidence from the work completed so far.'
)


def default_worker_capabilities() -> list[AbstractCapability[Any]]:
    """Build the default lean capability stack for Bootstrap and Explore workers."""
    caps: list[AbstractCapability[Any]] = [
        FileSystem(),
        Shell(),
        ToolOutputLimits(),
        Caching(),
    ]
    try:
        from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments
    except ImportError:
        pass
    else:
        caps.append(RepairToolArguments())
    return caps


def sanitize_message_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Ensure every ToolCallPart in `messages` has a matching ToolReturnPart.

    When a worker is interrupted mid-tool-call by a timeout, the captured history may end
    with a `ModelResponse` containing unanswered `ToolCallPart`s, which model providers
    reject if sent to the tool-free `conclude` recovery call.
    """
    sanitized: list[ModelMessage] = []
    messages_list = list(messages)
    for idx, msg in enumerate(messages_list):
        sanitized.append(msg)
        if not isinstance(msg, ModelResponse):
            continue
        tool_calls = [part for part in msg.parts if isinstance(part, ToolCallPart)]
        if not tool_calls:
            continue
        answered_ids: set[str] = set()
        if idx + 1 < len(messages_list):
            next_msg = messages_list[idx + 1]
            if isinstance(next_msg, ModelRequest):
                answered_ids = {
                    part.tool_call_id for part in next_msg.parts if isinstance(part, ToolReturnPart)
                }
        missing = [tc for tc in tool_calls if tc.tool_call_id not in answered_ids]
        if missing:
            synthetic_parts = [
                ToolReturnPart(
                    tool_name=tc.tool_name,
                    content='Cancelled due to worker timeout or budget limit.',
                    tool_call_id=tc.tool_call_id,
                    outcome='interrupted',
                )
                for tc in missing
            ]
            sanitized.append(ModelRequest(parts=synthetic_parts))
    return sanitized


ResponseCallback = Callable[[str, ModelResponse], Awaitable[None] | None]


@dataclass
class WorkerHandle:
    """Live telemetry and mid-run ASAP steering handle for an active worker."""

    progress: WorkerProgress
    _enqueue: Callable[[SearchHintPart], str | None] | None = field(default=None, repr=False)

    def steer(self, part: SearchHintPart) -> bool:
        """Enqueue a steering hint with priority='asap' into this running worker."""
        if self._enqueue is None:
            return False
        return self._enqueue(part) is not None


@dataclass
class _RecordWorkerResponse(AbstractCapability[Any]):
    """Internal capability that forwards each worker ModelResponse for usage/cost tracking."""

    phase: str
    callback: ResponseCallback

    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        del ctx, request_context
        res = self.callback(self.phase, response)
        if inspect.isawaitable(res):
            await res
        return response


@dataclass(frozen=True)
class WorkerRuntimeConfig:
    """Execution settings shared across Bootstrap, Reason, and Explore workers."""

    worker_model: Model | KnownModelName | str
    reason_model: Model | KnownModelName | str
    conclude_model: Model | KnownModelName | str | None = None
    worker_capabilities: Sequence[AbstractCapability[Any]] | None = None
    spend_limits: AbstractCapability[Any] | None = None
    guardrails: Sequence[AbstractCapability[Any]] = field(default_factory=tuple)
    explore_timeout_s: float = 300.0
    conclude_timeout_s: float = 60.0
    worker_request_limit: int = 25
    max_intents_per_reason: int = 2
    on_worker_response: ResponseCallback | None = None


def _build_worker_caps(
    config: WorkerRuntimeConfig,
    phase: str,
    extra_capabilities: Sequence[AbstractCapability[Any]] = (),
) -> list[AbstractCapability[Any]]:
    base = (
        list(config.worker_capabilities)
        if config.worker_capabilities is not None
        else default_worker_capabilities()
    )
    caps: list[AbstractCapability[Any]] = [*base, *extra_capabilities]
    if config.spend_limits is not None:
        caps.append(config.spend_limits)
    caps.extend(config.guardrails)
    if config.on_worker_response is not None:
        caps.append(_RecordWorkerResponse(phase=phase, callback=config.on_worker_response))
    return caps


def _build_reason_caps(
    config: WorkerRuntimeConfig,
    phase: str = 'reason',
) -> list[AbstractCapability[Any]]:
    caps: list[AbstractCapability[Any]] = [Caching()]
    if config.spend_limits is not None:
        caps.append(config.spend_limits)
    if config.on_worker_response is not None:
        caps.append(_RecordWorkerResponse(phase=phase, callback=config.on_worker_response))
    return caps


async def _run_with_conclude_fallback[OutputT: (BootstrapResult, ExploreResult)](
    *,
    name: str,
    model: Model | KnownModelName | str,
    conclude_model: Model | KnownModelName | str | None = None,
    output_type: type[OutputT],
    instructions: str,
    prompt: str,
    capabilities: Sequence[AbstractCapability[Any]],
    conclude_capabilities: Sequence[AbstractCapability[Any]],
    timeout_s: float,
    conclude_timeout_s: float,
    request_limit: int,
    workspace: WorkspaceBackend | WorkspaceRef | None = None,
    handle: WorkerHandle | None = None,
) -> OutputT:
    agent: Agent[None, OutputT] = Agent(
        model=model,
        name=name,
        output_type=output_type,
        instructions=instructions,
        capabilities=list(capabilities),
    )
    captured_messages: list[ModelMessage] = []
    try:
        async with asyncio.timeout(timeout_s):
            async with agent.iter(
                prompt,
                usage_limits=UsageLimits(request_limit=request_limit),
                workspace=workspace,
            ) as run:
                if handle is not None:
                    handle._enqueue = lambda part: run.enqueue(part, priority='asap')
                try:
                    async for _node in run:
                        captured_messages = list(run.all_messages())
                        if handle is not None:
                            usage = run.usage
                            handle.progress.requests = usage.requests
                            handle.progress.total_tokens = usage.total_tokens
                            if usage.cost is not None:
                                handle.progress.cost = usage.cost
                finally:
                    if handle is not None:
                        handle._enqueue = None
                        usage = run.usage
                        handle.progress.requests = usage.requests
                        handle.progress.total_tokens = usage.total_tokens
                        if usage.cost is not None:
                            handle.progress.cost = usage.cost
                assert run.result is not None
                return run.result.output
    except (TimeoutError, UsageLimitExceeded) as exc:
        trigger = 'timeout' if isinstance(exc, TimeoutError) else 'usage_limit'
        return await _run_conclude_recovery(
            model=conclude_model if conclude_model is not None else model,
            output_type=output_type,
            captured_messages=captured_messages,
            conclude_capabilities=conclude_capabilities,
            conclude_timeout_s=conclude_timeout_s,
            handle=handle,
            trigger=trigger,
        )


async def _run_conclude_recovery[OutputT: (BootstrapResult, ExploreResult)](
    *,
    model: Model | KnownModelName | str,
    output_type: type[OutputT],
    captured_messages: Sequence[ModelMessage],
    conclude_capabilities: Sequence[AbstractCapability[Any]],
    conclude_timeout_s: float,
    handle: WorkerHandle | None = None,
    trigger: str = 'timeout',
) -> OutputT:
    sanitized = sanitize_message_history(captured_messages)
    recovery_agent: Agent[None, OutputT] = Agent(
        model=model,
        name='state_search_conclude',
        output_type=output_type,
        instructions=_CONCLUDE_PROMPT,
        toolsets=[],
        capabilities=list(conclude_capabilities),
    )
    attrs: dict[str, Any] = {'trigger': trigger}
    if handle is not None:
        attrs['worker_id'] = handle.progress.worker_id
        attrs['phase'] = handle.progress.phase
        if handle.progress.intent_id is not None:
            attrs['intent_id'] = handle.progress.intent_id
    with _TRACER.start_as_current_span('state_space_search.conclude', attributes=attrs) as span:
        try:
            async with asyncio.timeout(conclude_timeout_s):
                result = await recovery_agent.run(
                    _CONCLUDE_PROMPT,
                    message_history=sanitized or None,
                    usage_limits=UsageLimits(request_limit=3),
                )
                if handle is not None:
                    handle.progress.total_tokens += result.usage.total_tokens
                    if result.usage.cost is not None:
                        handle.progress.cost += result.usage.cost
                span.set_attribute('recovered_facts', len(result.output.facts))
                return result.output
        except TimeoutError, UsageLimitExceeded:
            span.set_attribute('recovered_facts', 0)
            return output_type()


async def run_bootstrap(
    *,
    goal: str,
    constraints: Sequence[str],
    snapshot_markdown: str,
    config: WorkerRuntimeConfig,
    workspace: WorkspaceBackend | WorkspaceRef | None = None,
    extra_capabilities: Sequence[AbstractCapability[Any]] = (),
    handle: WorkerHandle | None = None,
) -> BootstrapResult:
    """Run Phase 1 Bootstrap worker to attempt direct solve or seed initial facts."""
    prompt_parts = [f'Goal: {goal}']
    if constraints:
        prompt_parts.append('Constraints:\n' + '\n'.join(f'- {c}' for c in constraints))
    prompt_parts.append(f'\nCurrent Blackboard:\n{snapshot_markdown}')
    prompt = '\n\n'.join(prompt_parts)

    return await _run_with_conclude_fallback(
        name='state_search_bootstrap',
        model=config.worker_model,
        conclude_model=config.conclude_model,
        output_type=BootstrapResult,
        instructions=_BOOTSTRAP_INSTRUCTIONS,
        prompt=prompt,
        capabilities=_build_worker_caps(config, 'bootstrap', extra_capabilities),
        conclude_capabilities=_build_reason_caps(config, 'conclude'),
        timeout_s=config.explore_timeout_s,
        conclude_timeout_s=config.conclude_timeout_s,
        request_limit=config.worker_request_limit,
        workspace=workspace,
        handle=handle,
    )


async def run_reason(
    *,
    snapshot_markdown: str,
    config: WorkerRuntimeConfig,
    on_usage: Callable[[int, Decimal], None] | None = None,
) -> ReasonDecision:
    """Run Phase 2 pure tool-free Reason synthesizer over the blackboard DAG."""
    prompt = (
        f'{snapshot_markdown}\n\n'
        f'Propose at most {config.max_intents_per_reason} new intents if continuing.'
    )
    agent: Agent[None, ReasonDecision] = Agent(
        model=config.reason_model,
        name='state_search_reason',
        output_type=ReasonDecision,
        instructions=_REASON_INSTRUCTIONS,
        toolsets=[],
        capabilities=_build_reason_caps(config, 'reason'),
    )
    async with asyncio.timeout(config.conclude_timeout_s):
        result = await agent.run(prompt, usage_limits=UsageLimits(request_limit=5))
        if on_usage is not None:
            on_usage(result.usage.total_tokens, result.usage.cost or Decimal(0))
        return result.output


async def run_explore(
    *,
    intent: Intent,
    snapshot_markdown: str,
    config: WorkerRuntimeConfig,
    workspace: WorkspaceBackend | WorkspaceRef | None = None,
    extra_capabilities: Sequence[AbstractCapability[Any]] = (),
    handle: WorkerHandle | None = None,
) -> ExploreResult:
    """Run a Phase 3 stateless Explore worker for a single claimed Intent."""
    prompt = (
        f'Assigned Intent ({intent.id}, priority={intent.priority}):\n'
        f'{intent.goal}\n\n'
        f'Blackboard Context:\n{snapshot_markdown}'
    )
    return await _run_with_conclude_fallback(
        name=f'state_search_explore_{intent.id}',
        model=config.worker_model,
        conclude_model=config.conclude_model,
        output_type=ExploreResult,
        instructions=_EXPLORE_INSTRUCTIONS,
        prompt=prompt,
        capabilities=_build_worker_caps(config, 'explore', extra_capabilities),
        conclude_capabilities=_build_reason_caps(config, 'conclude'),
        timeout_s=config.explore_timeout_s,
        conclude_timeout_s=config.conclude_timeout_s,
        request_limit=config.worker_request_limit,
        workspace=workspace,
        handle=handle,
    )
