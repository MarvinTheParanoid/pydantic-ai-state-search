"""Core domain models and structured worker output schemas."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal['confirmed', 'ruled_out', 'tentative']
IntentStatus = Literal['open', 'claimed', 'done', 'dropped']
HintAuthor = Literal['user', 'parent_agent', 'judge']
SearchStatus = Literal['running', 'completed', 'stopped', 'failed', 'stalled']
ReasonOutcome = Literal['continue', 'goal_reached', 'unsolvable']


def _utc_now() -> datetime:
    return datetime.now(UTC)


class FactInput(BaseModel):
    """Uncommitted fact produced by a worker or seeded at search creation."""

    statement: str = Field(description='Concise verified finding.')
    evidence: str = Field(
        default='',
        description='Command output, file:line, or observation backing the fact.',
    )
    confidence: Confidence = 'confirmed'
    source_intent_id: str | None = None


class IntentInput(BaseModel):
    """Uncommitted investigation intent proposed by the Reason phase or seeded initially."""

    goal: str = Field(description='Concrete, testable hypothesis or investigation target.')
    source_fact_ids: list[str] = Field(
        default_factory=lambda: ['origin'],
        description='Fact IDs motivating this intent, or ["origin"].',
    )
    priority: int = Field(default=50, ge=0, le=100)


class HintInput(BaseModel):
    """Uncommitted steering hint injected by a user, parent agent, or judge."""

    text: str
    author: HintAuthor = 'user'


class DropIntent(BaseModel):
    """Directive from the Reason phase to drop an obsolete or invalidated intent."""

    intent_id: str
    reason: str


class Fact(BaseModel):
    """A persisted verified finding in the blackboard DAG."""

    id: str
    statement: str
    evidence: str = ''
    confidence: Confidence = 'confirmed'
    source_intent_id: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)


class Intent(BaseModel):
    """A persisted investigation target in the blackboard DAG."""

    id: str
    goal: str
    source_fact_ids: list[str] = Field(default_factory=lambda: ['origin'])
    priority: int = Field(default=50, ge=0, le=100)
    status: IntentStatus = 'open'
    drop_reason: str | None = None
    claimed_by: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)


class Hint(BaseModel):
    """A persisted steering hint in the blackboard."""

    id: str
    text: str
    author: HintAuthor = 'user'
    created_at: datetime = Field(default_factory=_utc_now)


class SearchMetadata(BaseModel):
    """Top-level metadata and status for a search session."""

    search_id: str
    goal: str
    constraints: list[str] = Field(default_factory=list)
    status: SearchStatus = 'running'
    final_answer: str | None = None
    step_count: int = 0
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


class BlackboardSnapshot(BaseModel):
    """Consistent point-in-time view of a search blackboard."""

    metadata: SearchMetadata
    revision: int
    facts: list[Fact] = Field(default_factory=list)
    intents: list[Intent] = Field(default_factory=list)
    hints: list[Hint] = Field(default_factory=list)

    @property
    def total_nodes(self) -> int:
        """Total number of graph nodes (facts + intents + hints)."""
        return len(self.facts) + len(self.intents) + len(self.hints)


class BootstrapResult(BaseModel):
    """Structured output of the Phase 1 Bootstrap worker."""

    solved: bool = False
    final_answer: str | None = None
    facts: list[FactInput] = Field(default_factory=list)
    summary: str = ''


class ReasonDecision(BaseModel):
    """Structured output of the Phase 2 tool-free Reason synthesizer."""

    outcome: ReasonOutcome = 'continue'
    final_answer: str | None = None
    drop_intents: list[DropIntent] = Field(default_factory=list)
    new_intents: list[IntentInput] = Field(default_factory=list)
    rationale: str = ''


class ExploreResult(BaseModel):
    """Structured output of a Phase 3 Explore worker (facts only, never intents)."""

    facts: list[FactInput] = Field(default_factory=list)
    summary: str = ''


def format_elapsed(seconds: float) -> str:
    """Format an elapsed duration concisely (e.g. '18s', '2m 15s')."""
    secs = max(0, round(seconds))
    if secs < 60:
        return f'{secs}s'
    minutes, rem = divmod(secs, 60)
    if minutes < 60:
        return f'{minutes}m {rem}s' if rem else f'{minutes}m'
    hours, rem_min = divmod(minutes, 60)
    return f'{hours}h {rem_min}m' if rem_min else f'{hours}h'


def format_tokens(tokens: int) -> str:
    """Format a token count concisely (e.g. '850 tok', '12.4k tok')."""
    if tokens < 1_000:
        return f'{tokens} tok'
    if tokens < 1_000_000:
        return f'{tokens / 1_000:.1f}k tok'
    return f'{tokens / 1_000_000:.2f}M tok'


def format_cost(cost: Decimal) -> str:
    """Format a USD cost concisely (e.g. '$0.23', '$0.0042')."""
    if cost < Decimal('0.01'):
        return f'${cost:.4f}'
    return f'${cost:.2f}'


@dataclass
class WorkerProgress:
    """Live in-memory telemetry for a currently running Bootstrap or Explore worker."""

    worker_id: str
    phase: Literal['bootstrap', 'explore']
    intent_id: str | None = None
    requests: int = 0
    request_limit: int = 25
    total_tokens: int = 0
    cost: Decimal = field(default_factory=lambda: Decimal(0))
    started_at: float = field(default_factory=time.monotonic)

    def elapsed_seconds(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        return max(0.0, current - self.started_at)

    def format_compact(self, now: float | None = None) -> str:
        parts = [
            f'req {self.requests}/{self.request_limit}',
            format_elapsed(self.elapsed_seconds(now)),
        ]
        if self.total_tokens > 0:
            parts.append(format_tokens(self.total_tokens))
        if self.cost > 0:
            parts.append(format_cost(self.cost))
        return ' · '.join(parts)


@dataclass
class SearchProgress:
    """Live in-memory progress summary for an active or completed search."""

    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    completed_tokens: int = 0
    completed_cost: Decimal = field(default_factory=lambda: Decimal(0))
    active_workers: dict[str, WorkerProgress] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.completed_tokens + sum(w.total_tokens for w in self.active_workers.values())

    @property
    def total_cost(self) -> Decimal:
        return self.completed_cost + sum((w.cost for w in self.active_workers.values()), Decimal(0))

    def elapsed_seconds(self, now: float | None = None) -> float:
        end = (
            self.ended_at
            if self.ended_at is not None
            else (time.monotonic() if now is None else now)
        )
        return max(0.0, end - self.started_at)

    def worker_for_intent(self, intent_id: str) -> WorkerProgress | None:
        for worker in self.active_workers.values():
            if worker.intent_id == intent_id:
                return worker
        return None
