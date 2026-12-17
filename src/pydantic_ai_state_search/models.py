"""Core domain models and structured worker output schemas."""

from __future__ import annotations

from datetime import UTC, datetime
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
