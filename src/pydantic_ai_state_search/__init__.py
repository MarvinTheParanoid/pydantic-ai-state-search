"""Blackboard-coordinated state-space search capability for Pydantic AI agents."""

from pydantic_ai_state_search.capability import StateSpaceSearch
from pydantic_ai_state_search.dispatcher import DispatcherConfig, SearchDispatcher
from pydantic_ai_state_search.errors import (
    BlackboardConflictError,
    SearchAlreadyExistsError,
    SearchNotFoundError,
    StateSearchError,
)
from pydantic_ai_state_search.models import (
    BlackboardSnapshot,
    BootstrapResult,
    DropIntent,
    ExploreResult,
    Fact,
    FactInput,
    Hint,
    HintInput,
    Intent,
    IntentInput,
    ReasonDecision,
    SearchMetadata,
    SearchProgress,
    WorkerProgress,
)
from pydantic_ai_state_search.parts import SearchHintPart, SearchMilestonePart
from pydantic_ai_state_search.policy import DefaultFrontierPolicy, FrontierPolicy
from pydantic_ai_state_search.registry import ActiveSearchInfo, SearchRegistry
from pydantic_ai_state_search.snapshot import SnapshotProjector, render_inline_snapshot
from pydantic_ai_state_search.stores import (
    BlackboardStore,
    CommitPatch,
    InMemoryBlackboardStore,
    SqliteBlackboardStore,
    commit_with_retry,
)
from pydantic_ai_state_search.workers import WorkerRuntimeConfig, default_worker_capabilities

__all__ = [
    'ActiveSearchInfo',
    'BlackboardConflictError',
    'BlackboardSnapshot',
    'BlackboardStore',
    'BootstrapResult',
    'CommitPatch',
    'DefaultFrontierPolicy',
    'DispatcherConfig',
    'DropIntent',
    'ExploreResult',
    'Fact',
    'FactInput',
    'FrontierPolicy',
    'Hint',
    'HintInput',
    'InMemoryBlackboardStore',
    'Intent',
    'IntentInput',
    'ReasonDecision',
    'SearchAlreadyExistsError',
    'SearchDispatcher',
    'SearchHintPart',
    'SearchMetadata',
    'SearchMilestonePart',
    'SearchNotFoundError',
    'SearchProgress',
    'SearchRegistry',
    'SnapshotProjector',
    'SqliteBlackboardStore',
    'StateSearchError',
    'StateSpaceSearch',
    'WorkerProgress',
    'WorkerRuntimeConfig',
    'commit_with_retry',
    'default_worker_capabilities',
    'render_inline_snapshot',
]
