"""Domain exceptions for pydantic-ai-state-search."""

from __future__ import annotations


class StateSearchError(Exception):
    """Base exception for state-space search errors."""


class BlackboardConflictError(StateSearchError):
    """Raised when an optimistic-concurrency commit sees a stale revision."""

    def __init__(self, search_id: str, expected_revision: int, actual_revision: int) -> None:
        self.search_id = search_id
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(
            f'Blackboard conflict for search {search_id!r}: '
            f'expected revision {expected_revision}, actual revision {actual_revision}.'
        )


class SearchNotFoundError(StateSearchError):
    """Raised when a requested search_id does not exist in the store."""

    def __init__(self, search_id: str) -> None:
        self.search_id = search_id
        super().__init__(f'Search {search_id!r} not found.')


class SearchAlreadyExistsError(StateSearchError):
    """Raised when attempting to create a search with an existing search_id."""

    def __init__(self, search_id: str) -> None:
        self.search_id = search_id
        super().__init__(f'Search {search_id!r} already exists.')
