"""Milestone wake-up and mid-run hint parts for state-space search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic_ai.framing import register_tag
from pydantic_ai.messages import DataCapabilityPart

register_tag('search_milestone')
register_tag('search_hint')

MilestoneKind = Literal['completed', 'stalled', 'failed', 'stopped', 'progress_checkpoint']


@dataclass(kw_only=True)
class SearchMilestonePart(
    DataCapabilityPart[str],
    namespace='state_space_search',
    name='milestone',
    tag='search_milestone',
    attributes=('search_id', 'milestone'),
):
    """Wake-up milestone emitted by a background state-space search."""

    search_id: str
    """Identifier of the search that emitted this milestone."""

    milestone: MilestoneKind
    """Lifecycle milestone type (completed, stalled, failed, stopped, or progress_checkpoint)."""


@dataclass(kw_only=True)
class SearchHintPart(
    DataCapabilityPart[str],
    namespace='state_space_search',
    name='hint',
    tag='search_hint',
    attributes=('search_id', 'hint_id', 'author'),
):
    """Live steering hint broadcast into an active Explore/Bootstrap worker."""

    search_id: str
    """Identifier of the search receiving the hint."""

    hint_id: str
    """Sequential hint identifier (e.g. 'H1')."""

    author: str
    """Who authored the hint ('user', 'parent_agent', or 'judge')."""
