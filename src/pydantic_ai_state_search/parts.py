"""Milestone wake-up part delivered into the parent agent run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic_ai.framing import register_tag
from pydantic_ai.messages import DataCapabilityPart

register_tag('search_milestone')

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
