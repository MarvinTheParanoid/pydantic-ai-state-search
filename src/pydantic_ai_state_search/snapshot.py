"""Blackboard DAG snapshot projection for workers, Reason, and inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic_ai.workspaces import Workspace

from pydantic_ai_state_search.models import (
    BlackboardSnapshot,
    SearchProgress,
    format_cost,
    format_elapsed,
    format_tokens,
)


def render_inline_snapshot(
    snapshot: BlackboardSnapshot,
    *,
    include_dropped: bool = True,
    include_evidence: bool = True,
    progress: SearchProgress | None = None,
) -> str:
    """Render a BlackboardSnapshot as concise Markdown."""
    meta = snapshot.metadata
    status_line = (
        f'- **Status:** {meta.status} (step {meta.step_count}, revision {snapshot.revision}'
    )
    if progress is not None:
        status_line += f', elapsed {format_elapsed(progress.elapsed_seconds())}'
        if progress.total_tokens > 0:
            status_line += f', {format_tokens(progress.total_tokens)}'
        if progress.total_cost > 0:
            status_line += f', {format_cost(progress.total_cost)}'
    status_line += ')'

    lines: list[str] = [
        f'# Search `{meta.search_id}`',
        f'- **Goal:** {meta.goal}',
        status_line,
    ]
    if meta.constraints:
        lines.append('- **Constraints:**')
        lines.extend(f'  - {c}' for c in meta.constraints)
    if meta.final_answer:
        lines.append(f'- **Final Answer:** {meta.final_answer}')

    lines.append('')
    lines.append(f'## Facts ({len(snapshot.facts)})')
    if not snapshot.facts:
        lines.append('_None yet._')
    else:
        for fact in snapshot.facts:
            src = f' (from {fact.source_intent_id})' if fact.source_intent_id else ' (origin)'
            lines.append(f'- **{fact.id}** [{fact.confidence}]{src}: {fact.statement}')
            if include_evidence and fact.evidence:
                lines.append(f'  - Evidence: {fact.evidence}')

    lines.append('')
    lines.append(f'## Hints ({len(snapshot.hints)})')
    if not snapshot.hints:
        lines.append('_None._')
    else:
        for hint in snapshot.hints:
            lines.append(f'- **{hint.id}** ({hint.author}): {hint.text}')

    active_intents = [i for i in snapshot.intents if i.status in ('open', 'claimed')]
    done_intents = [i for i in snapshot.intents if i.status == 'done']
    dropped_intents = [i for i in snapshot.intents if i.status == 'dropped']

    lines.append('')
    lines.append(
        f'## Active Frontier ({len(active_intents)} open/claimed, {len(done_intents)} done)'
    )
    if not active_intents:
        lines.append('_No open or claimed intents._')
    else:
        for intent in active_intents:
            sources = ', '.join(intent.source_fact_ids) if intent.source_fact_ids else 'origin'
            claimed = f', claimed_by={intent.claimed_by}' if intent.claimed_by else ''
            worker_info = ''
            if progress is not None and intent.status == 'claimed':
                worker = progress.worker_for_intent(intent.id)
                if worker is not None:
                    worker_info = f' [{worker.format_compact()}]'
            lines.append(
                f'- **{intent.id}** [{intent.status}, p={intent.priority}{claimed}]{worker_info} '
                f'(from {sources}): {intent.goal}'
            )

    if include_dropped and dropped_intents:
        lines.append('')
        lines.append(f'## Dropped Intents ({len(dropped_intents)})')
        for intent in dropped_intents:
            reason = intent.drop_reason or 'no reason recorded'
            lines.append(f'- **{intent.id}**: {intent.goal} — _dropped: {reason}_')

    return '\n'.join(lines)


@dataclass
class SnapshotProjector:
    """Projects a BlackboardSnapshot inline or to a file-backed artifact for large graphs."""

    inline_node_threshold: int = 40
    recent_facts_count: int = 10

    def render_for_reason(self, snapshot: BlackboardSnapshot) -> str:
        """Render the DAG for the tool-free Reason phase.

        Small graphs include full evidence; large graphs omit verbose evidence strings
        so Reason keeps full graph visibility without needing filesystem tools.
        """
        include_evidence = snapshot.total_nodes < self.inline_node_threshold
        return render_inline_snapshot(
            snapshot,
            include_dropped=True,
            include_evidence=include_evidence,
        )

    def render_inspect_report(
        self,
        snapshot: BlackboardSnapshot,
        *,
        include_dropped: bool = False,
        progress: SearchProgress | None = None,
    ) -> str:
        """Render a human/parent-agent inspection report."""
        return render_inline_snapshot(
            snapshot,
            include_dropped=include_dropped,
            include_evidence=True,
            progress=progress,
        )

    async def project_for_explore(
        self,
        snapshot: BlackboardSnapshot,
        *,
        workspace: Workspace | None = None,
        scratch_dir: Path | None = None,
    ) -> tuple[str, str | None]:
        """Project the blackboard for an Explore worker.

        Returns `(prompt_markdown, snapshot_path)`. When `snapshot.total_nodes` reaches
        `inline_node_threshold` and a writable workspace or `scratch_dir` is available,
        writes the full JSON snapshot to disk and returns a compact summary pointing to it.
        """
        if snapshot.total_nodes < self.inline_node_threshold:
            return render_inline_snapshot(
                snapshot, include_dropped=True, include_evidence=True
            ), None

        payload = snapshot.model_dump_json(indent=2)
        snapshot_path: str | None = None

        if scratch_dir is not None:
            target = scratch_dir / snapshot.metadata.search_id / 'snapshot.json'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload, encoding='utf-8')
            snapshot_path = str(target)
        elif workspace is not None and workspace.attached and not workspace.read_only:
            rel_path = f'.state-search/{snapshot.metadata.search_id}/snapshot.json'
            await workspace.make_dir(f'.state-search/{snapshot.metadata.search_id}')
            await workspace.write_text(rel_path, payload)
            snapshot_path = rel_path

        if snapshot_path is None:
            return (
                render_inline_snapshot(snapshot, include_dropped=True, include_evidence=False),
                None,
            )

        summary = self._render_compact_summary(snapshot, snapshot_path)
        return summary, snapshot_path

    def _render_compact_summary(self, snapshot: BlackboardSnapshot, snapshot_path: str) -> str:
        meta = snapshot.metadata
        recent_facts = snapshot.facts[-self.recent_facts_count :]
        active_intents = [i for i in snapshot.intents if i.status in ('open', 'claimed')]
        dropped_intents = [i for i in snapshot.intents if i.status == 'dropped']

        lines: list[str] = [
            f'# Search `{meta.search_id}` (Compact Summary)',
            f'- **Goal:** {meta.goal}',
            f'- **Status:** {meta.status} (step {meta.step_count}, revision {snapshot.revision})',
            f'- **Full Snapshot File:** `{snapshot_path}` '
            f'({len(snapshot.facts)} facts, {len(snapshot.intents)} intents, '
            f'{len(snapshot.hints)} hints). '
            'Use file/grep tools on this file to inspect older facts or full evidence.',
        ]
        if meta.constraints:
            lines.append('- **Constraints:**')
            lines.extend(f'  - {c}' for c in meta.constraints)

        lines.append('')
        lines.append(f'## Recent Facts (showing last {len(recent_facts)} of {len(snapshot.facts)})')
        for fact in recent_facts:
            lines.append(f'- **{fact.id}** [{fact.confidence}]: {fact.statement}')

        lines.append('')
        lines.append(f'## Active Hints ({len(snapshot.hints)})')
        if not snapshot.hints:
            lines.append('_None._')
        else:
            for hint in snapshot.hints:
                lines.append(f'- **{hint.id}** ({hint.author}): {hint.text}')

        lines.append('')
        lines.append(f'## Open / Claimed Frontier ({len(active_intents)})')
        if not active_intents:
            lines.append('_None._')
        else:
            for intent in active_intents:
                lines.append(
                    f'- **{intent.id}** [{intent.status}, p={intent.priority}]: {intent.goal}'
                )

        if dropped_intents:
            lines.append('')
            lines.append(f'## Dropped Intents ({len(dropped_intents)})')
            for intent in dropped_intents[-10:]:
                reason = intent.drop_reason or 'no reason recorded'
                lines.append(f'- **{intent.id}**: {intent.goal} — _dropped: {reason}_')

        return '\n'.join(lines)
