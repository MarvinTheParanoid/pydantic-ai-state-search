# `pydantic-ai-state-search`

A standalone, reusable **blackboard-coordinated state-space search capability** for [Pydantic AI](https://ai.pydantic.dev/) agents, inspired by [Cairn](https://github.com/oritera/Cairn).

It enables any Pydantic AI agent—interactive coding agents (such as Pax) or headless backend agents—to launch, monitor, steer, and stop asynchronous multi-worker investigations for high-branching, unknown-topology problems (flaky/distributed bugs, multi-hypothesis performance tuning, undocumented system exploration).

## Architecture

* **Three-phase Cairn OODA loop:** `Bootstrap` (optional direct solve) -> `Reason` (pure tool-free DAG synthesis) -> parallel stateless `Explore` workers (Facts only, fresh context windows) with a tool-free `conclude` fallback on timeout or `UsageLimitExceeded`.
* **Typed Fact–Intent–Hint DAG:** Persisted via `BlackboardStore` (`InMemoryBlackboardStore` or WAL-mode `SqliteBlackboardStore`) with optimistic concurrency control (`expected_revision`) and atomic sequential IDs (`F1`, `I1`, `H1`).
* **Idiomatic Pydantic AI capability:** `StateSpaceSearch(AbstractCapability[Any])` mirrors `pydantic-ai-harness`'s `Timers` pattern—supporting both single-run mode (`registry=None`, keeps the run alive until completion milestones arrive via `<search_milestone>`) and multi-turn host mode (`registry=SearchRegistry()`).
* **Zero Pax coupling in core:** Optional Pax TUI integration lives in `pydantic_ai_state_search.pax_plugin`.

## Installation

Requires Python 3.15+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv add pydantic-ai-state-search
# With SQLite persistence:
uv add "pydantic-ai-state-search[sqlite]"
# With Pax TUI plugin:
uv add "pydantic-ai-state-search[pax]"
```

## Quickstart: Standalone `Agent`

In single-run mode (`registry=None`), `agent.run()` stays alive while the background search runs and automatically wakes the parent agent with a `SearchMilestonePart` (`<search_milestone>`) when the search completes or stalls:

```python
import asyncio
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_state_search import SqliteBlackboardStore, StateSpaceSearch


async def main() -> None:
    agent = Agent(
        'anthropic:claude-sonnet-4-6',
        capabilities=[
            LocalWorkspace(Path('.')),
            StateSpaceSearch(
                store=SqliteBlackboardStore('.state-search.db'),
                reason_model='anthropic:claude-opus-4-6',
                worker_model='anthropic:claude-sonnet-4-6',
                max_concurrency=3,
                max_steps=20,
            ),
        ],
    )
    result = await agent.run(
        'Root-cause why the integration tests intermittently fail under parallel execution.'
    )
    print(result.output)


asyncio.run(main())
```

## Testing with Pax

`pydantic-ai-pax` is included as an optional extra (`[pax]`) and `StateSpaceSearchPlugin` is a native `pydantic_ai_pax.plugins.Plugin` subclass that registers:

* `StateSpaceSearch` capability (session-scoped `SearchRegistry`, waking the prompt when a search finishes)
* `/graph [search_id]` — render the live Fact–Intent–Hint DAG
* `/hint <text> [search_id]` — inject a user steering hint directly into the blackboard
* `/search-stop [search_id]` — cancel an active search cleanly
* Live status-bar segment (`Search <id>: 7F / 2 active / 1 dropped`)

To try it in Pax right from this repo:

```bash
# 1. Sync with the optional [pax] extra
uv sync --extra pax

# 2. Launch Pax from this repo's environment (so the plugin module is importable)
just pax
```

Then inside Pax, register the plugin:

```text
/plugins add state_space_search pydantic_ai_state_search.pax_plugin:StateSpaceSearchPlugin
```

You can also pass settings JSON when adding it (or edit them later in `/plugins`):

```text
/plugins add state_space_search pydantic_ai_state_search.pax_plugin:StateSpaceSearchPlugin {"max_concurrency": 3, "db_path": ".state-search.db"}
```

Once enabled, ask Pax to investigate a hard multi-hypothesis problem, watch the status bar, and use `/graph`, `/hint`, or `/search-stop` at any time (even mid-turn).

### Programmatic Multi-Turn Usage

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_state_search import InMemoryBlackboardStore, SearchRegistry
from pydantic_ai_state_search.pax_plugin import StateSpaceSearchPaxPlugin

store = InMemoryBlackboardStore()
registry = SearchRegistry()
plugin = StateSpaceSearchPaxPlugin(store=store, registry=registry)


async def run_session() -> None:
    async with registry.opened():
        agent = Agent(
            'anthropic:claude-sonnet-4-6',
            capabilities=[LocalWorkspace('.'), plugin.capability],
        )
        await agent.run('Start investigating the memory leak in the worker pool.')
        print(plugin.status_bar_segment())
        print(await plugin.handle_graph())
        print(await plugin.handle_hint('Check cache eviction policy in cache.py'))
        print(await plugin.handle_search_stop())
```

## Development

This repo uses `uv`, `ruff`, `ty`, `pytest`, and [`just`](https://github.com/casey/just):

```bash
just sync       # Install dependencies
just fmt        # Format with ruff
just lint       # Lint with ruff
just typecheck  # Type check with ty
just test       # Run pytest
just check      # Run format check, lint, typecheck, and tests
```
