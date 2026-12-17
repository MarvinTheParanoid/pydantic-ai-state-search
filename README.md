# `pydantic-ai-state-search`

A standalone, reusable **blackboard-coordinated state-space search capability** for [Pydantic AI](https://ai.pydantic.dev/) agents, inspired by [Cairn](https://github.com/oritera/Cairn).

It enables any Pydantic AI agent—interactive coding agents (such as Pax) or headless backend agents—to launch, monitor, steer, and stop asynchronous multi-worker investigations for high-branching, unknown-topology problems (flaky/distributed bugs, multi-hypothesis performance tuning, undocumented system exploration).

## Architecture

* **Three-phase Cairn OODA loop:** `Bootstrap` (optional direct solve) → `Reason` (pure tool-free DAG synthesis) → parallel stateless `Explore` workers (Facts only, fresh context windows) with a tool-free `conclude` fallback on timeout or `UsageLimitExceeded`.
* **Typed Fact–Intent–Hint DAG:** Persisted via `BlackboardStore` (`InMemoryBlackboardStore` or WAL-mode `SqliteBlackboardStore`) with optimistic concurrency control (`expected_revision`) and atomic sequential IDs (`F1`, `I1`, `H1`).
* **Live telemetry & ASAP steering:** Tracks per-worker request counts, elapsed time, tokens, and USD cost; broadcasts new `Hint`s immediately into running `Explore` workers via `priority='asap'` (`<search_hint>`).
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

By default, `StateSpaceSearch` inherits the parent agent's model for every phase (`reason_model`, `worker_model`, and `conclude_model` all default to `None`). In single-run mode (`registry=None`), `agent.run()` stays alive while the background search runs and wakes the parent agent with a `SearchMilestonePart` (`<search_milestone>`) when the search completes or stalls:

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
                # Optional per-role model overrides (see model_selection_guidelines.md):
                # reason_model='anthropic:claude-opus-4-6',
                # worker_model='anthropic:claude-sonnet-4-6',
                # conclude_model='ollama:gemma4:12b-it-qat',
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

See [model_selection_guidelines.md](model_selection_guidelines.md) for guidance on splitting models by role (`Reason` vs. `Explore` vs. `conclude`).

## Using with Pax

`StateSpaceSearchPlugin` is a native `pydantic_ai_pax.plugins.Plugin` subclass that registers:

* `StateSpaceSearch` capability backed by a session-scoped `SearchRegistry` (wakes an idle Pax prompt on `<search_milestone>`)
* `/graph [search_id]` — render the live Fact–Intent–Hint DAG with per-worker progress (`req`, elapsed time, tokens, cost)
* `/hint <text> [search_id]` — inject a user steering hint into the blackboard and immediately nudge active workers
* `/search-stop [search_id]` — cancel an active search cleanly
* `/plugins configure state_space_search` — interactive settings menu (with pickers populated from your saved Pax `/model` list)
* Live status-bar segment (`Search <id>: 4F / 2 active / 0 dropped · 42s · 31.2k tok · $0.23`)
* Native `/cost` & `/usage` integration (records each worker phase as Pax auxiliary usage)

To try it in Pax right from this repo:

```bash
# 1. Sync with the optional [pax] extra
uv sync --extra pax

# 2. Launch Pax from this repo's environment (discovers .pax/settings.json)
just pax
```

On first launch, approve the project plugin once inside Pax:

```text
/plugins enable state_space_search
```

Or add it to any Pax session manually:

```text
/plugins add state_space_search pydantic_ai_state_search.pax_plugin:StateSpaceSearchPlugin
```

By default, all search phases inherit your active Pax model. Use `/plugins configure state_space_search` anytime to override models, `max_concurrency`, `max_steps`, timeouts, or `db_path`.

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
just sync       # Install dependencies (including [pax] extra)
just pax        # Launch Pax from this repo's environment
just fmt        # Format with ruff
just lint       # Lint with ruff
just typecheck  # Type check with ty
just test       # Run pytest
just check      # Run format check, lint, typecheck, and tests
```
