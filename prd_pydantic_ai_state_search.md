# PRD: `pydantic-ai-state-search`

> **Note for Implementing Agent:** Before writing code, inspect the installed versions and exact import paths of `pydantic_ai`, `pydantic_ai_harness`, and (if installed) `pydantic_ai_pax` in the local environment. Match the exact `AbstractCapability`, `Workspace`, `DataCapabilityPart`, `Timers`/`Registry`, and `SpendLimits` signatures present in those packages rather than assuming module paths from memory.

---

## 1. Overview & Objectives

`pydantic-ai-state-search` is a standalone, reusable Python library that provides a **blackboard-coordinated state-space search capability** for Pydantic AI agents.

Inspired by the architectural patterns of [Cairn](https://github.com/oritera/Cairn) (implemented clean-room; do not copy AGPL-3.0 code), it enables any Pydantic AI agent—interactive coding agents in Pax or headless backend agents—to launch, monitor, steer, and stop asynchronous multi-worker investigations for high-branching, unknown-topology problems (e.g., root-causing flaky/distributed bugs, multi-hypothesis performance tuning, undocumented system exploration, security audits).

### Core Design Principles
1. **Capability + Store + Backend split:** Follow `pydantic-ai-harness` conventions. Decouple search orchestration (`StateSpaceSearch` capability) from persistence (`BlackboardStore`), scheduling/projection (`FrontierPolicy`), and execution environments (`Workspace` / `workspace_factory`).
2. **Stigmergic coordination, not parent micromanagement:** Workers coordinate exclusively through a typed Fact–Intent–Hint DAG owned by a single-writer `asyncio` dispatcher. Do **not** build the worker pool on Harness's `SubAgents` capability.
3. **Reuse Harness primitives:** Never re-implement file/shell tools, sandboxes, spend tracking, output truncation, or retry/repair logic. Compose native Pydantic AI / Harness capabilities inside workers.
4. **Zero Pax coupling in core:** The core package must work with any `pydantic_ai.Agent`. Pax TUI integration lives in an optional extra (`[pax]`).

### Non-Goals (v1)
* Running external CLI agents (e.g., Claude Code, Codex) as subprocesses or mounting host Docker sockets.
* Running a standalone HTTP/WebSocket server or web dashboard.
* Distributed multi-machine worker queues (keep `BlackboardStore` async-ready for a future Postgres/remote backend, but ship `InMemory` and `Sqlite` in v1).
* Full world-state/patch tree search (MCTS over code mutations). v1 focuses on Cairn-style epistemic/investigative search (Facts, Intents, Hints); isolated workspaces are for safe experimentation/reproduction.

---

## 2. Tech Stack & Repository Layout

* **Python:** 3.15 (`requires-python = ">=3.15"`, pinned via `.python-version`)
* **Package & Environment Management:** `uv` with PEP 735 `[dependency-groups]` (e.g., `dev` group for linting, type checking, and testing), `uv_build` build backend, and committed `uv.lock`
* **Tooling & DevX:**
  * **Task Runner:** `just` (`justfile` with ergonomic recipes for `sync`, `fmt`, `lint`, `typecheck`, `test`, and `check`)
  * **Linting & Formatting:** `ruff` (`ruff check`, `ruff format`)
  * **Type Checking:** `ty` (`ty check`)
  * **Testing:** `pytest`, `pytest-asyncio`
* **Core Dependencies (latest versions, resolved via `uv add`):** `pydantic`, `pydantic-ai-slim`, `pydantic-ai-harness`
* **Optional Extras (latest versions):**
  * `[sqlite]`: `aiosqlite` (for `SqliteBlackboardStore`)
  * `[pax]`: `pydantic-ai-pax` (for TUI plugin adapter)

```text
pydantic-ai-state-search/
├── .gitignore
├── .python-version              # 3.15
├── justfile                     # DevX task runner (sync, fmt, lint, typecheck, test, check)
├── pyproject.toml               # uv + [dependency-groups], ruff, ty, pytest config
├── uv.lock
├── README.md
├── src/pydantic_ai_state_search/
│   ├── __init__.py              # Public exports
│   ├── models.py                # Fact, Intent, Hint, SearchConfig, worker output schemas
│   ├── errors.py                # BlackboardConflictError, SearchNotFoundError, etc.
│   ├── stores/
│   │   ├── __init__.py
│   │   ├── base.py              # BlackboardStore Protocol
│   │   ├── memory.py            # InMemoryBlackboardStore
│   │   └── sqlite.py            # SqliteBlackboardStore (aiosqlite, WAL mode)
│   ├── policy.py                # FrontierPolicy Protocol + DefaultFrontierPolicy
│   ├── snapshot.py              # Inline Markdown vs. workspace file-backed DAG projection
│   ├── workers.py               # Bootstrap, Reason, Explore runners + conclude fallback
│   ├── dispatcher.py            # Single-writer asyncio OODA loop + concurrency pool
│   ├── registry.py              # SearchRegistry (single-run & multi-turn lifecycle)
│   ├── parts.py                 # SearchMilestonePart (DataCapabilityPart[str])
│   ├── capability.py            # StateSpaceSearch(AbstractCapability[Any])
│   └── pax_plugin.py            # Optional Pax plugin (/graph, /hint, /search-stop, status bar)
└── tests/
    ├── conftest.py
    ├── test_stores.py           # InMemory + SQLite CRUD & optimistic-locking conflict tests
    ├── test_policy.py           # Ranking, pruning, inline vs. file-backed projection tests
    ├── test_workers.py          # Bootstrap, Reason, Explore, and conclude fallback tests
    ├── test_dispatcher.py       # End-to-end OODA loop with TestModel
    └── test_capability.py       # Agent integration, SearchRegistry, wake-up enqueueing
```

---

## 3. Core Domain Model (`models.py`)

The blackboard is a persistent **Directed Acyclic Graph (DAG)** growing from `origin` toward `goal`.

```python
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field

class Fact(BaseModel):
    id: str                                # e.g. "F1", "F2"
    statement: str                         # Concise verified finding
    evidence: str                          # Command output, file:line, or observation backing it
    confidence: Literal['confirmed', 'ruled_out', 'tentative'] = 'confirmed'
    source_intent_id: str | None = None    # DAG edge: Intent that produced this Fact (None = bootstrap/origin)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class Intent(BaseModel):
    id: str                                # e.g. "I1", "I2"
    goal: str                              # Concrete, testable hypothesis or investigation target
    source_fact_ids: list[str] = Field(default_factory=lambda: ['origin'])  # DAG edges to motivating Facts
    priority: int = Field(default=50, ge=0, le=100)
    status: Literal['open', 'claimed', 'done', 'dropped'] = 'open'
    drop_reason: str | None = None         # Populated when status == 'dropped' to prevent re-proposing dead ends
    claimed_by: str | None = None          # Worker ID while in progress
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class Hint(BaseModel):
    id: str                                # e.g. "H1", "H2"
    text: str                              # Steering guidance injected by user, parent agent, or judge
    author: Literal['user', 'parent_agent', 'judge'] = 'user'
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class SearchMetadata(BaseModel):
    search_id: str
    goal: str
    constraints: list[str] = Field(default_factory=list)
    status: Literal['running', 'completed', 'stopped', 'failed', 'stalled'] = 'running'
    final_answer: str | None = None
    step_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class BlackboardSnapshot(BaseModel):
    metadata: SearchMetadata
    revision: int
    facts: list[Fact] = Field(default_factory=list)
    intents: list[Intent] = Field(default_factory=list)
    hints: list[Hint] = Field(default_factory=list)
```

### Structured Worker Output Schemas
Separate the three worker phases into distinct Pydantic `output_type` models:

* **`BootstrapResult`**: `solved: bool`, `final_answer: str | None`, `facts: list[FactInput]`, `summary: str`.
* **`ReasonDecision`**: `outcome: Literal['continue', 'goal_reached', 'unsolvable']`, `final_answer: str | None`, `drop_intents: list[DropIntent]` (`intent_id`, `reason`), `new_intents: list[IntentInput]` (capped by `max_intents_per_reason`), `rationale: str`.
* **`ExploreResult`**: `facts: list[FactInput]`, `summary: str` (Explore workers produce **Facts only**, never Intents).

*(Use `*Input` schemas without `id`/`created_at` for LLM outputs so `BlackboardStore.commit()` assigns deterministic sequential IDs like `F1`, `I3`, `H1` and timestamps atomically.)*

---

## 4. Storage & Policy Abstractions

### 4.1 `BlackboardStore` Protocol (`stores/base.py`)
All mutations must use optimistic concurrency control (`expected_revision`). If `expected_revision` does not match the current revision, raise `BlackboardConflictError`.

```python
class BlackboardStore(Protocol):
    async def create_search(
        self,
        search_id: str,
        goal: str,
        constraints: list[str],
        initial_facts: list[FactInput] = ...,
        initial_intents: list[IntentInput] = ...,
    ) -> BlackboardSnapshot: ...

    async def get_snapshot(self, search_id: str) -> BlackboardSnapshot: ...

    async def list_searches(self) -> list[SearchMetadata]: ...

    async def commit(
        self,
        search_id: str,
        *,
        expected_revision: int,
        new_facts: list[FactInput] = ...,
        new_intents: list[IntentInput] = ...,
        updated_intents: list[Intent] = ...,
        new_hints: list[HintInput] = ...,
        status: Literal['running', 'completed', 'stopped', 'failed', 'stalled'] | None = None,
        final_answer: str | None = None,
        increment_step: bool = False,
    ) -> BlackboardSnapshot: ...
```

* **`InMemoryBlackboardStore`:** Protected by an `asyncio.Lock` per `search_id`, returns deep copies on read to prevent accidental mutation.
* **`SqliteBlackboardStore`:** Uses `aiosqlite` in WAL mode. Stores `searches` (with `revision` integer column), `facts`, `intents`, and `hints` in normalized tables inside atomic transactions (`UPDATE searches SET revision = revision + 1 WHERE search_id = ? AND revision = ?`). Supports pausing and resuming searches across process restarts.

### 4.2 `FrontierPolicy` & Snapshot Projection (`policy.py`, `snapshot.py`)

```python
class FrontierPolicy(Protocol):
    def select_intents(self, snapshot: BlackboardSnapshot, limit: int) -> list[Intent]: ...
    def should_run_reason(
        self, snapshot: BlackboardSnapshot, *, last_reason_revision: int, max_concurrency: int
    ) -> bool: ...
    def is_stalled(self, snapshot: BlackboardSnapshot, consecutive_empty_rounds: int) -> bool: ...
```

* **`DefaultFrontierPolicy` rules:**
  * `select_intents`: Returns up to `limit` intents with `status == 'open'`, sorted by `priority` descending, then `created_at` ascending (FIFO tie-break).
  * `should_run_reason`: Returns `True` when `status == 'running'` and either (a) no `open` **and** no `claimed` intents remain (pool is idle), or (b) new `Fact`s or `Hint`s have arrived since `last_reason_revision` and `open + claimed` intents are below `max_concurrency`.
  * `is_stalled`: Returns `True` if there are no `open` or `claimed` intents after a `Reason` pass, or if `consecutive_empty_rounds` (consecutive completed `Explore` rounds producing zero new facts) reaches a configurable threshold (default `3`).
* **Snapshot Projection (`snapshot.py`):**
  * **Small graphs** (fewer than `inline_node_threshold`, default `40` total nodes): Render a concise Markdown view inline in the worker prompt—confirmed `Fact`s, active `Hint`s, open/claimed `Intent`s, and a compact one-line list of `dropped` intents with their `drop_reason`s.
  * **Large graphs** (at or above `inline_node_threshold`):
    * For tool-using `Explore` workers: write the full structured JSON/Markdown blackboard to a scratch/temp path accessible to the worker (avoiding dirtying the git working tree) and pass a compact summary + file path in the prompt so workers can `grep`/`read` older history.
    * For tool-free `Reason`: render a compact inline summary (all `Fact` statements without verbose `evidence`, active `Hint`s, open/claimed `Intent`s, and one-line `dropped` reasons) so `Reason` retains full graph visibility without tools.

---

## 5. Execution Engine (`workers.py`, `dispatcher.py`)

### 5.1 Three-Phase Loop (Cairn Pattern)
The `Dispatcher` runs as a single `asyncio.Task` per `search_id` and is the **sole writer** of facts/intents/status. Both `inject_hint` and the `Dispatcher` commit through a small optimistic-lock retry helper on `BlackboardConflictError` (since `BlackboardStore.commit()` assigns sequential IDs atomically, concurrent hint writes never collide with Dispatcher commits).

1. **Phase 1 — `Bootstrap` (Optional, enabled by default):**
   * Runs one worker against the `goal` + `constraints` before branching.
   * If `BootstrapResult.solved` is `True`, commit `facts`, set `status = 'completed'`, set `final_answer`, emit completion milestone, and exit immediately.
   * Otherwise, commit any discovered `facts` (with `source_intent_id=None`) and proceed to the main loop.
   * *Skip `Bootstrap`* if `skip_bootstrap=True` or if the caller explicitly seeded `initial_intents`.
2. **Phase 2 — `Reason` (Pure Graph Synthesis, No Tools):**
   * Runs a tool-free `Agent` (`toolsets=[]`, `capabilities=[]` except `Caching` and shared `SpendLimits`) with `output_type=ReasonDecision`.
   * Evaluates the current DAG snapshot + all `Hint`s.
   * Can mark the search `completed` (`outcome='goal_reached'`), mark it `stalled` (`outcome='unsolvable'`), drop invalidated `Intent`s with a `drop_reason`, and propose up to `max_intents_per_reason` (default `2`) new `Intent`s citing `source_fact_ids`.
   * Dispatcher enforces the `max_intents_per_reason` cap and filters out any invalid/unknown `source_fact_ids` or `drop_intents` IDs before committing.
3. **Phase 3 — `Explore` (Concurrent Tool-Using Workers):**
   * Dispatcher claims up to `max_concurrency - active_workers` open `Intent`s via `Policy.select_intents`, marks them `status='claimed'` in the store, and spawns concurrent `asyncio.Task`s.
   * Each worker gets a **fresh context window** (stateless OODA) containing only the projected snapshot and its single assigned `Intent`.
   * When a worker finishes, the dispatcher commits its `ExploreResult.facts` (linked via `source_intent_id`), marks the intent `done`, and triggers the next loop tick.

### 5.2 The `conclude` Fallback Phase
Every `Bootstrap` and `Explore` run has two budgets:
* Main execution budget: `explore_timeout_s` (default `300.0`) and `worker_request_limit` (default `25`).
* Conclude fallback budget: `conclude_timeout_s` (default `60.0`).

If a worker raises `asyncio.TimeoutError` or `UsageLimitExceeded`:
1. Capture the partial `message_history` accumulated so far (using `agent.iter(...)` so partial history is preserved on timeout/cancellation) and sanitize any dangling `ToolCallPart`s lacking a matching `ToolReturnPart` so the recovery call is valid across all model providers.
2. Run a single recovery call with **no tools** (`toolsets=[]`), `output_type=ExploreResult` (or `BootstrapResult`), and prompt: *"Your execution budget or timeout has been reached. Do not run further actions. Extract and return only confirmed facts with concrete evidence from the work completed so far."*
3. Commit whatever facts are recovered and mark the intent `done` (or `dropped` with `drop_reason="timeout_no_findings"` if empty).

### 5.3 Worker Composition & Workspace Isolation
* **Worker model:** Defaults to the parent agent's model; overridable separately for `worker_model` (Explore/Bootstrap) and `reason_model` (Reason).
* **Lean worker capabilities:** Never copy the parent's full capability list (avoids recursion with `StateSpaceSearch` and prompt bloat from `Planning`/`RepoContext`/`SubAgents`).
  * Default `worker_capabilities`: `[FileSystem(), Shell(), ToolOutputLimits(), Caching(), RepairToolArguments()]` (using the exact Harness capability classes available).
  * Automatically attach any shared `SpendLimits` (same `SpendStore`) and `Guardrails` configured on `StateSpaceSearch`.
* **Workspace handling:**
  * If `workspace_factory: Callable[[str], AbstractCapability[Any]] | None` is provided, invoke it per worker (`workspace_factory(worker_id)`) and tear it down cleanly on worker completion/error (supports isolated git worktrees, `DockerContainer`, `E2BSandbox`, etc.).
  * Otherwise, share the parent run's `ctx.workspace` (intended for read-only/investigative searches).

### 5.4 Milestone Events & Cancellation
Emit a `SearchMilestonePart(DataCapabilityPart[str])` into the parent agent via `ctx.enqueue(part, priority='when_idle')` on:
* `completed` (includes `final_answer` and top supporting Fact IDs)
* `stalled` or `failed` (includes reason and current frontier summary)
* `progress_checkpoint` (e.g., every N completed intents or when spend crosses 50% of budget)

Cancellation must propagate cleanly via `asyncio.CancelledError` / a shared `asyncio.Event`, allowing active workers to exit cleanly and persisting `status='stopped'` in the store.

---

## 6. Capability & Registry API (`registry.py`, `capability.py`)

### 6.1 `SearchRegistry` (Mirroring Harness `Timers`)
Manages running `Dispatcher` tasks across single-run and multi-turn hosts:
* Supports `async with registry.opened():` for multi-turn hosts (like Pax) so background searches survive between user turns.
* When `StateSpaceSearch.registry` is `None`, the capability creates a run-scoped `SearchRegistry` with `keep_run_alive=True` so a single `agent.run()` waits for active searches to emit completion milestones before terminating.
* Exposes `get_status_summary()` for UI widgets/status bars without hitting the LLM.

### 6.2 `StateSpaceSearch` Capability
Must be a `@dataclass` subclassing `AbstractCapability[Any]` with `_: KW_ONLY` and `id: str | None = 'state_space_search'`.

**Configuration Fields:**
| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `store` | `BlackboardStore` | `InMemoryBlackboardStore()` | Persistence backend |
| `policy` | `FrontierPolicy` | `DefaultFrontierPolicy()` | Scheduling & stall detection |
| `registry` | `SearchRegistry \| None` | `None` | Shared multi-turn task manager |
| `keep_run_alive` | `bool \| None` | `None` | Auto-derived from `registry is None` |
| `worker_model` | `Model \| str \| None` | `None` | Model for Bootstrap/Explore workers |
| `reason_model` | `Model \| str \| None` | `None` | Model for tool-free Reason step |
| `worker_capabilities` | `Sequence[AbstractCapability[Any]] \| None` | `None` | Overrides default lean worker stack |
| `workspace_factory` | `Callable[[str], AbstractCapability[Any]] \| None` | `None` | Per-worker isolated workspace |
| `spend_limits` | `AbstractCapability[Any] \| None` | `None` | Shared `SpendLimits` instance |
| `guardrails` | `Sequence[AbstractCapability[Any]]` | `()` | Guardrails inherited by workers |
| `max_concurrency` | `int` | `3` | Max parallel Explore workers |
| `max_steps` | `int` | `30` | Hard cap on dispatcher cycles |
| `max_intents_per_reason` | `int` | `2` | Branching cap per Reason pass |
| `explore_timeout_s` | `float` | `300.0` | Main Explore/Bootstrap timeout |
| `conclude_timeout_s` | `float` | `60.0` | Fallback extraction timeout |
| `worker_request_limit` | `int` | `25` | `UsageLimits.request_limit` per worker |
| `skip_bootstrap` | `bool` | `False` | Bypass direct-solve attempt |

**Parent Agent Instructions (`get_instructions`):**
Instruct the parent agent to invoke `start_search` **only** for high-branching, unknown-topology investigations—never for routine code edits or known-path tasks—and to rely on milestone wake-ups rather than busy-polling `inspect_search`.

**Parent Agent Tools (`get_toolset`):**
1. `start_search(ctx, goal: str, constraints: list[str] | None = None, initial_facts: list[str] | None = None, initial_intents: list[str] | None = None, skip_bootstrap: bool | None = None) -> str` — Creates the search in `BlackboardStore`, starts the `Dispatcher` in `SearchRegistry`, returns `search_id` + status.
2. `inspect_search(ctx, search_id: str, include_dropped: bool = False) -> str` — Returns a compact Markdown report of status, step count, confirmed facts, open/claimed intents, active hints, and (optionally) dropped intents.
3. `inject_hint(ctx, search_id: str, hint: str) -> str` — Commits a `Hint(author='parent_agent')` with optimistic-lock retry; workers see it on the next cycle.
4. `stop_search(ctx, search_id: str) -> str` — Cancels the dispatcher task cleanly, persists `status='stopped'`, and returns the final snapshot summary.

---

## 7. Optional Pax Plugin (`pax_plugin.py`)

Isolated behind `try/except ImportError` or the `[pax]` extra. Wraps `StateSpaceSearch` with a session-scoped `SearchRegistry(keep_run_alive=False)` and registers:

* `/graph [search_id]` — Renders the current Fact–Intent–Hint DAG directly in the TUI without consuming an LLM turn.
* `/hint <text> [search_id]` — Writes a `Hint(author='user')` directly to the `BlackboardStore` (defaults to the most recent active search if `search_id` is omitted).
* `/search-stop [search_id]` — Cancels the active search cleanly.
* **Status-bar segment:** Compact live indicator (e.g., `Search: 7F / 2 active / 1 dropped`) pulled from `SearchRegistry.get_status_summary()`.

---

## 8. Phased Implementation Plan & Acceptance Criteria

Implement and verify in order. Do not advance to the next phase until the current phase's checks and tests pass (`just check`).

### Phase 1: Scaffold, Models & Stores
* Set up `.python-version` (`3.15`), `pyproject.toml` (`uv`, `uv_build`, PEP 735 `[dependency-groups]`, and `[tool.ruff]` / `[tool.ty]` / `[tool.pytest.ini_options]` config), `justfile`, `.gitignore`, package layout, `models.py`, `errors.py`, `stores/base.py`, `stores/memory.py`, `stores/sqlite.py`.
* Install latest compatible versions of core dependencies, optional extras, and dev dependency groups via `uv`.
* **Acceptance Criteria:**
  * Both `InMemoryBlackboardStore` and `SqliteBlackboardStore` pass a shared contract test suite covering create, snapshot, multi-field commit, and `BlackboardConflictError` on stale `expected_revision`.
  * `SqliteBlackboardStore` persists and reloads full DAG state across separate store instances pointing at the same file.

### Phase 2: Policy, Snapshot Projection & Workers
* Implement `policy.py`, `snapshot.py`, and `workers.py` (`run_bootstrap`, `run_reason`, `run_explore`, plus the `conclude` fallback).
* **Acceptance Criteria (using `TestModel` / `FunctionModel`):**
  * `DefaultFrontierPolicy` ranks by priority + FIFO and detects stall states accurately.
  * Snapshot projection switches from inline Markdown to writing a file-backed snapshot for `Explore` workers (while keeping a compact inline projection for tool-free `Reason`) when node count reaches threshold.
  * Simulated timeout / `UsageLimitExceeded` during `Explore` triggers the tool-free `conclude` fallback and preserves partial facts.

### Phase 3: Dispatcher & SearchRegistry
* Implement `dispatcher.py` and `registry.py`.
* **Acceptance Criteria (deterministic tests with mocked/function models):**
  * Bootstrap-solved path completes in 1 step without invoking `Reason` or `Explore`.
  * Multi-step path executes `Reason` -> parallel `Explore` (respecting `max_concurrency`) -> `Reason` (`outcome='goal_reached'`) with valid DAG provenance (`source_fact_ids`, `source_intent_id`).
  * `Reason` proposing more than `max_intents_per_reason` is deterministically truncated.
  * Concurrent `inject_hint` during active worker commits succeeds via optimistic-lock retry without losing writes.
  * Cancellation cleanly halts workers and marks the search `stopped`.

### Phase 4: `StateSpaceSearch` Capability & End-to-End Integration
* Implement `parts.py` and `capability.py`.
* **Acceptance Criteria:**
  * An `Agent` with `LocalWorkspace(tmp_path)` and `StateSpaceSearch(...)` can call `start_search`, receive a `SearchMilestonePart` wake-up upon completion, and inspect/steer via `inspect_search`, `inject_hint`, and `stop_search`.
  * `workspace_factory` is called once per worker and cleaned up even when a worker raises an exception.
  * Single-run mode (`registry=None`) keeps the run alive until search completion; multi-turn mode (`registry=shared`) returns control immediately.

### Phase 5: Optional Pax Plugin & Documentation
* Implement `pax_plugin.py` (guarding imports cleanly so core tests pass without Pax installed) and write `README.md` with standalone `Agent` and Pax usage examples.
* **Acceptance Criteria:**
  * Importing `pydantic_ai_state_search` succeeds when `pydantic-ai-pax` is not installed.
  * Plugin commands (`/graph`, `/hint`, `/search-stop`) have unit tests against `InMemoryBlackboardStore` and `SearchRegistry`.

---

## 9. Verification Commands

Run via `justfile` (default `just check` runs formatting check, linting, type checking, and tests):

```bash
just check
```

Underlying commands:

```bash
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest -v
```