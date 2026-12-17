# Model Selection Guidelines (`pydantic-ai-state-search`)

State-space search uses more total tokens than a linear agent loop, with most of that volume concentrated in parallel `Explore` workers. Rather than targeting fixed model tiers, choose models **relative to your Parent Agent's baseline model**—concentrating reasoning strength where leverage is highest and stepping down where scope is narrow.

## Role-by-Role Matrix (Relative to Parent Model)

| Role | Token Share | Relative Capability | Why |
| :--- | :--- | :--- | :--- |
| **Parent Agent** (e.g. Pax `Coder`) | Low–Med | **Baseline (1×)** | Decides *when* to trigger search, steers with hints, and synthesizes the final answer/fix. |
| **`Reason`** (DAG synthesis) | Very Low | **Equal or stronger (≥ Parent)** | Tool-free and compact. A weaker model here proposes poor intents, misses contradictions, and poisons the frontier. |
| **`Bootstrap`** (Direct solve) | Low | **Same as Parent (≈ Parent)** | Short-circuits straightforward tasks. If noticeably weaker than the parent, it fails unnecessarily and triggers extra branching. |
| **`Explore` (`standard`)** | **High (70–85%)** | **Faster / lighter (≤ Parent)** | Narrow, single-`Intent` scope with a fresh context window. Primary place to control latency and cost. |
| **`Explore` (`hard`)** *(escalation)* | Med | **Same as Parent (≈ Parent)** | For subtle debugging, ambiguous states, or retried intents where a lighter model stalls. |
| **`conclude` / Extraction** | Low | **Lightest reliable structured-output model (≪ Parent)** | Tool-free structured extraction from an already-captured `message_history`. |

## Rules of Thumb

* **Never downgrade `Reason` below your Parent model.** It runs infrequently without tools, so keeping it at your strongest available reasoning model barely affects total cost while dramatically improving convergence and pruning.
* **Guard against false `confirmed` Facts.** In a blackboard DAG, a model that hallucinates a fact is worse than a slower model because subsequent `Reason` passes will branch off bad evidence. Step down `worker_model` only as far as it remains reliable with tool outputs.
* **Use lighter or local models where scope is bounded.** Lighter models work well for `conclude` extraction, snapshot summarization, and narrowly scoped read-only `Explore` tasks (log grepping, config checks), while heavier reasoning stays in `Reason` and the Parent agent.
* **Match scaffolding to model capability.** Lighter `Explore` models perform much better with structured file and search tools (`FileSystem`, targeted grep/read) than with open-ended shell-only loops.
* **Default to inheriting the Parent model first.** If you omit `worker_model` and `reason_model`, `StateSpaceSearch` inherits the parent agent's model for every role—a clean starting point before tuning cost/speed splits.

## Example Configuration

By default, omitting `reason_model`, `worker_model`, and `conclude_model` inherits the parent agent's model for every phase. When tuning for cost and speed:

```python
StateSpaceSearch(
    # Keep Reason at or above your parent model (low token volume, high leverage)
    reason_model='anthropic:claude-opus-4-6',
    # Step down Explore workers for parallel throughput and lower cost
    worker_model='anthropic:claude-sonnet-4-6',
    # Optional lightweight/local model for tool-free conclude extraction on timeout
    conclude_model='ollama:gemma4:12b-it-qat',
    max_concurrency=3,
)
```

> **Future extension:** Per-intent difficulty routing (e.g., `Intent.difficulty = 'standard' | 'hard'` with a dedicated `strong_worker_model`) can be layered cleanly onto `WorkerRuntimeConfig` and `SearchDispatcher` without changing the blackboard store or capability interface.
