# ATHENA Agent Reference

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Reference |
| Target Audience | Contributors, integrators, operators |
| Last Updated | 2026-12-14 |
| Status | Current |

---

## Table of Contents

- [ATHENA Agent Reference](#athena-agent-reference)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. The Agent in One View](#2-the-agent-in-one-view)
  - [3. Controller](#3-controller)
    - [3.1 Construction and Dependencies](#31-construction-and-dependencies)
    - [3.2 AgentConfig](#32-agentconfig)
    - [3.3 AgentResult](#33-agentresult)
    - [3.4 The run() Flow](#34-the-run-flow)
    - [3.5 Input Coherence Check](#35-input-coherence-check)
  - [4. The Loop: Think, Act, Observe, Reflect](#4-the-loop-think-act-observe-reflect)
    - [4.1 One Iteration Expanded](#41-one-iteration-expanded)
    - [4.2 ThinkPhase](#42-thinkphase)
    - [4.3 ActPhase](#43-actphase)
    - [4.4 ObservePhase](#44-observephase)
    - [4.5 ReflectPhase](#45-reflectphase)
    - [4.6 LoopState](#46-loopstate)
    - [4.7 Termination Rules](#47-termination-rules)
  - [5. Planner](#5-planner)
    - [5.1 AgentPlanner](#51-agentplanner)
    - [5.2 GoalDecomposer](#52-goaldecomposer)
    - [5.3 Goal Templates](#53-goal-templates)
    - [5.4 BudgetAllocator](#54-budgetallocator)
  - [6. Token Budget and Cost](#6-token-budget-and-cost)
    - [6.1 Category Budgets](#61-category-budgets)
    - [6.2 TokenBudget](#62-tokenbudget)
    - [6.3 CostTracker](#63-costtracker)
    - [6.4 TokenLedger](#64-tokenledger)
    - [6.5 Circuit Breaker](#65-circuit-breaker)
  - [7. Reflection Systems](#7-reflection-systems)
    - [7.1 ReflectPhase (live path)](#71-reflectphase-live-path)
    - [7.2 ReflectionEngine (unused on the live path)](#72-reflectionengine-unused-on-the-live-path)
    - [7.3 OutputEvaluator](#73-outputevaluator)
    - [7.4 ReflectionDecider](#74-reflectiondecider)
  - [8. Memory Tiers](#8-memory-tiers)
    - [8.1 Short-Term Memory](#81-short-term-memory)
    - [8.2 Long-Term Memory (SQLite)](#82-long-term-memory-sqlite)
    - [8.3 Episodic Memory (JSONL)](#83-episodic-memory-jsonl)
    - [8.4 Memory Retrieval](#84-memory-retrieval)
    - [8.5 Tool-level memory file (JSON)](#85-tool-level-memory-file-json)
  - [9. Tool Registry and Executor](#9-tool-registry-and-executor)
    - [9.1 ToolRegistry](#91-toolregistry)
    - [9.2 ToolExecutor](#92-toolexecutor)
    - [9.3 Tool Categories and Token Costs](#93-tool-categories-and-token-costs)
    - [9.4 Search Tools](#94-search-tools)
    - [9.5 Read Tools](#95-read-tools)
    - [9.6 Analysis Tools](#96-analysis-tools)
    - [9.7 Generation Tools](#97-generation-tools)
    - [9.8 Memory Tools](#98-memory-tools)
  - [10. Agent State and Persistence](#10-agent-state-and-persistence)
    - [10.1 AgentRun Table](#101-agentrun-table)
    - [10.2 Mirror Row into runs](#102-mirror-row-into-runs)
    - [10.3 File Artifacts](#103-file-artifacts)
  - [11. Related Documents](#11-related-documents)

---

## 1. Purpose and Scope

This document describes the autonomous agent layer: the controller that plans a research run, the Think–Act–Observe–Reflect loop that executes one plan step per iteration, the planner that decomposes a goal into steps, the token budget and cost tracking that bounds the run, the memory tiers that carry context within and across runs, and the tool registry and executor that dispatch actions.

The agent layer sits above the pipeline. It invokes pipeline stages as registered tools rather than calling the pipeline directly. The pipeline and the agent communicate through the tool contract (`ToolResult` in and out) and through the event bus (`agent.*` events).

This document does not cover the internals of any individual tool's implementation (for example, how `search_academic` calls the search orchestrator). Those are documented in the modules that implement them: [docs/pipeline.md](pipeline.md), [docs/ranking.md](ranking.md), [docs/sources.md](sources.md). This document does not cover the retrieval layer used by the agent's optional RAG indexing step — that is [docs/retrieval.md](retrieval.md).

---

## 2. The Agent in One View

The agent has five layers of responsibility:

1. **Controller** (`AutonomousAgent`) — owns the whole run. Creates dependencies, checks input coherence, calls the planner, runs the loop, summarizes, enhances the path, optionally indexes into the vector store, persists, and returns the result.
2. **Loop** (`AgenticLoop`) — the iteration engine. Calls Think, Act, Observe, Reflect in sequence for each iteration until a termination condition is reached.
3. **Planner** — decomposes the goal into subtasks and allocates a budget to each. Uses templates by default, an LLM for harder goals.
4. **Token and cost tracking** — enforces the budget through a per-category ledger, a cost tracker that hooks into the LLM provider manager, and a circuit breaker.
5. **Tools and memory** — the action surface. Every pipeline stage the agent can invoke is a registered tool with a declared token cost. Memory persists task context across iterations, across runs, and across sessions.

```mermaid
flowchart TD
    In[AgentInputSchema] --> Ctrl[AutonomousAgent.run]
    Ctrl --> Coh{Input coherent?}
    Coh -- no --> Ref[Refusal result]
    Coh -- yes --> Plan[Planner.plan]
    Plan --> Loop[AgenticLoop.run]
    Loop --> Iterate{Iteration loop}
    Iterate --> Think[ThinkPhase]
    Think --> Act[ActPhase]
    Act --> Exec[ToolExecutor]
    Exec --> Reg[ToolRegistry]
    Reg --> Tool[Tool function]
    Tool --> Observe[ObservePhase]
    Observe --> Reflect[ReflectPhase]
    Reflect --> Iterate
    Iterate -- terminal --> Post[Post-loop]
    Post --> Summ[Summarize + Path]
    Summ --> Enh[Path Enhance]
    Enh --> RAG{RAG enabled?}
    RAG -- yes --> Index[Vector store index]
    RAG -- no --> Persist
    Index --> Persist[Save JSON MD HTML + agent_runs]
    Persist --> Out[AgentResult]
```

**The agent does not run a different pipeline.** It calls the same pipeline stages, through the tool contract, with the same source fetching, ranking, and path building logic. The difference is that the agent decides *which* stages to call, *in what order*, and *how many times*, guided by the plan and the reflect decisions.

---

## 3. Controller

**Where it runs.** `AutonomousAgent` in `agent/controller.py`. The single entry point is `run(request)`.

### 3.1 Construction and Dependencies

`AutonomousAgent.__init__` accepts a `config: AgentConfig | None`. When omitted, `load_agent_config` reads `configs/agent_config.yaml`. The constructor creates:

| Dependency | Class | Location |
| :--- | :--- | :--- |
| Config | `AgentConfig` | loaded from YAML |
| LLM manager | `LLMProviderManager` | shared instance |
| Event bus | `EventBus` | fresh per agent |
| Tool registry | `ToolRegistry` | fresh |
| Tool executor | `ToolExecutor` | wraps the registry |
| Short-term memory | `ShortTermMemory` | fresh |
| Long-term memory | `LongTermMemory` | SQLite at `data/agent_memory.db` |
| Episodic memory | `EpisodicMemory` | JSONL at `logs/agent_episodes.jsonl` |
| Memory retrieval | `MemoryRetrieval` | wraps all three |
| Planner | `AgentPlanner` | fresh |
| Reflection engine | `ReflectionEngine` | fresh (not used on the live path, see section 7.2) |
| Cost tracker | `CostTracker` | hooks into LLM manager |
| Storage | `SQLiteStore` | `data/research_agent.db` |

**Shared resources.** The LLM provider manager is shared across the process. Every call the agent makes through its tools goes through the same manager instance, and the cost tracker receives token hooks for every call. This is how agent-level token accounting sees tool-level LLM usage.

### 3.2 AgentConfig

The agent's configuration is a Pydantic model with these fields. Every field is read from `configs/agent_config.yaml` when the file exists, otherwise from `Settings` environment variables.

| Field | Type | Default | Config source |
| :--- | :--- | ----: | :--- |
| `mode` | `str` | `balanced` | `agent_config.yaml` (unused on the live path, see [docs/configuration.md](configuration.md) section 9.8) |
| `max_iterations` | `int` | 15 | `AGENT_MAX_ITERATIONS` |
| `max_retries_per_step` | `int` | 2 | `AGENT_MAX_RETRIES_PER_STEP` |
| `max_actions_per_step` | `int` | 4 | `AGENT_MAX_ACTIONS_PER_STEP` |
| `fast_model` | `str` | `qwen/qwen3.8-27b` | `AGENT_FAST_MODEL` |
| `strong_model` | `str` | `gemma-4-31B-it` | `AGENT_STRONG_MODEL` |
| `judge_model` | `str` | `ministral-14b-2512` | `AGENT_JUDGE_MODEL` |
| `memory_enabled` | `bool` | `true` | `AGENT_MEMORY_ENABLED` |
| `reflection_enabled` | `bool` | `true` | `AGENT_REFLECTION_ENABLED` |
| `token_budget` | `int` | 40000 | `AGENT_TOKEN_BUDGET` |
| `quality_threshold` | `float` | 0.7 | `AGENT_QUALITY_THRESHOLD` |
| `enable_rag` | `bool` | `true` | `AGENT_ENABLE_RAG` |

**Loading order.** `load_agent_config` reads `agent_config.yaml` if it exists. Missing keys fall through to `Settings` values from `.env`. Keys absent from both fall to the constants defined in `core/constants.py`.

### 3.3 AgentResult

`AgentResult` is the return value of `run`. It is a Pydantic model.

| Field | Type | Notes |
| :--- | :--- | :--- |
| `agent_id` | `str` | UUID generated at construction |
| `status` | `str` | `success`, `partial`, or `failed` |
| `goal` | `str` | The request goal |
| `final_output` | `Any` | The synthesized output (learning path or findings) |
| `learning_path` | `LearningPath \| None` | Built path or `None` |
| `ranked_sources` | `list[RankedSource]` | Final ranked list |
| `summaries` | `list[Any]` | Per-source summaries |
| `total_iterations` | `int` | Loop iterations consumed |
| `total_tokens_used` | `int` | Tokens spent per the cost tracker |
| `total_budget` | `int` | Budget granted |
| `tokens_remaining` | `int` | Budget remaining |
| `actions_taken` | `list[AgentAction]` | Per-action log |
| `reflections` | `list[ReflectionResult]` | Per-iteration reflection results |
| `errors` | `list[str]` | Errors recorded across the run |
| `warnings` | `list[str]` | Warnings recorded |
| `started_at` | `datetime` | Run start |
| `finished_at` | `datetime` | Run finish |
| `latency_ms` | `float` | End-to-end duration in milliseconds |
| `saved_files` | `dict[str, str]` | Map of artifact type to file path |

**Success property.** `AgentResult.success` is `True` when `status` is `success` or `partial`. It is `False` only for `failed`.

### 3.4 The run() Flow

`AutonomousAgent.run(request: AgentInputSchema)` executes the following sequence. Each step is guarded — a failure in one does not abort the run, but is recorded on the state.

1. **Input coherence check.** `_check_input_coherence(request)` verifies that the goal has a coherent subject or technical terms. An incoherent query is refused immediately with `_refuse_incoherent_query` — the run terminates with `status = failed`, `errors = ["incoherent_query"]`, and a template answer.
2. **Resolve mode.** `_resolve_mode(mode)` returns the CLI mode or the default (`balanced`).
3. **Resolve max results.** `_resolve_max_results(requested, mode)` picks the result cap by mode.
4. **Build request.** The input is coerced into an `AgentInputSchema` with the resolved mode.
5. **Register tools.** `_register_all_tools` registers all search, read, analysis, generation, and memory tools with the registry. Each registration carries a category, a description, a token cost, and a reference to the tool function.
6. **Create loop state.** `LoopState` is constructed with the goal, level, and topic. The state carries the plan, actions, findings, and reflections through the loop.
7. **Create plan.** `_create_plan` invokes the planner. On failure, a fallback plan with a single "search" step is created. The plan is attached to the state.
8. **Recall memory.** `_recall_memory(goal, topic)` fetches relevant context from the memory retrieval layer. When memory is enabled, this context is prepended to the short-term memory's initial state.
9. **Run the loop.** `AgenticLoop.run(state, budget)` executes Think–Act–Observe–Reflect iterations until a termination condition is reached. Returns a `LoopOutput` with the final state.
10. **Summarize and build path.** `_summarize_and_build_path(sources, query)` calls `SourceSummarizer` and `LearningPathBuilder` on the final ranked sources. Returns summaries and a `LearningPath`.
11. **Enhance path.** `_enhance_path(path, ranked_sources, query)` runs `PathEnhancer` when the mode is not fast. Failed enhancement is logged, and the original path is kept.
12. **RAG indexing.** When `config.enable_rag` is true and ranked sources exist, `_index_rag` embeds and indexes the sources into the vector store. Counts are recorded on the result.
13. **Save outputs.** `_save_outputs(result)` writes JSON, Markdown, and HTML files. `_save_agent_run(result)` writes the SQLite rows.
14. **Determine status.** `_determine_status` sets `success`, `partial`, or `failed` based on: sources present, ranked sources present, learning path present, and errors present.
15. **Build result.** `_build_result` constructs the `AgentResult` from all accumulated fields.
16. **Return.**

**Per-step error handling.** Each step that can fail wraps the failure in a try/except. A failure is recorded as an error or warning on the state (or the result), and the run continues with whatever data is available. The controller does not abort on the first failure; the only deliberate abort is the input coherence refusal.

### 3.5 Input Coherence Check

`_check_input_coherence(request)` returns `(coherent, reason)`. It calls `_tokenize(goal)` from `search/query_tokens.py` after filtering stopwords and generic terms.

| Condition | Coherent |
| :--- | :---: |
| Goal is empty | No |
| Goal has no meaningful tokens after stopword filter | No |
| Goal has at least one meaningful token | Yes |
| Goal parses as a valid learning query per `QueryIntelligence.analyze` | Yes |

When the check fails, `_refuse_incoherent_query` returns an `AgentResult` with `status = failed`, `errors = ["no_coherent_subject_or_technical_terms"]`, and `final_output = "The goal is not specific enough. Provide a topic with a concrete subject or domain."`.

**Purpose.** The coherence check rejects empty or filler goals ("do it", "learn stuff") that would produce a plan with no substance. It is not a validation of whether the topic is correct — only whether the goal names something searchable.

---

## 4. The Loop: Think, Act, Observe, Reflect

**Where it runs.** `AgenticLoop` in `agent/loop/engine.py`. Called once per agent run from `AutonomousAgent.run`.

### 4.1 One Iteration Expanded

One iteration of the loop:

1. **Check termination.** `_is_terminal(state, budget)` returns true when:
   - `state.status` is `completed`, `failed`, or `budget_exhausted`
   - `state.iteration_count >= state.max_iterations`
   - `state.tokens_remaining <= 0`
   - The circuit breaker is triggered
   - `state.is_plan_complete` is true and the final step has been processed

2. **Check plan.** If no plan exists, `_ensure_plan` creates one via `_fallback_plan` (a single "search" step). This only happens when the planner failed at the controller level.

3. **Think.** `ThinkPhase.think(state, plan_step, findings, ...)` selects the next tool and its parameters. The result is a `ThinkResult` with `action_type`, `tool_name`, `parameters`, `reasoning`.

4. **Act.** `ActPhase.act(think_result, executor, state)` dispatches the tool through the executor under a timeout (`DEFAULT_ACT_TIMEOUT = 120.0`). Returns an `ActResult` with `tool_call`, `output`, `success`, `error`, `latency_ms`.

5. **Observe.** `ObservePhase.observe(state, act_result)` parses the tool output and updates the state. Findings are added, ranked sources are set, learning path is set, summaries are updated. Returns an `ObserveResult` with the observed content, new findings count, and sufficiency flag.

6. **Reflect.** `ReflectPhase.reflect(state, act_result, observe_result, plan_step)` decides whether the step was successful and what to do next. Returns a `ReflectResult` with `should_retry`, `should_advance`, `should_complete`, `quality_score`, `reasoning`.

7. **Advance or retry.** When `should_advance` is true, `_advance_state` increments the step index. When `should_retry` is true and the retry budget for this step is not exhausted, the same step runs again. When `should_complete` is true, the state is marked `COMPLETED`.

8. **Budget check.** `_is_budget_low` evaluates `state.budget_percent_used` against `AGENT_WRAP_UP_THRESHOLD_PERCENT` (85) and `AGENT_CRITICAL_THRESHOLD_PERCENT` (95). At 85%, a warning is emitted. At 95%, the state is moved into wrap-up mode; only the final synthesis step runs.

9. **Emit event.** `_maybe_emit_step_completed` publishes `agent.step_completed` when a step finishes.

10. **Increment iteration.** `state.increment_iteration()` records the iteration count.

### 4.2 ThinkPhase

**Where it runs.** `ThinkPhase.think` in `agent/loop/think.py`. Called once per iteration before the action is dispatched.

**Input.** The current loop state, the current plan step, and any context from the short-term memory.

**Output.** A `ThinkResult`.

**Determinism.** The Think phase is **deterministic**. It does not call the LLM. It selects a tool based on the current plan step's `action_type` and the current state's findings and ranked sources.

**Selection rules.**

| Plan step action | Selected tool |
| :--- | :--- |
| `search` with no findings yet | One of the `search_*` tools, chosen by intent |
| `search` with findings present | A different `search_*` tool for diversity, or the same one if plan step allows |
| `analyze` | `rank_sources` (if ranked sources absent) or `classify_difficulty` |
| `read` | `read_url` or `read_paper_abstract` based on source availability |
| `generate` | `generate_learning_path` or `summarize_source` |
| `memory_store` | `save_to_memory` |
| `memory_recall` | `recall_memory` or `search_memory` |
| `reflect` | Returns `no_op` with reasoning "reflection step completed by ReflectPhase" |
| `synthesize` | `generate_report` |
| `no_op` | Returns `no_op` |

**Search tool selection.** `select_search_tool(intent, state)` picks from the eight `search_*` tools:

| Intent | Primary tool |
| :--- | :--- |
| `learn` | `search_explanation` |
| `research` | `search_academic` |
| `implement` | `search_code_models` or `search_github` |
| `compare` | `search_academic` |
| `troubleshoot` | `search_github` |
| `explore` | `search_books` or `search_courses` |
| Unknown | `search_academic` |

The `_sanitize_tool_choice` step verifies that the selected tool is viable given the current state — for example, `rank_sources` is not viable when there are no findings to rank. When a tool is not viable, a fallback tool is selected (often `no_op`, meaning the step cannot proceed).

**Heuristic parameters.** `_build_heuristic_parameters` builds the parameter dict for the selected tool:

| Tool | Parameters |
| :--- | :--- |
| `search_academic`, `search_books`, etc. | `query` (extracted from goal), optional `platforms`, `source_types` |
| `rank_sources` | `sources_data` (from findings) |
| `classify_difficulty` | `sources_data` |
| `read_url` | `url` (first source URL) |
| `read_paper_abstract` | `title`, `abstract`, `url` |
| `generate_learning_path` | `sources_data` |
| `summarize_source` | `title`, `abstract` |
| `save_to_memory` | `key`, `content`, `category` |
| `recall_memory`, `search_memory` | `key` or `query` |
| `no_op` | `{}` |

### 4.3 ActPhase

**Where it runs.** `ActPhase.act` in `agent/loop/act.py`. Called after Think.

**Input.** The `ThinkResult` (tool name and parameters) and the executor.

**Output.** An `ActResult`.

**Timeout.** `DEFAULT_ACT_TIMEOUT = 120.0` seconds. The executor wraps the tool call in this timeout. A timeout produces an `ActResult` with `success = False` and `error = "tool_timeout"`.

**Parameter preparation.** `_prepare_parameters(params, state, tool_name)` fills in defaults for parameters the Think phase did not supply:

| Parameter | Default |
| :--- | :--- |
| `query` | Goal or topic from state |
| `max_results` | Mode-specific (`top_n`) |
| `sources_data` | Findings or ranked sources serialized |

**Source data coercion.** `_coerce_sources_data(value)` converts a mixed list of dicts, `Source` models, or `RankedSource` models into a uniform list of dicts. This is what the analysis tools expect. `_sources_from_findings(state)` and `_sources_from_ranked(state)` build the source list from the state when the parameter is not supplied.

**Skipped results.** When the Think result's `action_type` is `no_op`, `_skipped_result` produces an `ActResult` with `skipped = True`, `success = False`, `error = None`. The loop treats this as a soft advance — the reflect phase sees the skip and moves on.

**Tool call record.** Each act produces an `AgentAction` record with `action_id`, `step_index`, `action_type`, `description`, `tool_call` (the `ToolCall`), `reasoning`, and `tokens_used`. The action is added to `state.actions_taken`.

### 4.4 ObservePhase

**Where it runs.** `ObservePhase.observe` in `agent/loop/observe.py`. Called after Act.

**Input.** The current state and the `ActResult`.

**Output.** An `ObserveResult`.

**Per-action-type handlers.** The observe phase dispatches by the tool that was called.

| Tool | Handler | What it observes |
| :--- | :--- | :--- |
| `search_*` | `_observe_search_results` | Sources from `data.sources`, added to `state.findings` |
| `rank_sources` | `_observe_ranking_results` | Ranked list from `data.rankings`, stored in `state.ranked_sources` |
| `generate_learning_path` | `_observe_learning_path` | Learning path from `data.learning_path` |
| `summarize_source` | `_observe_summary` | Summary text added to findings |
| `compare_sources`, `classify_difficulty`, `check_relevance` | Respective handlers | Per-source metadata updates |
| `read_url`, `read_paper_abstract` | `_observe_read_result` | Extracted content added to findings |
| Everything else | `_observe_generic` | Raw data as text |

**Finding cap.** `state.add_finding(source)` respects `max_findings`. When the findings list is full, new sources are dropped. The default max is `AGENT_DEFAULT_MAX_FINDINGS` (60 by default, from `config.py`).

**Source coercion.** `_dict_to_source(item)` converts an observation dict to a `Source` model. When a field cannot be parsed (e.g., `platform` is not a valid `SourcePlatform` value), the source is dropped. `_parse_platform`, `_parse_source_type`, `_parse_difficulty`, `_parse_published_at`, `_parse_authors`, `_parse_metadata`, `_parse_int`, `_parse_float`, `_parse_bool` handle field-level coercion.

**Sufficiency flag.** `ObserveResult.is_sufficient` is true when the observed content reaches a minimum threshold. For search: at least `DEFAULT_MIN_FINDINGS_FOR_SUFFICIENCY = 3` findings. For ranking: at least 3 ranked sources. For read: at least one summary updated. For learning path: a path was generated.

**Max content length.** `DEFAULT_MAX_OBSERVE_CONTENT_LENGTH = 3000`. Any string content kept in the observe result is truncated to this length to keep the state size bounded.

### 4.5 ReflectPhase

**Where it runs.** `ReflectPhase.reflect` in `agent/loop/reflect.py`. Called after Observe.

**Input.** The state, the `ActResult`, the `ObserveResult`, and the current plan step.

**Output.** A `ReflectResult`.

**This is the live reflection path.** Section 7.2 describes a separate `ReflectionEngine` that is constructed by the controller but not invoked on the loop path.

**ReflectResult fields.**

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `should_retry` | `bool` | Retry the same step |
| `should_advance` | `bool` | Advance to the next step |
| `should_complete` | `bool` | Mark the plan complete |
| `quality_score` | `float` | 0.0 to 1.0 |
| `reasoning` | `str` | Human-readable explanation |

**Decision rules.** The reflect phase dispatches by action type and applies per-type sufficiency rules.

| Action | Sufficient when | Insufficient response |
| :--- | :--- | :--- |
| `search` | At least 3 findings | Retry if action failed with retryable error; else advance with lower quality |
| `analyze` (rank) | At least 3 ranked sources | Advance, quality 0.5 |
| `generate` | Learning path generated | Advance |
| `read` | A summary was updated | Retry if action failed |
| `memory_store`, `memory_recall` | Action succeeded | Advance |
| `no_op` | Always | Advance |
| Any other | Action succeeded | Advance |

**Quality score.** Per-action quality:

- Successful action with sufficient output: 0.8
- Successful action with insufficient output: 0.5
- Failed action: 0.3 to 0.4 depending on error type

**Non-retryable errors.** `_is_non_retryable_error(error)` checks for error markers: `"no api key"`, `"invalid key"`, `"unauthorized"`, `"forbidden"`, `"not found"`, `"does not exist"`. A non-retryable error triggers `_soft_advance` with quality 0.4 — the step is not retried.

**Soft advance.** When the action succeeded but produced insufficient output, `_soft_advance` returns `should_advance = True`, `quality_score = 0.5`, `reasoning = reason`. The loop advances without retrying.

**Retry budget.** The loop enforces `max_retries_per_step` (default 2). When the reflect phase returns `should_retry = True` and the current step has already been retried `max_retries_per_step` times, the loop advances anyway with `quality_score` lowered to 0.4.

### 4.6 LoopState

**Where it runs.** `LoopState` in `agent/loop/state.py`. Created by the controller and threaded through the loop.

**Fields.**

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `goal` | `str` | required | User goal |
| `topic` | `str` | `""` | Topic extracted from goal |
| `level` | `str` | `"mixed"` | Target level |
| `plan` | `AgentPlan \| None` | `None` | Active plan |
| `current_step_index` | `int` | `0` | Index of the current plan step |
| `actions_taken` | `list[AgentAction]` | `[]` | Ordered action log |
| `findings` | `list[Source]` | `[]` | Accumulated sources |
| `ranked_sources` | `list[RankedSource]` | `[]` | Ranked sources from ranking tool |
| `learning_path` | `LearningPath \| None` | `None` | Learning path from path builder |
| `reflections` | `list[ReflectionResult]` | `[]` | Per-iteration reflections |
| `short_term_memory` | `dict[str, Any]` | `{}` | Scratch space |
| `total_tokens_used` | `int` | `0` | Consumed budget |
| `total_budget` | `int` | `0` | Granted budget |
| `tokens_remaining` | `int` | `0` | Remaining budget |
| `iteration_count` | `int` | `0` | Iterations completed |
| `max_iterations` | `int` | `15` | Iteration cap |
| `status` | `AgentStatus` | `IDLE` | Current status |
| `errors` | `list[str]` | `[]` | Error strings |
| `warnings` | `list[str]` | `[]` | Warning strings |
| `max_findings` | `int` | `60` | Finding cap |
| `max_actions_per_step` | `int` | `4` | Actions per step |
| `actions_in_current_step` | `int` | `0` | Count for the current step |
| `started_at` | `datetime \| None` | `None` | Run start |
| `finished_at` | `datetime \| None` | `None` | Run finish |

**Properties.**

| Property | Returns |
| :--- | :--- |
| `token_budget` | Alias for `total_budget`; setter updates `total_budget` |
| `current_step` | The `PlanStep` at `current_step_index` or `None` |
| `total_steps` | `len(plan.steps)` or 0 |
| `is_plan_complete` | True when every `PlanStep.completed` is True |
| `budget_percent_used` | `(total_tokens_used / total_budget) × 100` |
| `is_budget_critical` | `budget_percent_used >= 90.0` |
| `is_budget_warning` | `budget_percent_used >= 75.0` |

**Methods.**

| Method | Effect |
| :--- | :--- |
| `mark_running()` | Sets status `RUNNING` |
| `mark_completed()` | Sets status `COMPLETED`, sets `finished_at` |
| `mark_failed(error)` | Sets status `FAILED`, adds error, sets `finished_at` |
| `mark_budget_exhausted()` | Sets status `BUDGET_EXHAUSTED`, sets `finished_at` |
| `add_error(str)` / `add_warning(str)` | Appends to errors or warnings |
| `add_finding(source)` | Adds a source when under the finding cap |
| `add_action(action)` | Appends to `actions_taken` |
| `advance_step()` | Increments `current_step_index`; returns False when at end |
| `consume_tokens(tokens)` | Decrements `tokens_remaining`; updates `total_tokens_used` |
| `increment_iteration()` | Increments `iteration_count` |

**LoopOutput.** Returned by `AgenticLoop.run`. It is a Pydantic model that wraps the final `LoopState` fields in a flat shape: `status`, `goal`, `plan`, `actions_taken`, `findings`, `ranked_sources`, `learning_path`, `reflections`, `total_tokens_used`, `total_budget`, `tokens_remaining`, `iteration_count`, `errors`, `warnings`, `started_at`, `finished_at`, `latency_ms`. Its `success` property returns `True` when status is `success` or `partial`.

### 4.7 Termination Rules

The loop terminates on any of the following. The check runs at the top of each iteration.

| Condition | Effect |
| :--- | :--- |
| `state.status` is `completed`, `failed`, or `budget_exhausted` | Stop |
| `state.iteration_count >= state.max_iterations` | Stop, mark `completed` with partial output |
| `state.tokens_remaining <= 0` | Stop, mark `budget_exhausted` |
| `state.is_plan_complete` is true | Stop, mark `completed` |
| Circuit breaker triggered (`should_stop()`) | Stop, mark `budget_exhausted` |
| Wrap-up mode active (`should_stop_exploring()`) | Stop after the final synthesis step |

**Early-exit threshold.** `_early_exit_threshold(mode_config)` returns the mode's `top_n` (10 for fast, 15 for balanced, 20 for deep). When the finding count exceeds this threshold and the plan is complete, the loop exits early without running the remaining synthesis steps. This gives the controller a fast path when enough material has accumulated.

**Marking on termination.** The loop's `_build_output` sets the final status:

- `COMPLETED` when the plan finished with at least one action.
- `BUDGET_EXHAUSTED` when the budget ran out.
- `FAILED` when the plan could not start or no action ever succeeded.

---

## 5. Planner

**Where it runs.** `AgentPlanner` in `agent/planner/planner.py`. Called by the controller before the loop.

### 5.1 AgentPlanner

**Entry points.**

| Method | Purpose |
| :--- | :--- |
| `plan(request)` | Build a fresh plan from an `AgentInputSchema` |
| `plan_from_input(request)` | Alias for `plan` |
| `replan(state, feedback)` | Build a replacement plan from the current state and reflection feedback |

**Flow.**

1. **Detect goal type.** `PlanTemplates.detect_goal_type(goal, intent)` returns a `GoalType` (`LEARN`, `RESEARCH`, `IMPLEMENT`, `COMPARE`, `TROUBLESHOOT`, `EXPLORE`).
2. **Decompose.** `GoalDecomposer.decompose(goal, goal_type)` returns a `DecompositionResult` — a list of `SubTask` entries, each with `action_type`, `description`, `priority`, `estimated_tokens`.
3. **Allocate budget.** `BudgetAllocator.allocate(subtasks, total_budget)` returns a `BudgetAllocation` mapping each subtask to a token budget.
4. **Build the plan.** `_build_plan(subtasks, allocation)` converts each `SubTask` into a `PlanStep` with `step_index`, `description`, `action_type`, `estimated_tokens`, `priority`, and `status = IDLE`.
5. **Attach to state.** The plan is attached to `LoopState.plan`.

**PlannerConfig.**

| Field | Default | Meaning |
| :--- | :--- | :--- |
| `max_steps` | 8 | Maximum steps in a plan |
| `min_steps` | 1 | Minimum steps |
| `default_budget` | 40000 | Budget when no explicit budget is supplied |
| `use_llm` | true | Allow LLM-based decomposition |

**Fallback.** When the planner fails entirely (decomposer returns empty, allocator fails), `AgentPlanner.plan` returns a fallback plan with one step (`action_type = search`, `description = "Search for relevant sources"`, `estimated_tokens = default_budget`).

### 5.2 GoalDecomposer

**Where it runs.** `GoalDecomposer.decompose` in `agent/planner/decomposer.py`.

**Input.** `goal` (str), `goal_type` (`GoalType`), optional `context`.

**Output.** A `DecompositionResult` with `subtasks: list[SubTask]`, `goal_type`, `strategy` (`"template"` or `"llm"`), `confidence`.

**Template path.** `_template_decompose` reads the template for `goal_type` from `PlanTemplates` and converts each `TemplateStep` into a `SubTask`. Each template step becomes one subtask. This path always succeeds, has zero latency, and is the default.

**LLM path.** `_llm_decompose` calls a fast-tier model with a decomposition prompt. The prompt asks for a JSON list of subtasks with `action_type`, `description`, `priority`, `estimated_tokens`. The response is parsed with `parse_json_object_response`. On parse failure or LLM failure, the template path runs.

**SubTask schema.**

| Field | Type | Default |
| :--- | :--- | :--- |
| `action_type` | `AgentActionType` | required |
| `description` | `str` | required |
| `priority` | `int` | derived from index (first = 1) |
| `estimated_tokens` | `int` | from template or LLM |
| `depends_on` | `list[int]` | `[]` |

**Parse helpers.** `_parse_action_type(value)` coerces a string into an `AgentActionType` enum, defaulting to `no_op`. `_parse_priority`, `_parse_estimated_tokens`, `_parse_confidence` clamp their inputs.

### 5.3 Goal Templates

**Where it lives.** `PlanTemplates` in `agent/planner/templates.py`.

**Goal types.** Six `GoalType` enum values: `LEARN`, `RESEARCH`, `IMPLEMENT`, `COMPARE`, `TROUBLESHOOT`, `EXPLORE`.

**Template shapes.** Each template is a `PlanTemplate` with a name, a description, and a list of `TemplateStep`. Each `TemplateStep` has `action_type`, `description`, `estimated_tokens`.

**Shipped templates.**

| GoalType | Steps |
| :--- | :--- |
| `LEARN` | search_explanation → search_academic → rank → generate_learning_path → summarize |
| `RESEARCH` | search_academic → search_academic (variant) → rank → summarize → generate_report |
| `IMPLEMENT` | search_code_models → search_github → search_academic → rank → generate_learning_path |
| `COMPARE` | search_academic → search_academic (variant) → rank → compare_sources → summarize |
| `TROUBLESHOOT` | search_github → search_academic → read_url → summarize |
| `EXPLORE` | search_books → search_courses → search_explanation → rank → generate_learning_path |

**Goal type detection.** `detect_goal_type(goal, intent)` first checks an explicit intent from `QueryIntelligence` when available. Otherwise it scans the goal text for markers:

| Marker | GoalType |
| :--- | :--- |
| `implement`, `build`, `create`, `code`, `develop` | `IMPLEMENT` |
| `compare`, `versus`, `vs`, `difference`, `better` | `COMPARE` |
| `fix`, `error`, `debug`, `issue`, `problem` | `TROUBLESHOOT` |
| `research`, `paper`, `survey`, `state of the art` | `RESEARCH` |
| `learn`, `study`, `understand`, `tutorial`, `basics` | `LEARN` |
| Everything else | `EXPLORE` |

**Custom templates.** `get_template(goal_type)` returns the shipped template. `get_all_templates()` returns the full map. `get_template_steps(goal_type)` returns the list of `TemplateStep` entries.

### 5.4 BudgetAllocator

**Where it runs.** `BudgetAllocator.allocate` in `agent/planner/budget_alloc.py`.

**Input.** A `list[SubTask]` and a `total_budget` (int).

**Output.** A `BudgetAllocation` with `task_budgets: list[TaskBudget]`, `total_allocated`, `reserved_tokens`.

**Allocation algorithm.** `_compute_weights` weights each subtask by:
- `priority` (higher priority gets more budget)
- `estimated_tokens` (larger estimates pull more budget)
- `action_type` (some actions get a priority boost)

The total budget is distributed proportionally to the weights. Each `TaskBudget` records `subtask_index`, `action_type`, `allocated_tokens`, `spent_tokens`.

**Reserved budget.** A fraction of the total budget is reserved for final synthesis (the `generate_report` or `summarize_source` step). `reserved_tokens` is not available to intermediate steps.

**Rebalancing.** `rebalance(allocation, spent_actual, remaining_budget)` redistributes unused budget from completed steps to pending steps. Called by the controller when a step completes under budget.

**Minimum per task.** `_min_task_budget` (default 500 tokens) is enforced — no task gets less than this, even if its weight would suggest otherwise.

---

## 6. Token Budget and Cost

**Where it lives.** `agent/token/`. Three files: `budget.py`, `cost_tracker.py`, `ledger.py`. Together they bound the run, track spending, and stop the run when the budget is nearly exhausted.

### 6.1 Category Budgets

Category budgets are defined in `configs/token_budgets.yaml` under `categories`. Each category has a maximum, a priority, and a model tier.

| Category | Max tokens | Priority | Tier |
| :--- | ----: | ----: | :--- |
| `planning` | 5000 | 1 | fast |
| `query_expansion` | 3000 | 2 | fast |
| `search` | 3000 | 3 | fast |
| `reading` | 15000 | 4 | fast |
| `ranking` | 8000 | 5 | strong |
| `summarization` | 6000 | 6 | fast |
| `learning_path` | 6000 | 7 | strong |
| `path_enhancement` | 4000 | 8 | strong |
| `reflection` | 3000 | 9 | fast |
| `judge` | 5000 | 10 | strong |

The mode overrides the total budget: `fast` = 8000, `balanced` = 15000, `deep` = 40000. Category maxima do not change per mode — they are per-category ceilings within the total.

### 6.2 TokenBudget

**Where it runs.** `TokenBudget` in `agent/token/budget.py`. One instance per agent run, created by the CostTracker.

**Constructor.** `TokenBudget(task_id, total_budget, mode)`. Reads `configs/token_budgets.yaml` once and caches the config.

**Accounting model.** Tracks:

- `_total_budget` — the total granted to the run
- `_spent` — total tokens spent across all categories
- `_category_spent` — per-category spent map
- `_wrap_up_mode` — true once the wrap-up threshold is crossed
- `_synthesize_only` — true once the critical threshold is crossed

**Methods.**

| Method | Returns | Effect |
| :--- | :--- | :--- |
| `deduct(category, tokens, enforce=True)` | `bool` | Deducts tokens from the category and total; returns false if the category would exceed its cap |
| `force_deduct(category, tokens)` | None | Deducts regardless of the category cap (used for wrap-up) |
| `is_within_budget(category, estimated)` | `bool` | Checks whether `estimated` fits in the category's remaining budget |
| `get_remaining(category=None)` | `int` | Remaining tokens in the category (or total if None) |
| `get_usage_percent()` | `float` | `(spent / total_budget) × 100` |
| `get_warning_level()` | `str` | `healthy`, `warning`, or `critical` |
| `should_stop()` | `bool` | True when the circuit breaker is triggered |
| `should_stop_exploring()` | `bool` | True when wrap-up mode is active |
| `activate_wrap_up_mode()` | None | Marks wrap-up mode |
| `to_summary()` | `dict` | Summary dict with spent, budget, per-category breakdown |

**Warning levels.** `get_warning_level` returns `critical` when `usage ≥ critical_threshold_percent` (95%), `warning` when `usage ≥ warning_threshold_percent` (80%), otherwise `healthy`.

**Wrap-up transition.** `_check_wrap_up_transition` moves the budget into wrap-up mode once `spent ≥ total_budget − wrap_up_threshold`. Wrap-up mode disables exploration (`should_stop_exploring() == True`); only the final synthesis step runs.

**Category key resolution.** `_resolve_category_key` normalises a category string or enum into the lowercased key. Unknown categories return `""` and use the total budget.

### 6.3 CostTracker

**Where it runs.** `CostTracker` in `agent/token/cost_tracker.py`. One per run, created by the controller.

**Registration.** `CostTracker` registers itself as a token hook on `LLMProviderManager`. Every LLM call through the manager notifies the tracker with `(provider, model, input_tokens, output_tokens)`. The tracker routes this to `record_usage` with the appropriate category.

**Public API.**

| Method | Purpose |
| :--- | :--- |
| `record_usage(provider, model, input_tokens, output_tokens, category, ...)` | Records token usage against the budget |
| `on_token_usage(provider, model, input_tokens, output_tokens, ...)` | Hook callback from the LLM manager |
| `can_proceed(estimated, category)` | Checks the budget |
| `should_stop()` | Checks the circuit breaker |
| `generate_report()` | Returns a `TokenUsageReport` |
| `save_report(path)` | Writes the report to disk |
| `get_usage_percent()` | Overall percentage used |
| `get_warning_level()` | Warning level |
| `close()` | Flushes the ledger |

**Properties.** `total_tokens_used`, `tokens_used`, `total_spent`, `spent` — all aliases for the same internal count. `total_budget`, `remaining` — derived from `TokenBudget`. `is_circuit_breaker_triggered`, `circuit_breaker_reason` — expose the breaker state.

**Report shape.** `TokenUsageReport` contains:
- `task_id`, `started_at`, `finished_at`, `latency_ms`
- `total_tokens_used`, `total_budget`, `tokens_remaining`
- `per_model`: list of `ModelUsageSummary` with `provider`, `model`, `input_tokens`, `output_tokens`, `calls`
- `per_category`: list of `CategoryUsageSummary` with `category`, `tokens_used`, `calls`
- `circuit_breaker_triggered`, `circuit_breaker_reason`
- `wrap_up_mode`, `synthesize_only`

**Circuit breaker.** `_trigger_circuit_breaker(reason)` sets `_circuit_breaker_triggered = True` and records the reason. Once triggered, `should_stop()` returns true and the loop terminates. The reasons are:
- `total_budget_exhausted` — total budget reached
- `critical_threshold` — used ≥ 95% of budget
- `consecutive_exceedances` — the token budget reported `should_stop()` three iterations in a row

### 6.4 TokenLedger

**Where it runs.** `TokenLedger` in `agent/token/ledger.py`. One per run, created by the CostTracker.

**Purpose.** An append-only log of every token usage event. The ledger is used to reconstruct exactly how the budget was spent, down to the individual call.

**Entry shape.** `TokenLedgerEntry`:

| Field | Type |
| :--- | :--- |
| `entry_id` | `str` (UUID) |
| `task_id` | `str` |
| `timestamp` | `datetime` |
| `provider` | `str` |
| `model` | `str` |
| `category` | `str` |
| `tier` | `str` |
| `input_tokens` | `int` |
| `output_tokens` | `int` |
| `total_tokens` | `int` |
| `cost_weight` | `float` |
| `latency_ms` | `float` |
| `success` | `bool` |
| `error` | `str \| None` |

**Persistence.** The ledger is a JSONL file at `logs/token_ledger_<task_id>.jsonl`. Entries are buffered in memory and flushed every `flush_interval_entries` (10) entries and at `close()`. `max_entries_in_memory` (10000) caps the in-memory buffer.

**Methods.**

| Method | Purpose |
| :--- | :--- |
| `record(entry)` | Appends an entry |
| `record_from_response(response, provider, model, category, ...)` | Builds and records an entry from an `LLMResponseSchema` |
| `flush()` | Writes buffered entries to disk |
| `get_entries(limit)` | Returns buffered entries |
| `get_total_tokens()` | Sum of all entries |
| `get_tokens_by_category()` | Grouped by category |
| `get_tokens_by_model()` | Grouped by model |
| `get_tokens_by_tier()` | Grouped by tier |
| `close()` | Flushes |

**Report generation.** The CostTracker's `generate_report()` reads the ledger to build the per-model and per-category breakdowns.

### 6.5 Circuit Breaker

The circuit breaker is a two-level brake.

**Level 1: warning.** `warning_threshold_percent = 80` (from `configs/token_budgets.yaml`). When usage crosses 80%, a `agent.budget_warning` event is emitted and the state records a warning. The run continues.

**Level 2: critical.** `critical_threshold_percent = 95`. When usage crosses 95%, the budget enters wrap-up mode. `should_stop_exploring()` returns true; only the final synthesis step runs. The loop's `_is_budget_low` checks this and terminates the exploration phase.

**Level 3: consecutive exceedances.** `max_consecutive_exceedances = 3`. When `TokenBudget.deduct` returns false three times in a row, the circuit breaker triggers and `should_stop()` returns true. The loop terminates immediately.

**Breaking out.** No public "untrigger" method exists. Once triggered, the breaker stays triggered for the run. Manual reset requires a new agent run.

---

## 7. Reflection Systems

Two reflection systems exist. One is on the live path, the other is constructed but not called.

### 7.1 ReflectPhase (live path)

`ReflectPhase` in `agent/loop/reflect.py` is the reflection used by the loop. It is deterministic — no LLM call — and makes per-action-type sufficiency judgments. See section 4.5 for the full decision rules.

**Where it fits.** Called after ObservePhase on every iteration. Its output drives the loop's advance / retry / complete decision.

### 7.2 ReflectionEngine (unused on the live path)

`ReflectionEngine` in `agent/reflection/engine.py` is a full-quality reflection system with `OutputEvaluator` (scoring) and `ReflectionDecider` (deciding). It is **constructed by the controller** and **available for direct calls**, but the loop does not invoke it.

**Why it is unused.** The loop uses `ReflectPhase` for speed — the per-action sufficiency check is enough to decide advance / retry / complete. The full `ReflectionEngine` runs an evaluation across relevance, completeness, level-match, source-quality, and path-coherence dimensions. That evaluation is expensive (multiple criteria, LLM calls for some criteria) and would run on every iteration if wired in. The current design uses the lighter per-action check on the hot path and reserves the heavy evaluation for post-loop or explicit use.

**Where it can be called.** Directly from a script or from a future controller path. `ReflectionEngine.reflect(final_output, query, ranked_sources, learning_path, remaining_budget, ...)` returns a `ReflectionOutcome` with `score`, `decision`, `should_retry`, `should_stop`, and `reasoning`.

**Public API.**

| Method | Purpose |
| :--- | :--- |
| `reflect(final_output, ...)` | Evaluates the output and returns an outcome |
| `max_retries` (property) | Configured retry budget |

### 7.3 OutputEvaluator

**Where it runs.** `OutputEvaluator.evaluate` in `agent/reflection/evaluator.py`. Called by `ReflectionEngine.reflect`.

**Output.** A `ReflectionScore` with:

| Field | Range | Meaning |
| :--- | :--- | :--- |
| `relevance` | 0.0 to 1.0 | How well the output addresses the query |
| `completeness` | 0.0 to 1.0 | Source count, path step count, resource count |
| `level_match` | 0.0 to 1.0 | How well source difficulty matches the requested level |
| `source_quality` | 0.0 to 1.0 | Average quality of the ranked sources |
| `path_coherence` | 0.0 to 1.0 | Difficulty ordering along the path |
| `overall_score` | 0.0 to 1.0 | Weighted combination of the above |

**Scoring rules.**

- **Relevance.** Concept-token overlap between the query and each source. `0.8 × avg_match + 0.2 × top_bonus`.
- **Completeness.** `(source_score × 0.4) + (step_score × 0.35) + (resource_score × 0.25)` when a learning path exists; `source_score × 0.6` when there is no path.
- **Level match.** Fraction of sources whose difficulty matches the requested level. Beginner request expects beginner sources; advanced expects advanced. Unknown level returns 0.5.
- **Source quality.** Average quality score of the ranked sources (authority, type, content signals combined).
- **Path coherence.** Fraction of consecutive step pairs where the difficulty order does not decrease.

### 7.4 ReflectionDecider

**Where it runs.** `ReflectionDecider.decide` in `agent/reflection/decider.py`. Called by `ReflectionEngine.reflect`.

**Input.** A `ReflectionScore`, a retry count, and an optional `remaining_budget`.

**Output.** A `DecisionResult` with `decision`, `should_retry`, `should_stop`, `suggestions`.

**Decision enum.** `ReflectionDecision` has values: `ACCEPT`, `RETRY`, `STOP`, `SYNTHESIZE`, `ESCALATE`.

**Decision rules.**

| Condition | Decision |
| :--- | :--- |
| `overall_score >= threshold` (0.7) | `ACCEPT` |
| `remaining_budget` below minimum | `STOP` |
| `retry_count >= max_retries` | `ACCEPT` (with low confidence) |
| `overall_score < threshold` and `retry_count < max_retries` | `RETRY` |
| Weakest criterion is `relevance` | `ESCALATE` (more searching) |
| Weakest criterion is `completeness` | `SYNTHESIZE` |

**Suggestions.** `_generate_suggestions` returns a list of actionable suggestions based on the weakest criterion. For example, low relevance → "search with alternate terms", low completeness → "add more sources to the path".

**Budget check.** `_check_budget(remaining_budget)` returns true when `remaining_budget >= min_budget_for_retry` (default 5000). Below that, the decider returns `STOP`.

**Threshold.** `_clamp_threshold(value)` keeps the threshold in `[0.0, 1.0]`. The default threshold is `quality_threshold` from `AgentConfig` (0.7).

---

## 8. Memory Tiers

The agent has four memory tiers plus a tool-level JSON file. Each serves a different purpose and persists to a different location.

### 8.1 Short-Term Memory

**Where it lives.** `ShortTermMemory` in `agent/memory/short_term.py`. In-process. Cleared at the end of each agent run.

**What it holds.** A `TaskContext` object with:
- `goal`, `level`, `topic` — set at initialization
- `sub_tasks` — list of subtask descriptions
- `current_sub_task_index` — position in the subtask list
- `findings` — accumulated source summaries
- `intermediate` — scratch dict
- `scratchpad` — separate scratch dict
- `action_history` — ordered action records
- `token_usage` — per-category token counts
- `errors`, `warnings` — lists

**Methods.**

| Method | Purpose |
| :--- | :--- |
| `initialize(goal, level, topic)` | Sets the context; returns it |
| `get_context()` | Returns the current `TaskContext` |
| `get_goal()`, `get_level()`, `get_topic()` | Convenience getters |
| `set_sub_tasks(list)` | Sets the subtask list |
| `get_sub_tasks()` | Returns the list |
| `get_current_sub_task()` | Returns the current subtask or `""` |
| `advance_sub_task()` | Advances the index; returns False at end |
| `add_finding(finding)` | Appends to findings |
| `get_findings()` | Returns the list |
| `set_intermediate(key, value)` | Sets a scratch key |
| `get_intermediate(key, default)` | Gets a scratch key |
| `set_scratchpad(key, value)`, `get_scratchpad(key, default)` | Separate scratchpad |
| `record_action(action)` | Appends an action to history |
| `get_action_history()` | Returns the list |
| `add_token_usage(category, tokens)` | Adds tokens to a category |
| `get_total_tokens_used()` | Sum across categories |
| `get_token_usage_by_category()` | Returns the per-category dict |
| `add_error(str)`, `add_warning(str)` | Appends |
| `get_errors()`, `get_warnings()` | Returns lists |
| `to_summary()` | Summary dict |
| `clear()` | Empties everything |

**Thread safety.** A `threading.Lock` guards every read and write.

### 8.2 Long-Term Memory (SQLite)

**Where it lives.** `LongTermMemory` in `agent/memory/long_term.py`. SQLite at `data/agent_memory.db`.

**Four tables.** Each table has its own schema, index set, and read/write API.

**`memory_topics`.** Cross-run topic history.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `id` | INTEGER PK | Auto |
| `topic` | TEXT NOT NULL | |
| `goal` | TEXT | |
| `level` | TEXT | |
| `outcome` | TEXT | `success`, `partial`, `failed` |
| `quality_score` | REAL | |
| `sources_used` | INTEGER | |
| `tokens_used` | INTEGER | |
| `metadata` | TEXT (JSON) | |
| `created_at` | TEXT NOT NULL | |
| `last_accessed_at` | TEXT | |

Indexes: `idx_topics_topic`, `idx_topics_quality`.

Methods: `save_topic(...)` returns the row id; `recall_topics(query, limit, min_quality)` returns a list of matching rows.

**`memory_strategies`.** Aggregated strategy statistics.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `id` | INTEGER PK | |
| `name` | TEXT NOT NULL | |
| `description` | TEXT | |
| `task_type` | TEXT | |
| `success_rate` | REAL | Updated as runs complete |
| `total_uses` | INTEGER | |
| `total_successes` | INTEGER | |
| `avg_quality` | REAL | |
| `avg_tokens` | INTEGER | |
| `config` | TEXT (JSON) | |
| `created_at` | TEXT NOT NULL | |
| `updated_at` | TEXT NOT NULL | |

Indexes: `idx_strategies_name`, `idx_strategies_task`.

Methods: `save_strategy(name, description, task_type, config)`; `record_strategy_result(strategy_id, success, quality_score, tokens_used)` updates the counts and running averages; `get_best_strategy(task_type, limit)` returns the top strategies by success rate and average quality.

**`memory_preferences`.** User preferences.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `id` | INTEGER PK | |
| `key` | TEXT NOT NULL UNIQUE | |
| `value` | TEXT NOT NULL | |
| `category` | TEXT | |
| `created_at` | TEXT NOT NULL | |
| `updated_at` | TEXT NOT NULL | |

Index: `idx_preferences_key`.

Methods: `save_preference(key, value, category)` (upsert); `get_preference(key, default)`; `get_all_preferences(category)`.

**`memory_knowledge`.** Reusable knowledge snippets.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `id` | INTEGER PK | |
| `key` | TEXT NOT NULL | |
| `content` | TEXT NOT NULL | |
| `source` | TEXT | |
| `category` | TEXT | |
| `tags` | TEXT (JSON) | |
| `metadata` | TEXT (JSON) | |
| `access_count` | INTEGER | Incremented on search |
| `created_at` | TEXT NOT NULL | |
| `last_accessed_at` | TEXT | |

Indexes: `idx_knowledge_key`, `idx_knowledge_category`.

Methods: `save_knowledge(key, content, source, category, tags, metadata)`; `search_knowledge(query, category, limit)` returns matching rows and increments `access_count` for each.

**Statistics.** `get_statistics()` returns `{table_name: row_count}` for all four tables.

### 8.3 Episodic Memory (JSONL)

**Where it lives.** `EpisodicMemory` in `agent/memory/episodic.py`. JSONL file at `logs/agent_episodes.jsonl`.

**Episode shape.** `Episode` is a Pydantic model:

| Field | Type |
| :--- | :--- |
| `episode_id` | `str` (UUID) |
| `task` | `str` |
| `task_type` | `str` |
| `goal` | `str` |
| `level` | `str` |
| `status` | `str` |
| `quality_score` | `float` |
| `total_iterations` | `int` |
| `total_tokens_used` | `int` |
| `actions_taken` | `list[dict]` |
| `errors` | `list[str]` |
| `warnings` | `list[str]` |
| `payload` | `dict` |
| `created_at` | `datetime` |
| `finished_at` | `datetime` |
| `latency_ms` | `float` |

**Persistence.** `_persist_episode` appends one JSON line per episode to the JSONL file. `_ensure_loaded` reads the file once on first access and loads up to `MAX_EPISODES_IN_MEMORY = 500` episodes into memory.

**Methods.** `record_episode(episode)`; `get_episodes(limit)` returns the most recent episodes; `get_similar_episodes(query, limit)` scores episodes by keyword overlap and returns the top matches; `get_best_strategy_for_task(task_type, limit)` returns the episodes with the highest quality scores; `get_average_tokens_for_task_type(task_type)`; `get_success_rate(task_type)`; `clear()` empties memory.

**Why JSONL instead of SQLite.** Episodic records are append-only and rarely queried by attribute. JSONL keeps each episode self-contained, easy to inspect, and cheap to write. The SQLite tables in `research_agent.db` are the queryable run summary; the JSONL is the detailed log.

### 8.4 Memory Retrieval

**Where it lives.** `MemoryRetrieval` in `agent/memory/retrieval.py`. Unifies the three tiers behind a search API.

**Constructor.** Accepts `long_term: LongTermMemory`, `episodic: EpisodicMemory`, `short_term: ShortTermMemory`, a `similarity_threshold` (default 0.3), a `max_results` (default 5), and a `context_window` (default 3000).

**Methods.**

| Method | Purpose |
| :--- | :--- |
| `search(query, limit)` | Searches topics, knowledge, and episodes; returns a `RetrievedContext` |
| `retrieve(query, include_short_term)` | Returns a concatenated text blob |
| `retrieve_text(query, ...)` | Alias for `retrieve` |
| `retrieve_context(query, ...)` | Returns the context string, truncated to `context_window × 2` |
| `get_relevant_past_runs(query, limit)` | Past runs whose goal matches the query |
| `build_task_context(goal, topic)` | Returns a dict of memory context for a new task |

**Search algorithm.** `search` calls:
1. `_search_topics(query, limit)` — SQL LIKE on `memory_topics.topic`.
2. `_search_knowledge(query, limit)` — SQL LIKE on `memory_knowledge.key` and `content`.
3. `_search_episodes(query, limit)` — token overlap against episode task and goal fields.

Each returns a list of `MemorySearchResult` with `source_type`, `entry_id`, `key`, `content`, `relevance`, and `metadata`.

**Relevance computation.** `_compute_relevance(query, target)` uses token overlap:
- Both lowercased and split on whitespace
- Jaccard similarity of the token sets
- Combined with a partial-match bonus for shared prefixes

**RetrievedContext.** A Pydantic model with `query`, `results`, `search_method`, `total_results`. When the query is empty, `search` returns `RetrievedContext(query=query, search_method="empty_query")`.

**Empty results.** When all three searches return nothing, `search` returns a context with `search_method="no_matches"`. The controller treats this as "no memory found" and proceeds without context.

### 8.5 Tool-level memory file (JSON)

**Where it lives.** Written by `agent/tools/memory_tools.py`. The file is `data/agent_memory.json`.

**Purpose.** The memory tools (`save_to_memory`, `recall_memory`, `search_memory`, `list_memory`) are what the agent controller calls when it needs to store or retrieve knowledge. The tools write to a JSON file, not to `agent_memory.db` and not to `research_agent.db`.

**File shape.** A JSON array of entry dicts. Each entry is a `MemoryEntry` with `entry_id`, `memory_type`, `key`, `content`, `metadata`, `created_at`.

**Methods.**

| Tool | Function | Behaviour |
| :--- | :--- | :--- |
| `save_to_memory` | Appends a new entry to the file | Returns success with entry id |
| `recall_memory` | Finds entries with matching `key` | Returns the matching entries |
| `search_memory` | Searches key, content, and metadata | Returns matches |
| `list_memory` | Lists entries, optionally filtered by `memory_type` | Returns the list |

**Memory types.** `episodic`, `semantic`, `procedural` — free-form category strings, not enforced by the schema.

**Why a separate file.** The tools run inside the loop and need a fast, append-only store. Writing to `agent_memory.db` requires a connection per call and a schema-aware insert. The JSON file is simpler and faster. `LongTermMemory` is used by the controller's explicit recall path (`_recall_memory`); the tools use the JSON file for the loop's in-flight memory operations.

**Three stores, three purposes.** `agent_memory.db` (SQLite, structured topics and strategies), `agent_memory.json` (loop's tool-level memory), and `research_agent.db` `agent_memory` table (pipeline-level persistence). They are not synchronized.

---

## 9. Tool Registry and Executor

**Where they live.** `agent/tools/`. `ToolRegistry` and `ToolExecutor` are the dispatch mechanism; `search_tools`, `read_tools`, `analysis_tools`, `gen_tools`, `memory_tools` are the concrete tool implementations.

### 9.1 ToolRegistry

**Where it runs.** `ToolRegistry` in `agent/tools/registry.py`. Holds the set of registered tools.

**ToolDefinition.** A Pydantic model with:

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `name` | `str` | Unique tool name |
| `category` | `str` | `search`, `read`, `analysis`, `generate`, `memory` |
| `description` | `str` | Human-readable description |
| `token_cost` | `int` | Estimated tokens this tool spends |
| `timeout_seconds` | `float` | Per-tool timeout |
| `parameters` | `dict[str, Any]` | Inferred parameter schema |

**Registration.** `register(name, category, description, execute_fn, token_cost, timeout_seconds)` creates a `ToolDefinition`, infers the parameter schema from the function signature via `_infer_signature`, and stores both the definition and the executor function in parallel dicts.

**Query methods.**

| Method | Returns |
| :--- | :--- |
| `get(name)` | `ToolDefinition` or `None` |
| `get_executor(name)` | Callable or `None` |
| `list_all()` | All definitions |
| `list_by_category(category)` | Definitions in one category |
| `list_names()` | List of names |
| `has_tool(name)` | Bool |
| `tool_count` | Number of tools |
| `get_parameter_requirements(name)` | Schema dict |
| `validate_parameters(name, parameters)` | `(valid, missing)` |
| `to_summary()` | List of summary dicts for the CLI `tools` command |

**Signature inference.** `_infer_signature(execute_fn)` inspects the function's parameters and builds a schema of `{name: {"type": ..., "required": ...}}`. `_type_name(annotation)` maps Python type annotations to string type names (`string`, `int`, `float`, `bool`, `dict`, `list`, `any`).

**Action-to-category mapping.** `find_tools_for_action(action_type)` maps `AgentActionType` values to categories:
- `search` → `search`
- `read` → `read`
- `analyze` → `analysis`
- `generate`, `synthesize` → `generate`
- `memory_store`, `memory_recall` → `memory`

### 9.2 ToolExecutor

**Where it runs.** `ToolExecutor` in `agent/tools/executor.py`. Dispatches a `ToolCall` to the registered function.

**Constructor.** `ToolExecutor(registry, cost_tracker=None)`. The cost tracker is optional; when present, the executor checks `cost_tracker.can_proceed()` before dispatching.

**Methods.**

| Method | Purpose |
| :--- | :--- |
| `execute(tool_call)` | Dispatches the tool; returns `ToolCall` with result and metadata |
| `execute_by_name(name, parameters)` | Convenience wrapper |
| `has_tool(name)` | Delegates to registry |
| `can_proceed(estimated_tokens)` | Checks budget |
| `get_available_tools_summary()` | Delegates to registry |

**Execute flow.**

1. **Look up.** `registry.get_executor(name)` returns the callable, or `None`.
2. **Missing tool.** If the callable is missing, `ToolCall.success = False`, `error = "tool_not_registered"`. Returns.
3. **Sanitize parameters.** `_sanitize_parameters(parameters)` removes keys not in the inferred schema, fills defaults for missing required parameters, and coerces value types. Invalid parameters produce `error = "invalid_parameters"`.
4. **Timeout.** `asyncio.wait_for(execute_fn(**parameters), timeout=definition.timeout_seconds)`.
5. **Result wrapping.** The result is wrapped in a `ToolResult` with `success`, `data`, `error`, `latency_ms`, `tokens_used`.
6. **Token accounting.** If the cost tracker is present, the executor records the tool's token cost against the appropriate category.
7. **Update tool call.** `ToolCall.result`, `success`, `latency_ms`, `tokens_used`, `error` are set.

**ToolResult.** A Pydantic model with `success`, `data`, `error`, `latency_ms`, `tokens_used`. Returned by every tool function.

### 9.3 Tool Categories and Token Costs

Every tool carries a declared token cost that is charged against the budget when the tool runs. The cost is an estimate, not a measurement — actual tokens are recorded by the CostTracker through the LLM manager hook.

| Category | Tools | Typical cost |
| :--- | :--- | ----: |
| Search | 8 tools | 3000 (agent search budget) |
| Read | 3 tools | 2000 |
| Analysis | 4 tools | 8000 for ranking, 1000 for classify |
| Generate | 4 tools | 6000 for path, 1000 for summary |
| Memory | 4 tools | 100 |

The costs are declared in each tool module as module-level constants:

- `_SEARCH_TOKEN_COST = int(constants.AGENT_SEARCH_BUDGET)` (3000)
- `_READ_TOKEN_COST = 2000`
- `_RANK_TOKEN_COST = 8000`, `_CLASSIFY_TOKEN_COST = 1000`
- `_PATH_TOKEN_COST = 6000`, `_SUMMARY_TOKEN_COST = 1000`
- `_MEMORY_TOKEN_COST = 100`

**Per-tool timeout.** Default timeout per category:
- Search tools: `_SEARCH_TOOL_TIMEOUT = float(constants.SEARCH_TOOL_TIMEOUT)` (40s)
- Read tools: `_READ_TIMEOUT = 45.0`
- Analysis tools: `_ANALYSIS_TIMEOUT = 120.0`
- Generate tools: `_GEN_TIMEOUT = 120.0`
- Memory tools: `_MEMORY_TIMEOUT = 15.0`

### 9.4 Search Tools

**Where they live.** `agent/tools/search_tools.py`. Eight tools that dispatch searches through the search orchestrator or direct clients.

**Common interface.** Every search tool takes `query: str`, `platforms: list[str] | None`, `source_types: list[str] | None`, `max_results: int`, `mode: str` and returns a `ToolResult` with `data = {"sources": [...], "metadata": {...}}`.

**The eight tools.**

| Tool | Default platforms | Source types | Mode |
| :--- | :--- | :--- | :--- |
| `search_academic` | arxiv, openalex, crossref, doaj, pubmed, europe_pmc, core, semantic_scholar | research_paper | orchestrator |
| `search_books` | open_library, internet_archive, wikibooks, openstax | book, documentation | orchestrator |
| `search_courses` | wikiversity, openstax, mit_ocw, libretexts | course | orchestrator |
| `search_code_models` | github, huggingface, zenodo | repository, model, dataset | orchestrator |
| `search_explanation` | wikipedia | documentation | orchestrator |
| `search_web` | web, tavily, exa, serper, serpapi, jina | documentation | orchestrator |
| `search_github` | github | repository | direct client |
| `search_wikipedia` | wikipedia | documentation | direct client |

**Orchestrator vs direct.** The first six tools dispatch through `SearchOrchestrator.search(query, mode=...)` with the platform list and source-type filter. The last two tools call the GitHub and Wikipedia clients directly, bypassing the orchestrator for speed and specificity.

**Mode resolution.** `_resolve_mode(mode)` normalises the mode argument. `_mode_timeout(mode_config)`, `_mode_concurrency(mode_config)`, `_mode_max_variants(mode_config)`, and `_mode_min_sources(mode_config)` read the mode configuration.

**Platform filtering.** `_filter_usable_platforms(names)` checks each platform against `PlatformHealthTracker` and drops platforms marked degraded. `_platform_enabled_in_config(platform)` checks `configs/sources.yaml`. `_domain_direct_platforms(query, tool_name)` adds domain-specific platforms based on the query.

**Source normalisation.** `_normalize_source_dict(raw)` converts the orchestrator's `Source` objects into plain dicts the observe phase can read. `_extract_sources_any(value)` handles different result shapes (list of dicts, list of `Source`, dict with `sources` key). `_dedupe_sources(sources, max_results)` removes duplicates by URL and source_id.

**Direct client fallback.** `_direct_platform_search(query, platform, max_results)` imports the client class, instantiates it, calls `search`, and returns the results. Used by `search_github` and `search_wikipedia` when the orchestrator path is too slow or too broad.

**Registration.** `register_search_tools(registry)` registers all eight tools with the shared schema definition.

### 9.5 Read Tools

**Where they live.** `agent/tools/read_tools.py`. Three tools for fetching and extracting content from a URL or a paper.

| Tool | Purpose | Default timeout |
| :--- | :--- | ----: |
| `read_url` | Fetch a URL and extract its text via the Jina client | 45s |
| `read_paper_abstract` | Fetch an arXiv abstract page for a paper | 45s |
| `extract_source_summary` | Extract a summary from a source using the summarizer | 45s |

**`read_url`.** Uses `clients.jina_client.JinaClient.read_url(url)` when Jina is available. Falls back to an HTTP GET + HTML-to-text conversion when Jina is not available.

**`read_paper_abstract`.** Given a title, URL, or arXiv ID, constructs the arXiv URL and fetches the abstract. Returns a `Source`-shaped dict with title, abstract, URL, and year.

**`extract_source_summary`.** Given a title and abstract, calls `SourceSummarizer.summarize_source` and returns the summary.

**Jina availability check.** `_jina_available()` returns true when `JINA_API_KEY` is set or when `configs/sources.yaml` marks Jina enabled. When false, the Jina path is skipped and the HTTP path is used.

**Text cleanup.** `_clean(value)` normalizes whitespace; `_clip(value, limit)` truncates to a max length.

**Registration.** `register_read_tools(registry)` registers all three tools. When Jina is not available, `read_url` is registered with a note that Jina is not configured.

### 9.6 Analysis Tools

**Where they live.** `agent/tools/analysis_tools.py`. Four tools for scoring, classifying, and comparing sources.

| Tool | Purpose | Token cost |
| :--- | :--- | ----: |
| `rank_sources` | Rank a list of sources via the consensus ranker | 8000 |
| `classify_difficulty` | Assign a difficulty to each source | 1000 |
| `compare_sources` | Compare two or more sources | 1000 |
| `check_relevance` | Check whether a source is relevant to a query | 1000 |

**`rank_sources`.** Reconstructs `Source` objects from `sources_data`, calls `ConsensusRanker.rank(sources, query)`, returns a `ToolResult` with `data = {"ranked_sources": [...]}`. Falls back to `HeuristicScorer.score_sources` when the consensus ranker fails.

**`classify_difficulty`.** Reconstructs sources, calls `DifficultyClassifier.classify_sources`, returns the list with `difficulty` fields populated.

**`compare_sources`.** Computes quality scores for each source via `HeuristicScorer.score_source` and returns a ranked comparison.

**`check_relevance`.** Reconstructs one source from the parameters and calls the relevance scorer. Returns a score in `[0, 1]`.

**Source reconstruction.** `_reconstruct_sources(sources_data)` converts dicts to `Source` objects, parsing `platform`, `source_type`, `difficulty`, `year`, and other fields with defaults for missing values. Sources that fail validation are skipped.

**Timeout.** `_ANALYSIS_TIMEOUT = 120.0` for all four tools.

**Registration.** `register_analysis_tools(registry)` registers the four tools.

### 9.7 Generation Tools

**Where they live.** `agent/tools/gen_tools.py`. Four tools for producing a learning path, enhancing it, summarizing sources, and generating a report.

| Tool | Purpose | Token cost |
| :--- | :--- | ----: |
| `generate_learning_path` | Build a learning path from sources | 6000 |
| `enhance_path` | Add prerequisites, concepts, and projects to a path | 6000 |
| `summarize_source` | Summarize a single source | 1000 |
| `generate_report` | Generate a final synthesis report | 6000 |

**`generate_learning_path`.** Reconstructs `RankedSource` objects from `sources_data`, calls `LearningPathBuilder.build(ranked_sources, query)`, returns the path.

**`enhance_path`.** Takes a `path_data` dict (a serialized `LearningPath`), reconstructs it, calls `PathEnhancer.enhance(path, ranked_sources, query)`, returns the enhanced path.

**`summarize_source`.** Takes a title and abstract, calls `SourceSummarizer.summarize_source`, returns the summary.

**`generate_report`.** Takes a query and the accumulated findings, calls the LLM to produce a final synthesis report. Used as the last step in research-oriented goal templates.

**Source reconstruction.** `_reconstruct_ranked_sources(sources_data)` converts dicts to `RankedSource` objects. Each source has a `rank`, `score`, and `confidence`.

**Timeout.** `_GEN_TIMEOUT = 120.0`.

**Registration.** `register_gen_tools(registry)` registers the four tools.

### 9.8 Memory Tools

**Where they live.** `agent/tools/memory_tools.py`. Four tools for storing and retrieving knowledge in `data/agent_memory.json`.

| Tool | Purpose | Token cost |
| :--- | :--- | ----: |
| `save_to_memory` | Append an entry to the memory file | 100 |
| `recall_memory` | Look up entries by key | 100 |
| `search_memory` | Search entries by query | 100 |
| `list_memory` | List entries by type | 100 |

**Memory file.** `_get_memory_path()` returns `get_data_directory() / "agent_memory.json"`. `_load_memory_store()` reads the JSON array. `_save_memory_store(entries)` writes it back atomically.

**Entry shape.** Each entry is a `MemoryEntry` dict with `entry_id` (UUID), `memory_type`, `key`, `content`, `metadata`, and `created_at`.

**`save_to_memory`.** Appends an entry. Returns `{"entry_id": ..., "saved": True}`.

**`recall_memory`.** Finds entries with an exact or prefix match on `key`. Returns the matching list.

**`search_memory`.** Case-insensitive search across `key`, `content`, and any string value in `metadata`. Returns matches.

**`list_memory`.** Returns entries filtered by `memory_type` when set. Returns the full list otherwise.

**Timeout.** `_MEMORY_TIMEOUT = 15.0`.

**Registration.** `register_memory_tools(registry)` registers the four tools.

---

## 10. Agent State and Persistence

### 10.1 AgentRun Table

When an agent run completes, `SQLiteStore.save_agent_run(result)` writes one row to `agent_runs` in `data/research_agent.db`.

**Columns.** The `agent_runs` table (also documented in [docs/data-model.md](data-model.md) section 4.4):

| Column | Type | Source |
| :--- | :--- | :--- |
| `agent_id` | TEXT PRIMARY KEY | `result.agent_id` |
| `topic` | TEXT | From `result` or the query |
| `goal` | TEXT | `result.goal` |
| `level` | TEXT | From `result` |
| `status` | TEXT | `result.status` |
| `total_iterations` | INTEGER | `result.total_iterations` |
| `total_tokens_used` | INTEGER | `result.total_tokens_used` |
| `total_budget` | INTEGER | `result.total_budget` |
| `tokens_remaining` | INTEGER | `result.tokens_remaining` |
| `total_sources` | INTEGER | `len(result.ranked_sources)` |
| `total_ranked` | INTEGER | Same |
| `total_steps` | INTEGER | `len(result.learning_path.steps)` |
| `latency_ms` | REAL | `result.latency_ms` |
| `created_at` | TEXT | `result.started_at` |
| `finished_at` | TEXT | `result.finished_at` |
| `payload` | TEXT | Full JSON model dump |

**Atomicity.** `save_agent_run` writes to `runs`, `agent_runs`, `sources`, and `learning_steps` inside a single SQLite transaction. A failure rolls back the whole write.

### 10.2 Mirror Row into runs

The same `save_agent_run` call also writes a row to the `runs` table with `request_id = agent_id`. This makes agent runs visible through the same `runs list` and `runs show` commands as pipeline runs. The `runs` row carries the same summary fields: topic, goal, level, status, source count, ranked count, step count, latency, created and finished timestamps.

**Why the mirror.** The `runs` table is the primary index of all runs — pipeline and agent alike. Mirroring keeps the CLI's run listing unified.

**Sources table.** When the agent has ranked sources, `save_agent_run` also writes them into the `sources` table with `request_id = agent_id`. Same for `learning_steps`. Reading the run back via `runs show <agent_id>` retrieves both the summary row and the source and step lists.

### 10.3 File Artifacts

Beyond the SQLite rows, the agent writes three files per run:

| Artifact | Path | Format |
| :--- | :--- | :--- |
| JSON | `output/json/<slug>_<timestamp>.json` | Full `AgentResult` payload |
| Markdown | `output/markdown/<slug>_<timestamp>.md` | Rendered report |
| HTML | `output/reports/<slug>_<timestamp>.html` | Self-contained report |

**File naming.** The slug comes from `_slug(topic)` — lowercased, non-alphanumeric replaced with `_`, capped at 80 characters. The timestamp is UTC.

**Markdown rendering.** `_render_markdown(payload)` tries `MarkdownWriter.render_payload(payload)` first. If the writer fails, the controller's inline fallback produces a minimal report. The payload has `kind = "agent"` so the Markdown writer's `_normalize` uses the agent-specific layout.

**HTML rendering.** `_render_html(payload)` uses `HTMLWriter.render_payload(payload)` with the same `kind = "agent"` marker. The HTML writer's `_render_hero` reads `total_iterations` and `tokens_used` for agent runs and displays them in the meta grid.

**`saved_files`.** `_assign_saved_files` records each artifact's path in the `AgentResult.saved_files` dict. The JSON artifact contains the paths of all three files.

**SQLite persistence.** `_save_agent_run(result)` writes the database rows after the file writes. A database failure does not prevent the files from being written; the failure is recorded as an error on the result.

---

## 11. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/pipeline.md](pipeline.md) | The deterministic pipeline the agent's tools invoke |
| [docs/ranking.md](ranking.md) | Heuristic scoring, gates, consensus, learning path construction |
| [docs/sources.md](sources.md) | Base client contract and every platform client |
| [docs/providers.md](providers.md) | Provider manager, router, ensemble, aggregator, guardrails, parser |
| [docs/retrieval.md](retrieval.md) | Vector store, hybrid retrieval, chat engine, catalog mode |
| [docs/architecture.md](architecture.md) | Eight-layer map, runtime flow, event bus, error isolation |
| [docs/configuration.md](configuration.md) | `agent_config.yaml`, token budgets, model chains, mode system |
| [docs/data-model.md](data-model.md) | `AgentPlan`, `AgentState`, `ToolCall`, `MemoryEntry`, `agent_runs` table |

