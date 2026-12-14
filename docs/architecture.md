
# ATHENA Architecture

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Explanation + Reference |
| Target Audience | Contributors, maintainers, integrators |
| Last Updated | 2026-12-13 |
| Status | Current |

---

## Table of Contents

- [ATHENA Architecture](#athena-architecture)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. System Overview](#2-system-overview)
  - [3. Eight-Layer Map](#3-eight-layer-map)
  - [4. Layer Reference](#4-layer-reference)
    - [4.1 Interface](#41-interface)
    - [4.2 Core](#42-core)
    - [4.3 Ranking](#43-ranking)
    - [4.4 LLM](#44-llm)
    - [4.5 Search](#45-search)
    - [4.6 Clients](#46-clients)
    - [4.7 Storage](#47-storage)
    - [4.8 Utilities](#48-utilities)
  - [5. Module Inventory](#5-module-inventory)
  - [6. Runtime Flow](#6-runtime-flow)
  - [7. PipelineState Lifecycle](#7-pipelinestate-lifecycle)
  - [8. Event Bus Contract](#8-event-bus-contract)
  - [9. Error Isolation Model](#9-error-isolation-model)
  - [10. Fallback Chains](#10-fallback-chains)
  - [11. Deployment Model](#11-deployment-model)
  - [12. Related Documents](#12-related-documents)

---

## 1. Purpose and Scope

ATHENA is a single-machine research system that accepts a natural-language learning goal and produces a fully assembled curriculum with real, ranked sources attached to every step. The system is built as two cooperating layers: a deterministic pipeline that performs the retrieval, scoring, ranking, summarisation, and path-building work, and an autonomous controller that plans, invokes pipeline stages as tools, and reflects on the output before re-planning. This document explains how the codebase is organised, how data moves between components, how the runtime state is managed, how failures are contained, and how the system is deployed. It is the primary architecture reference for the project.

---

## 2. System Overview

The system separates into two layers with distinct responsibilities.

**Deterministic pipeline.** A linear sequence of stages: query understanding, fetching, normalisation, deduplication, validation, heuristic scoring, consensus ranking, summarisation, learning path construction, optional path enhancement, optional vector indexing, and persistence. Every stage is a pure function of its input, has no hidden state, and is independently testable. The pipeline always produces a ranked result, even when every language model provider is offline, because the heuristic scorer runs unconditionally and the consensus ranker falls back to heuristic order.

**Autonomous controller.** A loop that plans an approach, acts by invoking pipeline stages exposed as registered tools, observes the results, reflects on quality, and re-plans when reflection determines the output is insufficient. The controller absorbs the unpredictability of live APIs and model responses; the pipeline beneath it stays predictable.

The two layers communicate only through the pipeline's public entry point (`ResearchPipeline.run`) and the registered tool surface. The controller never reaches into pipeline internals.

---

## 3. Eight-Layer Map

The codebase stacks into eight layers. Each layer depends only on the layer directly beneath it. No layer reaches two levels down. This constraint keeps the dependency graph acyclic and makes each layer independently testable.

```mermaid
flowchart TB
    L1["Layer 1 · Interface<br/>main.py · cli/"]
    L2["Layer 2 · Core<br/>pipeline.py · state.py · events.py · config.py · settings.py"]
    L3["Layer 3 · Ranking<br/>scorer.py · consensus_ranker.py · learning_path_builder.py"]
    L4["Layer 4 · LLM<br/>provider.py · ensemble.py · aggregator.py · router.py"]
    L5["Layer 5 · Search<br/>orchestrator.py · source_fetcher.py · dedupe.py · validator.py"]
    L6["Layer 6 · Clients<br/>base_client.py · 24 platform clients"]
    L7["Layer 7 · Storage<br/>file_manager.py · json_writer.py · markdown_writer.py · html_writer.py · sqlite_store.py"]
    L8["Layer 8 · Utilities<br/>retry.py · rate_limiter.py · cache.py · hashing.py · text.py · logger.py"]

    L1 --> L2
    L2 --> L3
    L3 --> L4
    L4 --> L5
    L5 --> L6
    L6 --> L7
    L7 --> L8

    U["Utilities imported by all layers"]
    L8 -.-> U
```

The rendered SVG companion is at [docs/assets/architecture.svg](assets/architecture.svg).

**Import rules.**

| Layer | May import from | Must not import from |
| :--- | :--- | :--- |
| Interface | Core, Storage, Utils | Ranking, LLM, Search, Clients (directly) |
| Core | Ranking, Storage, Utils | LLM, Search, Clients (directly) |
| Ranking | LLM, Utils | Search, Clients, Storage (directly) |
| LLM | Utils | Search, Clients, Storage, Ranking |
| Search | Clients, Utils | Ranking, LLM, Storage |
| Clients | Utils | Everything above |
| Storage | Utils | Everything above |
| Utilities | Standard library only | Everything in the project |

---

## 4. Layer Reference

### 4.1 Interface

**Purpose.** Accept user input, parse commands and flags, invoke the appropriate runtime path, and render terminal output.

**Modules.** `main.py` bootstraps the process, places the project root on `sys.path`, and calls the Typer application object exposed by `cli`. The `cli/` package contains the command entry points, rendering helpers, theme handling, progress display, streaming output, REPL implementation for interactive chat, and the error presenter.

**Responsibility.** Command routing, argument validation, output formatting, and progress emission through the event bus. No business logic resides here.

**Interaction.** Invokes `ResearchPipeline.run` for search and ask flows, the agent controller for agent flows, and the chat engine for chat flows. Subscribes to pipeline events to update live progress.

---

### 4.2 Core

**Purpose.** Orchestrate the pipeline, own the mutable run state, publish lifecycle events, and load configuration.

**Modules.**

| File | Responsibility |
| :--- | :--- |
| `pipeline.py` | The `ResearchPipeline` class. Runs every stage in order, captures errors, evaluates quality guards, and persists outputs. |
| `state.py` | The `PipelineState` Pydantic model. One instance per run, mutated by every stage. |
| `events.py` | The `EventBus` class and the constant event names. |
| `config.py` | Accessors for settings, directories, provider keys, and model chains. |
| `settings.py` | The `Settings` class built on `pydantic-settings`. Reads `.env`. |
| `constants.py` | Global constants: modes, budgets, thresholds, platform enums, timeouts. |
| `models.py` | Pydantic domain models shared across layers: `Source`, `RankedSource`, `LearningPath`, `AgentState`, and others. |
| `schemas.py` | Pydantic schemas for input and output boundaries: `SearchQuerySchema`, `QueryExpansionResult`, `AgentInputSchema`, `AgentOutputSchema`. |
| `ranking_config.py` | Loads `configs/ranking.yaml`, deep-merges it over built-in defaults, exposes typed accessors. |
| `domain_registry.py` | Loads `configs/domains.yaml` and `configs/sources.yaml`, resolves domain aliases, and returns platform sets per domain. |
| `exceptions.py` | The exception hierarchy rooted at `ResearchAgentError`. |
| `__init__.py` | Re-exports settings, constants, models, and schemas. |

**Responsibility.** Owning the only mutable object in the run (`PipelineState`), sequencing the stage calls, and deciding the final status classification.

---

### 4.3 Ranking

**Purpose.** Convert a validated source list into an ordered list with attached difficulty labels and a structured learning path.

**Modules.**

| File | Responsibility |
| :--- | :--- |
| `scorer.py` | Eight-dimension heuristic scorer. Always runs. |
| `difficulty_classifier.py` | Assigns `beginner`, `intermediate`, or `advanced` using vocabulary complexity, source type, and platform signals. |
| `llm_ranker.py` | A single ranking call to one model. |
| `consensus_ranker.py` | Dispatches ranking calls to multiple models, fingerprints and votes the results, calls a judge on disagreement, and falls back to heuristic order on total failure. |
| `source_summarizer.py` | Per-source summary generation with difficulty and key topics. |
| `learning_path_builder.py` | Groups ranked sources into ordered steps with objectives and estimated time. |
| `path_enhancer.py` | Optional enrichment of the path with prerequisites, key concepts, and project suggestions. Runs on the deep mode. |

**Responsibility.** Producing the final ranked list and the learning path. This is the only layer permitted to call the LLM layer.

---

### 4.4 LLM

**Purpose.** Present a uniform async interface over multiple model providers and reconcile their outputs.

**Modules.**

| File | Responsibility |
| :--- | :--- |
| `provider.py` | Provider manager. Handles authentication, retries, rate limits, timeouts, response parsing, and key rotation. |
| `router.py` | Task-to-model-class routing with fallback chains. |
| `ensemble.py` | Concurrent dispatch of the same prompt to multiple models with error isolation. |
| `aggregator.py` | Majority vote, judge call, and heuristic fallback. |
| `guardrails.py` | Format, content, and integrity checks on model output before consumption. |
| `parser.py` | Extracts structured data from raw model text: strips fences, repairs JSON, validates shape. |
| `prompts.py` | Loads prompt templates from `prompts/` and `llm/prompts/`. |

**Responsibility.** Abstracting provider APIs so that no other layer sees provider-specific request or response structures.

---

### 4.5 Search

**Purpose.** Turn a raw topic string into a clean, validated, deduplicated source list.

**Modules.**

| File | Responsibility |
| :--- | :--- |
| `orchestrator.py` | Sequences the search sub-stages and collects their errors. |
| `query_intelligence.py` | Topic correction, primary-concept extraction, keyword extraction, intent and level detection. |
| `query_expander.py` | Expands a topic into platform-targeted queries. Rule-based or LLM-assisted. |
| `query_profile.py`, `query_tokens.py` | Token-level utilities used by the gates and the scorer. |
| `source_fetcher.py` | Concurrent dispatch of expanded queries to platform clients under a bounded semaphore. |
| `normalizer.py` | Title, abstract, URL, and ID normalisation into the shared schema. |
| `dedupe.py` | Three-tier duplicate detection: DOI, URL fingerprint, normalised title. |
| `validator.py` | Drops sources with missing titles, broken URLs, withdrawn status, or empty abstracts. |
| `relevance.py`, `llm_relevance.py` | The relevance gate and its optional LLM-based refinement. |

**Responsibility.** Delivering a clean source set to the ranking layer with per-stage errors captured.

---

### 4.6 Clients

**Purpose.** Integrate with external platforms.

**Modules.** `base_client.py` defines `BaseHTTPClient`, which supplies connection pooling, per-client rate limiting, retries with exponential backoff, in-memory response caching, and error translation. Each concrete client implements request construction, response parsing, and mapping into the shared `Source` model. Twenty-four concrete clients exist, spanning academic, reference, educational, code, and web platforms. Disabled clients remain in the codebase but are not queried unless enabled in `configs/sources.yaml`.

**Responsibility.** Isolating all platform-specific behaviour so that the rest of the system sees only `Source` objects.

---

### 4.7 Storage

**Purpose.** Persist every run in four formats.

**Modules.**

| File | Responsibility |
| :--- | :--- |
| `file_manager.py` | Atomic writes via temporary file plus `os.replace`. Directory creation. Filename sanitisation. |
| `json_writer.py` | Serialises Pydantic models and plain data to JSON. |
| `markdown_writer.py` | Renders the human-readable report as aligned tables and linked sources. |
| `html_writer.py` | Renders the self-contained HTML report with inline CSS and inline JavaScript. No external assets. |
| `sqlite_store.py` | Manages the shared SQLite database. Six tables, six indexes, JSON-blob columns, and a self-healing schema. |

**Responsibility.** Producing the four output artifacts and the persistent database row for each run.

---

### 4.8 Utilities

**Purpose.** Shared infrastructure with no business logic.

**Modules.** Async helpers, cache, hashing, logger, platform health, rate limiter, retry, text normalisation, URL validation, and validators. Imported by every other layer. Contains no project-specific domain logic.

---

## 5. Module Inventory

| Package | File | Purpose |
| :--- | :--- | :--- |
| root | `main.py` | Process entry point. Loads `cli` and calls the Typer app. |
| root | `requirements.txt` | Runtime dependency list. |
| root | `.env.example` | Environment variable template. |
| root | `.gitignore` | Exclusion rules for generated and sensitive paths. |
| core | `config.py` | Accessors for settings, paths, keys, and model chains. |
| core | `constants.py` | Global constants and enums. |
| core | `domain_registry.py` | Domain alias resolution and platform selection. |
| core | `events.py` | Event bus and event name constants. |
| core | `exceptions.py` | Exception hierarchy. |
| core | `models.py` | Shared domain models. |
| core | `pipeline.py` | Pipeline orchestrator. |
| core | `ranking_config.py` | Ranking configuration loader. |
| core | `schemas.py` | Boundary schemas. |
| core | `settings.py` | Environment-backed settings. |
| core | `state.py` | Mutable per-run state. |
| storage | `file_manager.py` | Atomic file operations. |
| storage | `html_writer.py` | Self-contained HTML report renderer. |
| storage | `json_writer.py` | JSON serialiser. |
| storage | `markdown_writer.py` | Markdown report renderer. |
| storage | `sqlite_store.py` | SQLite persistence layer. |
| configs | `agent_config.yaml` | Agent defaults. |
| configs | `domains.yaml` | Domain definitions and platform mappings. |
| configs | `ensemble.yaml` | Ensemble voting defaults. |
| configs | `models.yaml` | Model role and provider assignments. |
| configs | `ranking.yaml` | Scorer weights, gates, and alignment. |
| configs | `routing_rules.yaml` | Per-task model routing. |
| configs | `settings.yaml` | Application defaults and mode parameters. |
| configs | `sources.yaml` | Platform enablement, rate limits, and domain tags. |
| configs | `token_budgets.yaml` | Category budgets and circuit-breaker thresholds. |
| configs | `ui.yaml` | Theme, layout, bindings, and panel settings. |

Packages not covered in this document — `agent/`, `llm/`, `rag/`, `ranking/`, `search/`, `clients/`, `cli/`, `utils/`, `tests/` — are documented in their respective reference documents listed in section 12.

---

## 6. Runtime Flow

The following sequence describes a single `search` invocation.

```
main.py
  └─> cli.app()                                   parse command and flags
       └─> ResearchPipeline(...).run(query, mode)
            ├─> _coerce_query                       accept schema, string, or dict
            ├─> _apply_mode_to_query                clamp max_results
            ├─> state.mark_running()                set started_at, status RUNNING
            ├─> emit PIPELINE_STARTED
            ├─> _run_search
            │    └─> SearchOrchestrator.search()    query understanding,
            │                                       expansion, fetch, normalise,
            │                                       dedupe, validate
            ├─> _run_ranking                        heuristic, then consensus
            │    ├─> ConsensusRanker.rank()         when not skipped
            │    └─> _fallback_rank                 on failure or on fast mode
            ├─> _evaluate_quality_guards            pass / warn / abort
            ├─> _summarize_and_build_path           parallel:
            │    ├─> SourceSummarizer.summarize_sources()
            │    └─> LearningPathBuilder.build()
            ├─> _run_path_enhancement               deep mode only
            ├─> _run_rag_indexing                   when --rag or agent RAG enabled
            ├─> _finalize_status                    SUCCESS / PARTIAL / FAILED
            ├─> emit PIPELINE_COMPLETED or PIPELINE_FAILED
            ├─> _save_outputs                       JSON, Markdown, HTML, SQLite
            ├─> _save_memory                        write an episode row
            └─> _build_result                       return PipelineResult
```

**Stage order is fixed.** The pipeline never reorders stages. Mode configuration can skip optional stages (`skip_ranking_llm`, `skip_path_llm`), but the fixed stages always execute.

**Parallel execution.** Summarisation and learning path construction run concurrently through `asyncio.gather` with `return_exceptions=True`. A failure in one does not affect the other; the failure is recorded as a warning on the state.

---

## 7. PipelineState Lifecycle

`PipelineState` is created at the start of `ResearchPipeline.run` and passed by reference through every stage. It is the single source of truth for the run.

**Fields.**

| Field | Type | Populated by |
| :--- | :--- | :--- |
| `request_id` | `str` | Constructor (UUID) |
| `status` | `TaskStatus` | Lifecycle methods |
| `query` | `SearchQuerySchema` | Entry and search stage |
| `corrected_topic` | `str` | Search stage |
| `primary_concept` | `str` | Search stage |
| `keywords` | `list[str]` | Search stage |
| `query_warnings` | `list[str]` | Query understanding |
| `expanded_queries` | `list[str]` | Search stage |
| `sources` | `list[Source]` | Search stage |
| `ranked_sources` | `list[RankedSource]` | Ranking stage |
| `source_summaries` | `list[Any]` | Summarisation stage |
| `learning_path` | `LearningPath` | Path construction stage |
| `enhanced_learning_path` | `Any` | Path enhancement stage |
| `rag_documents_indexed` | `int` | RAG indexing stage |
| `errors` | `list[str]` | Any stage |
| `warnings` | `list[str]` | Any stage |
| `created_at` | `datetime` | Constructor |
| `updated_at` | `datetime` | `touch()` |
| `started_at` | `datetime` | `mark_running()` |
| `finished_at` | `datetime` | `mark_success()` / `mark_failed()` |
| `latency_ms` | `float` | `_finalize_latency()` |

**State transitions.**

```mermaid
stateDiagram-v2
    [*] --> PENDING: constructed
    PENDING --> RUNNING: mark_running()
    RUNNING --> SUCCESS: mark_success() with no errors or warnings
    RUNNING --> PARTIAL: mark_success() with errors or warnings present
    RUNNING --> FAILED: mark_failed()
    SUCCESS --> [*]
    PARTIAL --> [*]
    FAILED --> [*]
```

**Finalisation rules.** Applied in `_finalize_status` after all stages complete.

| Condition | Final status |
| :--- | :--- |
| No ranked sources and no sources | `FAILED` |
| Errors present and no ranked sources | `FAILED` |
| Errors or warnings present with ranked sources | `PARTIAL` |
| No errors and no warnings | `SUCCESS` |

**Timestamps.** `mark_running()` sets `started_at`. `mark_success()` and `mark_failed()` set `finished_at` and compute `latency_ms` as the difference in milliseconds.

---

## 8. Event Bus Contract

The event bus is a synchronous publish/subscribe mechanism within a single run. Events are processed in the order published. A handler exception is caught and logged; it never propagates to the publisher.

**Event structure.**

| Field | Type | Description |
| :--- | :--- | :--- |
| `event_id` | `str` | UUID generated per event |
| `name` | `str` | Event name constant |
| `payload` | `dict` | Arbitrary structured data |
| `timestamp` | `datetime` | UTC at publish time |

**Pipeline events.**

| Event name | Published by | Payload keys |
| :--- | :--- | :--- |
| `pipeline.started` | `ResearchPipeline.run` | `request_id`, `topic`, `goal`, `level`, `max_results`, `enable_rag`, `mode` |
| `pipeline.search_completed` | `_run_search` | `request_id`, `total_sources`, `sources`, `expanded_queries`, `corrected_topic`, `primary_concept`, `target_domains`, `target_formats`, `domain_confidence`, `detected_level` |
| `pipeline.ranking_completed` | `_run_ranking` | `request_id`, `total_ranked`, `ranked`, `mode`, optionally `heuristic_only` or `fallback` |
| `pipeline.source_summaries_completed` | `_run_source_summaries` | `request_id`, `total_summaries`, `summaries`, optionally `fallback` |
| `pipeline.learning_path_completed` | `_run_learning_path` | `request_id`, `total_steps`, `steps` |
| `pipeline.path_enhanced` | `_run_path_enhancement` | `request_id` |
| `pipeline.rag_indexing_started` | `_run_rag_indexing` | `request_id`, `total_sources` |
| `pipeline.rag_indexed` | `_run_rag_indexing` | `request_id`, `documents_indexed`, `total_documents`, `chunks_indexed`, `mode` |
| `pipeline.stage_failed` | Any stage that catches an error | `request_id`, `stage`, `error` |
| `pipeline.completed` | `ResearchPipeline.run` | `request_id`, `status`, `total_sources`, `total_ranked`, `total_summaries`, `total_steps`, `rag_documents_indexed`, `errors_count`, `warnings_count`, `latency_ms`, `target_domains`, `detected_level`, `domain_confidence`, `quality_gate_passed`, `mode` |
| `pipeline.failed` | `ResearchPipeline.run` | `request_id`, `status`, `errors`, `warnings`, `quality_guards`, `total_sources`, `total_ranked`, `latency_ms` |

**Agent events.** A parallel set of `agent.*` events exists for the autonomous controller, defined in the same module but documented in the agent reference.

**Wildcard subscription.** The name `"*"` subscribes a handler to every event.

---

## 9. Error Isolation Model

Every stage catches its own errors. A malformed response from one platform does not crash the fetcher. A failed model call does not crash the ranker. A broken source does not crash the validator. Errors are logged, recorded on the state, and reported to the user at the end of the run.

**Two error channels.**

| Channel | Meaning | Effect on final status |
| :--- | :--- | :--- |
| `state.errors` | A stage could not produce usable output | Contributes to `PARTIAL` or `FAILED` |
| `state.warnings` | A stage degraded but produced usable output | Contributes to `PARTIAL` only |

**Stage isolation table.**

| Stage | Failure behaviour | Recorded as |
| :--- | :--- | :--- |
| Search | Search results empty, pipeline continues to status finalisation | `search_failed: <reason>` in `errors` |
| Ranking (consensus) | Falls back to heuristic ordering | `ranking_failed: <reason>; using fallback ranking` in `warnings` |
| Summarisation | Falls back to abstract-derived summaries | `source_summaries_failed: <reason>; using fallback summaries` in `warnings` |
| Learning path | Path omitted; run continues | `learning_path_failed: <reason>` in `warnings` |
| Path enhancement | Path kept as built; no enhancement applied | `path_enhancement_failed: <reason>` in `warnings` |
| RAG indexing | RAG not available for this run | `rag_indexing_failed: <reason>` in `warnings` |
| JSON write | Recorded as error; other artifacts still written | `json_save_failed: <reason>` in `errors` |
| Markdown write | Recorded as error; other artifacts still written | `markdown_save_failed: <reason>` in `errors` |
| HTML write | Recorded as error; other artifacts still written | `html_save_failed: <reason>` in `errors` |
| SQLite write | Recorded as error; other artifacts still written | `sqlite_save_failed: <reason>` in `errors` |
| Episode memory | Recorded as warning; run already complete | `memory_save_failed: <reason>` in `warnings` |

**Quality guard aborts.** Two guard failures cause the entire run to terminate as `FAILED`, with all sources, ranked sources, summaries, and learning paths cleared.

| Guard failure | Trigger |
| :--- | :--- |
| `no_sources_found` | No sources retrieved and no sources ranked |
| `all_sources_off_topic` | No ranked source is considered relevant to the primary concept |
| `no_beginner_sources_for_beginner_query` | The query is a beginner request and no ranked source is beginner-friendly |

**Guard warnings.** These do not abort the run.

| Guard warning | Trigger |
| :--- | :--- |
| `no_beginner_sources_for_range_query` | The query requests a range (`beginner to advanced`) and no beginner source exists |
| `low_topic_relevance` | Fewer than 25 percent of ranked sources are relevant |
| `low_domain_confidence` | Domain confidence below 0.20 |
| `learning_path_missing` | Ranked sources exist but no learning path was constructed |

**Top-level exception handler.** Any exception escaping `ResearchPipeline.run` is caught at the outermost boundary, converted into a `FAILED` result, and emitted as `pipeline.failed`. The process never crashes from a pipeline error.

---

## 10. Fallback Chains

Every optional capability has a defined degradation path. The final fallback for any stage keeps the run producing output.

| Stage | Primary path | First fallback | Final fallback |
| :--- | :--- | :--- | :--- |
| Query expansion | LLM-assisted expansion | Rule-based expansion | Empty expansion, original topic queried |
| Source fetching | Concurrent multi-platform fetch | Keyless fallback platforms | Empty source list, pipeline continues to guard evaluation |
| Ranking | Consensus across configured models | Heuristic ordering | Heuristic ordering, unchanged |
| Consensus judge | Judge model resolves disagreement | Majority vote result used | Heuristic ordering |
| Source summarisation | LLM-based summarisation | Per-source fallback summary from abstract | Empty summary list |
| Learning path | LLM-based path construction | Path omitted | Path omitted, run still completes |
| Path enhancement | LLM-based enhancement | Original path retained | Original path retained |
| RAG indexing | Chunked indexing with fallback to parent | Parent-only indexing | Indexing skipped, run completes |
| Model provider | Primary model in the configured chain | Next model in the fallback chain | Next provider in the fallback chain |
| Provider API key | First key in the comma-separated list | Next key in the list | Next key in the `_2` suffixed variable |
| File write | Atomic write to the target directory | None | Error recorded, other artifacts written |

The heuristic scorer and the persistence layer never fall back; they either succeed or record an error.

---

## 11. Deployment Model

ATHENA runs entirely on a single machine. There is no server process, no external queue, no remote database, and no network service exposed by the application itself.

**Runtime requirements.**

| Requirement | Value |
| :--- | :--- |
| Python | 3.10 or newer |
| Network access | Required for source fetching and for any LLM-backed stage |
| LLM provider key | At least one provider API key in `.env` for LLM stages; search still produces a ranked list when no provider is reachable |
| Disk | Local directory tree for output, cache, data, and logs |

**Local persistence.**

| Artifact | Location | Format |
| :--- | :--- | :--- |
| Run JSON | `output/json/` | One file per run |
| Run Markdown | `output/markdown/` | One file per run |
| Run HTML report | `output/reports/` | One file per run, self-contained |
| Shared database | `data/research_agent.db` | SQLite, six tables |
| Cache | `cache/` | Per-request response cache within a process |
| Logs | `logs/` | Structured log file |

**Isolation properties.**

- Every run is independent. Deleting `output/` and `data/research_agent.db` returns the system to a clean state without touching code or configuration.
- No global locks outside a single process. `SQLiteStore` holds an in-process `RLock` per instance.
- No background workers. Every async operation is bounded by the lifetime of a single `run` or `chat` call.

**Configuration.** All configuration is read from the local filesystem: `.env` in the project root and the eleven YAML files in `configs/`. See the configuration reference for the precedence order and the full key list.

---

## 12. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/assets/architecture.svg](assets/architecture.svg) | Rendered eight-layer diagram with control-flow arrows |
| [docs/data-model.md](data-model.md) | Pydantic models, SQLite schema, and output payload shape |
| [docs/configuration.md](configuration.md) | Precedence order, every YAML file, environment variables, modes, and known conflicts |
| [docs/pipeline.md](pipeline.md) | Per-stage contract for the deterministic pipeline |
| [docs/ranking.md](ranking.md) | Heuristic dimensions, gates, consensus, and learning path |
| [docs/sources.md](sources.md) | Base client contract and every platform client |
| [docs/providers.md](providers.md) | Provider manager, router, ensemble, aggregator, and guardrails |
| [docs/retrieval.md](retrieval.md) | Vector store, hybrid retrieval, and catalog mode |
| [docs/agent.md](agent.md) | Autonomous controller, loop, planner, memory, and tools |

