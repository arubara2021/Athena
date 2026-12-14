
# ATHENA Data Model

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Reference |
| Target Audience | Contributors, integrators, tooling authors |
| Last Updated | 2026-12-13 |
| Status | Current |

---

## Table of Contents

- [ATHENA Data Model](#athena-data-model)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. Entity Overview](#2-entity-overview)
  - [3. Pydantic Models](#3-pydantic-models)
    - [3.1 Shared Enumerations](#31-shared-enumerations)
    - [3.2 Source](#32-source)
    - [3.3 RankedSource](#33-rankedsource)
    - [3.4 LearningStep](#34-learningstep)
    - [3.5 LearningPath](#35-learningpath)
    - [3.6 EnsembleVote](#36-ensemblevote)
    - [3.7 ConsensusResult](#37-consensusresult)
    - [3.8 AgentPlan](#38-agentplan)
    - [3.9 AgentState](#39-agentstate)
    - [3.10 MemoryEntry](#310-memoryentry)
    - [3.11 ToolCall](#311-toolcall)
    - [3.12 SearchQuerySchema](#312-searchqueryschema)
    - [3.13 QueryExpansionResult](#313-queryexpansionresult)
    - [3.14 PipelineState](#314-pipelinestate)
  - [4. SQLite Schema](#4-sqlite-schema)
    - [4.1 runs](#41-runs)
    - [4.2 sources](#42-sources)
    - [4.3 learning\_steps](#43-learning_steps)
    - [4.4 agent\_runs](#44-agent_runs)
    - [4.5 agent\_memory](#45-agent_memory)
    - [4.6 agent\_episodes](#46-agent_episodes)
    - [4.7 Indexes](#47-indexes)
    - [4.8 JSON-Blob Columns](#48-json-blob-columns)
  - [5. Schema Evolution](#5-schema-evolution)
  - [6. Output Artifact Shape](#6-output-artifact-shape)
  - [7. Out of Scope](#7-out-of-scope)
  - [8. Related Documents](#8-related-documents)

---

## 1. Purpose and Scope

This document is the reference for the data that ATHENA carries at runtime and persists to disk. It covers three surfaces:

- **In-memory domain models.** Pydantic classes defined in `core/models.py`, `core/schemas.py`, and `core/state.py`. These classes are the shape of data at every boundary between pipeline stages and every controller boundary.
- **SQLite persistence.** The schema of `data/research_agent.db`, defined in `storage/sqlite_store.py`. Six tables, six indexes, and JSON-blob columns are documented column by column.
- **JSON artifact serialization.** The top-level shape of the file written to `output/json/` for each run, produced by `ResearchPipeline._state_payload` and `_manual_state_payload`.

The document does not describe vector-store persistence, LLM prompt structures, or configuration files. Those are covered by separate reference documents listed in section 8.

---

## 2. Entity Overview

The persisted model forms a run-centric hierarchy. A `runs` row anchors a run and links to `sources` and `learning_steps` through the shared `request_id` text column. Agent-side persistence is independent: `agent_runs` mirrors the same summary columns under an `agent_id` key and shares the `sources` and `learning_steps` tables through `request_id` reuse. `agent_memory` and `agent_episodes` are standalone tables with their own primary keys.

```mermaid
erDiagram
    runs ||--o{ sources : "request_id (logical)"
    runs ||--o{ learning_steps : "request_id (logical)"
    agent_runs ||--o{ sources : "request_id = agent_id"
    agent_runs ||--o{ learning_steps : "request_id = agent_id"
    agent_memory }o..|| agent_episodes : "correlated by task"

    runs {
        TEXT request_id PK
        TEXT topic
        TEXT status
        INTEGER total_sources
        TEXT payload
    }
    sources {
        INTEGER id PK
        TEXT request_id
        INTEGER rank
        TEXT source_id
        TEXT platform
    }
    learning_steps {
        INTEGER id PK
        TEXT request_id
        INTEGER step
        TEXT resources
    }
    agent_runs {
        TEXT agent_id PK
        INTEGER total_iterations
        INTEGER total_tokens_used
    }
    agent_memory {
        TEXT entry_id PK
        TEXT memory_type
        TEXT key
        TEXT embedding
    }
    agent_episodes {
        TEXT episode_id PK
        TEXT task
        REAL quality_score
    }
```

The relations are **logical**, not enforced by SQLite foreign-key constraints. The schema declares no `FOREIGN KEY` clauses; the link is a `request_id` text column present on `sources` and `learning_steps`. Referential integrity is the responsibility of the writer in `storage/sqlite_store.py`.

---

## 3. Pydantic Models

All models inherit from a common base that sets `validate_assignment=True` and `extra="ignore"`. In `core/models.py` the base is `CoreModel`. In `core/schemas.py` the base is `BaseSchema`. Both configurations are identical.

Field tables list the annotation exactly as declared, the default or constraint, and a one-line role.

### 3.1 Shared Enumerations

The following enumerations are referenced across the model tables below. Values are the exact strings stored on disk and in the database.

| Enumeration | Values |
| :--- | :--- |
| `ProviderName` | `SAMBANOVA`, `GROQ`, `GOOGLE`, `MISTRAL`, `NVIDIA` |
| `SourcePlatform` | `arxiv`, `semantic_scholar`, `openalex`, `github`, `wikipedia`, `huggingface`, `web`, `tavily`, `exa`, `core`, `serper`, `serpapi`, `jina`, `pubmed`, `europe_pmc`, `doaj`, `crossref`, `open_library`, `internet_archive`, `wikibooks`, `openstax`, `mit_ocw`, `libretexts`, `wikiversity`, `zenodo`, `datacite`, `stack_exchange`, `hacker_news` |
| `SourceType` | `research_paper`, `repository`, `course`, `video`, `blog`, `documentation`, `dataset`, `model`, `book`, `other` |
| `Difficulty` | `beginner`, `intermediate`, `advanced`, `unknown` |
| `TaskStatus` | `pending`, `running`, `success`, `failed`, `partial` |
| `AgentStatus` | `idle`, `running`, `planning`, `thinking`, `acting`, `observing`, `reflecting`, `synthesizing`, `completed`, `success`, `failed`, `budget_exhausted` |
| `AgentActionType` | `search`, `read`, `analyze`, `generate`, `reflect`, `plan`, `synthesize`, `memory_store`, `memory_recall`, `no_op` |
| `VotingMode` | `majority`, `weighted`, `unanimous`, `judge` |
| `ModelRole` | `primary_fast`, `primary_strong`, `fallback_strong`, `fallback_fast`, `judge`, `code`, `embedding` |

`Difficulty` implements `_missing_` and coerces unrecognised input to `unknown` rather than raising.

---

### 3.2 Source

Declared in `core/models.py`. The unified source record produced by every platform client and consumed by every downstream stage.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `source_id` | `str` | required | Stable deterministic identifier, typically a hash of platform, URL, and title |
| `title` | `str` | required | Cleaned display title |
| `url` | `str` | required | Canonical source URL |
| `platform` | `SourcePlatform` | required | Originating platform |
| `source_type` | `SourceType` | required | Content class |
| `abstract` | `str \| None` | `None` | Abstract or description text |
| `summary` | `str \| None` | `None` | Per-source summary when generated |
| `authors` | `list[str]` | `[]` | Ordered author list |
| `published_at` | `datetime \| None` | `None` | Publication timestamp |
| `year` | `int \| None` | `None` | Publication year |
| `citation_count` | `int \| None` | `None` | Citation or star count |
| `has_code` | `bool \| None` | `None` | Whether an associated code artifact exists |
| `difficulty` | `Difficulty \| None` | `None` | Classified difficulty level |
| `score` | `float \| None` | `None` | Heuristic or final score |
| `domain` | `str \| None` | `None` | Subject domain tag |
| `topic` | `str \| None` | `None` | Topic tag |
| `metadata` | `dict[str, Any]` | `{}` | Free-form platform-specific metadata |

---

### 3.3 RankedSource

Declared in `core/models.py`. Wraps a `Source` with a rank and a confidence and is the element type of `PipelineState.ranked_sources` and `LearningStep.resources`.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `source` | `Source` | required | The wrapped source record |
| `rank` | `int` | `ge=1` | Final ordering position |
| `score` | `float` | `ge=0.0` | Normalised relevance score |
| `confidence` | `float` | `0.0`, range `0.0–1.0` | Rater confidence |
| `reason` | `str \| None` | `None` | Selection or ranking rationale |

---

### 3.4 LearningStep

Declared in `core/models.py`. A single step in a learning path.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `step` | `int` | `ge=1` | One-based step index |
| `title` | `str` | required | Step title |
| `objective` | `str` | required | Learning objective for the step |
| `estimated_minutes` | `int \| None` | `None` | Estimated time to complete |
| `resources` | `list[RankedSource]` | `[]` | Sources assigned to this step |

---

### 3.5 LearningPath

Declared in `core/models.py`. The full ordered curriculum assembled for a run.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `topic` | `str` | required | Topic label |
| `level` | `str` | required | Target level descriptor |
| `goal` | `str \| None` | `None` | Stated learning goal |
| `steps` | `list[LearningStep]` | `[]` | Ordered steps |
| `created_at` | `datetime` | `datetime.now(timezone.utc)` | Construction timestamp |

---

### 3.6 EnsembleVote

Declared in `core/models.py`. One model's ranking attempt, recorded by the ensemble engine.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `provider` | `ProviderName` | required | Serving provider |
| `model_id` | `str` | required | Model identifier as sent to the provider |
| `output` | `Any` | `None` | Raw parsed output |
| `latency_ms` | `float` | `0.0` | Request latency |
| `success` | `bool` | `False` | Whether the call succeeded |
| `error` | `str \| None` | `None` | Error message on failure |

---

### 3.7 ConsensusResult

Declared in `core/models.py`. The aggregated outcome of a consensus ranking round.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `final_output` | `Any` | `None` | Selected ranking |
| `agreement_score` | `float` | `0.0`, range `0.0–1.0` | Fraction of votes matching the selected output |
| `voting_mode` | `VotingMode` | `MAJORITY` | Voting rule applied |
| `votes` | `list[EnsembleVote]` | `[]` | Per-model votes |
| `reasoning` | `str \| None` | `None` | Judge reasoning when a judge was invoked |
| `judge_used` | `bool` | `False` | Whether the judge step ran |

---

### 3.8 AgentPlan

Declared in `core/models.py`. The controller's plan for one agent run.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `plan_id` | `str` | required | Plan identifier |
| `goal` | `str` | required | Goal the plan addresses |
| `steps` | `list[PlanStep]` | `[]` | Ordered plan steps |
| `total_estimated_tokens` | `int` | `0`, `ge=0` | Sum of step estimates |
| `budget_allocated` | `int` | `0`, `ge=0` | Budget granted to the plan |
| `created_at` | `datetime` | `datetime.now(timezone.utc)` | Construction timestamp |

**Referenced type.** `PlanStep` is defined in the same module.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `step_index` | `int` | `ge=0` | Zero-based index |
| `description` | `str` | required | Step description |
| `action_type` | `AgentActionType` | required | Planned action |
| `estimated_tokens` | `int` | `0`, `ge=0` | Budget estimate |
| `priority` | `int` | `0`, `ge=0` | Scheduling priority |
| `status` | `AgentStatus` | `IDLE` | Execution status |
| `completed` | `bool` | `False` | Completion flag |

---

### 3.9 AgentState

Declared in `core/models.py`. The controller's mutable run state.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `agent_id` | `str` | required | Agent run identifier |
| `status` | `AgentStatus` | `IDLE` | Current status |
| `goal` | `str` | `""` | Stated goal |
| `level` | `str` | `""` | Target learner level |
| `plan` | `AgentPlan \| None` | `None` | Active plan |
| `current_step_index` | `int` | `0`, `ge=0` | Index of the active plan step |
| `actions_taken` | `list[AgentAction]` | `[]` | Ordered action log |
| `findings` | `list[Source]` | `[]` | Accumulated sources |
| `reflections` | `list[ReflectionResult]` | `[]` | Reflection history |
| `short_term_memory` | `dict[str, Any]` | `{}` | Scratch space |
| `total_tokens_used` | `int` | `0`, `ge=0` | Consumed budget |
| `total_budget` | `int` | `0`, `ge=0` | Granted budget |
| `tokens_remaining` | `int` | `0`, `ge=0` | Remaining budget |
| `iteration_count` | `int` | `0`, `ge=0` | Completed loop iterations |
| `max_iterations` | `int` | `15`, `ge=1` | Iteration cap |
| `final_output` | `Any` | `None` | Synthesised output |
| `errors` | `list[str]` | `[]` | Errors recorded |
| `warnings` | `list[str]` | `[]` | Warnings recorded |
| `started_at` | `datetime \| None` | `None` | Start timestamp |
| `finished_at` | `datetime \| None` | `None` | Finish timestamp |
| `latency_ms` | `float \| None` | `None` | End-to-end duration |

**Referenced types.** `AgentAction` and `ReflectionResult` are defined in the same module.

| Type | Fields |
| :--- | :--- |
| `AgentAction` | `action_id: str`, `step_index: int` (`ge=0`), `action_type: AgentActionType`, `description: str = ""`, `tool_call: ToolCall \| None = None`, `reasoning: str = ""`, `tokens_used: int = 0`, `created_at: datetime` |
| `ReflectionResult` | `iteration: int` (`ge=0`), `quality_score: float` (`0.0–1.0`), `is_sufficient: bool = False`, `should_retry: bool = False`, `should_stop: bool = False`, `reasoning: str = ""`, `suggestions: list[str] = []`, `tokens_used: int = 0`, `created_at: datetime` |

---

### 3.10 MemoryEntry

Declared in `core/models.py`. A single record in the agent's persistent memory store.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `entry_id` | `str` | required | Entry identifier |
| `memory_type` | `str` | `"episodic"` | Category (`episodic`, `semantic`, `procedural`) |
| `key` | `str` | required | Lookup key |
| `content` | `str` | required | Stored content |
| `metadata` | `dict[str, Any]` | `{}` | Free-form metadata |
| `embedding` | `list[float]` | `[]` | Stored vector |
| `relevance_score` | `float` | `0.0`, range `0.0–1.0` | Last computed relevance |
| `access_count` | `int` | `0`, `ge=0` | Retrieval count |
| `created_at` | `datetime` | `datetime.now(timezone.utc)` | Construction timestamp |
| `last_accessed_at` | `datetime \| None` | `None` | Last retrieval timestamp |

---

### 3.11 ToolCall

Declared in `core/models.py`. A single invocation of a registered tool.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `call_id` | `str` | required | Invocation identifier |
| `tool_name` | `str` | required | Registered tool name |
| `action_type` | `AgentActionType` | `NO_OP` | Classified action |
| `parameters` | `dict[str, Any]` | `{}` | Arguments passed |
| `result` | `Any` | `None` | Returned value |
| `tokens_used` | `int` | `0` | Tokens consumed |
| `latency_ms` | `float` | `0.0` | Duration |
| `success` | `bool` | `False` | Whether the call succeeded |
| `error` | `str \| None` | `None` | Error message on failure |
| `created_at` | `datetime` | `datetime.now(timezone.utc)` | Construction timestamp |

---

### 3.12 SearchQuerySchema

Declared in `core/schemas.py`. The structured representation of a search request and the result of query understanding. Every field except `topic` is populated by the query-understanding stage or by CLI flags.

| Field | Type | Default / Constraint | Role |
| :--- | :--- | :--- | :--- |
| `topic` | `str` | length `2–500` | Raw topic; cleaned on validation |
| `goal` | `str` | `""` | Learning goal |
| `level` | `str` | `""` | Requested level |
| `max_results` | `int` | `20`, `1–100` | Result cap |
| `platforms` | `list[SourcePlatform]` | `[]` | Platform filter |
| `source_types` | `list[SourceType]` | `[]` | Source-type filter |
| `corrected_topic` | `str` | `""` | Corrected topic after understanding |
| `primary_concept` | `str` | `""` | Primary concept |
| `keywords` | `list[str]` | `[]` | Extracted keywords |
| `intent` | `str` | `""` | Detected intent |
| `detected_level` | `str` | `""` | Detected level |
| `short_search_queries` | `list[str]` | `[]` | Short query variants |
| `target_domains` | `list[str]` | `[]` | Target subject domains |
| `target_formats` | `list[str]` | `[]` | Target content formats |
| `domain_confidence` | `float` | `0.0`, range `0.0–1.0` | Domain-detection confidence |
| `domain_confidences` | `dict[str, float]` | `{}` | Per-domain confidence |
| `level_priority` | `list[str]` | `[]` | Ordered levels |
| `learner_level` | `str` | `""` | Resolved learner level |
| `level_alignment_score` | `float` | `0.0`, range `0.0–1.0` | Level alignment score |
| `source_type_metadata` | `dict[str, Any]` | `{}` | Per-type metadata |
| `level_profile` | `str` | `""`; one of `beginner`, `mixed`, `advanced`, `balanced` | Profile label |
| `beginner_ratio` | `float` | `0.0`, range `0.0–1.0` | Desired beginner share |
| `min_beginner_sources` | `int` | `0`, `ge=0` | Minimum beginner source count |
| `exclude_research_platforms` | `bool` | `False` | Drop research platforms |
| `preserve_tokens` | `list[str]` | `[]` | Tokens kept verbatim |
| `concept_origin` | `str` | `""`; one of `fixed`, `qualified`, `unknown` | Concept extraction source |
| `user_typed_tokens` | `list[str]` | `[]` | Tokens from the original query |

All `str` fields on this model pass through a `clean_text` validator. All list fields accept a single string or an iterable and are normalised to `list[str]`. `concept_origin` and `level_profile` normalise invalid input to the empty string rather than raising.

---

### 3.13 QueryExpansionResult

Declared in `core/schemas.py`. The output of the query-understanding stage, consumed by the search orchestrator. Carries the same fields as `SearchQuerySchema`, with the addition of `queries` and `original_topic` and the removal of `topic`, `goal`, `level`, `max_results`, `platforms`, and `source_types`.

Additional fields beyond `SearchQuerySchema`:

| Field | Type | Default | Role |
| :--- | :--- | :--- | :--- |
| `queries` | `list[str]` | `[]` | Expanded queries ready for dispatch |
| `original_topic` | `str` | `""` | Topic before correction |

Field-level validators and clean-up logic are identical to `SearchQuerySchema`.

---

### 3.14 PipelineState

Declared in `core/state.py`. The single mutable object carried through every stage of `ResearchPipeline.run`. Fields are grouped below by the stage that populates them.

| Field | Type | Default | Populated by |
| :--- | :--- | :--- | :--- |
| `request_id` | `str` | `str(uuid4())` | Constructor |
| `status` | `TaskStatus` | `PENDING` | Lifecycle methods |
| `query` | `SearchQuerySchema \| None` | `None` | Entry and search stage |
| `corrected_topic` | `str` | `""` | Search stage |
| `primary_concept` | `str` | `""` | Search stage |
| `keywords` | `list[str]` | `[]` | Search stage |
| `query_warnings` | `list[str]` | `[]` | Query understanding |
| `expanded_queries` | `list[str]` | `[]` | Search stage |
| `sources` | `list[Source]` | `[]` | Search stage |
| `ranked_sources` | `list[RankedSource]` | `[]` | Ranking stage |
| `source_summaries` | `list[Any]` | `[]` | Summarisation stage |
| `learning_path` | `LearningPath \| None` | `None` | Path construction |
| `enhanced_learning_path` | `Any` | `None` | Path enhancement |
| `rag_documents_indexed` | `int` | `0` | RAG indexing |
| `errors` | `list[str]` | `[]` | Any stage |
| `warnings` | `list[str]` | `[]` | Any stage |
| `created_at` | `datetime` | `datetime.now(timezone.utc)` | Constructor |
| `updated_at` | `datetime` | `datetime.now(timezone.utc)` | `touch()` |
| `started_at` | `datetime \| None` | `None` | `mark_running()` |
| `finished_at` | `datetime \| None` | `None` | `mark_success()` / `mark_failed()` |
| `latency_ms` | `float \| None` | `None` | `_finalize_latency()` |

**Lifecycle methods.**

| Method | Effect |
| :--- | :--- |
| `mark_running()` | Sets `status = RUNNING`, `started_at = utcnow`, updates `updated_at` |
| `mark_success()` | Sets `status = SUCCESS` when no errors or warnings, otherwise `PARTIAL`. Sets `finished_at`, computes `latency_ms`, updates `updated_at` |
| `mark_failed(error=None)` | Appends `error` to `errors`, sets `status = FAILED`, sets `finished_at`, computes `latency_ms`, updates `updated_at` |
| `add_error(error)` | Appends a string to `errors`; updates `updated_at` |
| `add_warning(warning)` | Appends a string to `warnings`; updates `updated_at` |
| `add_query_warning(warning)` | Appends a string to `query_warnings`; updates `updated_at` |
| `set_query_understanding(corrected_topic, primary_concept, keywords, query_warnings)` | Sets the corresponding fields and updates `updated_at` |
| `touch()` | Updates `updated_at` |
| `to_summary()` | Returns the compact projection documented below |

**`to_summary()` projection.**

| Key | Type | Source |
| :--- | :--- | :--- |
| `request_id` | `str` | `request_id` |
| `status` | `str` | `status.value` |
| `topic` | `str \| null` | `query.topic` or `null` |
| `corrected_topic` | `str \| null` | Field or `null` when empty |
| `primary_concept` | `str \| null` | Field or `null` when empty |
| `keywords` | `list[str]` | Field |
| `query_warnings` | `list[str]` | Field |
| `total_sources` | `int` | `len(sources)` |
| `total_ranked` | `int` | `len(ranked_sources)` |
| `total_summaries` | `int` | `len(source_summaries)` |
| `has_learning_path` | `bool` | `learning_path is not None` |
| `has_enhanced_learning_path` | `bool` | `enhanced_learning_path is not None` |
| `rag_documents_indexed` | `int` | Field |
| `total_errors` | `int` | `len(errors)` |
| `total_warnings` | `int` | `len(warnings)` |
| `total_query_warnings` | `int` | `len(query_warnings)` |
| `latency_ms` | `float \| null` | Field |

---

## 4. SQLite Schema

Database file: `data/research_agent.db`. Defined in `_SCHEMA` in `storage/sqlite_store.py` and applied at `SQLiteStore.initialize()` and on every write. Column types are the exact declarations from the `CREATE TABLE` statements.

The schema declares no `FOREIGN KEY` clauses. Every column is nullable at the SQLite level. `INTEGER PRIMARY KEY AUTOINCREMENT` columns enforce non-null implicitly; `TEXT PRIMARY KEY` columns do not enforce non-null unless the database is placed in `STRICT` mode, which the schema does not request.

### 4.1 runs

One row per pipeline run. Written by `SQLiteStore.save_state`.

| Column | Type | Key | Notes |
| :--- | :--- | :--- | :--- |
| `request_id` | `TEXT` | PRIMARY KEY | Pipeline run identifier |
| `topic` | `TEXT` | | `query.topic` |
| `goal` | `TEXT` | | `query.goal` |
| `level` | `TEXT` | | `query.level` |
| `status` | `TEXT` | | Enum value of `state.status` |
| `total_sources` | `INTEGER` | | `len(state.sources)` |
| `total_ranked` | `INTEGER` | | `len(state.ranked_sources)` |
| `total_steps` | `INTEGER` | | `len(learning_path.steps)` |
| `latency_ms` | `REAL` | | `state.latency_ms` |
| `created_at` | `TEXT` | | ISO-8601 |
| `finished_at` | `TEXT` | | ISO-8601 |
| `payload` | `TEXT` | | Full model dump as JSON |

### 4.2 sources

One row per ranked source, or one row per raw source when no ranking exists. Written by `SQLiteStore.save_state` and `SQLiteStore.save_agent_run`.

| Column | Type | Key | Notes |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | PRIMARY KEY AUTOINCREMENT | Row identifier |
| `request_id` | `TEXT` | logical foreign key | Matches `runs.request_id` or `agent_runs.agent_id` |
| `rank` | `INTEGER` | | Position in the ranked list |
| `source_id` | `TEXT` | | `Source.source_id` |
| `title` | `TEXT` | | |
| `url` | `TEXT` | | |
| `platform` | `TEXT` | | Enum value |
| `source_type` | `TEXT` | | Enum value |
| `difficulty` | `TEXT` | | Enum value or `NULL` |
| `year` | `INTEGER` | | |
| `citation_count` | `INTEGER` | | |
| `score` | `REAL` | | |
| `confidence` | `REAL` | | |
| `reason` | `TEXT` | | |
| `abstract` | `TEXT` | | |
| `metadata` | `TEXT` | | Source metadata as JSON |

### 4.3 learning_steps

One row per learning-path step. Written by `SQLiteStore.save_state` and `SQLiteStore.save_agent_run`.

| Column | Type | Key | Notes |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | PRIMARY KEY AUTOINCREMENT | Row identifier |
| `request_id` | `TEXT` | logical foreign key | Matches `runs.request_id` or `agent_runs.agent_id` |
| `step` | `INTEGER` | | One-based step index |
| `title` | `TEXT` | | |
| `objective` | `TEXT` | | |
| `estimated_minutes` | `INTEGER` | | |
| `resources` | `TEXT` | | Compact resource list as JSON |

### 4.4 agent_runs

One row per autonomous agent run. Written by `SQLiteStore.save_agent_run`.

| Column | Type | Key | Notes |
| :--- | :--- | :--- | :--- |
| `agent_id` | `TEXT` | PRIMARY KEY | Agent run identifier |
| `topic` | `TEXT` | | |
| `goal` | `TEXT` | | |
| `level` | `TEXT` | | |
| `status` | `TEXT` | | Enum value |
| `total_iterations` | `INTEGER` | | |
| `total_tokens_used` | `INTEGER` | | |
| `total_budget` | `INTEGER` | | |
| `tokens_remaining` | `INTEGER` | | |
| `total_sources` | `INTEGER` | | |
| `total_ranked` | `INTEGER` | | |
| `total_steps` | `INTEGER` | | |
| `latency_ms` | `REAL` | | |
| `created_at` | `TEXT` | | ISO-8601 |
| `finished_at` | `TEXT` | | ISO-8601 |
| `payload` | `TEXT` | | Full model dump as JSON |

`save_agent_run` also writes a mirrored row to `runs` with `request_id = agent_id` so that `runs list` surfaces both pipeline and agent runs through a single query.

### 4.5 agent_memory

One row per memory entry. Written by `SQLiteStore.save_memory_entry`.

| Column | Type | Key | Notes |
| :--- | :--- | :--- | :--- |
| `entry_id` | `TEXT` | PRIMARY KEY | Memory entry identifier |
| `memory_type` | `TEXT` | | Category string |
| `key` | `TEXT` | | Lookup key |
| `content` | `TEXT` | | |
| `metadata` | `TEXT` | | Metadata as JSON |
| `embedding` | `TEXT` | | Float array as JSON |
| `relevance_score` | `REAL` | | |
| `access_count` | `INTEGER` | | Incremented on `recall_memory` |
| `created_at` | `TEXT` | | ISO-8601 |
| `last_accessed_at` | `TEXT` | | ISO-8601, set on recall |

### 4.6 agent_episodes

One row per completed agent episode. Written by `SQLiteStore.save_episode`. The pipeline uses the same table to record a non-agent episode at the end of every successful run.

| Column | Type | Key | Notes |
| :--- | :--- | :--- | :--- |
| `episode_id` | `TEXT` | PRIMARY KEY | Episode identifier |
| `task` | `TEXT` | | Task label |
| `task_type` | `TEXT` | | Category (`pipeline`, `agent`, etc.) |
| `goal` | `TEXT` | | |
| `level` | `TEXT` | | |
| `status` | `TEXT` | | Enum value |
| `quality_score` | `REAL` | | 0.0–1.0 |
| `total_iterations` | `INTEGER` | | |
| `total_tokens_used` | `INTEGER` | | |
| `actions_taken` | `TEXT` | | Action list as JSON |
| `errors` | `TEXT` | | Error list as JSON |
| `warnings` | `TEXT` | | Warning list as JSON |
| `payload` | `TEXT` | | Full model dump as JSON |
| `created_at` | `TEXT` | | ISO-8601 |
| `finished_at` | `TEXT` | | ISO-8601 |
| `latency_ms` | `REAL` | | |

### 4.7 Indexes

Six indexes are declared in `_SCHEMA` and created on every `initialize()` call.

| Name | Table | Column(s) | Purpose |
| :--- | :--- | :--- | :--- |
| `idx_sources_request_id` | `sources` | `request_id` | Fetch all sources for a run |
| `idx_steps_request_id` | `learning_steps` | `request_id` | Fetch all steps for a run |
| `idx_agent_memory_key` | `agent_memory` | `key` | Prefix and contains lookups from `recall_memory` |
| `idx_agent_memory_type` | `agent_memory` | `memory_type` | Filter by memory category |
| `idx_agent_episodes_task` | `agent_episodes` | `task` | Lookup by task label |
| `idx_agent_episodes_type` | `agent_episodes` | `task_type` | Lookup by task category |

### 4.8 JSON-Blob Columns

Seven columns store serialised JSON. `SQLiteStore._row_to_dict` deserialises them on every read through `_json_loads_safe`, which returns the supplied default when the stored value is missing, empty, or unparseable.

| Table | Column | Default when unparseable |
| :--- | :--- | :--- |
| `runs` | `payload` | `{}` |
| `agent_runs` | `payload` | `{}` |
| `agent_episodes` | `payload` | `{}` |
| `sources` | `metadata` | `{}` |
| `agent_memory` | `metadata` | `{}` |
| `agent_memory` | `embedding` | `[]` |
| `learning_steps` | `resources` | `[]` |
| `agent_episodes` | `actions_taken` | `[]` |
| `agent_episodes` | `errors` | `[]` |
| `agent_episodes` | `warnings` | `[]` |

The `resources` column stores a compact projection of each `RankedSource` produced by `SQLiteStore._serialize_resources`: `source_id`, `title`, `url`, `platform`, `source_type`, `difficulty`, `rank`, `score`, `confidence`. The full `RankedSource` records remain inside `sources` for the same run.

---

## 5. Schema Evolution

The database self-heals at runtime. Two mechanisms cooperate inside `_ensure_schema_sync`, both executed under the store's `RLock` before every write and on `initialize()`.

**Create-if-missing.** `connection.executescript(_SCHEMA)` runs on every invocation. All `CREATE TABLE` and `CREATE INDEX` statements use `IF NOT EXISTS`, so re-running against an existing database is a no-op.

**Add-missing-column.** After the `executescript`, the store iterates `_COLUMN_DECLARATIONS` — a `dict[str, list[tuple[str, str]]]` mapping each table to a list of `(column_name, SQL type)` pairs. For each pair, `_ensure_column` runs `PRAGMA table_info(<table>)`, extracts the set of existing column names, and when the declared column is absent issues:

```sql
ALTER TABLE <table> ADD COLUMN <column> <declaration>
```

A failure on any single column is logged at warning level and does not abort the migration. The commit runs after the full iteration, so a partially applied migration is retried on the next write.

**Consequences.**

- Adding a field to a Pydantic model requires only an entry in `_COLUMN_DECLARATIONS` and, when the field should appear in `SELECT *` readers, a matching column in the `CREATE TABLE` statement.
- Removing a column from the model leaves the historical column in place; no code path drops it.
- Databases produced by older versions remain readable; missing columns read as `NULL` and, for JSON blobs, as the default returned by `_json_loads_safe`.

---

## 6. Output Artifact Shape

The JSON file written to `output/json/<slug>_<timestamp>.json` is the dictionary returned by `ResearchPipeline._state_payload`, which combines two sources: `_manual_state_payload` (the state fields) and a set of metadata keys computed after ranking. `ResearchPipeline._save_outputs` serialises the resulting dictionary with `json.dumps(..., indent=2, ensure_ascii=False, default=str)`.

**Top-level keys.**

| Key | Type | Source |
| :--- | :--- | :--- |
| `request_id` | `str` | `state.request_id` |
| `status` | `str` | `status.value` |
| `query` | `object \| null` | `state.query.model_dump(mode="json")` |
| `corrected_topic` | `str` | State field |
| `primary_concept` | `str` | State field |
| `keywords` | `list[str]` | State field |
| `expanded_queries` | `list[str]` | State field |
| `sources` | `list[object]` | Per-source model dumps |
| `ranked_sources` | `list[object]` | Per-ranked model dumps |
| `source_summaries` | `list[object]` | Summary dumps |
| `learning_path` | `object \| null` | Path model dump |
| `enhanced_learning_path` | `object \| null` | Enhanced path dump |
| `errors` | `list[str]` | State field |
| `warnings` | `list[str]` | State field |
| `saved_files` | `object` | Map of artifact kind to file path |
| `rag_documents_indexed` | `int` | State field |
| `latency_ms` | `float` | State field |
| `target_domains` | `list[str]` | Metadata |
| `target_formats` | `list[str]` | Metadata |
| `domain_confidence` | `float` | Metadata |
| `detected_level` | `str` | Metadata |
| `domain_routed` | `bool` | Metadata |
| `domain_expanded` | `bool` | Metadata |
| `domain_platforms` | `list[str]` | Metadata |
| `source_selection_reasons` | `list[object]` | Metadata |
| `quality_guards` | `object` | Metadata |
| `quality_gate_passed` | `bool` | Metadata |

**Example skeleton.**

```json
{
  "request_id": "8c0f3c5a-1e2b-4c7d-9f1a-2b3c4d5e6f70",
  "status": "success",
  "query": {
    "topic": "dense retrieval methods",
    "goal": "learn from basics to advanced",
    "level": "beginner to advanced",
    "max_results": 20,
    "platforms": [],
    "source_types": [],
    "target_domains": ["computer_science"],
    "domain_confidence": 0.42,
    "level_profile": "balanced"
  },
  "corrected_topic": "dense retrieval methods",
  "primary_concept": "dense retrieval",
  "keywords": ["retrieval", "embeddings", "neural"],
  "expanded_queries": ["dense retrieval survey", "dense passage retrieval github"],
  "sources": [
    {
      "source_id": "arxiv:2004.04906",
      "title": "Dense Passage Retrieval for Open-Domain Question Answering",
      "url": "https://arxiv.org/abs/2004.04906",
      "platform": "arxiv",
      "source_type": "research_paper",
      "abstract": "…",
      "authors": ["…"],
      "year": 2020,
      "citation_count": 4821,
      "difficulty": "advanced",
      "metadata": {}
    }
  ],
  "ranked_sources": [
    {
      "source": { "source_id": "arxiv:2004.04906", "…": "…" },
      "rank": 1,
      "score": 0.8712,
      "confidence": 0.9,
      "reason": "heuristic=0.87 consensus=agree"
    }
  ],
  "source_summaries": [
    {
      "source_id": "arxiv:2004.04906",
      "title": "Dense Passage Retrieval for Open-Domain Question Answering",
      "summary": "…",
      "difficulty": "advanced",
      "why_useful": "…",
      "key_topics": ["dual-encoder", "in-batch negatives"]
    }
  ],
  "learning_path": {
    "topic": "dense retrieval methods",
    "level": "beginner to advanced",
    "goal": "learn from basics to advanced",
    "steps": [
      {
        "step": 1,
        "title": "Foundations",
        "objective": "…",
        "estimated_minutes": 45,
        "resources": [ { "source": { "…": "…" }, "rank": 1, "score": 0.87 } ]
      }
    ],
    "created_at": "2026-12-13T10:00:00Z"
  },
  "enhanced_learning_path": null,
  "errors": [],
  "warnings": [],
  "saved_files": {
    "json": "output/json/dense_retrieval_methods_20261213_100000.json",
    "markdown": "output/markdown/dense_retrieval_methods_20261213_100000.md",
    "html": "output/reports/dense_retrieval_methods_20261213_100000.html",
    "sqlite": "data/research_agent.db"
  },
  "rag_documents_indexed": 0,
  "latency_ms": 4321.5,
  "target_domains": ["computer_science"],
  "target_formats": ["documentation", "research_paper"],
  "domain_confidence": 0.42,
  "detected_level": "balanced",
  "domain_routed": true,
  "domain_expanded": false,
  "domain_platforms": ["arxiv", "github", "huggingface"],
  "source_selection_reasons": [
    {
      "source_id": "arxiv:2004.04906",
      "title": "Dense Passage Retrieval for Open-Domain Question Answering",
      "url": "https://arxiv.org/abs/2004.04906",
      "platform": "arxiv",
      "source_type": "research_paper",
      "difficulty": "advanced",
      "score": 0.8712,
      "confidence": 0.9,
      "detected_level": "balanced",
      "target_domains": ["computer_science"],
      "selection_reason": "Domain routing selected sources for computer_science; score=0.871; confidence=0.900"
    }
  ],
  "quality_guards": {
    "passed": true,
    "critical_failures": [],
    "warnings": [],
    "checks": {
      "beginner_request": false,
      "sources_found": 42,
      "ranked_sources": 18,
      "domain_confidence": 0.42,
      "detected_level": "balanced",
      "target_domains": ["computer_science"],
      "beginner_friendly_sources": 6,
      "relevant_sources": 14
    }
  },
  "quality_gate_passed": true
}
```

The `saved_files` object contains absolute file paths at write time. Paths remain valid only on the machine that produced the run.

---

## 7. Out of Scope

The following are not covered by this document and are documented elsewhere:

- **`data/vector_store.db` schema and FTS5 tables.** The parent-document table, chunk table, FTS5 index, and packed float-blob embeddings are defined in `rag/vector_store.py` and documented in the retrieval reference (`docs/retrieval.md`, doc 13).
- **LLM prompt templates and message structures.** Covered in the providers reference (`docs/providers.md`, doc 12).
- **Configuration file schemas.** Covered in the configuration reference (`docs/configuration.md`, doc 07).
- **Per-client platform response shapes.** Covered in the sources reference (`docs/sources.md`, doc 11).

---

## 8. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/architecture.md](architecture.md) | Eight-layer map, module inventory, runtime flow, and event bus contract |
| [docs/pipeline.md](pipeline.md) | Per-stage contract for the deterministic pipeline |
| [docs/configuration.md](configuration.md) | Precedence order, every YAML file, environment variables, modes |
| [docs/sources.md](sources.md) | Base client contract and every platform client |
| [docs/retrieval.md](retrieval.md) | Vector store schema, hybrid retrieval, catalog mode |
| [docs/providers.md](providers.md) | Provider manager, router, ensemble, aggregator, guardrails |
| [docs/agent.md](agent.md) | Controller, loop, planner, memory, tools |
