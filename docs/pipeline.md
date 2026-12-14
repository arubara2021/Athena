# ATHENA Research Pipeline

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Reference |
| Target Audience | Contributors, integrators, operators |
| Last Updated | 2026-12-13 |
| Status | Current |

---

## Table of Contents

- [ATHENA Research Pipeline](#athena-research-pipeline)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. Pipeline Overview](#2-pipeline-overview)
  - [3. Stage Reference](#3-stage-reference)
    - [3.1 Query Understanding and Expansion](#31-query-understanding-and-expansion)
    - [3.2 Domain Selection and Platform Filtering](#32-domain-selection-and-platform-filtering)
    - [3.3 Source Fetching](#33-source-fetching)
    - [3.4 Normalization](#34-normalization)
    - [3.5 Deduplication](#35-deduplication)
    - [3.6 Difficulty Classification (First Pass)](#36-difficulty-classification-first-pass)
    - [3.7 Validation](#37-validation)
    - [3.8 LLM Relevance Filter](#38-llm-relevance-filter)
    - [3.9 Diversity Selection](#39-diversity-selection)
    - [3.10 Heuristic Scoring](#310-heuristic-scoring)
    - [3.11 Relevance and Topic Gates](#311-relevance-and-topic-gates)
    - [3.12 Consensus Ranking](#312-consensus-ranking)
    - [3.13 Quality Floor and Beginner Rescue](#313-quality-floor-and-beginner-rescue)
    - [3.14 Summarization](#314-summarization)
    - [3.15 Learning Path Construction](#315-learning-path-construction)
    - [3.16 Path Enhancement](#316-path-enhancement)
    - [3.17 RAG Indexing](#317-rag-indexing)
    - [3.18 Persistence](#318-persistence)
  - [4. Mode Overrides](#4-mode-overrides)
  - [5. Parallel Execution](#5-parallel-execution)
  - [6. Quality Guards](#6-quality-guards)
    - [6.1 Critical failures](#61-critical-failures)
    - [6.2 Warnings](#62-warnings)
    - [6.3 Relevance and beginner-friendliness checks](#63-relevance-and-beginner-friendliness-checks)
  - [7. Source Selection Reasoning](#7-source-selection-reasoning)
  - [8. Persistence Order](#8-persistence-order)
  - [9. Funnel Shrinkage](#9-funnel-shrinkage)
  - [10. Related Documents](#10-related-documents)

---

## 1. Purpose and Scope

This document describes the deterministic pipeline that turns a natural-language learning goal into a ranked source list and a structured learning path. It covers every stage from query understanding through persistence, the exact input and output of each stage, the timeouts that bound each stage, and the fallback each stage uses when its primary mechanism fails.

The pipeline is invoked by `ResearchPipeline.run(query, mode)`. The pipeline itself runs one pass. Loop iteration and re-planning live in the autonomous controller layer, not in this pipeline. See [docs/agent.md](agent.md) for the controller.

This document does not cover the internal implementation of the LLM providers (see [docs/providers.md](providers.md)), the details of individual platform clients (see [docs/sources.md](sources.md)), or the vector store schema (see [docs/retrieval.md](retrieval.md)).

---

## 2. Pipeline Overview

The pipeline runs a fixed sequence of stages. Every stage is bounded by its own timeout and its own fallback. A failure in one stage is recorded as a warning or an error on the run state and does not stop the remaining stages. Two stages run in parallel. Two quality gates sit between heuristic scoring and consensus ranking; if either gate would starve the pool, the gate rescues the highest-scoring dropped sources back into the pool.

```mermaid
flowchart TD
    A[Query Understanding and Expansion] --> B[Domain Selection]
    B --> C[Source Fetching]
    C --> D[Normalization]
    D --> E[Deduplication]
    E --> F[Difficulty Classification]
    F --> G[Validation]
    G --> H{Deep mode and LLM relevance enabled?}
    H -- Yes --> I[LLM Relevance Filter]
    H -- No --> J[Diversity Selection]
    I --> J
    J --> K[Heuristic Scoring]
    K --> L[Relevance Gate]
    L --> M[Topic Presence Gate]
    M --> N{LLM ranking allowed?}
    N -- No --> P[Heuristic order, quality floor, rescue]
    N -- Yes --> O[Consensus Ranking]
    O -- LLM fails --> P
    O --> Q[Quality Floor and Beginner Rescue]
    P --> R
    Q --> R{Parallel: Summarization + Learning Path}
    R --> S[Path Enhancement if deep]
    S --> T[RAG Indexing if enabled]
    T --> U[Persistence]
    U --> V[Episode Memory]
```

The full rendered version of this diagram is at [docs/assets/pipeline.svg](assets/pipeline.svg).

**Stage ordering is fixed.** No stage reorders. The pipeline always executes the same sequence. Mode configuration can skip optional sub-stages (ranking LLM, path LLM), but the fixed stages always run.

---

## 3. Stage Reference

Each stage lists its input, its output, its timeout, its error handling, and its fallback.

### 3.1 Query Understanding and Expansion

**Where it runs.** Inside `SearchOrchestrator.run`, driven by `QueryExpander.expand` which wraps `QueryIntelligence.analyze`.

**Input.** `SearchQuerySchema` populated with the raw topic, goal, level, and optional platform and source-type filters.

**Output.** `QueryExpansionResult` with:
- `queries` — the expanded query variants
- `corrected_topic` — spelling and wording corrected
- `primary_concept` — the one concept the query is about
- `keywords` — extracted keywords
- `intent` — detected intent (`learn`, `research`, `compare`, `implement`, `troubleshoot`, `explore`)
- `detected_level` — inferred learner level
- `short_search_queries` — shorter query variants
- `level_profile` — one of `beginner`, `mixed`, `advanced`, `balanced`
- `beginner_ratio` — desired share of beginner sources
- `min_beginner_sources` — minimum beginner source count
- `exclude_research_platforms` — drop research-only platforms
- `preserve_tokens` — tokens that must survive in every query

**Timeout.** No stage-level timeout. `QueryIntelligence` uses its own LLM timeout when the LLM-assisted path runs (30 seconds per `settings.yaml` `query_intelligence.timeout_seconds`).

**Errors.** Exceptions are caught inside `SearchOrchestrator.run`. The error is recorded as `query_expansion_failed: <reason>` in `result.errors`. The expander output is discarded.

**Fallback.** `expanded_queries` falls back to `[raw_topic]`. All other fields reset to their defaults. The pipeline continues with the raw topic.

---

### 3.2 Domain Selection and Platform Filtering

**Where it runs.** Inside `SearchOrchestrator.run` after expansion, via `_select_domain_platforms` and the beginner-platform augmentation that follows.

**Input.** The expanded query and the query's `platforms` and `source_types` fields.

**Output.** A list of platform names for the fetch stage, plus metadata: `target_domains`, `target_formats`, `domain_confidence`, `domain_routed`, `domain_platforms`.

**Logic in short.**
- If the caller supplied explicit platforms and `respect_explicit_platforms` is true, those platforms are used and domain routing is disabled.
- Otherwise, the domain registry resolves `target_domains` to platform lists. Domains classified as `education` or `general` are dropped from the subject-domain list because they are intent domains, not subject domains.
- If confidence is below `min_confidence`, universal platforms are added.
- Platforms are filtered by the query's source types.
- If the level profile is `beginner`, `mixed`, or `balanced`, eight beginner platforms are appended if missing: `wikipedia`, `wikibooks`, `wikiversity`, `openstax`, `libretexts`, `mit_ocw`, `open_library`, `internet_archive`.

**Timeout.** None at this stage.

**Errors.** Any exception in registry lookup is caught. Domain routing returns `False` and the pipeline proceeds without domain routing.

**Fallback.** No target domains → domain routing disabled → the fetcher's default pool is used.

---

### 3.3 Source Fetching

**Where it runs.** `SourceFetcher.fetch`.

**Input.** Expanded queries, platform list, maximum results, domain hint, mode.

**Output.** A flat list of `Source` objects from every platform, tagged with metadata keys `matched_query` and `fetched_platform`. A fetch report is captured at `last_fetch_report`.

**Concurrency.** Bounded by an `asyncio.Semaphore` sized to the mode's concurrency parameter (default 6, range 1 to 16). Every platform query is a separate task.

**Per-request timeout.** Clamped between 5 and 60 seconds based on `mode_config["search_timeout_seconds"]`: 10 for fast, 12 for balanced, 20 for deep.

**Errors.** Each platform query is wrapped in `run_with_timeout`. Timeouts and network errors are recorded per platform in the outcome map. Rate-limit errors (HTTP 429) also mark the platform degraded through `PlatformHealthTracker` for 60 seconds. If a client raises a `BaseHTTPClient` error or is missing its `search` method, the client is marked broken for the rest of the run.

**Fallback.** Three nested fallbacks run in order:
1. **Domain expansion.** If domain routing was active and fewer than the mode's `min_sources` were returned, the domain registry is asked for additional platforms (with fallback domains included and universal platforms enabled). A second fetch runs against those.
2. **Universal platform expansion.** If still below `min_sources` and `use_universal_when_low_sources` is set, universal platforms are fetched.
3. **Keyless fallback.** If still below `min_sources` and below `min_sources_before_fallback`, the keyless fallback platform list from `constants.DEFAULT_KEYLESS_FALLBACK_PLATFORMS` is queried for any platforms not yet tried.

If every fallback produces nothing, the fetcher returns an empty list. The pipeline continues; quality guards will handle the empty case later.

---

### 3.4 Normalization

**Where it runs.** `SourceNormalizer.normalize_sources`.

**Input.** The raw source list from the fetcher.

**Output.** A cleaned list. Each surviving source has:
- `title` cleaned with `clean_text` (minimum 3 characters)
- `url` normalized and validated
- `platform` and `source_type` coerced to enums
- `abstract` truncated to 2000 characters
- `authors` deduplicated, capped at 50
- `year` validated (0 to 2100)
- `citation_count` validated (non-negative)
- `metadata` sanitized to 20 keys, three levels deep
- `source_id` computed as a stable hash of platform, URL fingerprint, and normalized title

**Timeout.** None.

**Errors.** Each source is normalized independently. Any exception (invalid enum value, invalid URL, malformed metadata) drops that source and logs a warning. The rest proceed.

**Fallback.** None. A source that fails normalization does not enter the pipeline.

---

### 3.5 Deduplication

**Where it runs.** `SourceDeduplicator.deduplicate`.

**Input.** The normalized source list.

**Output.** A deduplicated list. Each source appears once.

**Matching order.** Deduplication tries three match tiers in order:
1. **arXiv identifier.** Extracted from metadata or URL. If two sources share the same arXiv ID, they are the same paper.
2. **DOI.** Extracted from metadata or URL. If two sources share the same DOI, they are the same paper.
3. **Normalized title.** For papers only, exact normalized-title matches merge. Then fuzzy title matching runs within 3-character prefix buckets and between neighboring buckets. Fuzzy threshold is 0.85 (via `rapidfuzz` when available, `SequenceMatcher` otherwise).

**Merging.** Within a match group, the source with the highest quality score is kept as the primary. Quality is a weighted sum: abstract length, citation count, author count, year presence, code presence, GitHub stars, Hugging Face downloads, PDF availability, and platform priority. The merge combines authors, picks the longer abstract, takes the highest citation count, sets `has_code` to true if any source has it, fills in year and published date, and merges metadata. Alternate URLs are recorded under `metadata.alternate_urls`.

**Timeout.** None.

**Errors.** A merge failure logs a warning and uses the primary source unchanged.

**Fallback.** None. Sources that are neither grouped nor deduplicated pass through.

---

### 3.6 Difficulty Classification (First Pass)

**Where it runs.** Inside `SearchOrchestrator.run` via `DifficultyClassifier.classify_sources`.

**Input.** The deduplicated source list and the resolved learner level.

**Output.** The same list with each `Source.difficulty` set to `beginner`, `intermediate`, or `advanced`. Each source's metadata gains `classifier_confidence`, `classifier_treatment`, `classifier_topic`, `classifier_metadata`, `classifier_prior`, and `classifier_signals`.

**Scoring.** Three components are combined:
- **Treatment** (weight 0.55) — how the source presents its material. Beginner markers, advanced markers, academic prose patterns, beginner prose patterns, second-person density, formal notation density, reference density, and mean sentence length all adjust the score.
- **Topic** (weight 0.35) — technical term density, compound noun density, named entity density, and title notation density.
- **Metadata** (weight 0.10) — publisher markers, citation count, DOI presence.
- **Prior** — a platform and source-type offset, capped at ±0.15.

The combined score maps to a difficulty using thresholds `beginner_threshold = 0.35` and `advanced_threshold = 0.65`.

**Title promotion.** After scoring, the title is inspected. A title starting with `advanced`, `graduate`, or `postgraduate` forces advanced. An advanced-qualifier word (`mechanism`, `theory`, `analysis`, `applications`, and others) combined with an advanced-word forces advanced. A beginner phrase (`introduction to`, `fundamentals of`, `for beginners`, and others) forces beginner unless the title also contains an advanced-word. An advanced-word alone forces intermediate.

**Distribution guard.** When the request level contains `beginner` and more than 50 percent of sources are classified as advanced, the guard demotes the lowest-treatment advanced sources to intermediate, and the lowest-treatment-and-topic intermediate sources to beginner. This is a balance correction, not a re-scoring.

**Timeout.** None.

**Errors.** A per-source classification failure logs a warning and keeps the source's original difficulty.

**Fallback.** None. A source that cannot be classified keeps whatever difficulty it had.

---

### 3.7 Validation

**Where it runs.** `SourceValidator.validate_sources`.

**Input.** The classified source list, the query, and a `QueryProfile` built from the query.

**Output.** The surviving source list, each source annotated with `validator_relevance`, `validator_vector`, `validator_level_profile`, `validator_has_abbreviation`, `validator_beginner_safe`, and `validator_advanced_signal`.

**Two thresholds.** `strict = 0.30`, `relaxed = 0.12`. Strict is tried first.

**Per-source checks (all tiers).** Structural checks run first. The source is dropped if any of these fail:
- title shorter than 3 characters or longer than 500
- title contains `this paper has been withdrawn`, is `withdrawn`, or is `retracted`
- URL missing or invalid
- platform or source-type not a valid enum
- abstract longer than 5000 characters
- year outside 0 to 2100
- negative citation count
- non-dict metadata

**Strict-tier checks.** After structural checks pass, the source must pass `passes_concept_presence_gate` and `passes_title_fingerprint_gate`. For beginner requests, advanced sources are also dropped. Then `source_relevance_vector` is computed and the final score must meet the threshold.

**Concept presence gate.** At least one concept token must appear in the title or the first 400 characters of the abstract, with fuzzy matching allowed.

**Title fingerprint gate.** The source title is tokenized and compared against the user's typed tokens, the concept fingerprint, and any abbreviation tokens. Required overlap scales with query length.

**Relevance score.** A weighted combination of five signals: phrase position (0.30), fingerprint overlap (0.25), token density (0.15), token proximity (0.15), and content concentration (0.15).

**Timeout.** None.

**Errors.** A per-source validation exception logs a warning and drops the source.

**Fallback chain.** If strict drops every source, the orchestrator retries with `strict=False`. If lenient also drops everything, the orchestrator retries with `query=None, strict=False, profile=None` — the fully relaxed pass.

---

### 3.8 LLM Relevance Filter

**Where it runs.** Inside `SearchOrchestrator.run` via `LLMRelevanceFilter.filter_sources`.

**Status.** Gated on `llm_relevance.enabled` AND `resolved_mode == constants.MODE_DEEP`. Because the pipeline invokes the search orchestrator without a mode argument, the orchestrator resolves mode to `balanced` (see section 4). The filter therefore **does not run** on the shipped call path, even when `--mode deep` is passed at the CLI. It runs only when the search orchestrator is invoked directly with `mode="deep"`.

**When it runs.** The filter batches sources and asks a fast-tier model to judge each one. Each decision is `yes`, `no`, or `maybe` for relevance, plus a difficulty label and a short reason. Sources marked `no` are dropped. Sources marked `maybe` are kept. Obvious junk sources (bibliographies, disambiguation pages, empty abstracts with generic titles) are dropped before the LLM call.

**Rescue.** After filtering, if the pool is below a mode-dependent target (5 for fast, 8 for balanced, 10 for deep), the highest-scoring dropped sources are added back.

**Timeout.** Handled by the LLM provider manager.

**Errors.** Exceptions are caught and the pre-filter list is kept unchanged. A trace event `search_llm_relevance_failed` records the failure.

**Fallback.** Return the pre-filter list unchanged.

---

### 3.9 Diversity Selection

**Where it runs.** Inside `SearchOrchestrator.run` via `_select_with_diversity`.

**Input.** The validated source list, the maximum results, and the level profile.

**Output.** The final source list for the pipeline.

**Logic.**
- If the input length is at or below `max_results`, the entire list is returned.
- If the level profile is `mixed`, `beginner`, or `balanced` and `beginner_ratio > 0`, sources are split into beginner/intermediate and advanced pools. A target beginner count is computed as `max(min_beginner_sources, round(limit * beginner_ratio))`. Beginner sources are selected first, then advanced, then any remaining sources fill up to `max_results`.
- Otherwise, a platform-balanced selection runs: each platform contributes up to `limit / distinct_platform_count` sources first, then remaining sources fill up to `max_results`.

**Timeout.** None.

**Errors.** No dedicated error handling; exceptions propagate to the orchestrator's outer handler.

**Fallback.** None.

---

### 3.10 Heuristic Scoring

**Where it runs.** `HeuristicScorer.score_sources` inside `ConsensusRanker.rank`.

**Input.** The validated source list, the query, and the resolved level.

**Output.** A `RankedSource` list ordered by score descending.

**Scoring.** Eight weighted dimensions are combined:

| Dimension | Weight | Signal |
| :--- | ----: | :--- |
| relevance | 0.42 | BM25 over the candidate corpus, with token-overlap fallback when the corpus is very small |
| authority | 0.12 | Per-platform trust score (arxiv 0.95, wikipedia 0.82, web 0.58, and so on) |
| type_quality | 0.10 | Per-source-type score (research_paper 0.92, blog 0.55, and so on) |
| impact | 0.10 | Log-scaled citations, stars, or downloads |
| recency | 0.08 | Exponential decay from the current year |
| content | 0.08 | Abstract length, summary presence, metadata breadth, code presence |
| support | 0.05 | Code availability, PDF link, DOI, open-access flag |
| authors | 0.05 | Author count |

**Alignment adjustment.** A learner-alignment adjustment of up to ±0.30 is added based on difficulty, source type, platform, and readability. Beginner requests boost beginner sources and penalise advanced research papers. Advanced requests do the reverse. Mixed requests receive a compressed version of both.

**Level penalty.** After alignment, an additional multiplication applies when the request is clearly single-level. A beginner request multiplies an advanced source's score by 0.2. An advanced request multiplies a beginner source's score by 0.5. Range requests (`beginner to advanced`) are exempt.

**Timeout.** None.

**Errors.** Per-source scoring errors log a warning and skip the source.

**Fallback.** None. Heuristic scoring always produces an ordered list.

---

### 3.11 Relevance and Topic Gates

**Where they run.** Inside `ConsensusRanker.rank` after heuristic scoring and before any LLM call.

**Purpose.** Two gates sit between heuristic scoring and the consensus step. They prevent the LLM from being asked to rank sources that are structurally off-topic.

**Relevance gate.** For each source, the heuristic relevance factor is computed. The gate computes `effective_floor = max(best_relevance * retention_ratio, absolute_floor)`. Sources at or above the floor are kept. The retention ratio is tightened as the query's concept token set grows: five or more tokens tighten to 0.20, four tokens to 0.25, three tokens to 0.30, otherwise 0.35.

**Topic presence gate.** Each source's text (title, abstract, summary, metadata) is tokenised. For each concept token in the query, the gate counts matches with fuzzy tolerance. A source passes when it meets both a minimum overlap and a title-head position score. Title-head position means the concept tokens appear in the first 70 percent of title words, with a floor of two words. Either the overlap threshold or the coverage threshold, combined with a passing position score, keeps the source.

**Rescue on both gates.** If the passed list drops below three sources, the highest-scoring dropped sources are added back until the count reaches three. A trace event records the rescue.

**Timeout.** None.

**Errors.** No dedicated error handling. Any exception propagates to the caller.

**Fallback.** If the relevance gate returns an empty list, the pre-gate heuristic list is used instead. The topic presence gate has the same rescue path.

---

### 3.12 Consensus Ranking

**Where it runs.** Inside `ConsensusRanker.rank` after the gates.

**Gate.** Consensus runs only when the mode's `skip_ranking_llm` is false AND there is more than one source. Fast mode sets `skip_ranking_llm = true` and skips this stage entirely. Balanced and deep modes run it.

**Model selection.** `choose_models_for_task("ranking", limit=...)` returns the models to call. In fast and balanced modes the limit is 1 (single-model ranking). In deep mode the limit is `max_models` from the ranking configuration.

**Candidate set.** The top N sources by heuristic rank are sent. N is the mode's `top_n` in single-model mode (10 for fast, 15 for balanced, 20 for deep) and `max_llm_sources` otherwise.

**Prompt.** The prompt is built by `build_source_ranking_prompt`. Three additional blocks are appended: a strict requirement that every input source appears in the output, level-alignment rules that force beginner material to outrank advanced research for beginner requests, and topic-alignment rules that penalise tangential sources. Off-topic sources are instructed to be scored below `min_llm_score = 0.15`.

**Ensemble.** In single-model mode, `EnsembleEngine.run` dispatches the prompt once. The first successful vote's output is parsed. In multi-model mode, `ConsensusAggregator.aggregate` runs after `EnsembleEngine.run` and reconciles the votes. If the aggregator picks a final output whose alignment score is more than 0.10 below the best individual vote's alignment score, the best vote replaces the aggregator's pick.

**Parsing.** The parser accepts either a raw JSON string, a dict with a `rankings` key, or a dict where some key maps to a list. A truncated JSON response is repaired with `parse_truncated_json_object`. Each entry must have `source_id`, `score`, and `confidence` (0.0 to 1.0, or 0 to 100 scaled down). Missing scores default to 0.5. Duplicate `source_id` values are ignored.

**Score filter.** Parsed rankings below `min_llm_score` (0.15) are dropped. If every parsed ranking is dropped, the pipeline falls back to heuristic order.

**Merge.** Parsed rankings are placed first. Any heuristic-ranked source not already present is appended. The list is renumbered.

**Alignment.** `_enforce_alignment` applies credibility penalties (fringe language markers multiply the score by 0.35 to 0.75) and re-sorts by beginner or advanced band when the query is single-level.

**Timeout.** Not bounded at the consensus ranker level. Each provider call runs under the LLM provider manager's timeout (45 seconds by default).

**Errors.** Any exception in model selection, ensemble dispatch, aggregation, or parsing emits a `ranking_fallback` trace event with the reason and returns the heuristic list. The pipeline caller sees no exception.

**Fallback chain.**
1. No models available → heuristic order.
2. Ensemble returns `None` → heuristic order.
3. Consensus returns `None` → heuristic order.
4. Parsed rankings empty → heuristic order.
5. All parsed rankings rejected by score filter → heuristic order.
6. Any exception → heuristic order.

---

### 3.13 Quality Floor and Beginner Rescue

**Where it runs.** Inside `ConsensusRanker.rank` via `_finalize_quality`, applied to whatever ranking the previous step produced (LLM or heuristic).

**Quality floor.** Sorted rankings are filtered by `dynamic_floor = max(min_score, best_score * band_ratio)`. The defaults are `min_score = 0.10`, `band_ratio = 0.35`, `min_sources = 3`. If the kept list is below three sources, the top three sources are kept regardless of the floor. A trace event records the rescue.

**Beginner rescue.** If the request is beginner or mixed and no beginner source is present after the floor, the highest-scoring dropped beginner sources are added back. Each candidate must meet `min_relevance` (0.15) and `min_score_ratio` (0.55 of the best current score). Up to three rescues are added by default; mixed requests allow up to three. The rescued sources have their score floored to `min_acceptable = best_score * min_score_ratio`. A trace event records how many rescues came from each gate.

**Timeout.** None.

**Errors.** No dedicated error handling. The rescue is best-effort.

**Fallback.** None. If no rescues qualify, the ranked list is returned unchanged.

---

### 3.14 Summarization

**Where it runs.** `SourceSummarizer.summarize_sources`.

**Timing.** Runs in parallel with Learning Path Construction (section 3.15). Both are launched by `_summarize_and_build_path` in `ResearchPipeline`.

**Input.** The ranked source list, the query, and the mode.

**Output.** A list of `SourceSummary` entries. Each has `source_id`, `title`, `url`, `difficulty`, `summary`, `why_useful`, and `key_topics`.

**Mode limits.** The number of sources summarized is capped by `summarize_max`: 5 for fast, 10 for balanced, 20 for deep. Concurrency is 3 for fast and balanced, 4 for deep. The batch pause between summary waves is 0.0 for fast, 0.4 for balanced, 0.2 for deep.

**Per-source timeout.** Fast 15 seconds, balanced 25 seconds, deep 40 seconds.

**Errors.** A per-source exception falls back to `_heuristic_summary`, which uses the first 700 characters of the abstract as the summary, "Generated by pipeline fallback summarizer" as the why-useful, and an empty key-topics list.

**Fallback.** If the summarizer itself fails (constructor, method availability), the pipeline's `_fallback_summaries` produces the same simplified summaries across the first 20 ranked sources. The failure is recorded as a warning `source_summaries_failed: <reason>; using fallback summaries`.

---

### 3.15 Learning Path Construction

**Where it runs.** `LearningPathBuilder.build`.

**Timing.** Runs in parallel with Summarization (section 3.14).

**Input.** The ranked source list, the query, and the mode.

**Output.** A `LearningPath` with ordered `LearningStep` entries.

**Minimum steps.** Computed from the source count: fewer than 3 sources → 1 step, fewer than 6 → 3 steps, fewer than 12 → 4 steps, otherwise 5.

**Strategy.**
- Fast mode → heuristic path only. No LLM.
- Balanced mode → LLM fast-tier model, falling back to heuristic.
- Deep mode → LLM strong-tier model, falling back to heuristic.

**LLM call.** The model is selected via `get_fast_model_references` or `get_strong_model_references` (limit 1). The prompt asks for a JSON object with ordered steps, each with a title, an objective, estimated minutes, and a list of source IDs. The prompt tier is `compact`.

**LLM timeout.** Fast 20 seconds, strong 30 seconds.

**Response handling.** If the response looks truncated (token count above 98 percent of `max_tokens`, or unbalanced braces, or trailing comma or colon), the truncated-JSON repair runs. If parsing fails outright, the heuristic path is used.

**Resource validation.** LLM-selected resources below `MIN_STEP_RESOURCE_SCORE = 0.30` are swapped for higher-scoring unused sources whose difficulty band matches the step title. A step whose title contains `advanced` or `research` accepts advanced sources; a step whose title contains `foundation`, `basics`, or `intro` accepts beginner sources; other steps accept intermediate sources.

**Heuristic path structure.** When the LLM path is insufficient or unavailable, the heuristic builder constructs four canonical steps:
1. Foundations and Basics
2. Core Concepts
3. Applied Practice
4. Advanced Research

Empty steps are padded up to the minimum step count using unused sources, each tagged with a reason starting with `[padded]`.

**Alignment.** Steps are sorted by title band (beginner, intermediate, advanced) and difficulty score, then renumbered. Each step's objective is annotated with the domain list, the learner level, and the ordering guarantee (`basics -> core -> applied -> advanced`).

**Errors.** A failed LLM path emits `learning_path_llm_failed` and falls back to the heuristic path. A `None` return from the builder records a warning `learning_path_failed: <reason>`.

**Fallback.** Heuristic path. If that fails too, no path is produced and the pipeline continues without one.

---

### 3.16 Path Enhancement

**Where it runs.** `PathEnhancer.enhance` inside `ResearchPipeline._run_path_enhancement`.

**Gate.** Runs only when `resolved_mode != constants.MODE_FAST`. The fast mode configuration sets `enhance: "none"` but the code gate is the mode comparison, not the config value.

**Input.** The learning path, the ranked source list, the query, and the mode.

**Output.** An `EnhancedLearningPath` with per-step prerequisites, key concepts, and suggested projects.

**LLM call.** A fast-tier or strong-tier model reference is selected the same way as the path builder. `max_tokens` is 800 for fast, 1600 for strong (via `constants.ENHANCER_MAX_TOKENS`). The response is parsed into `StepEnhancement` entries keyed by step number.

**Fallback.** Heuristic enhancement based on source titles and difficulty bands. If heuristic enhancement fails, the original learning path is kept and no enhancement is written.

**Errors.** Any exception is recorded as `path_enhancement_failed: <reason>` in warnings. The un-enhanced path is kept.

---

### 3.17 RAG Indexing

**Where it runs.** `ResearchPipeline._run_rag_indexing`.

**Gate.** Runs only when `self._enable_rag` is true (set at pipeline construction) AND `state.ranked_sources` is non-empty.

**Input.** The ranked source list and the run's request ID.

**Output.** Embeddings stored in `data/vector_store.db`. The count is recorded in `state.rag_documents_indexed`.

**Indexing mode.** The `Embedder` decides whether chunked indexing is enabled. If enabled, `_index_with_chunks` builds parent embeddings and chunk embeddings. If chunk embeddings come back empty, the code falls back to parent-only indexing. If chunked indexing raises an exception and `chunk_config["fail_open"]` is true, the exception is logged and the code falls back to parent-only. If `fallback_to_parent` is false, the run continues without indexing.

**Timeout.** None per source; embedding calls use the embedder's own retry and timeout settings.

**Errors.** Any exception is recorded as `rag_indexing_failed: <reason>` in warnings. The pipeline continues.

**Fallback.** Parent-only indexing. If even that fails, no indexing happens.

---

### 3.18 Persistence

**Where it runs.** `ResearchPipeline._save_outputs` (four artifacts) and `ResearchPipeline._save_memory` (one episode).

See section 8 for the full order.

---

## 4. Mode Overrides

Mode selection changes what the pipeline does at several stages. The three modes — `fast`, `balanced`, and `deep` — are preset parameter bundles. The pipeline itself always runs one pass; iteration counts in the mode configuration are consumed by the agent controller.

| Parameter | Fast | Balanced | Deep |
| :--- | :--- | :--- | :--- |
| Ranking LLM (`skip_ranking_llm`) | skipped | runs | runs |
| Path LLM (`skip_path_llm`) | skipped | runs | runs |
| Path enhancement (code gate) | skipped | runs | runs |
| Summarization cap | 5 sources | 10 sources | 20 sources |
| Summarization concurrency | 3 | 3 | 4 |
| Summarization per-call timeout | 15 seconds | 25 seconds | 40 seconds |
| Path LLM timeout | 20 seconds (fast tier) | 30 seconds (strong tier) | 30 seconds (strong tier) |
| Fetch per-request timeout | 10 seconds | 12 seconds | 20 seconds |
| Fetch concurrency | 6 | 6 | 6 |
| Query variants cap | 2 | 3 | 5 |
| Ranking candidate cap (single) | 10 | 15 | 20 |
| Ranking candidate cap (multi) | — | — | `max_llm_sources` |
| RAG indexing (pipeline gate) | by `--rag` flag | by `--rag` flag | by `--rag` flag |
| RAG indexing (agent gate) | false | false | true |

**Note on mode propagation.** The pipeline invokes the search orchestrator with no mode argument: `self._search_orchestrator.search(state.query)`. The orchestrator resolves the empty mode to `balanced`. Fetch timeouts, query variant caps, and LLM relevance gating inside the orchestrator therefore run at balanced settings regardless of the CLI mode. Ranking, summarization, and path construction do receive the CLI mode as an argument and honour it.

The **effective** mode per stage:

| Stage | Receives CLI mode | Effective mode |
| :--- | :--- | :--- |
| Query expansion | no | balanced |
| Fetch | no | balanced |
| LLM relevance filter | no | balanced (gate is deep-only, so never fires) |
| Heuristic scoring | yes | CLI mode |
| Consensus ranking | yes | CLI mode |
| Summarization | yes | CLI mode |
| Learning path | yes | CLI mode |
| Path enhancement | yes (via mode gate) | CLI mode |
| RAG indexing | no (gated by constructor flag) | `enable_rag` |

**RAG indexing.** The mode's `enable_rag` value is a configuration hint for the CLI or agent layer. The pipeline itself indexes only when constructed with `enable_rag=True`.

---

## 5. Parallel Execution

One pair of stages runs in parallel.

```
_summarize_and_build_path
├── _run_source_summaries(state, mode)     ─┐
└── _run_learning_path(state, mode)        ─┴─  asyncio.gather(return_exceptions=True)
```

Both are launched as `asyncio.create_task` and awaited with `asyncio.gather(return_exceptions=True)`. An exception in either branch is caught by the gather and recorded as a warning on the state. Neither branch cancels the other.

**Ordering.** Summaries and the learning path do not depend on each other. Both consume `state.ranked_sources`. Neither modifies the other's output.

**Concurrency inside each branch.** Summaries are bounded by `summarize_concurrency`. Path construction is a single call to the LLM provider (or a single heuristic pass). Neither saturates the event loop.

**No other parallel stages.** Fetching is parallel at the platform level inside `SourceFetcher`, but that is within a single stage. Ranking, validation, and persistence are sequential.

---

## 6. Quality Guards

Quality guards run twice: once after ranking and before summarization, and once at the very end of the run before the final status is set. The same function `_evaluate_quality_guards` produces the report both times.

**Guard report shape.**

```json
{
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
}
```

### 6.1 Critical failures

A critical failure aborts the run. All sources, ranked sources, summaries, and learning paths are cleared, the state is marked `FAILED`, and persistence writes an empty artifact set.

| Failure | Trigger |
| :--- | :--- |
| `no_sources_found` | `state.sources` is empty AND `state.ranked_sources` is empty |
| `all_sources_off_topic` | Ranked sources exist, but zero are judged relevant to the primary concept |
| `no_beginner_sources_for_beginner_query` | The query is a beginner request (not a range request) and zero ranked sources are beginner-friendly |

### 6.2 Warnings

A warning does not abort the run. It is recorded on the state and appears in the artifact.

| Warning | Trigger |
| :--- | :--- |
| `no_beginner_sources_for_range_query` | The query is a range request (`beginner to advanced`) and zero ranked sources are beginner-friendly |
| `low_topic_relevance` | Fewer than 25 percent of ranked sources are relevant to the primary concept |
| `low_domain_confidence` | `domain_confidence` is below 0.20 |
| `learning_path_missing` | Ranked sources exist but no learning path was built |

### 6.3 Relevance and beginner-friendliness checks

**`_relevant_source`.** A source is relevant if its title, abstract, or metadata contains the primary concept, any keyword, or a fraction of the concept tokens after stopword removal. The threshold is one third of the meaningful tokens.

**`_beginner_friendly_source`.** A source is beginner-friendly if any of the following hold:
- `difficulty` is `beginner`
- `source_type` is `course`, `book`, `documentation`, or `video`
- `platform` is one of `openstax`, `libretexts`, `mit_ocw`, `wikiversity`, `wikibooks`, `wikipedia`, `open_library`, `internet_archive`
- `metadata.difficulty` is `beginner`

**`_is_beginner_request`.** A query is a beginner request if its `level_profile` is `beginner`, or its level, goal, or topic contains any of the markers `beginner`, `basics`, `basic`, `fundamentals`, `introduction`, `intro`, `tutorial`, `course`, `from scratch`, `step by step`. A query whose level contains both a beginner marker and an advanced marker is not a beginner request — it is a range request.

---

## 7. Source Selection Reasoning

For every ranked source in the top 20, `_source_selection_reasons` produces a reasoning entry that appears in the JSON payload and the HTML report.

**Entry fields.**

| Field | Content |
| :--- | :--- |
| `source_id` | Source identifier |
| `title` | Source title |
| `url` | Source URL |
| `platform` | Platform name |
| `source_type` | Source type |
| `difficulty` | Classified difficulty or `unknown` |
| `score` | Ranked score |
| `confidence` | Rater confidence |
| `detected_level` | Learner level inferred from the query |
| `target_domains` | Domains selected for the run |
| `selection_reason` | A concatenated human-readable explanation |

**How `selection_reason` is assembled.** Parts are joined with `; `. Each part contributes when the source exhibits the corresponding trait:
- `Domain routing selected sources for <domains>` — when domain routing was active
- `Beginner-friendly source` — when the source passes the beginner-friendliness check
- `Advanced source` — when difficulty is `advanced`
- `Educational format: <type>` — when source type is `course`, `book`, `documentation`, or `video`
- `Educational platform: <platform>` — when the platform is in the education set
- The base reason from the ranked source (`fallback_ranking`, `advanced_heuristic`, `level_aligned`, or the LLM's reason)
- `score=<float>` — the ranked score
- `confidence=<float>` — the rater confidence

If none of the above apply, the reason defaults to `Selected by heuristic/consensus ranking`.

---

## 8. Persistence Order

The pipeline writes five artifacts per run. Order is fixed.

| Step | Artifact | Path | Atomic | Failure mode |
| ---: | :--- | :--- | :--- | :--- |
| 1 | JSON | `output/json/<slug>_<timestamp>.json` | No | `json_save_failed` in errors |
| 2 | Markdown | `output/markdown/<slug>_<timestamp>.md` | No | `markdown_save_failed` in errors |
| 3 | HTML | `output/reports/<slug>_<timestamp>.html` | No | `html_save_failed` in errors |
| 4 | SQLite row | `data/research_agent.db` | Yes | `sqlite_save_failed` in errors |
| 5 | Episode | `data/research_agent.db` | Yes | `memory_save_failed` in warnings |

**Notes on atomicity.** Step 1 writes the JSON directly with `Path.write_text`. Steps 2 and 3 call the Markdown and HTML writers, which do their own atomic writes internally. Step 4 uses `SQLiteStore` inside a transaction. Step 5 is skipped when the run status is `FAILED`.

**JSON payload.** The payload is the dictionary returned by `_state_payload`, combining `_manual_state_payload` (the state fields) with the metadata block (`target_domains`, `target_formats`, `domain_confidence`, `detected_level`, `domain_routed`, `domain_expanded`, `domain_platforms`, `source_selection_reasons`, `quality_guards`, `quality_gate_passed`). The full schema is in [docs/data-model.md](data-model.md).

**Markdown generation.** The writer tries `MarkdownWriter.render_state(state)` first. If that produces nothing, the pipeline's `_render_markdown` fallback runs. The `_render_meta_sections` block — Domain Understanding, Quality Guards, and Source Selection Reasoning — is always appended on top of the rendered output, regardless of which path produced the base content.

**HTML generation.** Same pattern: `HTMLWriter.render_state(state)` first, then `_render_html` fallback. The HTML is fully self-contained — all CSS and JavaScript are inline. It supports a light/dark theme toggle persisted in `localStorage` and adapts to print.

**Episode memory.** After persistence, if the run did not fail, `_save_memory` writes a row to `agent_episodes` with `task_type = "pipeline"`. The episode records the request ID, topic, goal, level, status, a synthetic quality score, error and warning lists, and the pipeline payload counts. The quality score is computed from the presence of sources (0.25), ranked sources (0.25), summaries (0.20), a learning path (0.20), and an enhanced learning path (0.10).

---

## 9. Funnel Shrinkage

The number of sources visible to the reader at each stage is smaller than the number retrieved. The pipeline reports this shrinkage explicitly in the JSON artifact and in the Markdown and HTML reports. It is intended behaviour, not data loss.

**Stages reported.**

| Stage | Count field | Source |
| :--- | :--- | :--- |
| Retrieved | `source_count` | Length of `state.sources` after the search orchestrator returns |
| Ranked | `ranked_count` | Length of `state.ranked_sources` after consensus ranking |
| Summarized | `summary_count` | Length of `state.source_summaries` |
| Path used | `path_resource_count` | Sum of resources across all learning steps |

**Why each drop happens.**

- **Retrieved → Ranked.** The consensus ranker's relevance gate and topic presence gate drop sources between heuristic scoring and consensus ranking. The quality floor drops low-scoring sources after ranking. The beginner rescue adds some back. The net effect is usually a reduction. Sources that fail the relevance gate but pass the topic presence gate are kept; sources that fail both are dropped.

- **Ranked → Summarized.** The summarizer caps its output at `summarize_max` (5 for fast, 10 for balanced, 20 for deep). If more sources were ranked than the cap allows, only the cap is summarized.

- **Summarized → Path used.** Not every summary is placed on a learning step. The path builder assigns each source to at most one step and caps resources per step. Sources that are used in the ranked list but not placed on the path reduce the funnel at this stage.

**HTML auto-hint.** The HTML writer inspects the counts and inserts a hint line below the funnel:

| Condition | Hint |
| :--- | :--- |
| `retrieved > ranked` | "Relevance and topic-presence gates dropped N of M retrieved sources before ranking." |
| `retrieved == ranked` and `summarized < ranked` | "Summarizer capped output at M; N ranked sources were not summarized." |
| All counts equal | "No shrinkage: every stage kept the same number of items." |

The Markdown writer renders the same funnel as a table with a share column, without the explanatory hint.

---

## 10. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/architecture.md](architecture.md) | Eight-layer map, module inventory, runtime flow, error isolation, fallback chains |
| [docs/assets/pipeline.svg](assets/pipeline.svg) | Rendered pipeline diagram with stage gates and fallbacks |
| [docs/ranking.md](ranking.md) | Heuristic dimensions, gates, consensus, learning path construction |
| [docs/sources.md](sources.md) | Base client contract and every platform client |
| [docs/data-model.md](data-model.md) | Pydantic models, SQLite schema, output payload shape |
| [docs/configuration.md](configuration.md) | Precedence order, every YAML file, environment variables, modes |
| [docs/providers.md](providers.md) | Provider manager, router, ensemble, aggregator, guardrails |
| [docs/retrieval.md](retrieval.md) | Vector store, hybrid retrieval, catalog mode |
| [docs/agent.md](agent.md) | Controller, loop, planner, memory, tools |
