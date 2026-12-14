# ATHENA Configuration Reference

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Reference |
| Target Audience | Operators, contributors, integrators |
| Last Updated | 2026-12-13 |
| Status | Current |

---

## Table of Contents

- [ATHENA Configuration Reference](#athena-configuration-reference)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. Precedence Order](#2-precedence-order)
    - [2.1 General principle](#21-general-principle)
    - [2.2 Per-file behaviour](#22-per-file-behaviour)
    - [2.3 Example](#23-example)
  - [3. Environment Variables](#3-environment-variables)
    - [3.1 LLM provider keys](#31-llm-provider-keys)
    - [3.2 Secondary provider keys](#32-secondary-provider-keys)
    - [3.3 Platform tokens](#33-platform-tokens)
    - [3.4 Runtime variables](#34-runtime-variables)
    - [3.5 Directory paths](#35-directory-paths)
    - [3.6 HTTP tuning](#36-http-tuning)
    - [3.7 LLM call tuning](#37-llm-call-tuning)
    - [3.8 Search tuning](#38-search-tuning)
    - [3.9 Source fetch retries](#39-source-fetch-retries)
    - [3.10 Ensemble voting](#310-ensemble-voting)
    - [3.11 Model selection chains](#311-model-selection-chains)
    - [3.12 Agent defaults](#312-agent-defaults)
    - [3.13 Contact information](#313-contact-information)
  - [4. Configuration Files](#4-configuration-files)
    - [4.1 settings.yaml](#41-settingsyaml)
    - [4.2 models.yaml](#42-modelsyaml)
    - [4.3 ensemble.yaml](#43-ensembleyaml)
    - [4.4 routing\_rules.yaml](#44-routing_rulesyaml)
    - [4.5 ranking.yaml](#45-rankingyaml)
    - [4.6 domains.yaml](#46-domainsyaml)
    - [4.7 sources.yaml](#47-sourcesyaml)
    - [4.8 token\_budgets.yaml](#48-token_budgetsyaml)
    - [4.9 agent\_config.yaml](#49-agent_configyaml)
    - [4.11 ui.yaml](#411-uiyaml)
  - [5. Mode System](#5-mode-system)
  - [6. Token Budgets](#6-token-budgets)
  - [7. Ranking Weights](#7-ranking-weights)
  - [8. Domain Registry](#8-domain-registry)
  - [9. Known Conflicts](#9-known-conflicts)
    - [9.1 Agent strong model](#91-agent-strong-model)
    - [9.2 Consensus collapsed to single model](#92-consensus-collapsed-to-single-model)
    - [9.3 Duplicate voting configuration](#93-duplicate-voting-configuration)
    - [9.4 Empty files](#94-empty-files)
    - [9.5 Rate limits defined in more than one place](#95-rate-limits-defined-in-more-than-one-place)
    - [9.6 Platform enum has values not in sources.yaml](#96-platform-enum-has-values-not-in-sourcesyaml)
    - [9.7 `settings.yaml` `llm` block may be unused](#97-settingsyaml-llm-block-may-be-unused)
    - [9.8 `agent_config.yaml` `mode` key is unused](#98-agent_configyaml-mode-key-is-unused)
    - [9.9 Two atomic write paths](#99-two-atomic-write-paths)
  - [10. Related Documents](#10-related-documents)

---

## 1. Purpose and Scope

This reference explains every configurable input the ATHENA system accepts: environment variables from `.env`, and the eleven YAML files under `configs/`. It describes what each setting controls, what happens when it is left at its default, and where each value is read by code.

Two things to keep in mind while reading:

- Configuration is **not centralised**. Each YAML file is read by the module that needs it. There is no single configuration loader that merges everything at startup. This matters because changes to one file may not affect every component that appears to use it.
- Defaults exist at three levels: environment values (`.env`), file values (`configs/*.yaml`), and code-level fallbacks (constants and `_DEFAULTS` dictionaries). When a key is missing, the next level down is used.

Not covered here: the internal shapes of the YAML sections that live in code (for example, prompt templates or the format of the SQLite payload). Those are documented in [docs/data-model.md](data-model.md), [docs/providers.md](providers.md), and [docs/ranking.md](ranking.md).

---

## 2. Precedence Order

When two sources disagree on the same setting, the following rules decide which value wins.

### 2.1 General principle

For any given setting, the value that wins is the one supplied by the highest layer that provides a non-empty value:

```
┌─────────────────────────────────────────┐
│ 1. .env  (Settings class)               │  ← highest priority
├─────────────────────────────────────────┤
│ 2. configs/*.yaml  (file loader)        │
├─────────────────────────────────────────┤
│ 3. Built-in code defaults               │  ← lowest priority
│    (_DEFAULTS, constants.py, etc.)      │
└─────────────────────────────────────────┘
```

**In practice:** a value set in `.env` takes effect over a value of the same name in a YAML file. A value in a YAML file takes effect over a value compiled into the code.

### 2.2 Per-file behaviour

The precedence above is a general rule, not a guarantee. Each loader has its own logic. The table below shows how each YAML file behaves when a key is missing or when the file itself is absent.

| File | Loader | Fallback when key is missing | Fallback when file is absent |
| :--- | :--- | :--- | :--- |
| `agent_config.yaml` | `get_agent_config()` in `core/config.py` | Uses `Settings` value, then a hardcoded default | Uses `Settings` value only |
| `ranking.yaml` | `RankingConfig` in `core/ranking_config.py` | Uses `_DEFAULTS` dict in the same module | Uses `_DEFAULTS` only |
| `domains.yaml` | `DomainRegistry` in `core/domain_registry.py` | Uses `DomainRoutingSettings` defaults | Registry has no domains defined |
| `sources.yaml` | `DomainRegistry` and `Settings._load_sources_config` | Uses `Settings.default_search_platforms` | Uses `Settings.default_search_platforms` only |
| `token_budgets.yaml` | `get_token_budget_config()` in `core/config.py` | Uses a hardcoded fallback dict | Uses the hardcoded dict |
| `models.yaml` | Loader in `llm/` (Phase C) | Not examined here | Not examined here |
| `ensemble.yaml` | Loader in `llm/` (Phase C) | Not examined here | Not examined here |
| `routing_rules.yaml` | Loader in `llm/` (Phase C) | Not examined here | Not examined here |
| `settings.yaml` | Loaders in `search/`, `rag/`, `cli/` (Phase B/D) | Not examined here | Not examined here |
| `ui.yaml` | Loader in `cli/` (Phase D) | Not examined here | Not examined here |

**What this means in practice.** Changing `agent_config.yaml` overrides `Settings`, but changing `.env` does not override `agent_config.yaml`. Changing `ranking.yaml` overrides built-in defaults, and no environment variable can override it. For each setting, the correct place to edit depends on which file actually feeds the code that reads it.

### 2.3 Example

To change the agent's strong model from the shipped value:

1. Edit `.env` `AGENT_STRONG_MODEL` — the change is picked up by `Settings`.
2. But `agent_config.yaml` also sets `strong_model: "gemma-4-31B-it"`, and `get_agent_config()` overlays YAML on top of `Settings`.
3. Therefore `.env` alone does not change the value; the YAML file must also be edited.

The same pattern applies anywhere two sources both provide a value. When unsure, edit the YAML file that is documented as reading the key.

---

## 3. Environment Variables

Environment variables live in `.env` at the project root. The file is read by `Settings` in `core/settings.py` through `pydantic-settings`. On Windows, the process environment is also consulted when a key is not present in `.env`.

**Only one variable is conditionally required:** at least one of the five LLM provider API keys must be non-empty for `Settings` to validate. Every other variable has a default.

### 3.1 LLM provider keys

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `SAMBANOVA_API_KEY` | API key for SambaNova | empty | One of the five |
| `GROQ_API_KEY` | API key for Groq | empty | One of the five |
| `GOOGLE_API_KEY` | API key for Google Gemini | empty | One of the five |
| `MISTRAL_API_KEY` | API key for Mistral | empty | One of the five |
| `NVIDIA_API_KEY` | API key for NVIDIA | empty | One of the five |

### 3.2 Secondary provider keys

A second key slot exists for every provider. When the primary key hits a rate limit, the system rotates to the secondary key. Both slots accept a comma-separated list; every entry is treated as a rotation candidate.

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `SAMBANOVA_API_KEY_2` | Second SambaNova key | empty | No |
| `GROQ_API_KEY_2` | Second Groq key | empty | No |
| `GOOGLE_API_KEY_2` | Second Google key | empty | No |
| `MISTRAL_API_KEY_2` | Second Mistral key | empty | No |
| `NVIDIA_API_KEY_2` | Second NVIDIA key | empty | No |

**Key rotation example.**

```dotenv
GROQ_API_KEY=key_a,key_b,key_c
GROQ_API_KEY_2=key_d
```

At runtime, `Settings.get_provider_keys(ProviderName.GROQ)` returns `("key_a", "key_b", "key_c", "key_d")`. The provider manager rotates through this tuple on each call.

### 3.3 Platform tokens

Platform tokens unlock additional source platforms. They are optional; platforms that require a key simply do not run when the key is missing.

| Variable | Platform unlocked | Default | Required |
| :--- | :--- | :--- | :--- |
| `GITHUB_TOKEN` | GitHub (raises rate limit) | empty | No |
| `HUGGINGFACE_TOKEN` | Hugging Face | empty | No |
| `SEMANTIC_SCHOLAR_API_KEY` | Semantic Scholar (raises rate limit) | empty | No |
| `SERPER_API_KEY` | Serper web search | empty | No |
| `EXA_API_KEY` | Exa web search | empty | No |
| `CORE_API_KEY` | CORE academic search | empty | No |
| `TAVILY_API_KEY` | Tavily web search | empty | No |
| `SERPAPI_API_KEY` | SerpAPI web search | empty | No |
| `JINA_API_KEY` | Jina reader and search | empty | No |

### 3.4 Runtime variables

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `ENVIRONMENT` | Deployment label (`development`, `staging`, `production`) | `development` | No |
| `DEBUG` | Enable debug logging and tracebacks on error | `false` | No |
| `LOG_LEVEL` | Log severity: `CRITICAL`, `ERROR`, `WARNING`, `INFO`, `DEBUG` | `INFO` | No |

### 3.5 Directory paths

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `OUTPUT_DIR` | Root directory for JSON, Markdown, and HTML reports | `output` | No |
| `CACHE_DIR` | Root directory for cached responses | `cache` | No |
| `DATA_DIR` | Root directory for SQLite databases and processed data | `data` | No |
| `LOGS_DIR` | Directory for log files | `logs` | No |

All four are created automatically at startup if missing.

### 3.6 HTTP tuning

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `HTTP_TIMEOUT_SECONDS` | Per-request timeout for platform fetches | `30` | No |
| `HTTP_CONNECT_TIMEOUT_SECONDS` | Connection-establishment timeout | `10` | No |
| `HTTP_MAX_RETRIES` | Retry attempts after a failed request | `2` | No |
| `HTTP_RETRY_BACKOFF_SECONDS` | Initial backoff between retries (doubles each attempt) | `1` | No |

### 3.7 LLM call tuning

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `LLM_TIMEOUT` | Per-request timeout for model calls | `45` | No |
| `LLM_CONNECT_TIMEOUT` | Connection-establishment timeout for model calls | `8` | No |
| `LLM_MAX_RETRIES` | Retry attempts for failed model calls | `2` | No |
| `LLM_RETRY_BACKOFF_SECONDS` | Initial backoff between retries | `1.5` | No |
| `LLM_RATE_LIMIT_PER_MINUTE` | Global per-provider rate limit | `15` | No |
| `LLM_KEY_COOLDOWN_SECONDS` | Cool-down after a key hits a rate limit | `60` | No |

### 3.8 Search tuning

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `SEARCH_CONCURRENCY` | Simultaneous platform fetches under the semaphore | `6` | No |
| `SEARCH_MAX_QUERY_VARIANTS` | Maximum expanded queries per platform | `5` | No |
| `SEARCH_REQUEST_TIMEOUT_SECONDS` | Per-query timeout during fetch | `45` | No |
| `SEARCH_DEFAULT_MAX_RESULTS` | Default cap when `--max` is not supplied | `20` | No |

### 3.9 Source fetch retries

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `SOURCE_MAX_RETRIES` | Per-platform retry attempts | `2` | No |
| `SOURCE_RETRY_BACKOFF_SECONDS` | Backoff between retries | `1.0` | No |

### 3.10 Ensemble voting

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `ENSEMBLE_CONSENSUS_THRESHOLD` | Fraction of matching votes required to accept a majority | `0.7` | No |
| `ENSEMBLE_VOTING_MODE` | `majority`, `weighted`, `unanimous`, or `judge` | `majority` | No |

### 3.11 Model selection chains

Each role has a primary model and up to three fallbacks. The chain is tried in order; the first model that responds successfully is used.

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `PRIMARY_FAST_MODEL` | First fast-tier model | `qwen/qwen3.8-27b` | No |
| `FALLBACK_FAST_1` | Second fast-tier model | `ministral-3b-2512` | No |
| `FALLBACK_FAST_2` | Third fast-tier model | `gemini-3.5-flash-lite` | No |
| `FALLBACK_FAST_3` | Fourth fast-tier model | `openai/gpt-oss-20b` | No |
| `PRIMARY_STRONG_MODEL` | First strong-tier model | `openai/gpt-oss-120b` | No |
| `FALLBACK_STRONG_1` | Second strong-tier model | `gemma-4-31B-it` | No |
| `FALLBACK_STRONG_2` | Third strong-tier model | `MiniMax-M2.7` | No |
| `FALLBACK_STRONG_3` | Fourth strong-tier model | `ministral-14b-2512` | No |
| `ENSEMBLE_JUDGE_MODEL` | Model that breaks consensus ties | `ministral-14b-2512` | No |
| `CODE_MODEL` | Model for code-related tasks | `codestral-latest` | No |
| `EMBEDDING_MODEL` | Model for embeddings | `mistral-embed` | No |

**Order matters.** The primary model is always tried first. If it returns a 429 (rate limit) or a 5xx error, the router moves to `FALLBACK_*_1`, then `_2`, then `_3`. A successful response from any model stops the chain.

### 3.12 Agent defaults

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `AGENT_ENABLED` | Enable the autonomous controller | `true` | No |
| `AGENT_MAX_ITERATIONS` | Maximum Think-Act-Observe-Reflect cycles | `15` | No |
| `AGENT_TOKEN_BUDGET` | Total tokens the agent may spend per run | `40000` | No |
| `AGENT_FAST_MODEL` | Fast model used by the agent | `qwen/qwen3.8-27b` | No |
| `AGENT_STRONG_MODEL` | Strong model used by the agent | `openai/gpt-oss-120b` | No |
| `AGENT_JUDGE_MODEL` | Judge model for agent reflection | `ministral-14b-2512` | No |
| `AGENT_MEMORY_ENABLED` | Persist agent memory between steps | `true` | No |
| `AGENT_REFLECTION_ENABLED` | Run the reflection step after each action | `true` | No |
| `AGENT_MAX_RETRIES_PER_STEP` | Retries per failed plan step | `2` | No |
| `AGENT_MAX_ACTIONS_PER_STEP` | Actions permitted per plan step | `4` | No |
| `AGENT_QUALITY_THRESHOLD` | Minimum quality score before the agent stops iterating | `0.7` | No |
| `AGENT_ENABLE_RAG` | Index agent findings into the vector store | `true` | No |

See section 9 for a conflict between `AGENT_STRONG_MODEL` and `agent_config.yaml`.

### 3.13 Contact information

| Variable | Purpose | Default | Required |
| :--- | :--- | :--- | :--- |
| `RESEARCH_AGENT_CONTACT` | Contact string embedded in the HTTP `User-Agent` header | empty | No |

When set, the header becomes `research_agent/0.2.0 (personal research agent; educational use; contact: <value>)`. When unset, the contact segment is omitted.

---

## 4. Configuration Files

Each YAML file under `configs/` is loaded by a specific module. This section documents each file in turn.

### 4.1 settings.yaml

**What this file controls.** Application-wide defaults for logging, storage, HTTP, cache, the mode system, the domain routing policy, the search behaviour, the RAG configuration, and the CLI defaults.

**Who reads it.** The loaders in `search/`, `rag/`, and `cli/` (Phase B and D). The `Settings` class in `core/settings.py` does not read it; it reads `.env` instead.

**Top-level sections.**

| Section | Purpose |
| :--- | :--- |
| `app` | Application name, version, environment label, debug flag |
| `logging` | Log level, log directory, rotation size, JSON output |
| `storage` | Output, cache, and data directories; database filename; artifact subdirectory names |
| `http` | Timeouts, retries, redirect policy |
| `cache` | Cache enablement, time-to-live, maximum entries |
| `modes` | Full parameter set for each mode (`fast`, `balanced`, `deep`) |
| `domain_routing` | Domain detection thresholds, universal-platform fallback, maximum platforms per domain |
| `search` | Query expansion, concurrency, timeouts, relevance gate, RAG minimum scores |
| `rag` | Answer length and temperature per style, chunked indexing controls |
| `rag_intent_router` | Model tier and timeout for the catalog-vs-topical router |
| `rag_catalog` | Snapshot sizing and confidence weights for catalog answers |
| `ranking` | Whether to use the LLM ranker, maximum sources per LLM call |
| `learning_path` | Whether to use the LLM path builder, resource limits per step |
| `cli` | Default CLI values: mode, goal, level, display limit |
| `query_intelligence` | LLM-based topic correction and keyword extraction settings |
| `llm_relevance` | LLM-based relevance gate settings |
| `llm` | Model chain and voting defaults |

**Interaction with other files.** Many settings here overlap with `.env` (for example `http.timeout_seconds` and `HTTP_TIMEOUT_SECONDS`). The loader determines which wins. See section 9.

### 4.2 models.yaml

**What this file controls.** The role assignments for each model: which provider serves which role, what priority each entry has, and what weight it carries in weighted voting.

**Who reads it.** The `llm/` package (Phase C). Not examined in Phase A.

**Top-level keys.**

| Key | Purpose |
| :--- | :--- |
| `voting_mode` | Voting rule for consensus |
| `consensus_threshold` | Fraction of votes needed to accept a majority |
| `min_votes_for_consensus` | Minimum number of successful votes before voting is attempted |
| `min_votes_for_judge` | Minimum number of votes before the judge is invoked |
| `max_models` | Maximum number of models to query per consensus round |
| `judge` | Provider and model for the judge role |
| `models` | List of model entries: `provider`, `model_id`, `role`, `priority`, `weight` |

**Shipped model entries.**

| Role | Provider | Model |
| :--- | :--- | :--- |
| `primary_fast` | GROQ | `qwen/qwen3.8-27b` |
| `fallback_fast` | MISTRAL | `ministral-3b-2512` |
| `fallback_fast` | GOOGLE | `gemini-3.5-flash-lite` |
| `primary_strong` | GROQ | `openai/gpt-oss-120b` |
| `fallback_strong` | SAMBANOVA | `gemma-4-31B-it` |
| `fallback_strong` | SAMBANOVA | `MiniMax-M2.7` |
| `judge` | MISTRAL | `ministral-14b-2512` |
| `code` | MISTRAL | `codestral-latest` |
| `embedding` | MISTRAL | `mistral-embed` |

**Note on `max_models`.** Shipped value is `1`. This limits the ensemble to a single model, which means no actual voting occurs and the judge is never invoked on the normal path. See section 9.

### 4.3 ensemble.yaml

**What this file controls.** A second, smaller copy of the voting configuration found in `models.yaml`.

**Who reads it.** The `llm/` package (Phase C). Not examined in Phase A.

**Top-level keys.** Identical to `models.yaml` in structure. Values differ: `models` contains only one entry (`GROQ` / `openai/gpt-oss-120b`).

**Interaction with `models.yaml`.** The two files overlap almost completely. Changes to voting or judge configuration must be applied to both until the duplication is resolved. See section 9.

### 4.4 routing_rules.yaml

**What this file controls.** Maps each pipeline task to the model class and fallback chain that serves it. This lets the same provider serve two different tasks with different models.

**Who reads it.** The `llm/router.py` module (Phase C). Not examined in Phase A.

**Task entries.**

| Task | Mode | Primary model |
| :--- | :--- | :--- |
| `ranking` | single | `GROQ` / `openai/gpt-oss-120b` |
| `query_expansion` | single | `GROQ` / `qwen/qwen3.8-27b`, then `MISTRAL` / `ministral-3b-2512` |
| `query_intelligence` | single | Same as `query_expansion` |
| `summarization` | single | Same as `query_expansion` |
| `learning_path` | single | `GROQ` / `openai/gpt-oss-120b` |
| `path_enhancement` | single | `MISTRAL` / `ministral-14b-2512` |
| `embedding` | single | `MISTRAL` / `mistral-embed` |

`mode: single` means one model per task. Other valid values — for example `multi` for consensus-based tasks — are not used in the shipped file.

### 4.5 ranking.yaml

**What this file controls.** Everything about how sources are scored, ranked, gated, and turned into a learning path. This file directly controls the quality of the final output.

**Who reads it.** `RankingConfig` in `core/ranking_config.py`. The file is loaded at first access and cached.

**Top-level sections.**

| Section | Purpose |
| :--- | :--- |
| `scorer` | Eight-dimension heuristic weights. See section 7. |
| `classifier` | Difficulty classifier: keyword weights, readability formula, source-type bonus, platform bonus, title promotion rules, distribution guard |
| `confidence` | Classifier confidence formula: base, margin factor, maximum |
| `source_type_bonus` | Per-difficulty point bonuses by source type (`course`, `documentation`, `research_paper`, etc.) |
| `platform_bonus` | Per-difficulty point bonuses by platform (`wikipedia`, `github`, `openstax`, etc.) |
| `alignment` | Learner-alignment multiplier: bonus or penalty for each difficulty and source type, subject to a cap of `0.30` |
| `consensus` | Sources per LLM call, judge settings, quality floor, topic presence, beginner rescue |
| `learning_path` | Floor and scale factors used when scoring steps |
| `tokenization` | Generic terms ignored during keyword matching |

**Interaction with other files.** The `_DEFAULTS` dict in `core/ranking_config.py` mirrors this file's structure. If `ranking.yaml` is missing or malformed, the defaults apply. Changes made to the YAML override the defaults for all keys the YAML supplies.

### 4.6 domains.yaml

**What this file controls.** Subject-domain definitions. Each domain maps to a list of platforms considered appropriate for that domain, plus per-level boost and suppress rules.

**Who reads it.** `DomainRegistry` in `core/domain_registry.py`.

**Top-level structure.**

| Key | Purpose |
| :--- | :--- |
| `version` | Schema version (currently `1`) |
| `defaults` | Universal platform list, beginner and advanced format lists, maximum domain count |
| `domains` | One entry per domain. See section 8. |

**Interaction with `sources.yaml`.** Only platforms listed in `sources.yaml` are actually queried. A domain that names a platform absent from `sources.yaml` will silently produce no results from that platform.

### 4.7 sources.yaml

**What this file controls.** Which source platforms are enabled, what authentication each requires, what rate limit applies, and which domains each platform serves.

**Who reads it.** `DomainRegistry` (for the `platforms` block) and `Settings._load_sources_config` (for resolving the default platform list).

**Platform enablement.**

| Platform | Enabled | Requires key | Default source type |
| :--- | :---: | :---: | :--- |
| `arxiv` | Yes | No | `research_paper` |
| `semantic_scholar` | Yes | No | `research_paper` |
| `openalex` | Yes | No | `research_paper` |
| `crossref` | Yes | No | `research_paper` |
| `europe_pmc` | Yes | No | `research_paper` |
| `pubmed` | Yes | No | `research_paper` |
| `doaj` | Yes | No | `research_paper` |
| `core` | No | Yes | `research_paper` |
| `zenodo` | Yes | No | `dataset` |
| `wikipedia` | Yes | No | `documentation` |
| `open_library` | Yes | No | `book` |
| `internet_archive` | Yes | No | `book` |
| `wikibooks` | Yes | No | `book` |
| `wikiversity` | Yes | No | `course` |
| `openstax` | Yes | No | `course` |
| `mit_ocw` | Yes | No | `course` |
| `libretexts` | No | No | `course` |
| `github` | Yes | No | `repository` |
| `huggingface` | Yes | No | `model` |
| `web` | No | No | `documentation` |
| `tavily` | No | Yes | `documentation` |
| `exa` | No | Yes | `documentation` |
| `serper` | No | Yes | `documentation` |
| `serpapi` | No | Yes | `documentation` |
| `jina` | No | Yes | `documentation` |

Seventeen platforms are enabled at default. Eight are disabled.

**Other top-level sections.**

| Section | Purpose |
| :--- | :--- |
| `fetch` | Concurrency, retry policy, request timeout used during fetching |
| `llm_relevance` | LLM relevance gate: batch size, maximum sources, provider tier |

**Interaction with `domains.yaml`.** Domains reference platforms by name. Only platforms enabled here can actually be queried.

### 4.8 token_budgets.yaml

**What this file controls.** How many tokens the agent may spend per category, the model tier assigned to each category, and the circuit-breaker thresholds that stop a run when the budget is nearly exhausted.

**Who reads it.** `get_token_budget_config()` in `core/config.py`, called by the agent's budget allocation.

**Top-level sections.**

| Section | Purpose |
| :--- | :--- |
| `defaults` | Total budget, wrap-up threshold, burst policy |
| `modes` | Budget and wrap-up threshold per mode |
| `categories` | Per-category budgets. See section 6. |
| `model_tiers` | Cost weight, maximum tokens per call, and preferred providers for each tier |
| `circuit_breaker` | Warning and critical thresholds, consecutive-exceedance limit |
| `ledger` | Ledger filename, flush behaviour, retention |
| `reporting` | Whether to emit per-model and per-category breakdowns |

### 4.9 agent_config.yaml

**What this file controls.** Defaults for the autonomous controller: iteration cap, budget, quality threshold, model selection, and feature toggles.

**Who reads it.** `get_agent_config()` in `core/config.py`.

**Keys.**

| Key | Purpose | Shipped value |
| :--- | :--- | :--- |
| `mode` | Default mode label | `balanced` |
| `max_iterations` | Maximum loop cycles | `15` |
| `max_retries_per_step` | Retries per failed step | `2` |
| `max_actions_per_step` | Actions per step | `4` |
| `fast_model` | Fast-tier model | `qwen/qwen3.8-27b` |
| `strong_model` | Strong-tier model | `gemma-4-31B-it` |
| `judge_model` | Judge model | `ministral-14b-2512` |
| `memory_enabled` | Enable persistent memory | `true` |
| `reflection_enabled` | Enable reflection step | `true` |
| `token_budget` | Total token budget | `40000` |
| `quality_threshold` | Minimum quality score before stopping | `0.7` |
| `enable_rag` | Index agent findings into the vector store | `true` |

**Interaction with `.env`.** Every key here also has an environment-variable equivalent. When both are present, the YAML value wins because `get_agent_config()` overlays YAML on top of `Settings`. See section 9 for the specific conflict.

### 4.11 ui.yaml

**What this file controls.** Terminal user interface configuration: theme selection, panel layout, keyboard bindings, and per-panel display options.

**Who reads it.** The `cli/` package (Phase D). Not examined in Phase A.

**Top-level sections.**

| Section | Purpose |
| :--- | :--- |
| `theme` | Default theme, ordered theme list |
| `layout` | Panel arrangement for chat, research, and agent modes |
| `bindings` | Keyboard shortcut map |
| `panels` | Per-panel display limits |

---

## 5. Mode System

Three modes are available: `fast`, `balanced`, and `deep`. Each mode is a coherent preset that changes multiple parameters together. Choosing a mode is the single biggest lever on runtime, cost, and output depth.

**Where the values come from.** The mode parameters are defined in three places that must stay consistent:

- `core/constants.py` (`MODE_DEFAULTS` dict)
- `configs/settings.yaml` (`modes` section)
- `configs/token_budgets.yaml` (`modes` section)

If the three disagree, the YAML loader that reads the file for a given task uses its own file's values.

**Parameter comparison.**

| Parameter | `fast` | `balanced` | `deep` |
| :--- | :--- | :--- | :--- |
| `iterations` | 1 | 2 | 15 |
| `model_tier` | `fast` | `strong` | `strong` |
| `top_n` (sources kept) | 10 | 15 | 20 |
| `enhance` (path enhancement) | `none` | `light` | `full` |
| `budget` (tokens) | 8000 | 15000 | 40000 |
| `wrap_up_threshold` | 2000 | 4000 | 8000 |
| `min_sources` | 5 | 8 | 10 |
| `parallel_stages` | true | true | true |
| `skip_ranking_llm` | true | false | false |
| `skip_path_llm` | true | false | false |
| `search_timeout_seconds` | 10 | 12 | 20 |
| `summarize_max` | 5 | 10 | 20 |
| `summarize_concurrency` | 3 | 3 | 4 |
| `summarize_batch_pause` | 0.0 | 0.4 | 0.2 |
| `max_query_variants` | 2 | 3 | 5 |
| `enable_rag` | false | false | true |
| `use_llm_expansion` | false | true | true |

**What each mode is for.**

- **`fast`** — one pass, no LLM ranking or path generation, no RAG indexing. Suitable for a quick ranked list when speed matters more than depth. Output is still structured and saved as a full artifact.
- **`balanced`** — two iterations, LLM ranking and path generation enabled, LLM-assisted query expansion. This is the default. It uses model calls for the ranking and path stages but does not index into the vector store.
- **`deep`** — fifteen iterations, path enhancement enabled, RAG indexing enabled. Suitable when the output must be as complete as possible and cost is secondary.

**What this means in practice.** `--mode fast` on the CLI skips the LLM ranking stage entirely. If no LLM provider is reachable, `fast` and `balanced` still produce a ranked list because the heuristic scorer runs unconditionally; `deep` degrades by skipping the LLM stages and using the same heuristic floor.

---

## 6. Token Budgets

Token budgets cap how much the autonomous controller may spend per category during a single run. The file that defines them is `configs/token_budgets.yaml`. The same file also sets the circuit breaker that stops a run when the budget is nearly exhausted.

**Category budgets.**

| Category | Maximum tokens | Priority | Model tier |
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

Lower `priority` means the category is served first when the total budget is tight. When the budget is exhausted, lower-priority categories are cut before higher-priority ones.

**Model tier weights.** A call on a `strong` tier counts for more than a call on the `fast` tier when the total budget is computed.

| Tier | Cost weight | Maximum tokens per call | Preferred providers |
| :--- | ----: | ----: | :--- |
| `fast` | 1.0 | 2048 | GROQ, MISTRAL |
| `strong` | 2.5 | 4096 | MISTRAL, SAMBANOVA |
| `judge` | 3.0 | 4096 | MISTRAL |

**Circuit breaker.** The controller watches consumption against the mode's total budget and reacts at two thresholds.

| Threshold | Percent | Effect |
| :--- | ----: | :--- |
| `warning_threshold_percent` | 80 | Emit a budget-warning event; continue normally |
| `critical_threshold_percent` | 95 | Force a wrap-up synthesis and stop iterating |
| `max_consecutive_exceedances` | 3 | Stop the run if the budget is exceeded three iterations in a row |

**Default total budget** is `40000` tokens across categories. The mode system can override this: `fast` sets it to `8000`, `balanced` to `15000`, and `deep` to `40000`.

---

## 7. Ranking Weights

The heuristic scorer combines eight dimensions into a single score per source. Weights are configured in `configs/ranking.yaml` under `scorer.weights`.

| Dimension | Weight | What it measures |
| :--- | ----: | :--- |
| `relevance` | 0.42 | Token overlap between the query and the source title and abstract |
| `authority` | 0.12 | Trust score assigned to the source platform |
| `type_quality` | 0.10 | Source-type quality (`research_paper` > `documentation` > `blog` > `other`) |
| `impact` | 0.10 | Log-saturated citation count, stars, or downloads |
| `recency` | 0.08 | How recently the source was published |
| `content` | 0.08 | Whether a meaningful abstract is present |
| `support` | 0.05 | Whether the source has a code repository or a PDF link |
| `authors` | 0.05 | Whether the author list is complete |

**Total:** `1.00`. The eight weights sum to one.

**Interpretation.** Relevance dominates: it contributes 42 percent of the final score. Any change to the other seven weights shifts the balance between relevance and everything else. Reducing `relevance` and increasing `authority` would make the ranker prefer established platforms over close topical matches; the reverse would make it prefer topical matches over platform trust.

**Alignment cap.** A separate multiplier is applied after the heuristic score, based on the learner level detected from the query. It is bounded by `alignment.cap` (default `0.30`). When the learner asks for a beginner path, beginner-friendly sources receive a bonus of up to `0.20` and advanced sources receive a penalty of up to `-0.24`. When the learner asks for an advanced path, the sign is reversed. The cap prevents alignment from overwhelming the heuristic score.

---

## 8. Domain Registry

The domain registry classifies a query into one or more subject domains. Each domain contributes a platform list to the fetch stage. Eleven domains are defined in `configs/domains.yaml`.

**Domains.**

| Domain | Label | Priority | Example aliases |
| :--- | :--- | ----: | :--- |
| `general` | General | 100 | `general`, `overview` |
| `education` | Education | 20 | `learn`, `study`, `tutorial`, `basics`, `course`, `curriculum` |
| `chemistry` | Chemistry | 10 | `organic`, `molecule`, `reaction`, `periodic table` |
| `biology` | Biology | 11 | `genetics`, `cell biology`, `photosynthesis`, `evolution` |
| `medicine` | Medicine | 12 | `clinical`, `disease`, `treatment`, `pharmacology`, `diabetes` |
| `computer_science` | Computer Science | 13 | `programming`, `machine learning`, `llm`, `rag`, `embeddings` |
| `mathematics` | Mathematics | 14 | `algebra`, `calculus`, `statistics`, `optimization` |
| `physics` | Physics | 15 | `quantum`, `relativity`, `thermodynamics`, `optics` |
| `law` | Law | 16 | `legal`, `constitution`, `case law`, `jurisprudence` |
| `humanities` | Humanities | 17 | `history`, `philosophy`, `literature`, `linguistics` |
| `social_science` | Social Science | 18 | `sociology`, `psychology`, `economics`, `political science` |

**Priority.** Lower numbers are considered before higher numbers when the domain list is capped by `max_domains`.

**Per-domain structure.** Each domain entry declares:

| Field | Purpose |
| :--- | :--- |
| `label` | Human-readable name used in reports |
| `priority` | Ordering rank |
| `aliases` | All strings that resolve to this domain |
| `platforms` | Every platform that can serve this domain |
| `beginner_platforms` | Platforms preferred when the query is beginner-level |
| `intermediate_platforms` | Platforms preferred when the query is intermediate-level |
| `advanced_platforms` | Platforms preferred when the query is advanced-level |
| `formats` | Content formats appropriate to this domain |
| `level_rules` | Per-level boost and suppress lists, and `min_beginner_sources` |

**Universal platforms.** `defaults.universal_platforms` lists platforms used when no domain confidence is high enough, or when a domain's own platform set is too small. It currently contains fifteen platforms spanning academic, reference, educational, and code sources.

**What this means in practice.** A query like `"learn quantum computing"` is classified as `physics` (from the `quantum` alias) and `education` (from the `learn` alias). The fetch stage queries the union of the `physics` and `education` platform sets. A beginner request within `physics` boosts `openstax`, `libretexts`, `wikibooks`, `wikipedia`, `wikiversity`, `open_library`, and `internet_archive`, and suppresses `arxiv`, `openalex`, `crossref`, and `doaj` so the initial result set contains beginner-friendly material.

---

## 9. Known Conflicts

The current configuration contains several places where two files define the same value or where a defined value is not read by any code path. These are recorded here so that operators know which file to edit for a given effect.

### 9.1 Agent strong model

| Source | Value |
| :--- | :--- |
| `.env` `AGENT_STRONG_MODEL` | `openai/gpt-oss-120b` |
| `configs/agent_config.yaml` `strong_model` | `gemma-4-31B-it` |

`get_agent_config()` starts from `Settings` and overlays `agent_config.yaml`. The YAML value wins. Editing `.env` alone does not change the model.

**To use `openai/gpt-oss-120b`:** edit `configs/agent_config.yaml`, not `.env`.

### 9.2 Consensus collapsed to single model

| Source | Value |
| :--- | :--- |
| `core/ranking_config.py` `_DEFAULTS` `consensus.max_models` | `3` |
| `configs/ranking.yaml` `consensus.max_models` | `1` |
| `configs/models.yaml` `max_models` | `1` |
| `configs/ensemble.yaml` `max_models` | `1` |

The YAML value overrides the default. At shipped configuration, consensus runs a single model, so no majority voting occurs and the judge path is not reachable on the normal flow. To re-enable multi-model voting, set `max_models` above `1` in `ranking.yaml` and provide more than one model entry in `models.yaml`.

### 9.3 Duplicate voting configuration

`configs/models.yaml` and `configs/ensemble.yaml` define overlapping sets of keys: `voting_mode`, `consensus_threshold`, `min_votes_for_consensus`, `min_votes_for_judge`, `max_models`, `judge`, `models`.

`models.yaml` declares nine model entries. `ensemble.yaml` declares one. The files must be kept in sync until the duplication is resolved.

### 9.4 Empty files
| File | Size | Effect |
| :--- | :--- | :--- |
| `storage/__init__.py` | 0 bytes | Not a config file but listed here because it also occupies a file slot with no content |

### 9.5 Rate limits defined in more than one place

Per-platform rate limits appear in three locations:

| Location | Example key | Example value |
| :--- | :--- | :--- |
| `.env` (via `Settings`) | `SEARCH_REQUEST_TIMEOUT_SECONDS` | `45` |
| `configs/settings.yaml` | `http.timeout_seconds` | `30` |
| `configs/sources.yaml` (global) | `fetch.request_timeout_seconds` | `12` |
| `configs/sources.yaml` (per-platform) | `arxiv.rate_limit_per_minute` | `5` |
| `core/settings.py` (per-platform fields) | `arxiv_rate_limit_per_minute` | `5` |

Each platform client reads its own rate limit from `Settings` via the corresponding `<platform>_rate_limit_per_minute` field. The `sources.yaml` values are read by other code paths. Changing one does not change the other. If a rate limit needs to be raised or lowered, check both the `.env`/`Settings` field and the `sources.yaml` entry for the platform.

### 9.6 Platform enum has values not in sources.yaml

`SourcePlatform` in `core/models.py` defines twenty-eight values. `configs/sources.yaml` declares twenty-five platforms.

| Enum value | Present in `sources.yaml` | Client module exists |
| :--- | :---: | :---: |
| `datacite` | No | No |
| `stack_exchange` | No | No |
| `hacker_news` | No | No |

These enum values are reachable only through code that constructs them directly. No fetch path can select them.

### 9.7 `settings.yaml` `llm` block may be unused

`configs/settings.yaml` has an `llm` section that defines `primary_fast_model`, `primary_strong_model`, `ensemble_judge_model`, `code_model`, `embedding_model`, `fast_model_chain`, `strong_model_chain`, `voting_mode`, `consensus_threshold`, and connection tuning.

At startup, `get_primary_fast_model()` in `core/config.py` returns `Settings.primary_fast_model`, which comes from `.env`. `get_strong_model_chain()` returns the chain built from `Settings`. No loader in Phase A reads `settings.yaml`'s `llm` block.

If a Phase B or Phase C loader reads it, the values would override `.env`. If no loader reads it, the block is inert. The `llm` section should be treated as advisory until a reader is confirmed.

### 9.8 `agent_config.yaml` `mode` key is unused

`configs/agent_config.yaml` contains `mode: "balanced"`. `get_agent_config()` does not read a `mode` key; the mode is supplied by the CLI or by the pipeline default (`constants.DEFAULT_MODE`). Changing `mode` in this file has no effect.

### 9.9 Two atomic write paths

`storage/file_manager.py` implements atomic writes with `tempfile.mkstemp` followed by `os.replace`. `storage/html_writer.py` implements atomic writes with a `.tmp` suffix followed by `os.replace`. Both are correct; the JSON writer in `core/pipeline.py` `_save_outputs` bypasses both and writes JSON with `Path.write_text` directly, which is not atomic.

This is a code-level detail, not a configuration issue, but it affects whether a partial write can survive a crash.

---

## 10. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/architecture.md](architecture.md) | Eight-layer map, module inventory, runtime flow, error isolation, fallback chains |
| [docs/data-model.md](data-model.md) | Pydantic models, SQLite schema, output payload shape |
| [docs/ranking.md](ranking.md) | Heuristic scoring, gates, consensus, learning path construction |
| [docs/sources.md](sources.md) | Base client contract and every platform client |
| [docs/providers.md](providers.md) | Provider manager, router, ensemble, aggregator, guardrails |
| [docs/retrieval.md](retrieval.md) | Vector store, hybrid retrieval, catalog mode |
| [docs/agent.md](agent.md) | Controller, loop, planner, memory, tools |

