# ATHENA Providers Reference

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Reference |
| Target Audience | Contributors, integrators, operators |
| Last Updated | 2026-12-14 |
| Status | Current |

---

## Table of Contents

- [ATHENA Providers Reference](#athena-providers-reference)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. Components at a Glance](#2-components-at-a-glance)
  - [3. Provider Manager](#3-provider-manager)
    - [3.1 Supported Providers](#31-supported-providers)
    - [3.2 Request Flow](#32-request-flow)
    - [3.3 Multi-Key Rotation](#33-multi-key-rotation)
    - [3.4 Cooldown Persistence](#34-cooldown-persistence)
    - [3.5 Rate Limiting](#35-rate-limiting)
    - [3.6 Response Caching](#36-response-caching)
    - [3.7 Token Hooks](#37-token-hooks)
    - [3.8 Error Translation](#38-error-translation)
  - [4. Router](#4-router)
    - [4.1 Task to Model Class](#41-task-to-model-class)
    - [4.2 Model Chains](#42-model-chains)
    - [4.3 Provider Detection](#43-provider-detection)
    - [4.4 Task Selection Function](#44-task-selection-function)
  - [5. Ensemble Engine](#5-ensemble-engine)
    - [5.1 Concurrent Dispatch](#51-concurrent-dispatch)
    - [5.2 Vote Fingerprinting](#52-vote-fingerprinting)
    - [5.3 Agreement Computation](#53-agreement-computation)
    - [5.4 EnsembleResult Shape](#54-ensembleresult-shape)
  - [6. Consensus Aggregator](#6-consensus-aggregator)
    - [6.1 Aggregation Modes](#61-aggregation-modes)
    - [6.2 Judge Invocation](#62-judge-invocation)
    - [6.3 Recovery and Fallback](#63-recovery-and-fallback)
    - [6.4 ConsensusResult Shape](#64-consensusresult-shape)
  - [7. Guardrails](#7-guardrails)
    - [7.1 Secret Redaction](#71-secret-redaction)
    - [7.2 Request Validation](#72-request-validation)
    - [7.3 Response Validation](#73-response-validation)
  - [8. Parser](#8-parser)
    - [8.1 Fence and Control Stripping](#81-fence-and-control-stripping)
    - [8.2 JSON Repair](#82-json-repair)
    - [8.3 Truncated JSON Recovery](#83-truncated-json-recovery)
    - [8.4 Parse Helpers](#84-parse-helpers)
  - [9. Prompt Layer](#9-prompt-layer)
    - [9.1 System Prompts](#91-system-prompts)
    - [9.2 Builder Functions](#92-builder-functions)
    - [9.3 On-Disk Prompt Files](#93-on-disk-prompt-files)
  - [10. Related Documents](#10-related-documents)

---

## 1. Purpose and Scope

This document describes the LLM layer: how ATHENA talks to language model providers, how it selects which model serves a task, how it runs multiple models in parallel and reconciles their outputs, how it validates model input and output, how it parses model text into structured data, and where prompts live.

The LLM layer sits beneath the ranking layer and is consumed by the ranking layer, the search layer's LLM relevance filter, the RAG chat engine, and the agent controller. It does not know about sources, rankings, learning paths, or agent state. It exposes a request/response contract and a small set of aggregation and routing helpers.

This document does not cover which ranking prompt is used by which ranker, or how a chat answer is assembled from retrieved passages. Those are covered by [docs/ranking.md](ranking.md) and [docs/retrieval.md](retrieval.md).

---

## 2. Components at a Glance

Eight modules compose the LLM layer.

| Module | Responsibility |
| :--- | :--- |
| `llm/provider.py` | Async request manager over five providers. Key rotation, retries, timeouts, rate limits, cache, token hooks. |
| `llm/router.py` | Task-to-model-class mapping and model chain resolution. |
| `llm/ensemble.py` | Concurrent dispatch of one prompt to multiple models with error isolation and vote fingerprinting. |
| `llm/aggregator.py` | Reconciles votes: majority, judge, or fallback to the highest-weighted vote. |
| `llm/guardrails.py` | Secret redaction and request/response validation. |
| `llm/parser.py` | Extracts structured JSON from model text, including truncated responses. |
| `llm/prompts.py` | Prompt construction functions for every task type. |
| `prompts/` | On-disk prompt template files for offline editing. |

---

## 3. Provider Manager

**Where it runs.** `LLMProviderManager.complete(request)` returns an `LLMResponseSchema` for a given `LLMRequestSchema`. Called by the ensemble engine, the consensus aggregator, the LLM ranker, the source summarizer, the learning path builder, the path enhancer, and the RAG generator.

### 3.1 Supported Providers

Five providers, two API styles.

| Provider | Style | Base URL |
| :--- | :--- | :--- |
| `SAMBANOVA` | OpenAI-compatible | `https://api.sambanova.ai/v1` |
| `GROQ` | OpenAI-compatible | `https://api.groq.com/openai/v1` |
| `GOOGLE` | Google native | `https://generativelanguage.googleapis.com/v1beta` |
| `MISTRAL` | OpenAI-compatible | `https://api.mistral.ai/v1` |
| `NVIDIA` | OpenAI-compatible | `https://integrate.api.nvidia.com/v1` |

The provider is selected from `request.provider`. The `_build_openai_payload` or `_build_google_payload` builder is chosen by provider style. The response's content and token counts are extracted with provider-specific parsers (`_extract_content`, `_extract_tokens`, `_extract_input_tokens`, `_extract_output_tokens`).

### 3.2 Request Flow

For one call to `complete(request)`:

1. **Provider check.** The manager raises `ProviderError` if `request.provider` has no configured API key.
2. **Cache lookup.** The cache is checked when `_is_cache_eligible(request)` returns true. Eligible requests are those with temperature 0.0. Cache hit → return the cached response.
3. **Key ordering.** `_order_api_keys` sorts the provider's keys so that keys currently in cooldown are placed last.
4. **Key attempt loop.** For each key, `_attempt_with_key` makes the HTTP request under a per-provider rate limiter and a per-request timeout.
5. **Retries.** Retryable failures (`ProviderRateLimitError`, `ProviderTimeoutError`, `ProviderResponseError`) trigger the retry loop up to `settings.llm_max_retries`. Backoff is `settings.llm_retry_backoff_seconds × 2^(attempt−1)`.
6. **Cooldown.** When a key returns a rate-limit error, `_mark_key_cooldown` records a cooldown timestamp for that key's fingerprint.
7. **Fallback across keys.** If every key fails with a rate-limit error, the last rate-limit error is raised. If all keys fail with other errors, the last error is raised.
8. **Response assembly.** The response content, token counts, latency, and provider metadata are wrapped into an `LLMResponseSchema`.
9. **Cache write.** When eligible, the response is cached with a 24-hour TTL.
10. **Token hook.** If any hook is registered, `_report_token_usage` notifies it with the model, provider, and token counts.

**Timeout.** Per-call timeout is `settings.llm_timeout` (default 45 seconds), with connect timeout `settings.llm_connect_timeout` (default 8 seconds).

### 3.3 Multi-Key Rotation

A provider can have more than one API key. Keys come from two sources:

- The primary env var (for example `GROQ_API_KEY`). The value is split on commas; every entry is a key candidate.
- The secondary env var (`GROQ_API_KEY_2`), which is also split on commas.

`Settings.get_provider_keys(provider)` merges both, deduplicates, and returns a tuple of key strings. `_order_api_keys` sorts this tuple so that keys whose fingerprint is currently in cooldown are placed last. When a key succeeds, `_clear_key_cooldown` removes any cooldown for it.

**Key fingerprinting.** Each key is fingerprinted with `stable_hash({"key": api_key})[:16]`. The fingerprint is used as the cooldown map key so that a cooldown persists across requests within a session and across sessions after `provider_health.json` is loaded.

### 3.4 Cooldown Persistence

Cooldowns are stored in `data/provider_health.json`. `_load_provider_health()` reads the file at manager construction and `_save_provider_health()` writes it after every `_mark_key_cooldown` call. The cooldown duration is `settings.llm_key_cooldown_seconds` (default 60 seconds, clamped to 5–600).

**Manual reset.** Delete `data/provider_health.json` to clear all cooldowns. The next call starts with every key available.

### 3.5 Rate Limiting

Each provider gets its own `AsyncRateLimiter` from `default_rate_limiter_registry`, keyed by `<provider>_llm`. The rate limit is `settings.llm_rate_limit_per_minute` (default 15). The limiter is acquired inside `_make_request` before the HTTP call.

### 3.6 Response Caching

**Eligibility.** A request is cacheable when `temperature == 0.0`. Any non-zero temperature bypasses the cache.

**Cache key.** `_cache_key_for(request)` builds a stable hash of the provider, model, serialized messages, temperature, max_tokens, and response format. Different prompts produce different keys; identical prompts at temperature 0 produce the same key.

**TTL.** 86400 seconds (24 hours). **Maximum entries.** 5000.

**Invalidation.** Manual: delete the cache directory or call `default_cache_registry.get("llm_response").clear()`.

### 3.7 Token Hooks

Any component that wants to observe token usage registers a hook via `manager.register_token_hook(callback)`. After every successful call, `_report_token_usage` invokes each hook with the model, provider, input tokens, output tokens, and total tokens. The agent's `CostTracker` registers itself here so that agent token accounting receives every call made through the shared provider manager.

### 3.8 Error Translation

The manager catches `httpx` errors and provider-specific errors and re-raises them as typed exceptions:

| Error | When |
| :--- | :--- |
| `ProviderAuthError` | HTTP 401 or 403 |
| `ProviderRateLimitError` | HTTP 429 |
| `ProviderTimeoutError` | Request timeout |
| `ProviderResponseError` | Non-JSON body, missing content, malformed provider response |
| `ModelNotFoundError` | HTTP 404 on a model path |
| `ProviderError` | Anything else |

Every error carries a `details` dict with the provider, status code (when applicable), and a shortened message. No caller sees an `httpx` exception.

---

## 4. Router

**Where it runs.** `choose_models_for_task(task_name, limit)` returns a list of `ModelReference` objects. Called by the consensus ranker, the learning path builder, the path enhancer, the source summarizer, the query intelligence module, and the agent planner.

### 4.1 Task to Model Class

The router maps each task name to a model role (fast, strong, judge, code, embedding).

| Task name | Class | Function called |
| :--- | :--- | :--- |
| `ranking` | strong | `get_strong_model_references(limit)` |
| `query_expansion`, `query_intelligence`, `summarization` | fast | `get_fast_model_references(limit)` |
| `learning_path`, `path_enhancement` | strong | `get_strong_model_references(limit)` |
| `judge` | judge | `[get_judge_model_reference()]` |
| `code` | code | `[get_code_model_reference()]` |
| `embedding` | embedding | `[get_embedding_model_reference()]` |
| Any other task | fast | `get_fast_model_references(limit)` |

The mapping is implemented inside `choose_models_for_task`. A task name that does not match an explicit branch falls through to fast.

### 4.2 Model Chains

Each role has a chain of models built from `Settings`.

**Fast chain.** `primary_fast_model` followed by `fallback_fast_1`, `fallback_fast_2`, `fallback_fast_3`. Default chain: `qwen/qwen3.8-27b` → `ministral-3b-2512` → `gemini-3.5-flash-lite` → `openai/gpt-oss-20b`.

**Strong chain.** `primary_strong_model` followed by `fallback_strong_1`, `fallback_strong_2`, `fallback_strong_3`. Default chain: `openai/gpt-oss-120b` → `gemma-4-31B-it` → `MiniMax-M2.7` → `ministral-14b-2512`.

**Judge, code, embedding.** Single-model chains from `ensemble_judge_model`, `code_model`, and `embedding_model`.

Every model ID in a chain is wrapped in a `ModelReference` with a `provider` field detected from the model name or from an explicit `provider/model` prefix, a `role` field matching the chain, and a priority and weight.

### 4.3 Provider Detection

`_detect_provider(model_id)` resolves the provider from the model ID.

1. **Explicit prefix.** If the model ID starts with `provider/`, the prefix is matched against `ProviderName` case-insensitively and used if it matches.
2. **Known provider hints.** Otherwise, model-name patterns are checked: `gpt-oss`, `qwen` → `GROQ`; `gemini` → `GOOGLE`; `mistral`, `ministral`, `codestral` → `MISTRAL`; `llama`, `deepseek` → matches by prefix; `gemma`, `minimax`, `samba` → `SAMBANOVA`.
3. **Fallback.** When no hint matches, the provider defaults to `MISTRAL`.

The detection logic is used when a model is referenced by bare model ID (as in `Settings` model fields) rather than by an explicit `provider/model` prefix.

### 4.4 Task Selection Function

`choose_models_for_task(task_name, limit=3)` is the single entry point used by the ranking layer.

```
def choose_models_for_task(task_name, limit=3):
    if task_name == "ranking": return get_strong_model_references(limit)
    if task_name in {"query_expansion","query_intelligence","summarization"}:
        return get_fast_model_references(limit)
    if task_name == "learning_path": return get_strong_model_references(limit)
    if task_name == "path_enhancement": return get_strong_model_references(limit)
    if task_name == "judge": return [get_judge_model_reference()]
    if task_name == "code": return [get_code_model_reference()]
    if task_name == "embedding": return [get_embedding_model_reference()]
    return get_fast_model_references(limit)
```

Agent-specific helpers (`get_agent_fast_model_reference`, `get_agent_strong_model_reference`, and their plural variants) select model references for the autonomous controller, respecting `AGENT_FAST_MODEL`, `AGENT_STRONG_MODEL`, and `AGENT_JUDGE_MODEL` when set.

---

## 5. Ensemble Engine

**Where it runs.** `EnsembleEngine.run(request)` takes an `EnsembleRequestSchema` and returns an `EnsembleResultSchema` containing one `EnsembleVote` per model. Called by the consensus ranker and the aggregator.

### 5.1 Concurrent Dispatch

The engine dispatches the same prompt to every `ModelReference` in `request.models` concurrently using `asyncio.gather` with per-model error isolation. Each model runs `_run_model`, which:

1. Builds messages from the request prompt and any system prompt in `request.context`.
2. Validates the request through the guardrails.
3. Calls `LLMProviderManager.complete`.
4. Parses the response through `_parse_output`: raw text is returned as-is if the request does not expect JSON, otherwise `parse_json_response` extracts structured data.
5. Records an `EnsembleVote` with provider, model, output, latency, success, and error.

A failure in one model's task does not affect the others. Each vote is a separate `EnsembleVote` with its own `success` flag.

### 5.2 Vote Fingerprinting

`_vote_fingerprint(output)` produces a `VoteFingerprint` — a normalized representation of a vote's output used for agreement comparison. The fingerprint is based on the `rankings` array when present. Two votes with the same fingerprint are considered identical for agreement counting. Order does not matter for the fingerprint; only the set of `(source_id, rank, score)` tuples does.

The fingerprint is a hash of the sorted tuple list. Two rankings that produce the same ordered list have the same fingerprint regardless of the models that produced them.

### 5.3 Agreement Computation

`_majority_output` compares the fingerprints of every successful vote.

- If no votes succeeded, the result is `(None, 0.0, "none")`.
- If the top fingerprint covers more than `threshold × total`, that output wins with agreement `count/total` and mode `"strict"`.
- If no strict majority, the engine checks whether the top two fingerprints have the same top-ranked source (a "loose" match). If so, the higher-ranked one wins with the combined agreement and mode `"loose"`.
- Otherwise, the result is `(None, best_agreement, "disagreement")`.

The threshold is `request.threshold` (default 0.7). The `voting_mode` determines whether strict or loose comparison is used; the ensemble's default is `majority`.

### 5.4 EnsembleResult Shape

```
EnsembleResultSchema:
    task_name: str
    final_output: Any
    agreement_score: float          # 0.0 to 1.0
    agreement_kind: str             # "strict" | "loose" | "disagreement" | "none" | "insufficient"
    voting_mode: str
    votes: list[EnsembleVote]
    threshold: float
```

`final_output` is the majority output when agreement clears the threshold. When `agreement_kind` is `"disagreement"`, `final_output` is `None` and the aggregator proceeds to the judge.

---

## 6. Consensus Aggregator

**Where it runs.** `ConsensusAggregator.aggregate(request, ensemble_result)` returns a `ConsensusResult`. Called by the consensus ranker when the mode requires multi-model aggregation.

### 6.1 Aggregation Modes

The aggregator's behaviour depends on `ensemble_result.agreement_kind`:

| agreement_kind | Action |
| :--- | :--- |
| `strict` | Use the majority output as the final result. `judge_used = False`. |
| `loose` | Use the majority output as the final result. `judge_used = False`. |
| `disagreement` | Invoke the judge model. |
| `insufficient` | Use `_fallback_output` (highest-weighted successful vote). |
| `none` | Use `_fallback_output`. |

`_fallback_output` scores each vote by `(vote.provider, vote.model_id)` weight from `request.models`, and returns the highest-weighted successful vote's output. This gives a deterministic answer even when the ensemble could not agree.

### 6.2 Judge Invocation

When `agreement_kind == "disagreement"` and `request.judge_model` is set, `_run_judge` runs.

1. **Prompt.** `build_consensus_judge_prompt(task_name, original_prompt, votes)` constructs a prompt containing the original prompt and every vote's output. The prompt demands a JSON object with `final_output`, `agreement_score`, and `reasoning`.
2. **Call.** The judge model is called through `LLMProviderManager` with the same ensemble request context. The response is parsed with `parse_json_object_response`.
3. **Recovery.** If the parse produces a payload without `final_output`, `_recover_final_output` tries to find the output under alternative keys (`output`, `answer`, `result`, `best_output`, `selected_output`, or any nested object containing a `rankings` list).
4. **Retries.** When the judge returns a payload with no usable `final_output`, the aggregator retries the judge up to `judge_max_attempts` (from ranking config; default 1). Each retry uses the same prompt.
5. **Failure.** If the judge fails on every attempt, `_fallback_output` runs and the result records `judge_used = False`.

**Judge system prompt.** `system_consensus_judge()` returns the judge's system message. It instructs the judge to pick the most accurate, complete, safe output, to return only valid JSON, and to use the exact key `final_output`.

### 6.3 Recovery and Fallback

`_recover_final_output` runs when the judge response does not have a top-level `final_output` key. It searches in order:

1. The response itself if it contains a `rankings` key.
2. Any nested value that is a dict with `rankings`.
3. Any nested value that is a list (treated as the rankings array).
4. Any value under `_WRAPPER_KEYS` (`output`, `answer`, `result`, `best_output`, `selected_output`).

A successful recovery returns the recovered output plus the original `agreement_score` and `reasoning`. An unrecovered response falls through to `_fallback_output`.

### 6.4 ConsensusResult Shape

```
ConsensusResult:
    final_output: Any               # the selected ranking or output
    agreement_score: float          # 0.0 to 1.0
    voting_mode: VotingMode         # majority | weighted | unanimous | judge
    votes: list[EnsembleVote]       # all votes including judge call
    reasoning: str | None           # judge's reasoning when judge_used=True
    judge_used: bool
```

`judge_used` is true only when the judge produced a usable output. The consensus ranker uses this flag to log whether the judge resolved a disagreement.

---

## 7. Guardrails

**Where it runs.** `validate_llm_request(request)` and `validate_llm_response(response)` are called before every provider call and after every provider response, across the ensemble engine, the aggregator, the rankers, the summarizers, and the RAG generator.

### 7.1 Secret Redaction

`redact_secrets(text)` scans a string for patterns matching API keys, bearer tokens, and provider key prefixes. Matches are replaced with `***REDACTED***`. The guardrails module exposes this for callers that log or persist raw text.

`contains_secrets(text)` returns true when a string matches any secret pattern. Used before saving prompts or responses to disk when `include_raw_response` is false.

### 7.2 Request Validation

`validate_llm_request(request)` enforces the following. Any violation raises `LLMRequestError`.

| Check | Condition |
| :--- | :--- |
| Model present | `request.model` is a non-empty string |
| Messages present | `request.messages` is a non-empty list |
| Message size | Each message's content is ≤ `MAX_MESSAGE_CHARS` (120000) |
| Temperature range | `0.0 ≤ temperature ≤ 1.0`; clamped on out-of-range |
| Max tokens range | `1 ≤ max_tokens ≤ 8192`; clamped on out-of-range |
| Message roles | Every message role is one of `system`, `user`, `assistant` |

Clamping does not raise; it silently corrects out-of-range temperature and max_tokens to the nearest valid value. Missing model or missing messages raises.

### 7.3 Response Validation

`validate_llm_response(response)`:

1. Sanitizes `response.content` with `sanitize_llm_output` (cleans control characters and normalizes whitespace).
2. Raises `LLMResponseParseError` if the content is empty and the request expected JSON.
3. Returns a validated response with the sanitized content.

Empty content that is not a JSON expectation is allowed and returned unchanged, so non-JSON responses (for example plain-text summaries) pass through.

---

## 8. Parser

**Where it runs.** `parse_json_response(text)`, `parse_json_object_response(text)`, `parse_json_array_response(text)`, and `parse_truncated_json_object(text)` extract structured data from raw model output.

### 8.1 Fence and Control Stripping

`strip_code_fences(text)` removes markdown code fences around the JSON. The pattern matches ` ```json ... ``` `, ` ``` ... ``` `, and bare fences. The stripped text is what the parser attempts to load.

Before JSON decoding, `_repair_json_text` strips ASCII control characters that would break the JSON parser (bytes outside the printable ASCII range, except for valid escape sequences).

### 8.2 JSON Repair

`_try_loads` attempts `json.loads` on a candidate string. If that fails:

1. `_TRAILING_COMMA_RE` removes trailing commas before `}` or `]`.
2. The repaired string is loaded again.
3. If that fails, the candidate is wrapped in brackets `[...]` and loaded, which rescues bare arrays returned without their surrounding brackets.

If all attempts fail, the function returns `None`.

### 8.3 Truncated JSON Recovery

`parse_truncated_json_object(text)` recovers a partial JSON object that was cut mid-stream by a token limit. The algorithm:

1. **Balanced-object scan.** `_extract_first_json(text)` finds the first `{` and attempts to find a matching `}` by counting braces. If found, that object is loaded.
2. **Complete array elements.** `_extract_complete_objects_from_array(text)` scans for a `[` in the truncated text and extracts the largest set of complete `{...}` objects before the cut point. The function returns a partial array containing only the complete items.
3. **Key recovery.** If a top-level key was partially written (`"rankings": [`, `"steps": [`), the partial array is wrapped under that key and returned.
4. **Wrapping.** If the recovered items belong to an unknown key, the parser tries `{"rankings": [...]}` as the fallback wrapper.

The consensus ranker and the learning path builder both use this function to recover a partially written response. On success, the pipeline continues with the recovered data. On failure, the pipeline falls back to the next alternative (heuristic ranking, heuristic path).

### 8.4 Parse Helpers

| Function | Purpose |
| :--- | :--- |
| `parse_json_response(text)` | Returns the parsed JSON value (object, array, or scalar) |
| `parse_json_object_response(text)` | Returns a dict; raises `LLMResponseParseError` if the parsed value is not a dict |
| `parse_json_array_response(text)` | Returns a list; raises if the parsed value is not a list |
| `safe_parse_llm_json(text, default=None)` | Returns `default` on parse failure instead of raising |
| `parse_json_or_text(text)` | Returns parsed JSON if possible, otherwise the original text |
| `extract_json_candidate(text)` | Returns the first JSON candidate in the text without attempting to load it |

All helpers accept the raw model content after fence stripping. Callers that expect JSON use `parse_json_object_response` or `parse_json_array_response`; callers that might receive plain text use `parse_json_or_text` or `safe_parse_llm_json`.

---

## 9. Prompt Layer

### 9.1 System Prompts

Five system prompt builders produce the system messages for the main task types:

| Function | Used by |
| :--- | :--- |
| `system_research_ranker()` | Consensus ranker, LLM ranker |
| `system_learning_path_builder()` | Learning path builder |
| `system_consensus_judge()` | Consensus aggregator judge call |
| `system_universal_query_doctor()` | Query intelligence LLM enhancement |
| `system_domain_detector()` | Domain detection LLM enhancement |

Each returns a single string that is passed to the LLM provider as the `system` message.

### 9.2 Builder Functions

Prompt builders assemble the user message for each task type. Each builder takes the task-specific inputs and returns a formatted string ready for the provider.

| Function | Task | Inputs |
| :--- | :--- | :--- |
| `build_source_ranking_prompt(topic, goal, level, sources)` | Ranking | Query fields, serialized source list |
| `build_learning_path_prompt(topic, goal, level, ranked_sources, tier)` | Learning path | Query fields, serialized sources, prompt tier (`compact` / `full` / `minimal`) |
| `build_consensus_judge_prompt(task_name, original_prompt, votes)` | Judge | Task name, original prompt, list of vote outputs |
| `build_source_summary_prompt(source)` | Summarization | Single source |
| `build_difficulty_classification_prompt(source)` | Difficulty | Single source |
| `build_universal_query_prompt(topic, goal, level)` | Query intelligence | Query fields |
| `build_domain_detection_prompt(topic, goal, level)` | Domain detection | Query fields |
| `build_catalog_prompt(question, snapshot)` | RAG catalog | Question, snapshot |

**Level and topic rules.** The ranking builder, the learning path builder, and the learning-path prompt variants include embedded rules that:

- Force beginner-friendly sources above advanced research papers for beginner requests.
- Force every input source to appear in the output.
- Instruct off-topic sources to be scored below `min_llm_score`.
- Require the output to match a strict JSON shape.

These rules are not configurable; they are part of the prompt text.

**Prompt tiers for the learning path.** The learning path prompt has three tiers. `compact` is used on the balanced and deep modes (the default). `full` and `minimal` exist for other cases and are not currently the default on any mode.

### 9.3 On-Disk Prompt Files

Ten prompt template files live in `prompts/`. These are the reference templates that correspond to the builder functions in `llm/prompts.py`. The builder functions produce the final prompt text and include the embedded rules above; the on-disk templates document the structure of each prompt and can be edited for local experimentation.

| File | Task |
| :--- | :--- |
| `prompts/ranking_prompt.txt` | Source ranking (mirror of the ranking builder) |
| `prompts/search_ranking.txt` | Alternative ranking prompt |
| `prompts/learning_path_prompt.txt` | Learning path (simple form) |
| `prompts/learning_path.txt` | Learning path (extended form) |
| `prompts/consensus_judge.txt` | Judge system prompt |
| `prompts/aggregator_prompt.txt` | Aggregator system prompt |
| `prompts/router_prompt.txt` | Task router prompt |
| `prompts/difficulty_prompt.txt` | Difficulty classifier |
| `prompts/source_summary_prompt.txt` | Source summarizer (simple) |
| `prompts/source_summary.txt` | Source summarizer (extended) |
| `prompts/relevance_filter_prompt.txt` | LLM relevance filter (deep mode) |

**Loading.** `llm/prompts.py` builds prompt text in code. The on-disk files are loaded by the LLM relevance filter (`search/llm_relevance.py`) which reads `prompts/relevance_filter_prompt.txt` and substitutes the `<<<CONCEPT>>>`, `<<<QUERY>>>`, `<<<LEVEL>>>`, and `<<<SOURCES>>>` markers. Other builders produce their prompts in code, but the on-disk files document the corresponding structure.

**Editing.** Changing a prompt in `llm/prompts.py` changes every caller that uses that builder. Changing a file in `prompts/` changes only the caller that loads that specific file. The two are not kept in sync automatically.

---

## 10. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/ranking.md](ranking.md) | Heuristic scoring, gates, consensus ranking, learning path construction |
| [docs/retrieval.md](retrieval.md) | Vector store, hybrid retrieval, catalog mode, chat engine |
| [docs/agent.md](agent.md) | Controller, loop, planner, memory, tools |
| [docs/pipeline.md](pipeline.md) | Per-stage pipeline contract including LLM relevance filter and ranking |
| [docs/configuration.md](configuration.md) | Model chains, provider keys, cooldown settings, routing rules |
| [docs/architecture.md](architecture.md) | LLM layer position in the eight-layer map |