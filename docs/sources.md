# ATHENA Sources Reference

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Reference |
| Target Audience | Contributors, integrators |
| Last Updated | 2026-12-14 |
| Status | Current |

---

## Table of Contents

- [ATHENA Sources Reference](#athena-sources-reference)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. BaseHTTPClient Contract](#2-basehttpclient-contract)
    - [2.1 Class Attributes](#21-class-attributes)
    - [2.2 Constructor](#22-constructor)
    - [2.3 Rate Limiting](#23-rate-limiting)
    - [2.4 Retries and Backoff](#24-retries-and-backoff)
    - [2.5 Caching](#25-caching)
    - [2.6 Connection Pooling and Loop Safety](#26-connection-pooling-and-loop-safety)
    - [2.7 Error Translation](#27-error-translation)
    - [2.8 Source Mapping Helpers](#28-source-mapping-helpers)
  - [3. Platform Client Table](#3-platform-client-table)
  - [4. Domain to Platform Mapping](#4-domain-to-platform-mapping)
  - [5. Keyless Fallback Platforms](#5-keyless-fallback-platforms)
  - [6. Disabled Platforms](#6-disabled-platforms)
  - [7. Platform Health File](#7-platform-health-file)
  - [8. Related Documents](#8-related-documents)

---

## 1. Purpose and Scope

This document describes the client layer: how ATHENA talks to every external source platform, what each client does, which platforms are enabled, and how platform health is tracked across runs.

Every platform client inherits from `BaseHTTPClient`. The base class supplies rate limiting, retry, caching, timeouts, connection pooling, and error translation. Each concrete client only implements three things: how to build the request, how to parse the response, and how to map the response into the shared `Source` model.

---

## 2. BaseHTTPClient Contract

Declared in `clients/base_client.py`. Every platform client inherits from it and sets `platform_name` to a value from `SourcePlatform`.

### 2.1 Class Attributes

| Attribute | Value | Purpose |
| :--- | :--- | :--- |
| `platform_name` | set per subclass | Overrides for logging and config lookup |
| `retryable_status_codes` | `(429, 500, 502, 503, 504)` | HTTP codes that trigger a retry |
| `permanent_status_codes` | `(400, 401, 403, 404, 422)` | HTTP codes that abort immediately |

### 2.2 Constructor

`__init__(base_url, rate_limit, period_seconds, cache_enabled, cache_ttl_seconds, timeout, max_retries, retry_backoff_seconds, default_headers)`.

The constructor resolves values in this order:
1. Explicit argument.
2. `Settings` value from `.env`, for the seven platforms listed in `_settings_platform_rate_limit`.
3. `configs/sources.yaml` per-platform block (`rate_limit_per_minute`, `timeout_seconds`, `max_retries`, `retry_backoff_seconds`, `per_platform_timeout_seconds`).
4. `configs/sources.yaml` `fetch` block (`request_timeout_seconds`, `max_retries`, `retry_backoff_seconds`).
5. Built-in defaults from `core/constants.py`.

The final timeout is clamped to `[5.0, 120.0]` seconds. Retries are clamped to `[1, 4]`. Backoff is clamped to `[0.1, 10.0]` seconds.

### 2.3 Rate Limiting

Each client gets its own `AsyncRateLimiter` from `default_rate_limiter_registry`, keyed by `client_<platform_name>`. The limiter is a token bucket sized to `rate_limit` per `period_seconds`. Every request calls `await self._rate_limiter.acquire()` before sending. When a client receives HTTP 429, `report_rate_limit(penalty_seconds=60)` pauses the limiter for sixty seconds.

### 2.4 Retries and Backoff

`_request` runs up to `max_retries` attempts. Each attempt:
1. Acquires a rate-limiter slot.
2. Sends the request via `httpx.AsyncClient`.
3. On HTTP 200, returns the response.
4. On a retryable status code (429, 500, 502, 503, 504) and attempts remain, sleeps and retries.
5. On a permanent status code (400, 401, 403, 404, 422), raises `SourceFetchError` immediately.
6. On any other status, sleeps and retries.

**Backoff calculation.** `base = retry_backoff_seconds × 2^(attempt − 1)`. For HTTP 429 and 503, the base is raised to a minimum of 2.0 seconds and capped at 20.0 seconds. For other codes, it is capped at 10.0 seconds. Jitter adds a random value between 0 and 10 percent of the base.

**Retry-After header.** When the server sends `Retry-After`, its value is used instead of the calculated backoff, floored at 0.1 seconds.

### 2.5 Caching

Each client gets its own `MemoryCache` from `default_cache_registry`, keyed by `client_<platform_name>`. TTL defaults to `constants.CACHE_DEFAULT_TTL_SECONDS` (86400 seconds). Cache keys are built by `build_cache_key(platform, "search", query, max_results)`. Cache is checked before `_request` is sent and updated after a successful response.

### 2.6 Connection Pooling and Loop Safety

`_get_client` returns a cached `httpx.AsyncClient` bound to the running event loop. If the running loop differs from the one the client was created on, the old client is closed and a new client is created. The pool allows `max_connections=20`, `max_keepalive_connections=5`. Follow-redirects is enabled.

If the event loop the old client is bound to is still alive, the old client is closed with `asyncio.run_coroutine_threadsafe` to avoid a "different loop" error. If the loop is dead, `safe_aclose` is used.

### 2.7 Error Translation

All platform-specific exceptions are caught inside `_request` and `_get_json` and re-raised as `SourceFetchError` with a standardized `details` dict containing `url`, `status_code`, `error`, and (for HTTP errors) a 300-character snippet of the response body. The rest of the system never sees an `httpx` exception.

### 2.8 Source Mapping Helpers

| Helper | Purpose |
| :--- | :--- |
| `_build_url(url_or_path)` | Joins a relative path onto `base_url`, or returns an absolute URL unchanged |
| `_clean_url(url)` | Normalizes protocol-relative URLs to `https:` and adds `https://` when missing |
| `_make_source_id(platform, identifier)` | Returns a stable hash of `{platform, identifier}` for the source's `source_id` |
| `_parse_datetime(value)` | Parses ISO-8601, RFC-3339, or plain date strings to a timezone-aware `datetime` |
| `_parse_year(value)` | Returns an integer year in `[0, 2100]`, or `None` |

---

## 3. Platform Client Table

Twenty-five platform clients exist. Twenty-three inherit from `BaseHTTPClient`; the two OpenStax-adjacent clients (`OpenstaxClient`, `MitOcwClient`, `LibretextsClient`) and several academic clients implement their own HTTP loop internally but preserve the same `search(query, max_results) -> list[Source]` contract. `SourceFetcher._validate_registry` checks that every declared platform has a callable `search` method before any run starts.

| Platform | Client class | Endpoint | Auth | Source type | Enabled | Rate limit (per min) |
| :--- | :--- | :--- | :--- | :--- | :---: | ----: |
| `arxiv` | `ArxivClient` | `export.arxiv.org/api` | None | research_paper | Yes | 5 |
| `semantic_scholar` | `SemanticScholarClient` | `api.semanticscholar.org/graph/v1` | Optional (`SEMANTIC_SCHOLAR_API_KEY`) | research_paper | Yes | 3 / 30 with key |
| `openalex` | `OpenAlexClient` | `api.openalex.org` | None | research_paper | Yes | 10 |
| `crossref` | `CrossrefClient` | `api.crossref.org/works` | None | research_paper | Yes | 20 |
| `europe_pmc` | `EuropePmcClient` | `ebi.ac.uk/europepmc/webservices/rest` | None | research_paper | Yes | 20 |
| `pubmed` | `PubmedClient` | `eutils.ncbi.nlm.nih.gov/entrez/eutils` | None | research_paper | Yes | 60 |
| `doaj` | `DoajClient` | `doaj.org/api` | None | research_paper | Yes | 20 |
| `core` | `CoreClient` | `api.core.ac.uk/v3` | `CORE_API_KEY` | research_paper | **No** | 10 |
| `zenodo` | `ZenodoClient` | `zenodo.org/api/records` | None | dataset | Yes | 20 |
| `wikipedia` | `WikipediaClient` | `en.wikipedia.org/api/rest_v1` + Action API | None | documentation | Yes | 8 |
| `wikibooks` | `WikibooksClient` | `en.wikibooks.org/w/api.php` | None | book | Yes | 8 |
| `wikiversity` | `WikiversityClient` | `en.wikiversity.org/w/api.php` | None | course | Yes | 8 |
| `openstax` | `OpenstaxClient` | `openstax.org/search` | None | course | Yes | 8 |
| `mit_ocw` | `MitOcwClient` | `ocw.mit.edu/search/` | None | course | Yes | 8 |
| `libretexts` | `LibretextsClient` | `libretexts.org` | None | course | **No** | 8 |
| `open_library` | `OpenLibraryClient` | `openlibrary.org/search.json` | None | book | Yes | 20 |
| `internet_archive` | `InternetArchiveClient` | `archive.org/advancedsearch.php` | None | book | Yes | 10 |
| `github` | `GithubClient` | `api.github.com` | Optional (`GITHUB_TOKEN`) | repository | Yes | 10 |
| `huggingface` | `HuggingFaceClient` | `huggingface.co/api` | Optional (`HUGGINGFACE_TOKEN`) | model | Yes | 20 |
| `web` | `WebSearchClient` | DuckDuckGo HTML + Instant Answer | None | documentation | **No** | 5 |
| `tavily` | `TavilyClient` | `api.tavily.com` | `TAVILY_API_KEY` | documentation | **No** | 10 |
| `exa` | `ExaClient` | `api.exa.ai` | `EXA_API_KEY` | documentation | **No** | 10 |
| `serper` | `SerperClient` | `google.serper.dev` | `SERPER_API_KEY` | documentation | **No** | 10 |
| `serpapi` | `SerpApiClient` | `serpapi.com` | `SERPAPI_API_KEY` | documentation | **No** | 10 |
| `jina` | `JinaClient` | `r.jina.ai` / `s.jina.ai` | `JINA_API_KEY` | documentation | **No** | 20 |

**Rate limits.** The rate-limit column reflects `configs/sources.yaml` per-platform values. `Settings` also declares per-platform rate limits for seven platforms (`arxiv`, `semantic_scholar`, `openalex`, `github`, `wikipedia`, `huggingface`, `web`); those values override the YAML when set. See [docs/configuration.md](configuration.md) section 9 for the precedence.

**Auth column.** An empty cell means the platform is queried without credentials. An `Optional (...)` entry means the client works without a key at a lower rate limit and uses the key when present. A required key means the platform is skipped entirely when the key is missing.

**Endpoint column.** The base URL is set by the constructor. Individual clients build paths against it. See the client module for exact endpoint paths.

---

## 4. Domain to Platform Mapping

Each domain in `configs/domains.yaml` declares a platform list plus per-level variants (`beginner_platforms`, `intermediate_platforms`, `advanced_platforms`) and per-level boost/suppress rules. The mapping below reflects the shipped `platforms` list per domain, in the order declared. Beginner and advanced variants are not shown — they are subsets.

| Domain | Platforms |
| :--- | :--- |
| `general` | wikipedia, open_library, internet_archive, wikibooks, openstax, libretexts, wikiversity, mit_ocw, openalex, crossref, doaj |
| `education` | openstax, mit_ocw, libretexts, wikiversity, wikibooks, wikipedia, open_library, internet_archive |
| `chemistry` | openstax, libretexts, wikibooks, wikipedia, wikiversity, open_library, internet_archive, pubmed, europe_pmc, openalex, crossref, doaj, arxiv |
| `biology` | openstax, libretexts, wikibooks, wikipedia, wikiversity, open_library, internet_archive, pubmed, europe_pmc, openalex, crossref, doaj |
| `medicine` | pubmed, europe_pmc, openalex, crossref, doaj, wikipedia, openstax, libretexts, wikiversity, open_library, internet_archive |
| `computer_science` | arxiv, github, huggingface, openalex, crossref, doaj, wikipedia, libretexts, openstax, wikibooks, wikiversity, open_library, internet_archive |
| `mathematics` | arxiv, openalex, crossref, doaj, wikipedia, libretexts, openstax, wikibooks, wikiversity, open_library, internet_archive |
| `physics` | arxiv, openalex, crossref, doaj, wikipedia, libretexts, openstax, wikibooks, wikiversity, open_library, internet_archive |
| `law` | open_library, internet_archive, wikipedia, wikiversity, wikibooks, openalex, crossref, doaj |
| `humanities` | open_library, internet_archive, wikipedia, wikibooks, wikiversity, openalex, crossref, doaj |
| `social_science` | openalex, crossref, doaj, wikipedia, open_library, internet_archive, wikiversity, libretexts, openstax |

**Universal platforms.** `domains.yaml` also declares a `defaults.universal_platforms` list used when no domain confidence is high enough or when a domain's platform list is too small. The list contains fifteen platforms: `arxiv`, `openalex`, `crossref`, `doaj`, `europe_pmc`, `pubmed`, `zenodo`, `wikipedia`, `open_library`, `internet_archive`, `wikibooks`, `openstax`, `libretexts`, `wikiversity`, `mit_ocw`.

**Resolution path.** `DomainRegistry.get_platforms_for_domains` resolves a domain list to platforms in this order: for each domain, take its `platforms` list, follow any `fallback_domains`, and — when `include_universal` is set — add the universal list if the combined count is below the minimum. Disabled platforms are filtered out before the fetch stage runs.

**Beginner augmentation.** When the query's `level_profile` is `beginner`, `mixed`, or `balanced`, the search orchestrator appends eight beginner platforms to the fetch list if missing: `wikipedia`, `wikibooks`, `wikiversity`, `openstax`, `libretexts`, `mit_ocw`, `open_library`, `internet_archive`.

---

## 5. Keyless Fallback Platforms

When a run retrieves fewer sources than the mode's `min_sources` and fewer than `min_sources_before_fallback` (10 by default), `SourceFetcher` queries a fallback list of platforms that need no API key. The list is defined in `constants.DEFAULT_KEYLESS_FALLBACK_PLATFORMS`.

**Fallback list (17 platforms).**

`arxiv`, `semantic_scholar`, `openalex`, `crossref`, `europe_pmc`, `pubmed`, `doaj`, `zenodo`, `open_library`, `internet_archive`, `wikibooks`, `wikiversity`, `openstax`, `mit_ocw`, `wikipedia`, `github`, `huggingface`.

**How the list is used.** The fetcher takes the caller's attempted platform set and removes any platform already tried. The remaining platforms are filtered by the level profile (research-only platforms are deprioritised for beginner requests; beginner platforms are deprioritised for advanced requests). The filtered set is queried with the same expanded queries and the same `max_results`. Any source returned is merged into the main list with `_merge_sources`.

**Config override.** The fallback list can be overridden by setting `search.fallback_platforms` in `configs/settings.yaml` or `SEARCH_FALLBACK_PLATFORMS` in `.env`. The fetcher reads this value through `_search_setting("fallback_platforms", ...)`.

**Fallback toggle.** The whole keyless fallback stage is gated by `search.keyless_fallback_enabled` (default `true`, via `constants.KEYLESS_FALLBACK_ENABLED`). Setting this to `false` disables the fallback and the pipeline proceeds with whatever the primary fetch returned.

---

## 6. Disabled Platforms

Eight of the twenty-five platforms are disabled by default in `configs/sources.yaml`. Disabled platforms are not queried by `SourceFetcher` because `_platform_usable` returns `false` for them.

| Platform | Reason for being disabled | How to enable |
| :--- | :--- | :--- |
| `core` | Requires `CORE_API_KEY`; not configured at default install | Set `CORE_API_KEY` in `.env`, then set `core.enabled: true` in `configs/sources.yaml` |
| `libretexts` | Scraped HTML search; noisy results at default | Set `libretexts.enabled: true` in `configs/sources.yaml` |
| `web` | DuckDuckGo scraping; low signal quality | Set `web.enabled: true` in `configs/sources.yaml` |
| `tavily` | Requires `TAVILY_API_KEY` | Set key in `.env`, then enable in `sources.yaml` |
| `exa` | Requires `EXA_API_KEY` | Set key in `.env`, then enable in `sources.yaml` |
| `serper` | Requires `SERPER_API_KEY` | Set key in `.env`, then enable in `sources.yaml` |
| `serpapi` | Requires `SERPAPI_API_KEY` | Set key in `.env`, then enable in `sources.yaml` |
| `jina` | Requires `JINA_API_KEY` | Set key in `.env`, then enable in `sources.yaml` |

**Why these platforms.** The five API-key-gated search platforms (`tavily`, `exa`, `serper`, `serpapi`, `jina`) and `core` are commercial or require signup. They are provided so that users who hold the keys can opt in. `libretexts` is a scraped HTML search that produces inconsistent result quality at default settings; it can be enabled for humanities and law topics where it tends to perform better. `web` is a DuckDuckGo HTML scrape; it is disabled because its noise level tends to hurt ranking quality more than it helps coverage.

**Enum drift.** `SourcePlatform` in `core/models.py` declares three platforms that have no entry in `configs/sources.yaml` and no client module: `datacite`, `stack_exchange`, `hacker_news`. They can be constructed in code but cannot be fetched.

---

## 7. Platform Health File

**Location.** `data/platform_health.json`. Written by `utils/platform_health.py`. Used by `SourceFetcher._platform_usable` and by individual clients that mark themselves degraded.

**Shape.** A JSON object keyed by platform name. Each entry records the platform's current status and the last transition timestamp.

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `status` | string | `healthy`, `degraded`, or `unavailable` |
| `reason` | string | Reason code for the last status transition (for example `rate_limit_429`) |
| `degraded_until` | ISO-8601 timestamp | When the platform becomes usable again after a degradation |
| `last_success_at` | ISO-8601 timestamp | Last successful fetch |
| `last_failure_at` | ISO-8601 timestamp | Last failed fetch |
| `consecutive_failures` | integer | Failure count since the last success |
| `consecutive_successes` | integer | Success count since the last failure |

**Writers.**

- `SourceFetcher._fetch_one` marks a platform degraded for 60 seconds when the client raises an error whose message contains `429` or `rate limit`.
- `SemanticScholarClient` marks itself degraded on rate-limit responses with a longer cooldown (`_mark_rate_limited`).
- `SemanticScholarClient` marks itself auth-failed on 401 and 403 (`_mark_auth_failure`).
- Other clients that receive a rate-limit response call `PlatformHealthTracker.mark_degraded` directly.

**Readers.**

- `SourceFetcher._platform_usable` calls `PlatformHealthTracker.is_usable(platform)`. When the tracker returns `false`, the platform is skipped for the current run. This is how a platform that degraded in a previous run is temporarily excluded from the fetch list.
- The CLI's `doctor` command reads the health file to report which platforms are currently degraded or unavailable.

**Persistence.** The tracker persists state to disk on every status transition. A new process reads the file at startup, so degradations survive across runs and across restarts. When `degraded_until` is in the past, the platform's status resets to `healthy`.

**Manual reset.** Delete `data/platform_health.json` to clear all platform health state. The next run starts with every platform healthy. This is safe — the file only contains health metadata, not source data.

---

## 8. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/pipeline.md](pipeline.md) | Per-stage contract including the fetch stage |
| [docs/architecture.md](architecture.md) | Eight-layer map, client layer responsibilities |
| [docs/configuration.md](configuration.md) | `sources.yaml` platform enablement, `Settings` rate-limit overrides |
| [docs/ranking.md](ranking.md) | How fetched sources are scored and ranked |
