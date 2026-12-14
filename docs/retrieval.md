# ATHENA Retrieval Reference

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Reference |
| Target Audience | Contributors, integrators, operators |
| Last Updated | 2026-12-14 |
| Status | Current |

---

## Table of Contents

- [ATHENA Retrieval Reference](#athena-retrieval-reference)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. The Retrieval Layer in One View](#2-the-retrieval-layer-in-one-view)
  - [3. Vector Store](#3-vector-store)
    - [3.1 Database File and Location](#31-database-file-and-location)
    - [3.2 Schema: Four Tables and Two FTS5 Indexes](#32-schema-four-tables-and-two-fts5-indexes)
    - [3.3 Embedding Storage Format](#33-embedding-storage-format)
    - [3.4 Adaptive Minimum Score](#34-adaptive-minimum-score)
    - [3.5 Chunking](#35-chunking)
    - [3.6 Document Metadata and Domain Classification](#36-document-metadata-and-domain-classification)
  - [4. Embedder](#4-embedder)
    - [4.1 API and Batching](#41-api-and-batching)
    - [4.2 Retry and Backoff](#42-retry-and-backoff)
    - [4.3 Chunked Indexing Configuration](#43-chunked-indexing-configuration)
    - [4.4 Parent-Only Fallback](#44-parent-only-fallback)
  - [5. Hybrid Retrieval](#5-hybrid-retrieval)
    - [5.1 Keyword Search (FTS5)](#51-keyword-search-fts5)
    - [5.2 Semantic Search](#52-semantic-search)
    - [5.3 Hybrid v1: Parent-Only Combination](#53-hybrid-v1-parent-only-combination)
    - [5.4 Hybrid v2: Chunk-vs-Parent Routing](#54-hybrid-v2-chunk-vs-parent-routing)
    - [5.5 Chunk Search](#55-chunk-search)
    - [5.6 Score Normalisation](#56-score-normalisation)
  - [6. Reranker](#6-reranker)
    - [6.1 Blended Similarity](#61-blended-similarity)
    - [6.2 Adaptive Blend Weight](#62-adaptive-blend-weight)
    - [6.3 Stored Embedding Reuse](#63-stored-embedding-reuse)
  - [7. Chat Engine](#7-chat-engine)
    - [7.1 Entry Point and Flow](#71-entry-point-and-flow)
    - [7.2 Question Classification](#72-question-classification)
    - [7.3 Conversation Shortcut](#73-conversation-shortcut)
    - [7.4 Catalog Delegation](#74-catalog-delegation)
    - [7.5 Corpus Retrieval Path](#75-corpus-retrieval-path)
    - [7.6 Passage Assembly](#76-passage-assembly)
    - [7.7 Answer Generation](#77-answer-generation)
    - [7.8 Confidence and Refusal](#78-confidence-and-refusal)
    - [7.9 Streaming](#79-streaming)
  - [8. Catalog Mode](#8-catalog-mode)
    - [8.1 Triggering Classification](#81-triggering-classification)
    - [8.2 Snapshot Construction](#82-snapshot-construction)
    - [8.3 Catalog Prompt and Answer](#83-catalog-prompt-and-answer)
    - [8.4 Confidence and Escalation](#84-confidence-and-escalation)
  - [9. Generator](#9-generator)
    - [9.1 Provider Race](#91-provider-race)
    - [9.2 Answer Styles](#92-answer-styles)
    - [9.3 Citation Extraction](#93-citation-extraction)
    - [9.4 Extractive Fallback](#94-extractive-fallback)
  - [10. Intent Router](#10-intent-router)
  - [11. Sessions and Conversation Persistence](#11-sessions-and-conversation-persistence)
    - [11.1 Conversation File Format](#111-conversation-file-format)
    - [11.2 Session Lifecycle](#112-session-lifecycle)
    - [11.3 Context Window](#113-context-window)
  - [12. Index Rebuild and JSON Migration](#12-index-rebuild-and-json-migration)
  - [13. Related Documents](#13-related-documents)

---

## 1. Purpose and Scope

This document describes the retrieval layer: how ATHENA stores indexed sources in SQLite, how it embeds and chunks them, how it retrieves passages for a chat question, how it decides between keyword search, semantic search, and a combination of the two, how the reranker refines the results, how the chat engine builds an answer, and how catalog questions are answered from a snapshot of the store.

This document covers the modules under `rag/`: `vector_store.py`, `embedder.py`, `reranker.py`, `chat_engine.py`, `catalog_service.py`, `catalog_handler.py`, `intent_router.py`, `generator.py`, `conversation.py`, `topic_analyzer.py`, `query_expander.py`, and `schemas.py`.

This document does not cover the LLM provider manager, prompt parsing, or guardrails — those are documented in [docs/providers.md](providers.md). It does not cover how the pipeline indexes its ranked sources into the vector store — that is documented in [docs/pipeline.md](pipeline.md) section 3.17.

---

## 2. The Retrieval Layer in One View

The retrieval layer has three responsibilities:

1. **Storage.** Embed source records, chunk them, and write both the parent document and its chunks into SQLite with FTS5 indexes on the text.
2. **Retrieval.** Given a question, decide whether to look at the corpus, at the conversation, or at the catalog. Retrieve candidate passages, rerank them, and return a ranked list.
3. **Generation.** Feed the ranked passages to a language model, produce an answer with citations, and compute a confidence value. Refuse when the corpus does not cover the question.

```mermaid
flowchart TD
    Q[Question] --> C{Classify}
    C -- corpus --> R{Route: chunk or parent?}
    C -- conversation --> Conv[Answer from history]
    C -- catalog --> Cat[Catalog Service]
    R -- chunk path --> CS[search_chunks]
    R -- parent path --> HS[hybrid_search]
    CS --> RR[Reranker]
    HS --> RR
    RR --> P[Build passages]
    P --> G[Generator]
    G --> A[Answer + citations + confidence]
    Cat --> A
    Conv --> A
```

**Two retrieval paths.** `hybrid_search` combines keyword and semantic matches over parent documents. `search_chunks` combines keyword and semantic matches over chunks and rolls them up to parent documents. `hybrid_search_v2` picks between the two based on a token-count gate. The chat engine calls `hybrid_search_v2`.

---

## 3. Vector Store

**Where it runs.** `VectorStore` in `rag/vector_store.py`. Singleton per database path within a process.

### 3.1 Database File and Location

Default path: `data/vector_store.db`. Configured through `get_data_directory()` from `core/config.py`. The path is set at construction and does not change.

**Pragmas applied on every load.** `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA temp_store = MEMORY`, `PRAGMA mmap_size = 268435456`.

**Schema versioning.** A hash of the full `_SCHEMA` string is stored in the `meta` table under key `schema_fingerprint`. On load, if the stored fingerprint matches the current one and the required tables exist, the store skips re-running `CREATE TABLE`. Otherwise it runs the schema again (all statements use `IF NOT EXISTS`) and updates the fingerprint.

**Maximum documents.** `max_documents` defaults to 10000. When a write pushes the count above the cap, the oldest documents (by `created_at`) are deleted until the count is at the cap. This applies to parents and their chunks together.

### 3.2 Schema: Four Tables and Two FTS5 Indexes

**`vector_documents`.** Parent document table.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `doc_id` | TEXT PRIMARY KEY | SHA-256 hash of run_id, source_id, title, URL (32 chars) |
| `source_id` | TEXT | From the `Source` record |
| `run_id` | TEXT | The pipeline run that produced the source |
| `title` | TEXT NOT NULL | |
| `text` | TEXT NOT NULL | Concatenation of title, abstract, URL, platform, type, difficulty, year, citation count, metadata description, rank, score, confidence |
| `url` | TEXT | |
| `platform` | TEXT | Enum value |
| `source_type` | TEXT | Enum value |
| `domain` | TEXT | Subject domain, classified at index time |
| `topic` | TEXT | Short topic label, classified at index time |
| `metadata` | TEXT NOT NULL | JSON blob |
| `embedding` | BLOB | Packed float32 array |
| `created_at` | TEXT NOT NULL | ISO-8601 UTC |

Indexes: `idx_vdoc_run_id`, `idx_vdoc_source_id`, `idx_vdoc_created_at`.

**`vector_documents_fts`.** FTS5 virtual table over `title`, `text`, `metadata`. Tokenizer: `porter unicode61`. Used by keyword search over parent documents.

**`vector_document_chunks`.** Chunk table.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `chunk_id` | TEXT PRIMARY KEY | SHA-256 hash of parent_id, chunk_index, first 64 chars of text (32 chars) |
| `parent_doc_id` | TEXT NOT NULL | Foreign key to `vector_documents.doc_id` |
| `chunk_index` | INTEGER NOT NULL | Zero-based chunk position |
| `text` | TEXT NOT NULL | Chunk text |
| `embedding` | BLOB | Packed float32 array; NULL when embedding failed |
| `created_at` | TEXT NOT NULL | |

Indexes: `idx_vchunk_parent`, `idx_vchunk_created`.

**`vector_chunks_fts`.** FTS5 virtual table over `text`. Columns: `chunk_id UNINDEXED`, `parent_doc_id UNINDEXED`, `text`. Tokenizer: `porter unicode61`.

**`meta`.** Key-value store. Used for the schema fingerprint.

**Schema drift handling.** `_ensure_catalog_columns` runs on every load and adds `domain` and `topic` columns to `vector_documents` if missing. This keeps old databases readable after the schema added these columns.

### 3.3 Embedding Storage Format

Embeddings are stored as little-endian float32 packed blobs. `_pack_embedding` uses `struct.pack(f"<{n}f", *embedding)`. `_unpack_embedding` reverses this. A blob whose length is not a multiple of 4 is treated as corrupt and returns an empty list.

**Empty embeddings.** When an embedding is empty (all zeros, or the embedder failed), the column is NULL. A NULL embedding is skipped during semantic search but the document is still retrievable through keyword search.

### 3.4 Adaptive Minimum Score

Hybrid search applies a minimum score threshold to filter candidates. The threshold is adaptive to corpus size.

| Parameter | Default | YAML key |
| :--- | ----: | :--- |
| `default` | 0.25 | `search.rag_min_score_default` |
| `small_corpus` | 0.30 | `search.rag_min_score_small_corpus` |
| `minimum` | 0.05 | `search.rag_min_score_minimum` |
| `small_corpus_cutoff` | 100 | `search.rag_small_corpus_cutoff` |
| `medium_corpus_cutoff` | 1000 | `search.rag_medium_corpus_cutoff` |

**Selection rule.**

| Corpus size | Threshold | Source label |
| :--- | :--- | :--- |
| 0 | `default` | `empty_corpus` |
| ≤ `small_corpus_cutoff` (100) | `small_corpus` (0.30) | `adaptive_small_corpus` |
| ≤ `medium_corpus_cutoff` (1000) | `default` (0.25) | `adaptive_medium_corpus` |
| > `medium_corpus_cutoff` | `minimum` (0.05) | `adaptive_large_corpus` |

When the caller supplies `min_score` explicitly, that value is used and the source label is `explicit_override`.

**Why adaptive.** On a small corpus, a fixed threshold might drop every candidate even if the question has a valid answer. On a large corpus, a higher threshold keeps the top results focused. The adaptive rule scales the floor with the corpus.

### 3.5 Chunking

Chunking splits a document's `text` into overlapping windows of `chunk_tokens` words. `split_into_chunks(text, chunk_tokens)` implements the algorithm.

**Parameters.**

| Parameter | Default | Range |
| :--- | ----: | :--- |
| `chunk_tokens` | 220 | 120 to 600 |
| overlap | `chunk_tokens // 8`, minimum 10 | — |

**Algorithm.**
1. Clean the text and split into words.
2. If the word count is at or below `chunk_tokens`, return one chunk (the whole document).
3. Otherwise, slide a window of `chunk_tokens` words with a step of `chunk_tokens − overlap`.
4. Each window becomes a chunk joined by spaces.
5. Continue until the last window reaches the end of the words.

**Dynamic chunk size.** When `chunk_tokens` is not provided, `_resolve_chunk_tokens` computes it from the average document length of the most recent 200 documents. `dynamic = int(avg_word_count × 0.35)`, clamped to `[120, 600]`. A corpus of long documents gets larger chunks; a corpus of short documents gets smaller chunks.

**Chunk IDs.** Each chunk gets a SHA-256 hash of `parent_doc_id|chunk_index|first_64_chars_of_text`, truncated to 32 characters. Re-indexing the same document produces the same chunk IDs and replaces the old chunks via `DELETE FROM vector_document_chunks WHERE parent_doc_id = ?` before inserting new ones.

**FTS index.** Every chunk is also inserted into `vector_chunks_fts`. Both the parent FTS index and the chunk FTS index are maintained in parallel.

### 3.6 Document Metadata and Domain Classification

When a document is created from a `Source`, `_classify_source_domain` populates the `domain` and `topic` fields.

**Algorithm.**
1. If the source already has explicit `domain` or `topic` fields, use them.
2. Otherwise, take the combined title and abstract, lowercase it, and match against the domain registry aliases. The first alias that matches becomes the topic, and its canonical domain becomes the domain.
3. If no alias matches, run the domain detector (`QueryIntelligence._detect_domains` in offline mode) to classify the combined text.
4. If still no domain, default to `general`.
5. If still no topic, extract a short topic label from the title (first 3 meaningful words, stripping the `:` or `(` separators and splitting on ` - ` or ` -- `).

**Registry aliases.** Loaded once from `configs/domains.yaml` by `_load_domain_aliases`. Each alias maps to its canonical domain name. The alias list is sorted longest-first so that longer aliases match before shorter substrings.

**Why classification at index time.** The catalog snapshot aggregates documents by domain and topic. Doing the classification once at index time avoids re-classifying at every catalog call.

**Metadata JSON.** The document's `metadata` column carries everything from `Source.metadata` plus an injected summary: `platform`, `source_type`, `difficulty`, `year`, `citation_count`, `rank`, `score`, `confidence`. This metadata is also indexed by FTS5.

---

## 4. Embedder

**Where it runs.** `Embedder` in `rag/embedder.py`. HTTP client that calls the Mistral `/v1/embeddings` endpoint directly.

### 4.1 API and Batching

**Provider.** The embedder posts directly to `https://api.mistral.ai/v1/embeddings` with the Mistral API key from `Settings`. It does not go through the LLM provider manager.

**Methods.** `embed_text(text)` for one text, `embed_texts(texts)` for a batch, `embed_ranked_sources`, `embed_sources`, `embed_ranked_sources_with_chunks`, `embed_sources_with_chunks`.

**Batching.** The `embed_texts` method splits its input into batches of `batch_size` (default 32). Each batch is a single HTTP request. Requests are serialised within a single `embed_texts` call. Across calls, the client is shared but calls are not concurrent.

**Text preparation.** `_prepare_text` cleans text and truncates to `max_chars` (default 6000). A source's text is built by `_source_text` which combines title, abstract, URL, platform, source type, difficulty, year, and metadata description.

### 4.2 Retry and Backoff

Each batch request is retried up to `max_retries` times (default 3) with backoff `backoff_seconds × 2^(attempt−1)` (default 1.5 seconds).

**Full failure detection.** `_is_full_embed_failure` returns true when every embedding in a batch is empty. When the entire batch failed, `_safe_embed_batch` returns `[[] for _ in texts]` — one empty vector per input — so the caller receives a correctly sized array with empty slots. The document is still indexed; its embedding is stored as NULL.

**Partial failure.** When some embeddings succeeded and some failed within a batch, the successful ones are kept and the failed ones are returned as empty lists.

### 4.3 Chunked Indexing Configuration

Chunked indexing is controlled through `configs/settings.yaml` under the `rag` section. `_load_chunked_index_config` reads these at construction.

| Key | Default | Meaning |
| :--- | :--- | :--- |
| `chunked_index_enabled` | `true` | Whether chunk indexing runs at all |
| `chunk_index_tokens` | 220 | Preferred chunk size in tokens |
| `chunk_index_max_chunks_per_source` | 30 | Maximum chunks per source |
| `chunk_index_fallback_to_parent` | `true` | Fall back to parent-only when chunking fails |
| `chunk_index_fail_open` | `true` | Swallow chunking exceptions and continue |

When `chunked_index_enabled` is false, the embedder exposes `chunked_index_enabled = False` and `chunked_config` reflects that. When true, `embed_ranked_sources_with_chunks` produces both parent embeddings and per-chunk embeddings.

**`embed_ranked_sources_with_chunks(ranked_sources, chunk_tokens, text_builder)`** returns a tuple of `(parent_embeddings, chunk_embeddings, resolved_chunk_tokens)`. The `text_builder` is passed in from the vector store (`build_document_text`) so that the chunking uses the same text as the parent document.

### 4.4 Parent-Only Fallback

If chunked indexing is disabled, or if chunk embeddings come back empty (for example, all chunks failed to embed), the pipeline falls back to parent-only indexing. Two conditions:

1. **Chunking disabled in config.** `embed_ranked_sources` is called instead of `embed_ranked_sources_with_chunks`. Parent documents are indexed with parent embeddings only. `chunks_indexed = 0`.
2. **All chunk embeddings empty.** `_embed_sources_with_chunks_impl` detects that every chunk embedding is empty and returns `(parent_embeddings, [], resolved_chunk_tokens)`. The pipeline then calls `add_ranked_sources` (parent only) instead of `add_ranked_sources_with_chunks`. Chunk table stays empty for those sources.

Both conditions result in documents that can be retrieved by keyword search (parent FTS5) and semantic search (parent embedding), but not by chunk-level search.

**Fail-open.** If chunked indexing raises an exception and `chunk_index_fail_open` is true, the exception is logged, a `chunk_indexing_failed: <reason>` warning is recorded on the pipeline state, and the pipeline retries parent-only indexing. If `chunk_index_fail_open` is false, the exception propagates.

---

## 5. Hybrid Retrieval

Hybrid retrieval combines keyword scores (from FTS5) with semantic scores (from cosine similarity on embeddings). Two hybrid algorithms exist: v1 (parent-only) and v2 (chunk-vs-parent routing).

### 5.1 Keyword Search (FTS5)

**Entry point.** `VectorStore.keyword_search(query_text, top_k, run_id, min_score)`.

**Query construction.** `_build_fts_query(text)`:
1. Lowercase and clean the text.
2. Tokenise into `[a-z0-9]+` chunks.
3. Filter tokens: drop single characters, drop tokens in `_FTS_EXCLUDED` (which is `_STOPWORDS ∪ _INTERROGATIVES ∪ _IMPERATIVE_VERBS`), drop pure digits, deduplicate.
4. Cap at 12 tokens.
5. Wrap each token in double quotes and join with `OR`.

Stopwords and imperative verbs are stripped so that `what is X` becomes `X` and `X OR Y`. This prevents common query words from dominating the FTS ranking.

**Query cache.** `_fts_cache` caches the built FTS query keyed by the normalized input text. Size 256. Cache is cleared when full.

**Matching.** `SELECT d.*, bm25(vector_documents_fts) AS rank FROM vector_documents_fts JOIN vector_documents d ON d.doc_id = vector_documents_fts.doc_id WHERE vector_documents_fts MATCH ? ORDER BY rank LIMIT ?`. When `run_id` is set, the query is filtered to documents from that run.

**Fallback.** If the FTS5 query raises `sqlite3.OperationalError`, `_fallback_keyword_search` runs. It scans all documents in the run, computes a lexical score per document using token overlap on title (3× weight), text (1×), and metadata (1×), normalises by `4 × len(unique_query_tokens)`, and returns the top-K. This path is slower but guarantees keyword retrieval still works if FTS5 is unavailable.

**Score normalisation.** `_normalize_bm25(raw_rank)` returns `abs(raw_rank) / (abs(raw_rank) + 5.0)`. FTS5's `bm25()` returns negative values; the abs makes them positive, and the division maps them to the 0–1 range. Larger magnitudes → scores closer to 1.

### 5.2 Semantic Search

**Entry point.** `VectorStore.search(query_embedding, top_k, run_id, min_score)`.

**Process.**
1. Return an empty list when the query embedding is empty.
2. Load every row in the store (or the rows for the given `run_id`).
3. For each row, decode the embedding blob and compute cosine similarity with the query embedding.
4. Keep rows whose similarity meets the threshold.
5. Sort by similarity descending, take the top K.

**Cosine similarity.** `_cosine_similarity` computes the dot product divided by the product of the Euclidean norms. Both vectors are converted to float and skipped if conversion fails. The result is a float in `[-1, 1]`; negative values are filtered out by the threshold check (threshold is always ≥ 0).

**Cost.** Semantic search over the full parent corpus is O(N) per query because SQLite does not have a vector index. The `max_documents` cap (10000) keeps this bounded.

### 5.3 Hybrid v1: Parent-Only Combination

**Entry point.** `VectorStore.hybrid_search(query_text, query_embedding, top_k, run_id, min_score, embedding_weight=0.55, keyword_weight=0.45)`.

**Algorithm.**
1. Run `keyword_search` with `min_score=0` and a candidate limit of `top_k × 4` (min 20). This produces `keyword_hits: {doc_id → score}`.
2. Run `search` with the query embedding and `min_score=0`, same candidate limit. This produces `embedding_hits: {doc_id → score}`.
3. Collect the union of doc IDs.
4. For each doc ID, compute `combined = embedding_weight × embedding_score + keyword_weight × keyword_score` when the embedding exists; otherwise `combined = keyword_score`.
5. Filter by the adaptive threshold.
6. Sort by combined score descending, take the top K.

**Weight defaults.** Embedding weight 0.55, keyword weight 0.45. When the query has no embedding (the embedder failed), the weights collapse to keyword-only.

**Diagnostics.** Every hybrid search records a `last_search_diagnostics` dict with operation, status, threshold, threshold source, input count, kept count, dropped count, keyword hit count, embedding hit count, has_embedding flag, and run_id.

### 5.4 Hybrid v2: Chunk-vs-Parent Routing

**Entry point.** `VectorStore.hybrid_search_v2(query_text, query_embedding, top_k, run_id, min_score, chunk_token_threshold)`.

**Purpose.** Chunk-level retrieval can find short passages inside a long document that are more relevant to the question than the document as a whole. But chunk retrieval only makes sense for questions that contain enough tokens to be selective. A two-word question like "what is RAG" benefits from parent-level retrieval because the whole document context is needed. A fifteen-word question benefits from chunks because it can target a specific passage.

**Routing algorithm.**

1. **Tokenise the question.** `_tokenize(query_text)` returns the meaningful tokens after stopword filtering.
2. **Compute token count.** `token_count = len(tokens)`.
3. **Read chunk gate configuration.** `_chunk_gate_config` has `threshold` (default 3), `min_tokens` (default 2), `max_tokens` (default 20), and `adaptive` (default true).
4. **Compute effective gate.**
   - When `chunk_token_threshold` is passed explicitly by the caller, `effective_gate = clamp(chunk_token_threshold, min_tokens, max_tokens)`.
   - Otherwise `effective_gate = clamp(threshold, min_tokens, max_tokens)`.
   - When adaptive is enabled and the question contains an interrogative marker (`what`, `which`, `who`, `when`, `where`, `why`, `how`, `compare`, `versus`, `explain`, `describe`, `define`, `definition`, `difference`), the effective gate is reduced by 1 (clamped to `min_tokens`).
5. **Decide.** `use_chunks = token_count >= effective_gate`.

**Chunk path.** When `use_chunks` is true, `search_chunks` runs. If it returns any results, they are returned directly. If it returns nothing (no chunks in store, or no matches), the algorithm falls through to `hybrid_search`.

**Parent path.** When `use_chunks` is false, `hybrid_search` runs.

**Diagnostics.** The routing decision is recorded as extra keys on `last_search_diagnostics`: `chunk_gate_base`, `chunk_gate_effective`, `chunk_gate_source`, `chunk_gate_token_count`, `chunk_gate_adaptive`, `chunk_gate_min_tokens`, `chunk_gate_max_tokens`, `chunk_gate_used_chunks`.

**Examples.**

| Question | Meaningful tokens | Interrogative? | Gate | Path |
| :--- | ----: | :---: | ----: | :--- |
| "RAG" | 1 | No | 3 | parent |
| "what is RAG" | 1 (what is RAG becomes RAG after stopword filter) | Yes | 2 | parent |
| "explain hybrid dense-sparse retrieval" | 4 | Yes | 2 | chunks |
| "how does BM25 scoring work" | 3 (BM25 scoring work) | Yes | 2 | chunks |
| "what is RAG and how does it compare to BM25" | 5 | Yes | 2 | chunks |

The interrogative reduction accounts for the fact that a question phrased with a question word tends to be less specific after stopwords, so the gate should be slightly looser.

### 5.5 Chunk Search

**Entry point.** `VectorStore.search_chunks(query_text, query_embedding, top_k, run_id, min_score, embedding_weight=0.55, keyword_weight=0.45)`.

**Algorithm.**

1. Check that at least one chunk exists. If not, return empty.
2. Run `_chunk_keyword_search` over `vector_chunks_fts` with the same FTS query. Returns `{chunk_id → score}` for the top candidates.
3. If the query has an embedding and any chunk has an embedding, run `_chunk_embedding_search`. This scans all chunks, computes cosine similarity between the query embedding and each chunk's embedding, and returns the top candidates by similarity.
4. Take the union of chunk IDs that scored above zero.
5. For each candidate chunk, compute `combined = embedding_weight × embedding_score + keyword_weight × keyword_score` (or keyword-only when no embedding exists). Filter by the adaptive threshold.
6. **Roll up to parents.** Group by `parent_doc_id`. For each parent, keep the highest-scoring chunk's score and its text.
7. Fetch the parent documents by their doc IDs.
8. For each parent, inject the matched chunk text into `metadata["matched_chunk"]` (truncated to 500 chars) so the caller can show the specific passage.
9. Return `VectorSearchResult` items sorted by parent score descending, top K.

**Why parent roll-up.** The chat engine needs the parent document for citations and context. The chunk is the match. The roll-up produces one `VectorSearchResult` per parent document whose score is the score of the most relevant chunk. The `matched_chunk` metadata lets the chat engine or the extractive fallback display the exact passage that matched.

**Fallback to parent path.** When `search_chunks` returns nothing, `hybrid_search_v2` falls back to `hybrid_search`. This means that even when the routing chose chunks, if no chunk matched the question, the parent documents are still searched.

### 5.6 Score Normalisation

Two score domains are combined.

**FTS5 BM25 score.** Normalised with `abs(bm25) / (abs(bm25) + 5.0)`. Larger magnitudes map closer to 1. This is a soft normalisation — the exact value depends on the number of matched terms, their document frequencies, and the corpus size.

**Cosine similarity.** Naturally in `[-1, 1]`. Only positive values pass the threshold (which is always ≥ 0).

**Combined score.** `embedding_weight × embedding_score + keyword_weight × keyword_score`. When only keyword scores are available, the combined score is the keyword score. When only embedding scores are available, the combined score is the embedding score.

**Threshold comparison.** After combination, the score is compared against the adaptive threshold. This comparison is done on the combined score, not on the individual components.

---

## 6. Reranker

**Where it runs.** `Reranker.rerank` in `rag/reranker.py`. Called by the chat engine after `hybrid_search_v2` returns, when there are at least two candidates.

### 6.1 Blended Similarity

The reranker recomputes similarity between the question and each candidate using a blend of:

1. **Primary similarity.** Cosine similarity between the question's embedding and the candidate document's embedding.
2. **Secondary similarity.** Cosine similarity between one or more expanded query variants' embeddings and the candidate's embedding.

The combined similarity blends the primary and secondary using the adaptive blend weight:

```
combined = blend × primary + (1 − blend) × max(secondary)
```

When no secondary embeddings exist (query expander produced nothing or embedder failed), `combined = primary`.

**Query vectors.** `_resolve_query_vectors(question, expanded_queries)` embeds the question as the primary and each expanded query as a secondary. The embedding is cached by text hash in `_query_cache` (size 128).

**Candidate embeddings.** `_resolve_candidate_embeddings(candidates)` uses one of two sources:

1. **Stored embeddings.** `_fetch_stored_embeddings` calls `vector_store.fetch_embeddings_by_ids(candidate_ids)` and retrieves the stored parent embeddings. If a candidate already has an embedding, that embedding is used directly.
2. **Fresh embedding.** If some candidates have no stored embedding, `_embed_candidates` re-embeds their text. The embedder is passed in (owned by the chat engine or created lazily) and the embed request is batched.

The check for "stored embeddings are sufficient" is `_STORED_COVERAGE_FLOOR = 0.80` — if 80% of the candidates have stored embeddings, the reranker uses those and re-embeds only the missing ones. Below 80%, it re-embeds all candidates fresh (this handles the case where the stored embeddings are stale or the model has changed).

### 6.2 Adaptive Blend Weight

The blend weight is not fixed. It adapts based on the spread of the candidate scores.

**Spread computation.** `spread = max(score) − min(score)` over the primary similarities.

| Spread range | Adjustment |
| :--- | :--- |
| `spread < _TIGHT_SPREAD_THRESHOLD` (0.02) | Tight spread → `blend += 0.15` (favour primary) |
| `spread > _WIDE_SPREAD_THRESHOLD` (0.15) | Wide spread → `blend -= 0.10` (favour secondary) |
| Otherwise | No adjustment |

**Clamping.** The final blend is clamped to `[0.30, 0.80]`.

**Why this adaptation.** When all candidates have similar primary similarities, the reranker cannot distinguish them by the question alone and should trust the expanded queries more. When candidates have very different primary similarities, the question itself is already discriminating and the reranker should trust it more.

**Base blend.** `_DEFAULT_BLEND = 0.55`, clamped to `[_MIN_BLEND=0.35, _MAX_BLEND=0.80]`. This base is used when no spread information is available.

### 6.3 Stored Embedding Reuse

The reranker avoids re-embedding candidates that already have stored embeddings. This is both faster and consistent — the same vector is used for the stored document as was used to compute the original retrieval score.

**Coverage check.** `_fetch_stored_embeddings` returns a dict of `{doc_id → vector}` for candidates whose embeddings exist and are valid. The reranker compares the count against `_STORED_COVERAGE_FLOOR × candidate_count`.

**Fresh embedding path.** When coverage is below the floor, the reranker embeds the candidate text (title + abstract or full text, depending on the candidate). The fresh vectors are used for all candidates in the rerank pass. The stored embeddings are not updated — this is a rerank-time decision, not an index-time one.

**Alignment.** When the query expander produced secondary queries, `_align_secondary_embeddings` pads the secondary vector list to match the candidate count. If the secondary vectors are shorter than expected, the missing slots are filled with empty vectors (no secondary similarity for those candidates). If longer, the excess is trimmed.

**Final score.** The reranker sorts by the combined similarity descending. Ties are broken by original score descending.

**Cache.** `_query_cache` caches query embeddings by hash of the text. When the same question is asked twice in a session, the embedding is reused without an HTTP call. Size 128, evicted oldest-first when full.

---

## 7. Chat Engine

**Where it runs.** `RAGChatEngine` in `rag/chat_engine.py`. Owns a `VectorStore`, an `Embedder`, a `Conversation`, a `Reranker`, an `IntentRouter`, a `Generator`, a `QueryExpander`, and a `TopicAnalyzer`.

**Entry point.** `RAGChatEngine.ask(question, run_id, top_k, stream)`.

### 7.1 Entry Point and Flow

For one `ask` call:

1. **Empty-check.** If the question is empty, return a refusal answer.
2. **Warm-up.** `_warm_up` loads the vector store if not already loaded.
3. **Classify.** `_classify_question(question)` decides between `corpus`, `conversation`, and `catalog` (via the intent router).
4. **Branch.**
   - **conversation** → answer from recent conversation turns (section 7.3)
   - **catalog** → delegate to `CatalogService` (section 7.4)
   - **corpus** → full retrieval path (sections 7.5–7.8)
5. **Answer.** Return a `RAGAnswer` with answer text, citations, confidence, answer style, retrieval diagnostics, and any fallback steps.
6. **Persist.** Log the turn into the conversation.

### 7.2 Question Classification

`_classify_question(question)` is a local heuristic that produces one of three labels: `corpus`, `conversation`, or `catalog`.

**Conversation shortcut.** If the question is a meta-session question (contains a phrase from `_META_SESSION_VERBS` such as "you said", "we discussed", "earlier", "before", "your last answer", "previous answer") or contains a strong conversational marker (contains `_CONVERSATION_STRONG_MARKERS` such as "what did you", "do you remember", "can you repeat"), return `conversation`.

**Pronoun questions.** If the question starts with a pronoun (`it`, `that`, `this`, `they`, `those`, `these`) or contains only a pronoun plus a single question word, return `conversation`.

**Catalog detection.** If the question asks about the corpus itself (contains phrases from the catalog markers or asks about "how many documents", "what topics", "what platforms", "what years", "what source types"), route through the intent router. The intent router calls an LLM to confirm — see section 10.

**Default.** Everything else routes to `corpus`.

### 7.3 Conversation Shortcut

When the question is classified as `conversation`:

1. Read the recent conversation turns (`conversation.build_context_window` with up to 6 turns).
2. Extract the last user topic (from the most recent turn).
3. If no relevant turns exist, return a refusal answer saying the session has no prior context.
4. Otherwise, return an answer that references the last user topic and, when helpful, the last assistant answer.

This shortcut is purely local; no retrieval happens and no model is called. The answer text is templated: "Based on the conversation so far, the topic is X. ..." plus a short summary of the previous answer when it exists.

**When the shortcut is wrong.** If the user is asking a new corpus question that happens to contain a pronoun, the shortcut fires and answers from the conversation instead of the corpus. This is a known limitation. The heuristic is a fast path; the trade-off is that false positives produce conversation-based answers for corpus questions.

### 7.4 Catalog Delegation

When the question is classified as `catalog`:

1. `_delegate_catalog(question, top_k, run_id, conversation_context)` calls `CatalogService.answer`.
2. The catalog service builds a snapshot (section 8.2), runs the catalog prompt through `Generator.generate_catalog`, and produces a catalog answer.
3. The result is converted into a `RAGAnswer` with the catalog text, catalog citations (from `CatalogHandler._build_citations`), and the catalog confidence.
4. Fallback steps are attached when the catalog answer's confidence is below the refusal cap (section 8.4).

**No retrieval happens.** Catalog mode bypasses `hybrid_search_v2`, the reranker, and the passage builder. The vector store is read only for the snapshot.

### 7.5 Corpus Retrieval Path

This is the main retrieval path. For a corpus question:

**Step 1 — Query expansion.** `QueryExpander.expand(question, conversation, store)` returns up to `_MAX_EXPANSIONS = 6` expanded queries:

- **Pronoun resolution.** If the question contains a pronoun and the conversation has a recent topic, prepend the topic to the question. The expanded query becomes `<topic> <question>`.
- **Acronym expansion.** Each acronym in the question is resolved by looking up `data/acronym_cache.json` or by mining the corpus (`vector_store.keyword_search` returns titles containing the acronym; the most common adjacent word pair becomes the expansion).
- **Generic variants.** Additional variants are generated: the cleaned question, the question without the interrogative word, and a short form containing the primary topic.

The expansion list is deduplicated and capped at 6.

**Step 2 — Hybrid retrieval.** `hybrid_search_v2(question, question_embedding, top_k, run_id, min_score, chunk_token_threshold)` returns candidate `VectorSearchResult` items. The routing decision is captured in `last_search_diagnostics`.

**Step 3 — Reranking.** If at least two candidates exist, `Reranker.rerank(question, candidates, expanded_queries, store, embedder)` returns a re-sorted list with recomputed combined similarity scores.

**Step 4 — Diversity.** `_apply_diversity(results, diversity_limit)` caps how many candidates come from the same platform. When `--diversity 0` (default), no cap. When `diversity` is set to N, at most N candidates from any single platform appear in the top K.

**Step 5 — Deduplication.** `_deduplicate_results` removes near-duplicate results by normalised text hash.

**Step 6 — Passages.** `_build_passages(results, top_k)` builds a list of passage dicts, each with:

- `source_id`, `title`, `url`, `platform`, `source_type`, `year`, `difficulty`
- `text`: the document text, truncated to `_MAX_PASSAGE_CHARS = 900`
- `matched_chunk`: the chunk text when chunk-level retrieval matched (truncated to 500 chars)
- `score`, `confidence`, `rank`
- `metadata`: the stored metadata dict

**Step 7 — Generation.** `Generator.generate(question, passages, style, intent, conversation_context)` produces a `GeneratedAnswer` with the answer text, citations, confidence, style, and model used.

### 7.6 Passage Assembly

`_build_passages` produces a list that the generator's prompt will include as context. Each passage is capped to keep the prompt under the model's context limit.

**Matched chunk injection.** When chunk-level retrieval produced a match, `matched_chunk` is the specific chunk that scored highest for that parent. The chat engine prefers the chunk text over the full document text for that passage because the chunk is the exact passage that matched the question. When no chunk matched, the full document text is used.

**Passage ordering.** Passages are ordered by combined score descending, matching the reranker's output order. The first passage has the highest score and is most likely to be the best answer.

### 7.7 Answer Generation

See section 9 for the generator's internals. The chat engine's contribution is:

1. **Answer style selection.** `_resolve_answer_style(question, analyzer)` returns one of `short`, `standard`, `detailed`, `exhaustive`. The topic analyzer's `detect_answer_style` provides the style when it detects strong signals; otherwise the style defaults to `standard`.
2. **Intent resolution.** `intent = topic_analyzer.detect_intent(question)`. When the intent is `detailed_explanation`, the generator uses the detailed-section system prompt.
3. **Generator call.** `Generator.generate(question, passages, style, intent, conversation_context)`.

### 7.8 Confidence and Refusal

The final answer's confidence is computed from three blended components:

| Component | Weight | Source |
| :--- | ----: | :--- |
| Retrieval score | 0.40 | The reranker's top candidate's combined score |
| Answer substance | 0.35 | Length and content of the generated text |
| Title overlap | 0.25 | Fraction of question tokens appearing in the top candidate's title |

The blended confidence is capped by the retrieval quality:

- `_WEAK_TOPIC_THRESHOLD_LOW = 0.10` and `_WEAK_TOPIC_CAP_LOW = 0.20`. When the title overlap is below 0.10, the confidence is capped at 0.20.
- `_WEAK_TOPIC_THRESHOLD_MEDIUM = 0.20` and `_WEAK_TOPIC_CAP_MEDIUM = 0.35`. When the overlap is between 0.10 and 0.20, the confidence is capped at 0.35.

**Refusal detection.** `_detect_refusal(text)` returns true when the answer text contains any of `_REFUSAL_PHRASES`: `"i cannot find"`, `"the corpus does not"`, `"no indexed source"`, `"not present in the indexed"`, `"i don't have information about"`, `"i do not have information about"`, `"i cannot answer"`, `"the provided sources do not"`, `"no relevant information"`.

When the answer contains a refusal phrase, the confidence is capped at `_REFUSAL_CONFIDENCE_CAP = 0.20` and the answer is returned as a refusal.

**Why a cap on refusal confidence.** A refusal is a legitimate answer when the corpus does not cover the question. Capping its confidence signals to downstream consumers (agents, readers) that the answer is a "no information" response rather than a low-confidence positive answer.

**When the corpus does not cover.** The generator's system prompt instructs the model to say so explicitly rather than invent content. The chat engine does not need to detect coverage itself — it trusts the model's refusal statement and caps the confidence.

### 7.9 Streaming

`RAGChatEngine.ask_stream(question, run_id, top_k)` is the streaming variant. It yields answer chunks as they arrive from the generator.

**Flow.** The streaming path does not perform the reranker step (reranking requires all candidates to be scored before the top-K is chosen). The candidates from `hybrid_search_v2` are passed directly to the generator's `stream_generate` method, which yields chunks as the model produces them.

**Non-streaming path.** `ask(question, run_id, top_k)` runs the full path (reranker, dedupe, passage build, generate) and returns the complete `RAGAnswer`.

**When to stream.** Streaming is used for interactive chat (`chat --stream` default). Non-streaming is used for `chat --no-stream` and for programmatic callers that need the full answer.

---

## 8. Catalog Mode

**Where it runs.** `CatalogService.answer` in `rag/catalog_service.py`, with `CatalogHandler` in `rag/catalog_handler.py` handling snapshot-to-answer glue.

### 8.1 Triggering Classification

The intent router (section 10) classifies a question as `catalog` or `topical`. When `catalog`, the chat engine delegates to `CatalogService` instead of running retrieval.

**What counts as catalog.** The intent router's LLM prompt classifies questions that:

- Ask about the corpus itself: "how many documents are indexed", "what topics does the corpus cover", "what platforms are used", "what years are covered".
- Ask for summaries of the corpus: "describe the corpus", "summarize what you have".
- Ask for counts: "how many sources about X", "how many papers from arxiv".

**What does not count.** Questions asking for information *from* the corpus ("what does the paper say about X") are `topical`, not `catalog`, and take the retrieval path.

### 8.2 Snapshot Construction

`CatalogService._build_snapshot(run_id)` reads aggregate information from the vector store.

**Source.** `VectorStore.catalog_snapshot(run_id, top_titles)` returns a dict. When `run_id` is provided, the aggregate counts only documents from that run. Otherwise it counts every document.

**Snapshot shape.**

```json
{
  "total_documents": 452,
  "by_platform": {"arxiv": 120, "github": 45, "wikipedia": 88, "…": 1},
  "by_source_type": {"research_paper": 210, "course": 30, "book": 55, "…": 1},
  "by_domain": {"computer_science": 180, "physics": 45, "…": 1},
  "by_topic": {"dense retrieval": 30, "quantum computing": 12, "…": 1},
  "by_run_id": {"8c0f3c5a-…": 100, "9d1a4b7c-…": 352},
  "top_topics": [{"topic": "dense retrieval", "frequency": 30}, "…"],
  "date_range": {"earliest": "2026-10-01T10:00:00Z", "latest": "2026-12-14T09:30:00Z"},
  "titles": [{"title": "…", "source_id": "…", "url": "…"}, "…"]
}
```

**Trim.** `_trim_snapshot` caps each slice to the configured limits:

| Field | Cap |
| :--- | ----: |
| `by_platform` | `max_platform_slices` = 12 |
| `by_source_type` | `max_source_type_slices` = 12 |
| `by_domain` | `max_domain_slices` = 12 |
| `top_topics` | `max_topic_slices` = 15 |
| `by_year` (derived) | `max_year_slices` = 10 |
| `titles` | `max_titles` = 20 |
| `by_run_id` | `max_run_slices` = 10 |
| `total_documents` | `max_documents` = 2000 |

The trim keeps the top entries by count. Ties break alphabetically.

**When the snapshot is empty.** If `total_documents == 0`, the catalog service returns a `CatalogAnswer` with the text "The vector store has no indexed documents yet." and confidence 0.0. No LLM call is made.

### 8.3 Catalog Prompt and Answer

`CatalogService.answer` passes the trimmed snapshot and the question to `Generator.generate_catalog(question, snapshot, conversation_context)`.

**System prompt.** `system_catalog_descriptor()` returns a system prompt that instructs the model to describe the corpus using only the provided snapshot data. The prompt forbids speculation and requires exact counts when the snapshot provides them.

**User prompt.** `build_catalog_prompt(question, snapshot)` formats the snapshot as a JSON block and appends the question. The prompt explicitly states: "Use only this data. Do not invent counts, topics, or platforms that are not in the snapshot."

**Model selection.** Catalog answers use the catalog-specific model tier from `configs/settings.yaml` under `rag_catalog.model`. The default is `fast` tier, limit 2 (two model race; see section 9.1).

**Answer styles.** The catalog prompt always uses the `standard` answer style. Short or detailed style markers in the question are ignored for catalog questions.

**No citations from retrieval.** The catalog answer does not cite specific documents. `CatalogHandler._build_citations` produces a citation list from the snapshot's `titles` field when the answer references specific documents by title. Otherwise citations are empty.

### 8.4 Confidence and Escalation

The catalog answer's confidence is computed from a snapshot-richness check and the answer substance.

**Snapshot-richness score.** `_compute_snapshot_richness` scores the snapshot based on how many dimensions have data:

| Dimension | Weight in richness |
| :--- | ----: |
| `total_documents > 0` | 1.0 |
| `by_platform` non-empty | 0.25 |
| `by_source_type` non-empty | 0.25 |
| `by_domain` non-empty | 0.25 |
| `by_topic` non-empty | 0.25 |
| `titles` non-empty | 0.25 |
| `date_range` populated | 0.25 |

Max richness = 2.5, normalised to `[0, 1]`.

**Final confidence.**

```
confidence = 0.30 × snapshot_richness
           + 0.25 × classifier_confidence  (from intent router)
           + 0.20 × answer_substance
           + 0.15 × dimension_coverage
           + 0.10 × llm_used_flag
```

**Escalation triggers.** `_check_escalation` returns a reason string when:

| Condition | Escalation reason |
| :--- | :--- |
| The question asks about topics but `by_topic` is empty | `dimension_missing:topics` |
| `by_topic` has < 5 entries | `dimension_sparse:topics` |
| `by_domain` is empty | `dimension_missing:domains` |
| `by_platform` is empty | `dimension_missing:platforms` |
| The question asks about a dimension not represented in the snapshot | `dimension_unknown:<name>` |

**Escalation message.** When escalation triggers, the catalog answer is replaced by a message that says: "The corpus does not have enough data to answer this question accurately. Try asking a topical question instead." A `FallbackStepSchema` is attached to the answer with the escalation reason.

**Escalation confidence.** When escalation triggers, the confidence is recomputed using the escalation weights from `rag_catalog.confidence.weights` and capped by `refusal_cap = 0.20`. The final confidence is `min(computed, 0.20)`.

**Fallback route.** The intent router's configuration allows `fallback_route` to be set. When set to `other`, catalog questions that trigger escalation are re-routed to topical. The default `fallback_route` is `other`, so a catalog question that cannot be answered accurately becomes a topical question and runs through retrieval.

---

## 9. Generator

**Where it runs.** `Generator` in `rag/generator.py`. Assembles the chat answer from passages and the question. Owns the answer-style logic, the multi-model race, the citation extraction, and the extractive fallback.

### 9.1 Provider Race

The generator dispatches the prompt to multiple models in parallel and takes the first to return. This is the "race" pattern.

**Model selection.** `_select_models(question, style, intent)` picks the model tier by style:

| Style | Model tier | Model count |
| :--- | :--- | ----: |
| `short` | fast | 2 |
| `standard` | fast | 2 |
| `detailed` | strong | 2 |
| `exhaustive` | strong | 2 |

Both models in the race receive the same prompt. The first to return a non-empty response wins. The other is cancelled.

**Race timeout.** `_RACE_TIMEOUT = 90.0` seconds. If no model returns within 90 seconds, the race is abandoned and the extractive fallback runs.

**Cancellation.** When one model wins, `asyncio.Task.cancel()` is called on the other. The cancelled task's exception is swallowed. This avoids the loser holding open an HTTP connection after the winner has been chosen.

**Per-model timeout.** Each model call within the race has its own timeout from the LLM provider manager. The race timeout is the outer bound; the per-model timeout is the inner bound.

**Model selection function.** `get_fast_model_references(limit=2)` or `get_strong_model_references(limit=2)` returns the two `ModelReference` objects. When only one model is configured for a role, only one runs (no race).

### 9.2 Answer Styles

Four styles are available. The question's phrasing hints at one, but the topic analyzer's `detect_answer_style` makes the final decision.

| Style | Max output tokens | Temperature | System prompt |
| :--- | ----: | ----: | :--- |
| `short` | 500 | 0.05 | Short-answer suffix |
| `standard` | 1600 (default) | 0.10 | Base system prompt |
| `detailed` | 2800 | 0.10 | Base prompt + section structure |
| `exhaustive` | 3200 | 0.08 | Base prompt + exhaustive suffix |

**Style detection.** `_detect_style_from_text(question)` scans the question for markers:

| Marker group | Style hint |
| :--- | :--- |
| `_SHORT_MARKERS` ("briefly", "in one sentence", "short answer", "quick") | `short` |
| `_DETAILED_MARKERS` ("explain in detail", "thorough", "comprehensive", "step by step") | `detailed` |
| `_EXHAUSTIVE_MARKERS` ("exhaustively", "everything", "complete guide", "deep dive") | `exhaustive` |
| No marker | `standard` |

**Intent override.** When the topic analyzer's `detect_intent` returns `detailed_explanation` and the question has no explicit style marker, the style becomes `detailed`.

**Priority.** The topic analyzer's style takes priority over the heuristic detection. The heuristic is a fallback.

**System prompt structure.** `_build_system_prompt(style, intent)` selects the system prompt:

- `short` → `_SYSTEM_BASE` + `_SYSTEM_SHORT_SUFFIX`
- `detailed` → `_SYSTEM_BASE` + `_SYSTEM_DETAILED_SECTIONS`
- `exhaustive` → `_SYSTEM_BASE` + `_SYSTEM_EXHAUSTIVE_SUFFIX`
- `standard` → `_SYSTEM_BASE`

The system prompt instructs the model to answer only from the provided passages and to refuse when the passages do not cover the question.

### 9.3 Citation Extraction

Citations are numbered markers like `[1]`, `[2]` that reference the passages by their order in the prompt.

**Extraction.** `_extract_citations(text, passages)`:

1. Find every occurrence of `[n]` in the answer text where `n` is an integer.
2. Deduplicate.
3. For each `n`, look up `passages[n-1]` (one-based indexing).
4. Return a list of `ChatCitationSchema` items with the passage's title, URL, source_id, platform, and rank.

**Citation injection.** The prompt tells the model that each passage is numbered `[1]`, `[2]`, etc., and that it must cite by number. When the answer cites `[3]` and `[7]`, the citations list contains those two passages.

**Missing citations.** When the answer has no `[n]` markers but the passages list is not empty, the citations list is empty and the answer is marked as un-cited. This can happen when the model ignores the citation instructions, or when the model refuses.

**Citation validity.** A `[n]` reference that points to a passage index outside the range is dropped. Only valid citations appear in the final answer.

### 9.4 Extractive Fallback

When the race fails or returns an empty response, or when the generator raises an exception, `_extractive_fallback(question, passages)` produces an answer directly from the passages without calling any model.

**Algorithm.**

1. Rank the passages by their retrieval score (already sorted by the chat engine).
2. For each passage, take the first 400 characters of its `matched_chunk` if present, or its `text` if not.
3. Prefix each extracted snippet with `[n]` matching the passage index.
4. Join the snippets with blank lines.
5. Return the result as the answer text.

**Citations.** The extractive fallback returns one citation per passage used. Its confidence is computed at the passage level: the top passage's retrieval score × 0.6 + 0.2 for having any text. This tends to be lower than a generated answer's confidence, signalling to the reader that the answer is a fallback.

**When the extractive fallback runs.**

- The provider race returns no response within 90 seconds.
- All models in the race fail with errors.
- The generator's response is empty.
- The generator raises an exception during prompt assembly or response parsing.

The extractive fallback guarantees that `ask` always returns an answer, even when every LLM provider is offline.

---

## 10. Intent Router

**Where it runs.** `IntentRouter.classify(question)` in `rag/intent_router.py`. Called by the chat engine to decide between corpus, conversation, and catalog paths.

**Classification labels.** `catalog` or `topical`. The chat engine's own heuristic decides `conversation`; the intent router distinguishes `catalog` from `topical` for the corpus path.

**Method.** The router calls a fast-tier model with a classification prompt that asks for a single label. The response is parsed: any response containing `catalog` (case-insensitive) becomes `catalog`, anything else becomes `topical`.

**Prompt.** The system prompt instructs the model to return only the label `catalog` or `topical`. The user prompt is the question.

**Cache.** Results are cached by hash of the normalized question. Size 512 (from `rag_intent_router.cache_size`). Cache hits skip the LLM call.

**Fallback.** When no model is available or the LLM call fails, `_fallback_result` returns `topical` with `fallback_reason = "llm_unavailable"`. The chat engine then proceeds with normal retrieval.

**Config.** `rag_intent_router` in `configs/settings.yaml`:

| Key | Default |
| :--- | :--- |
| `model_tier` | `fast` |
| `model_limit` | 3 |
| `timeout_seconds` | 10.0 |
| `max_tokens` | 16 |
| `temperature` | 0.0 |
| `retry_count` | 1 |
| `cache_size` | 512 |
| `fallback_route` | `other` |
| `fallback_reason` | `llm_unavailable` |

The `max_tokens` of 16 is deliberately tight — the model should produce a single word (`catalog` or `topical`) and nothing else. A longer response is treated as malformed and the fallback fires.

---

## 11. Sessions and Conversation Persistence

**Where it runs.** `Conversation` in `rag/conversation.py`. One instance per chat session.

### 11.1 Conversation File Format

Each session is stored as a JSON file in `data/conversations/`. The filename is `<timestamp>_<session_id>.json` where timestamp is `YYYYMMDD_HHMMSS` and `session_id` is an 8-character hex string.

**File contents.**

```json
{
  "session_id": "b7b291d8",
  "created_at": "2026-12-14T10:30:00Z",
  "updated_at": "2026-12-14T10:35:12Z",
  "turns": [
    {
      "role": "user",
      "content": "what does the DPR paper say about dual encoders",
      "timestamp": "2026-12-14T10:30:00Z"
    },
    {
      "role": "assistant",
      "content": "The DPR paper proposes a dual-encoder architecture …",
      "timestamp": "2026-12-14T10:30:05Z",
      "metadata": {
        "citations": [...],
        "confidence": 0.82,
        "answer_style": "standard",
        "retrieval_diagnostics": {...}
      }
    }
  ]
}
```

**Fields.**

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `session_id` | `str` | Eight-character hex identifier |
| `created_at` | `str` | ISO-8601 UTC timestamp |
| `updated_at` | `str` | ISO-8601 UTC timestamp of last write |
| `turns` | `list[ConversationTurn]` | Ordered turn list |

**Turn shape.** Each turn has `role` (`user` or `assistant`), `content`, `timestamp`, and optional `metadata`. Assistant turns carry the citations, confidence, answer style, and retrieval diagnostics from the answer.

### 11.2 Session Lifecycle

**Creation.** `Conversation(session_id=None)` creates a new session if `session_id` is `None`. The session ID is `uuid4().hex[:8]`. The file path is computed from the session ID and the current timestamp.

**Loading.** If a session file exists for the given `session_id`, `_load_or_create` reads it. The file is loaded on first access and cached in memory for the session's lifetime.

**Saving.** `save()` writes the full state back to disk. Saves are triggered by `add_turn` after each turn when `_SAVE_EVERY = 1`. Each save is atomic: the write goes to a temporary file with the same suffix, then `os.replace` moves it to the final path.

**Clearing.** `clear()` empties the `turns` list and saves.

**Export.** `export(path)` writes the current session state to a user-supplied path as JSON. Used by the REPL's `/save PATH` command.

**Listing.** `list_sessions(base_dir)` reads `data/conversations/` and returns a list of session summaries with session_id, created_at, updated_at, turn count, and last user topic.

**Concurrency.** `Conversation` holds a `threading.Lock`. Every read and write acquires the lock. Two concurrent chat sessions on the same session ID are serialised through the lock.

### 11.3 Context Window

`build_context_window(max_turns)` returns the last N turns (default 6) as a list of role-content pairs for inclusion in a prompt.

**Used by.** The chat engine's conversation shortcut and the generator's prompt (when a session exists, the previous turns are passed so the model can resolve pronouns).

**Truncation.** Each turn's content is truncated to 1000 characters when passed in context, to keep the prompt bounded. The full content remains in the conversation file.

**Recent user terms.** `recent_user_terms(limit)` returns the most frequent meaningful terms from the last 5 user turns. Used by the query expander to resolve pronouns.

**Topic summary.** `recent_topic_summary(limit)` returns a list of the most recent topics the user asked about, computed from the last few user turns. Used by the query expander's pronoun resolution and by the conversation shortcut when the user asks "what were we talking about".

**Turn cap.** `_MAX_TURNS = 200` — conversations longer than 200 turns drop the oldest turns from memory. The full history is not preserved on disk beyond 200 turns.

---

## 12. Index Rebuild and JSON Migration

**Rebuild index.** The CLI's `chat --rebuild-index` flag and the REPL's `/rebuild` command trigger a rebuild. The rebuild path:

1. Delete `data/vector_store.db` (or move it aside).
2. Run `VectorStore.load()` to create a fresh database.
3. Re-read every `output/json/*.json` file.
4. For each JSON file, extract `ranked_sources` (or `sources` when ranked is empty).
5. Re-embed the sources with the current embedder configuration.
6. Insert parent documents and chunks into the fresh store.

The rebuild does not re-run the pipeline. It replays the existing artifacts. If a JSON file is corrupt or missing required fields, that file is skipped and the rebuild continues with the next one.

**Migration from legacy JSON vector store.** Earlier versions of ATHENA stored the vector index in `data/vector_store.json`. The migration path:

1. On `VectorStore.load()`, `_migrate_legacy_json` checks for the JSON file.
2. If the file does not exist, nothing happens.
3. If the file exists and the SQLite store already has documents (`_count_sync() > 0`), the migration is skipped — the SQLite store is assumed to be current. The JSON file is renamed to `data/vector_store.json.migrated` and the marker is left in place.
4. If the file exists and the SQLite store is empty, the JSON is read, each entry is validated against `VectorDocument`, and each is inserted into the SQLite store.
5. The JSON file is renamed to `data/vector_store.json.migrated`.

**Migration trigger.** The migration runs once, on the first `load()` after an upgrade. `_migration_attempted` is set to true after the first attempt so that repeated `load()` calls do not retry. If the migration fails partway through, the marker may or may not exist; on the next load, the code checks the marker and the count to decide whether to retry.

**Manual trigger.** `VectorStore.migrate_from_json()` forces the migration regardless of the count. This can be called from a script if the automatic path failed.

**What is preserved.** Parent documents and their embeddings are preserved. Chunk data — if any chunks were stored in the JSON (unlikely, as the JSON format predates chunking) — is not migrated. A corpus that was migrated from JSON has parent documents but no chunks; keyword search over parents and semantic search over parents both work, but `hybrid_search_v2` will take the parent path because `search_chunks` returns nothing.

**Rebuild after migration.** To add chunks to a migrated corpus, run `chat --rebuild-index`. The rebuild re-reads the JSON artifacts, re-embeds with the current chunk configuration, and writes parent documents and chunks into the fresh SQLite store.

---

## 13. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/providers.md](providers.md) | LLM provider manager, ensemble, aggregator, guardrails, parser |
| [docs/pipeline.md](pipeline.md) | Per-stage pipeline contract including RAG indexing step |
| [docs/data-model.md](data-model.md) | Pydantic models and the `research_agent.db` schema (not `vector_store.db`) |
| [docs/configuration.md](configuration.md) | `rag`, `rag_intent_router`, `rag_catalog`, `search.rag_*` settings |

