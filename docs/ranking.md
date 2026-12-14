# ATHENA Ranking Reference

| Field | Value |
| :--- | :--- |
| Applicable Version | 0.2.0 |
| Document Type | Reference |
| Target Audience | Contributors, integrators, operators |
| Last Updated | 2026-12-13 |
| Status | Current |

---

## Table of Contents

- [ATHENA Ranking Reference](#athena-ranking-reference)
  - [Table of Contents](#table-of-contents)
  - [1. Purpose and Scope](#1-purpose-and-scope)
  - [2. The Ranking Pipeline in One View](#2-the-ranking-pipeline-in-one-view)
  - [3. Stage 1 — Heuristic Scoring](#3-stage-1--heuristic-scoring)
    - [3.1 The Eight Dimensions](#31-the-eight-dimensions)
    - [3.2 Weight Normalisation](#32-weight-normalisation)
    - [3.3 Relevance Computation](#33-relevance-computation)
    - [3.4 Alignment Adjustment](#34-alignment-adjustment)
    - [3.5 Single-Level Penalty](#35-single-level-penalty)
  - [4. Stage 2 — Difficulty Classification](#4-stage-2--difficulty-classification)
    - [4.1 Two-Dimension Classifier](#41-two-dimension-classifier)
    - [4.2 Treatment Score](#42-treatment-score)
    - [4.3 Topic Score](#43-topic-score)
    - [4.4 Metadata Score](#44-metadata-score)
    - [4.5 Platform and Source-Type Prior](#45-platform-and-source-type-prior)
    - [4.6 Level Bias](#46-level-bias)
    - [4.7 Score Thresholds](#47-score-thresholds)
    - [4.8 Title Promotion](#48-title-promotion)
    - [4.9 Distribution Guard](#49-distribution-guard)
    - [4.10 Confidence Formula](#410-confidence-formula)
  - [5. Stage 3 — Gates](#5-stage-3--gates)
    - [5.1 Relevance Gate](#51-relevance-gate)
    - [5.2 Topic Presence Gate](#52-topic-presence-gate)
    - [5.3 Rescue Path](#53-rescue-path)
  - [6. Stage 4 — Consensus Ranking](#6-stage-4--consensus-ranking)
    - [6.1 Single-Model vs Multi-Model Modes](#61-single-model-vs-multi-model-modes)
    - [6.2 Voting Modes](#62-voting-modes)
    - [6.3 Consensus Threshold](#63-consensus-threshold)
    - [6.4 Judge Invocation](#64-judge-invocation)
    - [6.5 Vote Parsing and Alignment Comparison](#65-vote-parsing-and-alignment-comparison)
    - [6.6 Response Repair](#66-response-repair)
    - [6.7 Fallback to Heuristic](#67-fallback-to-heuristic)
  - [7. Stage 5 — Quality Floor and Beginner Rescue](#7-stage-5--quality-floor-and-beginner-rescue)
    - [7.1 Quality Floor](#71-quality-floor)
    - [7.2 Beginner Rescue](#72-beginner-rescue)
  - [8. Stage 6 — Score Normalisation and Final Ordering](#8-stage-6--score-normalisation-and-final-ordering)
    - [8.1 Relevance Penalties](#81-relevance-penalties)
    - [8.2 Credibility Penalty](#82-credibility-penalty)
    - [8.3 Banded Sort](#83-banded-sort)
    - [8.4 Renumbering](#84-renumbering)
  - [9. Stage 7 — Learning Path Construction](#9-stage-7--learning-path-construction)
    - [9.1 Strategy Per Mode](#91-strategy-per-mode)
    - [9.2 Minimum Steps](#92-minimum-steps)
    - [9.3 LLM Path](#93-llm-path)
    - [9.4 Heuristic Path](#94-heuristic-path)
    - [9.5 Resource Swap](#95-resource-swap)
    - [9.6 Padding](#96-padding)
    - [9.7 Alignment and Annotation](#97-alignment-and-annotation)
  - [10. Stage 8 — Path Enhancement](#10-stage-8--path-enhancement)
  - [11. Related Documents](#11-related-documents)

---

## 1. Purpose and Scope

This document describes how ATHENA turns a list of validated sources into a ranked list and a learning path. It covers every stage that touches source ordering, source scoring, difficulty labelling, and path construction.

The ranking layer sits between the search layer (which delivers a clean source set) and the storage layer (which writes the artifacts). It is invoked by `ConsensusRanker.rank` from the pipeline, and its output is consumed by the source summarizer, the learning path builder, the path enhancer, and the persistence writers.

This document does not cover the mechanics of the LLM provider manager or the ensemble aggregator's vote comparison algorithm. Those are documented in [docs/providers.md](providers.md). This document does not cover the search gates that run *before* ranking — the search layer's validation gate is documented in [docs/pipeline.md](pipeline.md).

---

## 2. The Ranking Pipeline in One View

The ranking layer runs a fixed sequence of eight stages. Every stage is bounded, every stage has a fallback, and the final stage always produces a ranked list.

```mermaid
flowchart TD
    A[Sources + Query] --> B[Heuristic Scoring]
    B --> C{Difficulty Classification}
    C --> D[Relevance Gate]
    D --> E[Topic Presence Gate]
    E --> F{Consensus mode?}
    F -- fast / balanced --> G[LLM ranking via single model]
    F -- deep --> H[LLM ranking via consensus aggregator]
    G -- LLM fails --> I[Quality Floor + Beginner Rescue]
    G -- LLM succeeds --> I
    H -- LLM fails --> I
    H -- LLM succeeds --> I
    I --> J[Alignment Enforcement]
    J --> K[Renumber]
    K --> L[Ranked List]
    L --> M[Learning Path]
    M --> N[Path Enhancement]
```

**Stage order matters.** The relevance and topic gates run before the LLM. Sources that fail both gates never reach the LLM. The quality floor and beginner rescue run after the LLM — they correct both the LLM ranking and any heuristic fallback. The alignment enforcement runs last and re-sorts by difficulty band when the query is single-level.

**The heuristic scorer always runs.** No path through this pipeline skips it. Even when the LLM ranker succeeds, the heuristic score is the input to the gates. Even when the LLM ranker fails, the heuristic score is the input to the quality floor.

---

## 3. Stage 1 — Heuristic Scoring

**Where it runs.** `HeuristicScorer.score_sources` inside `ConsensusRanker.rank`.

**Input.** The validated source list, the query, the goal, and the level.

**Output.** A list of `RankedSource` objects sorted by score descending. Each entry has a `source`, a `rank`, a `score`, a `confidence`, and a `reason`.

### 3.1 The Eight Dimensions

Each source is scored on eight weighted dimensions. The eight weights are read from `configs/ranking.yaml` under `scorer.weights`, with a built-in default in `core/ranking_config.py`.

| Dimension | Default weight | What it measures |
| :--- | ----: | :--- |
| `relevance` | 0.42 | Token overlap between the query and the source title, abstract, and metadata |
| `authority` | 0.12 | Trust score assigned to the source platform |
| `type_quality` | 0.10 | Quality class of the source type |
| `impact` | 0.10 | Log-saturated citation count, star count, or download count |
| `recency` | 0.08 | Exponential decay from the current year |
| `content` | 0.08 | Abstract length, summary presence, metadata breadth, code presence |
| `support` | 0.05 | Code link, PDF link, DOI presence, open-access flag |
| `authors` | 0.05 | Number of listed authors |

**Platform authority values.**

| Platform | Authority | Platform | Authority |
| :--- | ----: | :--- | ----: |
| arxiv | 0.95 | openstax | 0.88 |
| semantic_scholar | 0.92 | mit_ocw | 0.90 |
| pubmed | 0.92 | libretexts | 0.84 |
| crossref | 0.90 | open_library | 0.78 |
| europe_pmc | 0.90 | internet_archive | 0.76 |
| openalex | 0.88 | wikibooks | 0.78 |
| core | 0.86 | wikiversity | 0.76 |
| github | 0.86 | wikipedia | 0.82 |
| huggingface | 0.84 | zenodo | 0.78 |
| doaj | 0.84 | web | 0.58 |
| datacite | 0.76 | tavily | 0.60 |
| stack_exchange | 0.74 | exa | 0.62 |
| hacker_news | 0.66 | serper | 0.60 |
| serpapi | 0.60 | jina | 0.58 |

**Source-type quality values.**

| Source type | Quality |
| :--- | ----: |
| research_paper | 0.92 |
| course | 0.90 |
| book | 0.88 |
| documentation | 0.84 |
| repository | 0.82 |
| model | 0.80 |
| dataset | 0.72 |
| video | 0.68 |
| blog | 0.55 |
| other | 0.45 |

**How the eight scores combine.** Each dimension produces a normalised score between 0.0 and 1.0. The weighted sum is computed by `score_source`. That sum is the source's base score.

### 3.2 Weight Normalisation

The eight weights are divided by their total before use. If the sum of the configured weights is greater than 1.0 or less than 1.0, the runtime divides through. This ensures that a change to a single weight does not silently change the total score range. The eight weights ship at exactly 1.00, so the division is a no-op at default.

### 3.3 Relevance Computation

Two paths are used depending on corpus size.

**BM25 path.** When the corpus contains enough sources, relevance is computed as a BM25 score over the candidate corpus. Corpus-level statistics — average document length, per-term document frequency, corpus size — are computed once before scoring. The tokenisation is lowercase alphanumeric. The BM25 parameters are k1 = 1.5 and b = 0.75. The BM25 score is divided by a corpus-size-dependent denominator (1.0 for corpora up to 50 sources, 2.5 up to 500, otherwise 5.0) to normalise it into the 0.0 to 1.0 range.

**Token-overlap path.** When the corpus is small, relevance is computed as a weighted combination of title overlap (0.55), abstract overlap (0.30), and metadata overlap (0.15). Fuzzy matching with `SequenceMatcher` at a threshold of 0.86 is applied when a query token is not an exact match. A phrase bonus of 0.18 is added when a query phrase appears in the title, or 0.12 when it appears anywhere. A bonus of 0.10 is added when the title overlap is 0.99 or higher.

**Stopword filter.** A fixed list of stopwords is filtered out of the query before scoring. The list includes common English words (`about`, `and`, `for`, `the`, `with`), question words (`how`, `what`, `when`, `where`, `which`, `why`), and instruction words (`find`, `give`, `learn`, `please`, `show`, `top`, `want`).

### 3.4 Alignment Adjustment

After the eight dimensions are combined, an alignment adjustment is added. Alignment is a learner-level correction that pushes beginner-friendly sources up for beginner requests and pushes advanced sources up for advanced requests.

**Cap.** The adjustment is bounded to ±0.30 by `alignment.cap`. When a query is a range request (`beginner to advanced`), the cap is further tightened to ±0.22.

**Beginner-request adjustments.**

| Difficulty | Adjustment |
| :--- | ----: |
| beginner | +0.20 |
| intermediate | +0.06 |
| advanced | −0.24 |
| unknown | 0.00 |

| Source type | Adjustment |
| :--- | ----: |
| course | +0.10 |
| documentation | +0.10 |
| book | +0.15 |
| video | +0.10 |
| blog | +0.05 |
| repository | +0.03 |
| model | +0.02 |
| research_paper | −0.06 |

Additional adjustments for beginner requests:
- +0.15 if the platform is in `openstax`, `libretexts`, `mit_ocw`, `wikibooks`, `wikipedia`, `open_library`, `wikiversity`, or `khan_academy`
- +0.10 if the Flesch-Kincaid grade level of the source is between 8 and 11
- −0.15 if the grade level is 14 or higher

**Advanced-request adjustments.**

| Difficulty | Adjustment |
| :--- | ----: |
| advanced | +0.12 |
| intermediate | +0.03 |
| beginner | −0.10 |
| unknown | 0.00 |

| Source type | Adjustment |
| :--- | ----: |
| research_paper | +0.05 |
| repository | +0.05 |
| model | +0.05 |
| book | +0.02 |
| dataset | +0.03 |

Additional adjustments for advanced requests:
- +0.05 if the grade level is 14 or higher
- −0.05 if the grade level is below 10

**Range-request adjustments.** When a query contains both a beginner marker and an advanced marker, or when the level or goal contains a range phrase (`beginner to advanced`, `basics to advanced`, `from basics`, `from scratch`, `zero to hero`, `start to finish`, `fundamentals to advanced`, `introduction to advanced`), the difficulty map becomes:

| Difficulty | Adjustment |
| :--- | ----: |
| beginner | +0.12 |
| intermediate | +0.10 |
| advanced | +0.12 |
| unknown | +0.02 |

Range requests keep all difficulties at similar scores so that the LLM ranker can decide the ordering based on other signals.

### 3.5 Single-Level Penalty

After alignment is applied, a multiplication runs when the request is clearly single-level and not a range request.

| Request | Source difficulty | Multiplier |
| :--- | :--- | ----: |
| beginner | advanced or grade level ≥ 14 | 0.2 |
| advanced | beginner or grade level < 8 | 0.5 |

The multiplier is applied after alignment, so an advanced source in a beginner request takes both the −0.24 alignment adjustment and the ×0.2 multiplication. The result is a strongly reduced score but not zero.

---

## 4. Stage 2 — Difficulty Classification

**Where it runs.** `DifficultyClassifier.classify_sources` inside `ConsensusRanker.rank`, before heuristic scoring.

**Input.** The source list and the resolved level.

**Output.** The same source list with `Source.difficulty` set to `beginner`, `intermediate`, or `advanced`. Each source's metadata gains `classifier_confidence`, `classifier_treatment`, `classifier_topic`, `classifier_metadata`, `classifier_prior`, `classifier_signals`, and — when title promotion fired — `classifier_title_promoted`, `classifier_title_rule`, and `classifier_title_token`.

### 4.1 Two-Dimension Classifier

The classifier is a **two-dimension** model, not the older keyword-and-bonus model. Three signals — treatment, topic, and metadata — combine into a single score between 0.0 and 1.0, plus a platform/source-type prior. The three signals are weighted:

| Signal | Weight |
| :--- | ----: |
| treatment | 0.55 |
| topic | 0.35 |
| metadata | 0.10 |

The combined score is added to the prior and clamped to 0.0–1.0. A level bias is applied next (section 4.6), then a sanity check, then title promotion, then distribution guard.

### 4.2 Treatment Score

Treatment measures how the source presents its material — tutorial voice, academic voice, formal notation, and prose complexity.

| Signal | Effect |
| :--- | :--- |
| Beginner marker in text | −0.05 per hit, capped at −0.35 |
| Advanced marker in text | +0.05 per hit, capped at +0.35 |
| Academic prose pattern | +0.04 per hit, capped at +0.20 |
| Beginner prose pattern | −0.03 per hit, capped at −0.15 |
| Second-person density > 0.15 | −0.10 |
| Second-person density > 0.05 | −0.05 |
| Second-person density < 0.03 and text > 200 chars | +0.05 |
| Formal notation density > 0.20 | +0.20 |
| Formal notation density > 0.05 | +0.10 |
| Reference density > 0.10 | +0.10 |
| Reference density > 0.03 | +0.05 |
| Mean sentence length ≥ 32 | +0.15 |
| Mean sentence length ≥ 24 | +0.10 |
| Mean sentence length ≤ 12 | −0.08 |
| Mean sentence length ≤ 16 | −0.03 |

The treatment score starts at 0.50 and is clamped to 0.0–1.0 at the end.

**Beginner markers.** A list of strings is tested against the lowercased source text. The list includes `introduction`, `beginners`, `basics`, `fundamentals`, `getting started`, `from scratch`, `step by step`, `for beginners`, `no prior`, `made easy`, `for dummies`, `tutorial`, `primer`, `quickstart`, `textbook`, `self-study`.

**Advanced markers.** A parallel list includes `advanced`, `graduate`, `postgraduate`, `specialized`, `state of the art`, `cutting edge`, `monograph`, `theorem`, `lemma`, `corollary`, `proposition`, `rigorous`, `formal treatment`, `assumes familiarity`, `assumes background`, `for researchers`, `for experts`, `research monograph`, `survey of`, `comprehensive treatment`.

**Academic prose patterns.** Regular expressions match academic phrasing: `we prove`, `we show`, `we demonstrate`, `suppose that`, `assume that`, `let x be`, `in this paper`, `our results`, `as shown in`, `it follows`, `furthermore`, `moreover`, `consequently`, `nonetheless`, `theorem 1`, `q.e.d.`.

**Beginner prose patterns.** A parallel list matches tutorial phrasing: `you will`, `you can`, `we'll`, `let's`, `try this`, `in this tutorial`, `we will learn`, `your first`, `getting started`.

### 4.3 Topic Score

Topic measures how technical the source is.

| Signal | Effect |
| :--- | :--- |
| Technical term density > 0.15 | +0.25 |
| Technical term density > 0.08 | +0.15 |
| Technical term density < 0.02 | −0.05 |
| Compound noun density > 5.0 | +0.25 |
| Compound noun density > 3.5 | +0.15 |
| Compound noun density < 2.0 and > 0 | −0.05 |
| Named entity density > 2 | +0.10 |
| Named entity density 0 and title length > 20 | −0.05 |
| Title formal notation density > 0.05 | +0.10 |

The topic score starts at 0.40 and is clamped to 0.0–1.0.

**Technical term density** is the ratio of long words (≥ 8 characters) that begin with a known technical prefix (`neuro`, `chemo`, `astro`, `hydro`) or end with a known technical suffix (`ology`, `graphy`, `morphism`, `hedron`) to total tokens.

**Compound noun density** is the average length of runs of consecutive content words per sentence. A run of consecutive nouns yields high density; a sentence with interleaved function words yields low density.

**Named entity density** counts runs of capitalised words in the title. Two-word runs count double.

### 4.4 Metadata Score

| Signal | Effect |
| :--- | :--- |
| Publisher is an academic publisher | +0.20 |
| Publisher is self-published | −0.20 |
| Citation count ≥ 500 | +0.20 |
| Citation count ≥ 100 | +0.10 |
| Citation count ≥ 10 | +0.05 |
| DOI present | +0.05 |

The metadata score starts at 0.50. Academic publisher detection checks metadata keys `publisher`, `journal`, `venue`, `container_title`, `publication`, and `source` against a list of publisher markers (`university press`, `springer`, `elsevier`, `wiley`, `cambridge`, `oxford`, `mit press`, `princeton`, `ieee`, `acm press`, and others). Self-published detection checks the same keys against `blogspot`, `medium.com`, `substack`, `wordpress`, `self-published`, `kindle direct`, `createspace`.

### 4.5 Platform and Source-Type Prior

A small offset is added to the combined score, capped at ±0.15.

**Platform prior.**

| Platform | Prior | Platform | Prior |
| :--- | ----: | :--- | ----: |
| arxiv | +0.12 | wikipedia | −0.05 |
| pubmed | +0.12 | wikibooks | −0.05 |
| semantic_scholar | +0.10 | wikiversity | −0.05 |
| europe_pmc | +0.10 | openstax | −0.05 |
| crossref | +0.10 | libretexts | −0.05 |
| core | +0.10 | mit_ocw | −0.03 |
| openalex | +0.08 | open_library | −0.03 |
| doaj | +0.05 | internet_archive | −0.03 |
| huggingface | +0.05 | github | 0.00 |
| zenodo | +0.02 | web, tavily, exa, serper, serpapi, jina | 0.00 |

**Source-type prior.**

| Source type | Prior |
| :--- | ----: |
| research_paper | +0.05 |
| model, dataset | +0.03 |
| repository | 0.00 |
| book, textbook, documentation, course | −0.03 |
| video | −0.05 |

The two priors are summed and clamped to the ±0.15 cap.

### 4.6 Level Bias

A level bias is applied to the combined score before the difficulty thresholds.

| Query level | Effect |
| :--- | :--- |
| beginner only | −0.05 |
| advanced only | +0.05 |
| both or neither | 0.00 |

The bias is small but shifts borderline sources by a fraction of a threshold.

### 4.7 Score Thresholds

The final clamped score maps to a difficulty label.

| Score range | Difficulty |
| :--- | :--- |
| `< 0.35` | beginner |
| `0.35 ≤ score < 0.65` | intermediate |
| `≥ 0.65` | advanced |

The thresholds are configurable in `configs/ranking.yaml` under `classifier` (the two-dimension block). The defaults are `beginner_threshold: 0.35` and `advanced_threshold: 0.65`.

### 4.8 Title Promotion

After the score-based difficulty is assigned, the title is inspected for strong signals that override the score.

**Rule 1 — starts with advanced.** If the title begins with `advanced`, `graduate`, or `postgraduate` (word-boundary match at position 0), the difficulty is promoted to `advanced` unless it is already advanced.

**Rule 2 — advanced qualifier + advanced word.** If the title contains both an advanced qualifier (`mechanism`, `reaction`, `synthesis`, `structure`, `theory`, `analysis`, `applications`) and an advanced word (`advanced`, `advance`, `advances`, `advancement`, `advancements`), the difficulty is promoted to `advanced` unless it is already advanced.

**Rule 3 — beginner phrase without advanced word.** If the title contains a beginner phrase (`introduction to`, `intro to`, `for beginners`, `fundamentals of`, `basics of`, `getting started`, `from scratch`, `step by step`, `beginner's guide`, `made easy`, `basics`, `basic`, `fundamentals`, `introductory`) and does not contain an advanced word, the difficulty is demoted to `beginner` unless it is already beginner.

**Rule 4 — advanced word alone.** If the title contains an advanced word but no qualifier and no beginner phrase, the difficulty is promoted to `intermediate` unless it is already intermediate or advanced.

**Confidence floor after promotion.** When title promotion fires, the source's confidence is floored at `title_promotion_confidence_floor` (0.75 by default). The promoted rule and matched token are recorded in metadata as `classifier_title_promoted`, `classifier_title_rule`, and `classifier_title_token`.

**Trace emission.** Each promotion emits a `classifier_title_promoted` trace event with the old difficulty, the new difficulty, the rule name, and the matched token.

### 4.9 Distribution Guard

When the request level contains the word `beginner`, the classifier checks the difficulty distribution after title promotion. If more than 50 percent of sources are classified as advanced, the guard demotes low-signal advanced sources back to intermediate and low-signal intermediate sources back to beginner.

**Demotion rules.**

| Current difficulty | Treatment score | Topic score | New difficulty |
| :--- | :--- | :--- | :--- |
| advanced | < 0.45 | — | intermediate |
| intermediate | < 0.30 | < 0.50 | beginner |

The guard reads `classifier_treatment` and `classifier_topic` from each source's metadata. When a source is demoted, metadata gains `classifier_distribution_demoted: true` and `classifier_demoted_from: <old difficulty>`. A `classifier_distribution_rebalanced` trace event records the before-and-after counts.

The guard is disabled when the request level does not contain `beginner`. Advanced requests, mixed requests, and range requests do not trigger the guard.

### 4.10 Confidence Formula

The classifier produces a confidence value between 0.10 and 0.95.

| Component | Formula |
| :--- | :--- |
| Base | 0.30 |
| Signal component | 0.05 × min(signals_fired, 6) |
| Text component | 0.10 × min(1, source_text_length / 500) |
| Agreement component | 0.20 × (1 − |treatment − topic|) |
| Explicit marker boost | 0.15 if any beginner or advanced marker fired |
| No-text penalty | −0.15 if source text < 80 characters |

**How signals_fired is counted.** Each of the following contributes one signal: a beginner marker match, an advanced marker match, an academic prose pattern match, a beginner prose pattern match, a high second-person density, a formal notation density above 0.05, a reference density above 0.03, a mean sentence length shift, a technical term density above 0.08, a compound noun density above 3.5, a named entity density above 2, a title formal notation density above 0.05, an academic publisher marker, a self-published marker, a citation count above 10, a DOI.

**How agreement is computed.** `1 − |treatment − topic|`. Two dimensions that agree produce confidence 0.20; dimensions that disagree produce lower confidence.

**Clamping.** The final value is clamped to `[0.10, 0.95]`. Sources with very little text floor at 0.10. Sources with many signals and strong text reach the 0.95 ceiling.

---

## 5. Stage 3 — Gates

Two gates sit between heuristic scoring and any LLM call. They protect the LLM from ranking structurally off-topic sources and prevent the LLM from being asked to choose between sources that share vocabulary with the query but not meaning.

### 5.1 Relevance Gate

**Where it runs.** `ConsensusRanker._apply_proportional_relevance_gate`.

**Input.** The heuristic-ranked list, per-source relevance factors, and the best relevance in the list.

**How the threshold is set.** For each source, the heuristic's own relevance factor (`relevance_factor`) is computed. Then:

```
effective_floor = max(best_relevance × retention_ratio, absolute_floor)
```

`absolute_floor` defaults to `0.05`. `retention_ratio` depends on the concept token count:

| Concept token count | Retention ratio |
| :--- | ----: |
| ≥ 5 | 0.20 |
| 4 | 0.25 |
| 3 | 0.30 |
| otherwise | 0.35 |

The retention ratio is tightened as the query becomes more specific. A query with many concept tokens has a lower ratio, so sources must be closer to the best relevance to pass.

**Pass condition.** A source passes when its relevance factor is at or above `effective_floor`.

**Rescue.** If the passed list is below `max(3, quality_floor_min_sources)` (three sources by default), the highest-scoring dropped sources are added back until the count reaches three. A `ranking_relevance_gate_rescue` trace event records the rescue.

**Broadened-query retry.** If `best_relevance < min_relevance_score` (0.20 by default), the ranker builds a broadened query from the topic, primary concept, and keywords, rescores the sources against the broadened query, and uses the broadened scores if they improve the best relevance. A `ranking_relevance_gate_broadened` trace event records the outcome.

**Empty-result protection.** If the relevance gate returns an empty list, the heuristic-ranked list is used unchanged. The pipeline never proceeds with zero sources because the gate dropped all of them.

### 5.2 Topic Presence Gate

**Where it runs.** `ConsensusRanker._apply_topic_presence_gate`.

**Input.** The relevance-gated list, the query.

**Concept token set.** The gate extracts concept tokens from `primary_concept`, `corrected_topic`, and `topic`, plus individual words from `keywords`. Tokens shorter than three characters are dropped.

**Source token set.** Each source's title, abstract, summary, and metadata values are tokenised into lowercase words of length ≥ 3.

**Overlap calculation.** For each query token, the gate checks whether any source token matches using fuzzy matching (`tokens_match`). The count of matched query tokens is `overlap`. Coverage is `overlap / total_query_tokens`.

**Head position score.** The title's first 70 percent of words (with a floor of two words) forms the head. The gate counts how many query tokens appear in the head, divided by the total query tokens. This produces a position score between 0.0 and 1.0.

**Pass condition.**

```
meets_overlap = overlap >= min_overlap (default 1)
meets_coverage = coverage >= min_coverage (default 0.05)
meets_position = head_position >= 0.25

pass if (meets_overlap AND meets_position) OR (meets_coverage AND meets_position)
```

A source that mentions the topic anywhere but never in the title head is dropped. A source that mentions it in the title head with enough overlap or coverage is kept.

**Rescue.** Same as the relevance gate. If the passed list drops below three sources, the highest-scoring dropped sources are added back.

**Trace emission.** Each gate run emits `ranking_topic_gate_applied` with input count, passed count, dropped count, min overlap, min coverage, and query token count.

### 5.3 Rescue Path

Both gates include a rescue path. The rescue threshold is `max(3, quality_floor_min_sources)`. Sources dropped by the gate are sorted by their original heuristic score descending, and the top N are added back into the passed list to reach the threshold. A trace event records how many sources were rescued.

The rescue does not re-order the passed list. Rescued sources are appended at their original rank position and re-sorted when the ranking list is next processed.

---

## 6. Stage 4 — Consensus Ranking

**Where it runs.** `ConsensusRanker.rank` after the two gates.

**Gate.** Consensus runs only when the mode's `skip_ranking_llm` is false and the source count exceeds one. Fast mode skips this stage entirely.

### 6.1 Single-Model vs Multi-Model Modes

The ranker selects its ranking path by the resolved mode.

| Mode | Ranking path | Model count |
| :--- | :--- | ----: |
| `fast` | heuristic only | 0 |
| `balanced` | single-model LLM | 1 |
| `deep` | consensus LLM | `max_models` from config |

The distinction is implemented in `_is_single_model_mode(mode)`. Fast and balanced modes use the single-model path even if `max_models` is set higher. Deep mode uses the multi-model path.

**Model selection.** `choose_models_for_task("ranking", limit)` returns the `ModelReference` list. The limit is 1 in single-model mode and `max_models` in multi-model mode. `max_models` defaults to 3 in `core/ranking_config.py` and is set to 1 in `configs/ranking.yaml`. At shipped configuration, deep mode also runs a single model.

**Candidate cap.** Sources sent to the LLM are capped at `top_n` in single-model mode (10 for fast, 15 for balanced, 20 for deep) and `max_llm_sources` in multi-model mode (default 20).

**Prompt construction.** The prompt is built by `build_source_ranking_prompt`. Three blocks are appended:
1. A strict requirement that every input source appears in the output and the ranking array contains exactly as many entries as sources sent.
2. Level-alignment rules forcing beginner and intermediate educational sources above advanced research papers for beginner requests.
3. Topic-alignment rules penalising tangential sources and instructing off-topic sources to be scored below `min_llm_score` (0.15 by default).

### 6.2 Voting Modes

The voting mode is configured in `configs/ensemble.yaml` and `configs/models.yaml`. The four valid values are defined by `VotingMode` in `core/models.py`.

| Mode | Semantics |
| :--- | :--- |
| `majority` | The ranking that the majority of models produced wins |
| `weighted` | Each model's vote is weighted by `ModelReference.weight` |
| `unanimous` | Consensus requires every model to agree |
| `judge` | All votes are sent to the judge unconditionally |

The shipped configuration uses `majority`.

### 6.3 Consensus Threshold

The consensus threshold is `ensemble_consensus_threshold` in `Settings`, default `0.7`. The threshold sets how many votes must match for consensus to be declared. The aggregation itself is performed by `ConsensusAggregator` in the LLM layer — see [docs/providers.md](providers.md).

**Interaction with single-model mode.** When only one model runs, the vote count is one. Consensus with one vote is 100 percent, which clears any threshold. The judge is not invoked.

### 6.4 Judge Invocation

The judge model is `ensemble_judge_model`, set to `ministral-14b-2512` in `configs/models.yaml` and `configs/ranking.yaml`. The judge is invoked by `ConsensusAggregator` when the agreement score falls below the consensus threshold and the vote count meets `min_votes_for_judge`.

| Parameter | Default | Config value |
| :--- | ----: | ----: |
| `min_votes_for_consensus` | 2 | 2 |
| `min_votes_for_judge` | 2 | 3 |
| `judge_max_attempts` | 2 | 1 |

The judge receives every vote's output plus the original prompt. The judge returns a final ranking. If the judge fails or returns no usable output, the aggregator falls back to the highest-weighted successful vote — or, if no vote is usable, the ranking is treated as a consensus failure and the pipeline uses the heuristic order.

**At shipped configuration.** Because `max_models` is 1 in `configs/ranking.yaml`, the judge is not reachable on the normal flow. The multi-model path runs only when the config is raised above 1.

### 6.5 Vote Parsing and Alignment Comparison

After `EnsembleEngine.run` returns, the ranker parses the ensemble's output and — in multi-model mode — each individual vote's output.

**Parsing.** `_parse_final_output` accepts a raw JSON string, a dict with a `rankings` key, or a dict where some key maps to a list. Each entry must have a `source_id` and either a score and confidence or a rank. Missing scores default to 0.5. Missing confidences default to 0.5. Duplicate `source_id` values are ignored. Entries are sorted by their stated rank ascending and then by score descending.

**Score normalisation.** A score below 0 becomes 0.0. A score between 0 and 1 is used as-is. A score between 1 and 100 is divided by 100. A score above 100 becomes 1.0.

**Difficulty override.** If the LLM returns a difficulty for a source and it differs from the classifier's difficulty, the LLM's difficulty replaces it on the source. This only happens when the LLM response includes a valid `Difficulty` value.

**Alignment comparison.** In multi-model mode, `_parse_votes` parses every successful vote into a list of `RankedSource`. Each parsed vote is scored by `_alignment_score(rankings, query_schema)`. If the best vote's alignment score exceeds the final consensus output's alignment score by more than 0.10, the best vote replaces the final consensus output. A `ranking_level_aligned_vote_selected` trace event records the swap.

### 6.6 Response Repair

LLM responses may be truncated when the output token limit is reached mid-JSON. `parse_truncated_json_object` attempts to repair truncated JSON by closing open brackets and quotes. A `learning_path_llm_repaired` trace event records the repair. If repair fails, `parse_json_object_response` runs. If parsing still fails, the response is discarded and the pipeline uses the heuristic order.

### 6.7 Fallback to Heuristic

Seven fallback triggers exist in `ConsensusRanker.rank`. Each produces the same outcome — the heuristic-ranked list is returned, alignment-adjusted, and passed to the quality floor.

| Trigger | Trace reason |
| :--- | :--- |
| Model selection raised an exception | `model_selection_failed` |
| Model selection returned no models | `no_models_available` |
| `EnsembleEngine.run` returned `None` | `ensemble_returned_none` |
| `ConsensusAggregator.aggregate` returned `None` | `consensus_returned_none` |
| Parsed rankings were empty after single-model parse | `single_model_parse_empty` |
| Parsed rankings were empty after consensus parse | `parsed_rankings_empty` |
| Any uncaught exception during the LLM path | `llm_exception` |

**Score filter rejection.** Even when parsing succeeds, sources with score below `min_llm_score` (0.15 by default) are dropped. If every source is dropped, the pipeline treats the ranking as empty and falls back to heuristic. A `llm_ranking_all_rejected` trace event records this.

**Merge after partial success.** When at least one source survives the score filter, the parsed rankings are merged with the heuristic rankings. Parsed rankings appear first (in the LLM's order), followed by any heuristic-ranked source not already present. The merged list is renumbered by position.

---

## 7. Stage 5 — Quality Floor and Beginner Rescue

**Where it runs.** `ConsensusRanker._finalize_quality` at the end of `rank`.

**Input.** The ranked list — either the LLM-merged list or the heuristic fallback — plus the query and the relevance map.

**Output.** The final ranked list for the run.

### 7.1 Quality Floor

**Where it runs.** `ConsensusRanker._apply_quality_floor`.

**Parameters.**

| Parameter | Config value | Default |
| :--- | ----: | ----: |
| `min_score` | 0.10 | 0.20 |
| `min_sources` | 3 | 3 |
| `band_ratio` | 0.35 | 0.50 |

**Dynamic floor.** The floor is not the config `min_score` alone. The ranker computes:

```
dynamic_floor = max(min_score, best_score × band_ratio)
```

The floor scales with the best score. If the best source scores 0.90, the dynamic floor is 0.90 × 0.35 = 0.315. If the best source scores 0.30, the dynamic floor is 0.30 × 0.35 = 0.105, which is above the 0.10 minimum.

**Pass condition.** Sources at or above `dynamic_floor` are kept. Sources below are dropped.

**Rescue.** If the kept list has fewer than `min_sources` entries, the highest-scoring sources are kept regardless of the floor to reach the minimum. A `ranking_quality_floor_rescue` trace event records the rescue.

**Output.** The kept list, sorted by score descending and confidence descending for ties. A `ranking_quality_floor_applied` trace event records the parameters and counts.

### 7.2 Beginner Rescue

**Where it runs.** `ConsensusRanker._maybe_rescue_beginner_sources`, after the quality floor.

**Purpose.** Some beginner-friendly sources score low on the heuristic formula because they are short, lightly cited, or on light platforms. The rescue adds a small number back into the ranked list when the query asks for a beginner or mixed path.

**Trigger conditions.** All three must hold:
1. The request is a beginner request or a mixed request (range or balanced profile).
2. No beginner source is present in the ranked list after the quality floor.
3. The dropped pool contains at least one beginner source with relevance above `min_relevance` (0.15 by default).

**Parameters.**

| Parameter | Config value | Default |
| :--- | ----: | ----: |
| `max_rescues` | 3 | 2 |
| `min_score_ratio` | 0.55 | 0.60 |
| `min_relevance` | 0.15 | 0.20 |

**Mixed-request relaxation.** For a mixed request that is not also a beginner request, `min_score_ratio` is lowered to at most 0.50 and `max_rescues` is raised to at least 3.

**Rescue score floor.** Each rescued source has its score floored to `best_score × min_score_ratio`. This is the minimum acceptable score for a rescued source. A source whose original score was already above that floor keeps its original score.

**Selection.** All dropped sources that are beginner-friendly and pass `min_relevance` are candidates. Candidates are sorted by score descending and confidence descending. The top `max_rescues` are added back into the ranked list.

**Combined sort.** Rescued sources join the kept list. The combined list is re-sorted by score descending and confidence descending.

**Trace emission.** A `ranking_beginner_rescue_applied` trace event records the rescue count, total after rescue, best score, minimum acceptable score, and how many candidates were rescued from each gate origin (`relevance`, `topic`, `quality_floor`).

---

## 8. Stage 6 — Score Normalisation and Final Ordering

**Where it runs.** `ConsensusRanker._enforce_alignment` and `ConsensusRanker._renumber`, called after the quality floor.

**Input.** The ranked list after quality floor and beginner rescue.

**Output.** A final ranked list with re-numbered ranks.

### 8.1 Relevance Penalties

Before the alignment sort, each source's score is multiplied by a relevance-based penalty:

| Condition | Multiplier |
| :--- | ----: |
| Relevance < 0.20 | × 0.25 |
| Relevance < 0.05 and beginner request | × 0.10 |

The relevance here is the heuristic relevance factor, not the LLM score. Sources with very low heuristic relevance are penalised even if the LLM gave them a high score.

### 8.2 Credibility Penalty

Some sources use language that suggests non-scientific framing: `artificial soul`, `conscious identity`, `quantum mind`, `quantum consciousness`, `universal love`, `universal consciousness`, `the pinnacle`, `transcendent`, `epistemological framework for`, `soul of`, `mystical`, `metaphysical framework for`. The ranker counts how many of these markers appear in the title or abstract.

| Hit count | Multiplier |
| ----: | ----: |
| 0 | 1.00 |
| 1 | 0.75 |
| 2 | 0.50 |
| 3+ | 0.35 |

A `ranking_credibility_penalty_applied` trace event records the source, the penalty, the score before, and the score after. The penalty is applied per source and does not change the rank at the moment of application; the change surfaces when the list is re-sorted.

### 8.3 Banded Sort

The final sort depends on whether the query is single-level.

**Beginner request.** Sources are sorted by `(beginner_band, −score, −confidence)`. The `beginner_band` function assigns each source an integer band:

| Source | Band |
| :--- | ----: |
| `difficulty == beginner` | 0 |
| `difficulty == intermediate` | 1 |
| `difficulty == advanced` | 2 |
| `difficulty == unknown` and beginner-source heuristic | 0 |
| `difficulty == unknown` and `source_type == research_paper` | 2 |
| `difficulty == unknown` and other | 1 |

The band sort puts beginner sources in the top block regardless of score, advanced sources in the bottom block, and intermediate sources in the middle. Within each band, higher score wins.

**Advanced request.** Sources are sorted by `(advanced_band, −score, −confidence)`. The `advanced_band` function assigns bands:

| Source | Band |
| :--- | ----: |
| `difficulty == advanced` | 0 |
| `source_type == research_paper` | 0 |
| `difficulty == intermediate` | 1 |
| Beginner-source heuristic | 2 |
| other | 1 |

**Neutral request.** Sources are sorted by `(−score, −confidence)`. No band structure.

### 8.4 Renumbering

After the sort, every `RankedSource` has its rank field updated to its position in the final list, starting from 1. The list is returned.

A `level_aligned` suffix is appended to the source's `reason` field when the query is single-level, whether beginner or advanced. Neutral queries do not receive the suffix.

---

## 9. Stage 7 — Learning Path Construction

**Where it runs.** `LearningPathBuilder.build`. Called by the pipeline after ranking and quality floor, in parallel with `SourceSummarizer.summarize_sources`.

**Input.** The ranked source list, the query, the mode.

**Output.** A `LearningPath` with ordered `LearningStep` entries. Each step has a title, an objective, estimated minutes, and a list of `RankedSource` resources.

### 9.1 Strategy Per Mode

| Mode | Strategy | Model tier | Timeout |
| :--- | :--- | :--- | ----: |
| `fast` | heuristic | no LLM | — |
| `balanced` | LLM fast tier | fast | 20 s |
| `deep` | LLM strong tier | strong | 30 s |

If no fast-tier reference is available, the strategy falls back to strong. If no strong-tier reference is available, it falls back to fast. If neither is available, the heuristic path runs.

### 9.2 Minimum Steps

The minimum step count scales with source count.

| Source count | Minimum steps |
| ----: | ----: |
| < 3 | 1 |
| 3–5 | 3 |
| 6–11 | 4 |
| 12+ | 5 |

A path with fewer steps than the minimum is padded by the heuristic builder. When the source count is below the minimum, the minimum is relaxed to the source count — a single-source run produces a single-step path.

**Maximum target steps.** `MAX_TARGET_STEPS = 6`. The heuristic builder never produces more than six steps. The LLM path may produce more; the builder keeps all of them if the step count meets the minimum.

### 9.3 LLM Path

**Prompt.** The prompt is built by `build_learning_path_prompt` with prompt tier `compact`. The ranked sources are serialized with fields `source_id`, `title`, `platform`, `source_type`, `difficulty`, `score`, and `rank`. The prompt asks for a JSON object with an array of steps, each with title, objective, estimated_minutes, and a list of source IDs.

**Token budget.** The `max_tokens` budget is dynamic. It is computed as:

```
step_target = clamp(source_count, MINIMUM_STEPS, MAX_TARGET_STEPS)
raw = TOKEN_WRAPPER_BUDGET (1500) + step_target × PER_STEP_TOKEN_BUDGET (600)
final = clamp(raw, TOKEN_FLOOR (4000), TOKEN_CEILING (6000))
```

A small source list gets 4000 output tokens. A large source list gets up to 6000.

**Response handling.** If the response's token count reaches 98 percent of `max_tokens`, or the content ends with a trailing comma, colon, open bracket, or open brace, or the braces are unbalanced, the response is considered truncated. `parse_truncated_json_object` runs. If truncation repair succeeds, the parsed path is used. If not, `parse_json_object_response` runs. If that also fails, the LLM path is discarded and the heuristic path runs.

**Payload unwrapping.** The parsed JSON may have a wrapper: `{"learning_path": {...}}`, `{"path": {...}}`, `{"result": {...}}`, `{"output": {...}}`, `{"data": {...}}`, or a bare `{"steps": [...]}`. The unwrapper finds the first `steps` array at any depth and uses it.

**Resource resolution.** Each step's source IDs are looked up in the ranked map. IDs that do not match any ranked source are ignored. Sources that have already been used by a previous step are skipped — a source appears at most once across the whole path.

**Objective fallback.** If a step has an objective but no title, the objective becomes the title. A step with neither is dropped.

**Estimated minutes.** If the LLM returns an integer value for `estimated_minutes`, it is used. Otherwise, the estimate is `max(30, resource_count × 30)`.

**Empty path.** If the LLM returns steps but no step contains a valid resource, the path is considered insufficient and the heuristic path runs.

**Insufficient path.** If the LLM path has fewer steps than the minimum step count AND the source count is at or above the minimum, the heuristic path runs. The `learning_path_llm_insufficient` trace event records the LLM's step count versus the minimum.

### 9.4 Heuristic Path

**Where it runs.** `_heuristic_path` inside `LearningPathBuilder`.

**Structure.** Four canonical steps are produced:

| Step | Title | Objective | Candidate pool |
| ---: | :--- | :--- | :--- |
| 1 | Foundations and Basics | Start with beginner-friendly sources | Beginner-classified sources, or easiest available |
| 2 | Core Concepts | Build the main concepts | Intermediate sources, or unused easiest sources |
| 3 | Applied Practice | Apply the concepts through code, models, datasets | Repository, model, dataset, or code-bearing sources, or unused documentation |
| 4 | Advanced Research | Move to advanced papers and deeper material | Advanced sources, or unused harder sources |

**Resource assignment.** Each step takes up to `max_resources_per_step` sources (default 4). Sources are removed from the pool once assigned. A step with an empty pool is skipped.

**Step 1 fallback.** If no beginner-classified source exists, the easiest available sources (by difficulty order) fill the first step. A reason string notes "no explicit beginner source was found".

**Resource reason.** Each assigned source has its reason field updated to explain why it was placed in this step: "Selected because this source is beginner-friendly and matches the requested starting level", "Selected because this source explains core concepts for this topic", and so on.

**Minimum step padding.** If the heuristic path produces fewer steps than the minimum and unused sources remain, additional "Deepen Understanding" steps are added using the unused sources in order.

**Cap.** The path is capped at `MAX_TARGET_STEPS = 6` steps.

**Sorting and annotation.** Steps are re-numbered from 1. Each objective is annotated with the domain list, the learner level, and the ordering guarantee `basics -> core -> applied -> advanced`.

### 9.5 Resource Swap

**Where it runs.** `_maybe_swap_weak_resources` inside the LLM path parser, after the LLM's steps have been parsed.

**Trigger.** After the LLM's path has been parsed, the builder inspects each step. If the weakest resource on a step has score below `MIN_STEP_RESOURCE_SCORE = 0.30`, a swap is attempted.

**Swap logic.**
1. Collect the unused ranked sources whose score is at or above `MIN_STEP_RESOURCE_SCORE`. This is the candidate pool.
2. Sort the pool by score descending.
3. For each step with a weak resource, look for the first candidate whose source falls in the step's difficulty band.
4. If the candidate's score exceeds the weak resource's score, swap.
5. Remove the replacement from the candidate pool and add the weak resource to the pool.

**Step difficulty bands.**

| Band | Matching difficulty | Matching source type | Matching platform |
| :--- | :--- | :--- | :--- |
| `advanced` | advanced, intermediate | research_paper | — |
| `beginner` | beginner, intermediate, beginner-source heuristic | — | beginner platforms |
| `intermediate` | intermediate | course, book, documentation | wikipedia, wikibooks, openstax, libretexts, mit_ocw |

**Step band detection.** The step's title is inspected. The presence of `advanced`, `research`, `expert`, `deep dive`, `in depth` → advanced. The presence of `foundation`, `basics`, `intro`, `introduction`, `fundamentals`, `getting started`, `primer`, `overview` → beginner. The presence of `core`, `intermediate`, `applied`, `practice`, `synthesis`, `application`, `techniques`, `methods` → intermediate. A title matching none of these has no band and is skipped.

**Trace emission.** Each swap emits a `learning_path_step_resource_swapped` trace event with the step number, step title, band, old source ID, new source ID, old score, and new score. A total count is emitted at the end as `learning_path_resource_swaps_total`.

### 9.6 Padding

**Where it runs.** `_pad_steps` inside `LearningPathBuilder`, when the heuristic path still has fewer steps than the minimum after step construction and when the LLM path does not meet the minimum.

**Padding rule.** Unused ranked sources are appended as new steps, one per source, until the minimum step count is reached. Each padded step has:

- A title of `Deepen Understanding: <first 60 characters of source title>`
- An objective of `Study <title> to extend your knowledge.`
- An estimated time of 45 minutes
- One resource, whose reason field starts with `[padded] LLM path produced fewer than <N> steps; source added to satisfy minimum length`

**Marker.** The `[padded]` prefix on a resource's reason marks a step as padding. The pipeline uses this to detect when the LLM path was insufficient and additional sources filled the gap.

**Renumbering.** After padding, every step has its `step` field set to its position in the final list, starting from 1.

### 9.7 Alignment and Annotation

**Where it runs.** `_align_path`, at the end of every path construction.

**Resource sort within step.** The resources of each step are sorted by difficulty order ascending: beginner (0), intermediate (1), advanced (2). Sources with `difficulty == unknown` fall back to beginner-source heuristic or research-paper heuristic.

**Step sort.** Steps are sorted by `(title_band, difficulty_score, original_index)` where `title_band` is 0 for beginner-titled steps, 1 for intermediate-titled, 2 for advanced-titled. A step with a title like "Foundations" sorts before a step titled "Advanced Research".

**Renumbering.** Steps are renumbered from 1.

**Annotation.** Each step's objective is annotated unless it already contains `Domain:`. The annotation format is:

```
Domain: <comma-separated target domains or "general"> | Level: <learner level> | Ordering: basics -> core -> applied -> advanced.
```

**Trace emission.** `_align_path` emits a `learning_path_strategy` trace event with the strategy (`ai`, `ai_padded`, `heuristic`, `padded`, or `none`), the total step count, the padded flag, the source count, and the mode.

---

## 10. Stage 8 — Path Enhancement

**Where it runs.** `PathEnhancer.enhance`, called by `ResearchPipeline._run_path_enhancement` when `mode != fast` and after the learning path builder has run.

**Input.** The learning path, the ranked source list, the query, and the mode.

**Output.** An `EnhancedLearningPath` with per-step enhancements.

**Enhancement shape.** Each `StepEnhancement` carries prerequisites, key concepts, and suggested projects for a single step. The enhanced path exposes `enhancement_for_step(step_number)` to look up the enhancement for a specific step.

**Strategy per mode.**

| Mode | Strategy |
| :--- | :--- |
| `fast` | skipped (not called) |
| `balanced` | heuristic or LLM, per `PathEnhancer` mode gate |
| `deep` | strong-tier LLM |

**Constants.**

| Constant | Value |
| :--- | ----: |
| `ENHANCER_MAX_TOKENS` | 800 |
| `ENHANCER_TEMPERATURE` | 0.0 |
| max tokens per step | not defined in code — the enhancer uses the global constant |

**Heuristic enhancement.** The heuristic enhancer reads each step's resources and produces prerequisites, key concepts, and project suggestions from titles and difficulty bands. It does not call an LLM.

**LLM enhancement.** The enhancer selects a model reference by strategy. The prompt includes the step title, objective, and the titles of its resources. The response is parsed into `StepEnhancement` entries. If parsing fails, the heuristic enhancer runs.

**Alignment.** After the enhancement is built, `_align_path_order` may re-order steps to satisfy the beginner-to-advanced ordering. It classifies the steps and if it finds a beginner-intended step after an advanced step, it re-sorts.

**Fallback.** If the LLM call fails, the heuristic enhancer runs. If the heuristic enhancer fails, the original learning path is used unchanged. A `path_enhancement_failed: <reason>` warning is recorded on the pipeline state either way.

**Output placement.** The enhanced path is stored on `state.enhanced_learning_path`. It is not merged into the original path. Both the original `learning_path` and the `enhanced_learning_path` appear in the JSON artifact.

---

## 11. Related Documents

| Document | Contents |
| :--- | :--- |
| [docs/pipeline.md](pipeline.md) | Per-stage contract for the full research pipeline |
| [docs/architecture.md](architecture.md) | Eight-layer map, module inventory, runtime flow, fallback chains |
| [docs/sources.md](sources.md) | Base client contract and every platform client |
| [docs/providers.md](providers.md) | Provider manager, router, ensemble, aggregator, guardrails |
| [docs/data-model.md](data-model.md) | Pydantic models, SQLite schema, output payload shape |
| [docs/configuration.md](configuration.md) | Precedence order, every YAML file, environment variables, modes |

