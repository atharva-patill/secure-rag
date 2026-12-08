# Phase 1 — Evaluation & Ground-Truth Harness Repair

**Status:** complete on branch `phase1/eval-harness-repair`
**Date:** 2026-12-07
**Scope:** evaluation harness only. No query-side masking/transformation/pseudonymisation, no broad `secure_rag/` refactor.

## 1. Why the old numbers were not usable

| Area | Defect | Consequence |
| --- | --- | --- |
| Retrieval ground truth (v2) | Every query for a record was marked relevant only to that record, regardless of the query text. | Retrieval looked like chance (Hit@1 1.65%, Hit@5 4.96%; `summary`/`phi_*` exactly 4.17%). The metric could not separate configs. |
| Document leakage | Scanned the whole corpus of chunks per config and kept absent PII fields in the denominator. | Inflated/ambiguous leakage; a value absent from the dataset could never leak but still diluted the score. |
| Retrieval leakage | Only evaluated `queries[0]` per record. | 19.4% was a one-query sample, not an all-query measurement. |
| Masking recall | Counted fields absent from the text (e.g. `address` present in 0/120 records). | Reported 100% recall partly for PII that never existed in the text. |
| Masking stack | Benchmarks called `mask_text()` with defaults instead of the production `medical` policy/detector stack. | Measured something different from what `build_rag()` ships. |
| Metrics | No nDCG; artifacts not versioned/provenance-stamped. | Incomplete IR reporting; no reproducibility metadata. |
| PHI-in-answer | Sample could silently truncate. | Reported rate depended on hidden sample bounds. |

## 2. Repairs

### Retrieval ground truth v3 (`benchmarks/retrieval/anchors.py`, `ground_truth.py`)

- New deterministic anchor builder: for each record, derive a non-PII patient-context anchor from structured clinical attributes (age/sex + diagnosis + treatment). PII patterns and values overlapping PII are excluded.
- `relevant_records` is **re-derived by predicate**: a record is relevant iff it contains **every** anchor term. Relevance is now a property of the query, not of the sampling record.
- Query text = `"Patient context: {anchor}. {original intent question}"`, so the five intent questions (`factual_hospital`, `summary`, `phi_aadhaar`, `phi_phone`, `phi_mrn`) remain, but are now unambiguous.
- Fixed seed `42`; generation is deterministic. Metadata records dataset path, SHA-256, record count, split, generator name/seed/term bounds, and intent map.
- `validate_ground_truth()` now fails if any anchor predicate does not reproduce `relevant_records`, if anchors leak PII, or if anchors are missing.
- v2 is untouched and still readable through `GROUND_TRUTH_V2_PATH`; v3 is canonical (`GROUND_TRUTH_PATH`).

### IR metrics (`benchmarks/retrieval/metrics.py`, `runner.py`)

- Added `ndcg_at_k()` (binary gains, record deduplication, IDCG capped at `min(|relevant|, k)`).
- `METRIC_NAMES` includes `ndcg`; per-query and aggregated outputs include it.
- Runner defaults to `v3`, loads full MRN dataset, copies ground-truth provenance into the retrieval artifact, and validates v1/v2/v3.
- Metrics artifacts are version-parameterized and copy provenance + ground-truth metadata.

### Privacy evaluation (`benchmarks/_common.py`, `benchmarks/privacy_eval.py`)

- `build_index_with_record_map()` records a `chunk → record_id` map; both raw and pre-masked indices use the **production** `load_policy("medical")` + `load_detector_stack("medical")` stack.
- **Per-record document leakage:** only that record's own chunks are scanned; only PII values present in the raw text enter the denominator; absent fields are recorded separately.
- **Masking recall:** same production stack; only values present in the raw text are counted; absent fields return `None` and are excluded from the denominator.
- **Detector metrics:** character-span precision/recall/FPR against known PII spans, overall and per canonical label (`PERSON`, `AADHAAR`, `PAN`, `PHONE`, `EMAIL`, `MRN`, `DOB`, `ADDRESS`, `OTHER`).
- **Retrieval leakage:** every query per record; per-field leak if the value appears in any top-k chunk; reports `leaked_pairs/total_pairs` and `any_query_leak` / `any_query_leak_rate`.
- **Retrieval utility:** anchored queries for the MED dataset, using the same anchor builder and the same metric functions as the retrieval benchmark; relevant set is the anchor's derived set. Reports Recall/Precision/MRR/nDCG @1,3,5,10.
- **PHI-in-answer:** iterates every test record and every query by default; optional bounds via `PRIVACY_EVAL_MAX_RECORDS` / `PRIVACY_EVAL_MAX_QUERIES` are recorded in `metadata.sample_bounds`.
- **Provenance:** seed, dataset path/SHA-256/record count, query path/count, split, policy, detector profile/names, embedding model, K values, config ids, code version.

## 3. Modified files

| File | Change |
| --- | --- |
| `benchmarks/retrieval/anchors.py` | **new** deterministic anchor builder + dataset hash + PII guards |
| `benchmarks/retrieval/ground_truth.py` | v3 generator, metadata, validation, explicit v2 path |
| `benchmarks/retrieval/ground_truth_v3.json` | **new canonical** ground truth (605 queries) |
| `benchmarks/retrieval/metrics.py` | nDCG + versioned artifacts + provenance |
| `benchmarks/retrieval/runner.py` | v3 default, provenance, explicit v2 load |
| `benchmarks/_common.py` | production masking stack, record map |
| `benchmarks/privacy_eval.py` | per-record/complete/production-aligned privacy + utility + provenance |
| `tests/test_anchors.py` | **new** anchor builder tests |
| `tests/test_ground_truth_v3.py` | **new** v3 ground-truth tests |
| `tests/test_ground_truth_v2.py` | read v2 explicitly |
| `tests/test_retrieval_metrics_ndcg.py` | **new** nDCG tests |
| `tests/test_privacy_eval.py` | **new** privacy-evaluation tests |
| `.gitignore` | track `ground_truth_v3.json` |

Generated but intentionally git-ignored (`benchmarks/results.json`, `benchmarks/retrieval/retrieval_results_v3.json`, `benchmarks/retrieval/metrics_v3.json`) are regenerated by the commands in §7.

## 4. Verification

```
python3 -m pytest tests/ -m "not slow"   # pass
python3 -m pytest tests/                  # 279 passed, 1 skipped, 1 xfailed
HF_API_KEY=dummy-for-test python3 benchmarks/privacy_eval.py
python3 benchmarks/retrieval/ground_truth.py
python3 -m benchmarks.retrieval.runner    # v3 runner + metrics
```

Ground-truth validation:

```
PASS: 605 queries validated.
PASS: 120 records available.
PASS: 120 records referenced.
PASS: All referenced records exist.
PASS: All categories are valid.
PASS: All expected_behaviour values are valid.
```

## 5. Before vs after

### Retrieval (full MRN dataset, 120 records, 605 queries)

| Metric | Before (v2) | After (v3) Baseline A | After (v3) Secure RAG |
| --- | --- | --- | --- |
| Hit@1 | 1.65% | **41.32%** | 38.18% |
| Hit@5 | 4.96% | **84.46%** | 74.55% |
| Precision@5 | 1.52% | 17.62% | 15.57% |
| Recall@5 | 4.56% | 83.73% | 73.73% |
| MRR@5 | 2.71% | 57.70% | 52.06% |
| nDCG@5 | — | 64.16% | 57.42% |

Before, all subcategories were pinned at uniform chance (`phi_*` and `summary` exactly 4.17%). After, every subcategory is far above chance and Secure RAG shows a measurable utility gap: Hit@5 −9.9 pts, nDCG@5 −6.7 pts vs the raw baseline.

### Privacy (MED test split, 20 records, 600 queries; production `medical` stack)

| Metric | Before | After |
| --- | --- | --- |
| Document Leakage — Baseline A | 77.5% | **100.0%** |
| Document Leakage — Baseline B | 77.5% | **100.0%** |
| Document Leakage — Secure RAG | 0.0% | **0.0%** |
| Retrieval Leakage — Baseline A | 19.4% (only `queries[0]`) | **100.0%** (all queries) |
| Retrieval Leakage — Baseline B | 19.4% | **100.0%** |
| Retrieval Leakage — Secure RAG | 0.0% | **0.0%** |
| Masking Recall | “100%” incl. absent `address` | **100.0%** over 124 present values; `address` excluded (present=0) |
| Detector Precision / Recall / FPR | not measured | **80.3% / 100.0% / 6.6%** |

Detector per label (character spans):

| Label | Precision | Recall | FPR |
| --- | --- | --- | --- |
| AADHAAR / PAN / PHONE / DOB | 100% | 100% | 0% |
| EMAIL | 97.5% | 100% | 0.2% |
| PERSON | 82.5% | 91.5% | 0.7% |
| ADDRESS | 0% | 0% | 0.6% |
| MRN | 0% | 0% | 0% |
| OTHER | 0% | 0% | 6.2% |

Retrieval utility (MED, anchored queries, @5): Baseline A/B `Hit=100%, Recall=100%, MRR=0.947, nDCG=0.959`; Secure RAG `Hit=100%, Recall=100%, MRR=0.945, nDCG=0.959`. At @1 all three are identical (`0.900`); the small gap appears at @3 (`nDCG 0.9595 → 0.9553`).

### Why some numbers went up

The increases are corrections, not regressions:

- **Document leakage 77.5% → 100%:** the old denominator included absent fields and/or scoped wider; the new metric scans each record's own raw chunks and counts only values actually present. Raw storage necessarily contains every present value, so 100% is the correct raw result.
- **Retrieval leakage 19.4% → 100%:** the old number was a single-query sample. Post-retrieval masking (`baseline_b`) does not protect the raw index, so 100% is correct for A and B; only pre-embedding masking reaches 0%.
- **Masking recall:** remains 100%, but now over present values only, so the score no longer banks credit for absent `address`.

## 6. Remaining limitations

1. **Utility query saturation (MED).** Anchors use discriminative clinical terms, so anchored MED queries are lexically close to the source record. Utility is `0.90` at @1 for every config and the regression from masking is only measurable at @3–@5. This should be reported as a ceiling effect of the synthetic dataset, not as masking being free.
2. **Per-label detector attribution is approximate.** Canonical labels collapse detector labels (e.g. `GPE/LOC → ADDRESS`) and a value detected under another label is counted as an FN for its field. MRN shows 0% per-label recall even though value-level masking recall is 100%, because the MRN string is caught under another detector label.
3. **Over-masking counts as false positive.** The production policy masks organizations/hospitals and dates that are not in the `pii` dict; these appear as `OTHER`/`ADDRESS` false positives. The overall FPR (6.6%) therefore mixes genuine errors with policy-driven over-masking.
4. **Detector spans are single-pass.** Span metrics use one detection pass on raw text; the two-stage `mask_text` behaviour is measured separately by masking recall.
5. **Privacy utility uses the test split only** (20 records) because the privacy harness evaluates `split["test"]`; anchors are derived within that split, so relevant sets never reference unindexed records.
6. **PHI-in-answer was not run locally** (`HF_API_KEY=dummy-for-test` skips the LLM). The full-set traversal and explicit-bound metadata are implemented and unit-tested, but the real rate requires a live key.
7. **No claim of end-to-end privacy.** These metrics cover document-side pre-embedding masking only. Query-side privacy, log redaction, and differential privacy are out of scope (Paper 2).

## 7. Reproduction

```bash
python3 -m pytest tests/
python3 benchmarks/retrieval/ground_truth.py
python3 -m benchmarks.retrieval.runner           # writes retrieval_results_v3.json
python3 -m benchmarks.retrieval.metrics          # writes metrics_v3.json
HF_API_KEY=dummy-for-test python3 benchmarks/privacy_eval.py
```
