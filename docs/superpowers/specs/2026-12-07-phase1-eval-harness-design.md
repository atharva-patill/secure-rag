# Phase 1 — Evaluation & Ground-Truth Harness Repair

Date: 2026-12-07
Status: approved (user), implementation in progress

## Intent

Make the measurements behind Paper 1 (JISA: pre-embedding document-side
privacy vs. utility) valid, query-dependent, and reproducible. The current
harness produces hit rates at uniform chance and privacy metrics that are
inflated by evaluation bugs, so neither retrieval utility nor leakage numbers
can support a paper claim.

## Why the current numbers are invalid

- `benchmarks/retrieval/ground_truth_v2.json` contains 600 per-record queries
  built from 5 fixed templates. The query string is identical for all 120
  records, so retrieval relevance is independent of the query. Measured
  `summary` / `phi_*` Hit@5 = 4.17% = 5/120 = uniform chance; all three
  configs are identical.
- `benchmarks/privacy_eval.py` checks each record's PII against the *whole*
  chunk corpus, masks with `DefaultPolicy` instead of the production
  `medical` policy + detector stack, counts PII fields that never occur in
  the text as successfully masked (`address` = 0/120 present but 100%
  recall), evaluates retrieval leakage on `queries[0]` only, truncates
  PHI-in-answer records/queries, and records no detector precision/recall/FPR
  or provenance.

## Goals

1. Every retrieval query has a relevant set derived from the query's own
   anchor predicate; no non-relevant record satisfies the predicate.
2. Retrieval metrics (Recall@K, Precision@K, MRR, nDCG@K, Hit@K) computed
   with one documented, record-deduplicated definition set.
3. Privacy metrics measure each record against its own indexed chunks, using
   the same policy/detector stack as `build_rag()`.
4. Masking recall denominators include only PII values actually present in
   the record text.
5. Detector Precision / Recall / False Positive Rate reported explicitly.
6. Retrieval leakage aggregated across all queries per record; PHI-in-answer
   covers the full test set with explicit, non-silent sample metadata.
7. All artifacts carry seed, dataset SHA-256, split, model/config identifiers.

## Non-goals

- Query-side masking, query transformation, identity-consistent
  pseudonymisation (Paper 2).
- Broad refactors of `secure_rag/`; production pipeline changes limited to
  harness alignment.
- Claims of end-to-end privacy, query privacy, log redaction, differential
  privacy, or unimplemented runtime flags.

## Constraints

- `pre` masking happens only inside `build_rag()` before chunking/embedding.
- `raw` and `post` share one raw index.
- Never mask the query.
- v2 artifacts must remain readable (historical provenance).
- Deterministic generation with `GROUND_TRUTH_SEED = 42`.

## Approaches considered

1. Append a discriminator to each existing template query; keep v2 in place.
   Rejected: silently changes the meaning of the historical artifact.
2. Hand-author per-record queries. Rejected: not reproducible, does not scale.
3. **Chosen:** deterministic anchor builder. For each record, derive a
   non-PII anchor tuple from structured clinical attributes (age, sex,
   primary diagnosis, treatment) and, for datasets without parseable
   attributes, discriminative vocabulary terms. The query text is
   `"{anchor context}. {original intent question}"`; the relevant set is
   re-derived by applying the anchor predicate to the corpus. Version the
   result as v3 and keep v2.

## Design

### Ground truth v3 (`benchmarks/retrieval/ground_truth.py`)

- New `GROUND_TRUTH_VERSION = "v3"`, `ground_truth_v3.json`.
- Keep `generate_ground_truth_v2()` and the v2 file unchanged.
- New `generate_ground_truth_v3()`:
  - parses age, sex, diagnosis list, treatment list from each record;
  - selects an anchor: age + sex + primary diagnosis + first treatment,
    deterministically choosing among candidates with `random.Random(seed)`;
  - `relevant_records` = all records whose text contains every anchor term
    (exact, case-insensitive), verified to include the source record;
  - five intents per record: factual, summary, phi_aadhaar, phi_phone,
    phi_mrn, each with the anchor prefix and the original intent question;
  - aggregate queries carried over unchanged (already predicate-derived);
  - metadata block: `version`, `seed`, `generated_at`, `dataset_path`,
    `dataset_sha256`, `dataset_size`, `split`, `generator`
    (`anchor_v1`), `anchor_terms`, `intents`, `statistics`.
- `validate_ground_truth()` gains v3 support and independently recomputes
  every query's relevant set from the dataset, failing on any mismatch.

### Retrieval runner/metrics

- `benchmarks/retrieval/runner.py`: default `--version v3`; v3 uses the full
  MRN dataset; provenance copied from the ground-truth metadata into the
  results artifact.
- `benchmarks/retrieval/metrics.py`: add `ndcg` to `METRIC_NAMES`;
  `ndcg_at_k()` uses binary gains with record deduplication and ideal DCG
  `sum_{i=1..min(|rel|,k)} 1/log2(i+1)`; parameterize artifact paths by
  version; keep v1/v2 validation behavior.

### Privacy eval (`benchmarks/privacy_eval.py`, `benchmarks/_common.py`)

- `_common.build_index(..., use_masking=True)` uses
  `load_policy("medical")` + `load_detector_stack("medical")` exactly like
  `build_rag()`; new `build_index_with_record_map()` returns
  `(store, chunks, chunk_record_map)`.
- Per-record document leakage: only that record's chunks are scanned. Only
  PII values present in the raw record text enter the denominator (absent
  values recorded separately, not counted).
- Masking recall: same production stack; only fields present in raw text
  are counted; report present/masked/recall per field.
- Detector classification: character-level span precision/recall/FPR of the
  detector stack against known PII spans in the raw text, overall and per
  label. Single-pass detection is used for span coordinates; end-to-end
  `mask_text` behavior is captured by value-level masking recall.
- Retrieval leakage: all queries per record; per-field leak counted when the
  value appears in any top-k chunk for that query; report both
  `leaked_pairs/total_pairs` and `any_query_leak` per field.
- PHI-in-answer: all test records and all queries by default; optional
  explicit bounds via CLI/env recorded in metadata.
- Retrieval utility: anchored queries for the MED dataset using the shared
  anchor builder; Recall@K, Precision@K, MRR, nDCG@K computed with the same
  metric functions as the retrieval benchmark.
- Provenance: seed, dataset path/hash, split, counts, policy name, detector
  stack, embedding model, K, config ids, code version.

### Shared anchor builder

New `benchmarks/retrieval/anchors.py`:

- `dataset_sha256(path)`.
- `build_anchor_terms(record_text, pii_values, corpus, rng)`:
  - candidate terms: structured diagnosis/treatment items, clinical vocab,
    exam fragments, `age/sex` phrase;
  - excludes terms overlapping any PII value and pure numeric PHI;
  - greedily selects the most discriminative terms until the matching set
    has size 1 (or terms are exhausted), preserving determinism;
  - returns anchor terms plus the derived matching record set.
- `derive_matches(terms, corpus)`.
- Used by ground truth v3 and by privacy eval (MED records).

### Tests

- `tests/test_ground_truth_v3.py`: determinism, anchor presence, predicate =
  relevant set (no non-relevant match), non-PII anchors, metadata fields,
  v2 preserved.
- `tests/test_retrieval_metrics_ndcg.py`: nDCG known values, dedup, empty
  relevant, k > index.
- `tests/test_privacy_eval.py`: per-record leakage isolation, present-only
  masking-recall denominators, multi-query leakage aggregation, full-set
  PHI-in-answer traversal, detector span P/R/FPR.

## Risks / limitations

- Anchors are synthetic and template-derived; they test retrieval, not
  clinician-authored query distribution.
- Single-pass detector span evaluation differs from the two-stage
  `mask_text` order; documented explicitly.
- Over-masking of hospitals/dates/clinical words counts as false positives
  under strict PII ground truth; this is the over-redaction signal, not a
  bug.
- LLM answer metrics require `HF_API_KEY`; full-set runs cost more.
- spaCy NER varies by model version; model id is recorded.

## Verification

- `python3 -m pytest tests/`
- `python3 benchmarks/retrieval/ground_truth.py` (v3 validation pass)
- `python3 -m benchmarks.retrieval.runner --version v3`
- `python3 -m benchmarks.retrieval.metrics`
- `HF_API_KEY=dummy-for-test python3 benchmarks/privacy_eval.py`
- Compare before/after hit rates; before ≈ uniform chance, after should be
  well above chance with a measurable pre-masking utility gap.
