# Secure RAG — Phase 3 Architecture

**Status:** Phase 3 (2026-12-08). Package version `0.2.0a4`.

This document describes the post-decoupling module layout, the three explicit
mask modes, the detector/policy/transformation split, and the failure
behaviour. It is the architecture reference; the measured claims live in
`reports/phase3_core_decoupling.md` and the run ledger in
`SECURE_RAG_PROGRESS_TRACKER.md`.

## Scope

The contribution is **pre-embedding, document-side protection**. In the default
mode, sensitive spans are detected and transformed before chunking, embedding,
and indexing. The query is never masked in any mode. Logs, traces, exception
text, and provider payloads are outside this boundary. No end-to-end privacy,
differential-privacy, or HIPAA/DPDP/GDPR guarantee is claimed.

## Module map

| Module | Responsibility |
|---|---|
| `secure_rag/rag_pipeline.py` | Public facade: `build_rag()`, `rag_answer()`, input cleaning |
| `secure_rag/pipeline.py` | `index_records()`, `IndexBuild`, `INDEX_MODE`, mode validation |
| `secure_rag/detectors/base.py` | `DetectedEntity`, `EntityDetector`, detector errors |
| `secure_rag/detectors/regex.py` | Structured patterns (email, phone, Aadhaar, PAN, MRN, DOB) |
| `secure_rag/detectors/domain.py` | Domain/medical term rules |
| `secure_rag/detectors/ner.py` | spaCy NER, fail-closed by default |
| `secure_rag/detectors/contextual.py` | Contextual name fallback for names spaCy misses |
| `secure_rag/detectors/resolver.py` | Containment absorption and priority-ordered overlap resolution |
| `secure_rag/detectors/registry.py` | Named detector profiles |
| `secure_rag/detection.py` | Compatibility facade: `detect_entities()`, `apply_detections()` |
| `secure_rag/policies/base.py` | `Action` (`MASK`/`KEEP`) and `MaskingPolicy.decide()` |
| `secure_rag/policies/default.py` | Mask-everything default for low-level callers |
| `secure_rag/policies/engine.py` | Category/profile rules and preserved terms |
| `secure_rag/policies/loader.py` | Built-in policy names and YAML loading |
| `secure_rag/masking/result.py` | `Replacement`, `MaskResult`, offset-safe rendering |
| `secure_rag/masking/redaction.py` | `[NAME_MASKED]`-style placeholders |
| `secure_rag/masking/pseudonymisation.py` | Document-scoped `[PERSON_1]`, `[EMAIL_1]` tokens |
| `secure_rag/masking/registry.py` | Transform registry |
| `secure_rag/masking/orchestrator.py` | `mask_document()`, `mask_text()`: detect → policy → transform |
| `secure_rag/masker.py` | Compatibility facade over `masking/` |
| `secure_rag/cli.py` | CLI flags for mode, transform, profile, policy, `k`, logging |

## Data flow

### `pre_embedding` (default, shipped method)

```
document → split_into_records → detect once on original text
         → policy MASK/KEEP → one transform pass
         → chunk_record → embed_chunks → VectorStore
```

`index_records(mask_mode="pre_embedding")` resolves the `medical` policy and
the selected detector profile, masks each record, then chunks and embeds.
`rag_answer(mask_mode="pre_embedding")` passes retrieved chunks through
unchanged.

### `post_retrieval`

```
document → split_into_records → chunk_record → embed_chunks → VectorStore
query (raw) → retrieve → mask each retrieved chunk → generate
```

`build_rag(mask_mode="post_retrieval")` builds the **same raw index** as
`raw`. The answer-time step detects and transforms each retrieved chunk
independently. Pseudonym counters restart per chunk, so this mode does not give
cross-chunk identity consistency.

### `raw`

```
document → split_into_records → chunk_record → embed_chunks → VectorStore
query (raw) → retrieve → generate
```

Used only as Baseline A. It shares the raw index with `post_retrieval`.

## Mode table

| `mask_mode` | Index contents | Answer-time context | Default |
|---|---|---|---|
| `pre_embedding` | Masked | Unchanged | Yes |
| `post_retrieval` | Raw | Each chunk masked | No |
| `raw` | Raw | Unchanged | No |

Rules:

- `INDEX_MODE` maps `pre_embedding → pre_embedding` and both
  `raw`/`post_retrieval → raw`. The privacy benchmark builds exactly two
  indices.
- The query is never masked in any mode.
- Invalid mode or transform names raise `ValueError`.

## Detector profiles

| Profile | Stack | Intended use |
|---|---|---|
| `medical` | regex + medical domain + spaCy + contextual names | Production default |
| `hybrid` | regex + spaCy + contextual names | Ablation without domain terms |
| `regex` | regex | Structured-identifier lower bound |
| `ner` | spaCy | NER-only ablation |
| `domain` | regex + medical domain | Domain-rule ablation |

`load_detector_stack(None)` preserves the historical default (regex + spaCy +
contextual names). Unknown profiles raise `ValueError`.

### Detection contract

`DetectedEntity` carries `start`, `end`, `text`, `label`, `source`, `priority`,
`order`, and `confidence`. Detectors emit spans only; they never format
placeholders. The resolver:

1. Absorbs full containment between a contextual `PERSON` span and a spaCy span
   so the union is not split between labels.
2. Sorts by priority, detector order, span length, and position.
3. Drops any candidate that partially overlaps an already chosen span.
4. Returns chosen spans sorted by offset.

## Policy layer

`MaskingPolicy.decide(label, text)` returns `Action.MASK` or `Action.KEEP`.
Policies decide *whether* a detected span is protected; they do not decide how
it is rendered. `mask_text()`/`mask_document()` use `DefaultPolicy` when no
policy is supplied. `index_records()`, `build_rag()`, and post-retrieval
`rag_answer()` resolve `load_policy("medical")`.

Pseudonymisation is a transformation, not a policy action. A future
`PSEUDONYM` action would duplicate the transform choice; the Phase 3 design
keeps policy at two values.

## Transformation layer

Both transforms consume the same policy-selected spans, so detector effects can
be ablated independently of rendering.

| Transform | Output | Identity behaviour |
|---|---|---|
| `redaction` | `[NAME_MASKED]`, `[EMAIL_MASKED]`, ... | None |
| `pseudonymisation` | `[PERSON_1]`, `[EMAIL_1]`, ... | Document-scoped, first-appearance order, repeated normalised values reuse a token |

Pseudonymisation keeps no key and no cross-document state. It is not the
identity-consistent pseudonymisation reserved for Paper 2.

`MaskResult` exposes the transformed text, an ordered tuple of `Replacement`
objects (`start`, `end`, `label`, `original`, `placeholder`), and per-category
counts. Rendering is one offset-safe pass; adjacent spans are supported,
overlapping spans raise `ValueError`, and out-of-bounds spans raise
`ValueError`.

## Failure modes

| Condition | Behaviour |
|---|---|
| spaCy model missing | `DetectorInitializationError` with install command |
| spaCy runtime failure | `DetectorRuntimeError` by default |
| `SpaCyDetector(on_error="warn")` | Logs once and continues with no NER spans |
| Unknown `mask_mode` | `ValueError` listing valid modes |
| Unknown `transform` | `ValueError` listing valid transforms |
| Overlapping final spans | `ValueError` from `build_result()` |
| Empty document / no chunks | `ValueError("No usable text chunks...")` |

There is no silent `except Exception: return []` path in the detector stack.

## Benchmark parity

`benchmarks/_common.py` now delegates to the library:

- `build_index_with_record_map(records, mask_mode=...)` calls
  `secure_rag.pipeline.index_records()`.
- `benchmark_answer(query, index, chunks, config_id)` calls
  `rag_answer(..., mask_mode=config["mask_mode"])`.
- `EVALUATION_CONFIGS` carries `mask_mode` and `index_mode`; there are no
  `get_idx`/`answer` lambdas.
- `tests/test_benchmark_pipeline_parity.py` asserts that the benchmark and the
  library produce the same chunks and record map.

The six retrieval runners still build their own indices. That is the tracked
P3-08b follow-up; their historical reports predate the contextual detector.

## Ablation matrix

`benchmarks/phase3_ablation.py` writes `reports/phase3/ablations.{json,md}`.
On the 120-record corpus (960 present PII values, medical policy):

| Profile | Transform | Residual-leak records | Masking recall | Replacements |
|---|---|---|---|---|
| `regex` | redaction / pseudonymisation | 120 | 87.5% | 608 |
| `ner` | redaction / pseudonymisation | 120 | 50.3% | 555 |
| `hybrid` | redaction / pseudonymisation | 0 | 100% | 1032 |
| `medical` | redaction / pseudonymisation | 0 | 100% | 1032 |

This probe measures masking only. It does not measure retrieval utility or
answer leakage.

## Golden regression

`tests/golden/masked_corpus_pre_phase3.json` is the pre-refactor snapshot.
`tests/golden/masked_corpus_phase3.json` is the reviewed post-refactor output.
`tests/test_golden_masking.py` pins the exact output for all 120 records and
fails if any record outside the documented 88-record allowlist changes.

The 88-record diff has three classes:

1. Five raw-name leak fixes (`MED046`, `MED052`, `MED096`, `MED110`, `MED120`).
2. Field labels (`Aadhaar`, `PAN`, `DOB`, `MRN`) are no longer re-masked as
   `[ORG_MASKED]`, because detection now runs once on the original text.
3. Person-name spans spaCy had labelled `ORG`/`GPE` are now `[NAME_MASKED]`
   (same span, corrected category).

Queries are never masked, so no query snapshot exists; the query file hash is
stored in the snapshot metadata.

## Non-goals

- Query-side detection, rewriting, or identity-consistent pseudonymisation
  (Paper 2 / Phases 5–6).
- Log, trace, exception, or provider-payload redaction.
- Differential privacy or regulatory-compliance guarantees.
- Cross-document identity mapping or a pseudonym key store.
