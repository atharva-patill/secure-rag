# Phase 3 — Core decoupling and residual NER fix

**Branch:** `phase3/core-decoupling-and-ner-fix`
**Package version:** `0.2.0a4`
**Date:** 2026-12-08

## Summary

Phase 3 separates detection, policy, and masking transformations; restores an
explicit typed `mask_mode` surface; makes detector failures observable; and
fixes the five residual raw-name leaks with a general contextual name detector.
The privacy benchmark now calls the library pipeline instead of rebuilding it.

Contribution wording remains **pre-embedding, document-side protection**. The
query is never masked, and no end-to-end, differential-privacy, or regulatory
guarantee is claimed.

## Commit sequence

| Commit | Scope |
|---|---|
| `26d6388` | Phase 3 design, plan, pre-fix golden snapshot |
| `a024b78` | Detector package split and compatibility facade |
| `c4e3e3d` | Fail-closed spaCy detector |
| `3791026` | Contextual name detector and containment resolver |
| `e2fceba` | `Action` enum and `MaskingPolicy.decide()` |
| `3b74101` | Masking package, single-pass detect→filter→transform |
| `c5d7960` | `pipeline.index_records`, typed modes, benchmark delegation |
| `19d5dcf` | Golden snapshots and ablation probe |
| `784a064` | Hygiene, CLI flags, version bump, docs sync |
| `Task 10` | Final verification and run-log evidence |

## Verification evidence

### Tests

| Command | Result | When |
|---|---|---|
| `python3 -m pytest tests/ -m "not slow" -q` | **337 passed, 10 deselected** | Task 10 |
| `python3 -m pytest tests/ -q` | **346 passed, 1 skipped** | Task 10 |
| `python3 -m ruff check secure_rag tests benchmarks` | **All checks passed** (`E9`,`F`) | Task 10 |
| `python3 -m mypy secure_rag` | **15 errors**, gate deferred | Task 10 |
| `pip3 check` | **No broken requirements found** | Task 10 |
| `python3 -m build` | **wheel + sdist built** (`0.2.0a4`) | Task 10 |
| `unzip -l dist/*.whl \| grep -E "tests/\|benchmarks/"` | **no matches** | Task 10 |

`mypy` errors are mostly missing third-party stubs (`yaml`, `faiss`) and
implicit `Optional` in legacy policy code. There is no type gate yet; the count
is recorded so Phase 4 can decide whether to fix or configure it.

### Golden masking regression

- Pre snapshot: `tests/golden/masked_corpus_pre_phase3.json` (120 records).
- Post snapshot: `tests/golden/masked_corpus_phase3.json` (120 records).
- `tests/test_golden_masking.py` pins the exact output and asserts that only the
  documented 88-record allowlist differs.
- Diff classes:
  1. Five leak fixes: `MED046`, `MED052`, `MED096`, `MED110`, `MED120`.
  2. Field labels (`Aadhaar`, `PAN`, `DOB`, `MRN`) no longer re-masked as
     `[ORG_MASKED]` after the move to one detection pass.
  3. Person names spaCy labelled `ORG`/`GPE` corrected to `[NAME_MASKED]`
     (same span).
- No present PII value from any record's `pii` dictionary is visible in the post
  snapshot.
- Queries are never masked, so no query-text snapshot exists; the query file
  SHA-256 is stored in the snapshot metadata.

### Residual-PII probe

Full corpus, production medical profile, masking only:

```
records with residual PII: 0
```

`tests/test_residual_name_leakage.py` and `tests/test_contextual_names.py`
cover the five former failures plus general cue/blocklist behaviour.

### Detector/transform ablation

Artifact: `reports/phase3/ablations.json` and `reports/phase3/ablations.md`.

| Profile | Transform | Residual-leak records | Masking recall | Replacements | Seconds |
|---|---|---|---|---|---|
| `regex` | redaction | 120 | 87.5% (840/960) | 608 | 0.03 |
| `regex` | pseudonymisation | 120 | 87.5% (840/960) | 608 | 0.03 |
| `ner` | redaction | 120 | 50.3% (483/960) | 555 | 1.88 |
| `ner` | pseudonymisation | 120 | 50.3% (483/960) | 555 | 1.18 |
| `hybrid` | redaction | 0 | 100% (960/960) | 1032 | 1.20 |
| `hybrid` | pseudonymisation | 0 | 100% (960/960) | 1032 | 1.22 |
| `medical` | redaction | 0 | 100% (960/960) | 1032 | 1.27 |
| `medical` | pseudonymisation | 0 | 100% (960/960) | 1032 | 1.22 |

The probe isolates detection and transformation. It does not measure retrieval
utility or answer leakage.

## Before / after

| Measurement | Phase 1 (pre-refactor) | Phase 3 |
|---|---|---|
| Full-corpus records with residual present PII | 5/120 (4.2%) | **0/120** |
| Full-corpus masking recall | name 115/120; other fields 120/120 | **960/960 (100%)** |
| Test-split document leakage, pre | 0% | **0%** |
| Test-split retrieval leakage @5, pre | 0% | **0%** |
| NER failure behaviour | silent `[]` | `DetectorInitializationError` / `DetectorRuntimeError` |
| Detection/transformation coupling | regex then NER on mutated text | one detection pass + one transform pass |
| Benchmark index path | re-implemented in `_common.py` | `pipeline.index_records()` |
| Answer-time masking | benchmark-only composition | typed `mask_mode="post_retrieval"` |
| Placeholder strategy | redaction only | redaction or document-scoped pseudonymisation |
| Version | `0.2.0a3` | `0.2.0a4` |

Phase 1 privacy and utility numbers are not directly comparable to Phase 3:
single-pass detection changed placeholder text for 88 records (mostly removing
spurious `[ORG_MASKED]` field labels). Phase 4 must re-measure the full
120-record retrieval utility before citing it.

### Privacy evaluation

Run: `HF_API_KEY=dummy-for-test python3 benchmarks/privacy_eval.py`
(log: `reports/phase3/privacy_eval_dummy.log`). PHI-in-answer was skipped by
design because the dummy key is not a live model credential.

| Configuration | Document leakage | Retrieval leakage @5 | Hit@5 | nDCG@5 |
|---|---|---|---|---|
| Baseline A (`raw`) | 100.0% | 100.0% | 100.0% | 0.959 |
| Baseline B (`post_retrieval`) | 100.0% | 100.0% | 100.0% | 0.959 |
| Secure RAG (`pre_embedding`) | **0.0%** | **0.0%** | 99.0% | 0.968 |

- Detector character-span metrics: precision **80.3%**, recall **100.0%**,
  FPR **6.6%**.
- Masking recall (present PII only): **124/124 (100%)** on the test split;
  **960/960 (100%)** on the full corpus.
- Utility is measured on the 20-record test split and is saturated at `@5`;
  these numbers are not comparable to the full 120-record, 605-query retrieval
  benchmark in `README.md`. Re-measure in Phase 4.

## Readiness for Phase 4

- The three baseline configurations run through one library path, so detector
  and transformation ablations are comparable by construction.
- Detection, policy, and transformation can be varied independently.
- The noisy NER failure mode is gone; a missing model fails with an actionable
  message.
- The golden snapshot catches unintended masking drift.
- Remaining Phase 4 prerequisites:
  - Re-run `privacy_eval.py` and record the post-refactor utility table.
  - Migrate the six retrieval runners to `index_records()` (P3-08b).
  - Decide whether to fix the 15 `mypy` errors or add a scoped config.
  - Keep query-side privacy, log redaction, and Paper 2 pseudonymisation out of
    Paper 1.
