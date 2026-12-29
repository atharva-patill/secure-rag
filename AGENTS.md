# AGENTS.md

## Commands

- Run tests: `python3 -m pytest tests/`
- Skip spaCy-dependent tests: `python3 -m pytest tests/ -m "not slow"`
- Run one test: `python3 -m pytest tests/test_masker.py::TestNERMasking::test_person_name_masked`
- Run privacy evaluation: `python3 benchmarks/privacy_eval.py`
- Run detector/transform ablation: `python3 benchmarks/phase3_ablation.py`
- Lint: `python3 -m ruff check secure_rag tests benchmarks`
- Regenerate canonical MRN dataset: `python3 data/generate_dataset.py`
- Regenerate legacy privacy benchmark dataset (compatibility): `python3 benchmarks/generate_dataset.py`
- Build package: `python3 -m build`
- Verify packaging hygiene: `unzip -l dist/*.whl` (must not list `tests/` or `benchmarks/`)

## Setup Gotchas

- Python **3.10+** is required (`pyproject.toml`); `secure_rag/rag_pipeline.py`
  uses `int | None` at runtime.
- Local NER tests require the spaCy model `en_core_web_sm`. Install it with `pip3 install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl --break-system-packages` if `python3 -m spacy download ...` fails.
- `HF_API_KEY` is required for LLM-backed answer generation when
  `LLM_PROVIDER=hf`, and for the `PHI in Answers` part of
  `benchmarks/privacy_eval.py`.
- `HF_TOKEN` may be needed for embedding model download in `secure_rag/embedding.py`.
- Dev extras are defined in `pyproject.toml`: install with `pip3 install -e ".[dev]" --break-system-packages` if needed.

## Package Boundaries

- `secure_rag/` is the library/package shipped by `pyproject.toml`.
- `benchmarks/` is intentionally separate from `secure_rag/` so evaluation
  code and synthetic datasets do not bloat the package. Wheels and sdists
  exclude `tests/` and `benchmarks/`.
- Main library entrypoints are in `secure_rag/rag_pipeline.py`:
  - `build_rag(file_path, policy=None, detector_profile="medical", *,
    mask_mode="pre_embedding", transform="redaction")`
  - `rag_answer(query, vector_store, chunks, routed=False, k=None, *,
    mask_mode="pre_embedding", policy=None, detector_profile="medical",
    transform="redaction")` (generator of `str`)
- `build_rag` masks document text before chunking/embedding when
  `mask_mode="pre_embedding"` (the default). `raw` and `post_retrieval` build
  the same raw index. There is no `use_masking` parameter.
- `rag_answer` masks each retrieved chunk before generation when
  `mask_mode="post_retrieval"`. The query is never masked in any mode.

## Detection, Policy, and Masking Layers

- `secure_rag/detectors/` splits regex rules, domain terms, spaCy NER,
  contextual name detection, overlap resolution, and the profile registry.
  Profiles: `regex`, `ner`, `hybrid`, `medical` (production default), `domain`.
- `secure_rag/policies/` owns the `Action` enum (`MASK`/`KEEP`) and the policy
  decision. `mask_text()`/`mask_document()` use `DefaultPolicy` when no policy
  is supplied; `index_records()`, `build_rag()`, and post-retrieval
  `rag_answer()` resolve `load_policy("medical")`.
- `secure_rag/masking/` owns the transformation layer. Detection runs once on
  the original text, policy filters the spans, then one transform pass emits
  either redaction placeholders (`[NAME_MASKED]`) or document-scoped
  sequential pseudonyms (`[PERSON_1]`). There is no cross-document key.
- `SpaCyDetector` is fail-closed by default: a missing model raises
  `DetectorInitializationError`; a runtime failure raises
  `DetectorRuntimeError`. `on_error="warn"` is an explicit opt-in that logs and
  continues without NER spans. Never restore a silent `except: return []`.

## Benchmark Evaluation Configurations

These are configurations implemented in `benchmarks/_common.py` and consumed
by `benchmarks/privacy_eval.py`. They map to the library's explicit
`mask_mode` values:

- `raw` (`baseline_a`, `mask_mode="raw"`): build the index from raw text;
  generate without masking.
- `post_retrieval` (`baseline_b`, `mask_mode="post_retrieval"`): build the same
  raw index; mask retrieved chunks immediately before generation.
- `pre_embedding` (`secure_rag`, `mask_mode="pre_embedding"`): build the index
  from masked text; generate without answer-time masking.

Critical rules verified in code:

- Never mask the query in any configuration.
- `pre_embedding` masking happens only inside the index build path before
  chunking/embedding.
- `post_retrieval` masks only the retrieved context before generation.
- `raw` and `post_retrieval` share the same raw index. Do not create a separate
  post-masked index.

## Claims and Scope

- Describe the contribution as **pre-embedding, document-side protection**.
- Do not claim end-to-end privacy, query-side privacy, log/trace redaction,
  differential privacy, or HIPAA/DPDP/GDPR compliance.
- Do not claim "zero leakage". `benchmarks/dataset.jsonl` has 120 records and
  960 non-empty `pii` field entries, of which 728 values actually appear in the
  raw text (232 are absent fields). The production `medical` profile removes
  all 728/728 present PII values in the present-only masking evaluation
  (`reports/jisa_v2/iter1_presidio_comparison.md`; the phase-3 ablation probe
  in `reports/phase3/ablations.json` reports 960 field entries because it
  counts absent fields as masked), including the five former NER failures
  (`MED046`, `MED052`, `MED096`, `MED110`, `MED120`). This is a corpus-specific
  measurement, not a guarantee.
- Every performance or privacy number must trace to a run artifact under
  `reports/` or the progress tracker ledger.

## Evaluation Expectations

- `benchmarks/privacy_eval.py` compares exactly three configurations: `raw`,
  `post_retrieval`, `pre_embedding`.
- It builds exactly two indices: raw (shared by `raw` and `post_retrieval`) and
  pre-masked.
- Current reported metrics are:
  - Document Leakage (per record, present values only)
  - Retrieval Leakage (`k=5`, all queries)
  - Masking Recall (present values only)
  - Detector precision / recall / FPR (overall and per label)
  - Retrieval utility (Recall / Precision / MRR / nDCG)
  - PHI in Answers (LLM; requires `HF_API_KEY`)
- Leakage checks use normalization and regex-based loose matching; do not
  revert to naive substring checks.
- Known caveats to keep in reports: `@1` lexical saturation on MED utility
  queries, approximate per-label detector attribution, and policy-driven
  over-masking counted in FPR. See `README.md` and `benchmarks/README.md`.

## Testing Notes

- `tests/test_masker.py` slow tests depend on spaCy NER.
- CI installs the spaCy model before running `pytest`; local runs may fail if the model is missing.
- If changing masking or pipeline behavior, run all of:
  - `python3 -m pytest tests/`
  - `python3 benchmarks/privacy_eval.py`
  - `python3 benchmarks/phase3_ablation.py`
  - `python3 -m ruff check secure_rag tests benchmarks`
- `tests/test_golden_masking.py` pins the exact post-Phase-3 masking output for
  all 120 records. Intentional changes require regenerating
  `tests/golden/masked_corpus_phase3.json` and updating the 88-record allowlist
  with a reviewed reason.
- `mypy secure_rag` currently reports 15 errors (mostly missing third-party
  stubs and implicit `Optional`); it is **not** a CI gate yet.
- Local `python3 -m build` should produce a wheel and sdist with no `tests/`
  or `benchmarks/` members; CI enforces this.
