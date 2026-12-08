# AGENTS.md

## Commands

- Run tests: `python3 -m pytest tests/`
- Skip spaCy-dependent tests: `python3 -m pytest tests/ -m "not slow"`
- Run one test: `python3 -m pytest tests/test_masker.py::TestNERMasking::test_person_name_masked`
- Run privacy evaluation: `python3 benchmarks/privacy_eval.py`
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
  - `build_rag(file_path, policy=None, detector_profile="medical")`
  - `rag_answer(query, vector_store, chunks, routed=False, k=None)` (generator
    of `str`)
- `build_rag` always masks document text before chunking/embedding. There is
  no `use_masking` parameter.
- `rag_answer` has no `mask_mode` parameter. `post`-retrieval masking exists
  only inside the benchmark harness.

## Benchmark Evaluation Configurations

These are configurations implemented in `benchmarks/_common.py` and consumed
by `benchmarks/privacy_eval.py`. They are **not** runtime flags:

- `raw` (`baseline_a`): build the index from raw text; generate without masking.
- `post` (`baseline_b`): build the same raw index; mask retrieved context
  immediately before generation.
- `pre` (`secure_rag`): build the index from masked text; generate without
  answer-time masking.

Critical rules verified in code:

- Never mask the query in any configuration.
- `pre` masking happens only inside the index build path before chunking/embedding.
- `post` masks only the retrieved context before generation.
- `raw` and `post` share the same raw index. Do not create a separate
  post-masked index.

## Claims and Scope

- Describe the contribution as **pre-embedding, document-side protection**.
- Do not claim end-to-end privacy, query-side privacy, log/trace redaction,
  differential privacy, or HIPAA/DPDP/GDPR compliance.
- Do not claim "zero leakage". The bundled synthetic corpus has five records
  (`MED046`, `MED052`, `MED096`, `MED110`, `MED120`) whose names are not tagged
  by `en_core_web_sm`; resolving them is Phase 3 work.
- Every performance or privacy number must trace to a run artifact under
  `reports/` or the progress tracker ledger.

## Evaluation Expectations

- `benchmarks/privacy_eval.py` compares exactly three configurations: `raw`,
  `post`, `pre`.
- It builds exactly two indices: raw and pre-masked.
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
- If changing masking or pipeline behavior, run both:
  - `python3 -m pytest tests/`
  - `python3 benchmarks/privacy_eval.py`
- Local `python3 -m build` should produce a wheel and sdist with no `tests/`
  or `benchmarks/` members; CI enforces this.
