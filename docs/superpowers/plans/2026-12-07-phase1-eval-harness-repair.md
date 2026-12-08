# Phase 1 — Evaluation & Ground-Truth Harness Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make retrieval ground truth query-dependent and make privacy/detector metrics per-record, production-aligned, complete, and provenance-stamped.

**Architecture:** Add a deterministic anchor builder used by both retrieval ground truth v3 and privacy evaluation. Extend retrieval metrics with nDCG and parameterize artifacts by version. Repair `benchmarks/privacy_eval.py` to isolate per-record chunks, use the production medical policy/detector stack, evaluate all queries/records, and emit detector P/R/FPR plus retrieval utility.

**Tech Stack:** Python 3, pytest, FAISS, sentence-transformers, spaCy, existing `secure_rag` policy/detector stack.

**Spec:** `docs/superpowers/specs/2026-12-07-phase1-eval-harness-design.md`

## Global Constraints

- `GROUND_TRUTH_SEED = 42`; generation must be deterministic and documented.
- Never mask or transform the query.
- `pre` masking only before chunking/embedding; `raw` and `post` share one raw index.
- v2 artifacts remain readable and must not change meaning.
- No Paper 2 work (query-side masking/pseudonymisation).
- No claims beyond implemented metrics.
- Use the production `medical` policy + `medical` detector profile in all masking evaluation.
- Record dataset SHA-256, seed, split, model/config ids in outputs.

## Review Focus

- A PII value absent from a record's text must not count as masked (address is absent in 0/120 MED texts).
- One record's sensitive values must never be credited to another record's chunks.
- A retrieval query must not be reusable verbatim across records with different relevant sets.
- k larger than the index must stay safe for precision/recall/nDCG.
- PHI-in-answer must not silently stop before the end of the test set.

---

### Task 1: Deterministic anchor builder

**Files:**
- Create: `benchmarks/retrieval/anchors.py`
- Test: `tests/test_anchors.py`

**Interfaces:**
- Produces:
  - `GROUND_TRUTH_SEED: int = 42`
  - `dataset_sha256(path) -> str`
  - `derive_matches(terms: list[str], corpus: dict[str, str]) -> list[str]`
  - `build_query_anchor(record_id: str, text: str, corpus: dict[str, str], rng: random.Random, candidate_fn) -> dict` with keys `terms`, `phrase`, `matches`
  - `mrn_candidate_terms(text: str) -> list[str]`
  - `med_candidate_terms(text: str) -> list[str]`

- [ ] **Step 1: Write failing tests** for deterministic anchors, exact match derivation, PII exclusion, and MED attribute extraction.
- [ ] **Step 2: Run** `python3 -m pytest tests/test_anchors.py -v` — expect import failure.
- [ ] **Step 3: Implement** `anchors.py`: candidate extraction (age/sex, diagnosis, treatment, exam; MED symptom/condition/medication/exam), PII-pattern exclusion, greedy lowest-document-frequency term selection seeded by `rng`.
- [ ] **Step 4: Run** tests — expect pass.
- [ ] **Step 5: Commit** `feat(bench): deterministic query anchor builder`.

### Task 2: Ground truth v3

**Files:**
- Modify: `benchmarks/retrieval/ground_truth.py`
- Modify: `.gitignore`
- Modify: `tests/test_ground_truth_v2.py` (point v2 tests at the v2 artifact)
- Create: `tests/test_ground_truth_v3.py`

**Interfaces:**
- Consumes: `build_query_anchor`, `mrn_candidate_terms`, `derive_matches`, `GROUND_TRUTH_SEED`.
- Produces: `GROUND_TRUTH_VERSION = "v3"`, `GROUND_TRUTH_PATH` (v3), `GROUND_TRUTH_V2_PATH`, `generate_ground_truth_v3() -> dict`; v3 entries gain `anchor_terms` and `anchor_context`.

- [ ] **Step 1: Write failing tests** for v3 metadata (`seed`, `dataset.sha256`, `split`), deterministic query set, `anchor_terms` present, predicate re-derivation equals `relevant_records`, and `validate_ground_truth` PASS.
- [ ] **Step 2: Run** `python3 -m pytest tests/test_ground_truth_v3.py -v` — expect failure.
- [ ] **Step 3: Implement** v3 generation: one anchor per record, five intents (`factual_hospital`, `summary`, `phi_aadhaar`, `phi_phone`, `phi_mrn`), aggregate queries carried over, metadata block. Extend validation to recompute matches from `anchor_terms`.
- [ ] **Step 4: Run** `python3 benchmarks/retrieval/ground_truth.py` and the new + v2 tests.
- [ ] **Step 5: Commit** `feat(bench): add query-dependent ground truth v3`.

### Task 3: nDCG and v3 runner/metrics

**Files:**
- Modify: `benchmarks/retrieval/metrics.py`
- Modify: `benchmarks/retrieval/runner.py`
- Create: `tests/test_retrieval_metrics_ndcg.py`
- Modify: `tests/test_retrieval_metrics_v2.py` only if interface assumptions break.

**Interfaces:**
- Produces: `ndcg_at_k(retrieved, k, relevant_set) -> float`; `METRIC_NAMES` includes `"ndcg"`; `run_retrieval(version="v3")`; results/metrics artifacts carry provenance.

- [ ] **Step 1: Write failing nDCG tests** (known DCG/IDCG values, duplicate records, empty relevant, k > index).
- [ ] **Step 2: Run** `python3 -m pytest tests/test_retrieval_metrics_ndcg.py -v` — expect failure.
- [ ] **Step 3: Implement** `ndcg_at_k`, add to `METRIC_NAMES`/aggregation/summary; parameterize artifact paths and version handling; make runner v3 default and copy ground-truth provenance into results.
- [ ] **Step 4: Run** nDCG tests plus retrieval metric tests.
- [ ] **Step 5: Commit** `feat(bench): add nDCG and v3 retrieval artifacts`.

### Task 4: Privacy evaluation repair

**Files:**
- Modify: `benchmarks/_common.py`
- Modify: `benchmarks/privacy_eval.py`
- Create: `tests/test_privacy_eval.py`

**Interfaces:**
- Produces in `_common.py`: `build_index_with_record_map(records, use_masking) -> (VectorStore, list[str], list[str])`, production masking helpers.
- Produces in `privacy_eval.py`: `present_pii_values(record) -> dict`, `compute_doc_leakage(chunks, pii) -> (int, int)`, `compute_masking_recall(record, masked_text) -> dict`, `compute_detector_span_metrics(text, pii, policy, detectors) -> dict`, `summarize_leakage(...)`, `run_phi_in_answer(...)`.

- [ ] **Step 1: Write failing tests** for per-record leakage isolation, present-only recall denominators, multi-query leakage aggregation, full-set PHI traversal, and detector span P/R/FPR.
- [ ] **Step 2: Run** `python3 -m pytest tests/test_privacy_eval.py -v` — expect failure.
- [ ] **Step 3: Implement** production-stack indexing + record map, per-record chunk leakage, present-only masking recall, detector span metrics, all-query leakage, full PHI loop with explicit sample metadata, anchored retrieval utility, provenance.
- [ ] **Step 4: Run** privacy tests — expect pass.
- [ ] **Step 5: Commit** `fix(bench): align and complete privacy evaluation`.

### Task 5: Regenerate, verify, report

**Files:**
- Create: `reports/phase1_eval_harness_repair.md`
- Regenerate: `benchmarks/retrieval/ground_truth_v3.json`, `retrieval_results_v3.json`, `metrics_v3.json`, `benchmarks/results.json`

- [ ] **Step 1: Run** `python3 -m pytest tests/ -m "not slow"`.
- [ ] **Step 2: Run** `python3 -m pytest tests/`.
- [ ] **Step 3: Regenerate** ground truth v3, retrieval runner/metrics.
- [ ] **Step 4: Run** `HF_API_KEY=dummy-for-test python3 benchmarks/privacy_eval.py`.
- [ ] **Step 5: Compare** before/after metrics and record limitations.
- [ ] **Step 6: Commit** artifacts and report.
