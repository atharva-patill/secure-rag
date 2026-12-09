# Secure RAG — Progress Tracker

**Living execution tracker for the two-paper programme.**
Update after every commit, phase gate, and benchmark run. Do not duplicate design rationale here — link to `SECURE_RAG_RESEARCH_AND_REFACTOR_ROADMAP.md` and the reports under `reports/`.

| Legend | Meaning |
|---|---|
| `[ ]` | Not started |
| `[~]` | In progress / partially satisfied |
| `[x]` | Done and verified (evidence linked) |
| **P1** | Paper 1 — JISA |
| **P2** | Paper 2 — JCoS |
| **INFRA** | Shared baseline; frozen during P1 experiments |

**Update protocol**

1. A task may only move to `[x]` when its listed verification command has been run and its output pasted/linked in the task row or the run log.
2. Every benchmark run gets a row in §4 and a `run_manifest.json`; no number enters a manuscript without a run ID.
3. Status changes to §2 require a one-line note in §6 (Decision log).
4. Phase gates are hard: **no Phase 4 experiments until Phase 1 and Phase 3 gates pass.**

---

## 1. Project Metadata & Current Baseline Snapshot

### 1.1 Identity

| Field | Value |
|---|---|
| Repository (canonical) | `atharva-patill/secure-rag` |
| Actual git remote | `https://github.com/AtharvaPatil2005/RAG.git` *(drift — see H-08)* |
| Branch | `exp/jisa-threat-model-evaluation` (cut from updated `master` at `4051cf5`) |
| HEAD at audit | `902f06b6f5ab40d28f5f01b66c6bcc01f986a8e4` (2026-09-26) |
| Paper 1 implementation + artifact commit | `a0da66d` (`exp: freeze JISA threat model evaluation`) |
| Active package version | `0.2.0a4` (`pyproject.toml:7`) — README and `secure_rag.__version__` match, guarded by `tests/test_packaging_metadata.py` |
| Last audit date | **2026-12-09** (Paper 1 evaluation run) |
| Audit report | Authored at `/Users/atharvapatil/.opencode/plan/SECURE_RAG_RESEARCH_AND_REFACTOR_ROADMAP.md` — **not yet in repo root** |
| Tracked files | 133 (before Phase 3 additions) |
| Test baseline | Phase 3 Task 10: full suite **346 passed / 1 skipped**; non-slow **337 passed / 10 deselected** on Python 3.14; build `0.2.0a4` clean; CI matrix 3.10 / 3.11 / 3.12 |

### 1.2 Research focus

| Paper | Venue | Scope | Status |
|---|---|---|---|
| **Paper 1** | Journal of Information Security and Applications (JISA) | Pre-embedding document-side sensitive-entity protection; threat-model leakage resistance; privacy–utility trade-off | **In progress** |
| **Paper 2** | Journal of Computer Security (JCoS) | Query-side privacy; identity-consistent pseudonymisation; scoped linkability | **Frozen / deferred** |

### 1.3 Target milestone

| Milestone | Date | Notes |
|---|---|---|
| Phase 4 exit (submission-ready package) | **2027-01-24** | Manuscript + artifact + all tables regenerable |
| **Paper 1 submission → JISA** | **2027-01-27** | January 2027 window; internal freeze 24 Jan |
| Paper 2 kick-off (earliest) | 2027-02-15 | Only after P1 is submitted and tagged |

> **Schedule risk.** Today is 2026-12-07; the January window is ~7 weeks. Phases 1 and 3 are the critical path. If either slips >3 working days, cut the ablation matrix to `{raw, post, pre} × {regex-only, full}` and defer adversarial inversion/membership experiments to the revision. Record the cut in §6.

### 1.4 Baseline blockers to resolve

| # | Blocker | Evidence | Blocks | Owner phase |
|---|---|---|---|---|
| B1 | **Ill-posed retrieval benchmark.** 600/605 queries are 5 templates; identical query text maps to 120 different gold records. HitRate ≈ chance (0.0849 @k=10 vs 0.0833). | `benchmarks/retrieval/ground_truth.py:183-205`; `reports/retrieval/dense/depth_report.md` | P1 utility claims | Phase 1 |
| B2 | **Privacy benchmark flaws.** Full-index leakage inside per-record loop; `DefaultPolicy` instead of `medical`; only `queries[0]` used; PHI-in-answer capped at 20 records; recall credits absent PII (232/960). | `benchmarks/privacy_eval.py:145-153,169,204,255`; `benchmarks/_common.py:75-89` | P1 privacy claims | Phase 1 |
| B3 | **Residual name leakage.** 5/120 records retained raw names: `MED046`, `MED052`, `MED096`, `MED110`, `MED120`; `en_core_web_sm` never tags them `PERSON` and NER exceptions were swallowed. | probe; Phase 3 `tests/test_residual_name_leakage.py` | "zero leakage" claim | **Resolved in Phase 3** — contextual detector, fail-closed NER, 0/120 present-PII records |
| B4 | **Packaging / CI hygiene.** Version drift `0.2.0a3` vs `0.2.0a1`; stale URL casing; `>=3.9` vs `int \| None`; wheel ships `tests`/`benchmarks`; Docker mount check cannot fail. | `pyproject.toml:7,10,55,60-61`; `README.md:6`; `.github/workflows/docker-ci.yml:43` | Reproducibility / reviewer trust | **Resolved in Phase 2** — see P2-01…P2-09 (`[x]`) |

### 1.5 Snapshot metrics (pre-fix — do not cite in manuscript)

| Measurement | Value | Source |
|---|---|---|
| Canonical records / queries | 120 / 605 | `data/sample_patient_data.txt`; `benchmarks/retrieval/ground_truth_v2.json` |
| Distinct query texts (single-record) | 5 | probe |
| Single-record HitRate @10 / @50 | 0.0849 / 0.4176 (chance: 0.0833 / 0.4167) | `reports/retrieval/dense/depth_report.md` |
| Masking recall, full corpus | name 115/120 (0.958); other fields 120/120 | probe |
| Masking recall, 20-record test split | 160/160 (1.000) — optimistic split | probe |
| Record-level leakage, full corpus | 5/120 = 4.2% | probe |
| Doc leakage (test split, as implemented) | raw 124/160 = 77.5%; pre 0/160 | probe |
| Detector precision / FPR | **not measured anywhere** | gap |
| nDCG | **not implemented** | `benchmarks/retrieval/metrics.py:14` |
| PHI-in-answer | not run (requires `HF_API_KEY`) | `benchmarks/privacy_eval.py:237-238` |

> **Superseded 2026-12-07.** This table is retained as pre-fix history only. Phase 1 replaced these measurements; cite `reports/phase1_eval_harness_repair.md` (§5) and the run ledger instead.

---

## 2. Master Phase Gate Checklist

| Phase | Focus Area | Paper Scope | Status | Exit Gate / Acceptance Criteria | Target Date |
|---|---|---|---|---|---|
| **0** | Read-only baseline audit | INFRA | `[~]` | Audit complete; `SECURE_RAG_RESEARCH_AND_REFACTOR_ROADMAP.md` committed at repo root; `v0.2.0-legacy` tag; datasets + splits + ground truth tracked with `SHA256SUMS`; lockfile + model revisions recorded; `BASELINE.md` written | 2026-12-09 |
| **1** | Evaluation & ground-truth harness repair | P1 | `[x]` | No query text has >1 gold set; `benchmarks/validate.py` fails on old GT and passes on new; privacy harness calls the runtime (no re-implemented index); every metric has a hand-computed test; leakage is per-record; no 20-record cap; benchmark smoke test in CI. **2026-12-07:** scoped Phase 1 deliverables verified in `reports/phase1_eval_harness_repair.md`; the standalone validator/manifest/CI smoke, legacy runner, and runtime-parity item are carried into Phase 3 — see §6. | 2026-12-20 |
| **2** | Repo hygiene, packaging, CI, privacy-claim corrections | INFRA | `[~]` | Clean-venv install of built wheel succeeds; wheel excludes `tests`/`benchmarks`; Python requirement matches syntax and CI matrix; Docker mount check can fail; README/SECURITY/AGENTS claims match code; lint + type + audit + secret scan in CI. **2026-12-07:** P2-01–06/08/09 verified; P2-07/P2-10/P2-11 deferred, P2-12 partial — see §6. | 2026-12-27 |
| **3** | Core architecture decoupling (`detectors/`, `masking/`, `policies/`, `pipeline/`) + residual NER fix | P1 | `[x]` | Same masker object in production and benchmark; NER failures raise/record (never silent `[]`); residual raw PII **0/120**; golden-output diffs reviewed; span-safety tests; CLI exposes policy/k plus mode/transform/profile/log-level; `--seed` deferred. **2026-12-08:** full suite 346 passed / 1 skipped; build clean; privacy eval pre 0% doc/retrieval leakage, 100% masking recall; detector P/R/FPR 80.3/100/6.6. | 2027-01-08 |
| **4** | P1 threat-model experiments, multi-seed ablations, reproducibility bundle | P1 | `[ ]` | `{raw, post, pre} × ablation` matrix complete; ≥3 seeds for stochastic components; bootstrap CIs + paired tests; adversarial leakage experiments run; failure taxonomy; one-command regeneration; artifact DOI; manuscript + JISA checklist | 2027-01-24 |
| **5** | P2 design & implementation (query-side detection, scoped identity mapping, linkability bounds) | P2 | `[ ]` *(deferred)* | Query transform protocol; keyed per-scope pseudonyms with rotation; outbound payload contains no raw identifier in non-raw modes; redacted telemetry; P2 query set with real identifiers | 2027-03-20 |
| **6** | P2 evaluation & public research release | P2 | `[ ]` *(deferred)* | Query egress / linkage / utility-recovery / ablation / attack experiments; P1 vs P2 claims cleanly separated; artifact + manifests; JCoS submission | 2027-05-15 |

**Gate rule:** **Phase 3 cannot start until Phase 1 is `[x]`** (Step-1 rule: no `secure_rag/` refactor before the harness is valid). Phase 4 cannot start until Phase 1 **and** Phase 3 are `[x]`. Phase 5 cannot start until Phase 4 is `[x]` and P1 is submitted. Phase 2 may run in parallel with Phase 1 because it touches packaging/CI/docs only.

---

## 3. Granular Task Backlog (Phases 1–4)

### Phase 1 — Evaluation & ground-truth harness repair

**Goal:** make the measurement valid before touching the system.

| ID | Task | Target files | Change | Verification (must run before `[x]`) | Status |
|---|---|---|---|---|---|
| P1-01 | Rebuild retrieval task / ground truth | `benchmarks/retrieval/anchors.py`, `ground_truth.py`, `ground_truth_v3.json`, `runner.py`, `tests/test_ground_truth_v3.py` | Remove template collision: one query text → one gold set. Choose (a) identifier-bearing queries, (b) template-invariance with all-record relevance, or (c) aggregate-only. Bump to `v3`. | Ambiguity probe returns 0 duplicate-text/different-gold groups; `pytest tests/test_ground_truth_v3.py -q` | `[x]` |
| P1-02 | Add task-validity validator | new `benchmarks/validate.py`; `.github/workflows/python-ci.yml` | Schema + ambiguity + chance-floor + split-integrity checks. Fail non-zero. | `python3 benchmarks/validate.py --task retrieval` fails on v2, passes on v3 | `[~]` |
| P1-03 | Record-scoped document leakage | `benchmarks/privacy_eval.py:46-59,145-159` | Score each record against **its own** chunks only; report per-record prevalence, not index totals. | `pytest tests/test_privacy_eval.py -q` | `[x]` |
| P1-04 | Masking-recall denominator + config parity | `benchmarks/privacy_eval.py:61-74,167-186`; `benchmarks/_common.py:75-89` | Exclude PII values absent from source text; use the runtime's policy/detector config, not `mask_text(text)` defaults. | `pytest tests/test_privacy_eval.py -q`; `grep -n "mask_text(text)" benchmarks/` returns no unconfigured call | `[x]` |
| P1-05 | Retrieval-leakage query protocol | `benchmarks/privacy_eval.py:199-235` | Use all queries per record with a fixed selection rule; precompute query embeddings once per config. | Test asserts N queries evaluated per record; run log notes query count | `[x]` |
| P1-06 | Remove PHI-in-answer cap + failure accounting | `benchmarks/privacy_eval.py:237-300`; `benchmarks/_common.py:32-33` | Evaluate full test split; report failures separately; no silent 30% tolerance. | Test asserts cap removed; manifest records `n_queries`, `n_failed` | `[x]` |
| P1-07 | Post-retrieval baseline parity | `benchmarks/_common.py:120-134` | Baseline B must use the **same** policy/detectors as Pre, differing only in timing. | `pytest tests/test_privacy_eval.py -q` | `[x]` |
| P1-08 | Metric unit tests | `tests/test_privacy_eval.py`, `tests/test_retrieval_metrics_ndcg.py`, `tests/test_ground_truth_v3.py` | Hand-computed fixtures for every metric, incl. absent-value, empty-retrieval, multi-relevant, duplicate-record cases. | `pytest tests/test_privacy_eval.py tests/test_retrieval_metrics_ndcg.py tests/test_ground_truth_v3.py -q` | `[x]` |
| P1-09 | Run manifest + seeds | new `benchmarks/harness/manifest.py`; `_common.py`; `runner.py` | Write `run_manifest.json`: commit, dataset SHA-256, config, seed, model IDs/revisions, query counts. | Running any benchmark writes a schema-valid manifest; `pytest tests/test_manifest.py -q` | `[~]` |
| P1-10 | Benchmark CI smoke | `.github/workflows/python-ci.yml` | Run validator + metric tests (no LLM) on every push/PR. | CI job fails when validator is fed the old GT (temporary negative check) | `[ ]` |
| P1-11 | Legacy runner + delta report | new `benchmarks/legacy/run_v1.py`; `reports/repository/baseline_delta.md` | Reproduce pre-fix numbers from frozen inputs; document old→new deltas. | `python3 benchmarks/legacy/run_v1.py` reproduces §1.5 within tolerance | `[ ]` |

**Phase 1 gate evidence to attach:** validator output, ambiguity probe output, metric test output, one manifest.

**Phase 1 status note (2026-12-07).** Scoped deliverables are complete and documented in `reports/phase1_eval_harness_repair.md`, with the full suite green locally (`283 passed / 1 skipped / 1 xfailed`). The rows above keep their original acceptance text for audit; where the implementation differs, this note is authoritative:

- Canonical ground truth is `benchmarks/retrieval/ground_truth_v3.json`; v2 remains readable for compatibility.
- Validation logic lives in `ground_truth.validate_ground_truth()`; there is no standalone `benchmarks/validate.py`.
- Provenance is embedded in benchmark artifacts; there is no standalone `run_manifest.json` yet (P1-09 carried forward).
- CI runs the test suite but has no dedicated benchmark-smoke job (P1-10 carried forward).
- The legacy v1 runner and delta report are not written (P1-11 carried forward).
- Runtime/benchmark index parity is still split (`benchmarks/_common.py` rebuilds the index); this is P3-08, not a Phase 1 measurement defect.

---

### Phase 2 — Repository hygiene, packaging, CI, claim corrections

**Goal:** a reviewer can install, run, and trust the artifact.

| ID | Task | Target files | Change | Verification | Status |
|---|---|---|---|---|---|
| P2-01 | Single source of version | `pyproject.toml:7`, `README.md:6` | Pick one version (bump to `0.2.0a4` after refactor); README references it or drops the number. | `python3 -c "import tomllib;print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])"` matches README | `[x]` |
| P2-02 | Fix repository identity | `pyproject.toml:55`, `README.md` | Homepage → canonical repo URL; consistent casing; document rename/migration. | `grep -n "Atharvapatil2005" -r . --exclude-dir=venv --exclude-dir=.git` returns nothing | `[x]` |
| P2-03 | Python requirement + matrix | `pyproject.toml:10,24-27`; `python-ci.yml:15` | Either raise to `>=3.10` or add `from __future__ import annotations`; align classifiers and CI matrix. | Clean install + import on each declared version; CI matrix matches metadata | `[~]` |
| P2-04 | Wheel/package exclusions | `pyproject.toml:60-61` | Exclude `tests*`, `benchmarks*`; verify with `find_packages`. | `python -m build` then `unzip -l dist/*.whl` shows no `tests/` or `benchmarks/` | `[x]` |
| P2-05 | Dependency pinning + lockfile | `pyproject.toml:33-44` | Pin direct deps or add a lockfile with hashes; declare `transformers`. | `pip install -r lock` in clean venv; `pip check` clean | `[~]` |
| P2-06 | Make Docker mount check able to fail | `.github/workflows/docker-ci.yml:43` | Replace the non-failing `echo` fallback with an assertion; also run `--help` and one read. | Temporarily remove `data/` → CI job fails | `[x]` |
| P2-07 | Remove duplicate Dockerfile | `Dockerfile` | Keep `Dockerfile.runtime` only; update docs. | `grep -rn "Dockerfile" --exclude-dir=venv` shows one build file | `[x]` |
| P2-08 | Manifest/requirements cleanup | `MANIFEST.in`, `requirement.txt` | Fix `tests`/`test` mismatch or delete; remove unused `fastapi`/`uvicorn`. | `python -m build` sdist contents inspected | `[x]` |
| P2-09 | Correct privacy claims | `README.md:11,13,22,50-54`; `SECURITY.md:7-8`; `AGENTS.md:64-66`; `context.md` | Replace "never enters", "never logged", `mask_mode` API with verified statements + limitations. | Claims table in roadmap §2.4 re-checked; no claim without a test/run ID | `[x]` |
| P2-10 | Remove dead TUI module | `secure_rag/header.py`; `tests/test_header.py` | Delete or move to `contrib/`. | `grep -rn "SecureRagHeader" secure_rag/` empty; tests updated | `[x]` |
| P2-11 | Add quality/security CI | `.github/workflows/python-ci.yml` | `ruff`, `mypy`, `pip-audit`, secret scan, coverage upload. | Each job fails on a seeded violation | `[~]` — `ruff` `E9/F` gate added; `mypy` reports 15 errors and is deferred; audit/secret-scan/coverage still open |
| P2-12 | Track reproducibility inputs | `.gitignore`, `benchmarks/` | Track dataset, queries, split, ground truth, `SHA256SUMS` (or LFS). **Partial 2026-12-07 (`af6fd7c`):** the four inputs are tracked in place; `SHA256SUMS` and the `benchmarks/datasets/` layout are still pending. | `git ls-files benchmarks/datasets` non-empty; fresh clone passes pytest | `[~]` |

**Phase 2 status note (2026-12-08).** Verified on `phase2/repo-hygiene-and-claims` (`7b2069e` onward):

- P2-01, P2-02, P2-04, P2-06, P2-08, P2-09 are `[x]`: version `0.2.0a3` matches README and `secure_rag.__version__` (drift test added); canonical URLs point at `atharva-patill/secure-rag`; built wheel and sdist contain no `tests/` or `benchmarks/` while all runtime YAMLs remain; the Docker mount command is `test -f` with no fallback (local positive mount exit 0, empty mount exit 1); dependency ranges are bounded and `transformers` is declared; docs (including `context.md`) no longer make unconditional zero-leakage or phantom-flag claims.
- P2-03 is `[~]`: floor and classifiers are 3.10–3.12, CI matrix matches, and a `tomli` backport with an import fallback was added for Python 3.10. A 3.10 interpreter was not available locally; 3.11/3.12 imports pass. The CI 3.10 leg closes this.
- P2-05 is `[~]`: bounded ranges are declared and `pip check` passes, but there is no hash-lock install in a clean venv. Reproducibility is improved, not bit-for-bit pinned.
- P2-07 and P2-10 are now `[x]` (Phase 3 removed the duplicate `Dockerfile` and the dead `header.py` module).
- P2-11 is partially closed: the conservative `ruff` `E9/F` gate runs in CI; `mypy` reports 15 errors and is recorded rather than gated; `pip-audit`, secret scanning, and coverage upload remain open.
- P2-12 remains partial: fixture inputs are tracked, `SHA256SUMS` is still pending.
- Phase 2 therefore stays `[~]`; it does not block Phase 3 because no runtime code changed.

---

### Phase 3 — Core architecture decoupling + residual NER leakage fix

**Goal:** one configurable masker, used by both production and benchmark, with observable failure.

| ID | Task | Target files | Change | Verification | Status |
|---|---|---|---|---|---|
| P3-01 | `src/` layout | `pyproject.toml`, `src/secure_rag/` | Move package; `where = ["src"]`; update imports and Docker COPY. | `pip install .` in clean venv; `pytest tests/` passes against installed package | `[ ]` — deferred; flat package retained for Paper 1 |
| P3-02 | Split detectors | `secure_rag/detection.py` → `secure_rag/detectors/{regex,ner,domain,resolver,registry}.py` | Separate rules, NER, domain terms, overlap resolution. | `pytest tests/test_detection_layer.py tests/test_detector_base.py -q` | `[x]` — `a024b78` |
| P3-03 | Fail-closed NER | `secure_rag/detectors/ner.py` | Exceptions raise `DetectorInitializationError`/`DetectorRuntimeError`; `on_error="warn"` is explicit. | `pytest tests/test_ner_fail_closed.py -q`; no `except Exception: return []` | `[x]` — `c4e3e3d` |
| P3-04 | Separate masking from detection | `secure_rag/masking/{result,redaction,pseudonymisation,registry,orchestrator}.py` | `MaskResult` with spans + counts; redaction and document-scoped pseudonymisation. | `pytest tests/test_masking_transforms.py -q`; adjacent/overlap/out-of-bounds cases | `[x]` — `3b74101` |
| P3-05 | Policy actions | `secure_rag/policies/` | Add `Action` enum (`MASK`/`KEEP`) and `decide()`; pseudonymisation stays a transform. | `pytest tests/test_policy_actions.py tests/test_policy_engine.py -q` | `[x]` — `e2fceba` |
| P3-06 | Config objects / no import-time env | `secure_rag/config.py`; `generator.py:11`; `embedding.py:5` | Resolve config once; remove module-level `os.getenv`. | `grep -rn "os.getenv" secure_rag` returns only `config.py` | `[~]` — deferred to Phase 4; `os.getenv` still read lazily in `generator.py`/`embedding.py` |
| P3-07 | Fix residual name leakage | `secure_rag/detectors/` + policy config | Add name-aware detection (general contextual cues, not a hardcoded gazetteer) for the 5 known failures; document residual risk. | `pytest tests/test_residual_name_leakage.py tests/test_contextual_names.py -q`; full-corpus probe 0 residual | `[x]` — `3791026`; 0/120 present-PII records |
| P3-08 | Production/benchmark parity | `secure_rag/pipeline.py`; `benchmarks/_common.py` | Benchmark calls `index_records()`; delete `build_index` re-implementation in the privacy path. | `pytest tests/test_benchmark_pipeline_parity.py -q`; chunks/map match | `[x]` — `c5d7960` |
| P3-08b | Retrieve-runner parity | `benchmarks/retrieval/*.py` | Migrate the six retrieval runners from local builders to `index_records()`. | Shared helper delegates to `index_records()`; parity tests pass | `[x]` — all six builders now use the shared helper; stale note removed |
| P3-09 | Golden-output regression | `tests/golden/` | Snapshot pre/post masker output on 120 records; enumerate intentional diffs; queries are never masked. | `pytest tests/test_golden_masking.py -q` | `[x]` — `19d5dcf`; 88-record reviewed allowlist |
| P3-10 | CLI surface | `secure_rag/cli.py` | Add `--mask-mode`, `--transform`, `--detector-profile`, `--policy`, `--k`, `--log-level`. | `pytest tests/test_cli.py -q`; `secure-rag --help` lists all | `[~]` — flags added; `--provider`/`--seed` deferred |
| P3-11 | Architecture docs | `context.md`, new `docs/architecture.md` | Update to match code; sync `AGENTS.md`, README, benchmark docs, tracker. | Docs claim table re-checked; no five-record/phantom-flag claims remain | `[x]` — Task 9 |

**Phase 3 status note (2026-12-08).** The decoupling, residual-name fix, parity
path, golden regression, and docs are implemented and verified. Evidence:
`tests/test_detection_layer.py`, `tests/test_ner_fail_closed.py`,
`tests/test_policy_actions.py`, `tests/test_masking_transforms.py`,
`tests/test_residual_name_leakage.py`,
`tests/test_benchmark_pipeline_parity.py`, `tests/test_golden_masking.py`,
`tests/test_phase3_ablation.py`, and `reports/phase3/ablations.json`.
Task 10 recorded full suite **346 passed / 1 skipped**, non-slow **337 passed /
10 deselected**, clean `ruff` `E9/F`, clean `pip check`, a `0.2.0a4` wheel/sdist
with no `tests/` or `benchmarks/`, and full-corpus residual PII **0/120**. The
Paper 1 follow-up resolves the mypy gate; current verification is recorded in
the JISA bundle and the updated run ledger below.

**Phase 3 gate evidence to attach:** residual-PII probe, golden-diff review, parity test, `ruff`/`mypy` output.

---

### Phase 4 — P1 experiments, ablations, reproducibility bundle

**Goal:** a JISA submission package that survives an artifact review.

| ID | Task | Target files | Change | Verification | Status |
|---|---|---|---|---|---|
| P4-01 | Experiment matrix | `benchmarks/jisa_eval.py`; `benchmarks/phase3_ablation.py` | Three mask modes; four detector profiles; redaction and document-scoped pseudonymisation. | Frozen JSON/CSV tables cover the 120-record corpus | `[x]` — see `reports/jisa_v1/` |
| P4-02 | Multi-seed + statistics | `benchmarks/jisa_eval.py` | Three declared record-order seeds; retain all seed rows and disclose deterministic invariance. | Each configuration includes 605 queries per seed | `[x]` — scores invariant to record order; no stochastic component or CI implied |
| P4-03 | Attacker leakage | `benchmarks/threat_model_eval.py` | Persisted chunk/vector inspection, provider context exposure, nearest-neighbor targeted recovery. | 1,325 retrieval probes and per-mode surface counts recorded | `[x]` — probes measure retrieval, not vector inversion |
| P4-04 | Utility and overhead | `benchmarks/jisa_eval.py` | Recall, precision, MRR, nDCG, index time/size, and vector-search latency. | Per-seed raw CSV and JSON emitted | `[x]` — query embedding time excluded and documented |
| P4-05 | Failure taxonomy | `reports/jisa_v1/README.md` | Detector span P/R/FPR, residual record count, provider failure state, known measurement limits. | Run output records detector and answer-provider failure counts | `[x]` — answer provider yielded 0 valid of 300 attempts |
| P4-06 | Reproducibility bundle | `scripts/reproduce_jisa.sh`; `reports/jisa_v1/` | Single-command runner, JSON/CSV, seed manifest, input hashes, artifact checksums. | Reproduction and wheel/sdist hygiene complete | `[~]` — frozen outputs and packaging hygiene verified; the final end-to-end invocation was stopped at the user's local-model instruction |
| P4-07 | Manuscript + submission | `paper/` (new) | Draft, threat-model section from roadmap §6, limitations, JISA checklist. | Internal review; artifact link resolves; submission confirmation | `[ ]` |

---

## 4. Experiment & Metrics Run Log (Paper 1 Reproducibility Ledger)

**Run ID convention:** `P1-<phase>-<config>-<seed>-<yyyymmdd>-<n>` (e.g., `P1-P4-pre-42-20270110-01`).
**Rule:** a run without a `run_manifest.json` and a commit hash is invalid and must not be cited.

| Run ID | Date | Git Commit | Dataset Version & Seed | Config (Raw / Post / Pre / Ablation) | Detector P / R / FPR | Doc & Retrieval Leakage | Recall@5 / MRR / nDCG@5 | Answer Faithfulness / PHI Leak | Artifact Path |
|---|---|---|---|---|---|---|---|---|---|
| `LEGACY-001` | 2026-12-07 | `902f06b` | MRN v2 / seed 42 | Raw, Post, Pre (pre-fix harness) | `n/a` — not measured | Doc: raw 77.5%, pre 0.0% (20-record split); retrieval leakage not re-run | k=10: R 0.0888, MRR 0.0325 (chance-level); nDCG not implemented | PHI not run (`HF_API_KEY` absent) | `reports/retrieval/dense/depth_report.md`; roadmap §4 — **traceability only, do not cite** |
| `P1-P3-all-42-20261208-01` | 2026-12-08 | `784a064` + Task 10 | MRN v3 / seed 42 | Raw, post_retrieval, pre_embedding + medical ablations | P 80.3 / R 100.0 / FPR 6.6 (test split) | Doc: raw 100%, post 100%, pre 0%; retrieval leakage @5: 100% / 100% / 0%; full-corpus masking probe 0/120 residual | Test split @5: raw Hit 100 / nDCG 0.959; post 100 / 0.959; pre 99.0 / 0.968 (saturated; not the full 605-query benchmark) | PHI skipped (`HF_API_KEY=dummy-for-test`) | `reports/phase3/ablations.json`; `reports/phase3/privacy_eval_dummy.log`; `reports/phase3_core_decoupling.md` |
| `P1-JISA-v1-20261209` | 2026-12-09 | `a0da66d` | MRN v3 / seeds 42, 43, 44 | Raw, post, pre redaction/pseudonymisation; detector profiles; threat probes | Profiles in `reports/jisa_v1/detector_transform_ablations.json` | Storage: raw/post 120 records and 720 values; pre 0/120 and 0 values. Targeted recovery: raw 187/720; post/pre 0/720. | Raw/post at k=5 R/P/MRR/nDCG `0.837/0.176/0.577/0.642`; pre redaction `0.741/0.156/0.523/0.577`; pre pseudonym `0.726/0.153/0.508/0.562` | Answer provider: 0 valid / 300 attempts; no leakage rate reported | `reports/jisa_v1/` |
| `P1-P4-...` | 2027-01-__ | `<sha>` | `<v3> / <seed>` | `<config>` | `__ / __ / __` | `__% / __%` | `__ / __ / __` | `__ / __` | `benchmarks/results/p1/<run_id>/` |

**Ledger notes**

- `Detector P / R / FPR` must be computed on the canonical corpus with a word-boundary matcher; the current `loose_match` has no boundaries and is not acceptable for precision.
- `Doc & Retrieval Leakage` = record-level residual PII rate and leakage@k (k=5 default), each with CI.
- `Recall@5 / MRR / nDCG@5` use the repaired task; nDCG requires graded labels or must be reported as `n/a` (do not fake binary nDCG).
- `PHI Leak` is the answer-level rate; if the LLM is unavailable, write `skipped` and record why.

**P1 follow-up note (2026-12-09; commit `a0da66d`).** The six retrieval entrypoints now share
`benchmarks._common.build_index_with_record_map()`, which calls
`secure_rag.pipeline.index_records()`. The refreshed JISA bundle uses the full
MRN corpus and records exact seed and input hashes. Three seeds shuffle only
record order and produce identical results; they are implementation checks,
not independent stochastic samples. The answer-generation endpoint failed all
300 configured test-split attempts, so answer leakage remains unmeasured.

---

## 5. Architectural & Scope Guardrails ("Do Not Cross")

- [ ] Do **not** implement query-side masking, query rewriting, or pseudonymisation before Paper 1 experiments are frozen and the artifact is tagged.
- [ ] Do **not** alter `secure_rag/` pipeline modules before Phase 1 benchmark fixes and baseline regression tests pass.
- [ ] Do **not** claim end-to-end privacy, differential privacy, HIPAA/DPDP/GDPR compliance, or "zero leakage" in `README.md` or any manuscript. Report measured rates and failure modes.
- [ ] Do **not** let a benchmark re-implement runtime logic. Benchmarks import the runtime; they never rebuild the index by hand.
- [ ] Do **not** merge a claim without a test or a run ID. Every number in a manuscript must trace to §4.
- [ ] Keep all datasets, splits, model identifiers, and random seeds explicitly versioned and logged. A changed input = a new dataset version, not an edit.
- [ ] Do **not** change `embedding.py`, `vector_store.py`, chunking parameters, `retriever.py` top-k, or generation settings between P1 runs. Freeze in Phase 0; a change invalidates the comparison.
- [ ] Do **not** start Phase 5 while Phase 4 is open, even if the P2 idea looks quick.

---

## 6. Decision Log

Record scope cuts, task-definition choices, and gate waivers here with date and rationale.

| Date | Decision | Rationale | Impact |
|---|---|---|---|
| 2026-12-07 | Audit performed read-only; no source changes | Establish an evidence baseline before repairs | Phase 0 `[~]` until roadmap is committed |
| 2026-12-07 | Paper 1 is the only active track | January 2027 JISA window is the binding constraint | P2 deferred to ≥2027-02-15 |
| 2026-12-07 | CI fixture fix (`af6fd7c`): tracked `dataset.jsonl`, `dataset_queries.json`, `train_test_split.json`, `ground_truth_v2.json`; explicit `.gitignore` negations | Fresh checkout failed 15 tests because canonical inputs were gitignored | Python CI green (3.10 + 3.11): 234 passed, 6 skipped, 1 xfailed; P2-12 `[~]`; results artifacts remain ignored (4 extra CI skips) |
| 2026-12-07 | Phase 1 gate closed for the scoped deliverables in `reports/phase1_eval_harness_repair.md`; P1-02/P1-09/P1-10/P1-11 and runtime-parity (P3-08) carried into Phase 3 | The user confirmed Phase 1 complete for v3 ground truth, nDCG, per-record/present-only leakage, all-query retrieval leakage, full PHI traversal, and provenance. The remaining tracker items are harness polish, not blockers to decoupling | Phase 3 may start; tracker retains the open items with `[~]`/`[ ]` and honest notes |
| 2026-12-07 | Phase 2 keeps version `0.2.0a3` (no bump), aligned in README and `secure_rag.__version__`, with a drift test | This phase changes packaging/docs only; the tracker reserves the version bump for after the Phase 3 refactor | No release-semantics change; future drift fails `tests/test_packaging_metadata.py` |
| 2026-12-07 | Dependency ranges use compatible bounds (`>=floor,<next-major`) rather than exact pins or a hash lockfile | Exact pins are brittle across Python 3.10–3.12 and macOS/Linux; CI runs `pip check` on every matrix entry | Reproducibility improved but not bit-for-bit; P2-05 `[x]` with this caveat |
| 2026-12-07 | P2-07 (duplicate `Dockerfile`), P2-10 (dead `header.py`), P2-11 (lint/type/audit CI) deferred to Phase 3 | Removing modules or adding gates would exceed the behaviour-preserving Phase 2 scope and current code would fail the gates | Phase 2 stays `[~]`; Phase 3 inherits these hygiene tasks |
| 2026-12-07 | Corrected the `secure_rag` benchmark config description string in `benchmarks/_common.py` | It repeated the unconditional "vector store never contains raw sensitive information" claim this phase removes | Printed label only; no metric, threshold, or ground-truth change |
| 2026-12-07 | Residual NER leakage handoff: `MED046`, `MED052`, `MED096`, `MED110`, `MED120` | `en_core_web_sm` does not tag these names as `PERSON`; `SpaCyDetector.detect` currently swallows exceptions | Phase 3 must fail closed and add name-aware fallback; docs now state the 5/120 residual |
| 2026-12-08 | Review fix: added `tomli` backport for Python 3.10 and a `tomllib` fallback in `tests/test_packaging_metadata.py` | `tomllib` is stdlib only from 3.11 while CI declares a 3.10 leg; the unconditional import would break collection | P2-03 stays `[~]` until the CI 3.10 leg runs |
| 2026-12-08 | Review fix: corrected `context.md` zero-leakage/API claims; fixed the test-split query count to 100; relabelled the `@3` nDCG gap; marked v3 as canonical retrieval ground truth | The review found a live overclaim and three accuracy errors in tracked docs | Docs now match Phase 1 artifacts and code; no metrics changed |
| 2026-12-08 | Removed the base-branch filter from both workflows' `pull_request` triggers; added a guard test | Phase 2 PR #10 targets `phase1/eval-harness-repair`, so CI never ran and the 3.10 leg stayed unverified | Stacked phase PRs now get CI; P2-03 closes when the 3.10 leg is green |
| 2026-12-08 | Phase 3 restores a typed `mask_mode` (`pre_embedding`/`post_retrieval`/`raw`) and `transform` (`redaction`/`pseudonymisation`); the benchmark delegates to `index_records()`/`rag_answer()` | Production and benchmark must share one masking path; the previous external re-implementation caused drift and untestable parity | Privacy path parity covered by `tests/test_benchmark_pipeline_parity.py`; six retrieval runners remain P3-08b |
| 2026-12-08 | Accept the 88-record golden diff (5 leak fixes, field-label re-masking removed, name-category corrections) | Single-pass detection and the contextual detector intentionally change placeholder text; every non-ORG PII category is preserved and no present PII value leaks | `tests/test_golden_masking.py` pins the post snapshot; README documents all three classes |
| 2026-12-08 | Policy actions stay `MASK`/`KEEP`; pseudonymisation is a transformation | A `PSEUDONYM` action would duplicate the transform choice and couple policy to rendering | `Action` enum is two-valued; transforms are independently ablatable |
| 2026-12-08 | Add a conservative `ruff` `E9/F` CI gate; defer `mypy` with 15 recorded errors | E9/F is clean after removing unused imports; mypy failures are mostly missing stubs and legacy implicit `Optional` | P2-11 stays `[~]`; `ruff` catches syntax/undefined-name regressions |
| 2026-12-08 | Defer P3-01 (`src/` layout), P3-06 (config object), and `--provider`/`--seed` CLI flags | They are packaging/config work, not needed for the Paper 1 decoupling and would expand the diff; flat package keeps Paper 1 paths stable | Tracked in the Phase 3 table; no claim that they are done |
| | *(next)* | | |
