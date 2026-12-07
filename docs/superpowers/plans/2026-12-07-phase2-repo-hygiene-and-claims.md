# Phase 2 — Repository Hygiene & Claim Corrections Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Phase 1 artifact reproducibly installable and its documentation factually accurate without changing benchmark or runtime behaviour.

**Architecture:** Packaging metadata and package-data exclusions are fixed in `pyproject.toml`, `MANIFEST.in`, and `requirement.txt`; CI asserts the resulting wheel is clean and the Docker mount check is fail-closed; documentation is rewritten around the measured Phase 1 result set; a small regression test prevents version drift.

**Tech Stack:** Python 3.10+, setuptools, pytest, GitHub Actions, Docker.

**Spec:** `docs/superpowers/specs/2026-12-07-phase2-repo-hygiene-design.md`

## Global Constraints

- Version: `0.2.0a3` in `pyproject.toml` and `README.md`.
- `requires-python = ">=3.10"`; classifiers and CI matrix cover 3.10, 3.11, 3.12.
- Canonical repository: `https://github.com/atharva-patill/secure-rag`.
- Do not modify `benchmarks/`, `data/`, `secure_rag/` behaviour, or Phase 1 tests.
- Do not claim end-to-end privacy, query-side privacy, log redaction, differential privacy, or regulatory compliance.
- Do not document `use_masking` or `mask_mode`.
- Actual APIs: `build_rag(file_path, policy=None, detector_profile="medical")`, `rag_answer(query, vector_store, chunks, routed=False, k=None)`, CLI `secure-rag FILE [--routed]`.

## Review Focus

- A user reads README and believes queries are masked: README must state queries are raw.
- A user reads "never enters the vector store" and believes zero leakage: docs must state 5/120 residual names and link Phase 3.
- A user builds a wheel and gets test/benchmark modules: CI must assert exclusion.
- A user deletes `data/` and Docker CI still passes: mount step must fail.
- A user installs on Python 3.9 because metadata allows it: metadata must require 3.10.

---

### Task 1: Packaging metadata and version alignment

**Files:**
- Modify: `pyproject.toml`
- Modify: `README.md` (version line only in this task)
- Modify: `requirement.txt`
- Modify: `MANIFEST.in`

**Interfaces:**
- Produces: package version `0.2.0a3`; wheel discovery limited to `secure_rag*`; canonical URLs.

- [ ] **Step 1: Update `pyproject.toml`**
  - Keep `version = "0.2.0a3"`.
  - `requires-python = ">=3.10"`.
  - Classifiers: remove 3.9, keep 3.10–3.12.
  - `[project.urls]`: `Homepage`, `Repository`, `Issues`, `Source` all under `https://github.com/atharva-patill/secure-rag`.
  - Dependencies become bounded ranges:
    `pypdf>=3.0,<7`, `sentence-transformers>=2.2.2,<6`, `transformers>=4.30,<5`,
    `faiss-cpu>=1.7.4,<2`, `numpy>=1.23,<3`, `openai>=1.0,<3`,
    `python-dotenv>=1.0,<2`, `typer>=0.9,<1`, `rich>=13,<15`,
    `spacy>=3.7,<4`, `pyyaml>=6.0,<7`.
  - Dev extras bounded: `faker>=19,<40`, `pytest>=7,<10`, `build>=1.0,<2`, `twine>=4,<7`.
  - `[tool.setuptools.packages.find]` → `include = ["secure_rag*"]`, `exclude = ["tests*", "benchmarks*"]`.
- [ ] **Step 2: Update `MANIFEST.in`**
  - `include LICENSE`, `include README.md`, `include pyproject.toml`
  - `recursive-include secure_rag *.yaml`
  - `prune tests`, `prune benchmarks`, `prune venv`, `prune .github`
  - `global-exclude __pycache__ *.py[cod] .DS_Store`
- [ ] **Step 3: Align `requirement.txt`** with the bounded runtime deps; remove unused `fastapi`/`uvicorn`; keep `torch` (Docker installs CPU wheel explicitly) and add `pyyaml`.
- [ ] **Step 4: Set README version to `0.2.0a3`** but make no other README change in this task.
- [ ] **Step 5: Verify metadata parses**

Run: `python3 -c "import tomllib; d=tomllib.load(open('pyproject.toml','rb')); print(d['project']['version'], d['project']['requires-python'], d['tool']['setuptools']['packages']['find'])"`
Expected: `0.2.0a3 >=3.10 {...include...}`

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml MANIFEST.in requirement.txt README.md
git commit -m "chore(pkg): align metadata, Python floor, and package exclusions"
```

---

### Task 2: Version-drift and packaging regression test

**Files:**
- Create: `tests/test_packaging_metadata.py`

**Interfaces:**
- Consumes: `secure_rag.__version__`, `pyproject.toml`, `README.md`.
- Produces: `test_version_matches_readme`, `test_requires_python_matches_syntax_floor`, `test_wheel_discovery_is_restricted`.

- [ ] **Step 1: Add `__version__ = "0.2.0a3"` to `secure_rag/__init__.py`**
- [ ] **Step 2: Write failing tests**
  - Parse `pyproject.toml` with `tomllib`; assert `project.version == secure_rag.__version__`.
  - Assert the README warning line contains the same version string.
  - Assert `requires-python` lower bound is `>=3.10`.
  - Assert `packages.find.include == ["secure_rag*"]` and `exclude` covers `tests*` and `benchmarks*`.
- [ ] **Step 3: Run tests to confirm they pass after Task 1**

Run: `python3 -m pytest tests/test_packaging_metadata.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add secure_rag/__init__.py tests/test_packaging_metadata.py
git commit -m "test(pkg): guard version and wheel-discovery drift"
```

---

### Task 3: CI and container verification hardening

**Files:**
- Modify: `.github/workflows/docker-ci.yml`
- Modify: `.github/workflows/python-ci.yml`

**Interfaces:**
- Consumes: wheel/sdist produced by `python -m build`.
- Produces: CI that fails on a broken mount or polluted wheel.

- [ ] **Step 1: Fail-closed Docker mount check**
  - Replace the `&& echo ... || echo 'Mount FAILED'` command with `test -f /data/sample_patient_data.txt` as the only command.
- [ ] **Step 2: Python CI matrix + install**
  - Matrix `["3.10", "3.11", "3.12"]`.
  - `pip install -e ".[dev]"` instead of separate installs.
  - Add `python -m pip check`.
  - Add a wheel-hygiene step:
    `python -c "import glob, zipfile, sys; ...; bad=[n for n in names if n.startswith(('tests/','benchmarks/'))]; sys.exit(1 if bad else 0)"`.
  - Add an sdist-hygiene step rejecting `tests/` and `benchmarks/` members.
  - Run `pytest -m "not slow"` and `pytest`.
- [ ] **Step 3: Validate YAML locally**

Run: `python3 -c "import yaml; [yaml.safe_load(open(p)) for p in ['.github/workflows/python-ci.yml','.github/workflows/docker-ci.yml']]; print('ok')"`
Expected: `ok`

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/docker-ci.yml .github/workflows/python-ci.yml
git commit -m "ci: fail closed on mounts and assert clean distributions"
```

---

### Task 4: Privacy claims, API accuracy, and benchmark caveats

**Files:**
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `benchmarks/README.md`
- Modify: `SECURITY.md`

**Interfaces:**
- Consumes: measured results in `reports/phase1_eval_harness_repair.md`.
- Produces: documentation whose claims are all traceable to code or Phase 1 output.

- [ ] **Step 1: README**
  - Title/lead: pre-embedding **document-side** protection.
  - Replace "ensures private data never enters" with "reduces sensitive data in the index; does not eliminate it".
  - Privacy Design: list what is protected, then explicit non-protections (raw query, logs/traces, no DP/compliance).
  - Known Limitations: residual names `MED046`, `MED052`, `MED096`, `MED110`, `MED120`; identity-query utility gap; detector/LM dependency.
  - Usage: exact signatures and CLI options.
  - Evaluation: three harness configurations (not runtime modes), metric names, PHI-in-answers requires key, caveat pointer.
  - Also correct the unconditional "vector store never contains raw sensitive information" description string in `benchmarks/_common.py`; it is a claim string, not a metric or threshold.
- [ ] **Step 2: AGENTS.md**
  - Correct `build_rag`/`rag_answer` signatures.
  - Replace "Privacy Modes" runtime claims with "Benchmark Evaluation Configurations" implemented in `benchmarks/_common.py`/`privacy_eval.py`.
  - Keep the critical invariants (query never masked; pre before chunking; raw/post share index).
  - Add claim guardrail and wheel verification command.
- [ ] **Step 3: benchmarks/README.md**
  - Keep dataset + config sections.
  - Add "Phase 1 caveats" with: @1 lexical saturation (0.900 all configs), approximate per-label attribution (MRN 0% label recall despite 100% value recall), policy-driven over-masking in FPR (overall 6.6%), residual NER names, test-split-only privacy utility, PHI-in-answer needs key.
  - Add "Scope of claims" (raw query, logs, no DP/compliance).
- [ ] **Step 4: SECURITY.md**
  - Replace "No raw personal data is stored or logged" with scoped statement: pre-embedding masking protects indexed document content; raw source documents and application logs remain unredacted; query is raw.
- [ ] **Step 5: Grep guard**

Run: `grep -rn "use_masking\|mask_mode" README.md AGENTS.md benchmarks/README.md SECURITY.md`
Expected: only the two explicit negative statements in `AGENTS.md` ("no `use_masking` parameter", "no `mask_mode` parameter"); no positive advertising.

- [ ] **Step 6: Commit**

```bash
git add README.md AGENTS.md benchmarks/README.md SECURITY.md
git commit -m "docs: align privacy claims and APIs with measured behaviour"
```

---

### Task 5: Progress tracker update

**Files:**
- Modify: `SECURE_RAG_PROGRESS_TRACKER.md`

**Interfaces:**
- Consumes: Phase 1 report and Phase 2 diff.
- Produces: accurate phase/task status and decision log entries.

- [ ] **Step 1: Identity table** — update current HEAD/version/README note, keep actual remote noted as drift with canonical target.
- [ ] **Step 2: Gate table** — Phase 1 `[x]`; Phase 2 `[~]` (or `[x]` if all requested tasks verified).
- [ ] **Step 3: Phase 2 rows** — P2-01…P2-06, P2-08, P2-09 `[x]`; P2-07/P2-10/P2-11 deferred; P2-12 remains `[~]`.
- [ ] **Step 4: Decision log** — record version choice, bounded pins, deferred items, and residual-leakage handoff to Phase 3.
- [ ] **Step 5: Commit**

```bash
git add SECURE_RAG_PROGRESS_TRACKER.md
git commit -m "docs(tracker): mark phase 1 complete and phase 2 progress"
```

---

### Task 6: Full verification and handoff

**Files:** none (verification only)

- [ ] **Step 1: Tests**

Run: `python3 -m pytest tests/ -m "not slow"` → pass; `python3 -m pytest tests/` → pass.

- [ ] **Step 2: Build and inspect**

Run:
```bash
rm -rf /tmp/phase2-dist && python3 -m build -o /tmp/phase2-dist
unzip -l /tmp/phase2-dist/*.whl
tar -tzf /tmp/phase2-dist/*.tar.gz
python3 -m twine check /tmp/phase2-dist/*
```
Expected: no `tests/` or `benchmarks/` entries in wheel or sdist; twine PASSED.

- [ ] **Step 3: Guard greps**

```bash
grep -rn "Atharvapatil2005" . --exclude-dir=venv --exclude-dir=.git
grep -rn "use_masking\|mask_mode" README.md AGENTS.md benchmarks/README.md SECURITY.md
git diff --check
git status --short
```
Expected: no stale URL (tracker may mention historical remote), no phantom flags, no whitespace errors, only intended files.

- [ ] **Step 4: Phase 3 handoff note** in the final report: residual cases, decoupling targets, no query-side work.
