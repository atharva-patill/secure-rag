# Phase 2 — Repository Hygiene, Packaging & Privacy Claim Corrections

**Date:** 2026-12-07
**Branch:** `phase2/repo-hygiene-and-claims` (from `phase1/eval-harness-repair`)
**Scope owner:** INFRA (shared baseline)
**Status:** approved in conversation

## Intent

Make the Phase 1 artifact installable, reproducible, and honest before Phase 3
starts the core architecture work for Paper 1 / JISA. This phase changes
packaging, CI, and documentation only. It does not change runtime detection,
masking, retrieval, generation, benchmark metrics, or ground-truth semantics.

## Goals

1. One consistent package version and canonical repository identity.
2. Python requirement matches syntax (`int | None`) and CI matrix.
3. Built wheel contains only `secure_rag` plus required runtime data.
4. Docker CI mount verification can fail.
5. Published claims match measured Phase 1 behaviour, including known residual
   NER leakage and out-of-scope surfaces (query text, logs, compliance).
6. Documented Python/CLI APIs match actual signatures.
7. Benchmark documentation records Phase 1 caveats and failure cases.

## Non-goals (hard guardrails)

- No query-side masking, query rewriting, pseudonymisation, or identity mapping.
- No changes to `benchmarks/privacy_eval.py`, `ground_truth_v3.json`, Phase 1
  metrics, or Phase 1 tests.
- No `secure_rag/` pipeline refactor, no `src/` layout move, no detector split.
- No claim of end-to-end privacy, log redaction, differential privacy, HIPAA,
  DPDP, GDPR, or "zero leakage".
- No advertising of unimplemented flags (`use_masking`, `mask_mode`).
- No new lint/type/audit CI gates (deferred to Phase 3; current code is not
  clean under them).
- No deletion of the duplicate `Dockerfile` or dead `secure_rag/header.py`
  (tracker P2-07/P2-10 deferred).

## Approaches considered

1. **Static version in `pyproject.toml` + README alignment + drift test.**
   Smallest change, no build-time import risk, guards future drift.
2. **Dynamic version read from `secure_rag.__version__`.**
   One source of truth, but `setuptools` must import/parse the package during
   an isolated build; the package imports heavy ML modules at import time.
3. **Bump to a new alpha (`0.2.0a4`).**
   Signals a release, but this phase changes no runtime behaviour and the
   tracker reserves the bump for after the Phase 3 refactor.

**Chosen:** approach 1, with bounded dependency ranges rather than exact pins
(cross-platform, Python 3.10–3.12 safe), and tracker extras deferred.

## Decisions

- Version stays `0.2.0a3` everywhere; a test asserts README and package metadata
  agree.
- `requires-python = ">=3.10"`; classifiers `3.10`, `3.11`, `3.12`; CI matrix
  `3.10`, `3.11`, `3.12`.
- Canonical URLs use `https://github.com/atharva-patill/secure-rag`.
- Direct dependencies use lower bounds plus upper major/minor bounds;
  `transformers` is declared because `secure_rag/embedding.py` imports it.
- Wheel discovery restricted to `secure_rag*`; sdists prune `tests`,
  `benchmarks`, `venv`, caches.
- Docker mount step runs `test -f /data/sample_patient_data.txt` with no
  fallback branch.
- README frames the contribution as **pre-embedding document-side protection**,
  then states all non-guarantees explicitly.
- `AGENTS.md` describes `raw`/`post`/`pre` as benchmark harness configurations,
  not runtime flags.
- Tracker: Phase 1 marked complete; P2-01–P2-06, P2-08, P2-09 marked done;
  P2-07/P2-10/P2-11/P2-12 marked deferred with reasons.
- One claim string in `benchmarks/_common.py` is corrected (the `secure_rag`
  config description); no metric, threshold, or ground-truth value changes.

## Constraints from the spec

- Never mask the query.
- `pre` masking happens only inside `build_rag()` before chunking/embedding.
- `post` masks only retrieved context inside the benchmark harness path.
- Raw and post share one raw index.
- Leakage checks keep normalization + regex loose matching.

## Verification

- `python3 -m pytest tests/ -m "not slow"`
- `python3 -m pytest tests/`
- `python3 -m build`, then inspect wheel/sdist for excluded packages
- `python3 -m twine check dist/*`
- `git diff --check`, `git status`, targeted `git diff` review
