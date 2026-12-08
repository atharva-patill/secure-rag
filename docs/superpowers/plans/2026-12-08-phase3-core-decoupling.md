# Phase 3 — Core Architecture Decoupling & Residual NER Leakage Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decouple detection, policy, and masking transformations; fix the five residual name leaks with a general contextual detector; and route the three Paper 1 baselines through one typed library pipeline.

**Architecture:** Split the privacy layer into `secure_rag/detectors/`, `secure_rag/masking/`, and `secure_rag/pipeline.py`, keeping `detection.py` and `masker.py` as compatibility facades. Detection returns structured spans, policy returns `MASK`/`KEEP`, and a transformation strategy performs replacement. `index_records()` is the single index builder; `build_rag()` and `rag_answer()` delegate to it with explicit `mask_mode` and `transform` parameters.

**Tech Stack:** Python 3.10+, spaCy `en_core_web_sm`, FAISS, sentence-transformers, pytest, YAML policy configs.

**Spec:** `docs/superpowers/specs/2026-12-08-phase3-core-decoupling-design.md`

## Global Constraints

- Python **3.10+**; package stays flat at `secure_rag/` (no `src/` move).
- **No query-side masking** in any mode. The query never enters the masker.
- `ground_truth_v3.json` predicates, query text, splits, embeddings, chunking parameters, retriever top-k, and generation settings are frozen.
- Defaults: `mask_mode="pre_embedding"`, `transform="redaction"`.
- `raw` and `post_retrieval` share one raw index; `post_retrieval` masks retrieved chunks only.
- Redaction keeps existing placeholders (`[NAME_MASKED]`, `[EMAIL_MASKED]`, …).
- Pseudonymisation is document-scoped (`[PERSON_1]`), with no key and no cross-document state.
- `build_rag(file_path, policy=None, detector_profile="medical")` and `rag_answer(query, vector_store, chunks, routed=False, k=None)` remain source-compatible.
- No new heavy dependency; no literal name hardcoding.
- Version bump to `0.2.0a4`.
- Verification commands: `python3 -m pytest tests/`, `python3 -m pytest tests/ -m "not slow"`, `pip check`, `python3 benchmarks/privacy_eval.py`.

## Review Focus

These are the inputs most likely to bite a user and are pinned by tests in the owning task:

1. A name tagged `PRODUCT` or only partially `PERSON` by spaCy must still be fully masked (Task 4).
2. `Verified Aadhaar …` and hospital names at record start must not be misclassified as `PERSON` (Task 4).
3. A missing spaCy model or NER exception must raise, not silently produce a clean run (Task 3).
4. Post-retrieval context with chunks from multiple records must mask each chunk without cross-record pseudonym linkage (Task 7).
5. Overlapping or adjacent detected spans must be replaced offset-safely without dropping or duplicating characters (Task 6).

---

### Task 1: Capture the pre-Phase-3 golden snapshot

**Files:**
- Create: `tests/golden/masked_corpus_pre_phase3.json`
- Create: `tests/golden/README.md`

**Interfaces:**
- Consumes: current `benchmarks._common.mask_text_for_production`, `load_records`.
- Produces: a JSON artifact with `records: {record_id: masked_text}`, `dataset_sha256`, `queries_sha256`, `version: "0.2.0a3"`.

- [ ] **Step 1: Generate the pre-fix snapshot from the current code**

Run this before touching `secure_rag/`:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path
from benchmarks._common import DATASET_PATH, QUERIES_PATH, load_records, mask_text_for_production

records = load_records()
payload = {
    "version": "0.2.0a3",
    "dataset_sha256": hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest(),
    "queries_sha256": hashlib.sha256(QUERIES_PATH.read_bytes()).hexdigest(),
    "records": {rid: mask_text_for_production(r["text"]) for rid, r in sorted(records.items())},
}
out = Path("tests/golden/masked_corpus_pre_phase3.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, "records:", len(payload["records"]))
PY
```

Expected: `wrote tests/golden/masked_corpus_pre_phase3.json records: 120`.

- [ ] **Step 2: Add a short provenance README**

Create `tests/golden/README.md` stating that `masked_corpus_pre_phase3.json` was captured from `master` at `c16e601` before the Phase 3 refactor, is a review artifact, and is not the expected output of the new code.

- [ ] **Step 3: Commit**

```bash
git add tests/golden/masked_corpus_pre_phase3.json tests/golden/README.md docs/superpowers/specs/2026-12-08-phase3-core-decoupling-design.md docs/superpowers/plans/2026-12-08-phase3-core-decoupling.md
git commit -m "docs(phase3): add decoupling design, plan, and pre-fix golden snapshot"
```

---

### Task 2: Split detectors into a package and keep `detection.py` compatible

**Files:**
- Create: `secure_rag/detectors/__init__.py`
- Create: `secure_rag/detectors/base.py`
- Create: `secure_rag/detectors/regex.py`
- Create: `secure_rag/detectors/domain.py`
- Create: `secure_rag/detectors/resolver.py`
- Create: `secure_rag/detectors/registry.py`
- Modify: `secure_rag/detection.py` (becomes a re-export facade)
- Test: `tests/test_detector_base.py` (new)
- Test: `tests/test_detection_layer.py` (must keep passing)

**Interfaces:**
- Produces:
  - `DetectedEntity(start: int, end: int, text: str, label: str, source: str, priority: int, order: int = 0, confidence: float = 1.0)` with `category` property returning `label`.
  - `EntityDetector` ABC with `name`, `priority`, `detect(text) -> Iterable[DetectedEntity]`.
  - `RegexDetector`, `DomainDetector`, `MedicalDetector`.
  - `resolve_overlaps(candidates: Sequence[DetectedEntity]) -> List[DetectedEntity]`.
  - `load_detector_stack(profile: str | None = None) -> Tuple[EntityDetector, ...]` with profiles `regex`, `ner`, `hybrid`, `medical`, `domain`.
  - `secure_rag.detection` re-exports every old name, including `_default_detectors`, `_resolve_overlaps`, `_placeholder_for`.

- [ ] **Step 1: Write the failing tests**

```python
from secure_rag.detection import DetectedEntity, RegexDetector, resolve_overlaps


def test_category_and_confidence_defaults():
    entity = DetectedEntity(0, 5, "Alice", "PERSON", "regex", 0)
    assert entity.category == "PERSON"
    assert entity.confidence == 1.0


def test_resolve_overlaps_prefers_lower_priority():
    chosen = resolve_overlaps([
        DetectedEntity(0, 16, "Kashvi Dhaliwal", "PERSON", "contextual:name", 1),
        DetectedEntity(0, 6, "Kashvi", "PRODUCT", "spacy", 2),
    ])
    assert [(e.start, e.end, e.label) for e in chosen] == [(0, 16, "PERSON")]


def test_regex_profile_returns_only_regex():
    from secure_rag.detection import load_detector_stack
    stack = load_detector_stack("regex")
    assert [d.name for d in stack] == ["regex"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest tests/test_detector_base.py -v`
Expected: FAIL — `resolve_overlaps`/`category`/`confidence` are missing or `load_detector_stack("regex")` does not exist.

- [ ] **Step 3: Implement the package split**

Move the existing code without behaviour changes:

- `_REGEX_RULES` + `RegexDetector` → `detectors/regex.py`.
- `DomainDetector`, `MedicalDetector`, `_load_domain_config` → `detectors/domain.py`.
- `_resolve_overlaps` → `detectors/resolver.py` as `resolve_overlaps`.
- `DetectedEntity`, `EntityDetector` → `detectors/base.py`; add `category` and `confidence`.
- `load_detector_stack`, `_default_detectors` → `detectors/registry.py`; include `ContextualNameDetector` only in Task 4.
- `detection.py` imports and re-exports all public names plus `_default_detectors`, `_resolve_overlaps`, `_placeholder_for`.
- Keep `apply_detections`, `detect_entities`, `_placeholder_for` in `detection.py` for now; they move/delegate in Task 6.

- [ ] **Step 4: Run the tests**

Run: `python3 -m pytest tests/test_detector_base.py tests/test_detection_layer.py tests/test_masker.py tests/test_policy_engine.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add secure_rag/detectors secure_rag/detection.py tests/test_detector_base.py
git commit -m "refactor(detectors): split regex, domain, resolver, and registry"
```

---

### Task 3: Fail-closed NER

**Files:**
- Create: `secure_rag/detectors/ner.py`
- Modify: `secure_rag/detectors/registry.py`
- Modify: `secure_rag/detection.py` (re-export `SpaCyDetector`, errors)
- Test: `tests/test_ner_fail_closed.py` (new)

**Interfaces:**
- Produces:
  - `DetectionError`, `DetectorInitializationError`, `DetectorRuntimeError`.
  - `SpaCyDetector(labels: Sequence[str] | None = None, model: str | None = None, on_error: str = "raise")`.
  - `_get_nlp(model: str | None = None)`.
- `detect_entities(text, detectors=None)` propagates detector exceptions; it no longer has `except Exception: continue`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from secure_rag.detectors import ner
from secure_rag.detectors.base import DetectorInitializationError, DetectorRuntimeError
from secure_rag.detectors.ner import SpaCyDetector
from secure_rag.detection import detect_entities


def test_missing_model_raises_initialization_error(monkeypatch):
    def boom(model=None):
        raise DetectorInitializationError("install en_core_web_sm")
    monkeypatch.setattr(ner, "_get_nlp", boom)
    with pytest.raises(DetectorInitializationError):
        list(SpaCyDetector().detect("Alice"))


def test_runtime_failure_raises_by_default(monkeypatch):
    monkeypatch.setattr(ner, "_get_nlp", lambda model=None: (lambda text: (_ for _ in ()).throw(RuntimeError("boom"))))
    with pytest.raises(DetectorRuntimeError):
        list(SpaCyDetector().detect("Alice"))


def test_warn_fallback_logs_and_returns_empty(monkeypatch, caplog):
    monkeypatch.setattr(ner, "_get_nlp", lambda model=None: (lambda text: (_ for _ in ()).throw(RuntimeError("boom"))))
    assert list(SpaCyDetector(on_error="warn").detect("Alice")) == []
    assert "spaCy" in caplog.text.lower()


def test_detect_entities_does_not_swallow_failure():
    class Failing:
        name = "failing"
        priority = 9
        def detect(self, text):
            raise RuntimeError("detector down")
    with pytest.raises(RuntimeError):
        detect_entities("Alice", detectors=[Failing()])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest tests/test_ner_fail_closed.py -v`
Expected: FAIL — errors do not exist and `detect_entities` swallows the failure.

- [ ] **Step 3: Implement the fail-closed detector**

- Move `SpaCyDetector` + `_get_nlp` to `detectors/ner.py`.
- `_get_nlp` loads `model or os.getenv("SPACY_MODEL", "en_core_web_sm")`; on `ImportError`/`OSError` raise `DetectorInitializationError` with the model name and the install command.
- `detect()` calls `nlp(text)` in `try`; on exception, raise `DetectorRuntimeError` when `on_error="raise"`, otherwise log a warning once and return.
- Remove the broad `except Exception` from `detect_entities`; let named exceptions propagate.
- Keep `SpaCyDetector.name = "spacy"` and `priority = 2`.

- [ ] **Step 4: Run the tests**

Run: `python3 -m pytest tests/test_ner_fail_closed.py tests/test_masker.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add secure_rag/detectors/ner.py secure_rag/detectors/registry.py secure_rag/detection.py tests/test_ner_fail_closed.py
git commit -m "fix(detectors): fail closed on spaCy initialization and runtime errors"
```

---

### Task 4: Contextual name detector and residual leakage fix

**Files:**
- Create: `secure_rag/detectors/contextual.py`
- Modify: `secure_rag/detectors/resolver.py` (containment/union rule)
- Modify: `secure_rag/detectors/registry.py` (add to `hybrid`, `medical`, default)
- Test: `tests/test_contextual_names.py` (new)
- Test: `tests/test_residual_name_leakage.py` (new)

**Interfaces:**
- Produces: `ContextualNameDetector(name="contextual_names", priority=1, labels=("PERSON",))` with `detect(text)`.
- `resolve_overlaps` keeps the contextual full span when a higher-priority span is contained inside it; when the higher-priority span extends beyond, it keeps the union.
- `load_detector_stack("medical")` = regex + domain:medical + spaCy + contextual; `"hybrid"` = regex + spaCy + contextual; `"ner"` = spaCy only.

- [ ] **Step 1: Write the failing tests**

```python
import json
import pytest
from secure_rag.detection import DetectedEntity, detect_entities, load_detector_stack, resolve_overlaps
from secure_rag.masker import mask_text
from secure_rag.policies import load_policy

RESIDUAL = ("MED046", "MED052", "MED096", "MED110", "MED120")


def _record(rid):
    with open("benchmarks/dataset.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["record_id"] == rid:
                return r
    raise KeyError(rid)


@pytest.mark.parametrize("rid", RESIDUAL)
def test_residual_name_is_masked(rid):
    record = _record(rid)
    masked = mask_text(record["text"], policy=load_policy("medical"), detectors=load_detector_stack("medical"))
    assert record["pii"]["name"] not in masked
    assert "[NAME_MASKED]" in masked


def test_full_corpus_has_zero_present_pii_after_masking():
    from benchmarks._common import load_records, pii_leaks, mask_text_for_production
    for rid, record in load_records().items():
        assert not pii_leaks(mask_text_for_production(record["text"]), record["pii"]), rid


def test_verified_aadhaar_and_hospitals_are_not_names():
    text = "Verified Aadhaar 5708 4727 2480. Narayana Health reported the result."
    names = [e.text for e in detect_entities(text, detectors=load_detector_stack("hybrid")) if e.label == "PERSON"]
    assert "Verified Aadhaar" not in names
    assert "Narayana Health" not in names


def test_partial_spacy_span_is_expanded_to_full_name():
    text = "Kashvi Dhaliwal arrived at the clinic."
    chosen = resolve_overlaps([
        DetectedEntity(0, 6, "Kashvi", "PRODUCT", "spacy", 2),
        DetectedEntity(0, 16, "Kashvi Dhaliwal", "PERSON", "contextual:name", 1, confidence=0.8),
    ])
    assert [(e.start, e.end, e.label) for e in chosen] == [(0, 16, "PERSON")]


def test_clinical_sentences_do_not_trigger_contextual_names():
    for text in (
        "Patient presents with fever and cough.",
        "Prescribed sertraline 50mg for management.",
        "Diagnosis indicated gastritis.",
        "Clinical assessment: BMI was 24.3.",
        "Treatment plan includes paracetamol 650mg.",
    ):
        assert [e for e in detect_entities(text, detectors=[__import__("secure_rag.detectors.contextual", fromlist=["ContextualNameDetector"]).ContextualNameDetector()]) if e.label == "PERSON"] == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest tests/test_contextual_names.py tests/test_residual_name_leakage.py -v`
Expected: FAIL — `ContextualNameDetector` missing and the five names still leak.

- [ ] **Step 3: Implement the contextual detector**

Implement the four rules, blocklist, confidence values, and source `contextual:name` from spec §7.5. Use `re.finditer` with explicit `^` anchors; the detector is called per record (or per chunk in post mode). Emit only spans that pass the guards.

Update `resolve_overlaps`:

- Sort as today.
- When a contextual PERSON candidate contains an already-chosen higher-priority span, replace the chosen span with the contextual span.
- When a higher-priority span contains or extends beyond the contextual span, keep the union as one span using the higher-priority label.
- Do not mutate frozen entities; build new `DetectedEntity` values.

Add the detector to the `hybrid`, `medical`, and default stacks. Do **not** add it to `regex` or `ner`.

- [ ] **Step 4: Run the tests**

Run: `python3 -m pytest tests/test_contextual_names.py tests/test_residual_name_leakage.py tests/test_detector_base.py tests/test_detection_layer.py -q`
Expected: all pass, including 120/120 zero-leak.

- [ ] **Step 5: Commit**

```bash
git add secure_rag/detectors/contextual.py secure_rag/detectors/resolver.py secure_rag/detectors/registry.py tests/test_contextual_names.py tests/test_residual_name_leakage.py
git commit -m "fix(detectors): add general contextual name detection for residual leaks"
```

---

### Task 5: Policy `Action` enum

**Files:**
- Modify: `secure_rag/policies/base.py`
- Modify: `secure_rag/policies/__init__.py`
- Test: `tests/test_policy_actions.py` (new)
- Test: `tests/test_policy_engine.py` (must keep passing)

**Interfaces:**
- Produces: `Action(str, Enum)` with `MASK = "mask"` and `KEEP = "keep"`.
- `MaskingPolicy.decide(label, text) -> Action` defaults to `MASK` iff `should_mask()` is true.
- `should_mask` remains abstract and unchanged.

- [ ] **Step 1: Write the failing tests**

```python
from secure_rag.policies import Action, ConfigurablePolicy, DefaultPolicy, load_policy


def test_default_policy_decides_mask():
    assert DefaultPolicy().decide("PERSON", "Alice") is Action.MASK


def test_configurable_policy_preserves_terms():
    policy = ConfigurablePolicy(
        entity_decisions={"PERSON": "mask", "ORG": "keep"},
        preserved_terms=["Amlodipine"],
    )
    assert policy.decide("ORG", "Apollo Hospital") is Action.KEEP
    assert policy.decide("MEDICATION", "Amlodipine") is Action.KEEP
    assert policy.decide("PERSON", "Alice") is Action.MASK
    assert policy.decide("UNKNOWN", "mystery") is Action.MASK


def test_medical_policy_masks_person_and_keeps_medication():
    policy = load_policy("medical")
    assert policy.decide("PERSON", "Ranveer Das") is Action.MASK
    assert policy.decide("MEDICATION", "Amlodipine") is Action.KEEP
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest tests/test_policy_actions.py -v`
Expected: FAIL — `Action` and `decide` do not exist.

- [ ] **Step 3: Implement `Action` and `decide`**

Add the enum and the concrete `decide` method in `policies/base.py`; export `Action` from `policies/__init__.py`. Do not change `should_mask` or the YAML schema.

- [ ] **Step 4: Run the tests**

Run: `python3 -m pytest tests/test_policy_actions.py tests/test_policy_engine.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add secure_rag/policies/base.py secure_rag/policies/__init__.py tests/test_policy_actions.py
git commit -m "feat(policies): add explicit MASK/KEEP action decision"
```

---

### Task 6: Masking transformations and single-pass masking

**Files:**
- Create: `secure_rag/masking/__init__.py`
- Create: `secure_rag/masking/result.py`
- Create: `secure_rag/masking/redaction.py`
- Create: `secure_rag/masking/pseudonymisation.py`
- Create: `secure_rag/masking/registry.py`
- Create: `secure_rag/masking/orchestrator.py`
- Modify: `secure_rag/masker.py` (delegate to the orchestrator)
- Modify: `secure_rag/detection.py` (`apply_detections` delegates to the transform)
- Test: `tests/test_masking_transforms.py` (new)
- Test: `tests/test_masker.py` (must keep passing)

**Interfaces:**
- Produces:
  - `Replacement(start, end, label, original, placeholder)`.
  - `MaskResult(text, replacements, counts)`.
  - `RedactionTransform.apply(text, entities) -> MaskResult`.
  - `SequentialPseudonymisationTransform.apply(text, entities) -> MaskResult`.
  - `get_transform(name: str) -> TransformationStrategy`; valid names `redaction`, `pseudonymisation`.
  - `mask_document(text, *, policy=None, detectors=None, transform="redaction") -> MaskResult`.
  - `mask_text(text, policy=None, detectors=None, transform="redaction") -> str`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from secure_rag.detection import DetectedEntity
from secure_rag.masking import mask_document
from secure_rag.policies import DefaultPolicy


def _pii():
    return [
        DetectedEntity(0, 11, "Alice Kumar", "PERSON", "test", 0),
        DetectedEntity(20, 31, "Bob Singh", "PERSON", "test", 0),
        DetectedEntity(40, 51, "Alice Kumar", "PERSON", "test", 0),
        DetectedEntity(60, 72, "a@example.com", "EMAIL", "test", 0),
    ]


def test_redaction_uses_existing_placeholders():
    text = "Alice Kumar met Bob Singh. Alice Kumar emailed a@example.com."
    result = mask_document(text, policy=DefaultPolicy(), detectors=[], transform="redaction")
    assert "[NAME_MASKED]" in result.text
    assert "[EMAIL_MASKED]" in result.text
    assert "Alice Kumar" not in result.text
    assert result.counts["PERSON"] == 3
    assert result.counts["EMAIL"] == 1


def test_pseudonymisation_is_sequential_and_reuses_values():
    text = "Alice Kumar met Bob Singh. Alice Kumar emailed a@example.com."
    result = mask_document(text, policy=DefaultPolicy(), detectors=[], transform="pseudonymisation")
    assert "[PERSON_1]" in result.text
    assert "[PERSON_2]" in result.text
    assert result.text.count("[PERSON_1]") == 2
    assert "[EMAIL_1]" in result.text
    assert "Alice Kumar" not in result.text


def test_replacement_offsets_reconstruct_original():
    text = "Alice Kumar met Bob Singh."
    result = mask_document(text, policy=DefaultPolicy(), detectors=[], transform="redaction")
    rebuilt = []
    cursor = 0
    for rep in result.replacements:
        rebuilt.append(text[cursor:rep.start])
        rebuilt.append(rep.placeholder)
        cursor = rep.end
    rebuilt.append(text[cursor:])
    assert "".join(rebuilt) == result.text


def test_adjacent_spans_are_offset_safe():
    text = "Alice KumarBob Singh"
    entities = [
        DetectedEntity(0, 11, "Alice Kumar", "PERSON", "test", 0),
        DetectedEntity(11, 20, "Bob Singh", "PERSON", "test", 0),
    ]
    result = mask_document(text, policy=DefaultPolicy(), detectors=[], transform="redaction")
    assert result.text == "[NAME_MASKED][NAME_MASKED]"


def test_unknown_transform_raises():
    with pytest.raises(ValueError):
        mask_document("Alice", transform="nope")
```

The test passes entities through a helper that bypasses detection: add a `mask_document(..., entities=...)` parameter? Do **not** add a public bypass. Instead, use `get_transform("redaction").apply(text, _pii())` directly in the offset tests, and use `DefaultPolicy` + a fake detector that yields the fixed entities for the `mask_document` tests. The test code above should use `get_transform(...).apply(...)` for `_pii()`-based cases.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest tests/test_masking_transforms.py -v`
Expected: FAIL — `secure_rag.masking` does not exist.

- [ ] **Step 3: Implement the transformation layer**

- Move the placeholder map to `masking/redaction.py`; keep the exact strings.
- Implement `apply()` as one pass over sorted, non-overlapping spans; raise `ValueError` on overlapping input.
- Implement pseudonym counters per canonical category; reuse by normalized original text; fresh instance per call.
- `mask_document` resolves the low-level defaults (`DefaultPolicy`, `_default_detectors`), detects once, filters with `should_mask`, and calls the transform.
- `mask_text` returns `.text`.
- `masker.py` re-exports `mask_text` from the orchestrator; keep the module path working.
- `apply_detections(text, candidates, policy, transform="redaction")` filters and transforms directly, preserving its old output for redaction.

- [ ] **Step 4: Run the tests**

Run: `python3 -m pytest tests/test_masking_transforms.py tests/test_masker.py tests/test_detection_layer.py -q`
Expected: all pass.

- [ ] **Step 5: Verify the golden diff is only the five records**

Run a diff script comparing current `mask_text_for_production` output to `tests/golden/masked_corpus_pre_phase3.json`:

```bash
python3 - <<'PY'
import json
from benchmarks._common import load_records, mask_text_for_production
pre = json.load(open("tests/golden/masked_corpus_pre_phase3.json"))["records"]
changed = [rid for rid, text in pre.items() if mask_text_for_production(load_records()[rid]["text"]) != text]
print(len(changed), changed)
PY
```

Expected: the five residual records; if more change, inspect the diff before committing and adjust the contextual/priority rules.

- [ ] **Step 6: Commit**

```bash
git add secure_rag/masking secure_rag/masker.py secure_rag/detection.py tests/test_masking_transforms.py
git commit -m "refactor(masking): separate redaction and document-scoped pseudonymisation"
```

---

### Task 7: Typed pipeline modes and benchmark parity

**Files:**
- Create: `secure_rag/pipeline.py`
- Modify: `secure_rag/rag_pipeline.py`
- Modify: `benchmarks/_common.py`
- Modify: `benchmarks/privacy_eval.py`
- Test: `tests/test_pipeline_modes.py` (new)
- Test: `tests/test_benchmark_pipeline_parity.py` (new)
- Test: `tests/test_privacy_eval.py` (must keep passing)

**Interfaces:**
- Produces:
  - `MaskMode = Literal["pre_embedding", "post_retrieval", "raw"]`.
  - `TransformName = Literal["redaction", "pseudonymisation"]`.
  - `INDEX_MODE = {"pre_embedding": "pre_embedding", "post_retrieval": "raw", "raw": "raw"}`.
  - `IndexBuild(vector_store, chunks, chunk_record_ids, mask_mode, transform)`.
  - `index_records(records, *, mask_mode="pre_embedding", policy=None, detector_profile="medical", transform="redaction", embed_fn=embed_chunks, chunk_fn=chunk_record) -> IndexBuild`.
  - `build_rag(file_path, policy=None, detector_profile="medical", *, mask_mode="pre_embedding", transform="redaction") -> tuple[VectorStore, list[str]]`.
  - `rag_answer(query, vector_store, chunks, routed=False, k=None, *, mask_mode="pre_embedding", policy=None, detector_profile="medical", transform="redaction")`.
  - `benchmarks._common.build_index_with_record_map(records, use_masking=None, *, mask_mode=None)` keeps the boolean compatibility path.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from secure_rag.pipeline import index_records, rag_answer


def _records():
    return {"A": "Alice Kumar phone 9876543210", "B": "Bob Singh phone 9123456780"}


def test_raw_index_keeps_pii_and_pre_index_masks_it(monkeypatch):
    monkeypatch.setattr("secure_rag.pipeline.embed_chunks", lambda chunks: np.zeros((len(chunks), 2)))
    raw = index_records(_records(), mask_mode="raw")
    pre = index_records(_records(), mask_mode="pre_embedding")
    assert "Alice Kumar" in " ".join(raw.chunks)
    assert "Alice Kumar" not in " ".join(pre.chunks)
    assert raw.chunk_record_ids == pre.chunk_record_ids == ["A", "B"]


def test_post_retrieval_masks_context_not_query(monkeypatch):
    captured = {}

    def fake_retrieve(query, vector_store, chunks, k=2):
        return ["Alice Kumar phone 9876543210"]

    def fake_generate(context, query):
        captured["context"] = context
        captured["query"] = query
        yield "ok"

    monkeypatch.setattr("secure_rag.pipeline.retrieve", fake_retrieve)
    monkeypatch.setattr("secure_rag.pipeline.generate_answer", fake_generate)
    list(rag_answer("Alice Kumar", object(), ["unused"], mask_mode="post_retrieval"))
    assert "Alice Kumar" not in captured["context"]
    assert "Alice Kumar" in captured["query"]


def test_invalid_mode_and_transform_raise():
    with pytest.raises(ValueError):
        index_records(_records(), mask_mode="nope")
    with pytest.raises(ValueError):
        index_records(_records(), transform="nope")


def test_common_index_matches_library_index(monkeypatch):
    from benchmarks import _common
    monkeypatch.setattr("secure_rag.pipeline.embed_chunks", lambda chunks: np.zeros((len(chunks), 2)))
    monkeypatch.setattr(_common, "embed_chunks", lambda chunks: np.zeros((len(chunks), 2)))
    records = {rid: {"record_id": rid, "text": text, "pii": {}} for rid, text in _records().items()}
    vs_a, chunks_a, map_a = _common.build_index_with_record_map(records, mask_mode="pre_embedding")
    build = index_records({rid: r["text"] for rid, r in sorted(records.items())}, mask_mode="pre_embedding")
    assert chunks_a == build.chunks
    assert map_a == build.chunk_record_ids
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest tests/test_pipeline_modes.py tests/test_benchmark_pipeline_parity.py -v`
Expected: FAIL — `secure_rag.pipeline` does not exist and `_common` has no `mask_mode`.

- [ ] **Step 3: Implement the pipeline and migrate the benchmark**

- `pipeline.py`: implement `MaskMode`, `TransformName`, `INDEX_MODE`, `IndexBuild`, `index_records`; resolve `policy=None` -> `load_policy("medical")`, `detector_profile` -> `load_detector_stack(profile)`, mask each record only for `pre_embedding`, chunk, embed, and return `chunk_record_ids`.
- `rag_pipeline.py`: `build_rag` builds an ordered `{f"record-{i}": record}` mapping and calls `index_records` with `embed_fn=embed_chunks` (module global, so existing monkeypatches work). `rag_answer` retrieves, masks each retrieved chunk for `post_retrieval`, joins, generates. Do not mask the query.
- `benchmarks/_common.py`: replace the local body with `index_records`; keep `use_masking` mapping; delete the unused `build_index` wrapper.
- `benchmarks/privacy_eval.py`: replace `CONFIG_INDEX_KIND` with `config["index_mode"]`; build raw/pre via `_common`; `benchmark_answer` calls `rag_answer(..., mask_mode=config["mask_mode"])`; add `mask_mode`/`transform` metadata.

- [ ] **Step 4: Run the tests**

Run: `python3 -m pytest tests/test_pipeline_modes.py tests/test_benchmark_pipeline_parity.py tests/test_privacy_eval.py tests/test_rag_pipeline.py tests/test_rag_answer.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add secure_rag/pipeline.py secure_rag/rag_pipeline.py benchmarks/_common.py benchmarks/privacy_eval.py tests/test_pipeline_modes.py tests/test_benchmark_pipeline_parity.py
git commit -m "feat(pipeline): add typed raw/post/pre modes and route benchmarks through them"
```

---

### Task 8: Ablation probe, post-fix golden snapshot, and golden regression test

**Files:**
- Create: `benchmarks/phase3_ablation.py`
- Create: `tests/golden/masked_corpus_phase3.json` (generated and reviewed)
- Create: `tests/test_golden_masking.py` (new)
- Create: `reports/phase3/ablations.json` (generated)
- Create: `reports/phase3/ablations.md`

**Interfaces:**
- Consumes: `mask_text`, `load_policy("medical")`, `load_detector_stack(profile)`, `load_records`, `pii_leaks`.
- Produces: a JSON matrix keyed by `{profile: {transform: {records, residual_leaks, masking_recall, replacements}}}`.

- [ ] **Step 1: Write the failing golden test**

```python
import json
from pathlib import Path
from benchmarks._common import DATASET_PATH, QUERIES_PATH, load_records, mask_text_for_production

PRE = Path("tests/golden/masked_corpus_pre_phase3.json")
POST = Path("tests/golden/masked_corpus_phase3.json")
ALLOWED = {"MED046", "MED052", "MED096", "MED110", "MED120"}


def test_output_matches_post_phase3_snapshot():
    expected = json.loads(POST.read_text())["records"]
    actual = {rid: mask_text_for_production(r["text"]) for rid, r in sorted(load_records().items())}
    assert actual == expected


def test_only_allowlisted_records_changed_from_pre():
    pre = json.loads(PRE.read_text())["records"]
    post = json.loads(POST.read_text())["records"]
    changed = {rid for rid in pre if pre[rid] != post.get(rid)}
    assert changed == ALLOWED


def test_snapshot_provenance_hashes_match():
    payload = json.loads(POST.read_text())
    import hashlib
    assert payload["dataset_sha256"] == hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    assert payload["queries_sha256"] == hashlib.sha256(QUERIES_PATH.read_bytes()).hexdigest()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python3 -m pytest tests/test_golden_masking.py -v`
Expected: FAIL — `masked_corpus_phase3.json` does not exist.

- [ ] **Step 3: Generate the reviewed post-fix snapshot**

Run the same capture script as Task 1, writing `tests/golden/masked_corpus_phase3.json` with `version: "0.2.0a4"`. Inspect the diff against the pre snapshot; confirm the only changes are the five records (or record additional intentional changes in the golden README and the allowlist, with a reason).

- [ ] **Step 4: Implement the ablation probe**

`benchmarks/phase3_ablation.py` runs all 120 records for profiles `regex`, `ner`, `hybrid`, `medical` and transforms `redaction`, `pseudonymisation`; reports residual leaks, masking recall by field, replacement counts, and elapsed time; writes `reports/phase3/ablations.json` and `reports/phase3/ablations.md`.

- [ ] **Step 5: Add the ablation test**

```python
def test_medical_redaction_has_zero_residual_leaks():
    from benchmarks.phase3_ablation import run_matrix
    matrix = run_matrix(profiles=["medical"], transforms=["redaction"])
    assert matrix["medical"]["redaction"]["residual_leaks"] == 0


def test_pseudonymisation_uses_document_scoped_tokens():
    from benchmarks.phase3_ablation import run_matrix
    matrix = run_matrix(profiles=["medical"], transforms=["pseudonymisation"])
    assert matrix["medical"]["pseudonymisation"]["residual_leaks"] == 0
```

- [ ] **Step 6: Run the tests and the probe**

Run: `python3 -m pytest tests/test_golden_masking.py tests/test_contextual_names.py tests/test_residual_name_leakage.py -q`
Run: `python3 benchmarks/phase3_ablation.py`
Expected: golden and residual tests pass; the probe reports `medical/redaction residual_leaks = 0` and all 120 records.

- [ ] **Step 7: Commit**

```bash
git add benchmarks/phase3_ablation.py tests/golden tests/test_golden_masking.py reports/phase3
git commit -m "test(phase3): freeze masking output and add detector/transform ablation probe"
```

---

### Task 9: Hygiene, CLI surface, version bump, and documentation sync

**Files:**
- Delete: `secure_rag/header.py`, `tests/test_header.py`, `Dockerfile`
- Modify: `secure_rag/cli.py`
- Modify: `pyproject.toml` (version, dev extras/ruff)
- Modify: `secure_rag/__init__.py` (version)
- Modify: `README.md`, `AGENTS.md`, `context.md`, `SECURE_RAG_PROGRESS_TRACKER.md`, `benchmarks/README.md`
- Create: `docs/architecture.md`
- Create: `reports/phase3_core_decoupling.md`
- Test: `tests/test_cli.py` (extend)
- Test: `tests/test_packaging_metadata.py` (version drift guard)

**Interfaces:**
- CLI adds `--mask-mode`, `--transform`, `--detector-profile`, `--policy`, `--k`, `--log-level`.
- `--provider`/`--seed` remain deferred and documented.

- [ ] **Step 1: Write the failing CLI tests**

```python
from typer.testing import CliRunner
from secure_rag.cli import app


def test_cli_help_lists_phase3_flags():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for flag in ("--mask-mode", "--transform", "--detector-profile", "--policy", "--k", "--log-level"):
        assert flag in result.output
```

Add a smoke test that `chat` passes `mask_mode`/`transform` through to `build_rag` and `rag_answer` using monkeypatched functions, if the CLI structure permits; otherwise assert the Typer option defaults.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest tests/test_cli.py -v`
Expected: FAIL — the new flags are missing.

- [ ] **Step 3: Implement the hygiene and docs**

- Remove `header.py`, `test_header.py`, and the duplicate `Dockerfile`; confirm no references.
- Add the CLI options and thread them into `build_rag`/`rag_answer`.
- Bump `0.2.0a4` in `pyproject.toml`, `secure_rag/__init__.py`, and README.
- Update README: remove the 5/120 "Phase 3 work" caveat, document the contextual detector and measured 0/120 result, document modes/transforms/profiles, keep the explicit non-guarantee wording.
- Update AGENTS.md: new API, profiles, failure behaviour, verification commands.
- Update `context.md`: replace "No Runtime Modes" and "benchmark composes primitives" with the Phase 3 decision.
- Update the tracker: mark P3-02–P3-05, P3-07–P3-09, P3-11 `[x]` with evidence; P3-01 deferred; P3-06/P3-10 status; P3-08b follow-up; decision-log rows; run-log row.
- Add `docs/architecture.md` (module map, data flow, mode table, ablation matrix, failure modes).
- Add `reports/phase3_core_decoupling.md` with commands, test output, ablation artifact, golden diff summary, before/after metrics, residual probe.
- Add `ruff` to dev extras and a conservative `[tool.ruff]` config (`E9`, `F`) only if `ruff check` is clean; add a CI step. Run `mypy secure_rag`; add a gate only if it passes, otherwise record the failure count and defer.

- [ ] **Step 4: Run the tests and checks**

Run: `python3 -m pytest tests/test_cli.py tests/test_packaging_metadata.py tests/test_header.py -q`
Expected: CLI/packaging pass; `test_header.py` no longer exists, so remove it from the command.
Run: `python3 -m pytest tests/ -m "not slow" -q`
Expected: all non-slow tests pass.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "chore(phase3): remove dead files, expose CLI modes, bump 0.2.0a4, sync docs"
```

---

### Task 10: Full verification and final report

**Files:**
- Modify: `reports/phase3_core_decoupling.md` (final numbers)
- Modify: `SECURE_RAG_PROGRESS_TRACKER.md` (run-log row and gate evidence)

- [ ] **Step 1: Run the non-slow suite**

Run: `python3 -m pytest tests/ -m "not slow" -q`
Expected: all pass; record the count.

- [ ] **Step 2: Run the full suite**

Run: `python3 -m pytest tests/ -q`
Expected: all pass; record the count and any skips/xfails.

- [ ] **Step 3: Run dependency and packaging checks**

Run: `pip check`
Run: `python3 -m build`
Run: `unzip -l dist/*.whl | grep -E "tests/|benchmarks/" || echo "clean"`
Expected: `pip check` reports no broken requirements; the wheel lists no `tests/` or `benchmarks/`.

- [ ] **Step 4: Run the privacy evaluation**

Run: `HF_API_KEY=dummy-for-test python3 benchmarks/privacy_eval.py`
Expected: completes with PHI-in-answer skipped; record the document leakage, retrieval leakage, masking recall, detector P/R/FPR, and utility numbers for raw/post/pre. Compare to the Phase 1 artifact and put the before/after table in the report.

- [ ] **Step 5: Run the residual probe and ablation probe**

Run: `python3 benchmarks/phase3_ablation.py`
Expected: `medical/redaction` and `medical/pseudonymisation` residual leaks are 0; all 120 records present.
Run a full-corpus probe that prints any record with a present PII value after masking; expected: none.

- [ ] **Step 6: Update the report and tracker, then commit**

Record every command and result in `reports/phase3_core_decoupling.md`; add a run-log row with the commit hash, dataset SHA, config, and metrics; mark the Phase 3 gate evidence. Commit:

```bash
git add reports/phase3_core_decoupling.md SECURE_RAG_PROGRESS_TRACKER.md
git commit -m "docs(phase3): record verification evidence and before/after metrics"
```
