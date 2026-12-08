# Phase 3 — Core Architecture Decoupling & Residual NER Leakage Fix

**Status:** Proposed — awaiting approval. Nothing in `secure_rag/` is modified until this
document is approved.
**Branch:** `phase3/core-decoupling-and-ner-fix`, cut from `master` (`c16e601`, identical
to `origin/master`).
**Paper:** Paper 1 (JISA) — pre-embedding, document-side sensitive-entity protection.
**Date:** 2026-12-08.

---

## 1. Intent and why

Paper 1 needs clean ablations: detector strategy, policy decision, and replacement
strategy must vary independently over the same document-side pipeline. Today they do
not. Detection returns entities but `apply_detections()` immediately formats
placeholders; `mask_text()` runs regex masking first and then runs NER over the already
mutated text; the benchmark re-implements index construction instead of calling the
library; and five names survive masking because `en_core_web_sm` does not label them
`PERSON` and the detector silently swallows failures.

Phase 3 makes the privacy layer modular and observable, fixes the residual names with a
general rule, and gives the library one explicit, typed way to build the three Paper 1
baselines (`raw`, `post_retrieval`, `pre_embedding`). It does **not** add query-side
privacy. That stays Paper 2 / Phases 5–6.

The intended outcome is a library where this is true:

```python
index = index_records(
    {"MED046": raw_text},
    mask_mode="pre_embedding",
    detector_profile="medical",
    transform="pseudonymisation",
)
# index.chunks contains no raw name; placeholders are [PERSON_1], [PERSON_2], ...
```

and the benchmark reaches the same code path with `mask_mode="raw"`,
`mask_mode="post_retrieval"`, or `mask_mode="pre_embedding"`.

---

## 2. Goals, non-goals, anti-goals

### Goals

1. Split detection, policy, and transformation into separately testable layers.
2. Make detector failures observable; never silently return `[]`.
3. Add a generalisable contextual name detector that removes the five residual names
   and any similarly shaped name, without a name list.
4. Expose typed `mask_mode` and `transform` parameters on the library, defaulting to
   today's behaviour (`pre_embedding`, redaction).
5. Route `benchmarks/_common.py` and `benchmarks/privacy_eval.py` through the library
   index/answer API; delete duplicated index-building logic.
6. Prove the detector and transformation ablations work on identical spans.
7. Remove verified-dead `header.py`, `tests/test_header.py`, and the duplicate
   `Dockerfile`; sync README, AGENTS, tracker, and `context.md`.
8. Produce run artifacts with before/after leakage, masking recall, detector
   precision/recall/FPR, and retrieval utility.

### Non-goals

- Query-side masking, query rewriting, or query pseudonymisation.
- Identity-consistent pseudonyms across documents or queries (Paper 2).
- A keyed pseudonym mapping, re-identification service, or linkability analysis.
- Log/trace redaction.
- Differential privacy, HIPAA/DPDP/GDPR compliance, or a "zero leakage" claim.
- Changing `ground_truth_v3.json` predicates, query text, splits, embeddings, chunking
  parameters, retriever top-k, or generation settings.
- A full Paper 1 experiment matrix; that is Phase 4.

### Anti-goals (would make this a failure even if tests pass)

- A "fix" that special-cases `Ranveer Das`, `Nandini Boase`, `Bahadurjit Borde`,
  `Kashvi Dhaliwal`, or `Orinder Sinha` by literal name.
- A detector that masks clinical terms (`Amlodipine`, `Hypertension`, dosages) or
  organisations to catch names.
- Benchmark-only behaviour that the library cannot reproduce.
- Silent fallback that makes a missing spaCy model look like a clean run.
- A pseudonymisation strategy that links identities across records or queries.

---

## 3. Constraints and guardrails

- **No query masking.** Queries remain raw in every mode.
- **`pre` masking is index-build only.** It happens before chunking/embedding.
- **`post` masks retrieved context only.** It never builds a post-masked index.
- **`raw` and `post` share one raw index.** Do not create a separate index.
- **`ground_truth_v3.json` predicate semantics are frozen.**
- **Backward compatibility:** `build_rag(file_path, policy=None,
  detector_profile="medical")` and `rag_answer(query, vector_store, chunks,
  routed=False, k=None)` keep working with their current defaults and return types.
- **Python 3.10+.** Use `from __future__ import annotations` where needed; avoid
  runtime `X | Y` in signatures on 3.10 unless the module imports annotations.
- **Package stays flat:** `secure_rag/`, not `src/secure_rag/`. P3-01 is deferred by
  explicit decision (see §12).
- **No new heavy dependency.** The contextual detector is rule-based; it does not add a
  transformer model.

---

## 4. Current-state evidence

Measured on `master` (`c16e601`), production medical policy and `en_core_web_sm`:

| Observation | Evidence |
|---|---|
| 5/120 records leak a raw name | Full-corpus probe using `mask_text_for_production`; only `name` leaks |
| `MED046` `Ranveer Das` | spaCy leaves both tokens `PROPN` with `ent_type=""` |
| `MED052` `Nandini Boase` | same; followed by `(DOB ...)` |
| `MED096` `Bahadurjit Borde` | same; followed by `was admitted` |
| `MED110` `Kashvi Dhaliwal` | spaCy labels the span `PRODUCT`, not `PERSON` |
| `MED120` `Orinder Sinha` | same as `MED096`; followed by `was admitted` |
| Every other record-initial capitalised bigram | `Verified Aadhaar` (25×); hospital names are `ORG` |
| Silent failure | `SpaCyDetector.detect` has `except Exception: return []`; `detect_entities` has `except Exception: continue` |
| Detection/transformation entanglement | `mask_text()` runs regex first, then NER on the mutated string; `apply_detections()` formats placeholders |
| Benchmark duplication | `_common.build_index_with_record_map()` masks/chunks/embeds itself; `privacy_eval.CONFIG_INDEX_KIND` hardcodes index kinds |
| Baseline size | 288 tests collected |

The corpus shape matters: names occur at record start, followed by a person-action cue
(`arrived`, `was admitted`, `visited`, `presented`, `reported`, `(`), while the only
other record-initial bigram is `Verified Aadhaar`. That makes a contextual rule
viable and generalisable.

---

## 5. Approaches considered

### A. Protocol-based layers + thin orchestrator (recommended)

`detectors/` returns structured entities; `policies/` returns `Action`; `masking/`
owns transformation strategies and the orchestrator; `pipeline.py` owns index/answer
modes. `detection.py` and `masker.py` become compatibility facades.

**Why:** directly matches the Paper 1 ablation axes; each layer is unit-testable; the
existing public imports survive; no heavy dependency. Cost: more modules and a small
amount of delegation.

### B. Config-dataclass-only, fewer classes

One `MaskingConfig` dataclass and a functional `mask_document(text, config)`; detector
and transform selection via string registries. Fewer files, but policy/transform
extension points become conditional branches, and the "identical spans" ablation is
harder to type-check.

**Rejected:** simpler now, weaker ablation surface later.

### C. Minimal extraction

Keep `detection.py` and `apply_detections()`, add a `transform` argument and a new
contextual detector, add `mask_mode` to the existing functions.

**Rejected:** smallest diff, but detection still formats placeholders and the
two-stage mutation remains; Paper 1 ablations would still need benchmark-side glue.

**Decision:** Approach A, with a light `MaskingConfig`-style call surface rather than a
large config object. The rest of this document specifies it.

---

## 6. Module map

```
secure_rag/
  detection.py                  # compatibility facade: re-exports the detector API
  masker.py                     # compatibility facade: mask_text() -> masking.orchestrator
  rag_pipeline.py               # public facade: load_data, clean_input_text, build_rag, rag_answer
  pipeline.py                   # typed modes, index_records/index_texts, mask-mode pairing, answer helper
  detectors/
    __init__.py                 # public detector exports
    base.py                     # DetectedEntity, EntityDetector, DetectionError classes
    regex.py                    # RegexDetector + rule table
    domain.py                   # DomainDetector, MedicalDetector, YAML loading
    ner.py                      # SpaCyDetector, lazy model load, fail-closed errors
    contextual.py               # ContextualNameDetector (new residual-leakage fix)
    resolver.py                 # resolve_overlaps()
    registry.py                 # load_detector_stack(profile), profiles
  policies/
    base.py                     # MaskingPolicy, Action
    engine.py                   # ConfigurablePolicy (MASK/KEEP)
    loader.py                   # YAML schema v1 (unchanged)
    default.py                  # DefaultPolicy
  masking/
    __init__.py                 # exports
    result.py                   # Replacement, MaskResult
    redaction.py                # RedactionTransform (existing placeholders)
    pseudonymisation.py         # SequentialPseudonymisationTransform (document-scoped)
    registry.py                 # get_transform(name)
    orchestrator.py             # mask_document(), mask_text()
  policy_configs/               # unchanged YAML; medical/profile decisions
  domain_configs/               # unchanged YAML; medical terms/patterns
```

Data flow for `pre_embedding`:

```
load/clean -> split records -> [detect -> resolve -> policy -> transform] -> chunk -> embed -> index
                                                                  |
                                                         one detection pass
                                                         on the original record
```

Data flow for answer time:

```
retrieve(query, index, chunks)
  raw            -> context as-is
  pre_embedding  -> context as-is (already masked at index time)
  post_retrieval -> mask context once -> generate
```

---

## 7. Component design

### 7.1 Entities (`detectors/base.py`)

```python
@dataclass(frozen=True)
class DetectedEntity:
    start: int
    end: int
    text: str
    label: str          # category, e.g. PERSON / EMAIL / MEDICATION
    source: str         # regex / spacy / domain:medical / contextual:name
    priority: int       # lower wins on overlap
    order: int = 0
    confidence: float = 1.0

    @property
    def category(self) -> str:
        return self.label
```

`EntityDetector.detect(text) -> Iterable[DetectedEntity]` is unchanged in spirit.
`DetectionError`, `DetectorInitializationError`, and `DetectorRuntimeError` are named
exceptions with actionable messages.

### 7.2 Regex detector

Move `_REGEX_RULES` and `RegexDetector` to `detectors/regex.py` unchanged. Keep the
same rule order and labels. No behaviour change.

### 7.3 Domain detector

Move `DomainDetector`, `MedicalDetector`, `_load_domain_config` to
`detectors/domain.py` unchanged. Keep YAML validation. Keep priority 1.

### 7.4 NER detector and fail-closed policy

Move `SpaCyDetector`, `_get_nlp` to `detectors/ner.py`.

- `SpaCyDetector.__init__(labels=None, model=None, on_error="raise")`.
- `_get_nlp(model)` raises `DetectorInitializationError` with the model name and the
  install command when spaCy or the model is missing.
- `detect()` wraps `nlp(text)`:
  - `on_error="raise"` (default): raise `DetectorRuntimeError` with the model name and
    original exception.
  - `on_error="warn"`: log `logger.warning(...)` once per detector instance and yield
    nothing. This is explicit fallback, never silent.
- `detect_entities()` does **not** catch detector exceptions. A failing detector
  aborts the masking call so a privacy failure cannot look like a clean run.

Determinism: lazy model loading is cached in a module global; the model name is
resolved from the explicit argument or `SPACY_MODEL` (default `en_core_web_sm`).
Tests monkeypatch `_get_nlp` or pass `model=`; no network calls.

### 7.5 Contextual name detector (new)

`ContextualNameDetector(name="contextual_names", priority=1)` finds person-name spans
from document structure, not a name list.

Rules, evaluated on the original record text:

1. **Record-start person + action cue.**
   `^\s*(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\s*(?:\(|,|was\b|is\b|arrived\b|visited\b|presented\b|reported\b|admitted\b|underwent\b|complained\b)`
2. **Explicit patient field.**
   `(?:Patient\s+Name|Name|Patient)\s*:\s*(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})`
3. **Patient-prefixed name.**
   `^Patient\s+(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b`
4. **Salutation.**
   `(?:Mr|Mrs|Ms|Dr|Shri|Smt|Kum)\.?\s+(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b`

Guards:

- Each token must be alphabetic and at least 2 characters; at least one token at least
  3 characters.
- Reject a candidate if any token is in a clinical/administrative blocklist:
  `patient, name, address, phone, email, verified, aadhaar, pan, mrn, uhid, pid, dob,
  diagnosis, prescribed, contact, clinical, treatment, discharge, history, examination,
  follow, medical, hospital, health, clinic, record, records, report, reports, past,
  during, review, signed, dated, page, summary, plan, assessment, note, notes`.
- Reject a candidate that starts with an all-caps token or contains a digit.
- Confidence: `0.9` explicit field, `0.8` record-start + action cue, `0.8`
  patient-prefixed, `0.7` salutation.
- Source: `contextual:name`; label: `PERSON`.

Overlap safety: priority 1 sits between regex (0) and spaCy (2), and ties with the
domain detector (1). A contextual PERSON span therefore **beats** a spaCy span that
covers only part of the name (for example `Kashvi` labelled `PERSON`/`PRODUCT` while
`Dhaliwal` is untagged), which is the case the five records exposed. Regex (email, ID,
phone) still wins, so an identifier-looking span is never reclassified as a name.

Containment rule in the resolver: if a selected higher-priority span is fully contained
inside a contextual PERSON span, the contextual span replaces it. If the higher-priority
span extends beyond the contextual span, the union is kept as one span using the
higher-priority label, so no characters are left uncovered. Tests must construct
simulated partial-NER spans (`PERSON` on the first token only, `PERSON` on both tokens,
`PRODUCT` on the full name) and assert the full name is replaced in every case.

If spaCy already labels the whole span `ORG` at the same start/end, the tie is broken by
the existing resolver key (length, then start/end, then label), and the policy decides
whether to keep or mask. Hospital-name candidates are rejected by the blocklist before
reaching that tie, so `Narayana Health`/`Apollo Hospital` do not become `PERSON`.

Why this generalises:

- It fires on any `Capitalised Capitalised` record opener followed by a person action,
  not on the five names.
- `Verified Aadhaar ...` is rejected by the blocklist and by the missing action cue.
- `Narayana Health`, `Apollo Hospital`, etc. are `ORG` (higher priority) and/or contain
  a blocklisted token.
- `Prescribed sertraline`, `Diagnosis indicated`, `Clinical assessment`, etc. fail the
  two-capitalised-token requirement or the action cue.

### 7.6 Overlap resolver

Move `_resolve_overlaps` to `detectors/resolver.py` as `resolve_overlaps`. Keep the
existing ordering key `(priority, order, -length, start, end, label, source,
text.lower())`, then choose non-overlapping spans and return them sorted by position.
Keep `_resolve_overlaps` as an alias for compatibility.

### 7.7 Detector registry and ablation profiles

`detectors/registry.py` exposes:

| Profile | Stack | Use |
|---|---|---|
| `regex` | `RegexDetector` | structured PII only |
| `ner` | `SpaCyDetector` | model-only ablation |
| `hybrid` | `RegexDetector`, `SpaCyDetector`, `ContextualNameDetector` | no domain terms |
| `medical` | `RegexDetector`, `DomainDetector("medical")`, `SpaCyDetector`, `ContextualNameDetector` | production default |
| `domain` | `RegexDetector`, `DomainDetector(profile)` | domain-only diagnostics |

`load_detector_stack(profile=None)` keeps its current default behaviour: regex + spaCy,
now plus the contextual detector. Unknown profiles raise a clear `ValueError` listing
available profiles. `MedicalDetector` remains exported.

### 7.8 Policies

`policies/base.py` adds:

```python
class Action(str, Enum):
    MASK = "mask"
    KEEP = "keep"

class MaskingPolicy(ABC):
    def decide(self, entity_label: str, entity_text: str) -> Action:
        return Action.MASK if self.should_mask(entity_label, entity_text) else Action.KEEP

    @abc.abstractmethod
    def should_mask(self, entity_label: str, entity_text: str) -> bool:
        ...
```

`ConfigurablePolicy` keeps its decision order: preserved term → KEEP; preserved
category → KEEP; explicit decision → that decision; unknown → MASK. `DefaultPolicy`
masks everything. YAML schema v1 is unchanged (`entities`, `preserve.categories`,
`preserve.terms`). Policy stays free of placeholder formatting and detection.

### 7.9 Transformation strategies

`masking/result.py`:

```python
@dataclass(frozen=True)
class Replacement:
    start: int
    end: int
    label: str
    original: str
    placeholder: str

@dataclass(frozen=True)
class MaskResult:
    text: str
    replacements: tuple[Replacement, ...]
    counts: dict[str, int]
```

`masking/redaction.py`:

- `RedactionTransform.name = "redaction"`.
- Uses the existing placeholder map:
  `PERSON -> [NAME_MASKED]`, `GPE/LOC/FAC/ADDRESS -> [ADDRESS_MASKED]`,
  `ORG -> [ORG_MASKED]`, `EMAIL -> [EMAIL_MASKED]`, `PHONE -> [PHONE_MASKED]`,
  `AADHAAR -> [AADHAAR_MASKED]`, `PAN -> [PAN_MASKED]`, `HEALTH_ID ->
  [HEALTH_ID_MASKED]`, `PATIENT_ID/MRN -> [PATIENT_ID_MASKED]`, `DOB -> [DOB_MASKED]`,
  fallback `[<LABEL>_MASKED]`.
- Keeping these placeholders preserves golden outputs, tests, and metric comparability.

`masking/pseudonymisation.py`:

- `SequentialPseudonymisationTransform.name = "pseudonymisation"`.
- Document-scoped counters per canonical category, assigned in first-appearance order.
- Canonical categories: `PERSON`, `ORG`, `ADDRESS` (GPE/LOC/FAC), `EMAIL`, `PHONE`,
  `AADHAAR`, `PAN`, `HEALTH_ID`, `PATIENT_ID` (MRN), `DOB`, else the upper label.
- Placeholder `[PERSON_1]`, `[PERSON_2]`, `[ADDRESS_1]`, `[EMAIL_1]`, ...
- The same normalised original text within the same category reuses its number, so
  repeated mentions stay consistent **within one document**.
- No key, no cross-document state, no cross-query state. `mask_document()` creates a
  fresh transform instance per call; `build_rag()`/`index_records()` call it once per
  record, so counters reset per record.

`masking/orchestrator.py`:

```python
def mask_document(
    text,
    *,
    policy: MaskingPolicy | None = None,
    detectors: Sequence[EntityDetector] | None = None,
    transform: str = "redaction",
) -> MaskResult:
    policy = policy or DefaultPolicy()          # low-level default, unchanged
    detectors = tuple(detectors) if detectors is not None else _default_detectors()
    entities = detect_entities(text, detectors=detectors)
    selected = [e for e in entities if policy.should_mask(e.label, text[e.start:e.end])]
    return get_transform(transform).apply(text, selected)

def mask_text(text, policy=None, detectors=None, transform="redaction") -> str:
    return mask_document(
        text, policy=policy, detectors=detectors, transform=transform
    ).text
```

**Two-level policy default (explicit):**

- `mask_document()` / `mask_text()`: `policy=None` -> `DefaultPolicy` (mask every
  detected entity). This preserves today's `mask_text()` behaviour and keeps the
  generic masking API domain-agnostic.
- `index_records()`, `build_rag()`, and `rag_answer(mask_mode="post_retrieval")`:
  `policy=None` -> `load_policy("medical")`, and `detector_profile` ->
  `load_detector_stack(profile)`. These are the production/pipeline entrypoints and
  already default to the medical policy today.
- `mask_document()` does not resolve detector profiles; it takes a detector sequence.
  The pipeline and the ablation probe resolve the profile once and pass the stack.
  `mask_text()` keeps its existing `detectors` parameter and gains only a
  keyword-only `transform`; it does not gain a profile parameter, so existing callers
  are untouched.

This is one detection pass on the original text, one overlap resolution, one policy
filter, one transformation pass. `apply_detections(text, candidates, policy,
transform="redaction")` remains for compatibility and delegates to the same transform.

### 7.10 Pipeline modes (`pipeline.py`)

```python
MaskMode = Literal["pre_embedding", "post_retrieval", "raw"]
TransformName = Literal["redaction", "pseudonymisation"]

INDEX_MODE = {
    "pre_embedding": "pre_embedding",
    "post_retrieval": "raw",
    "raw": "raw",
}

@dataclass(frozen=True)
class IndexBuild:
    vector_store: VectorStore
    chunks: list[str]
    chunk_record_ids: list[str]   # parallel to chunks, like today's chunk_record_map
    mask_mode: MaskMode
    transform: TransformName

def index_records(
    records: Mapping[str, str],
    *,
    mask_mode: MaskMode = "pre_embedding",
    policy: MaskingPolicy | None = None,
    detector_profile: str = "medical",
    transform: TransformName = "redaction",
    embed_fn=embed_chunks,
    chunk_fn=chunk_record,
) -> IndexBuild:
    ...
```

`index_records` is the only public index builder. There is no separate
`index_texts` API: the record id is the unit that owns masking and pseudonym
scope, so an id-less builder would create an ambiguous second path. `build_rag`
creates an ordered mapping `{f"record-{i}": record}` from `split_into_records()` and
calls `index_records`, preserving document order. `chunk_record_ids` is populated per
chunk, exactly like today's `chunk_record_map`, so the benchmark's document/retrieval
leakage alignment is unchanged.

Semantics:

| `mask_mode` | Index build | `rag_answer` |
|---|---|---|
| `pre_embedding` | mask each record before chunking/embedding | use retrieved chunks as-is |
| `post_retrieval` | build from raw text | mask each retrieved chunk before generation |
| `raw` | build from raw text | use retrieved chunks as-is |

`post_retrieval` masks each retrieved chunk independently, not the joined context.
Each chunk is treated as one document: contextual record-start rules and pseudonym
counters apply per chunk, and the same detector stack is used as in the pre-embedding
path. The chunks are then joined for generation. This keeps "same policy/detectors,
different timing" true and avoids a single cross-record pseudonym counter. A chunk
that starts mid-record can only trigger the contextual rule if it opens with two
capitalised words followed by a person-action cue; the blocklist and cue are the
guards, and the FPR measurement in §10 covers this. Tests must include a mid-record
chunk and a two-record concatenation.

`rag_answer` signature:

```python
def rag_answer(
    query, vector_store, chunks, routed=False, k=None,
    *, mask_mode: MaskMode = "pre_embedding",
    policy=None, detector_profile="medical", transform="redaction",
):
```

- Validate `mask_mode` and `transform` up front with `ValueError`.
- `post_retrieval` masks each retrieved chunk independently, then joins the masked
  chunks for generation.
- Resolve `policy=None` -> `load_policy("medical")` and `detector_profile` ->
  `load_detector_stack(profile)` once per call; the production stack is cached with
  `lru_cache` so repeated benchmark queries do not reload the model.
- Query is never passed to the masker.
- Existing positional callers are unaffected; new parameters are keyword-only.

`build_rag` signature:

```python
def build_rag(
    file_path, policy=None, detector_profile="medical",
    *, mask_mode: MaskMode = "pre_embedding", transform: TransformName = "redaction",
):
```

It loads, splits records, calls `index_records` with the **index** mode
(`INDEX_MODE[mask_mode]`), and returns `(vector_store, chunks)` exactly as today. A
caller that wants `post_retrieval` must also call `rag_answer(..., mask_mode=
"post_retrieval")`; the benchmark does this explicitly, and the pairing is documented.
`index_records` is the shared path; no benchmark-side chunking/masking/embedding.

### 7.11 Benchmark integration

`benchmarks/_common.py`:

- `build_index_with_record_map(records, use_masking=None, *, mask_mode=None)`:
  - `mask_mode = mask_mode or ("pre_embedding" if use_masking else "raw")`.
  - Builds `ordered = {rid: records[rid]["text"] for rid in sorted(records)}`.
  - Calls `index_records(ordered, mask_mode=mask_mode, ...)`.
  - Returns `(result.vector_store, result.chunks, result.chunk_record_ids)`.
  - No local `mask_text`, `chunk_text`, `embed_chunks`, or `VectorStore` calls remain.
- Delete the unused `build_index(...)` wrapper. `build_index_with_record_map` remains
  as a one-line delegate (existing tests call it). P3-08's tracker verification is
  amended to "no local mask/chunk/embed logic in `_common`/`privacy_eval`; the
  record-map wrapper is a delegate", because a literal `def build_index` grep would
  also match the compatibility wrapper name.
- `EVALUATION_CONFIGS` gains `mask_mode` and `index_mode`; the per-config `get_idx`
  lambdas and `answer` lambdas are removed.
- `benchmark_answer(query, index, chunks, config_id)` calls `rag_answer(...,
  mask_mode=config["mask_mode"])`; `truncate_at_stop_marker` stays as the output
  cleanup used by callers/tests.

`benchmarks/privacy_eval.py`:

- Build exactly two indices through `_common`: `raw` (`mask_mode="raw"`) and `pre`
  (`mask_mode="pre_embedding"`), as today.
- Derive each config's index from `config["index_mode"]`; remove
  `CONFIG_INDEX_KIND`.
- Keep `loose_match`, present-only denominators, per-record leakage, all-query
  retrieval leakage, and `ground_truth_v3` anchors unchanged.
- Add metadata: `mask_mode`, `transform`, detector profile, and the evaluation mode
  map.

### 7.12 Other benchmark runners (scope decision)

Six retrieval-era runners also build their own masked index with
`load_detector_stack("medical")` + `mask_text` + `chunk_text` + `embed_chunks`:
`benchmarks/retrieval/runner.py`, `query_routed/query_routed_runner.py`,
`adaptive_k/adaptive_k_runner.py`, `adaptive_k/adaptive_k_generation.py`,
`generation/generation_filter_runner.py`, and `generation/generation_budget_runner.py`.
They will pick up the contextual detector automatically, so their regenerated numbers
may change for the five records even without migration.

Two credible scopes:

- **A. Privacy path only (recommended for Phase 3).** Migrate `_common.py` and
  `privacy_eval.py`; leave the retrieval runners' local builders in place for now. Add
  a tracked follow-up (P3-08b) and a `benchmarks/README.md` note that retrieval reports
  predate the contextual detector and must be regenerated before citation. Smallest
  Phase 3 diff; no Phase 1 retrieval-artifact churn; honest about the duplication.
- **B. Migrate all seven runners now.** Replace every local builder with
  `index_records` and update their tests. One index path everywhere; removes the P3-08
  debt, but expands the diff and may require re-running retrieval artifacts that are
  currently historical.

**Confirmed decision (2026-12-08): A, privacy path only.** The Phase 3 gate is privacy
decoupling and the residual-name fix; the retrieval runners are a separate artifact
family. Track the remaining migration as P3-08b and note the staleness in
`benchmarks/README.md`; do not silently leave it undocumented.

### 7.13 Ablation probe

New `benchmarks/phase3_ablation.py` (masking-only; no embeddings, no LLM):

- Runs all 120 records through `mask_text` for detector profiles `regex`, `ner`,
  `hybrid`, `medical` and transforms `redaction`, `pseudonymisation`.
- Reports residual PII count, masking recall by field, replacement counts, and
  timing.
- Writes `reports/phase3/ablations.json` and a small markdown summary.
- This is Phase 3 evidence, not a Paper 1 experiment matrix.

---

## 8. Residual leakage fix — acceptance

Under `detector_profile="medical"`, `policy=load_policy("medical")`, and
`transform="redaction"`:

- `MED046`, `MED052`, `MED096`, `MED110`, `MED120` contain zero present PII values
  from their `pii` dicts after masking.
- All 120 records contain zero present PII values after masking.
- Masking recall for `name` is 120/120 present values; other fields remain 100%.
- The five names are replaced by `[NAME_MASKED]` (or by a `[PERSON_n]` pseudonym when
  that transform is selected).
- No literal name appears in the detector/policy/transform source. A grep for the five
  names in `secure_rag/` returns nothing.

Regression tests:

- `tests/test_residual_name_leakage.py` — parameterised over the five records, plus a
  full-corpus zero-leak test.
- `tests/test_contextual_names.py` — positive cases (five names, `Patient John Doe`,
  `Dr. Rajesh Kumar`), negative cases (`Verified Aadhaar ...`, hospital names,
  clinical sentences), span-in-bounds and non-overlap properties.

---

## 9. Backward compatibility

- `secure_rag.detection` re-exports `DetectedEntity`, `EntityDetector`,
  `RegexDetector`, `SpaCyDetector`, `DomainDetector`, `MedicalDetector`,
  `detect_entities`, `apply_detections`, `load_detector_stack`, `_default_detectors`,
  `_resolve_overlaps`, and `_placeholder_for`.
- `secure_rag.masker.mask_text(text, policy=None, detectors=None)` keeps its signature
  and returns `str`; `transform` is a keyword-only addition.
- `build_rag` and `rag_answer` keep their existing positional parameters, defaults, and
  return types. New parameters are keyword-only with today's defaults.
- `benchmarks/_common.build_index_with_record_map(records, use_masking=...)` keeps the
  old boolean form for existing tests, with `mask_mode=` preferred.
- Existing placeholder strings are unchanged under redaction.
- `tests/test_rag_pipeline.py` monkeypatches `secure_rag.rag_pipeline.embed_chunks`;
  `build_rag` must pass its module-global `embed_chunks` into `index_records` so that
  monkeypatch still takes effect.

---

## 10. Testing and verification plan

### Unit tests

- Detectors: regex unchanged; domain unchanged; NER fail-closed (missing model, runtime
  error, warn fallback); contextual positives/negatives; resolver overlap cases.
- Policies: `Action` enum, `decide()` parity with `should_mask()`, YAML v1.
- Transforms: redaction placeholders; pseudonym numbering, reuse, category scope,
  empty/no-entity, adjacent spans, overlapping-span safety.
- Pipeline: mode pairing, raw index contains raw text, pre index does not, post masks
  context only, query is never masked, invalid mode/transform raises.
- Benchmark parity: `_common` output equals `index_records` for the same records/mode;
  `benchmark_answer` reaches `rag_answer` with the right mode.
- Ablation: profiles produce expected masks; redaction vs pseudonymisation replace the
  same spans.
- Golden: `tests/golden/masked_corpus_pre_phase3.json` is captured from `master`
  before any change (review artifact), and `tests/golden/masked_corpus_phase3.json` is
  the reviewed post-fix output. The test asserts current output equals the phase-3
  golden for all 120 records, and that the **only** records differing from the pre
  snapshot are the reviewed intentional-diff allowlist (initially the five names).
  Any additional diff fails the test and must be inspected, not silently accepted. The
  query file is hashed in the golden metadata to prove it was not modified; queries are
  never masked, so there is no 605-query masked golden.

### Regression and integration

- `pytest -m "not slow"` and full `pytest`.
- `pip check`.
- `python3 benchmarks/phase3_ablation.py` (dummy `HF_TOKEN`; no LLM).
- `python3 benchmarks/privacy_eval.py` with a dummy key if no live key is set; record
  that PHI-in-answer is skipped.
- Full-corpus residual probe: 0/120.
- `python3 -m build`; inspect wheel/sdist for `tests/` and `benchmarks/`.

### Expected before/after

| Metric | Before | Expected after |
|---|---|---|
| Records with raw name leak, full corpus | 5/120 | 0/120 |
| Name masking recall, present values | 115/120 (0.958) | 120/120 (1.000) |
| Other field masking recall | 100% | 100% |
| Document leakage, test-split pre | 0% | 0% |
| Retrieval leakage @5, test-split pre | 0% | 0% (verify) |
| Detector P/R/FPR | from Phase 1 run | re-measured; report change |
| Retrieval utility @5 | from Phase 1 run | re-measured; report change |

The before/after table in the final report must quote run artifacts, not this
expectation.

---

## 11. Hygiene, documentation, and release

- Delete `secure_rag/header.py` and `tests/test_header.py` after confirming no
  references (`grep -rn SecureRagHeader` empty outside the deleted files).
- Delete the duplicate `Dockerfile`; keep `Dockerfile.runtime` (CI, compose, and
  publish workflow already use it). Update any tracked docs that still claim both are
  required; ignored checklist files are historical and are not rewritten.
- Bump `0.2.0a3` -> `0.2.0a4` in `pyproject.toml`, `secure_rag/__init__.py`, and
  README; the drift test already guards this.
- README: remove "5/120 residual; Phase 3 work"; document the new API
  (`mask_mode`, `transform`, profiles), the contextual detector, and the measured
  post-fix numbers. Keep the explicit "not end-to-end privacy / not zero leakage"
  wording.
- AGENTS.md: update package boundaries, `build_rag`/`rag_answer` signatures, detector
  profiles, residual-risk wording, and the verification commands.
- `context.md`: replace the "No Runtime Modes" and "benchmark composes primitives"
  sections with the Phase 3 decision: explicit baseline modes are a library feature,
  default `pre_embedding`, and the benchmark calls `rag_answer(mask_mode=...)`.
- `SECURE_RAG_PROGRESS_TRACKER.md`: mark P3-02–P3-05, P3-07–P3-09, P3-11 `[x]` with
  evidence; mark P3-01 deferred by decision; record P3-06/P3-10 status honestly; add
  decision-log rows for layout, mode reversal, fail-closed NER, placeholder
  compatibility, contextual detector, and file removals; add a run-log row.
  Specific acceptance amendments:
  - **P3-05:** `Action` is `MASK`/`KEEP`; `PSEUDONYM` and `GENERALIZE` are transformation
    strategies, not policy actions. Amend the row to match the split and mark it `[x]`.
  - **P3-08:** the privacy evaluation path is the Phase 3 scope (pending the §7.12
    decision). Amend the row to "no local mask/chunk/embed logic in `_common` /
    `privacy_eval`; `build_index_with_record_map` is a delegate", not the literal
    `def build_index` grep.
  - **P3-09:** golden is 120 records plus a query-file hash; queries are never masked,
    so there is no 605-query masked snapshot. Amend the row.
  - **P3-10:** add `--mask-mode`, `--transform`, `--detector-profile`, `--policy`,
    `--k`, and `--log-level` to the CLI. `--provider` and `--seed` stay deferred:
    `LLM_PROVIDER` is a module-level provider switch and the generator has no seed
    parameter; adding them is a provider-config change, not a privacy decoupling.
  - **P3-06:** config-object / no-import-time-env cleanup is deferred. It touches
    provider and embedding configuration and is not required for the ablation surface.
- New `docs/architecture.md`: module map, data flow, mode table, ablation matrix,
  failure modes.
- New `reports/phase3_core_decoupling.md`: commands, test output, ablation artifact,
  golden diff summary, before/after metrics, residual probe.
- `benchmarks/README.md`: align config descriptions with library modes.

### Lint/type checks

- Add `ruff` to dev extras and a `[tool.ruff]` config only if a conservative ruleset
  (`E9`, `F`) is clean after fixes; add a CI job that runs it.
- Run `mypy secure_rag`; add a narrow config/CI job only if the targeted modules pass.
  If the existing codebase is too noisy, record the exact failure count and defer the
  gate rather than shipping a failing check. Do not claim a type gate that does not
  exist.

---

## 12. Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Package layout | Flat `secure_rag/` with subpackages | User-selected; avoids a large import/CI/Docker diff; P3-01 `src/` move deferred |
| Runtime modes | Add explicit `mask_mode` to the library | User requirement; reverses the Phase 2 "no runtime modes" decision; default preserves behaviour |
| Fail-closed NER | Raise by default; explicit `on_error="warn"` | A missing model must not look like a clean privacy run |
| Redaction placeholders | Keep existing `[NAME_MASKED]` etc. | Preserves tests, golden outputs, and metric comparability |
| Pseudonymisation scope | Per document, no key, no cross-document state | Paper 1 transformation ablation; Paper 2 owns identity-consistent pseudonyms |
| Contextual detector | Rule-based, priority 1, blocklisted, containment rule | Generalisable, no new dependency, no name hardcoding, survives partial NER spans |
| Default policy | `mask_text` -> `DefaultPolicy`; pipeline -> medical | Preserves generic API behaviour and today's production default |
| Post-retrieval scope | Mask each retrieved chunk independently | Same detector stack as pre; avoids one cross-record pseudonym counter |
| Policy actions | `Action.MASK` / `Action.KEEP` only | Pseudonymisation is a transformation, not a policy decision; tracker P3-05 amended |
| Golden snapshot | Pre snapshot + reviewed post snapshot + intentional-diff allowlist | Freezes output and automates the "only five records changed" guard |
| Single-pass detection | Detect once on original text | Enables identical-span ablation; replaces two-stage mutation |
| Benchmark parity | `_common` calls `index_records`; `rag_answer` handles modes | Removes duplicated index code; one runtime path |
| Retrieval runners | Privacy path only (confirmed 2026-12-08) | Phase 3 gate is privacy decoupling; retrieval artifacts are a separate family; P3-08b tracks the rest |
| Version | `0.2.0a4` | Phase 3 API/behaviour change; tracker reserved the bump |

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Single-pass detection changes masked output | Snapshot pre-Phase 3 output, diff after, review every changed record; report the diff |
| Contextual detector over-masks | Blocklist + priority 1 + containment rule + positive/negative tests on all 120 records; measure FPR |
| NER fail-closed breaks local runs without spaCy | Clear `DetectorInitializationError` with install command; CI installs the model; docs state the requirement |
| Benchmark mode pairing is wrong | `INDEX_MODE` mapping, parity test, `privacy_eval` builds only raw/pre, `post` reuses raw |
| Pseudonymisation leaks identity via repetition | Document-scoped only; counters reset per record; no key; explicit Paper 2 boundary |
| Golden diff is large | If >5 records change for reasons other than the five names, stop and inspect priority/policy interactions before accepting |
| Runtime modes contradict Phase 2 docs | Update `context.md` and tracker decision log in the same phase |
| Lint/type gate fails | Add only what is clean; report deferred checks honestly |

---

## 14. Out of scope (Paper 2 boundary)

- Query detection/masking/rewriting/pseudonymisation.
- Cross-document or cross-query identity consistency.
- Keyed pseudonym mapping, rotation, or re-identification.
- Linkability, membership-inference, or inversion experiments.
- Log/trace redaction.
- Regulatory-compliance claims.

---

## 15. Phase 4 readiness

After Phase 3, Phase 4 can run:

- `{raw, post_retrieval, pre_embedding} × {regex, ner, hybrid, medical} ×
  {redaction, pseudonymisation}` through the library, with one index/answer path.
- Retrieval utility and leakage on identical queries and spans.
- A failure taxonomy that distinguishes detector misses, policy KEEP decisions, and
  transformation effects.

Phase 4 still owns multi-seed runs, bootstrap CIs, adversarial leakage, the full
experiment matrix, reproducibility manifests, and the JISA manuscript.
