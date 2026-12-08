[![Download from TestPyPI](https://img.shields.io/badge/TestPyPI-secure--rag-blue)](https://test.pypi.org/project/secure-rag/)

# Secure RAG

> **Warning**
> Secure RAG is an **experimental research alpha** (`0.2.0a4`).
> It is intended for privacy-aware RAG experimentation and benchmarking, not production, clinical, or regulated-data use.

**Secure RAG** is a privacy-aware Retrieval-Augmented Generation framework for local document intelligence.

Its research focus is **pre-embedding, document-side protection**: sensitive entities are detected and masked **before chunking, embedding, and vector indexing**, so the retrieval index is built from masked text instead of raw document text.

This is **not** an end-to-end privacy system. Queries are currently processed raw, application logs and traces are not redacted, and no differential-privacy or regulatory-compliance guarantee is claimed. The measured privacy-utility trade-off, including known residual leakage, is documented below and in [`benchmarks/README.md`](benchmarks/README.md).

---

## What is protected — and what is not

| Surface | Current behaviour |
|---|---|
| Document text at index build | Masked in the default `pre_embedding` mode; `raw`/`post_retrieval` deliberately index raw text for baselines |
| Vector index contents | Built from masked chunks in `pre_embedding`; residual PII is measured, not assumed absent |
| Incoming query | **Not masked**; embedded and sent to the generator as written |
| Retrieved context | Returned as-is in `raw` and `pre_embedding`; `post_retrieval` masks each retrieved chunk before generation |
| Application logs / traces | **Not automatically redacted** |
| Differential privacy, HIPAA, DPDP, GDPR | **Not claimed or implemented** |

"Masked" means detected spans are replaced with placeholders (or pseudonyms). It does not mean every sensitive string is guaranteed to be removed: detector recall depends on the configured policy, regex rules, the spaCy NER model, and the contextual fallback. On the bundled synthetic medical corpus, the production `medical` profile removes all **960 present PII values across 120 records** in the masking-only probe (`reports/phase3/ablations.json`). That is a corpus-specific measurement, not a "zero leakage" guarantee; see [Known residual risk](#known-residual-risk).

---

## Features

- Pre-embedding document masking with configurable policy and detector profile
- Support for `.txt` and `.pdf` inputs
- FAISS-backed semantic retrieval
- Streaming answer generation
- Lazy loading for embedding and API clients
- Packaged Python API and CLI entry point
- Research-oriented architecture for privacy-aware RAG experiments

---

## Architecture

Secure RAG follows a document-side privacy pipeline:

1. Load a local document from `.txt` or `.pdf`
2. Parse, validate, and clean input
3. Split the document into records
4. When `mask_mode="pre_embedding"` (the default), detect sensitive spans and apply the configured transformation to each record **before chunking**
5. Split masked records into overlapping chunks
6. Convert chunks into embeddings
7. Index embeddings in FAISS
8. Retrieve relevant chunks using the raw user query (the query is never masked)
9. Stream the grounded response back to the caller

The contribution under evaluation is step 4: the index is built from masked text. `raw` and `post_retrieval` build the same raw index for controlled comparison; only `post_retrieval` masks retrieved context at answer time. Steps 8–9 are not privacy-protected in the default `pre_embedding` mode; see the table above.

---

## Privacy design

### Document-side protection

- `mask_mode="pre_embedding"` (the default) detects and transforms sensitive spans inside `build_rag()` before chunking and embedding.
- `mask_mode="post_retrieval"` builds a raw index and masks each retrieved chunk before generation; `mask_mode="raw"` builds the same raw index without answer-time masking.
- The query is never detected, masked, or rewritten in any mode.
- Masking is policy-driven: the default `medical` policy combines regex detectors, domain terms, spaCy NER, and a contextual name detector, then resolves overlapping spans.
- `transform` selects redaction (`[NAME_MASKED]`) or document-scoped sequential pseudonymisation (`[PERSON_1]`). Pseudonymisation keeps repeated mentions consistent within one document but stores no key and shares no identity across documents.

### Out of scope for this release

- **Query-side privacy.** Queries are not detected, masked, rewritten, or
  pseudonymised before embedding or generation. This belongs to the second
  paper and is deferred to Phases 5–6.
- **Log and trace redaction.** The library does not scrub logs, exception
  messages, debug output, or the provider request payload.
- **Answer-time protection by default.** `post_retrieval` is an explicit,
  non-default mode. It protects retrieved context, not the query, logs, or the
  provider payload.
- **Formal guarantees.** No differential privacy, membership-inference bound,
  HIPAA/DPDP/GDPR compliance, or "zero leakage" claim is made. Report measured
  rates and failure modes instead.

### Known residual risk

The synthetic medical corpus is small and controlled. The production `medical`
profile removes all 960 present PII values across the 120 records in the
masking-only probe, including the five names (`MED046`, `MED052`, `MED096`,
`MED110`, `MED120`) that `en_core_web_sm` does not tag as `PERSON`; the
contextual name detector supplies those spans. This is not a proof of absence:

- Detector recall depends on the model, policy, and text format.
- Leakage checks use normalization and loose matching, so a value reformatted
  upstream may evade a string-based check.
- Queries, logs, traces, exception text, and provider payloads are outside the
  document-side protection boundary.

Treat reported leakage as a measured lower bound on residual risk, not a proof
of absence.

---

## Known limitations

- Experimental research framework; not production-ready.
- Query-side protection is absent, so identity-based queries can fail when raw
  names do not align with masked indexed content.
- Detector recall and precision remain imperfect. The contextual name detector
  is heuristic, and policy-driven over-masking of organizations and dates is
  counted in the detector false-positive rate.
- Per-label detector attribution is approximate because canonical labels
  collapse detector labels; MRN shows 0% per-label recall even though
  value-level masking recall is 100%.
- Measured false positives include policy-driven over-masking of organizations
  and dates that are not in the synthetic `pii` dictionary.
- Some LLM backends may echo prompt structure or use outside knowledge despite
  grounding instructions.
- Output quality depends significantly on the configured model provider.
- Local setup requires the spaCy model `en_core_web_sm`.

---

## Installation

Secure RAG requires **Python 3.10+**.

### From TestPyPI

```bash
pip install -i https://test.pypi.org/simple/ secure-rag
```

### Local development

```bash
pip install -e ".[dev]"
```

### Additional setup

Install the spaCy model used by the NER detector:

```bash
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

Depending on the backend you use, you may also need:

- `HF_API_KEY` when `LLM_PROVIDER=hf` (the default provider when unset is
  `ollama`)
- `HF_TOKEN` for authenticated embedding-model downloads
- `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=llama3.2` for local inference
- `SPACY_MODEL` to override `en_core_web_sm`

---

## Docker

Secure RAG includes a Docker Compose setup.

**Project structure:**

```
data/
└── sample_patient_data.txt
```

The `data/` directory is mounted into the container at `/data`. Any supported
document placed there is accessible to the CLI.

**Quick start:**

```bash
# Build the image and start an interactive CLI session
docker compose run --rm secure-rag
```

The first run builds the image, installs dependencies, and bakes in the spaCy
model. Subsequent runs reuse the image.

> `docker compose run --rm secure-rag` is the recommended way to interact with
> the CLI. It attaches to your terminal, handles stdin and signals correctly,
> and removes the container after exit.

**Changing the input document:**

Set `RAG_INPUT_FILE` in `.env` to a filename inside `data/`:

```
RAG_INPUT_FILE=my_own_document.txt
```

**Using a local Ollama instance:**

```bash
docker compose --profile ollama up
```

Set `LLM_PROVIDER=ollama` in `.env` to use it.

**Notes:**

- `en_core_web_sm` is baked into the image.
- `all-MiniLM-L6-v2` downloads on first use and is cached in the container.
- Environment variables are loaded from `.env` automatically.

---

## Usage

### Python API

```python
from secure_rag import build_rag, rag_answer

vector_store, chunks = build_rag("test_data.txt")
answer = "".join(rag_answer("what treatment is given for chest pain?", vector_store, chunks))
print(answer)
```

Signatures:

```python
build_rag(
    file_path, policy=None, detector_profile="medical",
    *, mask_mode="pre_embedding", transform="redaction",
)
rag_answer(
    query, vector_store, chunks, routed=False, k=None,
    *, mask_mode="pre_embedding", policy=None, detector_profile="medical",
    transform="redaction",
)  # yields str
```

- `policy` accepts a built-in policy name (`"default"`, `"medical"`,
  `"enterprise"`) or a path to a policy YAML file; `None` loads `"medical"`.
- `detector_profile` selects a detector stack: `"medical"` (default; regex +
  domain + spaCy + contextual names), `"hybrid"` (regex + spaCy + contextual),
  `"regex"`, `"ner"`, or `"domain"`.
- `mask_mode` selects the privacy configuration:
  - `"pre_embedding"` (default): mask before chunking/embedding.
  - `"post_retrieval"`: build a raw index, then mask each retrieved chunk before
    generation.
  - `"raw"`: no masking (baseline only).
- `transform` selects `"redaction"` (default) or `"pseudonymisation"`.
- Pass the same `mask_mode` to `build_rag()` and `rag_answer()`.
  `post_retrieval` and `raw` share one raw index; only the answer-time step
  differs.
- `routed=True` selects `k=2` for single-record queries and `k=20` for
  aggregate queries. `k` is a research-only override, also exposed on the CLI.
- Masking is not optional in the default `pre_embedding` path: the Python API
  applies the configured policy before chunking.
- Detector failures are fail-closed by default: a missing spaCy model raises
  `DetectorInitializationError`, and a runtime NER failure raises
  `DetectorRuntimeError`. Constructing `SpaCyDetector(on_error="warn")` opts
  into logging and continuing with no NER spans for that call.

### CLI

```bash
secure-rag test_data.txt
secure-rag test_data.txt --routed
secure-rag test_data.txt --mask-mode pre_embedding --transform redaction
secure-rag test_data.txt --mask-mode post_retrieval --k 3 --log-level INFO
```

Available privacy flags: `--mask-mode`, `--transform`, `--detector-profile`,
`--policy`, `--k`, and `--log-level`. `--provider` and `--seed` are not
implemented yet. The query is never masked by the CLI.

---

## Research evaluation

The repository includes a privacy benchmark harness:

```bash
python3 benchmarks/privacy_eval.py
```

The harness compares exactly three **evaluation configurations** and drives
them through the library pipeline with explicit `mask_mode` values:

- **Baseline A — raw** (`mask_mode="raw"`): no masking during indexing, retrieval, or generation
- **Baseline B — post-retrieval** (`mask_mode="post_retrieval"`): raw index, retrieved chunks masked immediately before generation
- **Secure RAG — pre-embedding** (`mask_mode="pre_embedding"`): masking before chunking and embedding (the shipped pipeline)

It builds exactly two indices: one raw index shared by Baselines A and B, and
one pre-masked index for Secure RAG.

Metrics:

- Document leakage (per record, present values only)
- Retrieval leakage (all queries, `k=5`)
- Masking recall (present values only)
- Detector precision / recall / false-positive rate (character spans)
- Retrieval utility (Recall, Precision, MRR, nDCG at `k=1,3,5,10`)
- PHI in answers (requires a live `HF_API_KEY`; skipped otherwise)

### Phase 3 detector and transformation ablations

`python3 benchmarks/phase3_ablation.py` runs every record through the masking
layer for each detector profile and transformation (no embeddings and no LLM)
and writes `reports/phase3/ablations.{json,md}`. On the 120-record corpus with
the medical policy and 960 present PII values:

| Detector profile | Transform | Records with residual PII | Masking recall |
|---|---|---|---|
| `regex` | redaction / pseudonymisation | 120 | 87.5% |
| `ner` | redaction / pseudonymisation | 120 | 50.3% |
| `hybrid` | redaction / pseudonymisation | 0 | 100% |
| `medical` | redaction / pseudonymisation | 0 | 100% |

These are masking-only measurements: they establish that detection removed the
present PII values before embedding, not that the end-to-end system is private.

### Phase 1 results (synthetic medical benchmark)

| Measurement | Raw / Post | Pre (Secure RAG) |
|---|---|---|
| Document leakage, 20-record test split | 100% | 0% |
| Retrieval leakage @5, all queries | 100% | 0% |
| Masking recall, 124 present values | — | 100% |
| Retrieval Hit@5, 120 records / 605 queries | 84.46% | 74.55% |
| Retrieval nDCG@5 | 64.16% | 57.42% |

These are synthetic-dataset measurements, not a guarantee of the same rates on
real records. They predate the Phase 3 single-pass masking refactor:
placeholder text changed for 88 records because field labels such as `Aadhaar`,
`PAN`, `DOB`, and `MRN` are no longer re-masked as `[ORG_MASKED]`. Re-measure
retrieval utility in Phase 4 before citing the utility rows. Read the caveats
before citing any number:

- **Lexical saturation at `@1`.** Anchored MED utility queries are close to the
  source record, so every configuration scores `0.900` at `@1`; the masking gap
  is only visible at `@3`–`@5` (nDCG@3 `0.9595 → 0.9553` for the 20-record test
  split). Do not report `@1` as evidence that masking is free.
- **Approximate per-label attribution.** Canonical labels collapse detector
  labels, and a value detected under another label counts as a false negative
  for its field. MRN consequently reports 0% per-label recall despite 100%
  value-level masking recall.
- **Policy-driven over-masking in FPR.** The overall detector FPR of 6.6%
  includes masking of organizations and dates that are not in the synthetic
  `pii` dictionary, so it mixes genuine errors with intentional conservatism.
- **Test-split-only privacy utility.** The privacy harness evaluates the
  20-record test split. The 0% pre-masking leakage on that split does not cover
  the full-corpus masking probe reported above.
- **PHI-in-answer needs a key.** The full traversal is implemented and tested,
  but the live rate was not measured locally; do not report it without a
  recorded run.
- **Single-pass masking.** Detection and transformation now run in one pass on
  the original text, so span metrics and masking recall share the same pass.

See [`reports/phase1_eval_harness_repair.md`](reports/phase1_eval_harness_repair.md)
for the full before/after comparison and reproduction commands.

---

## Disclaimer

Secure RAG is a research framework for studying privacy-preserving
retrieval-augmented generation. It is not intended for medical decision-making,
clinical deployment, or production handling of regulated sensitive data.
