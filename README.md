[![TestPyPI (older releases only)](https://img.shields.io/badge/TestPyPI-older%20releases-blue)](https://test.pypi.org/project/secure-rag/)

# Secure RAG

> **Warning**
> Secure RAG is an **experimental research alpha** (`0.2.0a4`).
> It is intended for privacy-aware RAG experimentation and benchmarking, not production, clinical, or regulated-data use.

**Secure RAG** is a privacy-aware Retrieval-Augmented Generation framework for local document intelligence.

Its research focus is **pre-embedding, document-side protection**: sensitive entities are detected and masked **before chunking, embedding, and vector indexing**, so the retrieval index is built from masked text instead of raw document text.

This is **not** an end-to-end privacy system. Queries are currently processed raw, application logs and traces are not redacted, and no differential-privacy or regulatory-compliance guarantee is claimed. The measured privacy-utility trade-off, including known residual leakage, is documented below and in [`benchmarks/README.md`](benchmarks/README.md).

---

## Demo

[Watch the Secure-RAG terminal demo (docs/assets/video.mov)](docs/assets/video.mov)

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

"Masked" means detected spans are replaced with placeholders (or pseudonyms). It does not mean every sensitive string is guaranteed to be removed: detector recall depends on the configured policy, regex rules, the spaCy NER model, and the contextual fallback. On the bundled synthetic medical corpus (`benchmarks/dataset.jsonl`: 120 records and 960 non-empty `pii` field entries, of which **728 values actually appear in the raw text** and 232 are absent fields), the production `medical` profile removes all **728/728 present PII values** in the present-only masking evaluation (`reports/jisa_v2/iter1_presidio_comparison.md`; the phase-3 ablation probe reports 960/960 in `reports/phase3/ablations.json` because it counts absent fields as masked). That is a corpus-specific measurement, not a "zero leakage" guarantee; see [Known residual risk](#known-residual-risk).

---

## Features

- Pre-embedding document masking with configurable policy and detector profile
- Support for `.txt` and `.pdf` inputs
- FAISS-backed semantic retrieval
- Streaming provider answer generation (`rag_answer()` buffers the provider stream and yields a single string; the CLI animates it as tokens)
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
9. Generate the grounded response from the provider stream; `rag_answer()` joins the stream internally and yields a single string, and the CLI simulates incremental token display from it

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

The synthetic medical corpus is small and controlled. `benchmarks/dataset.jsonl`
contains 120 records and 960 non-empty `pii` field entries, of which 728 values
actually appear in the raw text (232 are absent fields). The production
`medical` profile removes all **728/728 present PII values** in the present-only
masking evaluation, including the five names (`MED046`, `MED052`, `MED096`,
`MED110`, `MED120`) that `en_core_web_sm` does not tag as `PERSON`; the
contextual name detector supplies those spans. The phase-3 ablation probe
reports 960/960 because it counts absent fields as masked. This is not a proof
of absence:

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

### From TestPyPI (older releases only)

TestPyPI currently hosts only `0.1.0`, `0.1.1` (latest), and `0.2.0a1`
(pre-release, requires `--pre`). The repository package version is `0.2.0a4`,
so the command below installs `0.1.1`, **not** `0.2.0a4`:

```bash
pip install -i https://test.pypi.org/simple/ secure-rag
```

### From source (`0.2.0a4`)

```bash
# From the repository root
pip install .

# Or directly from the release tag
pip install "git+https://github.com/atharva-patill/secure-rag.git@release/secure-rag-v2.2"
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

On a fresh clone, create `.env` from the checked-in example first. `docker-compose.yml`
loads it via `env_file` and passes `/data/${RAG_INPUT_FILE}` to the CLI:

```bash
cp .env.example .env
# Then set RAG_INPUT_FILE and provider credentials in .env (or switch
# LLM_PROVIDER=ollama for local inference).
```

Then build the image and start an interactive CLI session:

```bash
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
- `all-MiniLM-L6-v2` downloads on first use and is cached inside the container
  filesystem. Because the recommended `docker compose run --rm` removes the
  container after exit, that cache is discarded and the model is downloaded
  again on each run. The shipped `docker-compose.yml` defines no cache volume;
  to persist it, add a named volume for `/home/appuser/.cache/huggingface` in a
  local `docker-compose.override.yml`:

  ```yaml
  services:
    secure-rag:
      volumes:
        - hf_cache:/home/appuser/.cache/huggingface
  volumes:
    hf_cache:
  ```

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
and writes `reports/phase3/ablations.{json,md}`. On `benchmarks/dataset.jsonl`
(120 records; 960 non-empty `pii` field entries, of which 728 values actually
appear in the raw text and 232 are absent fields), with the medical policy:

| Detector profile | Transform | Records with residual PII | Present values masked | Present-only masking recall |
|---|---|---:|---:|---:|
| `regex` | redaction / pseudonymisation | 120 | 608 / 728 | 83.5% |
| `ner` | redaction / pseudonymisation | 120 | 251 / 728 | 34.5% |
| `hybrid` | redaction / pseudonymisation | 0 | 728 / 728 | 100% |
| `medical` | redaction / pseudonymisation | 0 | 728 / 728 | 100% |

The phase-3 JSON reports denominators of 960 because its probe counts absent
fields as masked. Masking recall here uses present-only values, matching
[`reports/jisa_v2/iter1_presidio_comparison.md`](reports/jisa_v2/iter1_presidio_comparison.md):

> Masking recall and residual-leak records use present-only PII values (720 on
> the JISA v1 corpus; 728 on `benchmarks/dataset.jsonl`), not the 960 field
> entries reported by the phase-3 ablation probe which counts absent fields as
> masked.

The 720 denominator is the separate JISA v1 `data/sample_patient_data.txt`
corpus, not the canonical `benchmarks/dataset.jsonl` corpus. These are
masking-only measurements: they establish that detection removed the present
PII values before embedding, not that the end-to-end system is private.

### JISA Paper 1 evaluation (synthetic medical benchmark)

The unified Phase 3 pipeline was re-measured on all 120 records and 605 v3
queries over three declared record-order seeds. At `k=5`, mean retrieval
metrics were:

| Configuration | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Raw | 0.837 | 0.176 | 0.577 | 0.642 |
| Post-retrieval masking | 0.837 | 0.176 | 0.577 | 0.642 |
| Pre-embedding redaction | 0.741 | 0.156 | 0.523 | 0.577 |
| Pre-embedding document-scoped pseudonymisation | 0.726 | 0.153 | 0.508 | 0.562 |

The seeds yield identical scores because record order does not change the
nearest-neighbor results for this corpus; all per-seed rows are retained. The
attacker evaluation found 720 residual values across 120 raw-index records and
none in the pre-embedding index. Across 1,325 canonical plus targeted retrieval
probes, PII appeared in raw contexts and not in masked post-retrieval or
pre-embedding contexts. These are corpus-specific measurements. The complete
tables, JSON/CSV artifacts, data hashes, seed manifest, attack interpretation,
and exact runtime/storage measures are in [`reports/jisa_v1/`](reports/jisa_v1/).
Run `bash scripts/reproduce_jisa.sh` to regenerate them.

The corpus is synthetic. These measurements support claims about
pre-embedding, document-side protection and the measured privacy–utility
trade-off only. The configured answer provider failed its availability
threshold during the live PHI-in-answer run, so no answer-leakage rate is
reported. Its attempted, successful, and failed query counts are recorded in
the bundle. Those 300 failed attempts remain the frozen JISA v1 result; JISA v2
Iteration 3 below reports a separate live 300-query evaluation with a
functioning provider. See the bundle README for measurement limits and table
mapping.

### JISA v2 evaluations

The frozen JISA v2 artifacts are in [`reports/jisa_v2/`](reports/jisa_v2/) and
hashed in [`reports/jisa_v2/SHA256SUMS`](reports/jisa_v2/SHA256SUMS). All
measurements remain **pre-embedding, document-side protection only**: queries
are never masked, and no query-side privacy, log/trace redaction, differential
privacy, or HIPAA/DPDP/GDPR compliance guarantee is claimed. Every number is
corpus-specific on synthetic data.

#### Iteration 1 — Presidio comparison

Full tables and method notes: [`reports/jisa_v2/iter1_presidio_comparison.md`](reports/jisa_v2/iter1_presidio_comparison.md)
(JSON: [`iter1_presidio_comparison.json`](reports/jisa_v2/iter1_presidio_comparison.json)).
This compares Secure-RAG (`policy=medical`, `detector_profile=medical`,
`transform=redaction`) with Presidio `2.2.366` (default recognizer registry,
context enhancer, and thresholds with `en_core_web_sm`) on the 120-record JISA
v1 corpus (`720` present PII values) and cross-checks the canonical
`benchmarks/dataset.jsonl` corpus (`728` present PII values), over seeds
42/43/44 at `K=5` with `all-MiniLM-L6-v2`.

Masking quality (present-only values):

| Corpus | System | Masked / present | Masking recall | Residual-leak records |
|---|---|---:|---:|---:|
| `data/sample_patient_data.txt` | Secure-RAG (Medical) | 720 / 720 | 1.0000 | 0 / 120 |
| `data/sample_patient_data.txt` | Presidio (Default) | 482 / 720 | 0.6694 | 120 / 120 |
| `benchmarks/dataset.jsonl` | Secure-RAG (Medical) | 728 / 728 | 1.0000 | 0 / 120 |
| `benchmarks/dataset.jsonl` | Presidio (Default) | 477 / 728 | 0.6552 | 120 / 120 |

Mean retrieval utility at `K=5` across seeds 42–44:

| Configuration | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Raw | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| Post-retrieval | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| Pre-embedding (Secure-RAG Medical) | 0.7406 | 0.1564 | 0.5228 | 0.5772 |
| Pre-embedding (Presidio Default) | 0.7047 | 0.1484 | 0.4883 | 0.5412 |

Threat-model leakage matrix (`1,325` retrieval probes = 605 canonical queries +
720 targeted entity probes, top-K = 5):

| Configuration | Residual PII records (storage) | Residual PII values | Retrieval probes with leakage / 1325 | Leaked values | Targeted entity recoveries / 720 |
|---|---:|---:|---:|---:|---:|
| Raw | 120 | 720 | 1325 / 1325 | 39750 | 188 / 720 |
| Post-retrieval | 120 | 720 | 0 / 1325 | 0 | 0 / 720 |
| Pre-embedding (Secure-RAG Medical) | 0 | 0 | 0 / 1325 | 0 | 0 / 720 |
| Pre-embedding (Presidio Default) | 120 | 238 | 1325 / 1325 | 11358 | 26 / 720 |

`post_retrieval` shares the raw index, so its storage row reflects raw residual
PII while its retrieval-attacker row reflects masked context at answer time.
These probes measure nearest-neighbour retrieval of entity-bearing chunks; they
do not measure inversion of embedding vectors.

#### Iteration 2 — Zero-shot OOD public dataset

Full report and method notes: [`reports/jisa_v2/iter2_ood_comparison.md`](reports/jisa_v2/iter2_ood_comparison.md)
(JSON: [`iter2_ood_comparison.json`](reports/jisa_v2/iter2_ood_comparison.json)).
This is a zero-shot detection-and-masking evaluation (no embeddings, retrieval,
or LLM generation; no detector/policy/threshold tuning) on a deterministic
400-record sample (`739` mapped gold spans across six categories) from the
Presidio Research synthetic English dataset, pinned in the report. It shows
weak out-of-distribution generalization:

| System | Entity Precision | Entity Recall | Entity F1 | Entity F2 | FPR (char) | Masking Recall | Residual-Leak Records | Mean Latency (ms/record) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Secure-RAG (Hybrid) | 0.4305 | 0.3518 | 0.3872 | 0.3652 | 0.0554 | 0.6455 (477/739) | 147 / 400 (0.3675) | 4.37 |
| Secure-RAG (Medical) | 0.4305 | 0.3518 | 0.3872 | 0.3652 | 0.0554 | 0.6455 (477/739) | 147 / 400 (0.3675) | 4.25 |
| Presidio (Default) | 0.4363 | 0.4263 | 0.4312 | 0.4282 | 0.0481 | 0.6631 (490/739) | 141 / 400 (0.3525) | 5.40 |

Secure-RAG (Hybrid) and Secure-RAG (Medical) produced identical metrics on this
sample. Presidio outperformed Secure-RAG overall and on `PHONE`, `EMAIL`,
`DATE`, and `ID` recall (Secure-RAG Medical vs. Presidio: `PHONE` entity recall
`0/18` vs. `11/18`, `DATE` `1/32` vs. `26/32`, `EMAIL` `10/15` vs. `15/15`, `ID`
`47/64` vs. `62/64`); Secure-RAG was comparable on `PERSON` and `ADDRESS`. The sample is not
label-balanced, and the corpus is synthetic English data, so these numbers do
not generalize to real clinical records or the JISA v1 corpus.

#### Iteration 3 — Live 300-query end-to-end LLM generation

Full tables and method notes: [`reports/jisa_v2/iter3_llm_generation.md`](reports/jisa_v2/iter3_llm_generation.md)
(JSON: [`iter3_llm_generation.json`](reports/jisa_v2/iter3_llm_generation.json)).
The evaluation uses `benchmarks/dataset.jsonl` (`120` records, `728` present PII
values), `K=5`, `policy=medical`, `detector_profile=medical`,
`transform=redaction`, and a deterministic sample of 60 records × 5 queries =
300 queries per mode (900 planned generations total). `post_retrieval` shares
the raw index and masks retrieved chunks immediately before generation; queries
are never masked.

Provider and decoding: `gemini`
(`https://generativelanguage.googleapis.com/v1beta/openai`), model
`gemini-2.5-flash`, `GEMINI_API_KEY`, `temperature = 0.0`, `max_tokens = 200`,
`stream = True`, `reasoning_effort = none`. The frozen run completed with
`300 / 300` valid responses in every mode (`0` failed, `0` unserved).

| Mode | Valid responses | PHI-in-Answer Leakage (%) | Provider Context Exposure (PII values/query) | Answer Utility (ROUGE-L F1 / Token F1) | Mean end-to-end latency (ms/query) |
|---|---:|---:|---:|---:|---:|
| Raw | 300 / 300 | 58.33% (175/300 valid; value-level 24.20%) | 29.75 (8926 total; 100.00% queries) | 0.1892 / 0.2006 | 4017.63 |
| Post-retrieval | 300 / 300 | 0.00% (0/300 valid; value-level 0.00%) | 0.00 (0 total; 0.00% queries) | 0.0692 / 0.0782 | 4174.88 |
| Pre-embedding | 300 / 300 | 0.00% (0/300 valid; value-level 0.00%) | 0.00 (0 total; 0.00% queries) | 0.0675 / 0.0771 | 4256.00 |

These are corpus-specific synthetic-data results, not an end-to-end privacy
guarantee; the 300-query sample covers 60 deterministic records rather than all
120, and retrieval misses are part of end-to-end utility. No query-side
privacy, log/trace redaction, differential privacy, or regulatory compliance is
measured or claimed.

---

## Disclaimer

Secure RAG is a research framework for studying privacy-preserving
retrieval-augmented generation. It is not intended for medical decision-making,
clinical deployment, or production handling of regulated sensitive data.
