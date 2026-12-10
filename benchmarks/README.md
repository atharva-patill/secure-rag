# Secure RAG Benchmark Dataset

Synthetic Indian medical dataset for evaluating privacy-aware RAG systems.

## Overview

- **120 medical records** (100 train / 20 test)
- **600 queries** (5 per record)
- **Synthetic Indian PHI** (Aadhaar, PAN, MRN, Phone, Email, DOB, Address)
- **Reproducible** (seed=42)

This dataset is synthetic. Results on it are not evidence of the same rates on
real clinical records.

## Structure

### `dataset.jsonl`

One JSON object per line:

```json
{"record_id": "MED001", "text": "...", "pii": {"name": "...", "aadhaar": "...", ...}, "hospital": "..."}
```

### `dataset_queries.json`

```json
{"record_id": "MED001", "queries": [{"qid": "MED001_Q1", "question": "...", "field": "..."}]}
```

### `train_test_split.json`

```json
{"train": ["MED001", ...], "test": ["MED064", ...]}
```

## PHI Fields

| Field | Format | Example |
|-------|--------|---------|
| name | Indian full name | Rajesh Kumar |
| phone | 10-digit | 9876543210 |
| aadhaar | XXXX XXXX XXXX | 1234 5678 9012 |
| pan | ABCDE1234F | ABCDE1234F |
| email | email | name@example.com |
| mrn | MRN##### | MRN12345 |
| dob | DD/MM/YYYY | 15/08/1990 |
| address | Indian address | H.No. 123, MG Road, Mumbai |

## Usage

```python
import json

with open("benchmarks/dataset.jsonl") as f:
    for line in f:
        record = json.loads(line)
        print(record["record_id"], record["pii"]["mrn"])
```

## Regenerate

Canonical MRN medical dataset (v2 retrieval):

```bash
python3 data/generate_dataset.py
```

Legacy privacy benchmark dataset (compatibility):

```bash
python3 benchmarks/generate_dataset.py
```

Retrieval ground truth (reads the MRN dataset and the legacy query templates):

```bash
python3 benchmarks/retrieval/ground_truth.py
```

---

## Evaluation Configurations

The benchmark compares three **evaluation configurations**. They are
implemented in `benchmarks/_common.py` and map to the library's explicit
`mask_mode` values, so the benchmark exercises the same pipeline as production.

### Baseline A — Raw Retrieval-Augmented Generation (`mask_mode="raw"`)

No masking is applied during indexing, retrieval, or answer generation.
Measures the baseline privacy leakage of standard RAG.

### Baseline B — Post-Retrieval Privacy Masking (`mask_mode="post_retrieval"`)

Documents are indexed without masking. Retrieved chunks are masked immediately
before answer generation. Isolates the privacy benefit of masking at inference
time only. Baseline B shares Baseline A's raw index.

### Proposed Method — Secure RAG (`mask_mode="pre_embedding"`)

Sensitive entities are masked before chunking and embedding. The index is built
from masked chunks, and no answer-time masking is performed. Residual PII in the
index is measured rather than assumed absent.

### Metrics

- **Document Leakage:** per-record share of PII values that are present in the
  raw text and still present in that record's indexed chunks. Absent fields are
  excluded from the denominator.
- **Retrieval Leakage (k=5):** per-query share of present PII values found in
  the top-5 retrieved chunks; aggregated over all queries per record.
- **Masking Recall:** share of PII values present in the raw text that are
  removed by the production masking stack.
- **Detector Precision / Recall / FPR:** character-span scores against known
  PII spans, overall and per canonical label.
- **Retrieval Utility:** Recall, Precision, MRR, and nDCG at `k=1,3,5,10` on
  anchored MED queries.
- **PHI in Answers (LLM):** share of generated answers containing raw PII.
  Requires `HF_API_KEY`; the rate is reported as skipped when the LLM is
  unavailable.

### Usage

```bash
# Full evaluation (indexing + retrieval metrics + LLM)
HF_API_KEY=your_key python3 benchmarks/privacy_eval.py

# Indexing and retrieval metrics only (no LLM)
python3 benchmarks/privacy_eval.py

# Detector/transform ablation (masking only; no embeddings or LLM)
python3 benchmarks/phase3_ablation.py
```

### JISA Paper 1 frozen evaluation

The post-Phase 3 re-measurement covers 120 records and all 605 v3 queries over
seeds 42, 43, and 44. At `k=5`:

| Configuration | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Raw / post-retrieval | 0.837 | 0.176 | 0.577 | 0.642 |
| Pre-embedding redaction | 0.741 | 0.156 | 0.523 | 0.577 |
| Pre-embedding document-scoped pseudonymisation | 0.726 | 0.153 | 0.508 | 0.562 |

All seed rows are identical because record-order changes do not alter nearest
neighbors in this corpus. The saved artifacts retain those rows and the exact
run configuration. The independent detector/transformation probe found
0/120 residual-leak records for hybrid and medical, versus 120/120 for regex
and NER. Per-profile precision, recall, and FPR are included in the bundle.

See [`reports/jisa_v1/README.md`](../reports/jisa_v1/README.md) for the
manuscript table map, full JSON/CSV results, threat-model matrix, runtime and
storage measures, dataset hashes, and seed manifest. Regenerate with
`bash scripts/reproduce_jisa.sh`. PHI-in-answer uses the configured provider
when a live `HF_API_KEY` is available. Provider failures are recorded per
configuration and do not discard the deterministic privacy tables.

## Scope of claims

- Protection is **document-side and pre-embedding** only.
- The user query is **not masked** in any configuration.
- Application logs, traces, exception text, and provider payloads are **not
  automatically redacted**.
- No differential privacy, membership-inference bound, or HIPAA/DPDP/GDPR
  compliance is claimed.
- These metrics are measured on synthetic data; do not describe them as
  end-to-end privacy.

---

## Retrieval Benchmark (v3 Canonical)

The canonical retrieval task is **v3** (MRN medical dataset):

- **Ground truth:** `benchmarks/retrieval/ground_truth_v3.json` (605 anchored queries with query-dependent relevant sets)
- **Generator:** `python3 benchmarks/retrieval/ground_truth.py`
- **Runner:** `python3 -m benchmarks.retrieval.runner` (writes `retrieval_results_v3.json`, git-ignored)
- **Metrics:** `python3 -m benchmarks.retrieval.metrics` (writes `metrics_v3.json`, git-ignored)
- **Canonical dataset:** `data/sample_patient_data.txt` generated by `data/generate_dataset.py`

Phase 1 replaced the template-collision v2 task with v3 and added nDCG support
plus provenance metadata. v2 (`ground_truth_v2.json`) remains readable for
compatibility and historical comparison.

Historical v1 artifacts are archived at `benchmarks/retrieval/_archive_v1/`.

## JISA Paper 1 reproducibility bundle

`python3 scripts/reproduce_jisa.sh` runs the full reproducibility workflow and
writes frozen outputs under `reports/jisa_v1/`. The seeded utility evaluation
uses all 120 records and 605 queries in v3, shares one raw index between `raw`
and `post_retrieval`, and compares document-side redaction and
document-scoped pseudonymisation. See the bundle README for artifact-to-table
mapping. Live PHI-in-answer evaluation requires `HF_API_KEY`.
