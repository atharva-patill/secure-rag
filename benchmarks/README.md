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

The benchmark compares three **evaluation configurations**. These are
implemented in `benchmarks/_common.py` and are not runtime flags on the
library or CLI.

### Baseline A — Raw Retrieval-Augmented Generation

No masking is applied during indexing, retrieval, or answer generation.
Measures the baseline privacy leakage of standard RAG.

### Baseline B — Post-Retrieval Privacy Masking

Documents are indexed without masking. Retrieved context is masked immediately
before answer generation. Isolates the privacy benefit of masking at inference
time only. Baseline B shares Baseline A's raw index.

### Proposed Method — Secure RAG (`pre`)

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
```

### Phase 1 measured results

On the 20-record MED test split (100 queries):

| Configuration | Document leakage | Retrieval leakage @5 | Masking recall |
|---|---|---|---|
| Baseline A (raw) | 100% | 100% | — |
| Baseline B (post) | 100% | 100% | — |
| Secure RAG (pre) | 0% | 0% | 100% (124 present values) |

On the full 120-record retrieval benchmark (605 anchored queries), Secure RAG
trades utility against the raw baseline: Hit@5 `84.46% → 74.55%`, nDCG@5
`64.16% → 57.42%`.

## Phase 1 caveats

Cite these with the numbers above:

1. **Lexical saturation at `@1`.** Anchored MED utility queries are close to
   the source records, so all configurations score `0.900` at `@1`; the masking
   gap appears only at `@3`–`@5`. Do not present `@1` as evidence that masking
   is free.
2. **Approximate per-label detector attribution.** Canonical labels collapse
   detector labels (for example `GPE/LOC → ADDRESS`), and a value detected under
   another label counts as a false negative for its field. MRN reports 0%
   per-label recall even though value-level masking recall is 100%.
3. **Policy-driven over-masking in FPR.** The overall detector FPR of 6.6%
   includes organizations and dates that are not in the synthetic `pii`
   dictionary. It mixes genuine errors with intentional conservatism.
4. **Residual NER leakage.** Five of 120 records (`MED046`, `MED052`, `MED096`,
   `MED110`, `MED120`) retain raw names because `en_core_web_sm` does not tag
   them as `PERSON`. Detector exceptions are currently swallowed silently.
   These are scheduled for Phase 3. The 0% pre-masking leakage above is the
   test split and does not cover these five records.
5. **Test-split-only privacy utility.** The privacy harness evaluates the
   20-record test split; anchors are derived within that split.
6. **PHI-in-answer needs a live key.** The full traversal is implemented and
   unit-tested, but the local Phase 1 run used `HF_API_KEY=dummy-for-test` and
   therefore skipped the real rate.
7. **Single-pass detector spans.** Span metrics use one detection pass on raw
   text; the two-stage `mask_text()` behaviour is measured separately by
   masking recall.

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
