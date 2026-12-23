# JISA v2 Iteration 1 — Head-to-Head Presidio Baseline Comparison

Scope: **pre-embedding, document-side protection only**. Queries are never masked and no cross-document pseudonymisation is used. All measurements are corpus-specific on synthetic data.

- Corpus: `data/sample_patient_data.txt` — 120 records, SHA-256 `4d1cb2b7734e1d97c2d4276679e727a13ee76127b8800eed1743b9a650e0623d`
- Ground truth: `benchmarks/retrieval/ground_truth_v3.json` — 605 queries, SHA-256 `1dff0b2300a3693e270c5e298e1b8ebca349997a629b73c1861611fef62bfe76`
- Seeds: 42, 43, 44; K = 5
- Embedding model: `all-MiniLM-L6-v2` (frozen JISA v1 embedder)
- Secure-RAG: policy=`medical`, detector_profile=`medical`, transform=`redaction`
- Presidio: analyzer `2.2.366`, anonymizer `2.2.366`, default recognizer registry/thresholds with spaCy `en_core_web_sm`; replace placeholders `[CATEGORY]`

## Table 1. Detector accuracy and masking quality (JISA v1 corpus)

120 records; 720 present PII values (six categories × 120). Masking recall counts only values present in raw text.

| System | Detector precision | Detector recall | Detector FPR | Masking recall | Masked / present | Residual-leak records / 120 |
|---|---:|---:|---:|---:|---:|---:|
| Secure-RAG (Medical) | 0.5267 | 1.0000 | 0.1582 | 1.0000 | 720 / 720 | 0 / 120 |
| Presidio (Default) | 0.4860 | 0.7747 | 0.1442 | 0.6694 | 482 / 720 | 120 / 120 |

### Per-category masking recall (JISA v1 corpus)

| Category | Secure-RAG (Medical) | Presidio (Default) |
|---|---:|---:|
| aadhaar | 1.0000 (120/120) | 1.0000 (120/120) |
| email | 1.0000 (120/120) | 1.0000 (120/120) |
| mrn | 1.0000 (120/120) | 0.0500 (6/120) |
| name | 1.0000 (120/120) | 0.8333 (100/120) |
| pan | 1.0000 (120/120) | 0.1333 (16/120) |
| phone | 1.0000 (120/120) | 1.0000 (120/120) |

## Table 2. Canonical MED corpus cross-check and five named records

The five former NER-failure records live in `benchmarks/dataset.jsonl`, not in the JISA v1 retrieval corpus. Present-only PII values on this corpus total 728 (absent fields are excluded).

| System | Detector precision | Detector recall | Detector FPR | Masking recall | Residual-leak records / 120 |
|---|---:|---:|---:|---:|---:|
| Secure-RAG (Medical) | 0.7854 | 1.0000 | 0.0724 | 1.0000 | 0 / 120 |
| Presidio (Default) | 0.7568 | 0.7079 | 0.0603 | 0.6552 | 120 / 120 |

### Explicit check of MED046, MED052, MED096, MED110, MED120

| Record | Present fields | Secure-RAG residual fields | Presidio residual fields | Secure-RAG residual values | Presidio residual values |
|---|---|---|---|---:|---:|
| MED046 | aadhaar, dob, email, mrn, name | none | mrn, name | 0 | 2 |
| MED052 | aadhaar, dob, email, mrn, name, pan, phone | none | aadhaar, mrn, name, pan | 0 | 4 |
| MED096 | aadhaar, dob, email, mrn, name, pan, phone | none | mrn, name, pan | 0 | 3 |
| MED110 | aadhaar, dob, email, mrn, name | none | mrn, name | 0 | 2 |
| MED120 | aadhaar, dob, email, mrn, name, pan, phone | none | mrn, name, pan | 0 | 3 |

## Table 3. Retrieval utility at K=5 by seed

All four configurations use the same FAISS IndexFlatL2 and frozen JISA v1 embedder. `post_retrieval` shares the raw index with `raw`.

| Seed | Configuration | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |
|---:|---|---:|---:|---:|---:|
| 42 | Raw | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| 42 | Post-retrieval | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| 42 | Pre-embedding (secure-rag Medical) | 0.7406 | 0.1564 | 0.5228 | 0.5772 |
| 42 | Pre-embedding (Presidio Default) | 0.7047 | 0.1484 | 0.4883 | 0.5412 |
| 43 | Raw | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| 43 | Post-retrieval | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| 43 | Pre-embedding (secure-rag Medical) | 0.7406 | 0.1564 | 0.5228 | 0.5772 |
| 43 | Pre-embedding (Presidio Default) | 0.7047 | 0.1484 | 0.4883 | 0.5412 |
| 44 | Raw | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| 44 | Post-retrieval | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| 44 | Pre-embedding (secure-rag Medical) | 0.7406 | 0.1564 | 0.5228 | 0.5772 |
| 44 | Pre-embedding (Presidio Default) | 0.7047 | 0.1484 | 0.4883 | 0.5412 |

### Mean retrieval utility at K=5 across seeds 42–44

| Configuration | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Raw | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| Post-retrieval | 0.8373 | 0.1762 | 0.5770 | 0.6416 |
| Pre-embedding (secure-rag Medical) | 0.7406 | 0.1564 | 0.5228 | 0.5772 |
| Pre-embedding (Presidio Default) | 0.7047 | 0.1484 | 0.4883 | 0.5412 |

## Table 4. Threat-model leakage matrix

Probes: 1325 retrieval probes (605 canonical queries + 720 targeted entity queries), top-K = 5.

| Configuration | Residual PII records (storage) | Residual PII values | Retrieval probes with leakage / 1325 | Leaked values | Targeted entity recoveries / 720 |
|---|---:|---:|---:|---:|---:|
| Raw | 120 | 720 | 1325 / 1325 | 39750 | 188 / 720 |
| Post-retrieval | 120 | 720 | 0 / 1325 | 0 | 0 / 720 |
| Pre-embedding (secure-rag Medical) | 0 | 0 | 0 / 1325 | 0 | 0 / 720 |
| Pre-embedding (Presidio Default) | 120 | 238 | 1325 / 1325 | 11358 | 26 / 720 |

`post_retrieval` shares the raw index, so its storage row reflects raw residual PII while its retrieval-attacker row reflects masked context at answer time. Vector probes measure nearest-neighbour retrieval of entity-bearing chunks; they do not measure inversion of embedding vectors.

## Table 5. Runtime and index payload overhead

Mean over seeds 42–44 after one-time model/engine warm-up (latency is warm throughput, not a cold-start measurement). Index payload bytes = exact float32 vector payload + UTF-8 chunk-text payload. `post_retrieval` shares the raw index (zero build time).

| Configuration | Mean indexing seconds | Mean masking ms/record | Analyze ms/record | Anonymize ms/record | Vectors | Vector payload bytes | Index payload bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0.827 | n/a | n/a | n/a | 120 | 184320 | 246920 |
| Post-retrieval | 0.000 | n/a | n/a | n/a | 120 | 184320 | 246920 |
| Pre-embedding (secure-rag Medical) | 2.979 | 17.14 | n/a | n/a | 120 | 184320 | 250676 |
| Pre-embedding (Presidio Default) | 3.142 | 20.26 | 20.10 | 0.12 | 120 | 184320 | 240707 |

## Method notes and scope

- Presidio's default recognizer registry, context enhancer, and score thresholds are used without custom recognizers. Presidio's stock `default.yaml` NLP configuration is adapted only from its default `en_core_web_lg` model to the installed `en_core_web_sm` model, which is also secure-rag's NER model.
- Reproduce: `pip install -e '.[benchmark]'` then `python3 benchmarks/run_presidio_comparison.py`.
- Presidio→secure-rag category mapping: `CREDIT_CARD`→`ID`, `DATE_TIME`→`DATE`, `EMAIL`→`EMAIL`, `EMAIL_ADDRESS`→`EMAIL`, `IBAN_CODE`→`ID`, `ID`→`ID`, `IN_AADHAAR`→`ID`, `IN_PAN`→`ID`, `LOCATION`→`ADDRESS`, `MEDICAL_LICENSE`→`ID`, `NRP`→`MRN`, `ORGANIZATION`→`ORG`, `PERSON`→`PERSON`, `PHONE_NUMBER`→`PHONE`, `UK_NHS`→`ID`, `US_BANK_NUMBER`→`ID`, `US_DRIVER_LICENSE`→`ID`, `US_ITIN`→`ID`, `US_PASSPORT`→`ID`, `US_SSN`→`ID`; unmapped entities map to `OTHER`.
- Presidio masking uses `AnonymizerEngine().anonymize(..., operators=...)` with replace operators producing `[CATEGORY]` placeholders, matching the secure-rag redaction style.
- Detector precision, recall, and FPR are character-span metrics on raw text; policy-driven over-masking counts as false positives, matching the JISA v1/`privacy_eval` semantics. No query-side masking, LLM answer generation, or embedding-vector inversion is evaluated.
- Targeted entity-recovery probes use the six extracted present PII values per record (720 probes). Unlike JISA v1's threat-model name regex `group(0)` capture, the name value is the patient name alone, not the adjacent age phrase; leakage checks use the same extracted values so storage residuals align with masking recall.
- Masking recall and residual-leak records use present-only PII values (720 on the JISA v1 corpus; 728 on `benchmarks/dataset.jsonl`), not the 960 field entries reported by the phase-3 ablation probe which counts absent fields as masked.
- The five named MED records exist only in `benchmarks/dataset.jsonl`; the main retrieval/threat-model comparison uses the ground-truth-pinned `data/sample_patient_data.txt` corpus because `ground_truth_v3.json` references its MRN1001–MRN1120 records and yields the 605 canonical queries plus 720 targeted probes.
- SHA-256 hashes for inputs and source files are recorded in the JSON artifact; `reports/jisa_v2/iter1_presidio_comparison.md` and `.json` are hashed in `reports/jisa_v2/SHA256SUMS`.
