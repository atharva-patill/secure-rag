# Frozen JISA manuscript tables

All utility rows use 120 records and 605 queries. Values are unrounded in CSV/JSON; Markdown uses three decimals for readability.

## Table 1. Retrieval utility by seed

| Seed | Configuration | Recall@1 | Precision@1 | MRR@1 | nDCG@1 | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | Recall@10 | Precision@10 | MRR@10 | nDCG@10 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | raw | 0.401 | 0.413 | 0.413 | 0.413 | 0.837 | 0.176 | 0.577 | 0.642 | 0.932 | 0.100 | 0.589 | 0.672 |
| 42 | post_retrieval | 0.401 | 0.413 | 0.413 | 0.413 | 0.837 | 0.176 | 0.577 | 0.642 | 0.932 | 0.100 | 0.589 | 0.672 |
| 42 | pre_embedding/redaction | 0.373 | 0.383 | 0.383 | 0.383 | 0.741 | 0.156 | 0.523 | 0.577 | 0.842 | 0.091 | 0.536 | 0.610 |
| 42 | pre_embedding/pseudonymisation | 0.362 | 0.372 | 0.372 | 0.372 | 0.726 | 0.153 | 0.508 | 0.562 | 0.812 | 0.088 | 0.520 | 0.590 |
| 43 | raw | 0.401 | 0.413 | 0.413 | 0.413 | 0.837 | 0.176 | 0.577 | 0.642 | 0.932 | 0.100 | 0.589 | 0.672 |
| 43 | post_retrieval | 0.401 | 0.413 | 0.413 | 0.413 | 0.837 | 0.176 | 0.577 | 0.642 | 0.932 | 0.100 | 0.589 | 0.672 |
| 43 | pre_embedding/redaction | 0.373 | 0.383 | 0.383 | 0.383 | 0.741 | 0.156 | 0.523 | 0.577 | 0.842 | 0.091 | 0.536 | 0.610 |
| 43 | pre_embedding/pseudonymisation | 0.362 | 0.372 | 0.372 | 0.372 | 0.726 | 0.153 | 0.508 | 0.562 | 0.812 | 0.088 | 0.520 | 0.590 |
| 44 | raw | 0.401 | 0.413 | 0.413 | 0.413 | 0.837 | 0.176 | 0.577 | 0.642 | 0.932 | 0.100 | 0.589 | 0.672 |
| 44 | post_retrieval | 0.401 | 0.413 | 0.413 | 0.413 | 0.837 | 0.176 | 0.577 | 0.642 | 0.932 | 0.100 | 0.589 | 0.672 |
| 44 | pre_embedding/redaction | 0.373 | 0.383 | 0.383 | 0.383 | 0.741 | 0.156 | 0.523 | 0.577 | 0.842 | 0.091 | 0.536 | 0.610 |
| 44 | pre_embedding/pseudonymisation | 0.362 | 0.372 | 0.372 | 0.372 | 0.726 | 0.153 | 0.508 | 0.562 | 0.812 | 0.088 | 0.520 | 0.590 |

## Table 2. Attacker-perspective leakage matrix

| Mode | Records with residual PII | Residual values | Persisted vector bytes | Context payloads with any PII values | PII value appearances in payloads | Retrieval probes with leakage / 1,325 | Target entity recovered / 720 |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 120 | 720 | 184320 | 1325 | 39750 | 1325/1325 | 187/720 |
| post_retrieval | 120 | 720 | 184320 | 0 | 0 | 0/1325 | 0/720 |
| pre_embedding | 0 | 0 | 184320 | 0 | 0 | 0/1325 | 0/720 |

Provider answer status: `completed_with_provider_failures`; 300 queries traversed, 0 valid answers, 300 failed of 300 expected. No PHI-in-answer rate is valid because no answer was generated.

## Table 3. Detector and transformation ablations

| Profile | Transform | Residual-leak records | Present-value recall | Detector precision | Detector recall | Detector FPR | Index-free masking seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| regex | redaction | 120 | 0.8750 | 0.9893 | 0.8335 | 0.0024 | 0.050 |
| regex | pseudonymisation | 120 | 0.8750 | 0.9893 | 0.8335 | 0.0024 | 0.041 |
| ner | redaction | 120 | 0.5031 | 0.4807 | 0.3033 | 0.0868 | 4.561 |
| ner | pseudonymisation | 120 | 0.5031 | 0.4807 | 0.3033 | 0.0868 | 2.289 |
| hybrid | redaction | 0 | 1.0000 | 0.7854 | 1.0000 | 0.0724 | 5.232 |
| hybrid | pseudonymisation | 0 | 1.0000 | 0.7854 | 1.0000 | 0.0724 | 1.781 |
| medical | redaction | 0 | 1.0000 | 0.7854 | 1.0000 | 0.0724 | 1.593 |
| medical | pseudonymisation | 0 | 1.0000 | 0.7854 | 1.0000 | 0.0724 | 1.553 |

## Table 4. Runtime and storage by seed

| Seed | Mode | Transform | Indexing seconds | Vectors | Vector payload bytes | Mean query-search ms | P95 query-search ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 42 | raw | redaction | 2.062 | 120 | 184320 | 0.172 | 0.014 |
| 42 | post_retrieval | redaction | 0.000 | 120 | 184320 | 0.008 | 0.009 |
| 42 | pre_embedding | redaction | 6.751 | 120 | 184320 | 0.009 | 0.010 |
| 42 | pre_embedding | pseudonymisation | 6.829 | 120 | 184320 | 0.010 | 0.011 |
| 43 | raw | redaction | 1.378 | 120 | 184320 | 0.014 | 0.014 |
| 43 | post_retrieval | redaction | 0.000 | 120 | 184320 | 0.009 | 0.009 |
| 43 | pre_embedding | redaction | 6.338 | 120 | 184320 | 0.010 | 0.011 |
| 43 | pre_embedding | pseudonymisation | 4.476 | 120 | 184320 | 0.009 | 0.010 |
| 44 | raw | redaction | 1.239 | 120 | 184320 | 0.024 | 0.061 |
| 44 | post_retrieval | redaction | 0.000 | 120 | 184320 | 0.027 | 0.091 |
| 44 | pre_embedding | redaction | 3.800 | 120 | 184320 | 0.034 | 0.077 |
| 44 | pre_embedding | pseudonymisation | 7.832 | 120 | 184320 | 0.012 | 0.024 |

Query search latency excludes query embedding; vector bytes are exact float32 payloads and exclude FAISS metadata. `post_retrieval` shares the raw index. Target recovery measures retrieval of source chunks containing the entity, not vector inversion.
