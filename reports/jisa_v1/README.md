# JISA Paper 1 frozen evaluation bundle

This directory contains reproducible measurements for pre-embedding,
document-side protection on the synthetic 120-record medical corpus and v3
ground truth (605 queries). Re-run from the repository root with
`bash scripts/reproduce_jisa.sh`. The scripts record exact input SHA-256 hashes,
seed values, timestamps, and model identifiers. Generated results are frozen
outputs of the current checkout; do not edit the metric artifacts by hand.

## Manuscript table map

| Manuscript table | Artifact | Contents |
|---|---|---|
| Tables 1–4: formatted manuscript views | `jisa_tables.md` | Full per-seed retrieval metrics, attacker matrix, detector/transform matrix, and runtime/storage rows. |
| Table 1: retrieval utility | `retrieval_utility_by_seed.csv`, `retrieval_utility.json` | Per-seed `Recall@K`, `Precision@K`, `MRR`, and `nDCG@K` at K=1,5,10 for raw, post-retrieval, pre-embedding redaction, and pre-embedding document-scoped pseudonymisation. Full 605-query set per seed. |
| Table 2: attacker leakage matrix | `threat_model.json` | Storage/vector-store document exposure and vector footprint; provider-context exposure; retrieval leakage across canonical queries plus targeted entity sweeps; live-answer status/count. |
| Table 3: detector and transform ablations | `detector_transform_ablations.json`, `reports/phase3/ablations.md` | Regex, NER, hybrid, and medical profiles crossed with redaction/pseudonymisation; residual-leak record count, present-value recall, false positives, precision, and timing. |
| Table 4: runtime and storage | `runtime_storage_by_seed.csv`, `retrieval_utility.json` | Index build time, flat-vector payload bytes, vector count, mean and p95 vector-search latency. Query embedding time and FAISS metadata are excluded, as stated in the JSON. |
| Supporting full privacy metrics | `privacy_eval.json` | Existing three-mode privacy evaluation, including detector P/R/FPR, document/retrieval leakage, masking recall, and utility metrics. |
| Reproduction record | `seed_manifest.json`, `SHA256SUMS` | Dataset/ground-truth hashes, experiment seeds, code commit at run time, and hashes for frozen artifact files. |

## Attacker model and interpretation

The storage attacker can inspect stored chunks and vector artifacts. The
provider observer sees the context payload immediately before generation.
The retrieval attacker can issue the 605 benchmark queries and the explicit
targeted entity probes. Embedding probes measure retrieval of source chunks
that contain an entity; they do not measure inversion of vector coordinates.
PHI-in-answer is run when `HF_API_KEY` is configured. If the provider is
unavailable, per-configuration failed counts and the completed traversal are
recorded; no leakage rate is computed from failed answers. Without a live key,
the JSON records zero traversed answer queries and the exact planned count.
In this freeze, the provider returned no valid answers across 300 attempts, so
the artifact reports the failed denominator and no answer-leakage rate. The
reproduction helper now disables local Ollama generation and records a skip;
future live answer runs should use a functioning remote provider.

All measurements are corpus-specific. They support claims about
pre-embedding, document-side protection and the measured privacy–utility
trade-off only. They do not measure query privacy, logging/trace redaction,
differential privacy, or regulatory compliance.

## Reproducibility details

Seeds 42, 43, and 44 shuffle record insertion order; the embedding model and
query set are otherwise fixed. `raw` and `post_retrieval` share the same raw
index within each seed. `ground_truth_v3.json` remains unchanged. Output CSVs
retain each seed row rather than hiding variability behind a single pooled
number. The JSON artifact includes every row as well as the SHA-256 hashes.

