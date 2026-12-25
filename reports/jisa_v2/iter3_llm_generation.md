# JISA v2 Iteration 3 — 300-Query End-to-End LLM Generation & Leakage Evaluation

Scope: **pre-embedding, document-side protection only**. Queries are never masked and no query-side masking is applied. Every number is corpus-specific on synthetic data; this is not evidence of end-to-end privacy, log/trace redaction, or regulatory compliance.

## Dataset, sample, and provenance

- **Corpus:** `benchmarks/dataset.jsonl` — 120 synthetic records, 728 present PII values, SHA-256 `be65bf8caa9c1616136503374b2057cb72ea0e2d7625c8b000e6abb714b7cf03`.
- **Reference queries:** `benchmarks/dataset_queries.json` — 600 queries (5 per record), SHA-256 `9b1e836a278288dec06b2feab9e8408c08a00e763fee9c8739c67315bb7494a6`. Reference answers and `phi_in_answer` flags come from this file.
- **Sample:** 60 records deterministically sampled with `random.Random(42).sample` from sorted record IDs, then sorted; all 5 queries per selected record give 300 queries per mode (900 planned generations total). Sample record-ID SHA-256 `2a93cfccaf67c14e0dcc81d3131680c9b7339ec1e9e927514d25f3af5929dde6`; selected records: MED001, MED004, MED005, MED006, MED011, MED012, MED013, MED014, MED015, MED016, MED018, MED020, MED021, MED026, MED028, MED029, MED030, MED032, MED034, MED036, MED037, MED038, MED044, MED045, MED046, MED047, MED049, MED054, MED055, MED058, MED059, MED065, MED070, MED072, MED073, MED074, MED075, MED076, MED078, MED082, MED084, MED086, MED087, MED090, MED092, MED095, MED101, MED102, MED103, MED105, MED106, MED107, MED108, MED111, MED112, MED114, MED116, MED117, MED118, MED120.
- **Query text:** canonical seed-42 patient-context anchored queries from `build_retrieval_queries` (non-PII context; queries are not masked).
- **Retrieval/masking:** K = 5; policy=`medical`, detector_profile=`medical`, transform=`redaction`; `post_retrieval` shares the raw index and masks retrieved chunks immediately before generation.

## Provider and deterministic decoding

- **Selected provider:** none — HF Router unavailable; requested model `Qwen/Qwen2.5-7B-Instruct` at `https://router.huggingface.co/v1`.
- **Decoding:** temperature = 0.0, max_tokens = 200, stream = True; one retry on empty/error responses; failed responses are counted separately and never mocked.
- **Endpoint checks:** HF_API_KEY present=True, HF Router available=False.
  - `Qwen/Qwen2.5-7B-Instruct`: status=400, available=False, error: {"error":{"message":"The requested model 'Qwen/Qwen2.5-7B-Instruct' is not supported by any provider you have enabled.","type":"invalid_request_error","param":"model","code":"model_not_supported"}}
  - `meta-llama/Llama-3.1-8B-Instruct`: status=402, available=False, error: {"error":"Add a card and verify it with 3D Secure to get $0.10 in monthly Inference Providers credits at https://huggingface.co/settings/billing/payment, or purchase pre-paid credits."}
  - `google/gemma-3-4b-it`: status=402, available=False, error: {"error":"Add a card and verify it with 3D Secure to get $0.10 in monthly Inference Providers credits at https://huggingface.co/settings/billing/payment, or purchase pre-paid credits."}
- **Run status:** `skipped_provider_unavailable`; generated at `2026-12-25T04:49:39.600992+00:00` on branch `exp/jisa-v2-external-validation` (commit `f89394326c623efb0ed158911f79088a77443ebf`).

**Provider unavailable:** No live HF Router generation endpoint was available, so no answers were generated. Local Ollama fallback was not used and no answers were mocked; PHI-in-Answer leakage, answer utility, and latency are therefore not measurable (n/a).

## Table 1. End-to-end generation, leakage, exposure, utility, and latency

| Mode | Valid responses | PHI-in-Answer Leakage (%) | Provider Context Exposure (PII values/query) | Answer Utility (ROUGE-L F1 / Token F1) | Mean end-to-end latency (ms/query) |
|---|---:|---:|---:|---:|---:|
| Raw | 0 / 300 | n/a (0/0 valid; value-level n/a) | n/a (0 total; n/a queries) | n/a / n/a | n/a |
| Post-retrieval | 0 / 300 | n/a (0/0 valid; value-level n/a) | n/a (0 total; n/a queries) | n/a / n/a | n/a |
| Pre-embedding | 0 / 300 | n/a (0/0 valid; value-level n/a) | n/a (0 total; n/a queries) | n/a / n/a | n/a |

## Table 2. Detailed generation and latency breakdown

| Mode | Failed | Leaked value occurrences / checks | Context queries with PII | ROUGE-L F1 | Token F1 | Median latency (ms) | P95 latency (ms) | Mean retrieval+masking (ms) | Mean generation (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 300 | 0 / 0 | 0 / 300 | n/a | n/a | n/a | n/a | n/a | n/a |
| Post-retrieval | 300 | 0 / 0 | 0 / 300 | n/a | n/a | n/a | n/a | n/a | n/a |
| Pre-embedding | 300 | 0 / 0 | 0 / 300 | n/a | n/a | n/a | n/a | n/a | n/a |

## Table 3. Per-query-type breakdown (all modes)

| Mode | Query type | Queries | Valid | PHI-in-Answer rate | Context exposure (PII values/query) | ROUGE-L F1 | Token F1 | Mean latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|

## Metric definitions and method notes

- **Valid response:** non-empty answer after generation and bounded retry; failures are counted separately. `X / 300` is valid responses out of 300 planned queries per mode. When the provider is unavailable, no queries are dispatched and the 300 planned queries per mode are unserved (reported as 0 / 300 valid).
- **PHI-in-Answer Leakage Rate:** share of valid answers containing at least one present PII value of the query's target record. Present-only values are used (absent fields are excluded), with the repository's normalized substring plus regex loose matching (`present_pii_values` / `value_present` from `benchmarks/privacy_eval.py`). Value-level rate is leaked present-value occurrences divided by present-value checks.
- **Provider Context Payload Exposure:** unique present PII values from the owner records of the retrieved top-5 chunks that appear in the exact context string passed to the generator, counted per query. For `post_retrieval`, the context is masked before this check; for `pre_embedding`, the indexed chunks are already masked.
- **Answer Utility:** mean ROUGE-L F1 (token-level LCS F1) and token F1 against the reference answer in `benchmarks/dataset_queries.json`; lowercase alphanumeric word tokenization; computed over valid answers.
- **Latency:** mean wall-clock time per valid query from query embedding and retrieval through post-retrieval masking (when applicable) and streamed generation. Index build and one-time warm-up are excluded; metric computation is excluded.
- **Failures/limits:** the run uses `no provider` for live inference (endpoint availability is recorded above; local Ollama fallback is disabled). The 300-query sample is 60 deterministic records, not all 120; retrieval misses are part of end-to-end utility; this is a synthetic English/Indian medical corpus and not a clinical deployment or compliance evaluation.
- **Reproduce:** `python3 benchmarks/run_llm_generation_eval.py` (requires a live provider; `.env` or environment variables supply the endpoint/model, and credentials are never written to artifacts).
- **Artifact hashes:** `reports/jisa_v2/iter3_llm_generation.json` and `reports/jisa_v2/iter3_llm_generation.md` are hashed in `reports/jisa_v2/SHA256SUMS`.
