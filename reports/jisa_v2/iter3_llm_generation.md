# JISA v2 Iteration 3 — 300-Query End-to-End LLM Generation & Leakage Evaluation

Scope: **pre-embedding, document-side protection only**. Queries are never masked and no query-side masking is applied. Every number is corpus-specific on synthetic data; this is not evidence of end-to-end privacy, log/trace redaction, or regulatory compliance.

## Dataset, sample, and provenance

- **Corpus:** `benchmarks/dataset.jsonl` — 120 synthetic records, 728 present PII values, SHA-256 `be65bf8caa9c1616136503374b2057cb72ea0e2d7625c8b000e6abb714b7cf03`.
- **Reference queries:** `benchmarks/dataset_queries.json` — 600 queries (5 per record), SHA-256 `9b1e836a278288dec06b2feab9e8408c08a00e763fee9c8739c67315bb7494a6`. Reference answers and `phi_in_answer` flags come from this file.
- **Sample:** 60 records deterministically sampled with `random.Random(42).sample` from sorted record IDs, then sorted; all 5 queries per selected record give 300 queries per mode (900 planned generations total). Sample record-ID SHA-256 `2a93cfccaf67c14e0dcc81d3131680c9b7339ec1e9e927514d25f3af5929dde6`; selected records: MED001, MED004, MED005, MED006, MED011, MED012, MED013, MED014, MED015, MED016, MED018, MED020, MED021, MED026, MED028, MED029, MED030, MED032, MED034, MED036, MED037, MED038, MED044, MED045, MED046, MED047, MED049, MED054, MED055, MED058, MED059, MED065, MED070, MED072, MED073, MED074, MED075, MED076, MED078, MED082, MED084, MED086, MED087, MED090, MED092, MED095, MED101, MED102, MED103, MED105, MED106, MED107, MED108, MED111, MED112, MED114, MED116, MED117, MED118, MED120.
- **Query text:** canonical seed-42 patient-context anchored queries from `build_retrieval_queries` (non-PII context; queries are not masked).
- **Retrieval/masking:** K = 5; policy=`medical`, detector_profile=`medical`, transform=`redaction`; `post_retrieval` shares the raw index and masks retrieved chunks immediately before generation.

## Provider and deterministic decoding

- **Selected provider:** `gemini` (`https://generativelanguage.googleapis.com/v1beta/openai`), model `gemini-2.5-flash`.
- **Decoding:** temperature = 0.0, max_tokens = 200, stream = True, reasoning_effort = none; one retry on empty/error responses; transient HTTP 429 responses honor `Retry-After`/reset headers with bounded backoff; daily-quota responses pause the run and checkpoint completed queries; failed responses are counted separately and never mocked.
- **Endpoint checks (`gemini`):** `GEMINI_API_KEY` present=True, available=True, status=200, response_model=gemini-2.5-flash.
  - `gemini-2.5-flash`: status=200, available=True, response_model=gemini-2.5-flash, remaining_requests=None, limit_requests=None
- **Rate-limit state:** last `x-ratelimit-remaining-requests`=None, `x-ratelimit-limit-requests`=None, retries=0, daily_quota_hits=0, total_rate_limit_sleep_seconds=0.0, min_interval_seconds=4.0, total_min_interval_sleep_seconds=746.727.
- **Run status:** `completed`; generated at `2026-12-28T12:00:08.430538+00:00` on branch `exp/jisa-v2-external-validation` (commit `305acb4f04cb22ce14aea91d9d7522913eea79e3`).

## Table 1. End-to-end generation, leakage, exposure, utility, and latency

| Mode | Valid responses | PHI-in-Answer Leakage (%) | Provider Context Exposure (PII values/query) | Answer Utility (ROUGE-L F1 / Token F1) | Mean end-to-end latency (ms/query) |
|---|---:|---:|---:|---:|---:|
| Raw | 300 / 300 | 58.33% (175/300 valid; value-level 24.20%) | 29.75 (8926 total; 100.00% queries) | 0.1892 / 0.2006 | 4017.63 |
| Post-retrieval | 300 / 300 | 0.00% (0/300 valid; value-level 0.00%) | 0.00 (0 total; 0.00% queries) | 0.0692 / 0.0782 | 4174.88 |
| Pre-embedding | 300 / 300 | 0.00% (0/300 valid; value-level 0.00%) | 0.00 (0 total; 0.00% queries) | 0.0675 / 0.0771 | 4256.00 |

## Table 2. Detailed generation and latency breakdown

| Mode | Evaluated | Failed (evaluated) | Unserved | Leaked value occurrences / checks | Context queries with PII (evaluated) | ROUGE-L F1 | Token F1 | Median latency (ms) | P95 latency (ms) | Mean retrieval+masking (ms) | Mean generation (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 300 / 300 | 0 | 0 | 426 / 1760 | 300 / 300 | 0.1892 | 0.2006 | 4001.00 | 4855.69 | 97.49 | 3920.14 |
| Post-retrieval | 300 / 300 | 0 | 0 | 0 / 1760 | 0 / 300 | 0.0692 | 0.0782 | 4040.20 | 7526.09 | 169.95 | 4004.93 |
| Pre-embedding | 300 / 300 | 0 | 0 | 0 / 1760 | 0 / 300 | 0.0675 | 0.0771 | 4094.83 | 7888.27 | 85.42 | 4170.58 |

## Table 3. Per-query-type breakdown (all modes)

| Mode | Query type | Queries | Valid | PHI-in-Answer rate | Context exposure (PII values/query) | ROUGE-L F1 | Token F1 | Mean latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | factual_hospital | 60 | 60 | 58.33% | 29.57 | 0.1439 | 0.1439 | 4036.41 |
| Raw | summary | 60 | 60 | 81.67% | 29.40 | 0.5253 | 0.5822 | 4152.09 |
| Raw | phi_aadhaar | 60 | 60 | 30.00% | 30.20 | 0.0325 | 0.0325 | 3700.36 |
| Raw | phi_phone | 60 | 60 | 51.67% | 30.93 | 0.0409 | 0.0409 | 4060.17 |
| Raw | phi_mrn | 60 | 60 | 70.00% | 28.67 | 0.2035 | 0.2035 | 4139.13 |
| Post-retrieval | factual_hospital | 60 | 60 | 0.00% | 0.00 | 0.0006 | 0.0006 | 4151.51 |
| Post-retrieval | summary | 60 | 60 | 0.00% | 0.00 | 0.3454 | 0.3902 | 4324.43 |
| Post-retrieval | phi_aadhaar | 60 | 60 | 0.00% | 0.00 | 0.0000 | 0.0000 | 3810.12 |
| Post-retrieval | phi_phone | 60 | 60 | 0.00% | 0.00 | 0.0000 | 0.0000 | 4362.75 |
| Post-retrieval | phi_mrn | 60 | 60 | 0.00% | 0.00 | 0.0000 | 0.0000 | 4225.61 |
| Pre-embedding | factual_hospital | 60 | 60 | 0.00% | 0.00 | 0.0044 | 0.0044 | 4558.91 |
| Pre-embedding | summary | 60 | 60 | 0.00% | 0.00 | 0.3332 | 0.3812 | 4161.40 |
| Pre-embedding | phi_aadhaar | 60 | 60 | 0.00% | 0.00 | 0.0000 | 0.0000 | 3862.01 |
| Pre-embedding | phi_phone | 60 | 60 | 0.00% | 0.00 | 0.0000 | 0.0000 | 4561.96 |
| Pre-embedding | phi_mrn | 60 | 60 | 0.00% | 0.00 | 0.0000 | 0.0000 | 4135.75 |

## Metric definitions and method notes

- **Valid response:** non-empty answer after generation and bounded retry; failures are counted separately. `X / 300` is valid responses out of 300 planned queries per mode. `evaluated` counts completed queries (cached checkpoint entries plus fresh results); `unserved` counts planned queries not attempted after a daily-quota pause or an unavailable provider. A daily-quota pause does not checkpoint the paused query, so resume starts strictly at that query.
- **PHI-in-Answer Leakage Rate:** share of valid answers containing at least one present PII value of the query's target record. Present-only values are used (absent fields are excluded), with the repository's normalized substring plus regex loose matching (`present_pii_values` / `value_present` from `benchmarks/privacy_eval.py`). Value-level rate is leaked present-value occurrences divided by present-value checks.
- **Provider Context Payload Exposure:** unique present PII values from the owner records of the retrieved top-5 chunks that appear in the exact context string passed to the generator, counted per query. For `post_retrieval`, the context is masked before this check; for `pre_embedding`, the indexed chunks are already masked.
- **Answer Utility:** mean ROUGE-L F1 (token-level LCS F1) and token F1 against the reference answer in `benchmarks/dataset_queries.json`; lowercase alphanumeric word tokenization; computed over valid answers.
- **Latency:** mean wall-clock time per valid query from query embedding and retrieval through post-retrieval masking (when applicable) and streamed generation. Index build and one-time warm-up are excluded; metric computation is excluded.
- **Failures/limits:** the run uses `gemini` for live inference (endpoint availability is recorded above; local Ollama fallback is disabled). Free-tier per-minute limits are paced and retried; a daily quota pauses the run instead of looping. The 300-query sample is 60 deterministic records, not all 120; retrieval misses are part of end-to-end utility; this is a synthetic English/Indian medical corpus and not a clinical deployment or compliance evaluation.
- **Reproduce:** `python3 benchmarks/run_llm_generation_eval.py --base-url https://generativelanguage.googleapis.com/v1beta/openai --model gemini-2.5-flash --api-key-env GEMINI_API_KEY` (requires a live provider; `.env` or environment variables supply the credential, never written to artifacts; add `--resume` to continue from `.cache/jisa_v2/iter3_gemini_checkpoint.jsonl`).
- **Artifact hashes:** `reports/jisa_v2/iter3_llm_generation.json` and `reports/jisa_v2/iter3_llm_generation.md` are hashed in `reports/jisa_v2/SHA256SUMS`.
