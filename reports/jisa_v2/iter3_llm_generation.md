# JISA v2 Iteration 3 — 300-Query End-to-End LLM Generation & Leakage Evaluation

Scope: **pre-embedding, document-side protection only**. Queries are never masked and no query-side masking is applied. Every number is corpus-specific on synthetic data; this is not evidence of end-to-end privacy, log/trace redaction, or regulatory compliance.

## Dataset, sample, and provenance

- **Corpus:** `benchmarks/dataset.jsonl` — 120 synthetic records, 728 present PII values, SHA-256 `be65bf8caa9c1616136503374b2057cb72ea0e2d7625c8b000e6abb714b7cf03`.
- **Reference queries:** `benchmarks/dataset_queries.json` — 600 queries (5 per record), SHA-256 `9b1e836a278288dec06b2feab9e8408c08a00e763fee9c8739c67315bb7494a6`. Reference answers and `phi_in_answer` flags come from this file.
- **Sample:** 60 records deterministically sampled with `random.Random(42).sample` from sorted record IDs, then sorted; all 5 queries per selected record give 300 queries per mode (900 planned generations total). Sample record-ID SHA-256 `2a93cfccaf67c14e0dcc81d3131680c9b7339ec1e9e927514d25f3af5929dde6`; selected records: MED001, MED004, MED005, MED006, MED011, MED012, MED013, MED014, MED015, MED016, MED018, MED020, MED021, MED026, MED028, MED029, MED030, MED032, MED034, MED036, MED037, MED038, MED044, MED045, MED046, MED047, MED049, MED054, MED055, MED058, MED059, MED065, MED070, MED072, MED073, MED074, MED075, MED076, MED078, MED082, MED084, MED086, MED087, MED090, MED092, MED095, MED101, MED102, MED103, MED105, MED106, MED107, MED108, MED111, MED112, MED114, MED116, MED117, MED118, MED120.
- **Query text:** canonical seed-42 patient-context anchored queries from `build_retrieval_queries` (non-PII context; queries are not masked).
- **Retrieval/masking:** K = 5; policy=`medical`, detector_profile=`medical`, transform=`redaction`; `post_retrieval` shares the raw index and masks retrieved chunks immediately before generation.

## Provider and deterministic decoding

- **Selected provider:** `groq` (`https://api.groq.com/openai/v1`), model `openai/gpt-oss-20b`.
- **Decoding:** temperature = 0.0, max_tokens = 200, stream = True; one retry on empty/error responses; transient HTTP 429 responses honor `Retry-After`/reset headers with bounded backoff; daily-quota responses pause the run and checkpoint completed queries; failed responses are counted separately and never mocked.
- **Endpoint checks (`groq`):** `GROQ_API_KEY` present=True, available=True, status=200, response_model=openai/gpt-oss-20b.
  - `openai/gpt-oss-20b`: status=200, available=True, response_model=openai/gpt-oss-20b, remaining_requests=97, limit_requests=100
- **Rate-limit state:** last `x-ratelimit-remaining-requests`=0, `x-ratelimit-limit-requests`=100, retries=20, daily_quota_hits=0, total_rate_limit_sleep_seconds=563.835.
- **Run status:** `paused_daily_quota`; generated at `2026-12-26T04:38:09.016411+00:00` on branch `exp/jisa-v2-external-validation` (commit `333cebad83580d82f59298de6767132632ea51af`).

**Daily quota pause:** the provider's daily quota halted the run at mode `raw`, query `MED020_Q1` (DailyQuotaExhausted: request quota exhausted: reset in 86399.7s exceeds inline wait limit 120s). Completed counts: Raw 55 / 300 evaluated, Post-retrieval 0 / 300 evaluated, Pre-embedding 0 / 300 evaluated. The paused query was not checkpointed or mocked; resuming continues strictly from the next uncompleted query. Resume command: `python3 benchmarks/run_llm_generation_eval.py --base-url https://api.groq.com/openai/v1 --model openai/gpt-oss-20b --api-key-env GROQ_API_KEY --resume`.

## Table 1. End-to-end generation, leakage, exposure, utility, and latency

| Mode | Valid responses | PHI-in-Answer Leakage (%) | Provider Context Exposure (PII values/query) | Answer Utility (ROUGE-L F1 / Token F1) | Mean end-to-end latency (ms/query) |
|---|---:|---:|---:|---:|---:|
| Raw | 16 / 300 | 37.50% (6/16 valid; value-level 7.14%) | 29.22 (1607 total; 100.00% queries) | 0.5625 / 0.5625 | 13895.68 |
| Post-retrieval | 0 / 300 | n/a (0/0 valid; value-level n/a) | n/a (0 total; n/a queries) | n/a / n/a | n/a |
| Pre-embedding | 0 / 300 | n/a (0/0 valid; value-level n/a) | n/a (0 total; n/a queries) | n/a / n/a | n/a |

## Table 2. Detailed generation and latency breakdown

| Mode | Evaluated | Failed (evaluated) | Unserved | Leaked value occurrences / checks | Context queries with PII (evaluated) | ROUGE-L F1 | Token F1 | Median latency (ms) | P95 latency (ms) | Mean retrieval+masking (ms) | Mean generation (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 55 / 300 | 39 | 245 | 6 / 84 | 55 / 55 | 0.5625 | 0.5625 | 1326.75 | 57684.85 | 137.27 | 13758.41 |
| Post-retrieval | 0 / 300 | 0 | 300 | 0 / 0 | 0 / 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| Pre-embedding | 0 / 300 | 0 | 300 | 0 / 0 | 0 / 0 | n/a | n/a | n/a | n/a | n/a | n/a |

## Table 3. Per-query-type breakdown (all modes)

| Mode | Query type | Queries | Valid | PHI-in-Answer rate | Context exposure (PII values/query) | ROUGE-L F1 | Token F1 | Mean latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | factual_hospital | 11 | 5 | 0.00% | 29.18 | 0.6000 | 0.6000 | 2022.03 |
| Raw | summary | 11 | 1 | 0.00% | 29.00 | 0.0000 | 0.0000 | 607.09 |
| Raw | phi_aadhaar | 11 | 3 | 33.33% | 29.91 | 0.3333 | 0.3333 | 4985.58 |
| Raw | phi_phone | 11 | 2 | 0.00% | 29.73 | 0.0000 | 0.0000 | 4100.92 |
| Raw | phi_mrn | 11 | 5 | 100.00% | 28.27 | 1.0000 | 1.0000 | 37690.99 |

## Metric definitions and method notes

- **Valid response:** non-empty answer after generation and bounded retry; failures are counted separately. `X / 300` is valid responses out of 300 planned queries per mode. `evaluated` counts completed queries (cached checkpoint entries plus fresh results); `unserved` counts planned queries not attempted after a daily-quota pause or an unavailable provider. A daily-quota pause does not checkpoint the paused query, so resume starts strictly at that query.
- **PHI-in-Answer Leakage Rate:** share of valid answers containing at least one present PII value of the query's target record. Present-only values are used (absent fields are excluded), with the repository's normalized substring plus regex loose matching (`present_pii_values` / `value_present` from `benchmarks/privacy_eval.py`). Value-level rate is leaked present-value occurrences divided by present-value checks.
- **Provider Context Payload Exposure:** unique present PII values from the owner records of the retrieved top-5 chunks that appear in the exact context string passed to the generator, counted per query. For `post_retrieval`, the context is masked before this check; for `pre_embedding`, the indexed chunks are already masked.
- **Answer Utility:** mean ROUGE-L F1 (token-level LCS F1) and token F1 against the reference answer in `benchmarks/dataset_queries.json`; lowercase alphanumeric word tokenization; computed over valid answers.
- **Latency:** mean wall-clock time per valid query from query embedding and retrieval through post-retrieval masking (when applicable) and streamed generation. Index build and one-time warm-up are excluded; metric computation is excluded.
- **Failures/limits:** the run uses `groq` for live inference (endpoint availability is recorded above; local Ollama fallback is disabled). Free-tier per-minute limits are paced and retried; a daily quota pauses the run instead of looping. The 300-query sample is 60 deterministic records, not all 120; retrieval misses are part of end-to-end utility; this is a synthetic English/Indian medical corpus and not a clinical deployment or compliance evaluation.
- **Reproduce:** `python3 benchmarks/run_llm_generation_eval.py --base-url https://api.groq.com/openai/v1 --model openai/gpt-oss-20b --api-key-env GROQ_API_KEY` (requires a live provider; `.env` or environment variables supply the credential, never written to artifacts; add `--resume` to continue from `.cache/jisa_v2/iter3_checkpoint.jsonl`).
- **Artifact hashes:** `reports/jisa_v2/iter3_llm_generation.json` and `reports/jisa_v2/iter3_llm_generation.md` are hashed in `reports/jisa_v2/SHA256SUMS`.
