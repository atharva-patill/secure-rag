# JISA v2 Iteration 2 — Zero-Shot Out-of-Distribution (OOD) Public Dataset Evaluation

Scope: **pre-embedding, document-side detection and masking only**. No query-side masking, no embeddings/retrieval/LLM answer generation, no detector/policy/masking code changes, and no threshold or rule tuning on the OOD sample. Every number is corpus-specific on synthetic data.

## Dataset provenance and sampling

- **Source:** `data-privacy-stack/presidio-research` (upstream `microsoft/presidio-research`), `data/synth_dataset_v2.json` at pinned commit `2431f15b73607b0018f1dd13b1c03c6432e830d4`.
- **Source URL:** https://raw.githubusercontent.com/data-privacy-stack/presidio-research/2431f15b73607b0018f1dd13b1c03c6432e830d4/data/synth_dataset_v2.json
- **License:** MIT (© Presidio contributors); license text SHA-256 `bc1fb4db769f74566604706c7e417d7f90f5c09ce8afca6f0179f369dae03fb1`; https://raw.githubusercontent.com/data-privacy-stack/presidio-research/2431f15b73607b0018f1dd13b1c03c6432e830d4/LICENSE.
- **Source corpus:** 1500 synthetic English records, 1023794 bytes, SHA-256 `ec08a771ba8135314cafb60752b2295212222ba3a4cd75d73811839c699e0012`. Download cache: `.cache/jisa_v2/synth_dataset_v2.json` (gitignored).
- **Sample:** 400 records deterministically sampled with `random.Random(42).sample` from 1254 eligible records (records with ≥1 gold span mapping to the six-category taxonomy), sampled indices sorted ascending and assigned `OOD0001`–`OOD0400`. Sample SHA-256 `6e0eeb481ec86269430dce428af0b1007fc69f5ba7ab37cc0a79ff5067723b99`; exact source indices are in `reports/jisa_v2/iter2_ood_dataset_manifest.json`.
- **Gold spans in sample:** 739 mapped spans across six categories: PERSON=251 spans/191 records, PHONE=18 spans/15 records, EMAIL=15 spans/15 records, DATE=32 spans/32 records, ADDRESS=359 spans/197 records, ID=64 spans/64 records.
- **Gold label mapping:** `CREDIT_CARD`→`ID`, `DATE_TIME`→`DATE`, `EMAIL_ADDRESS`→`EMAIL`, `GPE`→`ADDRESS`, `IBAN_CODE`→`ID`, `PERSON`→`PERSON`, `PHONE_NUMBER`→`PHONE`, `STREET_ADDRESS`→`ADDRESS`, `US_DRIVER_LICENSE`→`ID`, `US_SSN`→`ID`, `ZIP_CODE`→`ADDRESS`. Source labels not in this mapping are excluded from gold (e.g., `ORGANIZATION`, `TITLE`, `AGE`, `NRP`, `DOMAIN_NAME`, `IP_ADDRESS`).

| Source gold label | Taxonomy category | Gold spans | Records |
|---|---|---:|---:|
| `GPE` | ADDRESS | 140 | 108 |
| `STREET_ADDRESS` | ADDRESS | 209 | 121 |
| `ZIP_CODE` | ADDRESS | 10 | 10 |
| `DATE_TIME` | DATE | 32 | 32 |
| `EMAIL_ADDRESS` | EMAIL | 15 | 15 |
| `CREDIT_CARD` | ID | 49 | 49 |
| `IBAN_CODE` | ID | 6 | 6 |
| `US_DRIVER_LICENSE` | ID | 0 | 0 |
| `US_SSN` | ID | 9 | 9 |
| `PERSON` | PERSON | 251 | 191 |
| `PHONE_NUMBER` | PHONE | 18 | 15 |

## Systems compared (all frozen / zero-shot)

- **Secure-RAG (Hybrid)** — general-purpose detector profile `hybrid` (regex + spaCy NER + contextual names), policy `default`, transform `redaction` with `[CATEGORY_MASKED]` placeholders.
- **Secure-RAG (Medical)** — production detector profile `medical` (regex + domain terms/patterns + spaCy NER + contextual names), policy `medical`, transform `redaction` with `[CATEGORY_MASKED]` placeholders.
- **Presidio (Default)** — analyzer `2.2.366`, anonymizer `2.2.366`, spaCy `en_core_web_sm`, default recognizer registry, context enhancer, and score thresholds; stock default.yaml NLP config with spaCy model set from en_core_web_lg to installed en_core_web_sm; replace placeholders `[CATEGORY]` (no custom recognizers, no threshold changes).

## Table 1. Head-to-head OOD results (400 records, 739 gold spans)

Entity precision/recall/F1/F2 use exact span boundaries + taxonomy category. FPR is character-level `fp/(fp+tn)` against gold spans, matching the repository's JISA v1/`privacy_eval` convention because there are no exhaustively annotated negative spans for entity-level TN. Masking recall is the fraction of present gold values removed from text (normalized substring + regex loose matching, same contract as `benchmarks/privacy_eval.py`). Residual-leak records have ≥1 unmasked gold PII value.

| System | Entity Precision | Entity Recall | Entity F1 | Entity F2 | FPR (char) | Masking Recall | Residual-Leak Records | Mean Latency (ms/record) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Secure-RAG (Hybrid) | 0.4305 | 0.3518 | 0.3872 | 0.3652 | 0.0554 | 0.6455 (477/739) | 147 / 400 (0.3675) | 4.37 |
| Secure-RAG (Medical) | 0.4305 | 0.3518 | 0.3872 | 0.3652 | 0.0554 | 0.6455 (477/739) | 147 / 400 (0.3675) | 4.25 |
| Presidio (Default) | 0.4363 | 0.4263 | 0.4312 | 0.4282 | 0.0481 | 0.6631 (490/739) | 141 / 400 (0.3525) | 5.40 |

## Table 2. Per-category recall breakdown

| Category | Gold spans | Secure-RAG Hybrid Entity Recall | Secure-RAG Medical Entity Recall | Presidio Default Entity Recall | Secure-RAG Hybrid Masking Recall | Secure-RAG Medical Masking Recall | Presidio Default Masking Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| PERSON | 251 | 0.5618 (141/251) | 0.5618 (141/251) | 0.5657 (142/251) | 0.8127 (204/251) | 0.8127 (204/251) | 0.6614 (166/251) |
| PHONE | 18 | 0.0000 (0/18) | 0.0000 (0/18) | 0.6111 (11/18) | 0.0000 (0/18) | 0.0000 (0/18) | 0.8889 (16/18) |
| EMAIL | 15 | 0.6667 (10/15) | 0.6667 (10/15) | 1.0000 (15/15) | 1.0000 (15/15) | 1.0000 (15/15) | 1.0000 (15/15) |
| DATE | 32 | 0.0312 (1/32) | 0.0312 (1/32) | 0.8125 (26/32) | 0.2188 (7/32) | 0.2188 (7/32) | 1.0000 (32/32) |
| ADDRESS | 359 | 0.1699 (61/359) | 0.1699 (61/359) | 0.1643 (59/359) | 0.5655 (203/359) | 0.5655 (203/359) | 0.5515 (198/359) |
| ID | 64 | 0.7344 (47/64) | 0.7344 (47/64) | 0.9688 (62/64) | 0.7500 (48/64) | 0.7500 (48/64) | 0.9844 (63/64) |

## Table 3. Per-source-gold-label entity recall (failure diagnosis)

| Source label | Category | Gold spans | Secure-RAG Hybrid | Secure-RAG Medical | Presidio Default |
|---|---|---:|---:|---:|---:|
| `GPE` | ADDRESS | 140 | 0.4071 (57/140) | 0.4071 (57/140) | 0.4143 (58/140) |
| `STREET_ADDRESS` | ADDRESS | 209 | 0.0191 (4/209) | 0.0191 (4/209) | 0.0048 (1/209) |
| `ZIP_CODE` | ADDRESS | 10 | 0.0000 (0/10) | 0.0000 (0/10) | 0.0000 (0/10) |
| `DATE_TIME` | DATE | 32 | 0.0312 (1/32) | 0.0312 (1/32) | 0.8125 (26/32) |
| `EMAIL_ADDRESS` | EMAIL | 15 | 0.6667 (10/15) | 0.6667 (10/15) | 1.0000 (15/15) |
| `CREDIT_CARD` | ID | 49 | 0.9592 (47/49) | 0.9592 (47/49) | 0.9592 (47/49) |
| `IBAN_CODE` | ID | 6 | 0.0000 (0/6) | 0.0000 (0/6) | 1.0000 (6/6) |
| `US_SSN` | ID | 9 | 0.0000 (0/9) | 0.0000 (0/9) | 1.0000 (9/9) |
| `PERSON` | PERSON | 251 | 0.5618 (141/251) | 0.5618 (141/251) | 0.5657 (142/251) |
| `PHONE_NUMBER` | PHONE | 18 | 0.0000 (0/18) | 0.0000 (0/18) | 0.6111 (11/18) |

## Failure analysis

- **Overall:** Secure-RAG (Medical) entity recall 0.3518, precision 0.4305, masking recall 0.6455, residual-leak records 147/400; Presidio (Default) entity recall 0.4263, precision 0.4363, masking recall 0.6631, residual-leak records 141/400. Secure-RAG (Hybrid) entity recall 0.3518 and masking recall 0.6455.
- **Hybrid vs Medical:** both Secure-RAG profiles produced identical 604 predicted spans and identical entity/masking metrics on this OOD sample; medical-only domain detectors added no extra spans here.
- **Per-category detector recall vs Presidio:**
  - PERSON: Medical 0.5618 (141/251), Hybrid 0.5618, Presidio 0.5657 (142/251); Secure-RAG (Medical) is comparable with Presidio.
  - PHONE: Medical 0.0000 (0/18), Hybrid 0.0000, Presidio 0.6111 (11/18); Secure-RAG (Medical) trails Presidio.
  - EMAIL: Medical 0.6667 (10/15), Hybrid 0.6667, Presidio 1.0000 (15/15); Secure-RAG (Medical) trails Presidio.
  - DATE: Medical 0.0312 (1/32), Hybrid 0.0312, Presidio 0.8125 (26/32); Secure-RAG (Medical) trails Presidio.
  - ADDRESS: Medical 0.1699 (61/359), Hybrid 0.1699, Presidio 0.1643 (59/359); Secure-RAG (Medical) is comparable with Presidio.
  - ID: Medical 0.7344 (47/64), Hybrid 0.7344, Presidio 0.9688 (62/64); Secure-RAG (Medical) trails Presidio.
- **Where Secure-RAG (Medical) misses OOD entities Presidio catches:** `DATE_TIME` (1/32 vs Presidio 26/32); `EMAIL_ADDRESS` (10/15 vs Presidio 15/15); `IBAN_CODE` (0/6 vs Presidio 6/6); `US_SSN` (0/9 vs Presidio 9/9); `PHONE_NUMBER` (0/18 vs Presidio 11/18).
- **False-positive drivers (top predicted labels):**
  - Secure-RAG (Hybrid): `ORG`=162, `PERSON`=99, `GPE`=47, `ADDRESS`=11 (char FPR 0.0554).
  - Secure-RAG (Medical): `ORG`=162, `PERSON`=99, `GPE`=47, `ADDRESS`=11 (char FPR 0.0554).
  - Presidio (Default): `DATE_TIME`=205, `PERSON`=91, `LOCATION`=67, `URL`=19 (char FPR 0.0481).
- **Masking vs entity recall:** exact entity metrics penalize wrong labels/boundaries, while masking recall counts a present value as removed whenever redaction covers it. On this sample the gap is 0.2936 for Secure-RAG (Medical) and 0.2368 for Presidio (Default); residual-leak records still capture missed values at the record level.
- **Latency:** mean masking latency per record — Secure-RAG (Hybrid) 4.37 ms, Secure-RAG (Medical) 4.25 ms, Presidio (Default) 5.40 ms.
- **Support caveat:** the deterministic sample is not label-balanced; per-category support is PERSON=251, PHONE=18, EMAIL=15, DATE=32, ADDRESS=359, ID=64 spans. Small buckets (especially PHONE, EMAIL, DATE, ID) make single-category differences noisy.
- **Scope caveat:** this is a synthetic English corpus, not real clinical text and not the JISA v1 Indian-PHI corpus; corpus-specific numbers are not evidence of end-to-end privacy or regulatory compliance.

## Method notes and scope

- **Zero-shot guarantee:** rules, detectors, policies, transforms, and Presidio recognizer thresholds were not edited or tuned for this OOD sample. Secure-RAG uses the existing library profiles/policies unchanged.
- **Entity metrics:** exact `(start, end, category)` match against mapped gold spans; predicted labels outside the six-category mapping become `OTHER` and still count as false positives. F1 and F2 use standard `beta=1` and `beta=2` harmonic means.
- **Masking metrics:** a present gold value counts as masked only if it is absent from the masked text under normalized substring plus regex loose matching (same contract as `benchmarks/privacy_eval.py`); residual-leak records contain ≥1 unmasked gold value. Duplicate values are counted per gold span.
- **Latency:** mean wall-clock masking time per record after a one-time warm-up of each engine; cold-start/model-loading time is excluded.
- **Reproduce:** `python3 benchmarks/run_ood_comparison.py`; the script downloads the pinned MIT dataset to `.cache/jisa_v2/` (gitignored), verifies its SHA-256, and rewrites the manifest, JSON, Markdown report, and `reports/jisa_v2/SHA256SUMS` entries.
- **Known caveats:** the Presidio Research synthetic corpus shares Presidio-oriented entity conventions and is English/synthetic; the deterministic sample is not label-balanced; this evaluates detection and masking only (not retrieval utility, LLM answers, embedding inversion, query-side privacy, or compliance). Numbers do not generalize to real clinical records or the JISA v1 corpus.
- **Artifact hashes:** `reports/jisa_v2/iter2_ood_dataset_manifest.json`, `reports/jisa_v2/iter2_ood_comparison.json`, and `reports/jisa_v2/iter2_ood_comparison.md` are hashed in `reports/jisa_v2/SHA256SUMS`.
