# Golden masking snapshots

`masked_corpus_pre_phase3.json` was captured from `master` at `c16e601`
before the Phase 3 decoupling refactor. It records the production masking
output of `benchmarks._common.mask_text_for_production` for all 120
records, plus the SHA-256 of the dataset and query files.

`masked_corpus_phase3.json` is the reviewed post-Phase-3 output and the
expected value in `tests/test_golden_masking.py`. Its `version` field is
`0.2.0a4`, the version Phase 3 publishes.

It is a **review artifact**, not the expected output of the new code.

## Intentional changes from the pre snapshot

`tests/test_golden_masking.py` asserts that the only records differing
between the two snapshots are an explicit 88-record allowlist:

- **Five raw-name leak fixes:** `MED046`, `MED052`, `MED096`, `MED110`,
  `MED120` (previously untagged or `PRODUCT`-tagged by `en_core_web_sm`).
- **Field-label re-masking removed:** single-pass detection means spaCy no
  longer runs on already-mutated text and re-masks words like `Aadhaar`,
  `PAN`, `DOB`, and `MRN` as `[ORG_MASKED]`. These are field labels, not
  personal data.
- **Name category corrections:** person names that spaCy had masked as
  `[ORG_MASKED]` or `[ADDRESS_MASKED]` are now `[NAME_MASKED]`. The same
  span is replaced; only the category is corrected.

No present PII value from any record's `pii` dict remains visible in the
post snapshot. Any record outside the allowlist changing in future is
drift and fails the test.

Queries are never masked, so no query-text snapshot exists. The query file
hash is stored to prove it was not modified.
