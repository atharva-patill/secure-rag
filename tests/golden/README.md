# Golden masking snapshots

`masked_corpus_pre_phase3.json` was captured from `master` at `c16e601`
before the Phase 3 decoupling refactor. It records the production masking
output of `benchmarks._common.mask_text_for_production` for all 120
records, plus the SHA-256 of the dataset and query files.

It is a **review artifact**, not the expected output of the new code. The
only records allowed to differ in `masked_corpus_phase3.json` are the five
intentional residual-name fixes (`MED046`, `MED052`, `MED096`, `MED110`,
`MED120`); see `tests/test_golden_masking.py`.

Queries are never masked, so no query-text snapshot exists. The query file
hash is stored to prove it was not modified.
