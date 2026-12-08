import hashlib
import json
from pathlib import Path

from benchmarks._common import (
    DATASET_PATH,
    QUERIES_PATH,
    load_records,
    mask_text_for_production,
)

PRE = Path("tests/golden/masked_corpus_pre_phase3.json")
POST = Path("tests/golden/masked_corpus_phase3.json")

# Phase 3 intentional changes from the pre-refactor snapshot:
#   * five raw-name leak fixes (MED046, MED052, MED096, MED110, MED120);
#   * single-pass detection no longer re-masks field labels ("Aadhaar", "PAN",
#     "DOB", "MRN") as [ORG_MASKED];
#   * person-name spans spaCy mislabelled as ORG/GPE are now [NAME_MASKED].
# Any record outside this set changing is drift and must be inspected.
ALLOWED_CHANGES = frozenset(
    {
        "MED002", "MED003", "MED004", "MED007", "MED008", "MED009", "MED010",
        "MED011", "MED013", "MED014", "MED015", "MED016", "MED017", "MED018",
        "MED019", "MED020", "MED021", "MED024", "MED026", "MED027", "MED028",
        "MED029", "MED031", "MED032", "MED034", "MED035", "MED037", "MED039",
        "MED040", "MED042", "MED043", "MED046", "MED048", "MED050", "MED052",
        "MED053", "MED054", "MED055", "MED056", "MED057", "MED058", "MED059",
        "MED060", "MED061", "MED062", "MED063", "MED064", "MED066", "MED067",
        "MED068", "MED069", "MED070", "MED071", "MED073", "MED077", "MED078",
        "MED082", "MED083", "MED084", "MED085", "MED086", "MED087", "MED088",
        "MED089", "MED090", "MED091", "MED092", "MED093", "MED094", "MED095",
        "MED096", "MED097", "MED098", "MED099", "MED102", "MED105", "MED106",
        "MED107", "MED108", "MED109", "MED110", "MED112", "MED113", "MED114",
        "MED116", "MED118", "MED119", "MED120",
    }
)


def test_output_matches_post_phase3_snapshot():
    expected = json.loads(POST.read_text(encoding="utf-8"))["records"]
    records = load_records()
    actual = {
        rid: mask_text_for_production(record["text"]) for rid, record in sorted(records.items())
    }
    assert actual == expected


def test_only_allowlisted_records_changed_from_pre():
    pre = json.loads(PRE.read_text(encoding="utf-8"))["records"]
    post = json.loads(POST.read_text(encoding="utf-8"))["records"]
    changed = {rid for rid in pre if pre[rid] != post.get(rid)}
    assert changed == set(ALLOWED_CHANGES)


def test_snapshot_provenance_hashes_match():
    payload = json.loads(POST.read_text(encoding="utf-8"))
    assert payload["dataset_sha256"] == hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    assert payload["queries_sha256"] == hashlib.sha256(QUERIES_PATH.read_bytes()).hexdigest()


def test_residual_leak_records_are_clean_in_the_snapshot():
    records = load_records()
    post = json.loads(POST.read_text(encoding="utf-8"))["records"]
    for rid in ("MED046", "MED052", "MED096", "MED110", "MED120"):
        assert records[rid]["pii"]["name"] not in post[rid], rid
