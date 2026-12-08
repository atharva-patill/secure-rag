import json
from pathlib import Path

import pytest

from benchmarks._common import load_records, mask_text_for_production, pii_leaks
from secure_rag.detection import load_detector_stack
from secure_rag.masker import mask_text
from secure_rag.policies import load_policy

RESIDUAL_RECORDS = ("MED046", "MED052", "MED096", "MED110", "MED120")


def _record(record_id):
    with Path("benchmarks/dataset.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if record["record_id"] == record_id:
                return record
    raise KeyError(record_id)


@pytest.mark.parametrize("record_id", RESIDUAL_RECORDS)
def test_residual_name_is_masked(record_id):
    record = _record(record_id)
    masked = mask_text(
        record["text"],
        policy=load_policy("medical"),
        detectors=load_detector_stack("medical"),
    )
    assert record["pii"]["name"] not in masked
    assert "[NAME_MASKED]" in masked


def test_full_corpus_has_zero_present_pii_after_masking():
    leaks = {
        record_id: record["pii"]
        for record_id, record in load_records().items()
        if pii_leaks(mask_text_for_production(record["text"]), record["pii"])
    }
    assert leaks == {}
