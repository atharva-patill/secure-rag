import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.run_ood_comparison import (
    GoldSpan,
    OODRecord,
    Prediction,
    _value_present,
    canonical_ood_label,
    ensure_source_dataset,
    entity_scores,
    mapped_gold_spans,
    score_predictions,
    select_ood_records,
)

REPORT_DIR = Path("reports/jisa_v2")
REPORT_JSON = REPORT_DIR / "iter2_ood_comparison.json"
REPORT_MD = REPORT_DIR / "iter2_ood_comparison.md"
MANIFEST_JSON = REPORT_DIR / "iter2_ood_dataset_manifest.json"
SHA256SUMS = REPORT_DIR / "SHA256SUMS"
SYSTEM_IDS = {"secure_rag_hybrid", "secure_rag_medical", "presidio_default"}


def _load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _span_record(text, spans):
    return {
        "full_text": text,
        "spans": [
            {
                "entity_type": label,
                "entity_value": value,
                "start_position": start,
                "end_position": end,
            }
            for label, value, start, end in spans
        ],
    }


def test_iter2_artifacts_exist_and_have_expected_consistency():
    data = _load_json(REPORT_JSON)
    manifest = _load_json(MANIFEST_JSON)
    assert data["schema_version"] == "jisa-v2-iter2-ood-public-comparison"
    assert manifest["schema_version"] == "jisa-v2-iter2-ood-dataset-manifest"
    assert data["experiment"]["sample_size"] == 400
    assert data["experiment"]["zero_shot"] is True
    assert set(data["results"]) == SYSTEM_IDS
    assert set(data["summary"]) == SYSTEM_IDS
    assert manifest["selection"]["sample_size"] == 400
    assert manifest["selection"]["eligible_records"] == 1254
    assert manifest["sample_gold_counts"]["total_spans"] == 739
    assert manifest["selection"]["sample_sha256"] == data["dataset"]["selection"][
        "sample_sha256"
    ]
    assert (
        manifest["dataset"]["source_sha256"] == data["dataset"]["source_sha256"]
    )
    manifest_digest = hashlib.sha256(MANIFEST_JSON.read_bytes()).hexdigest()
    assert (
        data["input_sha256"]["reports/jisa_v2/iter2_ood_dataset_manifest.json"]
        == manifest_digest
    )
    for source_file in (
        "benchmarks/run_ood_comparison.py",
        "benchmarks/baselines/presidio_adapter.py",
    ):
        assert (
            data["source_files_sha256"][source_file]
            == hashlib.sha256(Path(source_file).read_bytes()).hexdigest()
        )
    for system_id in SYSTEM_IDS:
        result = data["results"][system_id]
        for metric in ("precision", "recall", "f1", "f2"):
            value = result["entity_metrics"][metric]
            assert isinstance(value, float)
            assert 0.0 <= value <= 1.0
        assert 0.0 <= result["char_metrics"]["fpr"] <= 1.0
        assert 0 <= result["masking"]["residual_leak_records"] <= 400
        assert result["latency"]["mean_ms_per_record"] >= 0.0


def test_iter2_artifact_deterministic_counts_are_pinned():
    data = _load_json(REPORT_JSON)
    expected = {
        "secure_rag_hybrid": (260, 344, 479, 477, 147),
        "secure_rag_medical": (260, 344, 479, 477, 147),
        "presidio_default": (315, 407, 424, 490, 141),
    }
    for system_id, (tp, fp, fn, masked, leaks) in expected.items():
        result = data["results"][system_id]
        entity = result["entity_metrics"]
        masking = result["masking"]
        assert (entity["tp"], entity["fp"], entity["fn"]) == (tp, fp, fn)
        assert masking["present_values"] == 739
        assert masking["masked_values"] == masked
        assert masking["residual_leak_records"] == leaks


def test_sha256sums_cover_iter1_untouched_and_iter2_artifacts():
    entries = {}
    for line in SHA256SUMS.read_text(encoding="utf-8").splitlines():
        digest, rel_path = line.split("  ", 1)
        entries[rel_path] = digest
    assert entries[
        "reports/jisa_v2/iter1_presidio_comparison.md"
    ] == "c350e230b177b386d9af6d71a2993598b7bf6cfbab7ec5af6495b3f607c1bbbb"
    assert entries[
        "reports/jisa_v2/iter1_presidio_comparison.json"
    ] == "4dad04e89a1394644aa40d2578f0d07b736b20d508d761b328e5da2b24d9b966"
    for rel_path in (
        "reports/jisa_v2/iter2_ood_dataset_manifest.json",
        "reports/jisa_v2/iter2_ood_comparison.json",
        "reports/jisa_v2/iter2_ood_comparison.md",
    ):
        assert (
            entries[rel_path]
            == hashlib.sha256(Path(rel_path).read_bytes()).hexdigest()
        )


def test_iter2_markdown_contains_required_tables_provenance_and_scope():
    text = REPORT_MD.read_text(encoding="utf-8")
    assert "Dataset provenance and sampling" in text
    assert "MIT" in text
    assert "data-privacy-stack/presidio-research" in text
    assert "Table 1. Head-to-head" in text
    assert "Table 2. Per-category recall" in text
    assert "Failure analysis" in text
    assert "document-side" in text
    assert "not evidence of end-to-end privacy" in text
    for label in (
        "Secure-RAG (Hybrid)",
        "Secure-RAG (Medical)",
        "Presidio (Default)",
    ):
        assert label in text


def test_ood_label_mapping_and_gold_span_filtering():
    assert canonical_ood_label("PERSON") == "PERSON"
    assert canonical_ood_label("LOCATION") == "ADDRESS"
    assert canonical_ood_label("MRN") == "ID"
    assert canonical_ood_label("ORG") == "OTHER"
    text = "Alice lives in Paris"
    mapped = mapped_gold_spans(
        _span_record(
            text,
            [
                ("PERSON", "Alice", 0, 5),
                ("GPE", "Paris", 15, 20),
                ("ORGANIZATION", "Alice", 0, 5),
            ],
        )
    )
    assert [(span.category, span.value) for span in mapped] == [
        ("PERSON", "Alice"),
        ("ADDRESS", "Paris"),
    ]


def test_select_ood_records_is_deterministic_and_filters_eligible():
    source_records = [
        _span_record("Alice alice@example.com", [
            ("PERSON", "Alice", 0, 5),
            ("EMAIL_ADDRESS", "alice@example.com", 6, 23),
        ]),
        _span_record("Only org", [("ORGANIZATION", "org", 5, 8)]),
        _span_record("Bob 123-456", [("PHONE_NUMBER", "123-456", 4, 11)]),
        _span_record("Carol 1970", [
            ("PERSON", "Carol", 0, 5),
            ("DATE_TIME", "1970", 6, 10),
        ]),
    ]
    first, eligible = select_ood_records(
        source_records, sample_size=2, seed=7
    )
    second, _ = select_ood_records(source_records, sample_size=2, seed=7)
    assert eligible == 3
    assert first == second
    assert len(first) == 2
    assert all(record.source_index != 1 for record in first)
    assert [record.source_index for record in first] == sorted(
        record.source_index for record in first
    )
    assert [record.record_id for record in first] == ["OOD0001", "OOD0002"]
    with pytest.raises(ValueError):
        select_ood_records(source_records, sample_size=4, seed=7)


def test_ensure_source_dataset_verifies_cached_sha256(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_bytes(b'[{"full_text": "Alice", "spans": []}]')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert ensure_source_dataset(path, expected_sha256=digest) == path
    with pytest.raises(RuntimeError):
        ensure_source_dataset(path, expected_sha256="0" * 64)


def test_entity_scores_formulas():
    scores = entity_scores(tp=2, fp=1, fn=1)
    precision = 2 / 3
    recall = 2 / 3
    assert scores["precision"] == pytest.approx(precision)
    assert scores["recall"] == pytest.approx(recall)
    assert scores["f1"] == pytest.approx(precision)
    assert scores["f2"] == pytest.approx(precision)
    zeros = entity_scores(tp=0, fp=0, fn=0)
    assert all(value == 0.0 for value in zeros.values())


def test_value_present_matches_repository_normalization_and_loose_match():
    assert _value_present("Alice  Smith", "alice    smith")
    assert _value_present("460-89-9847", "SSN: 460-89-9847")
    assert not _value_present("999", "no digits")
    assert not _value_present("", "anything")


def test_score_predictions_computes_entity_masking_and_leak_metrics():
    records = [
        OODRecord(
            record_id="R1",
            source_index=0,
            text="Alice 999",
            gold_spans=(
                GoldSpan(0, 5, "Alice", "PERSON", "PERSON"),
                GoldSpan(6, 9, "999", "US_SSN", "ID"),
            ),
        ),
        OODRecord(
            record_id="R2",
            source_index=1,
            text="Bob",
            gold_spans=(GoldSpan(0, 3, "Bob", "PERSON", "PERSON"),),
        ),
    ]
    predictions = {
        "R1": [
            Prediction(0, 5, "PERSON", "PERSON"),
            Prediction(6, 9, "PHONE", "PHONE"),
        ],
        "R2": [],
    }
    masked_texts = {"R1": "[PERSON] 999", "R2": "Bob"}
    timings = {"R1": 0.1, "R2": 0.3}
    scored = score_predictions(records, masked_texts, predictions, timings)
    entity = scored["entity_metrics"]
    assert (entity["tp"], entity["fp"], entity["fn"]) == (1, 1, 2)
    assert entity["precision"] == pytest.approx(0.5)
    assert entity["recall"] == pytest.approx(1 / 3)
    assert entity["by_category"]["PERSON"]["fp"] == 0
    assert entity["by_category"]["ID"]["fn"] == 1
    assert entity["by_category"]["PHONE"]["fp"] == 1
    assert entity["false_positives_by_predicted_label"] == {"PHONE": 1}
    masking = scored["masking"]
    assert masking["present_values"] == 3
    assert masking["masked_values"] == 1
    assert masking["recall"] == pytest.approx(1 / 3)
    assert masking["per_category"]["PERSON"]["recall"] == pytest.approx(0.5)
    assert masking["per_category"]["ID"]["recall"] == 0.0
    assert masking["residual_leak_records"] == 2
    assert masking["residual_leak_value_count"] == 2
    assert masking["residual_leak_record_ids"] == ["R1", "R2"]
    assert scored["latency"]["mean_ms_per_record"] == pytest.approx(200.0)
