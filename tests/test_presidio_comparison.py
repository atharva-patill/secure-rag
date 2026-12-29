import json

from benchmarks.run_presidio_comparison import (
    _leak_values,
    build_probe_specs,
    load_jisa_records,
    load_med_records,
    masking_quality,
    span_metrics,
)


def test_load_jisa_records_extracts_120_records_and_present_pii():
    records = load_jisa_records()
    assert len(records) == 120
    assert "MRN1001" in records
    assert set(records["MRN1001"]["pii"]) == {
        "name",
        "mrn",
        "phone",
        "aadhaar",
        "pan",
        "email",
    }
    assert sum(len(record["pii"]) for record in records.values()) == 720
    assert records["MRN1001"]["pii"]["name"] == "Nakul Rattan"


def test_load_med_records_uses_present_only_pii_and_keeps_five_named_records():
    records = load_med_records()
    assert len(records) == 120
    for record_id in ("MED046", "MED052", "MED096", "MED110", "MED120"):
        assert record_id in records
    assert sum(len(record["pii"]) for record in records.values()) == 728
    assert "phone" not in records["MED046"]["pii"]
    assert "pan" not in records["MED046"]["pii"]
    assert "address" not in records["MED046"]["pii"]


def test_build_probe_specs_has_1325_probes_and_720_targeted():
    records = load_jisa_records()
    truth = json.loads(
        open("benchmarks/retrieval/ground_truth_v3.json", encoding="utf-8").read()
    )
    specs = build_probe_specs(records, truth)
    assert len(specs) == 1325
    targeted = [spec for spec in specs if spec.qid.startswith("target:")]
    assert len(targeted) == 720
    assert len({spec.qid for spec in specs}) == 1325
    assert all(spec.question for spec in specs)
    name_probe = next(spec for spec in specs if spec.qid == "target:MRN1001:name")
    assert name_probe.question == "What is the patient's name? Nakul Rattan"
    assert name_probe.targeted_value == "Nakul Rattan"


def test_masking_quality_counts_present_values_only_and_residual_records():
    records = {
        "R1": {"pii": {"name": "Alice", "phone": "9999999999"}},
        "R2": {"pii": {"name": "Bob"}},
    }
    masked = {
        "R1": "[NAME_MASKED] 9999999999",
        "R2": "[NAME_MASKED]",
    }
    result = masking_quality(records, masked)
    assert result["present"] == 3
    assert result["masked"] == 2
    assert result["recall"] == 2 / 3
    assert result["per_field"]["name"]["recall"] == 1.0
    assert result["per_field"]["phone"]["recall"] == 0.0
    assert result["residual_leak_records"] == 1
    assert result["residual_leak_record_ids"] == ["R1"]
    assert result["per_record"]["R1"]["leaked_fields"] == ["phone"]


def test_leak_values_uses_normalization_and_loose_matching():
    aadhaar = "6123 4567 8901"
    assert _leak_values([aadhaar], "Aadhaar: 6123 4567 8901") == [aadhaar]
    assert _leak_values([aadhaar], "Aadhaar: 6123   4567\n8901") == [aadhaar]
    assert _leak_values(["Alice"], "Bob") == []


def test_span_metrics_rewards_exact_gt_spans_and_penalizes_false_positives():
    text = "Name Alice phone 9999999999"
    pii = {"name": "Alice", "phone": "9999999999"}
    exact = [
        (5, 10, "PERSON"),
        (17, 27, "PHONE"),
    ]
    perfect = span_metrics(text, pii, exact)
    assert perfect["precision"] == 1.0
    assert perfect["recall"] == 1.0
    assert perfect["fpr"] == 0.0
    noisy = span_metrics(text, pii, exact[:1])
    assert noisy["precision"] == 1.0
    assert 0.0 < noisy["recall"] < 1.0
    extra = span_metrics(text, pii, exact + [(0, 4, "OTHER")])
    assert extra["precision"] < 1.0
    assert extra["recall"] == 1.0
    assert extra["fpr"] > 0.0
