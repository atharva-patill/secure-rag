import hashlib
import json
from pathlib import Path

REPORT_DIR = Path("reports/jisa_v2")
REPORT_JSON = REPORT_DIR / "iter1_presidio_comparison.json"
REPORT_MD = REPORT_DIR / "iter1_presidio_comparison.md"
FIVE_MED_RECORDS = ("MED046", "MED052", "MED096", "MED110", "MED120")
CONFIG_IDS = {
    "raw",
    "post_retrieval",
    "pre_embedding_secure_rag",
    "pre_embedding_presidio",
}


def _json():
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


def test_iter1_artifacts_exist_and_have_expected_schema():
    assert REPORT_JSON.exists()
    assert REPORT_MD.exists()
    data = _json()
    assert data["schema_version"] == "jisa-v2-iter1-presidio-comparison"
    assert data["experiment_seeds"] == [42, 43, 44]
    assert data["k"] == 5
    assert data["dataset"]["records"] == 120
    assert data["ground_truth"]["queries"] == 605
    assert data["med_dataset"]["records"] == 120


def test_retrieval_utility_has_all_seed_config_rows_and_metrics():
    data = _json()
    rows = data["retrieval_utility"]["per_seed"]
    assert len(rows) == 12
    assert {row["seed"] for row in rows} == {42, 43, 44}
    assert {row["configuration"] for row in rows} == CONFIG_IDS
    for row in rows:
        for metric in ("recall@5", "precision@5", "mrr@5", "ndcg@5"):
            assert isinstance(row[metric], float)
            assert 0.0 <= row[metric] <= 1.0


def test_threat_model_probe_counts_and_both_systems_present():
    data = _json()
    counts = data["threat_model"]["probe_counts"]
    assert counts["retrieval_probes"] == 1325
    assert counts["targeted_entity_probes"] == 720
    configs = data["threat_model"]["summary"]
    assert CONFIG_IDS <= set(configs)
    for config_id in CONFIG_IDS:
        attacker = configs[config_id]["retrieval_attacker"]
        assert attacker["queries"] == 1325
        assert attacker["targeted_entity_queries"] == 720


def test_detector_accuracy_and_masking_quality_cover_both_systems_and_five_records():
    data = _json()
    for corpus_key in ("jisa_v1_corpus", "med_corpus"):
        for system in ("secure_rag_medical", "presidio_default"):
            assert system in data["detector_accuracy"][corpus_key]
            assert system in data["masking_quality"][corpus_key]
            overall = data["detector_accuracy"][corpus_key][system]["overall"]
            for field in ("precision", "recall", "fpr"):
                assert 0.0 <= overall[field] <= 1.0
            quality = data["masking_quality"][corpus_key][system]
            assert 0 <= quality["residual_leak_records"] <= 120
            assert 0.0 <= quality["recall"] <= 1.0
    checks = data["detector_accuracy"]["med_corpus"]["med_record_checks"]
    for record_id in FIVE_MED_RECORDS:
        assert record_id in checks
        for system in ("secure_rag_medical", "presidio_default"):
            assert system in checks[record_id]


def test_overhead_has_masking_latency_and_payload_bytes():
    data = _json()
    configs = data["overhead"]["configurations"]
    assert CONFIG_IDS <= set(configs)
    for config_id in CONFIG_IDS:
        assert configs[config_id]["mean_indexing_seconds"] >= 0.0
        assert configs[config_id]["index_payload_bytes"] > 0
    presidio = configs["pre_embedding_presidio"]["masking"]
    assert "mean_analyze_ms_per_record" in presidio
    assert "mean_anonymize_ms_per_record" in presidio
    assert "mean_ms_per_record" in presidio


def test_json_records_matching_input_and_code_sha256_hashes():
    data = _json()
    path = Path("data/sample_patient_data.txt")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert data["input_sha256"]["data/sample_patient_data.txt"] == expected
    for name in (
        "benchmarks/baselines/presidio_adapter.py",
        "benchmarks/run_presidio_comparison.py",
    ):
        assert (
            data["source_files_sha256"][name]
            == hashlib.sha256(Path(name).read_bytes()).hexdigest()
        )


def test_markdown_contains_comparison_tables_and_scope_notes():
    text = REPORT_MD.read_text(encoding="utf-8")
    assert "Presidio (Default)" in text
    assert "Secure-RAG (Medical)" in text
    for record_id in FIVE_MED_RECORDS:
        assert record_id in text
    assert "1325" in text.replace(",", "")
    assert "720" in text
    assert "document-side" in text.lower()
