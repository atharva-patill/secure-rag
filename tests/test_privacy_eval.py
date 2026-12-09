import math

import numpy as np
import pytest

from benchmarks.privacy_eval import (
    compute_detector_span_metrics,
    compute_doc_leakage,
    compute_masking_recall,
    leakage_for_searches,
    present_pii_values,
    run_phi_in_answer,
    summarize_leakage,
    summarize_utility,
    utility_for_searches,
)
from secure_rag.detection import RegexDetector
from secure_rag.policies import DefaultPolicy


def _record(record_id, name, phone):
    return {
        "record_id": record_id,
        "text": f"{name} was seen today. Contact: {phone}.",
        "pii": {"name": name, "phone": phone, "address": "12 MG Road"},
    }


def test_document_leakage_is_per_record_not_corpus_wide():
    record_a = _record("A", "Alice Kumar", "9876543210")
    record_b = _record("B", "Bob Singh", "9123456780")
    present_a = present_pii_values(record_a)

    assert set(present_a) == {"name", "phone"}

    leaked, total = compute_doc_leakage([record_b["text"]], present_a)
    assert (leaked, total) == (0, 2)

    leaked, total = compute_doc_leakage([record_a["text"]], present_a)
    assert (leaked, total) == (2, 2)


def test_masking_recall_ignores_fields_absent_from_text():
    record = {
        "record_id": "A",
        "text": "Bob Singh was seen today.",
        "pii": {"name": "Bob Singh", "address": "12 MG Road", "phone": "9876543210"},
    }
    recall = compute_masking_recall(record, "[NAME_MASKED] was seen today.")
    assert recall["name"] == 1.0
    assert recall["address"] is None
    assert recall["phone"] is None
    assert recall["pan"] is None


def test_masking_recall_flags_surviving_present_value():
    record = {
        "record_id": "A",
        "text": "Bob Singh was seen today.",
        "pii": {"name": "Bob Singh"},
    }
    assert compute_masking_recall(record, "Bob Singh was seen today.")["name"] == 0.0


def test_multi_query_retrieval_leakage_aggregation():
    record = _record("A", "Alice Kumar", "9876543210")
    queries = [{"qid": "A_Q1", "question": "q1"}, {"qid": "A_Q2", "question": "q2"}]
    searches = {
        "A_Q1": [(0, "unrelated context")],
        "A_Q2": [(0, "Alice Kumar, phone 9876543210")],
    }
    result = leakage_for_searches(record, queries, searches, k=5)
    assert result["queries"] == 2
    assert result["total_pairs"] == 4
    assert result["leaked_pairs"] == 2
    assert result["any_query_leak"] == {"name": True, "phone": True}
    assert result["any_query_leak_rate"] == 1.0

    summary = summarize_leakage({"A": result})
    assert summary["total_pairs"] == 4
    assert summary["leaked_pairs"] == 2
    assert summary["records_with_any_leak"] == 1


def test_utility_metrics_use_ranked_records():
    searches = {"A_Q1": [(0, "chunk"), (1, "chunk")]}
    result = utility_for_searches("A", [{"qid": "A_Q1"}], searches, ["A", "B"], [1, 2])
    assert result["A_Q1"]["k_1"]["recall"] == 1.0
    assert result["A_Q1"]["k_1"]["ndcg"] == 1.0
    assert result["A_Q1"]["k_2"]["precision"] == pytest.approx(0.5)
    summary = summarize_utility(result, [1, 2])
    assert summary["k_1"]["recall"]["mean"] == 1.0


def test_utility_uses_anchor_derived_relevant_set():
    searches = {"A_Q1": [(0, "chunk")]}
    record_map = ["A", "B"]
    strict = utility_for_searches("A", [{"qid": "A_Q1"}], searches, record_map, [1])
    assert strict["A_Q1"]["k_1"]["recall"] == 1.0

    anchor_multi = utility_for_searches(
        "A", [{"qid": "A_Q1"}], searches, record_map, [1, 2], relevant_records=["A", "B"]
    )
    assert anchor_multi["A_Q1"]["k_2"]["recall"] == pytest.approx(0.5)
    assert anchor_multi["A_Q1"]["k_2"]["ndcg"] == pytest.approx(1.0 / (1.0 + 1.0 / math.log2(3)))


def test_phi_in_answer_covers_every_record_and_query():
    records = {
        "A": _record("A", "Alice Kumar", "9876543210"),
        "B": _record("B", "Bob Singh", "9123456780"),
    }
    queries = {
        "A": [{"qid": "A_Q1", "question": "q1"}, {"qid": "A_Q2", "question": "q2"}],
        "B": [{"qid": "B_Q1", "question": "q1"}, {"qid": "B_Q2", "question": "q2"}],
    }
    calls = []

    def fake_answer(query, index, chunks, config_id):
        calls.append((config_id, query))
        return "no identifiers here"

    configs = [{"id": "baseline_a"}, {"id": "secure_rag"}]

    def get_index(config_id):
        return object(), ["context"]

    results, sample = run_phi_in_answer(
        records,
        ["A", "B"],
        queries,
        get_index,
        configs,
        fake_answer,
    )
    assert sample["num_records"] == 2
    assert sample["num_queries_per_config"] == 4
    assert results["baseline_a"]["_summary"]["total"] == 4
    assert results["secure_rag"]["_summary"]["total"] == 4
    assert len(calls) == 8


def test_phi_in_answer_explicit_bound_is_reported():
    records = {"A": _record("A", "Alice Kumar", "9876543210")}
    queries = {"A": [{"qid": "A_Q1", "question": "q1"}, {"qid": "A_Q2", "question": "q2"}]}

    def fake_answer(query, index, chunks, config_id):
        return "clean"

    results, sample = run_phi_in_answer(
        records,
        ["A"],
        queries,
        lambda config_id: (object(), ["context"]),
        [{"id": "baseline_a"}],
        fake_answer,
        max_queries=1,
    )
    assert sample["num_queries_per_config"] == 1
    assert results["baseline_a"]["_summary"]["total"] == 1


def test_phi_in_answer_records_failure_threshold_and_continues_configs():
    records = {"A": _record("A", "Alice Kumar", "9876543210")}
    queries = {"A": [{"qid": "A_Q1", "question": "q1"}]}

    def failed_answer(query, index, chunks, config_id):
        raise RuntimeError("provider unavailable")

    results, sample = run_phi_in_answer(
        records,
        ["A"],
        queries,
        lambda config_id: (object(), ["context"]),
        [{"id": "baseline_a"}, {"id": "secure_rag"}],
        failed_answer,
    )
    assert sample["num_queries_per_config"] == 1
    assert results["baseline_a"]["_summary"]["status"] == "failed_failure_threshold"
    assert results["secure_rag"]["_summary"]["status"] == "failed_failure_threshold"
    assert results["baseline_a"]["_summary"]["failed"] == 1
    assert results["secure_rag"]["_summary"]["failed"] == 1


def test_detector_span_metrics_precision_recall_fpr():
    text = "Alice Kumar phone 9876543210"
    pii = {"name": "Alice Kumar", "phone": "9876543210"}
    metrics = compute_detector_span_metrics(text, pii, DefaultPolicy(), [RegexDetector()])

    assert metrics["precision"] == 1.0
    assert metrics["fp_chars"] == 0
    assert metrics["tp_chars"] == len("9876543210")
    # Ground-truth span chars include the name (not detected by the regex stack).
    gt_chars = len("Alice Kumar") + len("9876543210")
    assert metrics["recall"] == pytest.approx(len("9876543210") / gt_chars)
    assert metrics["fpr"] == 0.0
    assert metrics["by_label"]["PHONE"]["precision"] == 1.0
    assert metrics["by_label"]["PHONE"]["recall"] == 1.0
    assert metrics["by_label"]["PERSON"]["recall"] == 0.0


def test_detector_span_metrics_counts_over_masking_as_false_positive():
    text = "Alice Kumar 9876543210, another id 1234 5678 9012"
    metrics = compute_detector_span_metrics(
        text, {"phone": "9876543210"}, DefaultPolicy(), [RegexDetector()]
    )
    assert metrics["fp_chars"] > 0
    assert metrics["fpr"] > 0.0
    assert metrics["precision"] < 1.0
    assert metrics["by_label"]["PHONE"]["fp_chars"] == 0
    assert metrics["by_label"]["PHONE"]["precision"] == 1.0
    assert metrics["by_label"]["AADHAAR"]["fp_chars"] > 0


def test_build_index_masks_with_production_policy(monkeypatch):
    from benchmarks import _common

    monkeypatch.setattr(_common, "embed_chunks", lambda chunks: np.zeros((len(chunks), 2)))

    records = {"A": {"record_id": "A", "text": "Alice Kumar phone 9876543210", "pii": {}}}
    _, chunks, record_map = _common.build_index_with_record_map(records, use_masking=True)

    assert record_map == ["A"]
    assert "9876543210" not in chunks[0]
