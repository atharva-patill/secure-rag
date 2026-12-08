import math

import pytest

from benchmarks.retrieval.metrics import METRIC_NAMES, ndcg_at_k


def _mk(record_ids):
    return [
        {"record_id": rid, "relevant": False, "rank": i, "chunk_index": i, "score": 0.0}
        for i, rid in enumerate(record_ids)
    ]


def test_metric_names_include_ndcg():
    assert "ndcg" in METRIC_NAMES


def test_ndcg_perfect_ranking():
    assert ndcg_at_k(_mk(["A", "B"]), 1, {"A"}) == pytest.approx(1.0)
    assert ndcg_at_k(_mk(["A", "B"]), 2, {"A", "B"}) == pytest.approx(1.0)


def test_ndcg_discounts_lower_ranks():
    expected = 1.0 / math.log2(3)
    assert ndcg_at_k(_mk(["B", "A"]), 2, {"A"}) == pytest.approx(expected)
    assert ndcg_at_k(_mk(["B", "C", "A"]), 3, {"A"}) == pytest.approx(1.0 / math.log2(4))


def test_ndcg_normalizes_by_ideal_dcg():
    retrieved = _mk(["A", "X", "C"])
    dcg = 1.0 + 1.0 / math.log2(4)
    idcg = 1.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(retrieved, 3, {"A", "C"}) == pytest.approx(dcg / idcg)


def test_ndcg_deduplicates_retrieved_records():
    retrieved = _mk(["A", "A", "B"])
    dcg = 1.0 + 1.0 / math.log2(4)
    idcg = 1.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(retrieved, 3, {"A", "B"}) == pytest.approx(dcg / idcg)


def test_ndcg_zero_when_nothing_relevant_or_none_retrieved():
    assert ndcg_at_k(_mk(["A", "B"]), 2, set()) == 0.0
    assert ndcg_at_k([], 5, {"A"}) == 0.0
    assert ndcg_at_k(_mk(["B", "C"]), 2, {"A"}) == 0.0


def test_ndcg_safe_when_k_exceeds_retrieved():
    assert ndcg_at_k(_mk(["A"]), 50, {"A"}) == pytest.approx(1.0)
    idcg = 1.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(_mk(["A"]), 50, {"A", "B"}) == pytest.approx(1.0 / idcg)
