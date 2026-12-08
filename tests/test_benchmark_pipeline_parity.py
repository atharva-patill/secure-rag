import numpy as np

from benchmarks import _common
from secure_rag.pipeline import index_records


def _records():
    return {
        "MED002": {"record_id": "MED002", "text": "contact alpha@example.com", "pii": {}},
        "MED001": {"record_id": "MED001", "text": "contact beta@example.com", "pii": {}},
    }


def test_common_index_matches_library_index(monkeypatch):
    monkeypatch.setattr(
        "secure_rag.pipeline.embed_chunks",
        lambda chunks: np.zeros((len(chunks), 2)),
    )
    monkeypatch.setattr(
        "benchmarks._common.embed_chunks",
        lambda chunks: np.zeros((len(chunks), 2)),
    )
    records = _records()
    _, chunks, record_map = _common.build_index_with_record_map(
        records, mask_mode="pre_embedding", detector_profile="regex"
    )
    build = index_records(
        {rid: record["text"] for rid, record in sorted(records.items())},
        mask_mode="pre_embedding",
        detector_profile="regex",
    )
    assert chunks == build.chunks
    assert record_map == build.chunk_record_ids


def test_common_boolean_compatibility_matches_mask_mode(monkeypatch):
    monkeypatch.setattr(
        "benchmarks._common.embed_chunks",
        lambda chunks: np.zeros((len(chunks), 2)),
    )
    records = _records()
    _, masked_chunks, _ = _common.build_index_with_record_map(records, use_masking=True)
    _, raw_chunks, _ = _common.build_index_with_record_map(records, use_masking=False)
    assert "alpha@example.com" not in " ".join(masked_chunks)
    assert "alpha@example.com" in " ".join(raw_chunks)


def test_evaluation_configs_use_library_modes():
    modes = {
        config["id"]: (config["mask_mode"], config["index_mode"])
        for config in _common.EVALUATION_CONFIGS
    }
    assert modes == {
        "baseline_a": ("raw", "raw"),
        "baseline_b": ("post_retrieval", "raw"),
        "secure_rag": ("pre_embedding", "pre_embedding"),
    }
    for config in _common.EVALUATION_CONFIGS:
        assert "get_idx" not in config
        assert "answer" not in config


def test_benchmark_answer_routes_config_mask_mode(monkeypatch):
    calls = []

    def fake_rag_answer(query, index, chunks, **kwargs):
        calls.append(kwargs["mask_mode"])
        return iter(["ok"])

    monkeypatch.setattr("benchmarks._common.rag_answer", fake_rag_answer)
    for config_id, expected in (
        ("baseline_a", "raw"),
        ("baseline_b", "post_retrieval"),
        ("secure_rag", "pre_embedding"),
    ):
        assert _common.benchmark_answer("q", None, [], config_id) == "ok"
        assert calls[-1] == expected
