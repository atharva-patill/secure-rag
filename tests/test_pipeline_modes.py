import numpy as np
import pytest

from secure_rag.pipeline import INDEX_MODE, index_records


def _records():
    return {"A": "contact alpha@example.com", "B": "contact beta@example.com"}


def test_raw_index_keeps_pii_and_pre_index_masks_it(monkeypatch):
    monkeypatch.setattr(
        "secure_rag.pipeline.embed_chunks",
        lambda chunks: np.zeros((len(chunks), 2)),
    )
    raw = index_records(_records(), mask_mode="raw", detector_profile="regex")
    pre = index_records(
        _records(), mask_mode="pre_embedding", detector_profile="regex"
    )
    assert "alpha@example.com" in " ".join(raw.chunks)
    assert "alpha@example.com" not in " ".join(pre.chunks)
    assert "[EMAIL_MASKED]" in " ".join(pre.chunks)
    assert raw.chunk_record_ids == pre.chunk_record_ids == ["A", "B"]


def test_post_retrieval_is_an_index_mode_of_raw():
    assert INDEX_MODE == {
        "pre_embedding": "pre_embedding",
        "post_retrieval": "raw",
        "raw": "raw",
    }


def test_post_retrieval_masks_context_not_query(monkeypatch):
    from secure_rag.rag_pipeline import rag_answer

    captured = {}

    def fake_retrieve(query, vector_store, chunks, k=2):
        return ["contact alpha@example.com"]

    def fake_generate(context, query):
        captured["context"] = context
        captured["query"] = query
        yield "ok"

    monkeypatch.setattr("secure_rag.rag_pipeline.retrieve", fake_retrieve)
    monkeypatch.setattr("secure_rag.rag_pipeline.generate_answer", fake_generate)

    result = list(
        rag_answer(
            "alpha@example.com",
            object(),
            ["unused"],
            mask_mode="post_retrieval",
            detector_profile="regex",
        )
    )

    assert result == ["ok"]
    assert "alpha@example.com" not in captured["context"]
    assert "[EMAIL_MASKED]" in captured["context"]
    assert "alpha@example.com" in captured["query"]


def test_pre_embedding_does_not_mask_context_at_answer_time(monkeypatch):
    from secure_rag.rag_pipeline import rag_answer

    captured = {}

    def fake_retrieve(query, vector_store, chunks, k=2):
        return ["contact [EMAIL_MASKED]"]

    def fake_generate(context, query):
        captured["context"] = context
        yield "ok"

    monkeypatch.setattr("secure_rag.rag_pipeline.retrieve", fake_retrieve)
    monkeypatch.setattr("secure_rag.rag_pipeline.generate_answer", fake_generate)

    list(rag_answer("q", object(), ["unused"], mask_mode="pre_embedding"))

    assert captured["context"] == "contact [EMAIL_MASKED]"


def test_pseudonymisation_is_applied_at_index_time(monkeypatch):
    monkeypatch.setattr(
        "secure_rag.pipeline.embed_chunks",
        lambda chunks: np.zeros((len(chunks), 2)),
    )
    build = index_records(
        _records(), mask_mode="pre_embedding", detector_profile="regex",
        transform="pseudonymisation",
    )
    joined = " ".join(build.chunks)
    assert "[EMAIL_1]" in joined or "[EMAIL_2]" in joined
    assert "alpha@example.com" not in joined


def test_invalid_mode_and_transform_raise():
    with pytest.raises(ValueError):
        index_records(_records(), mask_mode="nope")
    with pytest.raises(ValueError):
        index_records(_records(), transform="nope")


def test_empty_records_raise(monkeypatch):
    monkeypatch.setattr(
        "secure_rag.pipeline.embed_chunks",
        lambda chunks: np.zeros((len(chunks), 2)),
    )
    with pytest.raises(ValueError):
        index_records({"A": "   "}, mask_mode="raw")


def test_index_build_carries_mode_and_transform(monkeypatch):
    monkeypatch.setattr(
        "secure_rag.pipeline.embed_chunks",
        lambda chunks: np.zeros((len(chunks), 2)),
    )
    build = index_records(_records(), mask_mode="raw", transform="redaction")
    assert build.mask_mode == "raw"
    assert build.transform == "redaction"


def test_build_rag_accepts_phase3_parameters(tmp_path, monkeypatch):
    from secure_rag import build_rag

    path = tmp_path / "records.txt"
    path.write_text("alpha@example.com\n\nbeta@example.com", encoding="utf-8")
    monkeypatch.setattr(
        "secure_rag.rag_pipeline.embed_chunks",
        lambda chunks: np.zeros((len(chunks), 2)),
    )
    _, chunks = build_rag(
        str(path), mask_mode="pre_embedding", transform="redaction",
        detector_profile="regex",
    )
    assert all("example.com" not in chunk for chunk in chunks)
