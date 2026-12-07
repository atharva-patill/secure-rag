import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.retrieval.anchors import contains_pii, dataset_sha256, derive_matches
from benchmarks.retrieval.ground_truth import (
    GROUND_TRUTH_PATH,
    GROUND_TRUTH_SEED,
    GROUND_TRUTH_V2_PATH,
    GROUND_TRUTH_VERSION,
    _load_mrn_records_raw,
    generate_ground_truth_v3,
    validate_ground_truth,
)


@pytest.fixture(scope="module")
def gt():
    return generate_ground_truth_v3()


@pytest.fixture(scope="module")
def corpus():
    return {rid: record["text"] for rid, record in _load_mrn_records_raw().items()}


def test_v3_is_canonical_artifact():
    assert GROUND_TRUTH_VERSION == "v3"
    assert Path(GROUND_TRUTH_PATH).name == "ground_truth_v3.json"
    assert Path(GROUND_TRUTH_V2_PATH).name == "ground_truth_v2.json"


def test_v3_metadata_records_provenance(gt):
    assert gt["version"] == "v3"
    assert gt["seed"] == GROUND_TRUTH_SEED
    dataset = gt["dataset"]
    assert dataset["sha256"] == dataset_sha256("data/sample_patient_data.txt")
    assert len(dataset["sha256"]) == 64
    assert dataset["records"] == 120
    assert gt["split"]["name"] == "full"
    assert gt["split"]["num_records"] == 120
    assert gt["generator"]["name"] == "anchor_v1"
    assert gt["generator"]["seed"] == GROUND_TRUTH_SEED


def test_v3_generation_is_deterministic():
    first = generate_ground_truth_v3()["queries"]
    second = generate_ground_truth_v3()["queries"]
    assert first == second


def test_every_query_has_a_nonempty_anchor(gt):
    for query in gt["queries"]:
        if query["qid"].startswith("AGG_"):
            continue
        assert query["anchor_terms"], query["qid"]
        assert query["anchor_context"], query["qid"]
        assert query["anchor_context"].strip(" ;")


def test_relevant_records_are_exactly_the_anchor_matches(gt, corpus):
    for query in gt["queries"]:
        if query["qid"].startswith("AGG_"):
            continue
        derived = derive_matches(query["anchor_terms"], corpus)
        assert derived == query["relevant_records"], query["qid"]
        source = query["qid"].split("_Q")[0]
        assert source in query["relevant_records"]


def test_anchor_predicate_excludes_non_relevant_records(gt, corpus):
    for query in gt["queries"]:
        if query["qid"].startswith("AGG_"):
            continue
        relevant = set(query["relevant_records"])
        for rid, text in corpus.items():
            if rid in relevant:
                continue
            assert not all(term.lower() in text.lower() for term in query["anchor_terms"]), (
                f"{query['qid']} anchor matches non-relevant {rid}"
            )


def test_anchor_terms_exclude_pii(gt):
    for query in gt["queries"]:
        if query["qid"].startswith("AGG_"):
            continue
        for term in query["anchor_terms"]:
            assert not contains_pii(term), f"{query['qid']} anchor leaked PII: {term}"


def test_queries_are_query_dependent(gt):
    single = [q for q in gt["queries"] if not q["qid"].startswith("AGG_")]
    assert len(single) == 600
    # One distinct anchor per record; five distinct intent questions per record.
    assert len({q["anchor_context"] for q in single}) == 120
    assert len({q["question"] for q in single}) == len(single)
    assert all(q["anchor_terms"] for q in single)


def test_validation_passes_without_failures(gt):
    issues = validate_ground_truth(gt)
    assert not [issue for issue in issues if issue.startswith("FAIL")], issues
    assert any(issue.startswith("PASS") for issue in issues)


def test_query_inventory_preserves_five_intents_and_aggregates(gt):
    qids = [q["qid"] for q in gt["queries"]]
    assert len(qids) == len(set(qids)) == 605
    for rid in ("MRN1001", "MRN1104", "MRN1120"):
        for qnum in range(1, 6):
            assert f"{rid}_Q{qnum}" in qids
    for qid in (
        "AGG_AMLODIPINE_5MG",
        "AGG_METFORMIN_500MG",
        "AGG_PARACETAMOL_650MG",
        "AGG_HYPERTENSION",
        "AGG_T2D_HYPERTENSION",
    ):
        assert qid in qids
