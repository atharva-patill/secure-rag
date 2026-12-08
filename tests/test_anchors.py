import hashlib
import random
from pathlib import Path

import pytest

from benchmarks.retrieval.anchors import (
    build_query_anchor,
    contains_pii,
    dataset_sha256,
    derive_matches,
    med_candidate_terms,
    mrn_candidate_terms,
)

MRN_TEXT = (
    "Nakul Rattan, a 38-year-old male patient, was admitted to Sir Ganga Ram Hospital "
    "on 2025-08-28 with elevated blood pressure readings.\n"
    "Medical ID: MRN1001, Diagnosis: Hypertension; Asthma; Migraine. "
    "Treatment: ACE inhibitor therapy, Lifestyle modification, Amlodipine 5mg, "
    "Inhaled corticosteroids.\n"
    "Notes: On examination, blood pressure was 146/90 mmHg; peak expiratory flow was "
    "320 L/min. Treated by Dr. Gagan Sami. Follow-up: Review after 2 weeks; monitor "
    "blood pressure twice daily.\n"
    "Contact: 8694021782, Aadhaar: 6123 4567 8901, PAN: WASRN1000A, "
    "email: nakul.rattan@example.com."
)

MED_TEXT = (
    "Alice Kumar, a 32-year-old patient, visited Apollo Hospital presenting with "
    "persistent fever. Medical history includes hypertension. On examination, pulse "
    "rate was 88 bpm. The patient was prescribed metformin 500mg and advised "
    "follow-up in two weeks. Contact: 9876543210, email: alice@example.com."
)


def test_derive_matches_requires_every_term():
    corpus = {
        "A": "38-year-old male with Hypertension treated with Amlodipine 5mg",
        "B": "38-year-old male with Hypertension treated with Metformin 500mg",
        "C": "55-year-old female with Hypertension",
    }
    assert derive_matches(["Hypertension"], corpus) == ["A", "B", "C"]
    assert derive_matches(["Hypertension", "Amlodipine 5mg"], corpus) == ["A"]
    assert derive_matches(["nonexistent"], corpus) == []


def test_anchor_is_deterministic_and_predicate_exact():
    corpus = {
        "A": MRN_TEXT,
        "B": MRN_TEXT.replace("38-year-old male", "39-year-old male"),
        "C": MRN_TEXT.replace("Amlodipine 5mg", "Metformin 500mg").replace("Nakul Rattan", "Other Person"),
    }
    first = build_query_anchor("A", MRN_TEXT, corpus, random.Random("42:A"), mrn_candidate_terms)
    second = build_query_anchor("A", MRN_TEXT, corpus, random.Random("42:A"), mrn_candidate_terms)

    assert first["terms"] == second["terms"]
    assert first["matches"] == second["matches"]
    assert first["phrase"]
    assert "A" in first["matches"]
    assert derive_matches(first["terms"], corpus) == first["matches"]


def test_anchor_terms_do_not_contain_pii():
    corpus = {"A": MRN_TEXT}
    anchor = build_query_anchor("A", MRN_TEXT, corpus, random.Random("1"), mrn_candidate_terms)
    joined = " ".join(anchor["terms"])
    for raw in ("Nakul Rattan", "8694021782", "6123 4567 8901", "WASRN1000A", "nakul.rattan@example.com", "MRN1001"):
        assert raw not in joined, f"anchor leaked {raw!r}: {joined!r}"


def test_contains_pii_detects_identifier_patterns():
    assert contains_pii("8694021782")
    assert contains_pii("6123 4567 8901")
    assert contains_pii("WASRN1000A")
    assert contains_pii("MRN1001")
    assert contains_pii("nakul.rattan@example.com")
    assert not contains_pii("Amlodipine 5mg")
    assert not contains_pii("38-year-old male")


def test_mrn_candidate_terms_extracts_clinical_attributes():
    terms = mrn_candidate_terms(MRN_TEXT)
    assert "38-year-old male" in terms
    assert "Hypertension" in terms
    assert "Amlodipine 5mg" in terms


def test_mrn_candidate_terms_excludes_verbatim_note_fragments():
    terms = mrn_candidate_terms(MRN_TEXT)
    joined = " ".join(terms).lower()
    assert "peak expiratory flow" not in joined
    assert "repeat spirometry" not in joined
    assert "blood pressure was 146" not in joined


def test_med_candidate_terms_extracts_vocabulary_attributes():
    terms = med_candidate_terms(MED_TEXT)
    joined = " ".join(terms).lower()
    assert "persistent fever" in joined
    assert "hypertension" in joined
    assert "metformin 500mg" in joined


def test_med_candidate_terms_excludes_exam_measurements():
    terms = med_candidate_terms(MED_TEXT)
    joined = " ".join(terms).lower()
    assert "pulse rate" not in joined


def test_dataset_sha256_matches_hashlib(tmp_path: Path):
    path = tmp_path / "data.txt"
    path.write_text("hello")
    assert dataset_sha256(path) == hashlib.sha256(b"hello").hexdigest()
    assert len(dataset_sha256(path)) == 64


def test_anchor_keeps_multiple_clinical_terms_when_available():
    corpus = {"A": MRN_TEXT}
    anchor = build_query_anchor("A", MRN_TEXT, corpus, random.Random("3"), mrn_candidate_terms)
    assert len(anchor["terms"]) >= 3
    joined = " ".join(anchor["terms"]).lower()
    assert "hypertension" in joined


def test_anchor_selects_unique_match_when_possible():
    corpus = {
        "A": MRN_TEXT,
        "B": MRN_TEXT.replace("38-year-old male", "39-year-old male"),
    }
    anchor = build_query_anchor("A", MRN_TEXT, corpus, random.Random("7"), mrn_candidate_terms)
    assert anchor["matches"] == ["A"]


def test_anchor_target_size_can_admit_multi_record_sets():
    corpus = {
        "A": MRN_TEXT,
        "B": MRN_TEXT.replace("Nakul Rattan", "Other Person"),
    }
    anchor = build_query_anchor(
        "A", MRN_TEXT, corpus, random.Random("7"), mrn_candidate_terms, target_size=2
    )
    assert anchor["matches"] == ["A", "B"]
    assert derive_matches(anchor["terms"], corpus) == ["A", "B"]
