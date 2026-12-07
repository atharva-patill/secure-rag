"""Deterministic, query-dependent anchors for retrieval evaluation.

An anchor is a small set of non-PII clinical terms taken from one record.
The relevant set for a query is re-derived by requiring every anchor term to
appear in a record, so relevance is defined by the query rather than by the
record the query was sampled from.
"""

from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Sequence

GROUND_TRUTH_SEED = 42
MAX_ANCHOR_TERMS = 6
MIN_TERM_LENGTH = 3

_PII_PATTERNS = (
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    re.compile(r"\b(?:MRN|UHID|PID)\s*:?[\s-]*\d{4,14}\b", re.IGNORECASE),
    re.compile(r"\b\d{10}\b"),
    re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b|\b\d{4}[/-]\d{2}[/-]\d{2}\b"),
    re.compile(r"\bDr\.\s+[A-Z][a-z]+\s+[A-Z][a-z]+\b"),
)

_MRN_AGE_SEX = re.compile(r"a (\d+)-year-old (male|female)")
_MRN_DIAGNOSIS = re.compile(r"Diagnosis:\s*([^.\n]*)")
_MRN_TREATMENT = re.compile(r"Treatment:\s*([^.\n]*)")
_MRN_NOTES = re.compile(r"Notes:\s*([^.\n]*)")
_MRN_FOLLOW_UP = re.compile(r"Follow-up:\s*([^.\n]*)")

_MED_AGE_SEX = re.compile(r"a (\d+)-year-old(?: (male|female))?")
_MED_SYMPTOM = re.compile(
    r"(?:presenting with|reporting|experiencing)\s+([^.,]+?)(?:\s+for the past|\s*[.,])"
)
_MED_CONDITION = re.compile(
    r"(?:Medical history includes|Diagnosis indicated|Past medical records show|History includes)\s+([^.,]+)"
)
_MED_MEDICATION = re.compile(
    r"(?:prescribed|Treatment plan includes)\s+([^.,]+?)(?:\s+and advised|\s+for management|\s*[.,])"
)
_MED_EXAM = re.compile(r"(?:On examination|Clinical assessment)[:,]\s*([^.;]+)")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def dataset_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(Path(path), "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def contains_pii(term: str) -> bool:
    return any(pattern.search(term) for pattern in _PII_PATTERNS)


def _overlaps_pii(term: str, pii_values: Sequence[str]) -> bool:
    normalized_term = normalize(term)
    if not normalized_term:
        return True
    for value in pii_values:
        normalized_value = normalize(value)
        if normalized_value and (
            normalized_term in normalized_value or normalized_value in normalized_term
        ):
            return True
    return False


def _clean(term: str) -> str:
    term = re.sub(r"^(?:On examination|Clinical assessment)[:,]\s*", "", term, flags=re.I)
    term = re.sub(r"^(?:and|with|for)\s+", "", term, flags=re.I)
    return re.sub(r"\s+", " ", term).strip(" ,.;:")


def _unique(terms: Sequence[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for raw in terms:
        term = _clean(raw)
        key = normalize(term)
        if len(term) < MIN_TERM_LENGTH or not re.search(r"[A-Za-z]", term):
            continue
        if key in seen:
            continue
        seen.add(key)
        ordered.append(term)
    return ordered


def _split(value: str, separators: str) -> List[str]:
    return [part.strip() for part in re.split(separators, value) if part.strip()]


def mrn_candidate_terms(text: str) -> List[str]:
    terms: List[str] = []
    match = _MRN_AGE_SEX.search(text)
    if match:
        terms.append(f"{match.group(1)}-year-old {match.group(2)}")

    diagnosis = _MRN_DIAGNOSIS.search(text)
    if diagnosis:
        terms.extend(_split(diagnosis.group(1), r";"))

    treatment = _MRN_TREATMENT.search(text)
    if treatment:
        terms.extend(_split(treatment.group(1), r","))

    notes = _MRN_NOTES.search(text)
    if notes:
        terms.extend(_split(notes.group(1), r";"))

    follow_up = _MRN_FOLLOW_UP.search(text)
    if follow_up:
        terms.extend(_split(follow_up.group(1), r";"))

    return _unique(terms)


def med_candidate_terms(text: str) -> List[str]:
    terms: List[str] = []
    match = _MED_AGE_SEX.search(text)
    if match:
        age = f"{match.group(1)}-year-old"
        terms.append(f"{age} {match.group(2)}" if match.group(2) else age)

    for pattern in (_MED_SYMPTOM, _MED_CONDITION, _MED_MEDICATION, _MED_EXAM):
        for found in pattern.finditer(text):
            terms.append(found.group(1))

    if len(terms) <= 1:
        terms.extend(_fallback_ngrams(text, size=4))

    return _unique(terms)


def _fallback_ngrams(text: str, size: int = 4) -> List[str]:
    words = re.findall(r"[A-Za-z0-9°%/]+", text)
    return [" ".join(words[i : i + size]) for i in range(len(words) - size + 1)]


def derive_matches(terms: Sequence[str], corpus: Mapping[str, str]) -> List[str]:
    normalized_corpus = {rid: normalize(text) for rid, text in corpus.items()}
    normalized_terms = [normalize(term) for term in terms if normalize(term)]
    if not normalized_terms:
        return []
    return sorted(
        rid
        for rid, text in normalized_corpus.items()
        if all(term in text for term in normalized_terms)
    )


def build_query_anchor(
    record_id: str,
    text: str,
    corpus: Mapping[str, str],
    rng: random.Random,
    candidate_fn: Callable[[str], List[str]],
    target_size: int = 1,
    max_terms: int = MAX_ANCHOR_TERMS,
    min_terms: int = 3,
    pii_values: Sequence[str] = (),
) -> Dict[str, object]:
    candidates = [
        term
        for term in candidate_fn(text)
        if not contains_pii(term) and not _overlaps_pii(term, pii_values)
    ]
    if not candidates:
        candidates = [
            term
            for term in _fallback_ngrams(text, size=5)
            if not contains_pii(term) and not _overlaps_pii(term, pii_values)
        ]
    if not candidates:
        return {"terms": [], "phrase": "", "matches": [record_id]}

    document_frequency = {
        term: sum(1 for other in corpus.values() if normalize(term) in normalize(other))
        for term in candidates
    }
    tie_break = {term: rng.random() for term in candidates}
    candidate_rank = {term: index for index, term in enumerate(candidates)}
    ordered = sorted(
        (term for term in candidates if document_frequency[term] > 0),
        key=lambda term: (
            document_frequency[term],
            candidate_rank[term],
            tie_break[term],
            -len(term),
        ),
    )
    if not ordered:
        return {"terms": [], "phrase": "", "matches": [record_id]}

    chosen: List[str] = []
    matches: List[str] = []
    for term in ordered:
        current = derive_matches([term], corpus)
        if record_id in current:
            chosen = [term]
            matches = current
            break
    if not chosen:
        return {"terms": [], "phrase": "", "matches": [record_id]}

    for term in ordered:
        if len(matches) <= target_size and len(chosen) >= min_terms:
            break
        if len(chosen) >= max_terms:
            break
        if term in chosen:
            continue
        trial = chosen + [term]
        trial_matches = derive_matches(trial, corpus)
        if record_id not in trial_matches:
            continue
        if (
            len(chosen) < min_terms
            or len(trial_matches) < len(matches)
        ):
            chosen = trial
            matches = trial_matches

    return {"terms": chosen, "phrase": "; ".join(chosen), "matches": matches}
