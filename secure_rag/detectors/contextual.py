from __future__ import annotations

import re
from typing import Iterable, List

from .base import DetectedEntity, EntityDetector

# One to three capitalised alphabetic tokens. This is deliberately structural:
# the detector never contains a list of known names.
_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"
_MULTI_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}"

_STRONG_CUES = r"arrived|visited|presented|reported|admitted|underwent|complained"
_WEAK_CUES = r"was|is"

# Tokens that look like names but are clinical or administrative vocabulary.
_BLOCKLIST = frozenset(
    {
        "patient",
        "name",
        "address",
        "phone",
        "email",
        "verified",
        "aadhaar",
        "pan",
        "mrn",
        "uhid",
        "pid",
        "dob",
        "diagnosis",
        "prescribed",
        "contact",
        "clinical",
        "treatment",
        "discharge",
        "history",
        "examination",
        "follow",
        "medical",
        "hospital",
        "health",
        "clinic",
        "record",
        "records",
        "report",
        "reports",
        "past",
        "during",
        "review",
        "signed",
        "dated",
        "page",
        "summary",
        "plan",
        "assessment",
        "note",
        "notes",
    }
)

_RECORD_START_STRONG = re.compile(
    rf"^\s*(?P<name>{_NAME})\s*(?:\(|,|\b(?:{_STRONG_CUES})\b)"
)
# A bare "was"/"is" is a weak cue, so it only applies to multi-token candidates.
_RECORD_START_WEAK = re.compile(
    rf"^\s*(?P<name>{_MULTI_NAME})\s+(?:{_WEAK_CUES})\b"
)
_EXPLICIT_FIELD = re.compile(
    rf"(?:Patient\s+Name|Name|Patient)\s*:\s*(?P<name>{_NAME})\b"
)
_PATIENT_PREFIX = re.compile(rf"^Patient\s+(?P<name>{_NAME})\b")
_SALUTATION = re.compile(
    rf"\b(?:Mr|Mrs|Ms|Dr|Shri|Smt|Kum)\.?\s+(?P<name>{_NAME})\b"
)

_RULES = (
    (_RECORD_START_STRONG, 0.8),
    (_RECORD_START_WEAK, 0.8),
    (_EXPLICIT_FIELD, 0.9),
    (_PATIENT_PREFIX, 0.8),
    (_SALUTATION, 0.7),
)


def _is_acceptable_name(name: str) -> bool:
    tokens = name.split()
    if not tokens or len(tokens) > 3:
        return False
    if max(len(token) for token in tokens) < 3:
        return False
    for token in tokens:
        if not token.isalpha():
            return False
        if token.isupper():
            return False
        if token.lower() in _BLOCKLIST:
            return False
    return True


class ContextualNameDetector(EntityDetector):
    """Find person names from document structure, not a name list.

    Rules cover record-start names followed by a person-action cue, explicit
    patient fields, ``Patient <name>`` prefixes, and salutations. Candidates
    that look clinical/administrative are rejected, and the detector sits at
    priority 1 so regex identifiers always win overlapping spans.
    """

    name = "contextual_names"
    priority = 1

    def detect(self, text: str) -> Iterable[DetectedEntity]:
        found: dict[tuple[int, int], DetectedEntity] = {}
        order = 100_000
        for pattern, confidence in _RULES:
            for match in pattern.finditer(text):
                name = match.group("name")
                if not _is_acceptable_name(name):
                    continue
                key = (match.start("name"), match.end("name"))
                existing = found.get(key)
                if existing is None or confidence > existing.confidence:
                    found[key] = DetectedEntity(
                        start=key[0],
                        end=key[1],
                        text=name,
                        label="PERSON",
                        source="contextual:name",
                        priority=self.priority,
                        order=order,
                        confidence=confidence,
                    )
                order += 1

        return [found[key] for key in sorted(found)]
