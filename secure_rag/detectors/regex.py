from __future__ import annotations

import re
from typing import Iterable, Optional, Sequence, Tuple

from .base import DetectedEntity, EntityDetector

_REGEX_RULES = (
    ("EMAIL", r"\S+@\S+"),
    (
        "ADDRESS",
        r"\b\d+\s+[A-Z][a-zA-Z]+(\s+[A-Z][a-zA-Z]+)*\s+(Road|Street|Avenue|Lane|Marg)\b",
    ),
    ("PHONE", r"\b\d{10}\b"),
    ("AADHAAR", r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    ("PAN", r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    ("HEALTH_ID", r"\b\d{8,16}\b"),
    ("PATIENT_ID", r"\b(?:MRN|UHID|PID)\s*:?[\s-]*\d{4,14}\b"),
    ("DOB", r"\b\d{2}[/-]\d{2}[/-]\d{4}\b|\b\d{4}[/-]\d{2}[/-]\d{2}\b"),
)


class RegexDetector(EntityDetector):
    name = "regex"
    priority = 0

    def __init__(self, rules: Optional[Sequence[Tuple[str, str]]] = None):
        self.rules = tuple(rules or _REGEX_RULES)

    def detect(self, text: str) -> Iterable[DetectedEntity]:
        for rule_index, (label, pattern) in enumerate(self.rules):
            for match in re.finditer(pattern, text):
                yield DetectedEntity(
                    start=match.start(),
                    end=match.end(),
                    text=match.group(0),
                    label=label,
                    source=self.name,
                    priority=self.priority,
                    order=rule_index,
                )
