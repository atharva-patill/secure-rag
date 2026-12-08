from __future__ import annotations

import os
from typing import Iterable, Optional, Sequence

from .base import DetectedEntity, EntityDetector

_SPACY_LABELS = ("PERSON", "GPE", "LOC", "FAC", "ORG")
_nlp = None


class SpaCyDetector(EntityDetector):
    name = "spacy"
    priority = 2

    def __init__(self, labels: Optional[Sequence[str]] = None):
        self.labels = tuple(labels or _SPACY_LABELS)

    def detect(self, text: str) -> Iterable[DetectedEntity]:
        try:
            nlp = _get_nlp()
            doc = nlp(text)
        except Exception:
            return []

        for index, ent in enumerate(doc.ents):
            if ent.label_ not in self.labels:
                continue
            yield DetectedEntity(
                start=ent.start_char,
                end=ent.end_char,
                text=ent.text,
                label=ent.label_,
                source=self.name,
                priority=self.priority,
                order=index,
            )


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy

        model = os.getenv("SPACY_MODEL", "en_core_web_sm")
        _nlp = spacy.load(model)
    return _nlp
