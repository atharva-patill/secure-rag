from __future__ import annotations

import logging
import os
from typing import Iterable, Optional, Sequence

from .base import (
    DetectedEntity,
    DetectorInitializationError,
    DetectorRuntimeError,
    EntityDetector,
)

logger = logging.getLogger(__name__)

_SPACY_LABELS = ("PERSON", "GPE", "LOC", "FAC", "ORG")
_INSTALL_COMMAND = (
    "python3 -m spacy download en_core_web_sm "
    "(or pip install "
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl)"
)
_ON_ERROR_VALUES = {"raise", "warn"}
_nlp = None


class SpaCyDetector(EntityDetector):
    name = "spacy"
    priority = 2

    def __init__(
        self,
        labels: Optional[Sequence[str]] = None,
        model: Optional[str] = None,
        on_error: str = "raise",
    ):
        if on_error not in _ON_ERROR_VALUES:
            raise ValueError(
                f"on_error must be one of {sorted(_ON_ERROR_VALUES)}, got {on_error!r}"
            )
        self.labels = tuple(labels or _SPACY_LABELS)
        self.model = model
        self.on_error = on_error
        self._warned = False

    def detect(self, text: str) -> Iterable[DetectedEntity]:
        nlp = _get_nlp(self.model)
        try:
            doc = nlp(text)
        except Exception as exc:
            if self.on_error == "raise":
                raise DetectorRuntimeError(
                    f"spaCy failed to process text with model {self._model_name()!r}: {exc}"
                ) from exc
            if not self._warned:
                logger.warning(
                    "spaCy processing failed with model %r; continuing with no "
                    "NER entities (on_error='warn'): %s",
                    self._model_name(),
                    exc,
                )
                self._warned = True
            return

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

    def _model_name(self) -> str:
        return self.model or os.getenv("SPACY_MODEL") or "en_core_web_sm"


def _get_nlp(model: Optional[str] = None):
    global _nlp
    if _nlp is None:
        model_name = model or os.getenv("SPACY_MODEL") or "en_core_web_sm"
        try:
            import spacy

            _nlp = spacy.load(model_name)
        except Exception as exc:
            raise DetectorInitializationError(
                f"could not load spaCy model {model_name!r}. Install it with: "
                f"{_INSTALL_COMMAND}. Original error: {exc}"
            ) from exc
    return _nlp
