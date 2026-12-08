from __future__ import annotations

from typing import Iterable

from ..detectors.base import DetectedEntity
from .result import MaskResult, build_result

_PLACEHOLDERS = {
    "PERSON": "[NAME_MASKED]",
    "GPE": "[ADDRESS_MASKED]",
    "LOC": "[ADDRESS_MASKED]",
    "FAC": "[ADDRESS_MASKED]",
    "ORG": "[ORG_MASKED]",
    "EMAIL": "[EMAIL_MASKED]",
    "PHONE": "[PHONE_MASKED]",
    "AADHAAR": "[AADHAAR_MASKED]",
    "PAN": "[PAN_MASKED]",
    "HEALTH_ID": "[HEALTH_ID_MASKED]",
    "PATIENT_ID": "[PATIENT_ID_MASKED]",
    "MRN": "[PATIENT_ID_MASKED]",
    "DOB": "[DOB_MASKED]",
    "ADDRESS": "[ADDRESS_MASKED]",
}


def placeholder_for(label: str) -> str:
    return _PLACEHOLDERS.get(str(label).upper(), f"[{str(label).upper()}_MASKED]")


class RedactionTransform:
    """Replace every selected span with a category placeholder."""

    name = "redaction"

    def apply(self, text: str, entities: Iterable[DetectedEntity]) -> MaskResult:
        return build_result(text, entities, lambda entity, original: placeholder_for(entity.label))
