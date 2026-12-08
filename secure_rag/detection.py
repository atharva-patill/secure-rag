"""Detection facade.

The detector implementations live in :mod:`secure_rag.detectors`. This module
keeps the historical import surface (`secure_rag.detection`) working while the
masking layer is split out in a later step.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from .detectors import (
    ContextualNameDetector,
    DetectedEntity,
    DetectionError,
    DetectorInitializationError,
    DetectorRuntimeError,
    DomainDetector,
    EntityDetector,
    MedicalDetector,
    RegexDetector,
    SpaCyDetector,
    _default_detectors,
    _resolve_overlaps,
    load_detector_stack,
    resolve_overlaps,
)
from .policies import MaskingPolicy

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
    "DOB": "[DOB_MASKED]",
    "ADDRESS": "[ADDRESS_MASKED]",
}


def detect_entities(
    text: str,
    detectors: Optional[Sequence[EntityDetector]] = None,
) -> List[DetectedEntity]:
    stack = tuple(detectors or _default_detectors())
    candidates: List[DetectedEntity] = []
    for detector in stack:
        candidates.extend(detector.detect(text))
    return _resolve_overlaps(candidates)


def apply_detections(
    text: str,
    candidates: Sequence[DetectedEntity],
    policy: MaskingPolicy,
) -> str:
    selected = _resolve_overlaps(candidates)
    if not selected:
        return text

    output = []
    cursor = 0
    for candidate in selected:
        if candidate.start < cursor:
            continue
        output.append(text[cursor:candidate.start])
        span_text = text[candidate.start:candidate.end]
        if policy.should_mask(candidate.label, span_text):
            output.append(_placeholder_for(candidate.label))
        else:
            output.append(span_text)
        cursor = candidate.end

    output.append(text[cursor:])
    return "".join(output)


def _placeholder_for(label: str) -> str:
    return _PLACEHOLDERS.get(str(label).upper(), f"[{str(label).upper()}_MASKED]")


__all__ = [
    "DetectedEntity",
    "EntityDetector",
    "DetectionError",
    "DetectorInitializationError",
    "DetectorRuntimeError",
    "RegexDetector",
    "SpaCyDetector",
    "ContextualNameDetector",
    "DomainDetector",
    "MedicalDetector",
    "detect_entities",
    "apply_detections",
    "resolve_overlaps",
    "load_detector_stack",
    "_default_detectors",
    "_resolve_overlaps",
    "_placeholder_for",
]
