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
    transform: str = "redaction",
) -> str:
    from .masking import get_transform

    selected = _resolve_overlaps(candidates)
    kept = [
        candidate
        for candidate in selected
        if policy.should_mask(candidate.label, text[candidate.start : candidate.end])
    ]
    return get_transform(transform).apply(text, kept).text


def _placeholder_for(label: str) -> str:
    from .masking import placeholder_for

    return placeholder_for(label)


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
