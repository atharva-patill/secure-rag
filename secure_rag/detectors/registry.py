from __future__ import annotations

from typing import Optional, Tuple

from .base import DetectedEntity, EntityDetector
from .contextual import ContextualNameDetector
from .domain import DomainDetector, MedicalDetector
from .ner import SpaCyDetector
from .regex import RegexDetector

_DEFAULT_DETECTORS = None

_PROFILES = ("regex", "ner", "hybrid", "medical", "domain")


def load_detector_stack(profile: Optional[str] = None) -> Tuple[EntityDetector, ...]:
    """Return a detector stack for an ablation profile.

    ``None`` preserves the historical default (regex + spaCy). Named profiles
    select explicit stacks so detector effects can be isolated.
    """
    if profile is None:
        return _default_detectors()

    if profile == "regex":
        return (RegexDetector(),)
    if profile == "ner":
        return (SpaCyDetector(),)
    if profile == "hybrid":
        return (RegexDetector(), SpaCyDetector(), ContextualNameDetector())
    if profile == "medical":
        return (
            RegexDetector(),
            MedicalDetector(),
            SpaCyDetector(),
            ContextualNameDetector(),
        )
    if profile == "domain":
        return (RegexDetector(), MedicalDetector())

    raise ValueError(
        f"unknown detector profile: {profile!r}; available profiles: {', '.join(_PROFILES)}"
    )


def _default_detectors() -> Tuple[EntityDetector, ...]:
    global _DEFAULT_DETECTORS
    if _DEFAULT_DETECTORS is None:
        _DEFAULT_DETECTORS = (RegexDetector(), SpaCyDetector(), ContextualNameDetector())
    return _DEFAULT_DETECTORS
