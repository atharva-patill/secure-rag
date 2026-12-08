from __future__ import annotations

from typing import Optional, Sequence

from ..detection import detect_entities
from ..detectors.base import EntityDetector
from ..policies.base import MaskingPolicy
from ..policies.default import DefaultPolicy
from .registry import get_transform
from .result import MaskResult


def mask_document(
    text: str,
    *,
    policy: Optional[MaskingPolicy] = None,
    detectors: Optional[Sequence[EntityDetector]] = None,
    transform: str = "redaction",
) -> MaskResult:
    """Detect once on the original text, filter by policy, then transform.

    ``policy=None`` keeps the historical low-level default (mask everything).
    Pipeline entrypoints such as ``index_records`` and ``build_rag`` resolve
    their own production medical policy instead.
    """
    policy = policy or DefaultPolicy()
    entities = detect_entities(text, detectors=detectors)
    selected = [entity for entity in entities if policy.should_mask(entity.label, entity.text)]
    return get_transform(transform).apply(text, selected)


def mask_text(
    text: str,
    policy: Optional[MaskingPolicy] = None,
    detectors: Optional[Sequence[EntityDetector]] = None,
    transform: str = "redaction",
) -> str:
    return mask_document(
        text, policy=policy, detectors=detectors, transform=transform
    ).text
