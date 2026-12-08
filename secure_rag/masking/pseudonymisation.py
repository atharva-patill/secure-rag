from __future__ import annotations

from typing import Dict, Iterable, Tuple

from ..detectors.base import DetectedEntity
from .result import MaskResult, build_result, canonical_category


def _normalize(text: str) -> str:
    return " ".join(str(text).lower().split())


class SequentialPseudonymisationTransform:
    """Replace spans with document-scoped sequential category tokens.

    Counters are per canonical category and per call. The same normalised
    original text reuses its token within the document, so repeated mentions
    stay consistent. No key and no cross-document state are kept.
    """

    name = "pseudonymisation"

    def apply(self, text: str, entities: Iterable[DetectedEntity]) -> MaskResult:
        counters: Dict[str, int] = {}
        assigned: Dict[Tuple[str, str], str] = {}

        def placeholder_for(entity: DetectedEntity, original: str) -> str:
            category = canonical_category(entity.label)
            key = (category, _normalize(original))
            if key not in assigned:
                counters[category] = counters.get(category, 0) + 1
                assigned[key] = f"[{category}_{counters[category]}]"
            return assigned[key]

        return build_result(text, entities, placeholder_for)
