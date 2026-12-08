from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Tuple

from ..detectors.base import DetectedEntity

_CANONICAL_CATEGORIES = {
    "PERSON": "PERSON",
    "GPE": "ADDRESS",
    "LOC": "ADDRESS",
    "FAC": "ADDRESS",
    "ADDRESS": "ADDRESS",
    "ORG": "ORG",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "AADHAAR": "AADHAAR",
    "PAN": "PAN",
    "HEALTH_ID": "HEALTH_ID",
    "PATIENT_ID": "PATIENT_ID",
    "MRN": "PATIENT_ID",
    "DOB": "DOB",
}


def canonical_category(label: str) -> str:
    upper = str(label).upper()
    return _CANONICAL_CATEGORIES.get(upper, upper)


@dataclass(frozen=True)
class Replacement:
    start: int
    end: int
    label: str
    original: str
    placeholder: str


@dataclass(frozen=True)
class MaskResult:
    text: str
    replacements: Tuple[Replacement, ...]
    counts: Dict[str, int]


def build_result(
    text: str,
    entities: Iterable[DetectedEntity],
    placeholder_for: Callable[[DetectedEntity, str], str],
) -> MaskResult:
    """Render non-overlapping entity spans in one offset-safe pass.

    Overlapping or out-of-bounds spans are a programming error (the resolver
    should have removed overlaps), so they raise rather than silently
    corrupting offsets.
    """
    ordered = sorted(entities, key=lambda entity: (entity.start, entity.end))
    output = []
    replacements = []
    counts: Dict[str, int] = {}
    cursor = 0

    for entity in ordered:
        if not (0 <= entity.start < entity.end <= len(text)):
            raise ValueError(
                f"entity span out of bounds: {(entity.start, entity.end)} for text of "
                f"length {len(text)}"
            )
        if entity.start < cursor:
            raise ValueError(
                f"overlapping entity spans are not supported: {entity.label!r} at "
                f"{(entity.start, entity.end)} starts before {cursor}"
            )
        original = text[entity.start : entity.end]
        placeholder = placeholder_for(entity, original)
        output.append(text[cursor : entity.start])
        output.append(placeholder)
        cursor = entity.end
        replacements.append(
            Replacement(
                start=entity.start,
                end=entity.end,
                label=entity.label,
                original=original,
                placeholder=placeholder,
            )
        )
        category = canonical_category(entity.label)
        counts[category] = counts.get(category, 0) + 1

    output.append(text[cursor:])
    return MaskResult("".join(output), tuple(replacements), counts)
