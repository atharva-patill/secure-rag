from __future__ import annotations

from typing import List, Sequence

from .base import DetectedEntity


def _absorb_contextual_ner(candidates: Sequence[DetectedEntity]) -> List[DetectedEntity]:
    """Make contextual full-name spans win contained spaCy fragments.

    A spaCy span fully inside a contextual PERSON span is dropped, and a
    contextual span fully inside a spaCy span is dropped, so the union is
    never split between two labels. Regex and domain spans are untouched:
    structured identifiers always win.
    """
    contextual = [
        entity
        for entity in candidates
        if entity.source == "contextual:name" and entity.label == "PERSON"
    ]
    if not contextual:
        return list(candidates)

    dropped = set()
    for index, entity in enumerate(candidates):
        if entity.source != "spacy":
            continue
        for other_index, other in enumerate(candidates):
            if other_index == index:
                continue
            if not (other.source == "contextual:name" and other.label == "PERSON"):
                continue
            if other.start <= entity.start and entity.end <= other.end:
                dropped.add(index)
            elif entity.start <= other.start and other.end <= entity.end:
                dropped.add(other_index)

    return [entity for index, entity in enumerate(candidates) if index not in dropped]


def resolve_overlaps(candidates: Sequence[DetectedEntity]) -> List[DetectedEntity]:
    candidates = _absorb_contextual_ner(candidates)
    ordered = sorted(
        candidates,
        key=lambda ent: (
            ent.priority,
            ent.order,
            -(ent.end - ent.start),
            ent.start,
            ent.end,
            ent.label,
            ent.source,
            ent.text.lower(),
        ),
    )

    chosen: List[DetectedEntity] = []
    for candidate in ordered:
        if any(
            candidate.start < existing.end and existing.start < candidate.end
            for existing in chosen
        ):
            continue
        chosen.append(candidate)

    return sorted(
        chosen,
        key=lambda ent: (ent.start, ent.end, ent.priority, ent.order, ent.label, ent.source),
    )


_resolve_overlaps = resolve_overlaps
