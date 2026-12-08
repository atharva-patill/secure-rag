from __future__ import annotations

from typing import List, Sequence

from .base import DetectedEntity


def resolve_overlaps(candidates: Sequence[DetectedEntity]) -> List[DetectedEntity]:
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
