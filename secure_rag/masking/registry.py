from __future__ import annotations

from typing import Iterable, Protocol, cast

from ..detectors.base import DetectedEntity
from .pseudonymisation import SequentialPseudonymisationTransform
from .redaction import RedactionTransform
from .result import MaskResult

class Transform(Protocol):
    def apply(self, text: str, entities: Iterable[DetectedEntity]) -> MaskResult: ...


_TRANSFORMS = {
    "redaction": RedactionTransform,
    "pseudonymisation": SequentialPseudonymisationTransform,
}


def get_transform(name: str) -> Transform:
    try:
        return cast(Transform, _TRANSFORMS[name]())
    except KeyError:
        available = ", ".join(sorted(_TRANSFORMS))
        raise ValueError(f"unknown transform: {name!r}; available transforms: {available}")


__all__ = ["get_transform", "_TRANSFORMS"]
