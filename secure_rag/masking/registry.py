from __future__ import annotations

from typing import Dict, Type

from ..detectors.base import DetectedEntity
from .pseudonymisation import SequentialPseudonymisationTransform
from .redaction import RedactionTransform
from .result import MaskResult

_TRANSFORMS = {
    "redaction": RedactionTransform,
    "pseudonymisation": SequentialPseudonymisationTransform,
}


def get_transform(name: str) -> Type[object]:
    try:
        return _TRANSFORMS[name]()
    except KeyError:
        available = ", ".join(sorted(_TRANSFORMS))
        raise ValueError(f"unknown transform: {name!r}; available transforms: {available}")


__all__ = ["get_transform", "_TRANSFORMS"]
