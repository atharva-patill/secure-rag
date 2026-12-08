from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable


class DetectionError(Exception):
    """Base class for detector failures."""


class DetectorInitializationError(DetectionError):
    """A detector could not be initialized (for example a missing model)."""


class DetectorRuntimeError(DetectionError):
    """A detector failed while processing text."""


@dataclass(frozen=True)
class DetectedEntity:
    """A structured sensitive span in a document.

    ``label`` is the entity category (``PERSON``, ``EMAIL``, ``MEDICATION`` ...),
    ``source`` records which detector produced it, and ``priority`` is the
    overlap-resolution rank (lower wins). Detectors never format placeholders;
    that is the job of a transformation strategy.
    """

    start: int
    end: int
    text: str
    label: str
    source: str
    priority: int
    order: int = 0
    confidence: float = 1.0

    @property
    def category(self) -> str:
        return self.label


class EntityDetector(ABC):
    name = "detector"
    priority = 0

    @abstractmethod
    def detect(self, text: str) -> Iterable[DetectedEntity]:
        raise NotImplementedError
