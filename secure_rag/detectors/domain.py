from __future__ import annotations

import importlib.resources as resources
import re
from pathlib import Path
from typing import Iterable, Union

import yaml

from .base import DetectedEntity, EntityDetector

_DOMAIN_CONFIG_PACKAGE = "secure_rag.domain_configs"


class DomainDetector(EntityDetector):
    name = "domain"
    priority = 1

    def __init__(self, source: Union[str, Path]):
        self.source = str(source)
        config = _load_domain_config(source)
        self.config_name = str(config.get("name") or Path(str(source)).stem or "domain")
        self._term_rules = []
        self._pattern_rules = []

        terms = config.get("terms") or {}
        if not isinstance(terms, dict):
            raise ValueError(f"{source}: 'terms' must be a mapping of label -> list[str]")
        for label, values in terms.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{source}: domain labels must be non-empty strings")
            if not isinstance(values, list) or not all(
                isinstance(v, str) and v.strip() for v in values
            ):
                raise ValueError(f"{source}: 'terms.{label}' must be a list of non-empty strings")
            for value in values:
                pattern = re.compile(r"(?<!\w)" + re.escape(value) + r"(?!\w)", re.IGNORECASE)
                self._term_rules.append((str(label).upper(), pattern))

        patterns = config.get("patterns") or {}
        if not isinstance(patterns, dict):
            raise ValueError(f"{source}: 'patterns' must be a mapping of label -> list[str]")
        for label, values in patterns.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{source}: pattern labels must be non-empty strings")
            if not isinstance(values, list) or not all(
                isinstance(v, str) and v.strip() for v in values
            ):
                raise ValueError(f"{source}: 'patterns.{label}' must be a list of non-empty strings")
            for value in values:
                self._pattern_rules.append((str(label).upper(), re.compile(value, re.IGNORECASE)))

    def detect(self, text: str) -> Iterable[DetectedEntity]:
        for term_index, (label, pattern) in enumerate(self._term_rules):
            for match in pattern.finditer(text):
                yield DetectedEntity(
                    start=match.start(),
                    end=match.end(),
                    text=match.group(0),
                    label=label,
                    source=f"{self.name}:{self.config_name}",
                    priority=self.priority,
                    order=term_index,
                )

        for pattern_index, (label, pattern) in enumerate(self._pattern_rules):
            for match in pattern.finditer(text):
                yield DetectedEntity(
                    start=match.start(),
                    end=match.end(),
                    text=match.group(0),
                    label=label,
                    source=f"{self.name}:{self.config_name}",
                    priority=self.priority,
                    order=10_000 + pattern_index,
                )


class MedicalDetector(DomainDetector):
    def __init__(self):
        super().__init__("medical")


def _load_domain_config(source: Union[str, Path]) -> dict:
    path = Path(str(source))
    if path.suffix.lower() in {".yaml", ".yml"} and path.is_file():
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return data or {}

    resource = resources.files(_DOMAIN_CONFIG_PACKAGE).joinpath(f"{source}.yaml")
    if resource.is_file():
        with resource.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return data or {}

    raise FileNotFoundError(f"domain detector config not found: {source}")
