"""Thin adapter around Microsoft Presidio's analyzer and anonymizer engines.

The adapter is benchmark-only and deliberately lazy-imports Presidio so the
core package and the rest of the test suite do not require the optional
``benchmark`` extra.

Presidio is evaluated in its default out-of-the-box configuration: the stock
recognizer registry, stock context enhancer, and stock score thresholds. The
only environment adaptation is selecting the installed spaCy model
(``en_core_web_sm`` by default, matching ``secure-rag``'s NER model) in
Presidio's own ``default.yaml`` NLP configuration instead of the 400 MB
``en_core_web_lg`` model. No custom recognizers or template-specific rules are
added.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Presidio entity type -> secure-rag taxonomy category.
PRESIDIO_TO_CATEGORY: Dict[str, str] = {
    "PERSON": "PERSON",
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
    "EMAIL": "EMAIL",
    "DATE_TIME": "DATE",
    "LOCATION": "ADDRESS",
    "ORGANIZATION": "ORG",
    # Identifier-like Presidio entities collapse into the secure-rag ID/MRN
    # taxonomy. NRP is the Presidio NER mapping for spaCy NORP entities and is
    # grouped with the generic identifier output per the benchmark contract.
    "MEDICAL_LICENSE": "ID",
    "US_SSN": "ID",
    "IN_PAN": "ID",
    "IN_AADHAAR": "ID",
    "US_PASSPORT": "ID",
    "US_DRIVER_LICENSE": "ID",
    "US_ITIN": "ID",
    "US_BANK_NUMBER": "ID",
    "UK_NHS": "ID",
    "ID": "ID",
    "CREDIT_CARD": "ID",
    "IBAN_CODE": "ID",
    "NRP": "MRN",
}


def category_for_entity(entity_type: str) -> str:
    """Map a Presidio entity type to the secure-rag taxonomy."""
    return PRESIDIO_TO_CATEGORY.get(str(entity_type).upper(), "OTHER")


@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    text: str
    label: str
    original_label: str
    score: float


@dataclass(frozen=True)
class PresidioMaskResult:
    text: str
    spans: Tuple[EntitySpan, ...]
    analyze_seconds: float
    anonymize_seconds: float

    @property
    def total_seconds(self) -> float:
        return self.analyze_seconds + self.anonymize_seconds


def _default_nlp_configuration(model_name: str) -> Dict[str, Any]:
    import yaml
    import presidio_analyzer

    conf_path = (
        Path(presidio_analyzer.__file__).resolve().parent / "conf" / "default.yaml"
    )
    configuration = yaml.safe_load(conf_path.read_text(encoding="utf-8"))
    for model in configuration.get("models", []):
        if model.get("lang_code") == "en":
            model["model_name"] = model_name
    return configuration


def _create_default_analyzer(model_name: str):
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    configuration = _default_nlp_configuration(model_name)
    nlp_engine = NlpEngineProvider(nlp_configuration=configuration).create_engine()
    return AnalyzerEngine(nlp_engine=nlp_engine)


def _create_default_anonymizer():
    from presidio_anonymizer import AnonymizerEngine

    return AnonymizerEngine()


class PresidioAdapter:
    """Evaluate Presidio's default analyzer + anonymizer with timing."""

    def __init__(
        self,
        analyzer: Any = None,
        anonymizer: Any = None,
        *,
        language: str = "en",
        nlp_model: Optional[str] = None,
    ) -> None:
        self.language = language
        self.nlp_model = nlp_model or os.getenv("SPACY_MODEL") or "en_core_web_sm"
        self._analyzer = analyzer
        self._anonymizer = anonymizer
        if self._analyzer is None:
            self._analyzer = _create_default_analyzer(self.nlp_model)
        if self._anonymizer is None:
            self._anonymizer = _create_default_anonymizer()

    def analyze(self, text: str) -> Tuple[List[EntitySpan], List[Any], float]:
        """Run Presidio's analyzer and return mapped spans plus timing."""
        started = time.perf_counter()
        results = self._analyzer.analyze(text=text, language=self.language)
        elapsed = time.perf_counter() - started
        spans: List[EntitySpan] = []
        for result in results:
            start = int(result.start)
            end = int(result.end)
            original_label = str(result.entity_type)
            spans.append(
                EntitySpan(
                    start=start,
                    end=end,
                    text=text[start:end],
                    label=category_for_entity(original_label),
                    original_label=original_label,
                    score=float(result.score),
                )
            )
        spans.sort(key=lambda span: (span.start, span.end, span.original_label))
        return spans, list(results), elapsed

    def anonymize(
        self,
        text: str,
        analyzer_results: Sequence[Any],
        spans: Sequence[EntitySpan],
    ) -> Tuple[str, float]:
        """Run Presidio's anonymizer with ``[CATEGORY]`` replace operators."""
        from presidio_anonymizer.entities import OperatorConfig

        operators = {
            span.original_label: OperatorConfig(
                "replace", {"new_value": f"[{span.label}]"}
            )
            for span in spans
        }
        started = time.perf_counter()
        result = self._anonymizer.anonymize(
            text=text,
            analyzer_results=list(analyzer_results),
            operators=operators,
        )
        elapsed = time.perf_counter() - started
        return result.text, elapsed

    def mask_text(self, text: str) -> PresidioMaskResult:
        spans, analyzer_results, analyze_seconds = self.analyze(text)
        masked_text, anonymize_seconds = self.anonymize(
            text, analyzer_results, spans
        )
        return PresidioMaskResult(
            text=masked_text,
            spans=tuple(spans),
            analyze_seconds=analyze_seconds,
            anonymize_seconds=anonymize_seconds,
        )
