import pytest

from secure_rag.detection import detect_entities
from secure_rag.detectors import ner
from secure_rag.detectors.base import DetectorInitializationError, DetectorRuntimeError
from secure_rag.detectors.ner import SpaCyDetector


def test_missing_model_raises_initialization_error(monkeypatch):
    def boom(model=None):
        raise DetectorInitializationError("install en_core_web_sm")

    monkeypatch.setattr(ner, "_get_nlp", boom)
    with pytest.raises(DetectorInitializationError):
        list(SpaCyDetector().detect("Alice"))


def test_runtime_failure_raises_by_default(monkeypatch):
    def nlp(text):
        raise RuntimeError("boom")

    monkeypatch.setattr(ner, "_get_nlp", lambda model=None: nlp)
    with pytest.raises(DetectorRuntimeError):
        list(SpaCyDetector().detect("Alice"))


def test_warn_fallback_logs_and_returns_empty(monkeypatch, caplog):
    def nlp(text):
        raise RuntimeError("boom")

    monkeypatch.setattr(ner, "_get_nlp", lambda model=None: nlp)
    assert list(SpaCyDetector(on_error="warn").detect("Alice")) == []
    assert "spacy" in caplog.text.lower()


def test_detect_entities_does_not_swallow_failure():
    class Failing:
        name = "failing"
        priority = 9

        def detect(self, text):
            raise RuntimeError("detector down")

    with pytest.raises(RuntimeError):
        detect_entities("Alice", detectors=[Failing()])


def test_invalid_on_error_raises():
    with pytest.raises(ValueError):
        SpaCyDetector(on_error="ignore")


def test_missing_model_message_is_actionable(monkeypatch):
    import spacy

    def boom(model):
        raise OSError(f"model {model} not found")

    monkeypatch.setattr(spacy, "load", boom)
    monkeypatch.setattr(ner, "_nlp", None)
    with pytest.raises(DetectorInitializationError) as exc:
        ner._get_nlp("en_core_web_sm")
    assert "en_core_web_sm" in str(exc.value)
    assert "spacy" in str(exc.value).lower()
