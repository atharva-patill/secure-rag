import pytest

from benchmarks.baselines.presidio_adapter import (
    PresidioAdapter,
    PresidioMaskResult,
    category_for_entity,
)


def test_category_mapping_matches_secure_rag_taxonomy():
    assert category_for_entity("PERSON") == "PERSON"
    assert category_for_entity("PHONE_NUMBER") == "PHONE"
    assert category_for_entity("EMAIL_ADDRESS") == "EMAIL"
    assert category_for_entity("DATE_TIME") == "DATE"
    assert category_for_entity("LOCATION") == "ADDRESS"
    assert category_for_entity("MEDICAL_LICENSE") == "ID"
    assert category_for_entity("US_SSN") == "ID"
    assert category_for_entity("IN_PAN") == "ID"
    assert category_for_entity("IN_AADHAAR") == "ID"
    assert category_for_entity("NRP") == "MRN"
    assert category_for_entity("SOME_FUTURE_ID_TYPE") == "OTHER"


def test_adapter_returns_spans_timing_and_redacted_placeholders():
    pytest.importorskip("presidio_analyzer")
    pytest.importorskip("presidio_anonymizer")
    adapter = PresidioAdapter()
    raw_text = "Contact John Smith at john.smith@example.com for follow-up."
    result = adapter.mask_text(raw_text)

    assert isinstance(result, PresidioMaskResult)
    assert "[PERSON]" in result.text
    assert "[EMAIL]" in result.text
    assert "John Smith" not in result.text
    assert "john.smith@example.com" not in result.text
    assert result.analyze_seconds > 0.0
    assert result.anonymize_seconds >= 0.0
    assert result.total_seconds == pytest.approx(
        result.analyze_seconds + result.anonymize_seconds
    )
    assert any(
        span.label == "PERSON" and span.original_label == "PERSON"
        for span in result.spans
    )
    assert any(
        span.label == "EMAIL"
        and span.original_label in {"EMAIL_ADDRESS", "EMAIL"}
        for span in result.spans
    )
    for span in result.spans:
        assert 0 <= span.start < span.end <= len(raw_text)
        assert span.text == raw_text[span.start : span.end]


def test_adapter_maps_id_entity_to_id_placeholder():
    pytest.importorskip("presidio_analyzer")
    pytest.importorskip("presidio_anonymizer")
    from presidio_analyzer import RecognizerResult

    class FakeAnalyzer:
        def analyze(self, text, language):
            return [RecognizerResult("US_SSN", 0, 3, 0.99)]

    adapter = PresidioAdapter(analyzer=FakeAnalyzer())
    result = adapter.mask_text("123 rest")
    assert result.text == "[ID] rest"
    assert len(result.spans) == 1
    assert result.spans[0].label == "ID"
    assert result.spans[0].original_label == "US_SSN"
