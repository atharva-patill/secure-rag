import pytest

from secure_rag.detection import DetectedEntity
from secure_rag.masking import get_transform, mask_document
from secure_rag.policies import DefaultPolicy


def _entity(text, value, label="PERSON", start=None):
    if start is None:
        start = text.index(value)
    return DetectedEntity(start, start + len(value), value, label, "test", 0)


class FakeDetector:
    name = "fake"
    priority = 0

    def __init__(self, entities):
        self.entities = entities

    def detect(self, text):
        return list(self.entities)


def _mask(text, entities, transform="redaction"):
    return mask_document(
        text,
        policy=DefaultPolicy(),
        detectors=[FakeDetector(entities)],
        transform=transform,
    )


def test_redaction_uses_existing_placeholders_and_counts():
    text = "Alice Kumar met Bob Singh. Alice Kumar emailed a@example.com."
    entities = [
        _entity(text, "Alice Kumar"),
        _entity(text, "Bob Singh"),
        _entity(text, "Alice Kumar", start=text.index("Alice Kumar", 1)),
        _entity(text, "a@example.com", "EMAIL"),
    ]
    result = _mask(text, entities)
    assert "[NAME_MASKED]" in result.text
    assert "[EMAIL_MASKED]" in result.text
    assert "Alice Kumar" not in result.text
    assert result.counts["PERSON"] == 3
    assert result.counts["EMAIL"] == 1


def test_pseudonymisation_is_sequential_and_reuses_values():
    text = "Alice Kumar met Bob Singh. Alice Kumar emailed a@example.com."
    entities = [
        _entity(text, "Alice Kumar"),
        _entity(text, "Bob Singh"),
        _entity(text, "Alice Kumar", start=text.index("Alice Kumar", 1)),
        _entity(text, "a@example.com", "EMAIL"),
    ]
    result = _mask(text, entities, transform="pseudonymisation")
    assert "[PERSON_1]" in result.text
    assert "[PERSON_2]" in result.text
    assert result.text.count("[PERSON_1]") == 2
    assert "[EMAIL_1]" in result.text
    assert "Alice Kumar" not in result.text


def test_pseudonymisation_numbers_are_per_canonical_category():
    transform = get_transform("pseudonymisation")
    text = "Paris then Rome then Paris then a@b.com"
    entities = [
        DetectedEntity(0, 5, "Paris", "GPE", "test", 0),
        DetectedEntity(11, 15, "Rome", "LOC", "test", 0),
        DetectedEntity(21, 26, "Paris", "GPE", "test", 0),
        DetectedEntity(32, 39, "a@b.com", "EMAIL", "test", 0),
    ]
    result = transform.apply(text, entities)
    assert result.text == "[ADDRESS_1] then [ADDRESS_2] then [ADDRESS_1] then [EMAIL_1]"


def test_replacement_offsets_reconstruct_original():
    text = "Alice Kumar met Bob Singh."
    transform = get_transform("redaction")
    entities = [
        _entity(text, "Alice Kumar"),
        _entity(text, "Bob Singh"),
    ]
    result = transform.apply(text, entities)
    rebuilt = []
    cursor = 0
    for rep in result.replacements:
        rebuilt.append(text[cursor : rep.start])
        rebuilt.append(rep.placeholder)
        cursor = rep.end
    rebuilt.append(text[cursor:])
    assert "".join(rebuilt) == result.text


def test_adjacent_spans_are_offset_safe():
    text = "Alice KumarBob Singh"
    entities = [
        DetectedEntity(0, 11, "Alice Kumar", "PERSON", "test", 0),
        DetectedEntity(11, 20, "Bob Singh", "PERSON", "test", 0),
    ]
    result = get_transform("redaction").apply(text, entities)
    assert result.text == "[NAME_MASKED][NAME_MASKED]"


def test_overlapping_entities_raise():
    text = "Alice Kumar Singh"
    entities = [
        DetectedEntity(0, 11, "Alice Kumar", "PERSON", "test", 0),
        DetectedEntity(6, 17, "Kumar Singh", "PERSON", "test", 0),
    ]
    with pytest.raises(ValueError):
        get_transform("redaction").apply(text, entities)


def test_out_of_bounds_entity_raises():
    with pytest.raises(ValueError):
        get_transform("redaction").apply("Alice", [DetectedEntity(0, 99, "Alice", "PERSON", "t", 0)])


def test_no_entities_returns_text_unchanged():
    result = _mask("Nothing sensitive here.", [])
    assert result.text == "Nothing sensitive here."
    assert result.replacements == ()
    assert result.counts == {}


def test_unknown_transform_raises():
    with pytest.raises(ValueError):
        mask_document("Alice", policy=DefaultPolicy(), detectors=[], transform="nope")


def test_policy_keep_leaves_span_untouched():
    class KeepAll(DefaultPolicy):
        def should_mask(self, entity_label, entity_text):
            return False

    text = "Alice Kumar"
    result = mask_document(
        text,
        policy=KeepAll(),
        detectors=[FakeDetector([_entity(text, "Alice Kumar")])],
    )
    assert result.text == text
    assert result.replacements == ()


def test_pseudonymisation_state_is_fresh_per_call():
    text = "Alice Kumar"
    entities = [_entity(text, "Alice Kumar")]
    first = _mask(text, entities, transform="pseudonymisation")
    second = _mask(text, entities, transform="pseudonymisation")
    assert first.text == second.text == "[PERSON_1]"
