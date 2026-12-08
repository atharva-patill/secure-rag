from secure_rag.detection import DetectedEntity, resolve_overlaps


def test_category_and_confidence_defaults():
    entity = DetectedEntity(0, 5, "Alice", "PERSON", "regex", 0)
    assert entity.category == "PERSON"
    assert entity.confidence == 1.0


def test_resolve_overlaps_prefers_lower_priority():
    chosen = resolve_overlaps(
        [
            DetectedEntity(0, 16, "Kashvi Dhaliwal", "PERSON", "contextual:name", 1),
            DetectedEntity(0, 6, "Kashvi", "PRODUCT", "spacy", 2),
        ]
    )
    assert [(e.start, e.end, e.label) for e in chosen] == [(0, 16, "PERSON")]


def test_regex_profile_returns_only_regex():
    from secure_rag.detection import load_detector_stack

    stack = load_detector_stack("regex")
    assert [d.name for d in stack] == ["regex"]
