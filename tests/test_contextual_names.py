from secure_rag.detection import DetectedEntity, detect_entities, load_detector_stack, resolve_overlaps
from secure_rag.detectors.contextual import ContextualNameDetector
from secure_rag.policies import load_policy
from secure_rag.masker import mask_text


def _contextual(text):
    return [
        entity
        for entity in ContextualNameDetector().detect(text)
        if entity.label == "PERSON"
    ]


def test_record_start_names_with_action_cues():
    cases = {
        "Ranveer Das arrived at Narayana Health reporting fever.": "Ranveer Das",
        "Nandini Boase (DOB 27/06/1981), visited Narayana Health.": "Nandini Boase",
        "Bahadurjit Borde was admitted to Apollo Hospital.": "Bahadurjit Borde",
        "Kashvi Dhaliwal arrived at KIMS Hospital.": "Kashvi Dhaliwal",
        "Orinder Sinha was admitted to KIMS Hospital.": "Orinder Sinha",
    }
    for text, expected in cases.items():
        found = [entity.text for entity in _contextual(text)]
        assert expected in found, (text, found)


def test_explicit_patient_field_and_prefix_and_salutation():
    assert "John Doe" in [e.text for e in _contextual("Patient Name: John Doe")]
    assert "John Doe" in [e.text for e in _contextual("Patient John Doe visited the clinic.")]
    assert "Rajesh Kumar" in [e.text for e in _contextual("Dr. Rajesh Kumar reviewed the chart.")]
    assert "Meera Rao" in [e.text for e in _contextual("Ms. Meera Rao presented with pain.")]


def test_verified_aadhaar_and_hospitals_are_not_names():
    text = "Verified Aadhaar 5708 4727 2480. Narayana Health reported the result."
    names = [
        entity.text
        for entity in detect_entities(text, detectors=load_detector_stack("hybrid"))
        if entity.label == "PERSON"
    ]
    assert "Verified Aadhaar" not in names
    assert "Narayana Health" not in names


def test_clinical_sentences_do_not_trigger_contextual_names():
    for text in (
        "Patient presents with fever and cough.",
        "Prescribed sertraline 50mg for management.",
        "Diagnosis indicated gastritis.",
        "Clinical assessment: BMI was 24.3.",
        "Treatment plan includes paracetamol 650mg.",
        "Discharge scheduled for tomorrow.",
        "Medical records show iron deficiency anemia.",
        "Diabetes is a chronic condition.",
        "History includes seasonal allergies.",
    ):
        assert _contextual(text) == [], text


def test_partial_spacy_span_is_expanded_to_full_name():
    text = "Kashvi Dhaliwal arrived at the clinic."
    chosen = resolve_overlaps(
        [
            DetectedEntity(0, 6, "Kashvi", "PERSON", "spacy", 2),
            DetectedEntity(
                0, 16, "Kashvi Dhaliwal", "PERSON", "contextual:name", 1, confidence=0.8
            ),
        ]
    )
    assert [(e.start, e.end, e.label) for e in chosen] == [(0, 16, "PERSON")]


def test_product_labelled_full_name_is_still_masked():
    text = "Kashvi Dhaliwal arrived at the clinic."
    masked = mask_text(
        text,
        policy=load_policy("medical"),
        detectors=load_detector_stack("medical"),
    )
    assert "Kashvi Dhaliwal" not in masked
    assert "[NAME_MASKED]" in masked


def test_contextual_spans_are_in_bounds_and_non_overlapping():
    text = "Ranveer Das arrived. Patient Name: John Doe. Dr. Meera Rao visited."
    entities = _contextual(text)
    assert entities
    for entity in entities:
        assert 0 <= entity.start < entity.end <= len(text)
        assert entity.text == text[entity.start : entity.end]
    ordered = sorted(entities, key=lambda e: e.start)
    for left, right in zip(ordered, ordered[1:]):
        assert left.end <= right.start


def test_no_residual_names_are_hardcoded_in_the_library():
    from pathlib import Path

    names = ("Ranveer Das", "Nandini Boase", "Bahadurjit Borde", "Kashvi Dhaliwal", "Orinder Sinha")
    source = Path("secure_rag")
    for path in source.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for name in names:
            assert name not in text, (path, name)
