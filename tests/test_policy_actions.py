from secure_rag.policies import Action, ConfigurablePolicy, DefaultPolicy, load_policy


def test_default_policy_decides_mask():
    assert DefaultPolicy().decide("PERSON", "Alice") is Action.MASK


def test_configurable_policy_preserves_terms():
    policy = ConfigurablePolicy(
        entity_decisions={"PERSON": "mask", "ORG": "keep"},
        preserved_terms=["Amlodipine"],
    )
    assert policy.decide("ORG", "Apollo Hospital") is Action.KEEP
    assert policy.decide("MEDICATION", "Amlodipine") is Action.KEEP
    assert policy.decide("PERSON", "Alice") is Action.MASK
    assert policy.decide("UNKNOWN", "mystery") is Action.MASK


def test_medical_policy_masks_person_and_keeps_medication():
    policy = load_policy("medical")
    assert policy.decide("PERSON", "Ranveer Das") is Action.MASK
    assert policy.decide("MEDICATION", "Amlodipine") is Action.KEEP


def test_decide_matches_should_mask():
    policy = load_policy("medical")
    for label, text in (
        ("PERSON", "Alice"),
        ("MEDICATION", "Amlodipine"),
        ("DIAGNOSIS", "Hypertension"),
        ("ORG", "Apollo Hospital"),
    ):
        expected = Action.MASK if policy.should_mask(label, text) else Action.KEEP
        assert policy.decide(label, text) is expected


def test_action_is_a_string_enum():
    assert Action.MASK.value == "mask"
    assert Action.KEEP.value == "keep"
    assert Action.MASK == "mask"
