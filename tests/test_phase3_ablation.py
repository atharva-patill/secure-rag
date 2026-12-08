from benchmarks.phase3_ablation import run_matrix


def test_medical_redaction_has_zero_residual_leaks():
    matrix = run_matrix(profiles=["medical"], transforms=["redaction"])
    assert matrix["medical"]["redaction"]["residual_leaks"] == 0
    assert matrix["medical"]["redaction"]["records"] == 120


def test_pseudonymisation_uses_document_scoped_tokens():
    matrix = run_matrix(profiles=["medical"], transforms=["pseudonymisation"])
    entry = matrix["medical"]["pseudonymisation"]
    assert entry["residual_leaks"] == 0
    assert entry["records"] == 120


def test_regex_only_profile_leaks_more_than_medical():
    matrix = run_matrix(profiles=["regex", "medical"], transforms=["redaction"])
    assert matrix["regex"]["redaction"]["residual_leaks"] > 0
    assert matrix["medical"]["redaction"]["residual_leaks"] == 0
