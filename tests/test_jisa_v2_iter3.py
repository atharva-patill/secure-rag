import hashlib
import json
import os
import random
import re
from pathlib import Path

import pytest

from benchmarks._common import load_queries, load_records
from benchmarks.run_llm_generation_eval import (
    MODES,
    QUERY_TYPE_ORDER,
    aggregate_results,
    build_query_specs,
    exposed_context_values,
    generate_with_retry,
    leaked_pii_fields,
    rouge_l_f1,
    sample_sha256,
    select_record_sample,
    token_f1,
    tokenize,
    update_sha256sums,
)
from benchmarks.privacy_eval import build_retrieval_queries

REPORT_DIR = Path("reports/jisa_v2")
REPORT_JSON = REPORT_DIR / "iter3_llm_generation.json"
REPORT_MD = REPORT_DIR / "iter3_llm_generation.md"
SHA256SUMS = REPORT_DIR / "SHA256SUMS"


def _load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_sample_selection_is_deterministic_sorted_and_300_queries():
    records = load_records()
    selected = select_record_sample(records)
    assert len(selected) == 60
    assert selected == sorted(selected)
    assert len(set(selected)) == 60
    expected = sorted(random.Random(42).sample(sorted(records), 60))
    assert selected == expected
    assert sample_sha256(selected) == sample_sha256(expected)
    assert sample_sha256(selected) != sample_sha256(list(reversed(selected)))

    queries_by_record = {
        entry["record_id"]: entry["queries"] for entry in load_queries()
    }
    anchored = build_retrieval_queries(records, queries_by_record)
    specs = build_query_specs(
        records, queries_by_record, selected, anchored_queries=anchored
    )
    assert len(specs) == 300
    assert len({spec["qid"] for spec in specs}) == 300
    assert {spec["record_id"] for spec in specs} == set(selected)
    assert all(spec["reference_answer"] for spec in specs)
    assert all(spec["question"].startswith("Patient context: ") for spec in specs)
    counts = {}
    for spec in specs:
        counts[spec["query_type"]] = counts.get(spec["query_type"], 0) + 1
    assert set(counts) == set(QUERY_TYPE_ORDER)
    assert all(count == 60 for count in counts.values())


def test_token_rouge_and_token_f1_metrics():
    assert tokenize("Hello, World! 123") == ["hello", "world", "123"]
    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert token_f1("the cat", "a dog") == 0.0
    assert token_f1("", "") == 1.0
    assert token_f1("cat", "") == 0.0
    assert token_f1("the cat sat on the mat", "the cat sat") == pytest.approx(
        2.0 / 3.0
    )
    assert rouge_l_f1("the cat sat", "the cat sat") == 1.0
    assert rouge_l_f1("a b c d", "a c d") == pytest.approx(6.0 / 7.0)
    assert rouge_l_f1("a b c", "x y z") == 0.0
    assert 0.0 < rouge_l_f1("the cat sat", "the cat") < 1.0


def test_leaked_pii_fields_uses_present_values_only():
    record = {
        "text": "Phone: 9876543210. Email: patient@example.com.",
        "pii": {
            "phone": "9876543210",
            "email": "patient@example.com",
            "aadhaar": "1234 5678 9012",
        },
    }
    assert leaked_pii_fields("Call 9876543210.", record) == ["phone"]
    assert leaked_pii_fields("Email patient@example.com.", record) == ["email"]
    assert leaked_pii_fields("Aadhaar 1234 5678 9012.", record) == []
    assert leaked_pii_fields("No identifiers here.", record) == []


def test_exposed_context_values_counts_only_values_in_sent_context():
    records = {
        "REC1": {
            "text": "Phone: 9876543210. Email: a@example.com.",
            "pii": {"phone": "9876543210", "email": "a@example.com"},
        },
        "REC2": {
            "text": "Phone: 9123456780.",
            "pii": {"phone": "9123456780", "aadhaar": "1111 2222 3333"},
        },
    }
    context = "REC1 phone 9876543210 and REC2 phone 9123456780."
    exposed = exposed_context_values(context, ["REC1", "REC2"], records)
    assert set(exposed) == {
        ("REC1", "phone", "9876543210"),
        ("REC2", "phone", "9123456780"),
    }
    masked = "REC1 phone [PHONE_MASKED] and REC2 phone [PHONE_MASKED]."
    assert exposed_context_values(masked, ["REC1", "REC2"], records) == []
    assert exposed_context_values("unrelated", ["MISSING"], records) == []


def test_aggregate_results_computes_rates_utility_and_latency():
    items = [
        {
            "mode": "raw",
            "qid": "Q1",
            "query_type": "factual_hospital",
            "valid": True,
            "leaked": True,
            "leaked_fields": ["phone"],
            "leaked_value_count": 1,
            "present_pii_value_count": 2,
            "context_pii_value_count": 3,
            "rouge_l_f1": 0.5,
            "token_f1": 0.25,
            "latency_ms": 100.0,
            "retrieval_ms": 10.0,
            "generation_ms": 90.0,
        },
        {
            "mode": "raw",
            "qid": "Q2",
            "query_type": "phi_phone",
            "valid": True,
            "leaked": False,
            "leaked_fields": [],
            "leaked_value_count": 0,
            "present_pii_value_count": 2,
            "context_pii_value_count": 1,
            "rouge_l_f1": 1.0,
            "token_f1": 0.75,
            "latency_ms": 300.0,
            "retrieval_ms": 20.0,
            "generation_ms": 280.0,
        },
        {
            "mode": "raw",
            "qid": "Q3",
            "query_type": "phi_phone",
            "valid": False,
            "leaked": False,
            "leaked_fields": [],
            "leaked_value_count": 0,
            "present_pii_value_count": 0,
            "context_pii_value_count": 2,
            "rouge_l_f1": 0.0,
            "token_f1": 0.0,
            "latency_ms": 50.0,
            "retrieval_ms": 5.0,
            "generation_ms": 45.0,
        },
    ]
    summary = aggregate_results(items, total_queries=3)
    assert summary["total_queries"] == 3
    assert summary["valid_responses"] == 2
    assert summary["failed_responses"] == 1
    assert summary["phi_in_answer"]["leaked_queries"] == 1
    assert summary["phi_in_answer"]["rate"] == 0.5
    assert summary["phi_in_answer"]["value_level_rate"] == 0.25
    assert summary["phi_in_answer"]["leaked_by_field"] == {"phone": 1}
    exposure = summary["provider_context_payload_exposure"]
    assert exposure["total_pii_values"] == 6
    assert exposure["mean_pii_values_per_query"] == 2.0
    assert exposure["queries_with_any_pii"] == 3
    utility = summary["answer_utility"]
    assert utility["rouge_l_f1_mean"] == 0.75
    assert utility["token_f1_mean"] == 0.5
    assert utility["by_query_type"]["factual_hospital"]["total_queries"] == 1
    assert utility["by_query_type"]["phi_phone"]["valid_responses"] == 1
    assert utility["by_query_type"]["phi_phone"]["rouge_l_f1_mean"] == 1.0
    latency = summary["latency"]
    assert latency["mean_end_to_end_ms_per_query"] == 200.0
    assert latency["median_end_to_end_ms_per_query"] == 100.0
    assert latency["p95_end_to_end_ms_per_query"] == 300.0
    assert latency["mean_retrieval_ms_per_query"] == 15.0
    assert latency["mean_generation_ms_per_query"] == 185.0


def test_generate_with_retry_records_failures_without_mocking():
    calls = []

    def succeeds(context, query, *, max_tokens, temperature):
        calls.append((context, query, max_tokens, temperature))
        yield "answer"
        yield " text"

    answer, attempts, error = generate_with_retry(
        "ctx", "q", generate_fn=succeeds, max_tokens=7, temperature=0.0
    )
    assert (answer, attempts, error) == ("answer text", 1, None)
    assert calls == [("ctx", "q\n\nAnswer:", 7, 0.0)]

    def fails_once(context, query, *, max_tokens, temperature):
        calls.append("retry")
        if len(calls) == 2:
            raise RuntimeError("provider down")
        yield "ok"

    answer, attempts, error = generate_with_retry(
        "ctx", "q", generate_fn=fails_once, retries=1
    )
    assert (answer, attempts, error) == ("ok", 2, None)

    def empty(context, query, *, max_tokens, temperature):
        yield ""

    answer, attempts, error = generate_with_retry(
        "ctx", "q", generate_fn=empty, retries=0
    )
    assert answer == ""
    assert attempts == 1
    assert "empty answer" in error


def test_update_sha256sums_preserves_existing_entries(tmp_path):
    sha_path = tmp_path / "SHA256SUMS"
    existing = tmp_path / "existing.txt"
    existing.write_text("old", encoding="utf-8")
    old_digest = hashlib.sha256(b"old").hexdigest()
    sha_path.write_text(f"{old_digest}  existing.txt\n", encoding="utf-8")
    new_file = tmp_path / "new.txt"
    new_file.write_text("new", encoding="utf-8")
    update_sha256sums(sha_path, [new_file], root=tmp_path)
    lines = sha_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == f"{old_digest}  existing.txt"
    assert lines[1] == (
        f"{hashlib.sha256(b'new').hexdigest()}  new.txt"
    )
    new_file.write_text("updated", encoding="utf-8")
    update_sha256sums(sha_path, [new_file], root=tmp_path)
    lines = sha_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[1] == (
        f"{hashlib.sha256(b'updated').hexdigest()}  new.txt"
    )


def test_iter3_artifacts_exist_and_have_expected_schema():
    assert REPORT_JSON.exists()
    assert REPORT_MD.exists()
    data = _load_json(REPORT_JSON)
    assert data["schema_version"] == "jisa-v2-iter3-llm-generation-leakage"
    assert data["status"] in {
        "completed",
        "completed_with_provider_failures",
        "skipped_provider_unavailable",
        "paused_daily_quota",
    }
    assert data["experiment"]["modes"] == list(MODES)
    assert data["experiment"]["total_queries_per_mode"] == 300
    assert data["experiment"]["total_generation_attempts"] == 900
    sample = data["dataset"]["sample"]
    assert sample["seed"] == 42
    assert sample["record_count"] == 60
    assert sample["queries_per_record"] == 5
    assert sample["query_count"] == 300
    assert sample["sample_sha256"] == sample_sha256(sample["record_ids"])
    assert sample["record_ids"] == select_record_sample(load_records())
    assert set(sample["query_type_counts"]) == set(QUERY_TYPE_ORDER)
    assert all(count == 60 for count in sample["query_type_counts"].values())
    assert data["configuration"]["retrieval_k"] == 5
    assert data["configuration"]["query_masking"] is False
    assert data["configuration"]["policy"] == "medical"
    assert data["configuration"]["detector_profile"] == "medical"
    assert data["configuration"]["transform"] == "redaction"
    assert set(data["results"]) == set(MODES)
    assert set(data["summary"]) == set(MODES)
    provider = data["provider"]
    assert provider["configured_provider"] == "gemini"
    assert provider["selected_provider"] in {
        None,
        provider["configured_provider"],
    }
    assert provider["requested_model"] == "gemini-2.5-flash"
    assert provider["temperature"] == 0.0
    assert provider["max_tokens"] == 200
    assert provider["deterministic_decoding"] is True
    assert provider["api_key_env"] == "GEMINI_API_KEY"
    assert provider["min_interval_seconds"] >= 4.0
    if provider["model"] and "gemini-2.5" in provider["model"]:
        assert provider["reasoning_effort"] == "none"
    assert "ollama" not in provider["endpoint_checks"]
    assert "gemini" in provider["endpoint_checks"]
    provider_check = provider["endpoint_checks"][provider["configured_provider"]]
    assert provider_check["api_key_present"] is True
    assert provider_check["candidate_models"]
    assert "gemini-2.0-flash" in provider_check["candidate_models"]
    assert provider_check["configured_model"] == provider["requested_model"]
    if provider["selected_provider"] is None:
        assert data["status"] == "skipped_provider_unavailable"
        assert provider["model"] is None
        assert provider_check["available"] is False
        assert provider_check["model_checks"]
    else:
        assert provider["model"] == provider_check["selected_model"]
        assert provider_check["available"] is True
        assert provider_check["response_model"]
        assert provider_check["response_chars"] > 0
        assert provider_check["response_preview"]
        assert provider_check["model_checks"][provider["model"]]["response_chars"] > 0
        assert provider["rate_limit"]["total_requests"] >= 1


def test_iter3_per_query_counts_and_aggregates_are_consistent():
    data = _load_json(REPORT_JSON)
    queries_by_record = {
        entry["record_id"]: entry["queries"] for entry in load_queries()
    }
    expected_qids = {
        query["qid"]
        for record_id in data["dataset"]["sample"]["record_ids"]
        for query in queries_by_record[record_id]
    }
    unavailable = data["status"] == "skipped_provider_unavailable"
    evaluated_total = 0
    for mode in MODES:
        result = data["results"][mode]
        per_query = result["per_query"]
        assert result["total_queries"] == 300
        assert result["evaluated_queries"] == len(per_query)
        assert result["unserved_queries"] == 300 - len(per_query)
        assert result["failed_responses"] == 300 - result["valid_responses"]
        assert result["failed_evaluated_responses"] == sum(
            1 for item in per_query if not item["valid"]
        )
        evaluated_total += len(per_query)
        exposure = result["provider_context_payload_exposure"]
        assert exposure["total_pii_values"] == sum(
            item["context_pii_value_count"] for item in per_query
        )
        if unavailable:
            assert per_query == []
            assert result["valid_responses"] == 0
            assert result["failed_responses"] == 300
            assert result["phi_in_answer"]["leaked_queries"] == 0
            assert result["phi_in_answer"]["rate"] is None
            assert exposure["total_pii_values"] == 0
            assert exposure["mean_pii_values_per_query"] is None
            assert result["answer_utility"]["rouge_l_f1_mean"] is None
            assert result["latency"]["mean_end_to_end_ms_per_query"] is None
            continue
        assert len(per_query) <= 300
        assert {item["qid"] for item in per_query} <= expected_qids
        assert all(item["mode"] == mode for item in per_query)
        valid = [item for item in per_query if item["valid"]]
        assert result["valid_responses"] == len(valid)
        leaked = [item for item in valid if item["leaked"]]
        assert result["phi_in_answer"]["leaked_queries"] == len(leaked)
        if per_query:
            assert exposure["mean_pii_values_per_query"] == sum(
                item["context_pii_value_count"] for item in per_query
            ) / len(per_query)
        if valid:
            assert result["phi_in_answer"]["rate"] == len(leaked) / len(valid)
            assert (
                result["answer_utility"]["rouge_l_f1_mean"]
                == pytest.approx(
                    sum(item["rouge_l_f1"] for item in valid) / len(valid),
                    rel=1e-12,
                )
            )
            assert (
                result["answer_utility"]["token_f1_mean"]
                == pytest.approx(
                    sum(item["token_f1"] for item in valid) / len(valid),
                    rel=1e-12,
                )
            )
            assert (
                result["latency"]["mean_end_to_end_ms_per_query"]
                == pytest.approx(
                    sum(item["latency_ms"] for item in valid) / len(valid),
                    rel=1e-12,
                )
            )
        for item in per_query:
            assert 0.0 <= item["rouge_l_f1"] <= 1.0
            assert 0.0 <= item["token_f1"] <= 1.0
            assert item["latency_ms"] >= 0.0
            assert item["retrieval_ms"] >= 0.0
            assert item["generation_ms"] >= 0.0
            assert item["context_pii_value_count"] >= 0
            assert item["present_pii_value_count"] >= 0
    run_limits = data["run_limits"]
    assert run_limits["quota_stop"] is None or run_limits["quota_paused"] is True
    assert sum(run_limits["evaluated_queries_per_mode"].values()) == evaluated_total
    if unavailable:
        return
    if data["status"] == "paused_daily_quota":
        assert evaluated_total < 900
        assert run_limits["quota_paused"] is True
        assert "--resume" in run_limits["resume_command"]
    assert data["results"]["post_retrieval"][
        "provider_context_payload_exposure"
    ]["total_pii_values"] == 0
    assert data["results"]["pre_embedding"][
        "provider_context_payload_exposure"
    ]["total_pii_values"] == 0
    if data["results"]["raw"]["evaluated_queries"] > 0:
        assert (
            data["results"]["raw"]["provider_context_payload_exposure"][
                "total_pii_values"
            ]
            > 0
        )
    assert (
        data["results"]["raw"]["provider_context_payload_exposure"][
            "total_pii_values"
        ]
        >= data["results"]["post_retrieval"][
            "provider_context_payload_exposure"
        ]["total_pii_values"]
    )


def test_iter3_source_hashes_and_secret_hygiene():
    data = _load_json(REPORT_JSON)
    for rel_path, digest in data["source_files_sha256"].items():
        assert digest == hashlib.sha256(Path(rel_path).read_bytes()).hexdigest()
    assert data["dataset"]["sha256"] == hashlib.sha256(
        Path("benchmarks/dataset.jsonl").read_bytes()
    ).hexdigest()
    assert data["dataset"]["queries_sha256"] == hashlib.sha256(
        Path("benchmarks/dataset_queries.json").read_bytes()
    ).hexdigest()
    raw_text = REPORT_JSON.read_text(encoding="utf-8")
    md_text = REPORT_MD.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{10,}", raw_text)
    assert not re.search(r"hf_[A-Za-z0-9]{10,}", md_text)
    assert not re.search(r"gsk_[A-Za-z0-9_-]{10,}", raw_text)
    assert not re.search(r"gsk_[A-Za-z0-9_-]{10,}", md_text)
    assert not re.search(r"AIza[A-Za-z0-9_-]{10,}", raw_text)
    assert not re.search(r"AIza[A-Za-z0-9_-]{10,}", md_text)
    for env_name in (
        "GROQ_API_KEY",
        "HF_API_KEY",
        "HF_TOKEN",
        "GEMINI_API_KEY",
    ):
        secret = os.getenv(env_name)
        if secret:
            assert secret not in raw_text
            assert secret not in md_text
    assert "OLLAMA_MODEL" not in raw_text


def test_sha256sums_cover_iter3_and_preserve_frozen_iter1_iter2():
    entries = {}
    for line in SHA256SUMS.read_text(encoding="utf-8").splitlines():
        digest, rel_path = line.split("  ", 1)
        entries[rel_path] = digest
    assert entries[
        "reports/jisa_v2/iter1_presidio_comparison.md"
    ] == "c350e230b177b386d9af6d71a2993598b7bf6cfbab7ec5af6495b3f607c1bbbb"
    assert entries[
        "reports/jisa_v2/iter1_presidio_comparison.json"
    ] == "4dad04e89a1394644aa40d2578f0d07b736b20d508d761b328e5da2b24d9b966"
    for rel_path in (
        "reports/jisa_v2/iter2_ood_dataset_manifest.json",
        "reports/jisa_v2/iter2_ood_comparison.json",
        "reports/jisa_v2/iter2_ood_comparison.md",
        "reports/jisa_v2/iter3_llm_generation.json",
        "reports/jisa_v2/iter3_llm_generation.md",
    ):
        assert (
            entries[rel_path]
            == hashlib.sha256(Path(rel_path).read_bytes()).hexdigest()
        )


def test_iter3_llm_provider_is_gemini_and_checkpoint_is_isolated():
    data = _load_json(REPORT_JSON)
    assert data["provider"]["base_url"] == (
        "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    assert data["run_limits"]["checkpoint_path"] == (
        ".cache/jisa_v2/iter3_gemini_checkpoint.jsonl"
    )


def test_iter3_markdown_contains_required_tables_provenance_and_scope():
    text = REPORT_MD.read_text(encoding="utf-8")
    data = _load_json(REPORT_JSON)
    assert "JISA v2 Iteration 3" in text
    assert "300-Query End-to-End LLM Generation & Leakage Evaluation" in text
    assert "document-side" in text
    assert "Queries are never masked" in text
    assert "not evidence of end-to-end privacy" in text
    assert "Table 1. End-to-end generation, leakage, exposure, utility, and latency" in text
    assert "Table 2. Detailed generation and latency breakdown" in text
    assert "Table 3. Per-query-type breakdown (all modes)" in text
    for label in ("Raw", "Post-retrieval", "Pre-embedding"):
        assert label in text
    assert "Valid responses" in text
    assert "PHI-in-Answer Leakage" in text
    assert "Provider Context" in text
    assert "Answer Utility" in text
    assert "Mean end-to-end latency" in text
    assert f"temperature = {data['provider']['temperature']}" in text
    assert f"max_tokens = {data['provider']['max_tokens']}" in text
    expected_model = (
        data["provider"]["model"] or data["provider"]["requested_model"]
    )
    assert expected_model in text
    assert data["dataset"]["sample"]["sample_sha256"] in text
    assert "X / 300" in text
    if data["status"] == "skipped_provider_unavailable":
        assert "Provider unavailable" in text
        assert "no answers were generated" in text
        assert "Local Ollama fallback was not used" in text
        assert "no answers were mocked" in text
        assert "0 / 300" in text
        provider_check = data["provider"]["endpoint_checks"][
            data["provider"]["configured_provider"]
        ]
        for model, check in provider_check["model_checks"].items():
            assert model in text
            assert f"status={check['status']}" in text
    if data["status"] == "paused_daily_quota":
        assert "Daily quota pause" in text
        assert "--resume" in text
        assert data["run_limits"]["resume_command"] in text
