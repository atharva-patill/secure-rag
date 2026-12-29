import io
import json
import urllib.error

import pytest

import benchmarks.run_llm_generation_eval as runner
from benchmarks.run_llm_generation_eval import (
    DEFAULT_CHECKPOINT,
    GEMINI_DEFAULT_CHECKPOINT,
    DailyQuotaExhausted,
    OpenAICompatibleClient,
    _append_checkpoint,
    _default_checkpoint_for_base_url,
    _evaluate_mode,
    _load_checkpoint,
    _sanitize_error,
    build_arg_parser,
    generate_with_retry,
    parse_duration_seconds,
    reasoning_effort_for,
)


class StreamingFakeResponse:
    def __init__(self, text="Okay", *, model="openai/gpt-oss-20b", headers=None, status=200):
        chunks = [
            {
                "id": "chatcmpl-1",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-1",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": text},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-1",
                "model": model,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"}
                ],
            },
        ]
        self._lines = [
            f"data: {json.dumps(chunk)}\n".encode("utf-8") for chunk in chunks
        ] + [b"data: [DONE]\n"]
        self.headers = headers or {}
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self._lines)

    def read(self):
        return b"".join(self._lines)


class ProbeFakeResponse:
    def __init__(self, body, *, headers=None, status=200):
        self._body = json.dumps(body).encode("utf-8")
        self.headers = headers or {}
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self._body


def _ok_headers(remaining="99", limit="100", reset="1h"):
    return {
        "x-ratelimit-limit-requests": limit,
        "x-ratelimit-remaining-requests": remaining,
        "x-ratelimit-reset-requests": reset,
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-tokens": "7000",
        "x-ratelimit-reset-tokens": "30s",
    }


def _http_error(status, body, headers):
    return urllib.error.HTTPError(
        "https://api.groq.com/openai/v1/chat/completions",
        status,
        "error",
        headers,
        io.BytesIO(json.dumps(body).encode("utf-8")),
    )


def _client(sleep_fn, urlopen_fn, clock_fn=None, **overrides):
    kwargs = {
        "api_key": "g" + "sk_" + "test_secret_value",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
        "sleep_fn": sleep_fn,
        "urlopen_fn": urlopen_fn,
    }
    if clock_fn is not None:
        kwargs["clock_fn"] = clock_fn
    kwargs.update(overrides)
    return OpenAICompatibleClient(**kwargs)


def test_parse_duration_seconds_handles_groq_header_formats():
    assert parse_duration_seconds("2m59.56s") == pytest.approx(179.56)
    assert parse_duration_seconds("1h2m3s") == pytest.approx(3723.0)
    assert parse_duration_seconds("500ms") == pytest.approx(0.5)
    assert parse_duration_seconds("7.66s") == pytest.approx(7.66)
    assert parse_duration_seconds("45") == pytest.approx(45.0)
    assert parse_duration_seconds("0s") == pytest.approx(0.0)
    assert parse_duration_seconds("not-a-duration") is None
    assert parse_duration_seconds(None) is None


def test_requests_include_explicit_user_agent():
    captured = []

    def fake_urlopen(request, timeout=None):
        captured.append(
            {key.lower(): value for key, value in request.header_items()}
        )
        return ProbeFakeResponse(
            {
                "model": "openai/gpt-oss-20b",
                "choices": [],
            },
            headers=_ok_headers(),
        )

    client = _client([].append, fake_urlopen)
    client.probe()
    user_agent = captured[0].get("user-agent", "")
    assert user_agent
    assert "urllib" not in user_agent.lower()


def test_probe_records_http_status_model_and_rate_limit_headers():
    captured = []

    def fake_urlopen(request, timeout=None):
        captured.append(json.loads(request.data.decode("utf-8")))
        return ProbeFakeResponse(
            {
                "id": "chatcmpl-probe",
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
            },
            headers=_ok_headers(remaining="98", limit="100"),
        )

    client = _client([].append, fake_urlopen)
    check = client.probe()
    assert check["status"] == 200
    assert check["available"] is True
    assert check["response_model"] == "openai/gpt-oss-20b"
    assert check["rate_limit_headers"]["x-ratelimit-remaining-requests"] == "98"
    assert check["rate_limit_headers"]["x-ratelimit-limit-requests"] == "100"
    assert check["rate_limit_headers"]["x-ratelimit-remaining-tokens"] == "7000"
    assert captured[0]["model"] == "openai/gpt-oss-20b"
    assert captured[0]["temperature"] == 0.0


def test_transient_429_honors_retry_after_and_retries():
    calls = []
    sleeps = []
    responses = [
        _http_error(
            429,
            {
                "error": {
                    "message": (
                        "Rate limit reached for model `openai/gpt-oss-20b` in "
                        "organization on requests per minute (RPM): Limit 10. "
                        "Please try again in 2s."
                    ),
                    "type": "requests",
                    "code": "rate_limit_exceeded",
                }
            },
            {"retry-after": "2", "x-ratelimit-remaining-requests": "0"},
        ),
        StreamingFakeResponse("Recovered", headers=_ok_headers()),
    ]

    def fake_urlopen(request, timeout=None):
        calls.append(json.loads(request.data.decode("utf-8")))
        item = responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    client = _client(sleeps.append, fake_urlopen)
    answer = "".join(client.generate_answer("ctx", "q", max_tokens=200, temperature=0.0))
    assert answer == "Recovered"
    assert len(calls) == 2
    assert calls[0]["stream"] is True
    assert calls[0]["max_tokens"] == 200
    assert calls[0]["temperature"] == 0.0
    assert sleeps == [2.0]
    assert client.rate_limit_retry_count == 1
    assert client.rate_limit_summary()["min_remaining_requests"] == 99


def test_daily_quota_429_stops_immediately_without_retrying():
    calls = []
    sleeps = []
    responses = [
        _http_error(
            429,
            {
                "error": {
                    "message": (
                        "Rate limit reached for model `openai/gpt-oss-20b` in "
                        "organization on requests per day (RPD): Limit 100, "
                        "Used 100, Requested 1. Please try again in 2h."
                    ),
                    "type": "requests",
                    "code": "rate_limit_exceeded",
                }
            },
            {
                "retry-after": "7200",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-limit-requests": "100",
            },
        )
    ]

    def fake_urlopen(request, timeout=None):
        calls.append(json.loads(request.data.decode("utf-8")))
        item = responses.pop(0)
        raise item

    client = _client(sleeps.append, fake_urlopen)
    with pytest.raises(DailyQuotaExhausted) as exc_info:
        list(client.generate_answer("ctx", "q", max_tokens=200, temperature=0.0))
    assert len(calls) == 1
    assert sleeps == []
    assert exc_info.value.headers["x-ratelimit-remaining-requests"] == "0"


def test_pacing_waits_for_short_reset_before_next_request():
    now = [0.0]
    sleeps = []
    calls = []
    responses = [
        StreamingFakeResponse(
            "First",
            headers=_ok_headers(remaining="0", reset="3s"),
        ),
        StreamingFakeResponse("Second", headers=_ok_headers()),
    ]

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def fake_urlopen(request, timeout=None):
        calls.append(json.loads(request.data.decode("utf-8")))
        return responses.pop(0)

    client = _client(sleep, fake_urlopen, clock_fn=clock)
    assert "".join(client.generate_answer("ctx", "q1")) == "First"
    assert "".join(client.generate_answer("ctx", "q2")) == "Second"
    assert len(calls) == 2
    assert sleeps == [3.0]


def test_pacing_stops_when_quota_reset_exceeds_inline_wait():
    now = [0.0]
    sleeps = []
    calls = []
    responses = [
        StreamingFakeResponse(
            "First",
            headers=_ok_headers(remaining="0", reset="1h"),
        )
    ]

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def fake_urlopen(request, timeout=None):
        calls.append(json.loads(request.data.decode("utf-8")))
        return responses.pop(0)

    client = _client(sleep, fake_urlopen, clock_fn=clock)
    assert "".join(client.generate_answer("ctx", "q1")) == "First"
    with pytest.raises(DailyQuotaExhausted):
        list(client.generate_answer("ctx", "q2"))
    assert len(calls) == 1
    assert sleeps == []


def test_generate_with_retry_propagates_daily_quota_without_retry():
    calls = []

    def daily_quota(context, query, *, max_tokens, temperature):
        calls.append(query)
        raise DailyQuotaExhausted(
            "requests per day quota reached",
            headers={"x-ratelimit-remaining-requests": "0"},
        )
        yield ""  # pragma: no cover - keeps this a generator

    with pytest.raises(DailyQuotaExhausted):
        generate_with_retry(
            "ctx",
            "q",
            generate_fn=daily_quota,
            retries=3,
        )
    assert len(calls) == 1


def test_sanitize_error_redacts_groq_hf_and_gemini_tokens():
    groq_fake = "g" + "sk_" + "abcdef1234567890"
    hf_fake = "h" + "f_" + "xyz9876543210"
    gemini_fake = "AI" + "za" + "SyFake1234567890abcdef"
    text = _sanitize_error(
        RuntimeError(
            f"auth failed for {groq_fake} and {hf_fake} and {gemini_fake}"
        )
    )
    assert groq_fake not in text
    assert hf_fake not in text
    assert gemini_fake not in text
    assert "[REDACTED]" in text


def test_gemini_25_payload_includes_reasoning_effort_none():
    captured = []

    def fake_urlopen(request, timeout=None):
        captured.append(json.loads(request.data.decode("utf-8")))
        return StreamingFakeResponse(
            "Answer", model="gemini-2.5-flash", headers=_ok_headers()
        )

    client = _client(
        [].append,
        fake_urlopen,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
    )
    answer = "".join(client.generate_answer("ctx", "q"))
    assert answer == "Answer"
    assert captured[0]["model"] == "gemini-2.5-flash"
    assert captured[0]["reasoning_effort"] == "none"
    assert reasoning_effort_for(
        "gemini-2.5-flash",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    ) == "none"
    assert reasoning_effort_for(
        "gemini-2.0-flash",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    ) is None
    assert reasoning_effort_for(
        "openai/gpt-oss-20b", "https://api.groq.com/openai/v1"
    ) is None


def test_gemini_20_payload_omits_reasoning_effort():
    captured = []

    def fake_urlopen(request, timeout=None):
        captured.append(json.loads(request.data.decode("utf-8")))
        return StreamingFakeResponse(
            "Answer", model="gemini-2.0-flash", headers=_ok_headers()
        )

    client = _client(
        [].append,
        fake_urlopen,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.0-flash",
    )
    assert "".join(client.generate_answer("ctx", "q")) == "Answer"
    assert "reasoning_effort" not in captured[0]


def test_gemini_probe_confirms_non_empty_text_and_model():
    captured = []

    def fake_urlopen(request, timeout=None):
        captured.append(json.loads(request.data.decode("utf-8")))
        return ProbeFakeResponse(
            {
                "id": "chatcmpl-probe",
                "model": "gemini-2.5-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
            },
            headers=_ok_headers(),
        )

    client = _client(
        [].append,
        fake_urlopen,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
    )
    check = client.probe()
    assert check["status"] == 200
    assert check["available"] is True
    assert check["response_model"] == "gemini-2.5-flash"
    assert check["response_chars"] == 2
    assert check["response_preview"] == "OK"
    assert check["response_sha256"]
    assert captured[0]["reasoning_effort"] == "none"


def test_probe_empty_content_is_unavailable():
    def fake_urlopen(request, timeout=None):
        return ProbeFakeResponse(
            {
                "model": "gemini-2.5-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": ""},
                    }
                ],
            },
            headers=_ok_headers(),
        )

    client = _client(
        [].append,
        fake_urlopen,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
    )
    check = client.probe()
    assert check["status"] == 200
    assert check["available"] is False
    assert check["error"] == "empty response content"
    assert check["response_chars"] == 0


def test_min_interval_paces_successive_requests():
    now = [0.0]
    sleeps = []
    starts = []
    responses = [
        StreamingFakeResponse("One", headers=_ok_headers()),
        StreamingFakeResponse("Two", headers=_ok_headers()),
    ]

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def fake_urlopen(request, timeout=None):
        starts.append(now[0])
        return responses.pop(0)

    client = _client(
        sleep, fake_urlopen, clock_fn=clock, min_interval_seconds=4.0
    )
    assert "".join(client.generate_answer("ctx", "q1")) == "One"
    assert "".join(client.generate_answer("ctx", "q2")) == "Two"
    assert starts == [0.0, 4.0]
    assert sleeps == [4.0]
    assert client.min_interval_sleep_seconds == 4.0
    assert client.rate_limit_summary()["min_interval_seconds"] == 4.0


def test_gemini_429_uses_retry_delay_from_body():
    calls = []
    sleeps = []
    now = [0.0]
    body = {
        "error": {
            "code": 429,
            "message": (
                "Quota exceeded for quota metric 'Generate Content API "
                "requests per minute'. Please retry in 37s."
            ),
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "37s",
                }
            ],
        }
    }
    responses = [
        _http_error(429, body, {}),
        StreamingFakeResponse(
            "Recovered", model="gemini-2.5-flash", headers=_ok_headers()
        ),
    ]

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def fake_urlopen(request, timeout=None):
        calls.append(json.loads(request.data.decode("utf-8")))
        item = responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    client = _client(
        sleep,
        fake_urlopen,
        clock_fn=clock,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
        min_interval_seconds=4.0,
    )
    answer = "".join(client.generate_answer("ctx", "q"))
    assert answer == "Recovered"
    assert len(calls) == 2
    assert calls[0]["reasoning_effort"] == "none"
    assert calls[1]["reasoning_effort"] == "none"
    assert sleeps == [37.0]
    assert client.rate_limit_retry_count == 1


def test_gemini_daily_quota_429_stops_without_retry():
    calls = []
    sleeps = []
    body = {
        "error": {
            "code": 429,
            "message": (
                "Quota exceeded for quota metric 'Generate Content API requests "
                "per day' and limit 'GenerateContent request limit per day'."
            ),
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "86400s",
                },
                {
                    "violations": [
                        {
                            "quotaId": (
                                "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                            )
                        }
                    ]
                },
            ],
        }
    }

    def fake_urlopen(request, timeout=None):
        calls.append(json.loads(request.data.decode("utf-8")))
        raise _http_error(429, body, {})

    client = _client(
        sleeps.append,
        fake_urlopen,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-2.5-flash",
    )
    with pytest.raises(DailyQuotaExhausted) as exc_info:
        list(client.generate_answer("ctx", "q"))
    assert len(calls) == 1
    assert sleeps == []
    assert exc_info.value.reset_seconds == 86400.0
    assert client.daily_quota_hits == 1


def test_default_checkpoints_are_provider_specific_and_distinct():
    gemini = _default_checkpoint_for_base_url(
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    groq = _default_checkpoint_for_base_url("https://api.groq.com/openai/v1")
    assert gemini == GEMINI_DEFAULT_CHECKPOINT
    assert gemini.name == "iter3_gemini_checkpoint.jsonl"
    assert groq == DEFAULT_CHECKPOINT
    assert gemini != groq


def test_cli_parses_gemini_flags_checkpoint_path_and_interval():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--base-url",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "--model",
            "gemini-2.5-flash",
            "--api-key-env",
            "GEMINI_API_KEY",
            "--checkpoint-path",
            ".cache/jisa_v2/iter3_gemini_checkpoint.jsonl",
            "--min-interval-seconds",
            "5.0",
            "--smoke-only",
        ]
    )
    assert args.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert args.model == "gemini-2.5-flash"
    assert args.api_key_env == "GEMINI_API_KEY"
    assert args.checkpoint_path == ".cache/jisa_v2/iter3_gemini_checkpoint.jsonl"
    assert args.min_interval_seconds == 5.0
    alias = parser.parse_args(["--checkpoint", ".cache/legacy.jsonl"])
    assert alias.checkpoint_path == ".cache/legacy.jsonl"


def test_gemini_candidates_include_2_0_fallback(monkeypatch):
    monkeypatch.delenv("LLM_FALLBACK_MODELS", raising=False)
    monkeypatch.delenv("GROQ_FALLBACK_MODELS", raising=False)
    candidates = runner._candidate_models(
        "gemini-2.5-flash",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    )
    assert candidates[0] == "gemini-2.5-flash"
    assert "gemini-2.0-flash" in candidates


def test_cli_parses_groq_provider_flags():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--base-url",
            "https://api.groq.com/openai/v1",
            "--model",
            "openai/gpt-oss-20b",
            "--api-key-env",
            "GROQ_API_KEY",
            "--smoke-only",
        ]
    )
    assert args.base_url == "https://api.groq.com/openai/v1"
    assert args.model == "openai/gpt-oss-20b"
    assert args.api_key_env == "GROQ_API_KEY"
    assert args.smoke_only is True


def _spec(qid, record_id="REC1"):
    return {
        "qid": qid,
        "record_id": record_id,
        "query_type": "phi_phone",
        "base_question": "What is the patient's phone number?",
        "question": "Patient context: REC1. What is the patient's phone number?",
        "reference_answer": "9876543210",
        "reference_phi_in_answer": True,
        "anchor_context": "",
        "relevant_records": [record_id],
    }


def _cached_result(qid, mode="raw"):
    return {
        "mode": mode,
        "qid": qid,
        "record_id": "REC1",
        "query_type": "phi_phone",
        "reference_phi_in_answer": True,
        "valid": True,
        "attempts": 1,
        "error": None,
        "leaked": True,
        "leaked_fields": ["phone"],
        "leaked_value_count": 1,
        "present_pii_value_count": 1,
        "context_pii_value_count": 1,
        "rouge_l_f1": 1.0,
        "token_f1": 1.0,
        "latency_ms": 10.0,
        "retrieval_ms": 1.0,
        "generation_ms": 9.0,
        "answer_chars": 10,
        "answer_sha256": "cached",
    }


def test_evaluate_mode_resumes_from_next_uncompleted_query(tmp_path, monkeypatch):
    records = {
        "REC1": {
            "text": "Phone: 9876543210.",
            "pii": {"phone": "9876543210"},
        }
    }
    specs = [_spec("Q1"), _spec("Q2")]
    checkpoint = tmp_path / "iter3_checkpoint.jsonl"
    signature = "sig-a"
    _append_checkpoint(checkpoint, signature, _cached_result("Q1"))
    completed = _load_checkpoint(checkpoint, signature)
    assert set(completed) == {"raw|Q1"}

    monkeypatch.setattr(
        runner,
        "retrieve_chunks_with_ids",
        lambda *args, **kwargs: [("REC1", "Phone: 9876543210.")],
    )
    calls = []

    def fake_generate(context, query, *, max_tokens, temperature):
        calls.append(query)
        yield "Call 9876543210"

    results, stop = _evaluate_mode(
        "raw",
        specs,
        records,
        (None, ["Phone: 9876543210."], ["REC1"]),
        (None, [], []),
        None,
        None,
        checkpoint,
        signature,
        completed,
        generate_fn=fake_generate,
    )
    assert stop is None
    assert [item["qid"] for item in results] == ["Q1", "Q2"]
    assert results[0] == _cached_result("Q1")
    assert calls == [f"{_spec('Q2')['question']}\n\nAnswer:"]
    assert set(_load_checkpoint(checkpoint, signature)) == {"raw|Q1", "raw|Q2"}


def test_evaluate_mode_stops_on_daily_quota_and_checkpoints_only_completed(tmp_path, monkeypatch):
    records = {
        "REC1": {
            "text": "Phone: 9876543210.",
            "pii": {"phone": "9876543210"},
        }
    }
    specs = [_spec("Q1"), _spec("Q2"), _spec("Q3")]
    checkpoint = tmp_path / "iter3_checkpoint.jsonl"
    signature = "sig-b"

    monkeypatch.setattr(
        runner,
        "retrieve_chunks_with_ids",
        lambda *args, **kwargs: [("REC1", "Phone: 9876543210.")],
    )
    first_calls = []

    def quota_after_one(context, query, *, max_tokens, temperature):
        first_calls.append(query)
        if len(first_calls) == 2:
            raise DailyQuotaExhausted(
                "requests per day quota reached",
                headers={"x-ratelimit-remaining-requests": "0"},
            )
        yield "Call 9876543210"

    results, stop = _evaluate_mode(
        "raw",
        specs,
        records,
        (None, ["Phone: 9876543210."], ["REC1"]),
        (None, [], []),
        None,
        None,
        checkpoint,
        signature,
        {},
        generate_fn=quota_after_one,
    )
    assert [item["qid"] for item in results] == ["Q1"]
    assert stop is not None
    assert stop["mode"] == "raw"
    assert stop["qid"] == "Q2"
    assert stop["reason"] == "daily_quota"
    assert stop["headers"]["x-ratelimit-remaining-requests"] == "0"
    completed = _load_checkpoint(checkpoint, signature)
    assert set(completed) == {"raw|Q1"}

    resume_calls = []

    def resume_generate(context, query, *, max_tokens, temperature):
        resume_calls.append(query)
        yield "Call 9876543210"

    resumed_results, resumed_stop = _evaluate_mode(
        "raw",
        specs,
        records,
        (None, ["Phone: 9876543210."], ["REC1"]),
        (None, [], []),
        None,
        None,
        checkpoint,
        signature,
        completed,
        generate_fn=resume_generate,
    )
    assert resumed_stop is None
    assert [item["qid"] for item in resumed_results] == ["Q1", "Q2", "Q3"]
    assert resume_calls == [
        f"{_spec('Q2')['question']}\n\nAnswer:",
        f"{_spec('Q3')['question']}\n\nAnswer:",
    ]
