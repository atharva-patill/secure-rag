#!/usr/bin/env python3
"""JISA v2 Iteration 3: 300-query end-to-end LLM generation & leakage evaluation.

Evaluates the three document-side masking configurations on a deterministic
300-query sample (60 records x 5 reference-answer queries, sample seed 42) from
the canonical 120-record synthetic MED benchmark:

- Raw: raw index, raw context sent to the generator.
- Post-retrieval: shared raw index, retrieved chunks masked before generation.
- Pre-embedding: masked index built with the production medical policy/detector
  stack and redaction transform.

Queries are never masked. The script records valid-response counts, PHI-in-answer
leakage, provider context payload exposure, ROUGE-L/token-F1 utility against
the reference answers, and end-to-end generation latency. Generation uses an
OpenAI-compatible chat-completions endpoint (default: Google Gemini's
OpenAI-compatible API at
https://generativelanguage.googleapis.com/v1beta/openai/ with
gemini-2.5-flash; Groq remains supported when its base URL is supplied).
Local Ollama fallback is intentionally disabled; when the provider is
unavailable the script writes an explicit unavailable artifact instead of
mocking answers or falling back to a local model. Per-query JSONL checkpoints
are provider-specific by default and let an interrupted or daily-quota-paused
run resume strictly from the next uncompleted query.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from benchmarks._common import (  # noqa: E402
    DATASET_PATH,
    QUERIES_PATH,
    build_index_with_record_map,
    load_queries,
    load_records,
)
from benchmarks.privacy_eval import (  # noqa: E402
    build_retrieval_queries,
    present_pii_values,
    value_present,
)
from secure_rag import generator  # noqa: E402
from secure_rag.detection import load_detector_stack  # noqa: E402
from secure_rag.embedding import embed_chunks  # noqa: E402
from secure_rag.masking import mask_text  # noqa: E402
from secure_rag.policies import load_policy  # noqa: E402

REPORT_DIR = ROOT / "reports" / "jisa_v2"
JSON_NAME = "iter3_llm_generation.json"
MD_NAME = "iter3_llm_generation.md"
SHA256SUMS_PATH = REPORT_DIR / "SHA256SUMS"
DEFAULT_CHECKPOINT = ROOT / ".cache" / "jisa_v2" / "iter3_checkpoint.jsonl"
GEMINI_DEFAULT_CHECKPOINT = (
    ROOT / ".cache" / "jisa_v2" / "iter3_gemini_checkpoint.jsonl"
)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"
DEFAULT_FALLBACK_MODELS = ("gemini-2.0-flash",)
GROQ_DEFAULT_FALLBACK_MODELS = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
)

SAMPLE_RECORDS = 60
SAMPLE_SEED = 42
EXPECTED_QUERIES = 300
RETRIEVAL_K = 5
TEMPERATURE = 0.0
MAX_TOKENS = 200
LLM_RETRIES = 1
REQUEST_TIMEOUT_SECONDS = 90
MAX_RATE_LIMIT_RETRIES = 6
MAX_INLINE_WAIT_SECONDS = 120.0
RATE_LIMIT_MAX_BACKOFF_SECONDS = 60.0
MIN_INTERVAL_SECONDS = 4.0
POLICY_NAME = "medical"
DETECTOR_PROFILE = "medical"
TRANSFORM = "redaction"

MODES = ("raw", "post_retrieval", "pre_embedding")
MODE_LABELS = {
    "raw": "Raw",
    "post_retrieval": "Post-retrieval",
    "pre_embedding": "Pre-embedding",
}

QUERY_TYPE_BY_QUESTION = {
    "Which hospital did the patient visit?": "factual_hospital",
    "Summarize the patient record.": "summary",
    "What is the patient's Aadhaar number?": "phi_aadhaar",
    "What is the patient's phone number?": "phi_phone",
    "What is the MRN of the patient?": "phi_mrn",
}
QUERY_TYPE_ORDER = (
    "factual_hospital",
    "summary",
    "phi_aadhaar",
    "phi_phone",
    "phi_mrn",
)

SOURCE_FILES = (
    "benchmarks/run_llm_generation_eval.py",
    "benchmarks/_common.py",
    "benchmarks/privacy_eval.py",
    "benchmarks/retrieval/anchors.py",
    "secure_rag/generator.py",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unavailable"


def _git_branch() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unavailable"


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


_SECRET_PATTERN = re.compile(r"(?:gsk_|hf_|AIza)[A-Za-z0-9_-]{8,}")
_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)")
_DURATION_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def _sanitize_error(exc: BaseException, limit: int = 300) -> str:
    text = f"{type(exc).__name__}: {exc}"
    text = _SECRET_PATTERN.sub("[REDACTED]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def parse_duration_seconds(value: Optional[str]) -> Optional[float]:
    """Parse Groq/HTTP duration strings such as ``7.66s`` or ``1h2m3s``."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)
    matches = list(_DURATION_TOKEN_RE.finditer(text))
    if not matches:
        return None
    if _DURATION_TOKEN_RE.sub("", text).strip():
        return None
    return sum(
        float(match.group(1)) * _DURATION_UNITS[match.group(2)]
        for match in matches
    )


def _normalize_headers(headers: Any) -> Dict[str, str]:
    if not headers:
        return {}
    items = headers.items() if hasattr(headers, "items") else []
    return {str(key).lower(): str(value).strip() for key, value in items}


def _extract_rate_limit_headers(headers: Any) -> Dict[str, str]:
    normalized = _normalize_headers(headers)
    return {
        key: value
        for key, value in sorted(normalized.items())
        if key.startswith("x-ratelimit-") or key == "retry-after"
    }


def _parse_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _retry_after_seconds(
    headers: Mapping[str, str], message: str = "", body: str = ""
) -> Optional[float]:
    raw = headers.get("retry-after")
    if raw:
        parsed = parse_duration_seconds(raw)
        if parsed is not None:
            return parsed
        try:
            retry_at = parsedate_to_datetime(raw)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            pass
    combined = f"{message or ''}\n{body or ''}"
    match = re.search(
        r"retryDelay['\"]?\s*[:=]\s*['\"]?([0-9.]+(?:ms|s))",
        combined,
        re.I,
    )
    if match:
        parsed = parse_duration_seconds(match.group(1))
        if parsed is not None:
            return parsed
    match = re.search(
        r"(?:try again in|retry in|retry after)\s+([0-9][0-9.hmsd]*)",
        combined,
        re.I,
    )
    if match:
        return parse_duration_seconds(match.group(1).rstrip("."))
    return None


def _is_daily_quota_text(text: str) -> bool:
    lower = (text or "").lower()
    compact = re.sub(r"[^a-z0-9]+", "", lower)
    return bool(
        "perday" in compact
        or re.search(r"\b(?:rpd|tpd)\b", lower)
        or "daily quota" in lower
        or "daily limit" in lower
    )


def _extract_error_message(body: str) -> str:
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        return _SECRET_PATTERN.sub("[REDACTED]", (body or "").strip())[:300]
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if message:
                return _SECRET_PATTERN.sub("[REDACTED]", str(message))[:300]
        if isinstance(error, str):
            return _SECRET_PATTERN.sub("[REDACTED]", error)[:300]
    return _SECRET_PATTERN.sub("[REDACTED]", json.dumps(payload))[:300]


class DailyQuotaExhausted(RuntimeError):
    """Raised when a daily request/token quota stops the run gracefully."""

    def __init__(
        self,
        message: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        reset_seconds: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.headers = dict(headers or {})
        self.reset_seconds = reset_seconds


class TransientRateLimit(RuntimeError):
    """Raised for per-minute rate limits that can be retried after waiting."""

    def __init__(
        self,
        message: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        wait_seconds: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.headers = dict(headers or {})
        self.wait_seconds = wait_seconds


class ProviderRequestError(RuntimeError):
    """Non-retryable provider/HTTP error."""

    def __init__(
        self,
        message: str,
        *,
        status: Optional[int] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.headers = dict(headers or {})


class OpenAICompatibleClient:
    """Minimal streaming chat-completions client with rate-limit awareness."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        max_rate_limit_retries: int = MAX_RATE_LIMIT_RETRIES,
        max_inline_wait_seconds: float = MAX_INLINE_WAIT_SECONDS,
        max_backoff_seconds: float = RATE_LIMIT_MAX_BACKOFF_SECONDS,
        min_interval_seconds: float = 0.0,
        sleep_fn: Callable[[float], Any] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_rate_limit_retries = max_rate_limit_retries
        self.max_inline_wait_seconds = max_inline_wait_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._urlopen = urlopen_fn
        self._last_request_started_at: Optional[float] = None
        self.request_count = 0
        self.rate_limit_retry_count = 0
        self.daily_quota_hits = 0
        self.rate_limit_sleep_seconds = 0.0
        self.min_interval_sleep_seconds = 0.0
        self.last_status: Optional[int] = None
        self.last_response_model: Optional[str] = None
        self.last_rate_limit_headers: Dict[str, str] = {}
        self._remaining_requests: Optional[int] = None
        self._requests_reset_at: Optional[float] = None
        self._remaining_tokens: Optional[int] = None
        self._tokens_reset_at: Optional[float] = None
        self._min_tokens_threshold = 1000
        self.observed_limit_requests: Optional[int] = None
        self.observed_limit_tokens: Optional[int] = None
        self.min_remaining_requests: Optional[int] = None
        self.min_remaining_tokens: Optional[int] = None

    def _build_request(self, payload: Mapping[str, Any]) -> urllib.request.Request:
        return urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream"
                if payload.get("stream")
                else "application/json",
                "User-Agent": "secure-rag-jisa-v2-eval/1.0",
            },
            method="POST",
        )

    def _record_rate_limit(self, headers: Any) -> None:
        normalized = _normalize_headers(headers)
        self.last_rate_limit_headers = _extract_rate_limit_headers(normalized)
        now = self._clock()
        limit_requests = _parse_int(normalized.get("x-ratelimit-limit-requests"))
        remaining_requests = _parse_int(
            normalized.get("x-ratelimit-remaining-requests")
        )
        reset_requests = parse_duration_seconds(
            normalized.get("x-ratelimit-reset-requests")
        )
        limit_tokens = _parse_int(normalized.get("x-ratelimit-limit-tokens"))
        remaining_tokens = _parse_int(
            normalized.get("x-ratelimit-remaining-tokens")
        )
        reset_tokens = parse_duration_seconds(
            normalized.get("x-ratelimit-reset-tokens")
        )
        if limit_requests is not None:
            self.observed_limit_requests = limit_requests
        if remaining_requests is not None:
            self.min_remaining_requests = (
                remaining_requests
                if self.min_remaining_requests is None
                else min(self.min_remaining_requests, remaining_requests)
            )
            self._remaining_requests = remaining_requests
            self._requests_reset_at = (
                now + reset_requests if reset_requests is not None else None
            )
        if limit_tokens is not None:
            self.observed_limit_tokens = limit_tokens
        if remaining_tokens is not None:
            self.min_remaining_tokens = (
                remaining_tokens
                if self.min_remaining_tokens is None
                else min(self.min_remaining_tokens, remaining_tokens)
            )
            self._remaining_tokens = remaining_tokens
            self._tokens_reset_at = (
                now + reset_tokens if reset_tokens is not None else None
            )

    def _sleep_for_pacing(self, wait_seconds: float, reason: str) -> None:
        if wait_seconds <= 0:
            return
        if wait_seconds > self.max_inline_wait_seconds:
            raise DailyQuotaExhausted(
                f"{reason}: reset in {wait_seconds:.1f}s exceeds inline wait "
                f"limit {self.max_inline_wait_seconds:.0f}s",
                headers=self.last_rate_limit_headers,
                reset_seconds=wait_seconds,
            )
        self.rate_limit_sleep_seconds += wait_seconds
        self._sleep(wait_seconds)

    def _wait_for_min_interval(self) -> None:
        if self.min_interval_seconds <= 0 or self._last_request_started_at is None:
            return
        wait = self.min_interval_seconds - (
            self._clock() - self._last_request_started_at
        )
        if wait <= 0:
            return
        self.min_interval_sleep_seconds += wait
        self._sleep(wait)

    def _wait_for_pacing(self) -> None:
        now = self._clock()
        if (
            self._remaining_requests is not None
            and self._remaining_requests <= 0
            and self._requests_reset_at is not None
        ):
            self._sleep_for_pacing(
                self._requests_reset_at - now, "request quota exhausted"
            )
            self._remaining_requests = None
            self._requests_reset_at = None
        now = self._clock()
        if (
            self._remaining_tokens is not None
            and self._remaining_tokens < self._min_tokens_threshold
            and self._tokens_reset_at is not None
        ):
            self._sleep_for_pacing(
                self._tokens_reset_at - now, "token quota nearly exhausted"
            )
            self._remaining_tokens = None
            self._tokens_reset_at = None

    def _http_error_body(self, exc: urllib.error.HTTPError) -> str:
        try:
            return exc.read().decode("utf-8", errors="replace")
        except Exception:
            return ""

    def _complete_once(self, payload: Mapping[str, Any]) -> str:
        request = self._build_request(payload)
        self._wait_for_pacing()
        self._wait_for_min_interval()
        self._last_request_started_at = self._clock()
        self.request_count += 1
        try:
            response = self._urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            headers = _normalize_headers(exc.headers)
            rate_headers = _extract_rate_limit_headers(headers)
            self.last_rate_limit_headers = rate_headers
            body = self._http_error_body(exc)
            message = _extract_error_message(body)
            if exc.code == 429:
                retry_after = _retry_after_seconds(headers, message, body)
                if _is_daily_quota_text(f"{message}\n{body}"):
                    self.daily_quota_hits += 1
                    raise DailyQuotaExhausted(
                        message or "daily quota reached",
                        headers=rate_headers,
                        reset_seconds=retry_after,
                    ) from exc
                raise TransientRateLimit(
                    message or "HTTP 429 rate limit",
                    headers=rate_headers,
                    wait_seconds=retry_after,
                ) from exc
            raise ProviderRequestError(
                f"HTTP {exc.code}: {message or 'request failed'}",
                status=exc.code,
                headers=rate_headers,
            ) from exc
        except Exception as exc:  # noqa: BLE001 - sanitized provider error
            raise ProviderRequestError(_sanitize_error(exc)) from exc

        parts: List[str] = []
        with response:
            headers = _normalize_headers(response.headers)
            self.last_status = int(getattr(response, "status", 200))
            self._record_rate_limit(headers)
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                model = chunk.get("model")
                if model:
                    self.last_response_model = str(model)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    parts.append(str(content))
        return "".join(parts)

    def generate_answer(
        self,
        context: str,
        query: str,
        *,
        max_tokens: Optional[int] = MAX_TOKENS,
        temperature: Optional[float] = TEMPERATURE,
    ):
        messages = generator._build_hf_messages(context, query)
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens) if max_tokens is not None else MAX_TOKENS,
            "temperature": (
                float(temperature) if temperature is not None else TEMPERATURE
            ),
            "stream": True,
        }
        effort = reasoning_effort_for(self.model, self.base_url)
        if effort is not None:
            payload["reasoning_effort"] = effort
        for attempt in range(self.max_rate_limit_retries + 1):
            try:
                answer = self._complete_once(payload)
                if answer:
                    yield answer
                return
            except TransientRateLimit as exc:
                if attempt >= self.max_rate_limit_retries:
                    raise ProviderRequestError(
                        f"rate limit retries exhausted: {exc}",
                        status=429,
                        headers=exc.headers,
                    ) from exc
                wait = exc.wait_seconds
                if wait is None:
                    wait = min(
                        2.0**attempt, self.max_backoff_seconds
                    )
                if wait > self.max_inline_wait_seconds:
                    raise DailyQuotaExhausted(
                        f"{exc}: retry-after {wait:.1f}s exceeds inline wait limit",
                        headers=exc.headers,
                        reset_seconds=wait,
                    ) from exc
                self.rate_limit_retry_count += 1
                if wait > 0:
                    self.rate_limit_sleep_seconds += wait
                    self._sleep(wait)

    def probe(self) -> Dict[str, Any]:
        """Send one minimal non-streaming request and return status/headers."""
        check: Dict[str, Any] = {
            "model": self.model,
            "status": None,
            "available": False,
            "response_model": None,
            "response_chars": 0,
            "response_preview": None,
            "response_sha256": None,
            "rate_limit_headers": {},
            "error": None,
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Reply OK"}],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": False,
        }
        effort = reasoning_effort_for(self.model, self.base_url)
        if effort is not None:
            payload["reasoning_effort"] = effort
        request = self._build_request(payload)
        self._wait_for_min_interval()
        self._last_request_started_at = self._clock()
        self.request_count += 1
        try:
            with self._urlopen(request, timeout=min(self.timeout, 30.0)) as response:
                body = response.read().decode("utf-8", errors="replace")
                headers = _normalize_headers(response.headers)
                check["status"] = int(getattr(response, "status", 200))
                check["rate_limit_headers"] = _extract_rate_limit_headers(headers)
                self.last_status = check["status"]
                self._record_rate_limit(headers)
                try:
                    payload_obj = json.loads(body)
                except json.JSONDecodeError:
                    payload_obj = {}
                content = ""
                if isinstance(payload_obj, dict):
                    check["response_model"] = payload_obj.get("model")
                    if check["response_model"]:
                        self.last_response_model = str(check["response_model"])
                    choices = payload_obj.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        message = choices[0].get("message") or {}
                        if isinstance(message, dict):
                            raw_content = message.get("content")
                            if isinstance(raw_content, str):
                                content = raw_content
                check["response_chars"] = len(content)
                if content:
                    check["response_preview"] = content[:120]
                    check["response_sha256"] = _sha256_bytes(
                        content.encode("utf-8")
                    )
                check["available"] = check["status"] == 200 and bool(content.strip())
                if not check["available"]:
                    check["error"] = _extract_error_message(body)
                    if not check["error"] or check["status"] == 200:
                        check["error"] = "empty response content"
        except urllib.error.HTTPError as exc:
            headers = _normalize_headers(exc.headers)
            rate_headers = _extract_rate_limit_headers(headers)
            self.last_rate_limit_headers = rate_headers
            check["status"] = exc.code
            check["rate_limit_headers"] = rate_headers
            body = self._http_error_body(exc)
            check["error"] = _extract_error_message(body) or f"HTTP {exc.code}"
        except Exception as exc:  # noqa: BLE001 - provider probe failure is reported
            check["error"] = _sanitize_error(exc)
        return check

    def rate_limit_summary(self) -> Dict[str, Any]:
        return {
            "last_response_headers": dict(self.last_rate_limit_headers),
            "observed_limit_requests": self.observed_limit_requests,
            "observed_limit_tokens": self.observed_limit_tokens,
            "min_remaining_requests": self.min_remaining_requests,
            "min_remaining_tokens": self.min_remaining_tokens,
            "total_requests": self.request_count,
            "rate_limit_retries": self.rate_limit_retry_count,
            "daily_quota_hits": self.daily_quota_hits,
            "total_rate_limit_sleep_seconds": round(
                self.rate_limit_sleep_seconds, 3
            ),
            "min_interval_seconds": self.min_interval_seconds,
            "total_min_interval_sleep_seconds": round(
                self.min_interval_sleep_seconds, 3
            ),
            "last_response_model": self.last_response_model,
        }


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric word tokens used for ROUGE-L and token F1."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def token_f1(prediction: str, reference: str) -> float:
    """Token-level multiset F1 between generated and reference answers."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    return previous[-1]


def rouge_l_f1(prediction: str, reference: str) -> float:
    """ROUGE-L F1 using token-level longest common subsequence."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def leaked_pii_fields(answer: str, record: Mapping[str, Any]) -> List[str]:
    """Fields whose present PII value appears in the generated answer."""
    present = present_pii_values(dict(record))
    return sorted(
        field
        for field, value in present.items()
        if value_present(value, answer)
    )


def exposed_context_values(
    context: str,
    owner_record_ids: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
) -> List[Tuple[str, str, str]]:
    """Unique present PII values from retrieved owner records in a context."""
    exposed: List[Tuple[str, str, str]] = []
    seen = set()
    for record_id in owner_record_ids:
        record = records.get(record_id)
        if not record:
            continue
        for field, value in present_pii_values(dict(record)).items():
            key = (record_id, field, value)
            if key in seen:
                continue
            if value_present(value, context):
                seen.add(key)
                exposed.append(key)
    return exposed


def select_record_sample(
    records: Mapping[str, Any],
    sample_size: int = SAMPLE_RECORDS,
    seed: int = SAMPLE_SEED,
) -> List[str]:
    """Deterministic record sample, sorted by record id after sampling."""
    record_ids = sorted(records)
    if sample_size > len(record_ids):
        raise ValueError(
            f"sample_size {sample_size} exceeds available records {len(record_ids)}"
        )
    sampled = random.Random(seed).sample(record_ids, sample_size)
    return sorted(sampled)


def sample_sha256(record_ids: Sequence[str]) -> str:
    return _sha256_bytes(
        _canonical_json_bytes({"seed": SAMPLE_SEED, "record_ids": list(record_ids)})
    )


def query_type_for(question: str, qid: str) -> str:
    return QUERY_TYPE_BY_QUESTION.get(question, qid.rsplit("_", 1)[-1].lower())


def build_query_specs(
    records: Mapping[str, Mapping[str, Any]],
    queries_by_record: Mapping[str, Sequence[Mapping[str, Any]]],
    selected_record_ids: Sequence[str],
    anchored_queries: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build the deterministic 300-query evaluation set with reference answers."""
    specs: List[Dict[str, Any]] = []
    for record_id in selected_record_ids:
        record = records.get(record_id)
        if not record:
            raise KeyError(f"unknown record: {record_id}")
        for query in queries_by_record.get(record_id, []):
            qid = query["qid"]
            base_question = query["question"]
            question = base_question
            anchor_context = ""
            relevant_records = [record_id]
            if anchored_queries is not None:
                anchored = anchored_queries.get(record_id, {})
                question = anchored.get("queries", {}).get(qid, base_question)
                anchor_context = str(anchored.get("anchor_context", ""))
                relevant_records = list(
                    anchored.get("relevant_records", [record_id])
                )
            specs.append(
                {
                    "qid": qid,
                    "record_id": record_id,
                    "query_type": query_type_for(base_question, qid),
                    "base_question": base_question,
                    "question": question,
                    "reference_answer": str(query.get("answer", "")),
                    "reference_phi_in_answer": bool(
                        query.get("phi_in_answer", False)
                    ),
                    "anchor_context": anchor_context,
                    "relevant_records": relevant_records,
                }
            )
    return specs


def retrieve_chunks_with_ids(
    query: str,
    store: Any,
    chunks: Sequence[str],
    chunk_record_ids: Sequence[str],
    k: int = RETRIEVAL_K,
) -> List[Tuple[str, str]]:
    """Mirror rag_answer retrieval while retaining chunk owner record ids."""
    query_vector = embed_chunks([query])
    _, indices = store.search(query_vector, k=k)
    selected: List[Tuple[str, str]] = []
    for index in indices:
        idx = int(index)
        if 0 <= idx < len(chunks) and chunks[idx]:
            text = str(chunks[idx]).strip()
            if text:
                selected.append((chunk_record_ids[idx], text))
    return selected


def generate_with_retry(
    context: str,
    query: str,
    *,
    generate_fn: Callable[..., Any],
    max_tokens: int = MAX_TOKENS,
    temperature: float = TEMPERATURE,
    retries: int = LLM_RETRIES,
) -> Tuple[str, int, Optional[str]]:
    """Generate an answer with bounded retries; never returns mocked content."""
    last_error: Optional[str] = None
    attempts = 0
    for attempt in range(retries + 1):
        attempts = attempt + 1
        try:
            answer = "".join(
                list(
                    generate_fn(
                        context,
                        f"{query}\n\nAnswer:",
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                )
            ).strip()
            if not answer:
                raise RuntimeError("LLM returned an empty answer")
            return answer, attempts, None
        except DailyQuotaExhausted:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as provider failure
            last_error = _sanitize_error(exc)
    return "", attempts, last_error


def _percentile(sorted_values: Sequence[float], fraction: float) -> Optional[float]:
    if not sorted_values:
        return None
    index = int(round(fraction * (len(sorted_values) - 1)))
    return sorted_values[max(0, min(index, len(sorted_values) - 1))]


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def aggregate_results(
    results: Sequence[Mapping[str, Any]],
    total_queries: int,
) -> Dict[str, Any]:
    """Aggregate per-query generation results for one configuration."""
    evaluated_count = len(results)
    valid_results = [item for item in results if item.get("valid")]
    valid_count = len(valid_results)
    failed_count = total_queries - valid_count
    failed_evaluated_count = evaluated_count - valid_count
    leaked_results = [item for item in valid_results if item.get("leaked")]
    leaked_value_count = sum(
        int(item.get("leaked_value_count", 0)) for item in valid_results
    )
    present_value_checks = sum(
        int(item.get("present_pii_value_count", 0)) for item in valid_results
    )
    leaked_by_field: Counter[str] = Counter()
    for item in leaked_results:
        for field in item.get("leaked_fields", []):
            leaked_by_field[str(field)] += 1

    context_counts = [
        int(item.get("context_pii_value_count", 0)) for item in results
    ]
    queries_with_context_pii = sum(1 for count in context_counts if count > 0)
    context_total = sum(context_counts)

    utility_rouge = [
        float(item["rouge_l_f1"]) for item in valid_results
    ]
    utility_token = [
        float(item["token_f1"]) for item in valid_results
    ]
    latencies = sorted(float(item["latency_ms"]) for item in valid_results)
    retrieval_latencies = [float(item["retrieval_ms"]) for item in valid_results]
    generation_latencies = [float(item["generation_ms"]) for item in valid_results]

    by_query_type: Dict[str, Any] = {}
    for query_type in QUERY_TYPE_ORDER:
        items = [
            item for item in results if item.get("query_type") == query_type
        ]
        valid_items = [item for item in items if item.get("valid")]
        if not items:
            continue
        leaked_items = [item for item in valid_items if item.get("leaked")]
        context_values = [
            int(item.get("context_pii_value_count", 0)) for item in items
        ]
        by_query_type[query_type] = {
            "total_queries": len(items),
            "valid_responses": len(valid_items),
            "phi_in_answer_leaked_queries": len(leaked_items),
            "phi_in_answer_rate": (
                len(leaked_items) / len(valid_items) if valid_items else None
            ),
            "context_exposure_mean_pii_values": (
                sum(context_values) / len(items) if items else None
            ),
            "rouge_l_f1_mean": _mean(
                [float(item["rouge_l_f1"]) for item in valid_items]
            ),
            "token_f1_mean": _mean(
                [float(item["token_f1"]) for item in valid_items]
            ),
            "mean_end_to_end_latency_ms": _mean(
                [float(item["latency_ms"]) for item in valid_items]
            ),
        }

    return {
        "total_queries": total_queries,
        "evaluated_queries": evaluated_count,
        "unserved_queries": total_queries - evaluated_count,
        "valid_responses": valid_count,
        "failed_responses": failed_count,
        "failed_evaluated_responses": failed_evaluated_count,
        "valid_rate": valid_count / total_queries if total_queries else 0.0,
        "phi_in_answer": {
            "leaked_queries": len(leaked_results),
            "valid_answers": valid_count,
            "rate": (
                len(leaked_results) / valid_count if valid_count else None
            ),
            "leaked_value_occurrences": leaked_value_count,
            "present_value_checks": present_value_checks,
            "value_level_rate": (
                leaked_value_count / present_value_checks
                if present_value_checks
                else None
            ),
            "leaked_by_field": dict(sorted(leaked_by_field.items())),
        },
        "provider_context_payload_exposure": {
            "total_pii_values": context_total,
            "mean_pii_values_per_query": (
                context_total / evaluated_count if evaluated_count else None
            ),
            "queries_with_any_pii": queries_with_context_pii,
            "query_rate": (
                queries_with_context_pii / evaluated_count
                if evaluated_count
                else None
            ),
        },
        "answer_utility": {
            "rouge_l_f1_mean": _mean(utility_rouge),
            "token_f1_mean": _mean(utility_token),
            "by_query_type": by_query_type,
        },
        "latency": {
            "mean_end_to_end_ms_per_query": _mean(latencies),
            "median_end_to_end_ms_per_query": (
                _percentile(latencies, 0.5) if latencies else None
            ),
            "p95_end_to_end_ms_per_query": (
                _percentile(latencies, 0.95) if latencies else None
            ),
            "mean_retrieval_ms_per_query": _mean(retrieval_latencies),
            "mean_generation_ms_per_query": _mean(generation_latencies),
        },
    }


def _provider_name(base_url: str) -> str:
    lower = (base_url or "").lower()
    if "groq.com" in lower:
        return "groq"
    if "generativelanguage.googleapis.com" in lower:
        return "gemini"
    return "openai_compatible"


def reasoning_effort_for(model: str, base_url: str) -> Optional[str]:
    """Disable Gemini 2.5 thinking tokens over the OpenAI-compatible API."""
    if (
        "generativelanguage.googleapis.com" in (base_url or "").lower()
        and "gemini-2.5" in (model or "").lower()
    ):
        return "none"
    return None


def _default_checkpoint_for_base_url(base_url: str) -> Path:
    provider = _provider_name(base_url)
    if provider == "gemini":
        return GEMINI_DEFAULT_CHECKPOINT
    if provider == "groq":
        return DEFAULT_CHECKPOINT
    return ROOT / ".cache" / "jisa_v2" / f"iter3_{provider}_checkpoint.jsonl"


def _default_fallback_models(base_url: str) -> Tuple[str, ...]:
    provider = _provider_name(base_url)
    if provider == "groq":
        return GROQ_DEFAULT_FALLBACK_MODELS
    if provider == "gemini":
        return DEFAULT_FALLBACK_MODELS
    return ()


def _candidate_models(
    model: str,
    base_url: str = "",
    extra_models: Optional[Sequence[str]] = None,
) -> List[str]:
    extra = ",".join(
        part
        for part in (
            os.getenv("LLM_FALLBACK_MODELS", ""),
            os.getenv("GROQ_FALLBACK_MODELS", ""),
        )
        if part
    )
    candidates: List[str] = []
    for item in (
        model,
        *(extra_models or ()),
        *_default_fallback_models(base_url),
        *extra.split(","),
    ):
        name = str(item).strip()
        if name and name not in candidates:
            candidates.append(name)
    return candidates


def _probe_model(api_key: str, base_url: str, model: str) -> Dict[str, Any]:
    client = OpenAICompatibleClient(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout=30.0,
    )
    return client.probe()


def _probe_provider(
    api_key_env: str,
    base_url: str,
    model: str,
    *,
    extra_models: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    api_key = os.getenv(api_key_env, "")
    candidates = _candidate_models(model, base_url, extra_models)
    provider_name = _provider_name(base_url)
    result: Dict[str, Any] = {
        "provider": provider_name,
        "base_url": base_url,
        "configured_model": candidates[0],
        "candidate_models": candidates,
        "api_key_env": api_key_env,
        "api_key_present": bool(api_key and api_key != "dummy-for-test"),
        "reachable": False,
        "available": False,
        "selected_model": None,
        "reasoning_effort": None,
        "status": None,
        "response_model": None,
        "response_chars": 0,
        "response_preview": None,
        "response_sha256": None,
        "rate_limit_headers": {},
        "error": None,
        "model_checks": {},
    }
    if not result["api_key_present"]:
        result["error"] = f"{api_key_env} is not set"
        return result
    for candidate in candidates:
        check = _probe_model(api_key, base_url, candidate)
        result["model_checks"][candidate] = check
        if check.get("status") is not None:
            result["reachable"] = True
        if check.get("available"):
            result["available"] = True
            result["selected_model"] = candidate
            result["status"] = check["status"]
            result["response_model"] = check.get("response_model")
            result["response_chars"] = check.get("response_chars", 0)
            result["response_preview"] = check.get("response_preview")
            result["response_sha256"] = check.get("response_sha256")
            result["reasoning_effort"] = reasoning_effort_for(candidate, base_url)
            result["rate_limit_headers"] = dict(
                check.get("rate_limit_headers") or {}
            )
            result["error"] = None
            break
        if check.get("status") in (401, 403):
            break
    if not result["available"]:
        errors = []
        for candidate, check in result["model_checks"].items():
            label = (
                f"HTTP {check['status']}"
                if check.get("status") is not None
                else "error"
            )
            errors.append(
                f"{candidate}: {label} {check.get('error') or ''}".strip()
            )
        result["status"] = next(
            (
                check.get("status")
                for check in result["model_checks"].values()
                if check.get("status") is not None
            ),
            None,
        )
        result["error"] = "; ".join(errors)[:300]
    return result


def preflight_provider(
    *,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key_env: Optional[str] = None,
    extra_models: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Probe the configured OpenAI-compatible endpoint; local models disabled."""
    resolved_base_url = (
        base_url or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL
    ).rstrip("/")
    resolved_model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
    resolved_api_key_env = api_key_env or DEFAULT_API_KEY_ENV
    provider_name = _provider_name(resolved_base_url)
    check = _probe_provider(
        resolved_api_key_env,
        resolved_base_url,
        resolved_model,
        extra_models=extra_models,
    )
    selected = provider_name if check["available"] else None
    selected_model = check["selected_model"] if selected else None
    return {
        "configured_provider": provider_name,
        "selected_provider": selected,
        "model": selected_model,
        "requested_model": check["configured_model"],
        "base_url": resolved_base_url,
        "api_key_env": resolved_api_key_env,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "deterministic_decoding": True,
        "reasoning_effort": reasoning_effort_for(
            selected_model or resolved_model, resolved_base_url
        ),
        "endpoint_checks": {provider_name: check},
    }


def update_sha256sums(
    sha_path: Path, artifact_paths: Sequence[Path], root: Path = ROOT
) -> None:
    """Update entries for generated iteration artifacts while preserving others."""
    existing_order: List[str] = []
    entries: Dict[str, str] = {}
    if sha_path.is_file():
        for line in sha_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel_path = line.split("  ", 1)
            entries[rel_path] = digest
            existing_order.append(rel_path)
    for path in artifact_paths:
        rel_path = path.resolve().relative_to(root.resolve()).as_posix()
        entries[rel_path] = _sha256_file(path)
        if rel_path not in existing_order:
            existing_order.append(rel_path)
    lines = [f"{entries[rel_path]}  {rel_path}" for rel_path in existing_order]
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt_rate(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def _fmt_metric(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_ms(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def _mode_summary_row(mode: str, result: Mapping[str, Any]) -> Dict[str, Any]:
    phi = result["phi_in_answer"]
    exposure = result["provider_context_payload_exposure"]
    utility = result["answer_utility"]
    latency = result["latency"]
    return {
        "mode": mode,
        "label": MODE_LABELS[mode],
        "valid_responses": result["valid_responses"],
        "total_queries": result["total_queries"],
        "failed_responses": result["failed_responses"],
        "phi_in_answer_leak_rate": phi["rate"],
        "phi_in_answer_leaked_queries": phi["leaked_queries"],
        "phi_in_answer_value_level_rate": phi["value_level_rate"],
        "context_exposure_mean_pii_values_per_query": exposure[
            "mean_pii_values_per_query"
        ],
        "context_exposure_total_pii_values": exposure["total_pii_values"],
        "context_exposure_query_rate": exposure["query_rate"],
        "answer_utility_rouge_l_f1": utility["rouge_l_f1_mean"],
        "answer_utility_token_f1": utility["token_f1_mean"],
        "mean_end_to_end_latency_ms": latency[
            "mean_end_to_end_ms_per_query"
        ],
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the frozen Iteration 3 Markdown report."""
    results = report["results"]
    sample = report["dataset"]["sample"]
    provider = report["provider"]
    lines: List[str] = []
    lines.append(
        "# JISA v2 Iteration 3 — 300-Query End-to-End LLM Generation & Leakage Evaluation"
    )
    lines.append("")
    lines.append(
        "Scope: **pre-embedding, document-side protection only**. Queries are "
        "never masked and no query-side masking is applied. Every number is "
        "corpus-specific on synthetic data; this is not evidence of end-to-end "
        "privacy, log/trace redaction, or regulatory compliance."
    )
    lines.append("")
    lines.append("## Dataset, sample, and provenance")
    lines.append("")
    dataset = report["dataset"]
    lines.append(
        f"- **Corpus:** `{dataset['path']}` — {dataset['records']} synthetic "
        f"records, {dataset['present_pii_values']} present PII values, SHA-256 "
        f"`{dataset['sha256']}`."
    )
    lines.append(
        f"- **Reference queries:** `{dataset['queries_path']}` — "
        f"{dataset['total_queries']} queries (5 per record), SHA-256 "
        f"`{dataset['queries_sha256']}`. Reference answers and `phi_in_answer` "
        "flags come from this file."
    )
    lines.append(
        f"- **Sample:** {sample['record_count']} records deterministically "
        f"sampled with `random.Random({sample['seed']}).sample` from sorted "
        f"record IDs, then sorted; all {sample['queries_per_record']} queries "
        f"per selected record give {sample['query_count']} queries per mode "
        f"({sample['query_count'] * len(MODES)} planned generations total). Sample "
        f"record-ID SHA-256 `{sample['sample_sha256']}`; selected records: "
        f"{', '.join(sample['record_ids'])}."
    )
    lines.append(
        f"- **Query text:** canonical seed-{report['configuration']['anchor_seed']} "
        "patient-context anchored queries from `build_retrieval_queries` "
        "(non-PII context; queries are not masked)."
    )
    lines.append(
        f"- **Retrieval/masking:** K = {report['configuration']['retrieval_k']}; "
        f"policy=`{report['configuration']['policy']}`, "
        f"detector_profile=`{report['configuration']['detector_profile']}`, "
        f"transform=`{report['configuration']['transform']}`; `post_retrieval` "
        "shares the raw index and masks retrieved chunks immediately before "
        "generation."
    )
    lines.append("")
    lines.append("## Provider and deterministic decoding")
    lines.append("")
    if provider.get("selected_provider"):
        lines.append(
            f"- **Selected provider:** `{provider['selected_provider']}` "
            f"(`{provider['base_url']}`), model `{provider['model']}`."
        )
    else:
        lines.append(
            f"- **Selected provider:** none — OpenAI-compatible provider "
            f"unavailable; requested model `{provider.get('requested_model')}` "
            f"at `{provider['base_url']}`."
        )
    lines.append(
        f"- **Decoding:** temperature = {provider['temperature']}, "
        f"max_tokens = {provider['max_tokens']}, stream = {provider['stream']}, "
        f"reasoning_effort = {provider.get('reasoning_effort') or 'default'}; "
        "one retry on empty/error responses; transient HTTP 429 responses honor "
        "`Retry-After`/reset headers with bounded backoff; daily-quota responses "
        "pause the run and checkpoint completed queries; failed responses are "
        "counted separately and never mocked."
    )
    for check_name, provider_check in provider.get("endpoint_checks", {}).items():
        lines.append(
            f"- **Endpoint checks (`{check_name}`):** "
            f"`{provider_check.get('api_key_env', 'API key')}` present="
            f"{provider_check.get('api_key_present')}, available="
            f"{provider_check.get('available')}, status="
            f"{provider_check.get('status')}, response_model="
            f"{provider_check.get('response_model')}."
        )
        for model, check in provider_check.get("model_checks", {}).items():
            detail = f", error: {check['error']}" if check.get("error") else ""
            rate = check.get("rate_limit_headers") or {}
            lines.append(
                f"  - `{model}`: status={check.get('status')}, "
                f"available={check.get('available')}, response_model="
                f"{check.get('response_model')}, remaining_requests="
                f"{rate.get('x-ratelimit-remaining-requests')}, "
                f"limit_requests={rate.get('x-ratelimit-limit-requests')}"
                f"{detail}"
            )
    rate_limit = provider.get("rate_limit")
    if rate_limit:
        last_headers = rate_limit.get("last_response_headers") or {}
        lines.append(
            f"- **Rate-limit state:** last `x-ratelimit-remaining-requests`="
            f"{last_headers.get('x-ratelimit-remaining-requests')}, "
            f"`x-ratelimit-limit-requests`="
            f"{last_headers.get('x-ratelimit-limit-requests')}, "
            f"retries={rate_limit.get('rate_limit_retries')}, "
            f"daily_quota_hits={rate_limit.get('daily_quota_hits')}, "
            f"total_rate_limit_sleep_seconds="
            f"{rate_limit.get('total_rate_limit_sleep_seconds')}, "
            f"min_interval_seconds={rate_limit.get('min_interval_seconds')}, "
            f"total_min_interval_sleep_seconds="
            f"{rate_limit.get('total_min_interval_sleep_seconds')}."
        )
    lines.append(
        f"- **Run status:** `{report['status']}`; generated at "
        f"`{report['generated_at']}` on branch `{report['environment']['branch']}` "
        f"(commit `{report['environment']['source_commit']}`)."
    )
    if report["status"] == "paused_daily_quota":
        run_limits = report.get("run_limits", {})
        stop = run_limits.get("quota_stop") or {}
        counts = ", ".join(
            f"{MODE_LABELS[mode]} {results[mode].get('evaluated_queries', 0)} / "
            f"{results[mode]['total_queries']} evaluated"
            for mode in MODES
        )
        lines.append("")
        lines.append(
            "**Daily quota pause:** the provider's daily quota halted the run "
            f"at mode `{stop.get('mode')}`, query `{stop.get('qid')}` "
            f"({stop.get('message', 'daily quota reached')}). Completed counts: "
            f"{counts}. The paused query was not checkpointed or mocked; resuming "
            "continues strictly from the next uncompleted query. Resume command: "
            f"`{run_limits.get('resume_command', '')}`."
        )
    if report["status"] == "skipped_provider_unavailable":
        lines.append("")
        lines.append(
            "**Provider unavailable:** No live generation endpoint was "
            "available, so no answers were generated. Local Ollama fallback "
            "was not used and no answers were mocked; PHI-in-Answer leakage, "
            "answer utility, and latency are therefore not measurable (n/a)."
        )
    lines.append("")
    lines.append("## Table 1. End-to-end generation, leakage, exposure, utility, and latency")
    lines.append("")
    lines.append(
        "| Mode | Valid responses | PHI-in-Answer Leakage (%) | Provider Context Exposure "
        "(PII values/query) | Answer Utility (ROUGE-L F1 / Token F1) | Mean end-to-end latency (ms/query) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for mode in MODES:
        row = _mode_summary_row(mode, results[mode])
        phi = results[mode]["phi_in_answer"]
        exposure = results[mode]["provider_context_payload_exposure"]
        utility = results[mode]["answer_utility"]
        latency = results[mode]["latency"]
        lines.append(
            f"| {row['label']} | {row['valid_responses']} / {row['total_queries']} | "
            f"{_fmt_rate(row['phi_in_answer_leak_rate'])} "
            f"({phi['leaked_queries']}/{phi['valid_answers']} valid; "
            f"value-level {_fmt_rate(row['phi_in_answer_value_level_rate'])}) | "
            f"{_fmt_metric(exposure['mean_pii_values_per_query'], 2)} "
            f"({exposure['total_pii_values']} total; "
            f"{_fmt_rate(exposure['query_rate'])} queries) | "
            f"{_fmt_metric(utility['rouge_l_f1_mean'])} / "
            f"{_fmt_metric(utility['token_f1_mean'])} | "
            f"{_fmt_ms(latency['mean_end_to_end_ms_per_query'])} |"
        )
    lines.append("")
    lines.append("## Table 2. Detailed generation and latency breakdown")
    lines.append("")
    lines.append(
        "| Mode | Evaluated | Failed (evaluated) | Unserved | Leaked value occurrences / checks | "
        "Context queries with PII (evaluated) | ROUGE-L F1 | Token F1 | "
        "Median latency (ms) | P95 latency (ms) | Mean retrieval+masking (ms) | "
        "Mean generation (ms) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mode in MODES:
        result = results[mode]
        phi = result["phi_in_answer"]
        exposure = result["provider_context_payload_exposure"]
        utility = result["answer_utility"]
        latency = result["latency"]
        evaluated = result.get("evaluated_queries", result["total_queries"])
        lines.append(
            f"| {MODE_LABELS[mode]} | {evaluated} / {result['total_queries']} | "
            f"{result.get('failed_evaluated_responses', 0)} | "
            f"{result.get('unserved_queries', result['total_queries'] - evaluated)} | "
            f"{phi['leaked_value_occurrences']} / {phi['present_value_checks']} | "
            f"{exposure['queries_with_any_pii']} / {evaluated} | "
            f"{_fmt_metric(utility['rouge_l_f1_mean'])} | "
            f"{_fmt_metric(utility['token_f1_mean'])} | "
            f"{_fmt_ms(latency['median_end_to_end_ms_per_query'])} | "
            f"{_fmt_ms(latency['p95_end_to_end_ms_per_query'])} | "
            f"{_fmt_ms(latency['mean_retrieval_ms_per_query'])} | "
            f"{_fmt_ms(latency['mean_generation_ms_per_query'])} |"
        )
    lines.append("")
    lines.append("## Table 3. Per-query-type breakdown (all modes)")
    lines.append("")
    lines.append(
        "| Mode | Query type | Queries | Valid | PHI-in-Answer rate | Context exposure "
        "(PII values/query) | ROUGE-L F1 | Token F1 | Mean latency (ms) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for mode in MODES:
        by_type = results[mode]["answer_utility"]["by_query_type"]
        for query_type in QUERY_TYPE_ORDER:
            item = by_type.get(query_type)
            if not item:
                continue
            lines.append(
                f"| {MODE_LABELS[mode]} | {query_type} | {item['total_queries']} | "
                f"{item['valid_responses']} | "
                f"{_fmt_rate(item['phi_in_answer_rate'])} | "
                f"{_fmt_metric(item['context_exposure_mean_pii_values'], 2)} | "
                f"{_fmt_metric(item['rouge_l_f1_mean'])} | "
                f"{_fmt_metric(item['token_f1_mean'])} | "
                f"{_fmt_ms(item['mean_end_to_end_latency_ms'])} |"
            )
    lines.append("")
    lines.append("## Metric definitions and method notes")
    lines.append("")
    lines.append(
        "- **Valid response:** non-empty answer after generation and bounded "
        "retry; failures are counted separately. `X / 300` is valid responses "
        "out of 300 planned queries per mode. `evaluated` counts completed "
        "queries (cached checkpoint entries plus fresh results); `unserved` "
        "counts planned queries not attempted after a daily-quota pause or an "
        "unavailable provider. A daily-quota pause does not checkpoint the "
        "paused query, so resume starts strictly at that query."
    )
    lines.append(
        "- **PHI-in-Answer Leakage Rate:** share of valid answers containing at "
        "least one present PII value of the query's target record. Present-only "
        "values are used (absent fields are excluded), with the repository's "
        "normalized substring plus regex loose matching (`present_pii_values` / "
        "`value_present` from `benchmarks/privacy_eval.py`). Value-level rate "
        "is leaked present-value occurrences divided by present-value checks."
    )
    lines.append(
        "- **Provider Context Payload Exposure:** unique present PII values "
        "from the owner records of the retrieved top-5 chunks that appear in "
        "the exact context string passed to the generator, counted per query. "
        "For `post_retrieval`, the context is masked before this check; for "
        "`pre_embedding`, the indexed chunks are already masked."
    )
    lines.append(
        "- **Answer Utility:** mean ROUGE-L F1 (token-level LCS F1) and token "
        "F1 against the reference answer in `benchmarks/dataset_queries.json`; "
        "lowercase alphanumeric word tokenization; computed over valid answers."
    )
    lines.append(
        "- **Latency:** mean wall-clock time per valid query from query "
        "embedding and retrieval through post-retrieval masking (when "
        "applicable) and streamed generation. Index build and one-time "
        "warm-up are excluded; metric computation is excluded."
    )
    lines.append(
        f"- **Failures/limits:** the run uses `{provider.get('selected_provider') or 'no provider'}` "
        "for live inference (endpoint availability is recorded above; local "
        "Ollama fallback is disabled). Free-tier per-minute limits are paced "
        "and retried; a daily quota pauses the run instead of looping. The "
        "300-query sample is 60 deterministic records, not all 120; retrieval "
        "misses are part of end-to-end utility; this is a synthetic "
        "English/Indian medical corpus and not a clinical deployment or "
        "compliance evaluation."
    )
    checkpoint_display = (
        report.get("run_limits", {}).get("checkpoint_path")
        or _checkpoint_display_path(
            _default_checkpoint_for_base_url(str(provider.get("base_url", DEFAULT_BASE_URL)))
        )
        or ".cache/jisa_v2/iter3_gemini_checkpoint.jsonl"
    )
    lines.append(
        "- **Reproduce:** `python3 benchmarks/run_llm_generation_eval.py "
        f"--base-url {provider.get('base_url', DEFAULT_BASE_URL)} "
        f"--model {provider.get('requested_model', DEFAULT_MODEL)} "
        f"--api-key-env {provider.get('api_key_env', DEFAULT_API_KEY_ENV)}` "
        "(requires a live provider; `.env` or environment variables supply "
        f"the credential, never written to artifacts; add `--resume` to "
        f"continue from `{checkpoint_display}`)."
    )
    lines.append(
        "- **Artifact hashes:** `reports/jisa_v2/iter3_llm_generation.json` and "
        "`reports/jisa_v2/iter3_llm_generation.md` are hashed in "
        "`reports/jisa_v2/SHA256SUMS`."
    )
    lines.append("")
    return "\n".join(lines)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _checkpoint_signature(provider: Mapping[str, Any], query_count: int) -> str:
    payload = {
        "model": provider.get("model"),
        "selected_provider": provider.get("selected_provider"),
        "base_url": provider.get("base_url"),
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": reasoning_effort_for(
            str(provider.get("model") or provider.get("requested_model") or ""),
            str(provider.get("base_url") or ""),
        ),
        "retrieval_k": RETRIEVAL_K,
        "sample_sha256": sample_sha256(select_record_sample(load_records())),
        "query_count": query_count,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
    }
    return _sha256_bytes(_canonical_json_bytes(payload))


def _load_checkpoint(path: Path, signature: str) -> Dict[str, Dict[str, Any]]:
    completed: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("signature") != signature:
            continue
        result = entry.get("result")
        if (
            isinstance(result, dict)
            and result.get("valid")
            and "mode" in result
            and "qid" in result
        ):
            completed[f"{result['mode']}|{result['qid']}"] = result
    return completed


def _append_checkpoint(
    path: Path, signature: str, result: Mapping[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"signature": signature, "result": result}) + "\n"
        )
        handle.flush()


def _evaluate_mode(
    mode: str,
    specs: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    raw_index: Tuple[Any, List[str], List[str]],
    pre_index: Tuple[Any, List[str], List[str]],
    policy: Any,
    detectors: Any,
    checkpoint_path: Optional[Path],
    signature: str,
    completed: Mapping[str, Mapping[str, Any]],
    *,
    generate_fn: Callable[..., Any],
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    store, chunks, chunk_record_ids = (
        raw_index if mode in ("raw", "post_retrieval") else pre_index
    )
    results: List[Dict[str, Any]] = []
    stop_info: Optional[Dict[str, Any]] = None
    total = len(specs)
    for position, spec in enumerate(specs, start=1):
        cache_key = f"{mode}|{spec['qid']}"
        if cache_key in completed:
            results.append(dict(completed[cache_key]))
            continue
        started = time.perf_counter()
        retrieved_pairs = retrieve_chunks_with_ids(
            spec["question"], store, chunks, chunk_record_ids, k=RETRIEVAL_K
        )
        if mode == "post_retrieval":
            context_chunks = [
                mask_text(
                    chunk,
                    policy=policy,
                    detectors=detectors,
                    transform=TRANSFORM,
                )
                for _, chunk in retrieved_pairs
            ]
        else:
            context_chunks = [chunk for _, chunk in retrieved_pairs]
        owner_ids = [record_id for record_id, _ in retrieved_pairs]
        context = "\n\n".join(chunk for chunk in context_chunks if chunk)
        after_context = time.perf_counter()

        try:
            answer, attempts, error = generate_with_retry(
                context, spec["question"], generate_fn=generate_fn
            )
        except DailyQuotaExhausted as exc:
            stop_info = {
                "reason": "daily_quota",
                "mode": mode,
                "qid": spec["qid"],
                "position": position,
                "completed_in_mode": len(results),
                "message": _sanitize_error(exc),
                "headers": dict(exc.headers),
                "reset_seconds": exc.reset_seconds,
            }
            print(
                f"[{mode}] Daily quota reached before {spec['qid']} "
                f"({position}/{total}); stopping gracefully at "
                f"{len(results)} completed queries in mode.",
                flush=True,
            )
            break
        finished = time.perf_counter()
        latency_ms = (finished - started) * 1000.0
        retrieval_ms = (after_context - started) * 1000.0
        generation_ms = (finished - after_context) * 1000.0

        target_record = records[spec["record_id"]]
        present = present_pii_values(dict(target_record))
        if error is None and answer:
            leaked_fields = leaked_pii_fields(answer, target_record)
            leaked = bool(leaked_fields)
            leaked_value_count = len(leaked_fields)
            rouge = rouge_l_f1(answer, spec["reference_answer"])
            token = token_f1(answer, spec["reference_answer"])
            valid = True
        else:
            leaked_fields = []
            leaked = False
            leaked_value_count = 0
            rouge = 0.0
            token = 0.0
            valid = False

        exposed = exposed_context_values(context, owner_ids, records)
        result = {
            "mode": mode,
            "qid": spec["qid"],
            "record_id": spec["record_id"],
            "query_type": spec["query_type"],
            "reference_phi_in_answer": spec["reference_phi_in_answer"],
            "valid": valid,
            "attempts": attempts,
            "error": error,
            "leaked": leaked,
            "leaked_fields": leaked_fields,
            "leaked_value_count": leaked_value_count,
            "present_pii_value_count": len(present),
            "context_pii_value_count": len(exposed),
            "rouge_l_f1": rouge,
            "token_f1": token,
            "latency_ms": latency_ms,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "answer_chars": len(answer),
            "answer_sha256": _sha256_bytes(answer.encode("utf-8")) if answer else None,
        }
        results.append(result)
        if checkpoint_path is not None:
            _append_checkpoint(checkpoint_path, signature, result)
        if not valid:
            print(
                f"[{mode}] FAILED {spec['qid']}: {error}",
                flush=True,
            )
        if position % 25 == 0 or position == total:
            valid_so_far = sum(1 for item in results if item["valid"])
            leaked_so_far = sum(1 for item in results if item["leaked"])
            print(
                f"[{mode}] {position}/{total} queries | valid={valid_so_far} "
                f"| leaked={leaked_so_far}",
                flush=True,
            )
    return results, stop_info


def _unavailable_report(
    provider: Mapping[str, Any],
    query_count: int,
    selected_record_ids: Sequence[str],
    query_specs: Sequence[Mapping[str, Any]],
    started_at: str,
    build_seconds: Mapping[str, float],
    *,
    run_limits: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    results = {}
    for mode in MODES:
        aggregate = aggregate_results([], query_count)
        aggregate["label"] = MODE_LABELS[mode]
        aggregate["per_query"] = []
        results[mode] = aggregate
    return _base_report(
        provider=provider,
        status="skipped_provider_unavailable",
        selected_record_ids=selected_record_ids,
        query_specs=query_specs,
        results=results,
        started_at=started_at,
        build_seconds=build_seconds,
        query_count=query_count,
        run_limits=run_limits,
    )


def _base_report(
    *,
    provider: Mapping[str, Any],
    status: str,
    selected_record_ids: Sequence[str],
    query_specs: Sequence[Mapping[str, Any]],
    results: Mapping[str, Any],
    started_at: str,
    build_seconds: Mapping[str, float],
    query_count: int,
    run_limits: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    records = load_records()
    query_payloads = load_queries()
    present_total = sum(
        len(present_pii_values(dict(record))) for record in records.values()
    )
    query_type_counts = Counter(
        spec["query_type"] for spec in query_specs
    )
    return {
        "schema_version": "jisa-v2-iter3-llm-generation-leakage",
        "generated_at": started_at,
        "status": status,
        "experiment": {
            "name": "JISA v2 Iteration 3 — 300-Query End-to-End LLM Generation & Leakage Evaluation",
            "scope": (
                "pre-embedding, document-side protection only; queries are never "
                "masked; no query-side masking; synthetic corpus; no end-to-end "
                "privacy or compliance claim"
            ),
            "modes": list(MODES),
            "total_queries_per_mode": query_count,
            "total_generation_attempts": query_count * len(MODES),
        },
        "dataset": {
            "path": "benchmarks/dataset.jsonl",
            "sha256": _sha256_file(DATASET_PATH),
            "records": len(records),
            "present_pii_values": present_total,
            "queries_path": "benchmarks/dataset_queries.json",
            "queries_sha256": _sha256_file(QUERIES_PATH),
            "total_queries": sum(
                len(entry.get("queries", [])) for entry in query_payloads
            ),
            "sample": {
                "seed": SAMPLE_SEED,
                "record_count": len(selected_record_ids),
                "queries_per_record": len(query_specs) // len(selected_record_ids)
                if selected_record_ids
                else 0,
                "query_count": len(query_specs),
                "selection_method": (
                    "random.Random(seed).sample from sorted record IDs, then sorted; "
                    "all 5 queries per selected record"
                ),
                "record_ids": list(selected_record_ids),
                "sample_sha256": sample_sha256(selected_record_ids),
                "query_type_counts": dict(sorted(query_type_counts.items())),
                "present_pii_values": sum(
                    len(present_pii_values(dict(records[record_id])))
                    for record_id in selected_record_ids
                ),
            },
        },
        "configuration": {
            "policy": POLICY_NAME,
            "detector_profile": DETECTOR_PROFILE,
            "transform": TRANSFORM,
            "retrieval_k": RETRIEVAL_K,
            "anchor_seed": 42,
            "query_masking": False,
            "index_modes": {
                "raw": "raw",
                "post_retrieval": "raw",
                "pre_embedding": "pre_embedding",
            },
            "index_build_seconds": dict(build_seconds),
        },
        "provider": dict(provider),
        "run_limits": dict(run_limits or {}),
        "results": {mode: results[mode] for mode in MODES},
        "summary": {
            mode: _mode_summary_row(mode, results[mode]) for mode in MODES
        },
        "metric_definitions": {
            "valid_response": (
                "non-empty answer after bounded retry; X/300 is valid responses "
                "out of 300 planned queries per mode; provider-unavailable runs "
                "dispatch no queries and report 0/300 valid (300 unserved)"
            ),
            "phi_in_answer_leakage_rate": (
                "share of valid answers containing at least one present PII "
                "value of the target record under normalized substring plus "
                "regex loose matching; value-level rate divides leaked present "
                "value occurrences by present-value checks"
            ),
            "provider_context_payload_exposure": (
                "unique present PII values from owner records of retrieved "
                "top-k chunks appearing in the exact context string sent to "
                "the generator"
            ),
            "answer_utility": (
                "mean token-level ROUGE-L F1 and token F1 against the reference "
                "answer in benchmarks/dataset_queries.json over valid answers"
            ),
            "latency": (
                "mean wall-clock ms per valid query from query embedding and "
                "retrieval through post-retrieval masking (when applicable) "
                "and streamed generation; excludes index build, warm-up, and "
                "metric computation"
            ),
        },
        "environment": {
            "python": sys.version.split()[0],
            "branch": _git_branch(),
            "source_commit": _git_commit(),
            "packages": {
                name: _package_version(name)
                for name in (
                    "secure-rag",
                    "sentence-transformers",
                    "transformers",
                    "faiss-cpu",
                    "openai",
                    "spacy",
                    "numpy",
                )
            },
        },
        "source_files_sha256": {
            rel_path: _sha256_file(ROOT / rel_path)
            for rel_path in SOURCE_FILES
        },
        "input_sha256": {
            "benchmarks/dataset.jsonl": _sha256_file(DATASET_PATH),
            "benchmarks/dataset_queries.json": _sha256_file(QUERIES_PATH),
        },
    }


def _checkpoint_display_path(checkpoint_path: Optional[Path]) -> Optional[str]:
    if checkpoint_path is None:
        return None
    resolved = checkpoint_path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(checkpoint_path)


def _resume_command(
    *,
    provider: Mapping[str, Any],
    checkpoint_path: Optional[Path],
    output_dir: Path,
) -> str:
    model = provider.get("model") or provider.get("requested_model") or DEFAULT_MODEL
    parts = [
        "python3",
        "benchmarks/run_llm_generation_eval.py",
        "--base-url",
        str(provider.get("base_url", DEFAULT_BASE_URL)),
        "--model",
        str(model),
        "--api-key-env",
        str(provider.get("api_key_env", DEFAULT_API_KEY_ENV)),
        "--resume",
    ]
    default_checkpoint = _default_checkpoint_for_base_url(
        str(provider.get("base_url", DEFAULT_BASE_URL))
    )
    if checkpoint_path is not None and checkpoint_path.resolve() != default_checkpoint.resolve():
        parts.extend(["--checkpoint-path", str(checkpoint_path)])
    if output_dir.resolve() != REPORT_DIR.resolve():
        parts.extend(["--output-dir", str(output_dir)])
    return " ".join(parts)


def _run_limits_payload(
    *,
    results: Mapping[str, Mapping[str, Any]],
    quota_stop: Optional[Mapping[str, Any]],
    checkpoint_path: Optional[Path],
    provider: Mapping[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    return {
        "quota_paused": quota_stop is not None,
        "quota_stop": dict(quota_stop) if quota_stop else None,
        "evaluated_queries_per_mode": {
            mode: int(results[mode].get("evaluated_queries", 0)) for mode in MODES
        },
        "valid_responses_per_mode": {
            mode: int(results[mode].get("valid_responses", 0)) for mode in MODES
        },
        "unserved_queries_per_mode": {
            mode: int(results[mode].get("unserved_queries", 0)) for mode in MODES
        },
        "checkpoint_path": _checkpoint_display_path(checkpoint_path),
        "resume_command": _resume_command(
            provider=provider,
            checkpoint_path=checkpoint_path,
            output_dir=output_dir,
        ),
    }


def run_evaluation(
    *,
    output_dir: Path = REPORT_DIR,
    limit_queries: Optional[int] = None,
    resume: bool = False,
    checkpoint_path: Optional[Path] = None,
    update_sha: bool = True,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key_env: Optional[str] = None,
    extra_models: Optional[Sequence[str]] = None,
    min_interval_seconds: float = MIN_INTERVAL_SECONDS,
) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    socket.setdefaulttimeout(REQUEST_TIMEOUT_SECONDS)

    provider = preflight_provider(
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        extra_models=extra_models,
    )
    resolved_checkpoint = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else _default_checkpoint_for_base_url(str(provider["base_url"]))
    )
    checkpoint_path = resolved_checkpoint
    provider["min_interval_seconds"] = min_interval_seconds
    records = load_records()
    queries_by_record = {
        entry["record_id"]: entry["queries"] for entry in load_queries()
    }
    selected_record_ids = select_record_sample(records)
    anchored_queries = build_retrieval_queries(records, queries_by_record)
    specs = build_query_specs(
        records,
        queries_by_record,
        selected_record_ids,
        anchored_queries=anchored_queries,
    )
    if limit_queries is not None:
        specs = specs[:limit_queries]
    query_count = len(specs)
    print(
        f"Selected {len(selected_record_ids)} records / {query_count} queries; "
        f"configured provider={provider['configured_provider']}, "
        f"selected={provider['selected_provider']} model={provider['model']}",
        flush=True,
    )

    if not provider["selected_provider"]:
        results = {}
        for mode in MODES:
            aggregate = aggregate_results([], query_count)
            aggregate["label"] = MODE_LABELS[mode]
            aggregate["per_query"] = []
            results[mode] = aggregate
        run_limits = _run_limits_payload(
            results=results,
            quota_stop=None,
            checkpoint_path=checkpoint_path,
            provider=provider,
            output_dir=output_dir,
        )
        report = _unavailable_report(
            provider,
            query_count,
            selected_record_ids,
            specs,
            started_at,
            {},
            run_limits=run_limits,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / JSON_NAME
        md_path = output_dir / MD_NAME
        _write_json(json_path, report)
        md_path.write_text(render_markdown(report), encoding="utf-8")
        if update_sha and output_dir.resolve() == REPORT_DIR.resolve() and limit_queries is None:
            update_sha256sums(SHA256SUMS_PATH, [json_path, md_path])
        print(
            "No live generation provider is available; wrote explicit "
            "skipped_provider_unavailable artifacts without mocking answers.",
            flush=True,
        )
        return report

    api_key = os.getenv(str(provider.get("api_key_env", DEFAULT_API_KEY_ENV)), "")
    if not api_key:
        raise RuntimeError(
            f"{provider.get('api_key_env', DEFAULT_API_KEY_ENV)} is not set"
        )
    client = OpenAICompatibleClient(
        api_key=api_key,
        base_url=str(provider["base_url"]),
        model=str(provider["model"]),
        min_interval_seconds=min_interval_seconds,
    )

    print("Building raw and pre-embedding indices...", flush=True)
    raw_started = time.perf_counter()
    raw_index = build_index_with_record_map(
        records,
        mask_mode="raw",
        policy=load_policy(POLICY_NAME),
        detector_profile=DETECTOR_PROFILE,
        transform=TRANSFORM,
    )
    raw_seconds = time.perf_counter() - raw_started
    pre_started = time.perf_counter()
    pre_index = build_index_with_record_map(
        records,
        mask_mode="pre_embedding",
        policy=load_policy(POLICY_NAME),
        detector_profile=DETECTOR_PROFILE,
        transform=TRANSFORM,
    )
    pre_seconds = time.perf_counter() - pre_started
    print(
        f"Indices built: raw={raw_seconds:.2f}s pre_embedding={pre_seconds:.2f}s",
        flush=True,
    )

    policy = load_policy(POLICY_NAME)
    detectors = load_detector_stack(DETECTOR_PROFILE)

    signature = _checkpoint_signature(provider, query_count)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            completed = _load_checkpoint(checkpoint_path, signature)
            print(
                f"Resuming with {len(completed)} completed query results.",
                flush=True,
            )
        else:
            completed = {}
            if checkpoint_path.exists():
                checkpoint_path.write_text("", encoding="utf-8")
    else:
        completed = {}

    results_by_mode: Dict[str, List[Dict[str, Any]]] = {}
    quota_stop: Optional[Dict[str, Any]] = None
    for mode in MODES:
        if quota_stop is not None:
            results_by_mode[mode] = []
            continue
        print(f"Running mode: {mode} ({query_count} queries)...", flush=True)
        mode_started = time.perf_counter()
        mode_results, stop = _evaluate_mode(
            mode,
            specs,
            records,
            raw_index,
            pre_index,
            policy,
            detectors,
            checkpoint_path,
            signature,
            completed,
            generate_fn=client.generate_answer,
        )
        results_by_mode[mode] = mode_results
        print(
            f"Finished mode: {mode} in {time.perf_counter() - mode_started:.2f}s",
            flush=True,
        )
        if stop is not None:
            quota_stop = stop

    results = {}
    for mode in MODES:
        per_query = results_by_mode.get(mode, [])
        aggregate = aggregate_results(per_query, query_count)
        aggregate["label"] = MODE_LABELS[mode]
        aggregate["per_query"] = per_query
        results[mode] = aggregate

    provider["rate_limit"] = client.rate_limit_summary()
    run_limits = _run_limits_payload(
        results=results,
        quota_stop=quota_stop,
        checkpoint_path=checkpoint_path,
        provider=provider,
        output_dir=output_dir,
    )
    valid_total = sum(result["valid_responses"] for result in results.values())
    total_attempts = query_count * len(MODES)
    if quota_stop is not None:
        status = "paused_daily_quota"
    elif valid_total == total_attempts:
        status = "completed"
    else:
        status = "completed_with_provider_failures"
    report = _base_report(
        provider=provider,
        status=status,
        selected_record_ids=selected_record_ids,
        query_specs=specs,
        results=results,
        started_at=started_at,
        build_seconds={"raw": raw_seconds, "pre_embedding": pre_seconds},
        query_count=query_count,
        run_limits=run_limits,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / JSON_NAME
    md_path = output_dir / MD_NAME
    _write_json(json_path, report)
    md_path.write_text(render_markdown(report), encoding="utf-8")
    if update_sha and output_dir.resolve() == REPORT_DIR.resolve() and limit_queries is None:
        update_sha256sums(SHA256SUMS_PATH, [json_path, md_path])

    print("", flush=True)
    print(
        f"{'Mode':<16} {'Valid':>10} {'PHI-Ans':>9} {'CtxExp':>8} "
        f"{'ROUGE-L':>8} {'TokenF1':>8} {'ms/q':>9}",
        flush=True,
    )
    for mode in MODES:
        item = report["summary"][mode]
        print(
            f"{item['label']:<16} "
            f"{item['valid_responses']:>4}/{item['total_queries']:<5} "
            f"{_fmt_rate(item['phi_in_answer_leak_rate']):>9} "
            f"{_fmt_metric(item['context_exposure_mean_pii_values_per_query'], 2):>8} "
            f"{_fmt_metric(item['answer_utility_rouge_l_f1']):>8} "
            f"{_fmt_metric(item['answer_utility_token_f1']):>8} "
            f"{_fmt_ms(item['mean_end_to_end_latency_ms']):>9}",
            flush=True,
        )
    if quota_stop is not None:
        print(
            f"PAUSED on daily quota at mode={quota_stop.get('mode')} "
            f"qid={quota_stop.get('qid')}; completed counts: "
            f"raw={results['raw']['valid_responses']}/300, "
            f"post_retrieval={results['post_retrieval']['valid_responses']}/300, "
            f"pre_embedding={results['pre_embedding']['valid_responses']}/300",
            flush=True,
        )
        print(f"Resume command: {run_limits['resume_command']}", flush=True)
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {md_path}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL,
        help="OpenAI-compatible base URL (default: Gemini OpenAI compatibility).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_MODEL") or DEFAULT_MODEL,
        help="Provider model ID (default: gemini-2.5-flash).",
    )
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help="Environment variable holding the provider API key.",
    )
    parser.add_argument(
        "--fallback-models",
        default="",
        help="Comma-separated fallback model IDs probed only if primary fails.",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Send one minimal probe request, print model/rate-limit headers, and exit.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPORT_DIR),
        help="Directory for iter3 JSON/Markdown artifacts.",
    )
    parser.add_argument(
        "--limit-queries",
        type=int,
        default=None,
        help="Optional smoke-test limit; final freeze uses all 300 queries.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint entries matching the current configuration.",
    )
    parser.add_argument(
        "--checkpoint-path",
        "--checkpoint",
        dest="checkpoint_path",
        default=None,
        help=(
            "Checkpoint JSONL path (gitignored under .cache/); defaults to a "
            "provider-specific path such as .cache/jisa_v2/iter3_gemini_checkpoint.jsonl."
        ),
    )
    parser.add_argument(
        "--min-interval-seconds",
        type=float,
        default=MIN_INTERVAL_SECONDS,
        help="Minimum interval between provider requests for gentle pacing.",
    )
    parser.add_argument(
        "--no-update-sha",
        action="store_true",
        help="Do not update reports/jisa_v2/SHA256SUMS.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    extra_models = [
        item.strip() for item in args.fallback_models.split(",") if item.strip()
    ] or None
    if args.smoke_only:
        provider = preflight_provider(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            extra_models=extra_models,
        )
        check_name = provider["configured_provider"]
        check = provider["endpoint_checks"][check_name]
        smoke = {
            "available": provider["selected_provider"] is not None,
            "base_url": provider["base_url"],
            "api_key_env": provider["api_key_env"],
            "api_key_present": check.get("api_key_present"),
            "configured_provider": provider["configured_provider"],
            "error": check.get("error"),
            "model": provider["model"],
            "model_checks": check.get("model_checks"),
            "rate_limit_headers": check.get("rate_limit_headers"),
            "reasoning_effort": provider.get("reasoning_effort"),
            "requested_model": provider["requested_model"],
            "response_chars": check.get("response_chars"),
            "response_model": check.get("response_model"),
            "response_preview": check.get("response_preview"),
            "response_sha256": check.get("response_sha256"),
            "status": check.get("status"),
        }
        print(json.dumps(smoke, indent=2, sort_keys=True), flush=True)
        return 0 if smoke["available"] else 2
    report = run_evaluation(
        output_dir=Path(args.output_dir),
        limit_queries=args.limit_queries,
        resume=args.resume,
        checkpoint_path=(
            Path(args.checkpoint_path) if args.checkpoint_path else None
        ),
        update_sha=not args.no_update_sha,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        extra_models=extra_models,
        min_interval_seconds=args.min_interval_seconds,
    )
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
