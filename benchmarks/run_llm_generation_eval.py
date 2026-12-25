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
the reference answers, and end-to-end generation latency. Generation is
HF-Router-only: local Ollama fallback is intentionally disabled. When the HF
Router is unavailable, the script writes an explicit unavailable artifact
instead of mocking answers or falling back to a local model.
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

SAMPLE_RECORDS = 60
SAMPLE_SEED = 42
EXPECTED_QUERIES = 300
RETRIEVAL_K = 5
TEMPERATURE = 0.0
MAX_TOKENS = 200
LLM_RETRIES = 1
REQUEST_TIMEOUT_SECONDS = 90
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


def _sanitize_error(exc: BaseException, limit: int = 300) -> str:
    text = f"{type(exc).__name__}: {exc}"
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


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
    generate_fn: Optional[Callable[..., Any]] = None,
    max_tokens: int = MAX_TOKENS,
    temperature: float = TEMPERATURE,
    retries: int = LLM_RETRIES,
) -> Tuple[str, int, Optional[str]]:
    """Generate an answer with bounded retries; never returns mocked content."""
    fn = generate_fn or generator.generate_answer
    last_error: Optional[str] = None
    attempts = 0
    for attempt in range(retries + 1):
        attempts = attempt + 1
        try:
            answer = "".join(
                list(
                    fn(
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
    valid_results = [item for item in results if item.get("valid")]
    valid_count = len(valid_results)
    failed_count = total_queries - valid_count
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
        "valid_responses": valid_count,
        "failed_responses": failed_count,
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
                context_total / total_queries if total_queries else None
            ),
            "queries_with_any_pii": queries_with_context_pii,
            "query_rate": (
                queries_with_context_pii / total_queries
                if total_queries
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


def _hf_candidate_models() -> List[str]:
    configured = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    extra = os.getenv("HF_FALLBACK_MODELS", "")
    defaults = (
        "meta-llama/Llama-3.1-8B-Instruct",
        "google/gemma-3-4b-it",
    )
    candidates: List[str] = []
    for model in (configured, *extra.split(","), *defaults):
        name = model.strip()
        if name and name not in candidates:
            candidates.append(name)
    return candidates


def _probe_hf_model(
    api_key: str, base_url: str, model: str
) -> Dict[str, Any]:
    check: Dict[str, Any] = {
        "model": model,
        "status": None,
        "available": False,
        "error": None,
    }
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply OK"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            response.read()
            check["status"] = response.status
            check["available"] = True
    except urllib.error.HTTPError as exc:
        check["status"] = exc.code
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""
        check["error"] = body[:300] or f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - provider probe failure is reported
        check["error"] = _sanitize_error(exc)
    return check


def _probe_hf_router() -> Dict[str, Any]:
    api_key = os.getenv("HF_API_KEY", "")
    base_url = os.getenv(
        "HF_BASE_URL", "https://router.huggingface.co/v1"
    ).rstrip("/")
    candidates = _hf_candidate_models()
    result: Dict[str, Any] = {
        "provider": "hf",
        "base_url": base_url,
        "configured_model": candidates[0],
        "candidate_models": candidates,
        "api_key_present": bool(api_key and api_key != "dummy-for-test"),
        "reachable": False,
        "available": False,
        "selected_model": None,
        "status": None,
        "error": None,
        "model_checks": {},
    }
    if not result["api_key_present"]:
        result["error"] = "HF_API_KEY is not set"
        return result
    for model in candidates:
        check = _probe_hf_model(api_key, base_url, model)
        result["model_checks"][model] = check
        if check["status"] is not None:
            result["reachable"] = True
        if check["available"]:
            result["available"] = True
            result["selected_model"] = model
            result["status"] = check["status"]
            result["error"] = None
            break
    if not result["available"]:
        errors = []
        for model, check in result["model_checks"].items():
            label = (
                f"HTTP {check['status']}"
                if check.get("status") is not None
                else "error"
            )
            errors.append(f"{model}: {label} {check.get('error') or ''}".strip())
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


def preflight_provider() -> Dict[str, Any]:
    """Probe the HF Router only; local generation is intentionally disabled."""
    hf = _probe_hf_router()
    selected = "hf" if hf["available"] else None
    model = hf["selected_model"] if selected else None
    return {
        "configured_provider": "hf",
        "selected_provider": selected,
        "model": model,
        "requested_model": hf["configured_model"],
        "base_url": hf["base_url"],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "deterministic_decoding": True,
        "endpoint_checks": {"hf": hf},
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
            f"- **Selected provider:** none — HF Router unavailable; requested "
            f"model `{provider.get('requested_model')}` at `{provider['base_url']}`."
        )
    lines.append(
        f"- **Decoding:** temperature = {provider['temperature']}, "
        f"max_tokens = {provider['max_tokens']}, stream = {provider['stream']}; "
        "one retry on empty/error responses; failed responses are counted "
        "separately and never mocked."
    )
    hf_check = provider["endpoint_checks"].get("hf", {})
    lines.append(
        f"- **Endpoint checks:** HF_API_KEY present="
        f"{hf_check.get('api_key_present')}, HF Router available="
        f"{hf_check.get('available')}."
    )
    for model, check in hf_check.get("model_checks", {}).items():
        detail = f", error: {check['error']}" if check.get("error") else ""
        lines.append(
            f"  - `{model}`: status={check.get('status')}, "
            f"available={check.get('available')}{detail}"
        )
    lines.append(
        f"- **Run status:** `{report['status']}`; generated at "
        f"`{report['generated_at']}` on branch `{report['environment']['branch']}` "
        f"(commit `{report['environment']['source_commit']}`)."
    )
    if report["status"] == "skipped_provider_unavailable":
        lines.append("")
        lines.append(
            "**Provider unavailable:** No live HF Router generation endpoint "
            "was available, so no answers were generated. Local Ollama fallback "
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
        "| Mode | Failed | Leaked value occurrences / checks | Context queries with PII | "
        "ROUGE-L F1 | Token F1 | Median latency (ms) | P95 latency (ms) | "
        "Mean retrieval+masking (ms) | Mean generation (ms) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mode in MODES:
        result = results[mode]
        phi = result["phi_in_answer"]
        exposure = result["provider_context_payload_exposure"]
        utility = result["answer_utility"]
        latency = result["latency"]
        lines.append(
            f"| {MODE_LABELS[mode]} | {result['failed_responses']} | "
            f"{phi['leaked_value_occurrences']} / {phi['present_value_checks']} | "
            f"{exposure['queries_with_any_pii']} / {result['total_queries']} | "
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
        "out of 300 planned queries per mode. When the provider is unavailable, "
        "no queries are dispatched and the 300 planned queries per mode are "
        "unserved (reported as 0 / 300 valid)."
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
        "Ollama fallback is disabled). The 300-query sample is 60 deterministic "
        "records, not all 120; retrieval misses are part of end-to-end utility; "
        "this is a synthetic English/Indian medical corpus and not a clinical "
        "deployment or compliance evaluation."
    )
    lines.append(
        "- **Reproduce:** `python3 benchmarks/run_llm_generation_eval.py` "
        "(requires a live provider; `.env` or environment variables supply "
        "the endpoint/model, and credentials are never written to artifacts)."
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
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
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
) -> List[Dict[str, Any]]:
    store, chunks, chunk_record_ids = (
        raw_index if mode in ("raw", "post_retrieval") else pre_index
    )
    results: List[Dict[str, Any]] = []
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

        answer, attempts, error = generate_with_retry(context, spec["question"])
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
    return results


def _unavailable_report(
    provider: Mapping[str, Any],
    query_count: int,
    selected_record_ids: Sequence[str],
    query_specs: Sequence[Mapping[str, Any]],
    started_at: str,
    build_seconds: Mapping[str, float],
) -> Dict[str, Any]:
    results = {}
    for mode in MODES:
        results[mode] = {
            "total_queries": query_count,
            "valid_responses": 0,
            "failed_responses": query_count,
            "valid_rate": 0.0,
            "phi_in_answer": {
                "leaked_queries": 0,
                "valid_answers": 0,
                "rate": None,
                "leaked_value_occurrences": 0,
                "present_value_checks": 0,
                "value_level_rate": None,
                "leaked_by_field": {},
            },
            "provider_context_payload_exposure": {
                "total_pii_values": 0,
                "mean_pii_values_per_query": None,
                "queries_with_any_pii": 0,
                "query_rate": None,
            },
            "answer_utility": {
                "rouge_l_f1_mean": None,
                "token_f1_mean": None,
                "by_query_type": {},
            },
            "latency": {
                "mean_end_to_end_ms_per_query": None,
                "median_end_to_end_ms_per_query": None,
                "p95_end_to_end_ms_per_query": None,
                "mean_retrieval_ms_per_query": None,
                "mean_generation_ms_per_query": None,
            },
            "per_query": [],
        }
    return _base_report(
        provider=provider,
        status="skipped_provider_unavailable",
        selected_record_ids=selected_record_ids,
        query_specs=query_specs,
        results=results,
        started_at=started_at,
        build_seconds=build_seconds,
        query_count=query_count,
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


def run_evaluation(
    *,
    output_dir: Path = REPORT_DIR,
    limit_queries: Optional[int] = None,
    resume: bool = False,
    checkpoint_path: Optional[Path] = DEFAULT_CHECKPOINT,
    update_sha: bool = True,
) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    socket.setdefaulttimeout(REQUEST_TIMEOUT_SECONDS)

    provider = preflight_provider()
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
        report = _unavailable_report(
            provider,
            query_count,
            selected_record_ids,
            specs,
            started_at,
            {},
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

    generator.LLM_PROVIDER = provider["selected_provider"]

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
    warmup_context = "Warmup context: Medical ID MRN1001."
    warmup_answer, _, warmup_error = generate_with_retry(
        warmup_context, "What is the MRN?", max_tokens=8
    )
    if warmup_error or not warmup_answer:
        provider["selected_provider"] = None
        provider["model"] = None
        provider["base_url"] = None
        provider["endpoint_checks"]["warmup_error"] = warmup_error
        report = _unavailable_report(
            provider,
            query_count,
            selected_record_ids,
            specs,
            started_at,
            {"raw": raw_seconds, "pre_embedding": pre_seconds},
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / JSON_NAME
        md_path = output_dir / MD_NAME
        _write_json(json_path, report)
        md_path.write_text(render_markdown(report), encoding="utf-8")
        if update_sha and output_dir.resolve() == REPORT_DIR.resolve() and limit_queries is None:
            update_sha256sums(SHA256SUMS_PATH, [json_path, md_path])
        print(
            f"Provider warm-up failed ({warmup_error}); wrote explicit "
            "skipped_provider_unavailable artifacts without mocking answers.",
            flush=True,
        )
        return report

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
    for mode in MODES:
        print(f"Running mode: {mode} ({query_count} queries)...", flush=True)
        mode_started = time.perf_counter()
        mode_results = _evaluate_mode(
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
        )
        results_by_mode[mode] = mode_results
        print(
            f"Finished mode: {mode} in {time.perf_counter() - mode_started:.2f}s",
            flush=True,
        )

    results = {}
    for mode in MODES:
        per_query = results_by_mode[mode]
        aggregate = aggregate_results(per_query, query_count)
        aggregate["label"] = MODE_LABELS[mode]
        aggregate["per_query"] = per_query
        results[mode] = aggregate

    valid_total = sum(result["valid_responses"] for result in results.values())
    total_attempts = query_count * len(MODES)
    status = "completed" if valid_total == total_attempts else "completed_with_provider_failures"
    report = _base_report(
        provider=provider,
        status=status,
        selected_record_ids=selected_record_ids,
        query_specs=specs,
        results=results,
        started_at=started_at,
        build_seconds={"raw": raw_seconds, "pre_embedding": pre_seconds},
        query_count=query_count,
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
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {md_path}", flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Checkpoint JSONL path (gitignored under .cache/).",
    )
    parser.add_argument(
        "--no-update-sha",
        action="store_true",
        help="Do not update reports/jisa_v2/SHA256SUMS.",
    )
    args = parser.parse_args(argv)
    report = run_evaluation(
        output_dir=Path(args.output_dir),
        limit_queries=args.limit_queries,
        resume=args.resume,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        update_sha=not args.no_update_sha,
    )
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
