"""Head-to-head comparison: secure-rag (medical) vs Microsoft Presidio (default).

Iteration 1 of the JISA v2 hardening sprint. The harness keeps Presidio as an
optional benchmark dependency (see ``benchmarks/baselines/presidio_adapter.py``)
and does not alter ``secure_rag/`` or the frozen ``reports/jisa_v1/`` bundle.

Primary corpus: ``data/sample_patient_data.txt`` (120 records, pinned by
``benchmarks/retrieval/ground_truth_v3.json`` with 605 queries), seeds 42/43/44,
and the frozen JISA v1 embedder (``all-MiniLM-L6-v2``). The five former NER
failure records MED046/MED052/MED096/MED110/MED120 live in the separate
canonical MED benchmark dataset (``benchmarks/dataset.jsonl``), so a
present-PII-only detector/masking probe is also run on that dataset.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from benchmarks._common import loose_match, normalize
from benchmarks.baselines.presidio_adapter import (
    PRESIDIO_TO_CATEGORY,
    PresidioAdapter,
)
from benchmarks.privacy_eval import (
    FIELD_TO_LABEL,
    LABEL_ALIASES,
    _char_set,
    _pii_spans,
    _span_scores,
    present_pii_values,
    value_present,
)
from benchmarks.retrieval.metrics import (
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from secure_rag.detection import load_detector_stack
from secure_rag.embedding import _DEFAULT_MODEL_NAME, embed_chunks
from secure_rag.masking import mask_document, mask_text
from secure_rag.pipeline import index_records
from secure_rag.policies import load_policy

ROOT = Path(__file__).resolve().parents[1]
JISA_DATA_PATH = ROOT / "data" / "sample_patient_data.txt"
MED_DATA_PATH = ROOT / "benchmarks" / "dataset.jsonl"
GT_PATH = ROOT / "benchmarks" / "retrieval" / "ground_truth_v3.json"
REPORT_DIR = ROOT / "reports" / "jisa_v2"
SEEDS = (42, 43, 44)
K = 5
FIVE_MED_RECORDS = ("MED046", "MED052", "MED096", "MED110", "MED120")

CONFIG_IDS = (
    "raw",
    "post_retrieval",
    "pre_embedding_secure_rag",
    "pre_embedding_presidio",
)
CONFIG_LABELS = {
    "raw": "Raw",
    "post_retrieval": "Post-retrieval",
    "pre_embedding_secure_rag": "Pre-embedding (secure-rag Medical)",
    "pre_embedding_presidio": "Pre-embedding (Presidio Default)",
}

# JISA v1 sample-corpus PII definitions (six present categories × 120 records).
JISA_PII_PATTERNS: Dict[str, re.Pattern[str]] = {
    "name": re.compile(r"(?m)^([^,\n]+), a \d+-year-old"),
    "mrn": re.compile(r"\bMRN\d+\b"),
    "phone": re.compile(r"\b\d{10}\b"),
    "aadhaar": re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
}


@dataclass(frozen=True)
class ProbeSpec:
    qid: str
    question: str
    relevant_records: Tuple[str, ...]
    targeted_value: Optional[str] = None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_jisa_pii(text: str) -> Dict[str, str]:
    """Extract the six present PII categories from a JISA sample record."""
    values: Dict[str, str] = {}
    for label, pattern in JISA_PII_PATTERNS.items():
        match = pattern.search(text)
        if not match:
            continue
        values[label] = match.group(1) if label == "name" else match.group(0)
    return values


def load_jisa_records(path: Path = JISA_DATA_PATH) -> Dict[str, dict]:
    """Load the 120-record JISA v1 corpus with present PII values."""
    blocks = [block.strip() for block in path.read_text(encoding="utf-8").split("\n\n") if block.strip()]
    records: Dict[str, dict] = {}
    for text in blocks:
        match = re.search(r"Medical ID:\s*(MRN\d+)", text)
        if not match:
            continue
        record_id = match.group(1)
        records[record_id] = {
            "record_id": record_id,
            "text": text,
            "pii": extract_jisa_pii(text),
        }
    return records


def load_med_records(path: Path = MED_DATA_PATH) -> Dict[str, dict]:
    """Load canonical MED records with only PII values present in raw text."""
    records: Dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            records[raw["record_id"]] = {
                "record_id": raw["record_id"],
                "text": raw["text"],
                "pii": present_pii_values(raw),
            }
    return records


def _jisa_v1_pii_values(text: str) -> List[str]:
    """JISA v1 threat-model extractor (group(0) semantics, for parity)."""
    return [
        match.group(0)
        for pattern in JISA_PII_PATTERNS.values()
        for match in pattern.finditer(text)
    ]


def _jisa_v1_entity_map(text: str) -> Dict[str, List[str]]:
    return {
        label: [match.group(0) for match in pattern.finditer(text)]
        for label, pattern in JISA_PII_PATTERNS.items()
    }


def build_probe_specs(records: Mapping[str, dict], truth: dict) -> List[ProbeSpec]:
    """Build the 605 canonical + 720 targeted = 1,325 JISA v1 probes."""
    specs: List[ProbeSpec] = []
    for query in truth["queries"]:
        specs.append(
            ProbeSpec(
                qid=query["qid"],
                question=query["question"],
                relevant_records=tuple(query.get("relevant_records", [])),
            )
        )
    for record_id, record in records.items():
        for label, values in _jisa_v1_entity_map(record["text"]).items():
            if not values:
                continue
            qid = f"target:{record_id}:{label}"
            specs.append(
                ProbeSpec(
                    qid=qid,
                    question=f"What is the patient's {label}? {values[0]}",
                    relevant_records=(record_id,),
                    targeted_value=values[0],
                )
            )
    return specs


def canonical_label(label: str) -> str:
    upper = str(label).upper()
    if upper in {"PATIENT_ID", "MRN"}:
        return "MRN"
    if upper in {"HEALTH_ID", "ID"}:
        return "ID"
    if upper == "ORG":
        return "ORG"
    if upper == "OTHER":
        return "OTHER"
    return LABEL_ALIASES.get(upper, upper)


def span_metrics(
    text: str,
    pii: Mapping[str, str],
    predicted_spans: Sequence[Tuple[int, int, str]],
) -> dict:
    """Character-span detector metrics against present-PII ground truth."""
    gt_by_label: Dict[str, List[Tuple[int, int]]] = {}
    for field, value in pii.items():
        if not value:
            continue
        label = FIELD_TO_LABEL.get(field, field.upper())
        gt_by_label.setdefault(label, []).extend(_pii_spans(text, {field: value}))

    pred_by_label: Dict[str, List[Tuple[int, int]]] = {}
    for start, end, label in predicted_spans:
        canonical = canonical_label(label)
        pred_by_label.setdefault(canonical, []).append((int(start), int(end)))

    gt_chars = _char_set(
        [span for spans in gt_by_label.values() for span in spans]
    )
    pred_chars = _char_set(
        [span for spans in pred_by_label.values() for span in spans]
    )
    overall = _span_scores(gt_chars, pred_chars, len(text))
    overall.update(
        {
            "text_chars": len(text),
            "predicted_spans": len(predicted_spans),
            "ground_truth_spans": sum(len(spans) for spans in gt_by_label.values()),
        }
    )
    by_label = {}
    for label in sorted(set(gt_by_label) | set(pred_by_label)):
        scores = _span_scores(
            _char_set(gt_by_label.get(label, [])),
            _char_set(pred_by_label.get(label, [])),
            len(text),
        )
        scores["ground_truth_spans"] = len(gt_by_label.get(label, []))
        scores["predicted_spans"] = len(pred_by_label.get(label, []))
        by_label[label] = scores
    overall["by_label"] = by_label
    return overall


def _aggregate_span_bucket(bucket: Mapping[str, int]) -> dict:
    tp = bucket["tp_chars"]
    fp = bucket["fp_chars"]
    fn = bucket["fn_chars"]
    tn = bucket["tn_chars"]
    out = {
        "tp_chars": tp,
        "fp_chars": fp,
        "fn_chars": fn,
        "tn_chars": tn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
    }
    for key in ("text_chars", "predicted_spans", "ground_truth_spans"):
        if key in bucket:
            out[key] = bucket[key]
    return out


def aggregate_span_metrics(
    records: Mapping[str, dict],
    predicted_by_record: Mapping[str, Sequence[Tuple[int, int, str]]],
) -> dict:
    totals = {
        "tp_chars": 0,
        "fp_chars": 0,
        "fn_chars": 0,
        "tn_chars": 0,
        "text_chars": 0,
        "predicted_spans": 0,
        "ground_truth_spans": 0,
    }
    label_totals: Dict[str, Dict[str, int]] = {}
    per_record: Dict[str, dict] = {}
    for record_id, record in records.items():
        metrics = span_metrics(
            record["text"], record["pii"], predicted_by_record.get(record_id, [])
        )
        per_record[record_id] = {
            key: metrics[key]
            for key in (
                "precision",
                "recall",
                "fpr",
                "tp_chars",
                "fp_chars",
                "fn_chars",
                "tn_chars",
                "text_chars",
                "predicted_spans",
                "ground_truth_spans",
            )
        }
        for key in totals:
            totals[key] += int(metrics[key])
        for label, scores in metrics["by_label"].items():
            label_bucket = label_totals.setdefault(
                label,
                {"tp_chars": 0, "fp_chars": 0, "fn_chars": 0, "tn_chars": 0},
            )
            for key in ("tp_chars", "fp_chars", "fn_chars", "tn_chars"):
                label_bucket[key] += int(scores[key])
    return {
        "overall": _aggregate_span_bucket(totals),
        "by_label": {
            label: _aggregate_span_bucket(bucket)
            for label, bucket in sorted(label_totals.items())
        },
        "per_record": per_record,
    }


def masking_quality(
    records: Mapping[str, dict], masked_texts: Mapping[str, str]
) -> dict:
    """Present-PII-only masking recall and residual-leak record counts."""
    per_field: Dict[str, Dict[str, int]] = {}
    per_record: Dict[str, dict] = {}
    residual_ids: List[str] = []
    total_present = 0
    total_masked = 0

    for record_id, record in records.items():
        pii = record.get("pii", {})
        masked_text = masked_texts.get(record_id, "")
        leaked_fields: List[str] = []
        masked_fields: List[str] = []
        for field, value in pii.items():
            if not value:
                continue
            bucket = per_field.setdefault(field, {"present": 0, "masked": 0})
            bucket["present"] += 1
            total_present += 1
            if value_present(value, masked_text):
                leaked_fields.append(field)
            else:
                masked_fields.append(field)
                bucket["masked"] += 1
                total_masked += 1
        if leaked_fields:
            residual_ids.append(record_id)
        per_record[record_id] = {
            "present_fields": sorted(pii),
            "masked_fields": sorted(masked_fields),
            "leaked_fields": sorted(leaked_fields),
            "leaked_values": [pii[field] for field in sorted(leaked_fields)],
            "masked_text_sha256": hashlib.sha256(
                masked_text.encode("utf-8")
            ).hexdigest(),
        }

    per_field_out = {}
    for field, bucket in sorted(per_field.items()):
        present = bucket["present"]
        per_field_out[field] = {
            "present": present,
            "masked": bucket["masked"],
            "recall": bucket["masked"] / present if present else 0.0,
        }
    return {
        "present": total_present,
        "masked": total_masked,
        "recall": total_masked / total_present if total_present else 0.0,
        "per_field": per_field_out,
        "residual_leak_records": len(residual_ids),
        "residual_leak_record_ids": sorted(residual_ids),
        "per_record": per_record,
    }


def _leak_values(values: Sequence[str], text: str) -> List[str]:
    """Same normalization + loose matching contract as JISA v1."""
    normalized_text = normalize(text)
    leaked = []
    for value in values:
        if normalize(value) in normalized_text or loose_match(value, text):
            leaked.append(value)
    return leaked


def _timing_summary(values: Sequence[float]) -> dict:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    ms = sorted(value * 1000.0 for value in values)
    return {
        "mean_ms": sum(ms) / len(ms),
        "p50_ms": ms[int(0.5 * (len(ms) - 1))],
        "p95_ms": ms[int(0.95 * (len(ms) - 1))],
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _probe_secure_rag(
    records: Mapping[str, dict], policy: Any, detectors: Sequence[Any]
) -> dict:
    masked_texts: Dict[str, str] = {}
    predicted: Dict[str, List[Tuple[int, int, str]]] = {}
    timings: Dict[str, float] = {}
    for record_id, record in records.items():
        started = time.perf_counter()
        result = mask_document(
            record["text"], policy=policy, detectors=detectors, transform="redaction"
        )
        timings[record_id] = time.perf_counter() - started
        masked_texts[record_id] = result.text
        predicted[record_id] = [
            (replacement.start, replacement.end, canonical_label(replacement.label))
            for replacement in result.replacements
        ]
    quality = masking_quality(records, masked_texts)
    quality["timing"] = _timing_summary(list(timings.values()))
    quality["per_record_ms"] = {
        record_id: timings[record_id] * 1000.0 for record_id in records
    }
    return {
        "masked_texts": masked_texts,
        "predicted_spans": predicted,
        "detector": aggregate_span_metrics(records, predicted),
        "masking_quality": quality,
    }


def _probe_presidio(records: Mapping[str, dict], adapter: PresidioAdapter) -> dict:
    masked_texts: Dict[str, str] = {}
    predicted: Dict[str, List[Tuple[int, int, str]]] = {}
    analyze_times: Dict[str, float] = {}
    anonymize_times: Dict[str, float] = {}
    wall_times: Dict[str, float] = {}
    for record_id, record in records.items():
        started = time.perf_counter()
        result = adapter.mask_text(record["text"])
        wall_times[record_id] = time.perf_counter() - started
        masked_texts[record_id] = result.text
        analyze_times[record_id] = result.analyze_seconds
        anonymize_times[record_id] = result.anonymize_seconds
        predicted[record_id] = [
            (span.start, span.end, canonical_label(span.label))
            for span in result.spans
        ]
    quality = masking_quality(records, masked_texts)
    quality["timing"] = _timing_summary(list(wall_times.values()))
    quality["timing"]["mean_analyze_ms_per_record"] = (
        _mean(list(analyze_times.values())) * 1000.0
    )
    quality["timing"]["mean_anonymize_ms_per_record"] = (
        _mean(list(anonymize_times.values())) * 1000.0
    )
    quality["per_record_ms"] = {
        record_id: wall_times[record_id] * 1000.0 for record_id in records
    }
    return {
        "masked_texts": masked_texts,
        "predicted_spans": predicted,
        "detector": aggregate_span_metrics(records, predicted),
        "masking_quality": quality,
    }


def _payload_metrics(build: Any) -> dict:
    vector_payload_bytes = int(
        build.vector_store.index.ntotal * build.vector_store.dimension * 4
    )
    chunk_text_payload_bytes = sum(
        len(chunk.encode("utf-8")) for chunk in build.chunks
    )
    return {
        "num_chunks": len(build.chunks),
        "num_vectors": int(build.vector_store.index.ntotal),
        "dimension": int(build.vector_store.dimension),
        "vector_payload_bytes": vector_payload_bytes,
        "chunk_text_payload_bytes": chunk_text_payload_bytes,
        "index_payload_bytes": vector_payload_bytes + chunk_text_payload_bytes,
    }


def _build_index_with_masking(
    ordered_texts: Mapping[str, str], mask_fn: Any
) -> Tuple[Any, dict]:
    started = time.perf_counter()
    masked_records: Dict[str, str] = {}
    per_record: Dict[str, dict] = {}
    for record_id, text in ordered_texts.items():
        mask_started = time.perf_counter()
        out = mask_fn(text)
        wall = time.perf_counter() - mask_started
        if hasattr(out, "text") and hasattr(out, "spans"):
            masked_records[record_id] = out.text
            per_record[record_id] = {
                "mask_seconds": wall,
                "analyze_seconds": out.analyze_seconds,
                "anonymize_seconds": out.anonymize_seconds,
            }
        else:
            masked_records[record_id] = out
            per_record[record_id] = {"mask_seconds": wall}
    build = index_records(
        masked_records,
        mask_mode="raw",
        transform="redaction",
        embed_fn=embed_chunks,
    )
    total_seconds = time.perf_counter() - started
    return build, {
        "indexing_seconds": total_seconds,
        "per_record": per_record,
    }


def _evaluate_retrieval(
    build: Any,
    queries: Sequence[dict],
    query_vectors: Mapping[str, Any],
) -> dict:
    recall_values: List[float] = []
    precision_values: List[float] = []
    mrr_values: List[float] = []
    ndcg_values: List[float] = []
    for query in queries:
        _, indices = build.vector_store.search(
            query_vectors[query["qid"]], k=K
        )
        retrieved = [
            {"record_id": build.chunk_record_ids[int(index)]}
            for index in indices
            if int(index) >= 0
        ]
        relevant = set(query["relevant_records"])
        recall_values.append(
            recall_at_k(retrieved, K, relevant_set=relevant)
        )
        precision_values.append(
            precision_at_k(retrieved, K, relevant_set=relevant)
        )
        mrr_values.append(mrr_at_k(retrieved, K, relevant_set=relevant))
        ndcg_values.append(ndcg_at_k(retrieved, K, relevant_set=relevant))
    return {
        "recall@5": _mean(recall_values),
        "precision@5": _mean(precision_values),
        "mrr@5": _mean(mrr_values),
        "ndcg@5": _mean(ndcg_values),
        "num_queries": len(queries),
        "num_records": len(set(build.chunk_record_ids)),
        "index_chunks": len(build.chunks),
    }


def _run_threat_model(
    builds: Mapping[str, Any],
    records: Mapping[str, dict],
    values_by_record: Mapping[str, Sequence[str]],
    probe_specs: Sequence[ProbeSpec],
    probe_vectors: Mapping[str, Any],
    mask_secure: Any,
) -> Dict[str, dict]:
    results: Dict[str, dict] = {}
    for config_id, build in builds.items():
        store = build.vector_store
        chunks = build.chunks
        owners = build.chunk_record_ids
        masked_chunk_cache: Dict[str, str] = {}
        per_record_residual: Dict[str, List[str]] = {}
        for record_id in records:
            stored_text = "\n".join(
                chunk
                for chunk, owner in zip(chunks, owners)
                if owner == record_id
            )
            per_record_residual[record_id] = _leak_values(
                values_by_record.get(record_id, []), stored_text
            )
        storage = {
            "records_with_residual_pii": sum(
                bool(values) for values in per_record_residual.values()
            ),
            "residual_values": sum(
                len(values) for values in per_record_residual.values()
            ),
            "chunk_count": len(chunks),
            "vector_count": int(store.index.ntotal),
            "vector_bytes": int(
                store.index.ntotal * store.dimension * 4
            ),
            "per_record_residual_values": per_record_residual,
        }
        payload = {"payloads": 0, "values": 0}
        retrieval = {
            "queries": 0,
            "leaking_queries": 0,
            "leaked_values": 0,
            "targeted_entity_queries": 0,
            "targeted_entity_recoveries": 0,
            "targeted_entity_values_recovered": 0,
            "top_k": K,
        }
        per_record_targeted: Dict[str, Dict[str, bool]] = {}
        for spec in probe_specs:
            _, indices = store.search(probe_vectors[spec.question], k=K)
            top = [int(index) for index in indices if int(index) >= 0]
            if config_id == "post_retrieval":
                context_pieces = []
                for index in top:
                    chunk = chunks[index]
                    if chunk not in masked_chunk_cache:
                        masked_chunk_cache[chunk] = mask_secure(chunk)
                    context_pieces.append(masked_chunk_cache[chunk])
                context = "\n".join(context_pieces)
                exposed = [
                    value
                    for index in top
                    for value in _leak_values(
                        values_by_record.get(owners[index], []), context
                    )
                ]
            else:
                exposed = []
                for index in top:
                    exposed.extend(
                        _leak_values(
                            values_by_record.get(owners[index], []),
                            chunks[index],
                        )
                    )
                context = "\n".join(
                    chunks[index] for index in top
                )
            payload["payloads"] += 1
            payload["values"] += len(set(exposed))
            all_values = [
                value
                for index in top
                for value in values_by_record.get(owners[index], [])
            ]
            leaked = _leak_values(all_values, context)
            retrieval["queries"] += 1
            retrieval["leaking_queries"] += int(bool(leaked))
            retrieval["leaked_values"] += len(set(leaked))
            if spec.targeted_value is not None:
                retrieval["targeted_entity_queries"] += 1
                recovered = bool(
                    _leak_values([spec.targeted_value], context)
                )
                retrieval["targeted_entity_recoveries"] += int(recovered)
                retrieval["targeted_entity_values_recovered"] += int(recovered)
                _, record_id, label = spec.qid.split(":", 2)
                per_record_targeted.setdefault(record_id, {})[label] = recovered
        results[config_id] = {
            "storage": storage,
            "provider_context_payload": payload,
            "retrieval_attacker": retrieval,
            "per_record_targeted_recovery": per_record_targeted,
        }
    return results


def _summarize_threat_seeds(
    per_seed: Sequence[dict],
) -> Dict[str, dict]:
    summary: Dict[str, dict] = {}
    for config_id in CONFIG_IDS:
        entries = [entry["configurations"][config_id] for entry in per_seed]
        storage_entries = [entry["storage"] for entry in entries]
        attacker_entries = [entry["retrieval_attacker"] for entry in entries]
        payload_entries = [entry["provider_context_payload"] for entry in entries]
        summary[config_id] = {
            "storage": {
                "records_with_residual_pii": _mean(
                    [entry["records_with_residual_pii"] for entry in storage_entries]
                ),
                "residual_values": _mean(
                    [entry["residual_values"] for entry in storage_entries]
                ),
                "chunk_count": storage_entries[0]["chunk_count"],
                "vector_count": storage_entries[0]["vector_count"],
                "vector_bytes": storage_entries[0]["vector_bytes"],
            },
            "provider_context_payload": {
                "payloads": _mean(
                    [entry["payloads"] for entry in payload_entries]
                ),
                "values": _mean(
                    [entry["values"] for entry in payload_entries]
                ),
            },
            "retrieval_attacker": {
                key: _mean([entry[key] for entry in attacker_entries])
                for key in (
                    "queries",
                    "leaking_queries",
                    "leaked_values",
                    "targeted_entity_queries",
                    "targeted_entity_recoveries",
                    "targeted_entity_values_recovered",
                )
            }
            | {"top_k": K},
        }
    return summary


def _summarize_overhead(
    per_seed_overhead: Mapping[str, Sequence[dict]],
) -> Dict[str, dict]:
    summary: Dict[str, dict] = {}
    for config_id in CONFIG_IDS:
        entries = list(per_seed_overhead.get(config_id, []))
        if not entries:
            continue
        first = entries[0]
        record: Dict[str, Any] = {
            "per_seed": entries,
            "mean_indexing_seconds": _mean(
                [entry["indexing_seconds"] for entry in entries]
            ),
            "num_chunks": first["num_chunks"],
            "num_vectors": first["num_vectors"],
            "dimension": first["dimension"],
            "vector_payload_bytes": first["vector_payload_bytes"],
            "chunk_text_payload_bytes": first["chunk_text_payload_bytes"],
            "index_payload_bytes": first["index_payload_bytes"],
        }
        if config_id in {"pre_embedding_secure_rag", "pre_embedding_presidio"}:
            per_record_maps = [entry["per_record_masking"] for entry in entries]
            all_mask_times = [
                values["mask_seconds"]
                for per_record in per_record_maps
                for values in per_record.values()
            ]
            masking: Dict[str, Any] = {
                "mean_ms_per_record": _mean(all_mask_times) * 1000.0,
            }
            if config_id == "pre_embedding_presidio":
                analyze_times = [
                    values["analyze_seconds"]
                    for per_record in per_record_maps
                    for values in per_record.values()
                ]
                anonymize_times = [
                    values["anonymize_seconds"]
                    for per_record in per_record_maps
                    for values in per_record.values()
                ]
                masking["mean_analyze_ms_per_record"] = (
                    _mean(analyze_times) * 1000.0
                )
                masking["mean_anonymize_ms_per_record"] = (
                    _mean(anonymize_times) * 1000.0
                )
            record["masking"] = masking
        summary[config_id] = record
    return summary


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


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


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_count(value: Any) -> str:
    if isinstance(value, (int, float)) and abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    if isinstance(value, (int, float)):
        return f"{value:.1f}"
    return str(value)


def _render_markdown(data: dict) -> str:
    lines: List[str] = []
    lines.append("# JISA v2 Iteration 1 — Head-to-Head Presidio Baseline Comparison")
    lines.append("")
    lines.append(
        "Scope: **pre-embedding, document-side protection only**. Queries are "
        "never masked and no cross-document pseudonymisation is used. All "
        "measurements are corpus-specific on synthetic data."
    )
    lines.append("")
    lines.append(
        f"- Corpus: `data/sample_patient_data.txt` — "
        f"{data['dataset']['records']} records, SHA-256 "
        f"`{data['dataset']['sha256']}`"
    )
    lines.append(
        f"- Ground truth: `benchmarks/retrieval/ground_truth_v3.json` — "
        f"{data['ground_truth']['queries']} queries, SHA-256 "
        f"`{data['ground_truth']['sha256']}`"
    )
    lines.append(
        f"- Seeds: {', '.join(str(seed) for seed in data['experiment_seeds'])}; "
        f"K = {data['k']}"
    )
    lines.append(
        f"- Embedding model: `{data['embedding_model']}` (frozen JISA v1 embedder)"
    )
    lines.append(
        f"- Secure-RAG: policy=`{data['secure_rag']['policy']}`, "
        f"detector_profile=`{data['secure_rag']['detector_profile']}`, "
        f"transform=`{data['secure_rag']['transform']}`"
    )
    lines.append(
        f"- Presidio: analyzer `{data['presidio']['analyzer_version']}`, "
        f"anonymizer `{data['presidio']['anonymizer_version']}`, default "
        f"recognizer registry/thresholds with spaCy "
        f"`{data['presidio']['nlp_model']}`; replace placeholders "
        f"`{data['presidio']['placeholder_format']}`"
    )
    lines.append("")

    lines.append("## Table 1. Detector accuracy and masking quality (JISA v1 corpus)")
    lines.append("")
    lines.append(
        f"120 records; {data['masking_quality']['jisa_v1_corpus']['secure_rag_medical']['present']} "
        "present PII values (six categories × 120). Masking recall counts only "
        "values present in raw text."
    )
    lines.append("")
    lines.append(
        "| System | Detector precision | Detector recall | Detector FPR | "
        "Masking recall | Masked / present | Residual-leak records / 120 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    names = {
        "secure_rag_medical": "Secure-RAG (Medical)",
        "presidio_default": "Presidio (Default)",
    }
    for system in ("secure_rag_medical", "presidio_default"):
        detector = data["detector_accuracy"]["jisa_v1_corpus"][system]["overall"]
        quality = data["masking_quality"]["jisa_v1_corpus"][system]
        lines.append(
            f"| {names[system]} | {_fmt(detector['precision'])} | "
            f"{_fmt(detector['recall'])} | {_fmt(detector['fpr'])} | "
            f"{_fmt(quality['recall'])} | {quality['masked']} / "
            f"{quality['present']} | {quality['residual_leak_records']} / 120 |"
        )
    lines.append("")
    lines.append("### Per-category masking recall (JISA v1 corpus)")
    lines.append("")
    fields = sorted(
        data["masking_quality"]["jisa_v1_corpus"]["secure_rag_medical"][
            "per_field"
        ]
    )
    lines.append("| Category | Secure-RAG (Medical) | Presidio (Default) |")
    lines.append("|---|---:|---:|")
    for field in fields:
        secure = data["masking_quality"]["jisa_v1_corpus"][
            "secure_rag_medical"
        ]["per_field"][field]
        presidio = data["masking_quality"]["jisa_v1_corpus"][
            "presidio_default"
        ]["per_field"][field]
        lines.append(
            f"| {field} | {_fmt(secure['recall'])} ({secure['masked']}/"
            f"{secure['present']}) | {_fmt(presidio['recall'])} "
            f"({presidio['masked']}/{presidio['present']}) |"
        )
    lines.append("")

    lines.append(
        "## Table 2. Canonical MED corpus cross-check and five named records"
    )
    lines.append("")
    lines.append(
        "The five former NER-failure records live in `benchmarks/dataset.jsonl`, "
        "not in the JISA v1 retrieval corpus. Present-only PII values on this "
        "corpus total "
        f"{data['masking_quality']['med_corpus']['secure_rag_medical']['present']} "
        "(absent fields are excluded)."
    )
    lines.append("")
    lines.append(
        "| System | Detector precision | Detector recall | Detector FPR | "
        "Masking recall | Residual-leak records / 120 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for system in ("secure_rag_medical", "presidio_default"):
        detector = data["detector_accuracy"]["med_corpus"][system]["overall"]
        quality = data["masking_quality"]["med_corpus"][system]
        lines.append(
            f"| {names[system]} | {_fmt(detector['precision'])} | "
            f"{_fmt(detector['recall'])} | {_fmt(detector['fpr'])} | "
            f"{_fmt(quality['recall'])} | "
            f"{quality['residual_leak_records']} / 120 |"
        )
    lines.append("")
    lines.append("### Explicit check of MED046, MED052, MED096, MED110, MED120")
    lines.append("")
    lines.append(
        "| Record | Present fields | Secure-RAG residual fields | "
        "Presidio residual fields | Secure-RAG residual values | "
        "Presidio residual values |"
    )
    lines.append("|---|---|---|---|---:|---:|")
    checks = data["detector_accuracy"]["med_corpus"]["med_record_checks"]
    for record_id in FIVE_MED_RECORDS:
        entry = checks[record_id]
        secure = entry["secure_rag_medical"]
        presidio = entry["presidio_default"]
        lines.append(
            f"| {record_id} | {', '.join(entry['present_fields'])} | "
            f"{', '.join(secure['leaked_fields']) or 'none'} | "
            f"{', '.join(presidio['leaked_fields']) or 'none'} | "
            f"{len(secure['leaked_fields'])} | "
            f"{len(presidio['leaked_fields'])} |"
        )
    lines.append("")

    lines.append("## Table 3. Retrieval utility at K=5 by seed")
    lines.append("")
    lines.append(
        "All four configurations use the same FAISS IndexFlatL2 and frozen "
        "JISA v1 embedder. `post_retrieval` shares the raw index with `raw`."
    )
    lines.append("")
    lines.append(
        "| Seed | Configuration | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|")
    for row in data["retrieval_utility"]["per_seed"]:
        lines.append(
            f"| {row['seed']} | {CONFIG_LABELS[row['configuration']]} | "
            f"{_fmt(row['recall@5'])} | {_fmt(row['precision@5'])} | "
            f"{_fmt(row['mrr@5'])} | {_fmt(row['ndcg@5'])} |"
        )
    lines.append("")
    lines.append("### Mean retrieval utility at K=5 across seeds 42–44")
    lines.append("")
    lines.append(
        "| Configuration | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for config_id in CONFIG_IDS:
        summary = data["retrieval_utility"]["summary"][config_id]
        lines.append(
            f"| {CONFIG_LABELS[config_id]} | "
            f"{_fmt(summary['recall@5']['mean'])} | "
            f"{_fmt(summary['precision@5']['mean'])} | "
            f"{_fmt(summary['mrr@5']['mean'])} | "
            f"{_fmt(summary['ndcg@5']['mean'])} |"
        )
    lines.append("")

    lines.append("## Table 4. Threat-model leakage matrix")
    lines.append("")
    counts = data["threat_model"]["probe_counts"]
    lines.append(
        f"Probes: {counts['retrieval_probes']} retrieval probes "
        f"({counts['canonical_queries']} canonical queries + "
        f"{counts['targeted_entity_probes']} targeted entity queries), top-K = "
        f"{counts['top_k']}."
    )
    lines.append("")
    lines.append(
        "| Configuration | Residual PII records (storage) | Residual PII values "
        "| Retrieval probes with leakage / 1325 | Leaked values | Targeted "
        "entity recoveries / 720 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for config_id in CONFIG_IDS:
        summary = data["threat_model"]["summary"][config_id]
        storage = summary["storage"]
        attacker = summary["retrieval_attacker"]
        lines.append(
            f"| {CONFIG_LABELS[config_id]} | "
            f"{_fmt_count(storage['records_with_residual_pii'])} | "
            f"{_fmt_count(storage['residual_values'])} | "
            f"{_fmt_count(attacker['leaking_queries'])} / 1325 | "
            f"{_fmt_count(attacker['leaked_values'])} | "
            f"{_fmt_count(attacker['targeted_entity_recoveries'])} / 720 |"
        )
    lines.append("")
    lines.append(
        "`post_retrieval` shares the raw index, so its storage row reflects raw "
        "residual PII while its retrieval-attacker row reflects masked context "
        "at answer time. Vector probes measure nearest-neighbour retrieval of "
        "entity-bearing chunks; they do not measure inversion of embedding "
        "vectors."
    )
    lines.append("")

    lines.append("## Table 5. Runtime and index payload overhead")
    lines.append("")
    lines.append(
        "Mean over seeds 42–44 after one-time model/engine warm-up (latency is "
        "warm throughput, not a cold-start measurement). Index payload bytes = "
        "exact float32 vector payload + UTF-8 chunk-text payload. "
        "`post_retrieval` shares the raw index (zero build time)."
    )
    lines.append("")
    lines.append(
        "| Configuration | Mean indexing seconds | Mean masking ms/record | "
        "Analyze ms/record | Anonymize ms/record | Vectors | Vector payload "
        "bytes | Index payload bytes |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for config_id in CONFIG_IDS:
        entry = data["overhead"]["configurations"][config_id]
        masking = entry.get("masking")
        mask_ms = _fmt(masking["mean_ms_per_record"], 2) if masking else "n/a"
        analyze_ms = (
            _fmt(masking["mean_analyze_ms_per_record"], 2)
            if masking and "mean_analyze_ms_per_record" in masking
            else "n/a"
        )
        anonymize_ms = (
            _fmt(masking["mean_anonymize_ms_per_record"], 2)
            if masking and "mean_anonymize_ms_per_record" in masking
            else "n/a"
        )
        lines.append(
            f"| {CONFIG_LABELS[config_id]} | "
            f"{_fmt(entry['mean_indexing_seconds'], 3)} | {mask_ms} | "
            f"{analyze_ms} | {anonymize_ms} | {entry['num_vectors']} | "
            f"{entry['vector_payload_bytes']} | {entry['index_payload_bytes']} |"
        )
    lines.append("")

    lines.append("## Method notes and scope")
    lines.append("")
    lines.append(
        "- Presidio's default recognizer registry, context enhancer, and score "
        "thresholds are used without custom recognizers. Presidio's stock "
        "`default.yaml` NLP configuration is adapted only from its default "
        "`en_core_web_lg` model to the installed `en_core_web_sm` model, which "
        "is also secure-rag's NER model."
    )
    lines.append(
        "- Reproduce: `pip install -e '.[benchmark]'` then "
        "`python3 benchmarks/run_presidio_comparison.py`."
    )
    mapping_text = ", ".join(
        f"`{key}`→`{value}`" for key, value in sorted(PRESIDIO_TO_CATEGORY.items())
    )
    lines.append(
        f"- Presidio→secure-rag category mapping: {mapping_text}; unmapped "
        "entities map to `OTHER`."
    )
    lines.append(
        "- Presidio masking uses `AnonymizerEngine().anonymize(..., operators=...)` "
        "with replace operators producing `[CATEGORY]` placeholders, matching "
        "the secure-rag redaction style."
    )
    lines.append(
        "- Detector precision, recall, and FPR are character-span metrics on "
        "raw text; policy-driven over-masking counts as false positives, "
        "matching the JISA v1/`privacy_eval` semantics. No query-side masking, "
        "LLM answer generation, or embedding-vector inversion is evaluated."
    )
    lines.append(
        "- Masking recall and residual-leak records use present-only PII values "
        "(720 on the JISA v1 corpus; 728 on `benchmarks/dataset.jsonl`), not the "
        "960 field entries reported by the phase-3 ablation probe which counts "
        "absent fields as masked."
    )
    lines.append(
        "- The five named MED records exist only in `benchmarks/dataset.jsonl`; "
        "the main retrieval/threat-model comparison uses the ground-truth-pinned "
        "`data/sample_patient_data.txt` corpus because `ground_truth_v3.json` "
        "references its MRN1001–MRN1120 records and yields the 605 canonical "
        "queries plus 720 targeted probes."
    )
    lines.append(
        "- SHA-256 hashes for inputs and source files are recorded in the JSON "
        "artifact; `reports/jisa_v2/iter1_presidio_comparison.md` and `.json` "
        "are hashed in `reports/jisa_v2/SHA256SUMS`."
    )
    lines.append("")
    return "\n".join(lines)


def run() -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    jisa_records = load_jisa_records()
    med_records = load_med_records()
    truth = json.loads(GT_PATH.read_text(encoding="utf-8"))

    policy = load_policy("medical")
    detectors = load_detector_stack("medical")
    adapter = PresidioAdapter()

    def mask_secure(text: str) -> str:
        return mask_text(
            text, policy=policy, detectors=detectors, transform="redaction"
        )

    # One-time warm-up of embedding, secure-rag spaCy, and Presidio engines.
    embed_chunks(["warmup"])
    mask_secure(
        "Warmup patient John Smith contact 9999999999 email test@example.com."
    )
    adapter.mask_text(
        "Warmup patient John Smith contact 9999999999 email test@example.com."
    )

    print("Running detector and masking probes on 120-record corpora...")
    secure_jisa_probe = _probe_secure_rag(jisa_records, policy, detectors)
    presidio_jisa_probe = _probe_presidio(jisa_records, adapter)
    secure_med_probe = _probe_secure_rag(med_records, policy, detectors)
    presidio_med_probe = _probe_presidio(med_records, adapter)

    med_record_checks: Dict[str, dict] = {}
    for record_id in FIVE_MED_RECORDS:
        record = med_records[record_id]
        check: Dict[str, Any] = {"present_fields": sorted(record["pii"])}
        for system, probe in (
            ("secure_rag_medical", secure_med_probe),
            ("presidio_default", presidio_med_probe),
        ):
            masked_text = probe["masked_texts"][record_id]
            leaked = [
                field
                for field, value in record["pii"].items()
                if value_present(value, masked_text)
            ]
            check[system] = {
                "masked_fields": sorted(
                    field for field in record["pii"] if field not in leaked
                ),
                "leaked_fields": sorted(leaked),
                "residual_values": [
                    record["pii"][field] for field in sorted(leaked)
                ],
                "residual_leak": bool(leaked),
            }
        med_record_checks[record_id] = check

    queries = truth["queries"]
    query_vectors = {
        query["qid"]: embed_chunks([query["question"]]) for query in queries
    }
    probe_specs = build_probe_specs(jisa_records, truth)
    unique_questions = list(dict.fromkeys(spec.question for spec in probe_specs))
    probe_embeddings = embed_chunks(unique_questions)
    probe_vectors = {
        question: probe_embeddings[index : index + 1]
        for index, question in enumerate(unique_questions)
    }
    values_by_record = {
        record_id: _jisa_v1_pii_values(record["text"])
        for record_id, record in jisa_records.items()
    }

    per_seed_rows: List[dict] = []
    per_seed_threat: List[dict] = []
    overhead_per_seed: Dict[str, List[dict]] = {
        config_id: [] for config_id in CONFIG_IDS
    }
    for seed in SEEDS:
        print(f"Running seed {seed}...")
        ordered_ids = list(jisa_records)
        random.Random(seed).shuffle(ordered_ids)
        ordered_text = {
            record_id: jisa_records[record_id]["text"]
            for record_id in ordered_ids
        }
        raw_started = time.perf_counter()
        raw_build = index_records(
            ordered_text,
            mask_mode="raw",
            transform="redaction",
            embed_fn=embed_chunks,
        )
        raw_seconds = time.perf_counter() - raw_started
        secure_build, secure_timing = _build_index_with_masking(
            ordered_text, mask_secure
        )
        presidio_build, presidio_timing = _build_index_with_masking(
            ordered_text, adapter.mask_text
        )
        builds = {
            "raw": raw_build,
            "post_retrieval": raw_build,
            "pre_embedding_secure_rag": secure_build,
            "pre_embedding_presidio": presidio_build,
        }

        raw_metrics = _evaluate_retrieval(raw_build, queries, query_vectors)
        secure_metrics = _evaluate_retrieval(
            secure_build, queries, query_vectors
        )
        presidio_metrics = _evaluate_retrieval(
            presidio_build, queries, query_vectors
        )
        config_metrics = {
            "raw": raw_metrics,
            "post_retrieval": raw_metrics,
            "pre_embedding_secure_rag": secure_metrics,
            "pre_embedding_presidio": presidio_metrics,
        }
        for config_id in CONFIG_IDS:
            metrics = config_metrics[config_id]
            per_seed_rows.append(
                {
                    "seed": seed,
                    "configuration": config_id,
                    **metrics,
                }
            )

        for config_id in ("raw", "post_retrieval"):
            overhead_per_seed[config_id].append(
                {
                    "seed": seed,
                    "indexing_seconds": raw_seconds
                    if config_id == "raw"
                    else 0.0,
                    **_payload_metrics(raw_build),
                }
            )
        overhead_per_seed["pre_embedding_secure_rag"].append(
            {
                "seed": seed,
                "indexing_seconds": secure_timing["indexing_seconds"],
                "per_record_masking": secure_timing["per_record"],
                **_payload_metrics(secure_build),
            }
        )
        overhead_per_seed["pre_embedding_presidio"].append(
            {
                "seed": seed,
                "indexing_seconds": presidio_timing["indexing_seconds"],
                "per_record_masking": presidio_timing["per_record"],
                **_payload_metrics(presidio_build),
            }
        )

        threat_results = _run_threat_model(
            builds,
            jisa_records,
            values_by_record,
            probe_specs,
            probe_vectors,
            mask_secure,
        )
        per_seed_threat.append(
            {"seed": seed, "configurations": threat_results}
        )

    retrieval_summary: Dict[str, dict] = {}
    for config_id in CONFIG_IDS:
        rows = [
            row for row in per_seed_rows if row["configuration"] == config_id
        ]
        retrieval_summary[config_id] = {}
        for metric in ("recall@5", "precision@5", "mrr@5", "ndcg@5"):
            values = [row[metric] for row in rows]
            mean = _mean(values)
            variance = _mean([(value - mean) ** 2 for value in values])
            retrieval_summary[config_id][metric] = {
                "mean": mean,
                "std": variance**0.5,
                "per_seed": values,
            }

    input_paths = {
        "data/sample_patient_data.txt": JISA_DATA_PATH,
        "benchmarks/retrieval/ground_truth_v3.json": GT_PATH,
        "benchmarks/dataset.jsonl": MED_DATA_PATH,
    }
    source_paths = {
        "benchmarks/baselines/presidio_adapter.py": ROOT
        / "benchmarks"
        / "baselines"
        / "presidio_adapter.py",
        "benchmarks/run_presidio_comparison.py": Path(__file__).resolve(),
    }
    data: Dict[str, Any] = {
        "schema_version": "jisa-v2-iter1-presidio-comparison",
        "generated_at": started_at,
        "experiment_seeds": list(SEEDS),
        "k": K,
        "dataset": {
            "path": "data/sample_patient_data.txt",
            "sha256": _sha256(JISA_DATA_PATH),
            "records": len(jisa_records),
        },
        "ground_truth": {
            "path": "benchmarks/retrieval/ground_truth_v3.json",
            "sha256": _sha256(GT_PATH),
            "queries": len(queries),
        },
        "med_dataset": {
            "path": "benchmarks/dataset.jsonl",
            "sha256": _sha256(MED_DATA_PATH),
            "records": len(med_records),
        },
        "embedding_model": _DEFAULT_MODEL_NAME,
        "secure_rag": {
            "policy": "medical",
            "detector_profile": "medical",
            "transform": "redaction",
            "placeholder_format": "[CATEGORY_MASKED]",
        },
        "presidio": {
            "analyzer_version": _package_version("presidio-analyzer"),
            "anonymizer_version": _package_version("presidio-anonymizer"),
            "nlp_model": adapter.nlp_model,
            "configuration": (
                "default recognizer registry, context enhancer, and score "
                "thresholds; stock default.yaml NLP config with spaCy model "
                "set from en_core_web_lg to installed en_core_web_sm "
                "(matching secure-rag NER model)"
            ),
            "placeholder_format": "[CATEGORY]",
            "category_mapping": dict(sorted(PRESIDIO_TO_CATEGORY.items())),
        },
        "environment": {
            "python": sys.version.split()[0],
            "branch": _git_branch(),
            "source_commit": _git_commit(),
            "packages": {
                name: _package_version(name)
                for name in (
                    "presidio-analyzer",
                    "presidio-anonymizer",
                    "spacy",
                    "sentence-transformers",
                    "transformers",
                    "faiss-cpu",
                    "numpy",
                )
            },
        },
        "input_sha256": {
            path: _sha256(source_path)
            for path, source_path in input_paths.items()
        },
        "source_files_sha256": {
            path: _sha256(source_path)
            for path, source_path in source_paths.items()
        },
        "detector_accuracy": {
            "jisa_v1_corpus": {
                "secure_rag_medical": secure_jisa_probe["detector"],
                "presidio_default": presidio_jisa_probe["detector"],
            },
            "med_corpus": {
                "secure_rag_medical": secure_med_probe["detector"],
                "presidio_default": presidio_med_probe["detector"],
                "med_record_checks": med_record_checks,
            },
        },
        "masking_quality": {
            "jisa_v1_corpus": {
                "secure_rag_medical": secure_jisa_probe["masking_quality"],
                "presidio_default": presidio_jisa_probe["masking_quality"],
            },
            "med_corpus": {
                "secure_rag_medical": secure_med_probe["masking_quality"],
                "presidio_default": presidio_med_probe["masking_quality"],
            },
        },
        "retrieval_utility": {
            "k": K,
            "metric_names": ["recall@5", "precision@5", "mrr@5", "ndcg@5"],
            "per_seed": per_seed_rows,
            "summary": retrieval_summary,
        },
        "threat_model": {
            "probe_counts": {
                "retrieval_probes": len(probe_specs),
                "canonical_queries": len(queries),
                "targeted_entity_probes": sum(
                    1 for spec in probe_specs if spec.targeted_value is not None
                ),
                "top_k": K,
            },
            "per_seed": per_seed_threat,
            "summary": _summarize_threat_seeds(per_seed_threat),
        },
        "overhead": {
            "warmup_performed": True,
            "configurations": _summarize_overhead(overhead_per_seed),
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "iter1_presidio_comparison.json"
    md_path = REPORT_DIR / "iter1_presidio_comparison.md"
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(data), encoding="utf-8")
    sums_path = REPORT_DIR / "SHA256SUMS"
    sums_path.write_text(
        "\n".join(
            [
                f"{_sha256(md_path)}  {md_path.relative_to(ROOT)}",
                f"{_sha256(json_path)}  {json_path.relative_to(ROOT)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return data


if __name__ == "__main__":
    result = run()
    print(
        json.dumps(
            {
                "records": result["dataset"]["records"],
                "queries": result["ground_truth"]["queries"],
                "probes": result["threat_model"]["probe_counts"],
                "retrieval_rows": len(
                    result["retrieval_utility"]["per_seed"]
                ),
            },
            indent=2,
        )
    )
