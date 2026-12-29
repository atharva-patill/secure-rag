#!/usr/bin/env python3
"""JISA v2 Iteration 2: zero-shot out-of-distribution (OOD) comparison.

Evaluates three frozen, zero-tuned masking configurations on a deterministic
400-record subset of the MIT-licensed Microsoft Presidio Research synthetic
English PII corpus (presidio-research ``data/synth_dataset_v2.json``):

- Secure-RAG (Hybrid): general-purpose detector profile + default policy
- Secure-RAG (Medical): production medical detector profile + medical policy
- Presidio (Default): default Presidio analyzer/anonymizer with spaCy
  ``en_core_web_sm``

The downloaded source dataset is cached locally under ``.cache/jisa_v2/``
(gitignored) and verified against a pinned SHA-256. Only this script, a small
provenance manifest, and aggregate reports are committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from benchmarks._common import loose_match, normalize
from benchmarks.baselines.presidio_adapter import PresidioAdapter
from secure_rag.detection import load_detector_stack
from secure_rag.masking import mask_document
from secure_rag.policies import load_policy

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "jisa_v2"
DEFAULT_CACHE_PATH = ROOT / ".cache" / "jisa_v2" / "synth_dataset_v2.json"

SOURCE_REPOSITORY = "data-privacy-stack/presidio-research"
SOURCE_UPSTREAM_REPOSITORY = "microsoft/presidio-research"
SOURCE_REVISION = "2431f15b73607b0018f1dd13b1c03c6432e830d4"
SOURCE_FILE = "data/synth_dataset_v2.json"
SOURCE_URL = (
    f"https://raw.githubusercontent.com/{SOURCE_REPOSITORY}/"
    f"{SOURCE_REVISION}/{SOURCE_FILE}"
)
SOURCE_REPO_URL = f"https://github.com/{SOURCE_REPOSITORY}"
SOURCE_LICENSE_URL = (
    f"https://raw.githubusercontent.com/{SOURCE_REPOSITORY}/"
    f"{SOURCE_REVISION}/LICENSE"
)
SOURCE_LICENSE = "MIT"
SOURCE_LICENSE_HOLDER = "Presidio contributors"
SOURCE_LICENSE_SHA256 = (
    "bc1fb4db769f74566604706c7e417d7f90f5c09ce8afca6f0179f369dae03fb1"
)
SOURCE_SHA256 = (
    "ec08a771ba8135314cafb60752b2295212222ba3a4cd75d73811839c699e0012"
)
SOURCE_RECORDS = 1500
SAMPLE_SIZE = 400
SAMPLE_SEED = 42

CATEGORIES = ("PERSON", "PHONE", "EMAIL", "DATE", "ADDRESS", "ID")

# Gold labels in the source corpus mapped into the shared six-category
# taxonomy. GPE/ZIP_CODE join ADDRESS (matching the existing Presidio
# benchmark mapping LOCATION -> ADDRESS); credit-card, IBAN, SSN, and driver
# licence identifiers join the generic ID bucket (again matching the existing
# PRESIDIO_TO_CATEGORY ID bucket).
GOLD_LABEL_TO_CATEGORY: Dict[str, str] = {
    "PERSON": "PERSON",
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
    "DATE_TIME": "DATE",
    "STREET_ADDRESS": "ADDRESS",
    "GPE": "ADDRESS",
    "ZIP_CODE": "ADDRESS",
    "US_SSN": "ID",
    "US_DRIVER_LICENSE": "ID",
    "CREDIT_CARD": "ID",
    "IBAN_CODE": "ID",
}

# Detector / recognizer output labels mapped into the same taxonomy. Anything
# not mapped here is counted as OTHER (still a predicted span, so it counts
# against precision/FPR but is not credited toward a target category).
TAXONOMY_LABEL_TO_CATEGORY: Dict[str, str] = {
    # Person
    "PERSON": "PERSON",
    "PER": "PERSON",
    # Phone
    "PHONE": "PHONE",
    "PHONE_NUMBER": "PHONE",
    # Email
    "EMAIL": "EMAIL",
    "EMAIL_ADDRESS": "EMAIL",
    # Date
    "DATE": "DATE",
    "DATE_TIME": "DATE",
    "DOB": "DATE",
    "DATE_OF_BIRTH": "DATE",
    # Address / location
    "ADDRESS": "ADDRESS",
    "STREET_ADDRESS": "ADDRESS",
    "GPE": "ADDRESS",
    "LOC": "ADDRESS",
    "LOCATION": "ADDRESS",
    "FAC": "ADDRESS",
    "ZIP_CODE": "ADDRESS",
    # Identifiers
    "ID": "ID",
    "MRN": "ID",
    "PATIENT_ID": "ID",
    "HEALTH_ID": "ID",
    "AADHAAR": "ID",
    "PAN": "ID",
    "IN_PAN": "ID",
    "IN_AADHAAR": "ID",
    "US_SSN": "ID",
    "US_DRIVER_LICENSE": "ID",
    "US_PASSPORT": "ID",
    "US_ITIN": "ID",
    "US_BANK_NUMBER": "ID",
    "UK_NHS": "ID",
    "MEDICAL_LICENSE": "ID",
    "CREDIT_CARD": "ID",
    "IBAN_CODE": "ID",
}

SYSTEM_ORDER = ("secure_rag_hybrid", "secure_rag_medical", "presidio_default")
SYSTEM_LABELS = {
    "secure_rag_hybrid": "Secure-RAG (Hybrid)",
    "secure_rag_medical": "Secure-RAG (Medical)",
    "presidio_default": "Presidio (Default)",
}


@dataclass(frozen=True)
class GoldSpan:
    start: int
    end: int
    value: str
    source_label: str
    category: str


@dataclass(frozen=True)
class OODRecord:
    record_id: str
    source_index: int
    text: str
    gold_spans: Tuple[GoldSpan, ...]


@dataclass(frozen=True)
class Prediction:
    start: int
    end: int
    label: str
    category: str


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
        import subprocess

        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unavailable"


def _git_branch() -> str:
    try:
        import subprocess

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


def ensure_source_dataset(
    cache_path: Path = DEFAULT_CACHE_PATH,
    *,
    source_url: str = SOURCE_URL,
    expected_sha256: str = SOURCE_SHA256,
) -> Path:
    """Download the pinned source dataset into a local cache and verify it."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading OOD source dataset -> {cache_path}")
        with urllib.request.urlopen(source_url, timeout=120) as response:
            payload = response.read()
        tmp_path = cache_path.with_name(cache_path.name + ".tmp")
        tmp_path.write_bytes(payload)
        tmp_path.replace(cache_path)
    digest = _sha256_file(cache_path)
    if digest != expected_sha256:
        raise RuntimeError(
            f"OOD source dataset SHA-256 mismatch at {cache_path}: "
            f"expected {expected_sha256}, got {digest}"
        )
    return cache_path


def load_source_records(path: Path) -> List[dict]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("OOD source dataset must be a JSON list of records")
    if len(records) != SOURCE_RECORDS:
        raise ValueError(
            f"unexpected source record count: {len(records)} != {SOURCE_RECORDS}"
        )
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "full_text" not in record or "spans" not in record:
            raise ValueError(f"malformed source record at index {index}")
        text = str(record["full_text"])
        for span in record["spans"]:
            start = int(span["start_position"])
            end = int(span["end_position"])
            value = str(span["entity_value"])
            if not (0 <= start < end <= len(text)) or text[start:end] != value:
                raise ValueError(
                    f"invalid source span at index {index}: {span!r}"
                )
    return records


def canonical_ood_label(label: str) -> str:
    """Map a raw detected entity label onto the shared six-category taxonomy."""
    return TAXONOMY_LABEL_TO_CATEGORY.get(str(label).upper(), "OTHER")


def mapped_gold_spans(source_record: Mapping[str, Any]) -> Tuple[GoldSpan, ...]:
    """Return gold spans that map onto one of the six target categories."""
    text = str(source_record["full_text"])
    mapped: List[GoldSpan] = []
    for span in source_record["spans"]:
        source_label = str(span["entity_type"])
        category = GOLD_LABEL_TO_CATEGORY.get(source_label)
        if category is None:
            continue
        start = int(span["start_position"])
        end = int(span["end_position"])
        value = str(span["entity_value"])
        if not (0 <= start < end <= len(text)):
            raise ValueError(f"mapped gold span out of bounds: {span!r}")
        mapped.append(
            GoldSpan(
                start=start,
                end=end,
                value=value,
                source_label=source_label,
                category=category,
            )
        )
    mapped.sort(key=lambda span: (span.start, span.end, span.category, span.source_label))
    return tuple(mapped)


def select_ood_records(
    source_records: Sequence[Mapping[str, Any]],
    *,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
) -> Tuple[List[OODRecord], int]:
    """Deterministic sample over records with >=1 mapped gold span."""
    eligible = [
        index
        for index, record in enumerate(source_records)
        if mapped_gold_spans(record)
    ]
    if sample_size > len(eligible):
        raise ValueError(
            f"sample_size {sample_size} exceeds eligible records {len(eligible)}"
        )
    selected = sorted(random.Random(seed).sample(eligible, sample_size))
    records: List[OODRecord] = []
    for sequence, source_index in enumerate(selected, start=1):
        source_record = source_records[source_index]
        records.append(
            OODRecord(
                record_id=f"OOD{sequence:04d}",
                source_index=source_index,
                text=str(source_record["full_text"]),
                gold_spans=mapped_gold_spans(source_record),
            )
        )
    return records, len(eligible)


def sample_sha256(
    records: Sequence[OODRecord], source_records: Sequence[Mapping[str, Any]]
) -> str:
    payload = []
    for record in records:
        source_record = source_records[record.source_index]
        payload.append(
            {
                "record_id": record.record_id,
                "source_index": record.source_index,
                "full_text": source_record["full_text"],
                "spans": source_record["spans"],
            }
        )
    return _sha256_bytes(_canonical_json_bytes(payload))


def _value_present(value: str, text: str) -> bool:
    """Same normalized substring + regex loose-match contract as privacy_eval."""
    if not value:
        return False
    return normalize(value) in normalize(text) or loose_match(value, text)


def _char_set(spans: Sequence[Tuple[int, int]]) -> set:
    chars = set()
    for start, end in spans:
        chars.update(range(start, end))
    return chars


def _span_scores(gt_chars: set, pred_chars: set, text_length: int) -> dict:
    tp = len(gt_chars & pred_chars)
    fp = len(pred_chars - gt_chars)
    fn = len(gt_chars - pred_chars)
    tn = text_length - len(gt_chars | pred_chars)
    return {
        "tp_chars": tp,
        "fp_chars": fp,
        "fn_chars": fn,
        "tn_chars": tn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
    }


def entity_scores(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    f2 = (
        5.0 * precision * recall / (4.0 * precision + recall)
        if (4.0 * precision + recall)
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
    }


def score_predictions(
    records: Sequence[OODRecord],
    masked_texts: Mapping[str, str],
    predictions_by_record: Mapping[str, Sequence[Prediction]],
    timings_seconds: Mapping[str, float],
) -> dict:
    """Compute entity, character, masking, and latency metrics."""
    overall_tp = overall_fp = overall_fn = 0
    predicted_total = 0
    gold_total = 0
    category_counts = {
        category: {"tp": 0, "fp": 0, "fn": 0, "gold": 0, "predicted": 0}
        for category in CATEGORIES
    }
    source_label_counts: Dict[str, Dict[str, Any]] = {}
    false_positive_labels: Counter = Counter()
    char_totals = {"tp_chars": 0, "fp_chars": 0, "fn_chars": 0, "tn_chars": 0}
    masking_present = 0
    masking_masked = 0
    masking_by_category = {
        category: {"present": 0, "masked": 0} for category in CATEGORIES
    }
    residual_record_ids: List[str] = []
    residual_value_count = 0

    for record in records:
        predictions = list(predictions_by_record.get(record.record_id, []))
        masked_text = masked_texts.get(record.record_id, "")
        gold_keys = {
            (span.start, span.end, span.category) for span in record.gold_spans
        }
        key_to_label: Dict[Tuple[int, int, str], str] = {}
        for prediction in sorted(
            predictions,
            key=lambda item: (item.start, item.end, item.category, item.label),
        ):
            key = (prediction.start, prediction.end, prediction.category)
            key_to_label.setdefault(key, prediction.label)
        pred_keys = set(key_to_label)

        tp_keys = gold_keys & pred_keys
        fp_keys = pred_keys - gold_keys
        fn_keys = gold_keys - pred_keys

        overall_tp += len(tp_keys)
        overall_fp += len(fp_keys)
        overall_fn += len(fn_keys)
        predicted_total += len(pred_keys)
        gold_total += len(gold_keys)
        for key in fp_keys:
            false_positive_labels[key_to_label[key]] += 1

        for category in CATEGORIES:
            gold_cat = {key for key in gold_keys if key[2] == category}
            pred_cat = {key for key in pred_keys if key[2] == category}
            category_counts[category]["tp"] += len(gold_cat & pred_cat)
            category_counts[category]["fp"] += len(pred_cat - gold_cat)
            category_counts[category]["fn"] += len(gold_cat - pred_cat)
            category_counts[category]["gold"] += len(gold_cat)
            category_counts[category]["predicted"] += len(pred_cat)

        for span in record.gold_spans:
            bucket = source_label_counts.setdefault(
                span.source_label,
                {
                    "category": span.category,
                    "gold_spans": 0,
                    "matched": 0,
                },
            )
            bucket["gold_spans"] += 1
            if (span.start, span.end, span.category) in pred_keys:
                bucket["matched"] += 1

        gt_chars = _char_set([(span.start, span.end) for span in record.gold_spans])
        pred_chars = _char_set(
            [(prediction.start, prediction.end) for prediction in predictions]
        )
        char_scores = _span_scores(gt_chars, pred_chars, len(record.text))
        for key in char_totals:
            char_totals[key] += int(char_scores[key])

        leaked_in_record = False
        for span in record.gold_spans:
            masking_present += 1
            category_bucket = masking_by_category[span.category]
            category_bucket["present"] += 1
            if _value_present(span.value, masked_text):
                leaked_in_record = True
                residual_value_count += 1
            else:
                masking_masked += 1
                category_bucket["masked"] += 1
        if leaked_in_record:
            residual_record_ids.append(record.record_id)

    overall = entity_scores(overall_tp, overall_fp, overall_fn)
    overall.update(
        {
            "tp": overall_tp,
            "fp": overall_fp,
            "fn": overall_fn,
            "gold_spans": gold_total,
            "predicted_spans": predicted_total,
        }
    )
    by_category: Dict[str, dict] = {}
    for category in CATEGORIES:
        counts = category_counts[category]
        scores = entity_scores(counts["tp"], counts["fp"], counts["fn"])
        scores.update(
            {
                "tp": counts["tp"],
                "fp": counts["fp"],
                "fn": counts["fn"],
                "gold_spans": counts["gold"],
                "predicted_spans": counts["predicted"],
            }
        )
        by_category[category] = scores

    by_source_label: Dict[str, dict] = {}
    for source_label, bucket in sorted(
        source_label_counts.items(),
        key=lambda item: (item[1]["category"], item[0]),
    ):
        gold_count = bucket["gold_spans"]
        matched = bucket["matched"]
        by_source_label[source_label] = {
            "category": bucket["category"],
            "gold_spans": gold_count,
            "matched": matched,
            "recall": matched / gold_count if gold_count else 0.0,
        }

    char_overall = {
        key: char_totals[key] for key in ("tp_chars", "fp_chars", "fn_chars", "tn_chars")
    }
    char_overall.update(
        {
            "precision": (
                char_totals["tp_chars"] / (char_totals["tp_chars"] + char_totals["fp_chars"])
                if (char_totals["tp_chars"] + char_totals["fp_chars"])
                else 0.0
            ),
            "recall": (
                char_totals["tp_chars"] / (char_totals["tp_chars"] + char_totals["fn_chars"])
                if (char_totals["tp_chars"] + char_totals["fn_chars"])
                else 0.0
            ),
            "fpr": (
                char_totals["fp_chars"] / (char_totals["fp_chars"] + char_totals["tn_chars"])
                if (char_totals["fp_chars"] + char_totals["tn_chars"])
                else 0.0
            ),
        }
    )

    masking_per_category: Dict[str, dict] = {}
    for category in CATEGORIES:
        present = masking_by_category[category]["present"]
        masked = masking_by_category[category]["masked"]
        masking_per_category[category] = {
            "present": present,
            "masked": masked,
            "recall": masked / present if present else 0.0,
        }

    latency_values = [float(timings_seconds[record.record_id]) for record in records]
    latency_ms = sorted(value * 1000.0 for value in latency_values)
    if latency_ms:
        mean_ms = sum(latency_ms) / len(latency_ms)
        p50_ms = latency_ms[int(0.5 * (len(latency_ms) - 1))]
        p95_ms = latency_ms[int(0.95 * (len(latency_ms) - 1))]
    else:
        mean_ms = p50_ms = p95_ms = 0.0

    record_count = len(records)
    residual_count = len(residual_record_ids)
    return {
        "entity_metrics": {
            **overall,
            "by_category": by_category,
            "by_source_label": by_source_label,
            "false_positives_by_predicted_label": dict(
                sorted(false_positive_labels.items(), key=lambda item: (-item[1], item[0]))
            ),
        },
        "char_metrics": char_overall,
        "masking": {
            "present_values": masking_present,
            "masked_values": masking_masked,
            "recall": masking_masked / masking_present if masking_present else 0.0,
            "per_category": masking_per_category,
            "residual_leak_records": residual_count,
            "residual_leak_record_fraction": (
                residual_count / record_count if record_count else 0.0
            ),
            "residual_leak_value_count": residual_value_count,
            "residual_leak_record_ids": sorted(residual_record_ids),
        },
        "latency": {
            "mean_ms_per_record": mean_ms,
            "p50_ms_per_record": p50_ms,
            "p95_ms_per_record": p95_ms,
            "total_seconds": sum(latency_values),
        },
    }


def _run_secure_system(
    records: Sequence[OODRecord],
    system_id: str,
    profile: str,
    policy_name: str,
    policy: Any,
    detectors: Sequence[Any],
) -> dict:
    masked_texts: Dict[str, str] = {}
    predictions_by_record: Dict[str, List[Prediction]] = {}
    timings_seconds: Dict[str, float] = {}
    for record in records:
        started = time.perf_counter()
        result = mask_document(
            record.text,
            policy=policy,
            detectors=detectors,
            transform="redaction",
        )
        timings_seconds[record.record_id] = time.perf_counter() - started
        masked_texts[record.record_id] = result.text
        predictions_by_record[record.record_id] = [
            Prediction(
                start=replacement.start,
                end=replacement.end,
                label=replacement.label,
                category=canonical_ood_label(replacement.label),
            )
            for replacement in result.replacements
        ]
    scored = score_predictions(
        records, masked_texts, predictions_by_record, timings_seconds
    )
    return {
        "id": system_id,
        "label": SYSTEM_LABELS[system_id],
        "configuration": {
            "detector_profile": profile,
            "policy": policy_name,
            "transform": "redaction",
            "placeholder_format": "[CATEGORY_MASKED]",
        },
        **scored,
    }


def _run_presidio_system(records: Sequence[OODRecord], adapter: PresidioAdapter) -> dict:
    masked_texts: Dict[str, str] = {}
    predictions_by_record: Dict[str, List[Prediction]] = {}
    timings_seconds: Dict[str, float] = {}
    for record in records:
        started = time.perf_counter()
        result = adapter.mask_text(record.text)
        timings_seconds[record.record_id] = time.perf_counter() - started
        masked_texts[record.record_id] = result.text
        predictions_by_record[record.record_id] = [
            Prediction(
                start=span.start,
                end=span.end,
                label=span.original_label,
                category=canonical_ood_label(span.original_label),
            )
            for span in result.spans
        ]
    scored = score_predictions(
        records, masked_texts, predictions_by_record, timings_seconds
    )
    return {
        "id": "presidio_default",
        "label": SYSTEM_LABELS["presidio_default"],
        "configuration": {
            "analyzer_version": _package_version("presidio-analyzer"),
            "anonymizer_version": _package_version("presidio-anonymizer"),
            "nlp_model": adapter.nlp_model,
            "recognizer_configuration": (
                "default recognizer registry, context enhancer, and score "
                "thresholds; stock default.yaml NLP config with spaCy model "
                "set from en_core_web_lg to installed en_core_web_sm"
            ),
            "placeholder_format": "[CATEGORY]",
        },
        **scored,
    }


def _summary_for_report(results: Mapping[str, dict]) -> Dict[str, dict]:
    summary: Dict[str, dict] = {}
    for system_id in SYSTEM_ORDER:
        result = results[system_id]
        entity = result["entity_metrics"]
        masking = result["masking"]
        summary[system_id] = {
            "label": result["label"],
            "entity_precision": entity["precision"],
            "entity_recall": entity["recall"],
            "entity_f1": entity["f1"],
            "entity_f2": entity["f2"],
            "fpr": result["char_metrics"]["fpr"],
            "fpr_kind": "character-level fp/(fp+tn)",
            "masking_recall": masking["recall"],
            "masking_masked_values": masking["masked_values"],
            "masking_present_values": masking["present_values"],
            "residual_leak_records": masking["residual_leak_records"],
            "residual_leak_record_fraction": masking[
                "residual_leak_record_fraction"
            ],
            "mean_latency_ms_per_record": result["latency"]["mean_ms_per_record"],
            "per_category": {
                category: {
                    "gold_spans": entity["by_category"][category]["gold_spans"],
                    "entity_recall": entity["by_category"][category]["recall"],
                    "masking_recall": masking["per_category"][category]["recall"],
                }
                for category in CATEGORIES
            },
        }
    return summary


def _build_manifest(
    records: Sequence[OODRecord],
    source_records: Sequence[Mapping[str, Any]],
    source_path: Path,
    eligible_count: int,
) -> dict:
    gold_by_category = Counter(
        span.category for record in records for span in record.gold_spans
    )
    gold_by_source_label = Counter(
        span.source_label for record in records for span in record.gold_spans
    )
    records_by_category = {
        category: sum(
            1
            for record in records
            if any(span.category == category for span in record.gold_spans)
        )
        for category in CATEGORIES
    }
    excluded_labels = sorted(
        {
            str(span["entity_type"])
            for record in source_records
            for span in record["spans"]
            if str(span["entity_type"]) not in GOLD_LABEL_TO_CATEGORY
        }
    )
    return {
        "schema_version": "jisa-v2-iter2-ood-dataset-manifest",
        "dataset": {
            "name": "Microsoft Presidio Research synthetic PII dataset v2 (synth_dataset_v2.json)",
            "source_repository": SOURCE_REPOSITORY,
            "upstream_repository": SOURCE_UPSTREAM_REPOSITORY,
            "source_repository_url": SOURCE_REPO_URL,
            "revision_commit": SOURCE_REVISION,
            "source_path": SOURCE_FILE,
            "source_url": SOURCE_URL,
            "license": {
                "spdx": SOURCE_LICENSE,
                "copyright": SOURCE_LICENSE_HOLDER,
                "url": SOURCE_LICENSE_URL,
                "sha256": SOURCE_LICENSE_SHA256,
            },
            "language": "English",
            "synthetic": True,
            "source_records": len(source_records),
            "source_bytes": source_path.stat().st_size,
            "source_sha256": _sha256_file(source_path),
        },
        "selection": {
            "method": (
                "Deterministic uniform sample without replacement over source "
                "records with at least one gold span in the six-category "
                "taxonomy; sampled source indices sorted ascending and mapped "
                "to OOD0001..OOD0400."
            ),
            "eligible_records": eligible_count,
            "sample_size": len(records),
            "seed": SAMPLE_SEED,
            "sample_sha256": sample_sha256(records, source_records),
            "selected_source_indices": [
                record.source_index for record in records
            ],
        },
        "gold_label_mapping": GOLD_LABEL_TO_CATEGORY,
        "excluded_source_labels": excluded_labels,
        "sample_gold_counts": {
            "total_spans": sum(gold_by_category.values()),
            "by_category": {
                category: gold_by_category.get(category, 0)
                for category in CATEGORIES
            },
            "records_by_category": records_by_category,
            "by_source_label": {
                label: gold_by_source_label[label]
                for label in sorted(gold_by_source_label)
            },
        },
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _fmt_count(value: Any) -> str:
    if isinstance(value, (int, float)) and abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    if isinstance(value, (int, float)):
        return f"{value:.1f}"
    return str(value)


def _failure_analysis_lines(data: Mapping[str, Any]) -> List[str]:
    results = data["results"]
    sample_size = int(data["experiment"]["sample_size"])
    lines: List[str] = []
    med = results["secure_rag_medical"]
    hyb = results["secure_rag_hybrid"]
    pre = results["presidio_default"]

    lines.append(
        f"- **Overall:** Secure-RAG (Medical) entity recall "
        f"{_fmt(med['entity_metrics']['recall'])}, precision "
        f"{_fmt(med['entity_metrics']['precision'])}, masking recall "
        f"{_fmt(med['masking']['recall'])}, residual-leak records "
        f"{med['masking']['residual_leak_records']}/{sample_size}; Presidio (Default) "
        f"entity recall {_fmt(pre['entity_metrics']['recall'])}, precision "
        f"{_fmt(pre['entity_metrics']['precision'])}, masking recall "
        f"{_fmt(pre['masking']['recall'])}, residual-leak records "
        f"{pre['masking']['residual_leak_records']}/{sample_size}. Secure-RAG (Hybrid) "
        f"entity recall {_fmt(hyb['entity_metrics']['recall'])} and masking "
        f"recall {_fmt(hyb['masking']['recall'])}."
    )

    if (
        hyb["entity_metrics"] == med["entity_metrics"]
        and hyb["masking"] == med["masking"]
    ):
        lines.append(
            "- **Hybrid vs Medical:** both Secure-RAG profiles produced "
            f"identical {hyb['entity_metrics']['predicted_spans']} predicted "
            "spans and identical entity/masking metrics on this OOD sample; "
            "medical-only domain detectors added no extra spans here."
        )

    lines.append("- **Per-category detector recall vs Presidio:**")
    for category in CATEGORIES:
        med_r = med["entity_metrics"]["by_category"][category]["recall"]
        hyb_r = hyb["entity_metrics"]["by_category"][category]["recall"]
        pre_r = pre["entity_metrics"]["by_category"][category]["recall"]
        if med_r > pre_r + 0.02:
            relation = "leads Presidio"
        elif pre_r > med_r + 0.02:
            relation = "trails Presidio"
        else:
            relation = "is comparable with Presidio"
        lines.append(
            f"  - {category}: Medical {_fmt(med_r)} ({med['entity_metrics']['by_category'][category]['tp']}/"
            f"{med['entity_metrics']['by_category'][category]['gold_spans']}), "
            f"Hybrid {_fmt(hyb_r)}, Presidio {_fmt(pre_r)} "
            f"({pre['entity_metrics']['by_category'][category]['tp']}/"
            f"{pre['entity_metrics']['by_category'][category]['gold_spans']}); "
            f"Secure-RAG (Medical) {relation}."
        )

    gaps_pre = []
    gaps_secure = []
    for label, pre_bucket in pre["entity_metrics"]["by_source_label"].items():
        med_bucket = med["entity_metrics"]["by_source_label"].get(label, {})
        sec_r = float(med_bucket.get("recall", 0.0))
        pre_r = float(pre_bucket["recall"])
        if pre_r - sec_r >= 0.20:
            gaps_pre.append(
                f"`{label}` ({med_bucket.get('matched', 0)}/{med_bucket.get('gold_spans', pre_bucket['gold_spans'])} "
                f"vs Presidio {pre_bucket['matched']}/{pre_bucket['gold_spans']})"
            )
        if sec_r - pre_r >= 0.20:
            gaps_secure.append(
                f"`{label}` ({med_bucket.get('matched', 0)}/{med_bucket.get('gold_spans', pre_bucket['gold_spans'])} "
                f"vs Presidio {pre_bucket['matched']}/{pre_bucket['gold_spans']})"
            )
    if gaps_pre:
        lines.append(
            "- **Where Secure-RAG (Medical) misses OOD entities Presidio catches:** "
            + "; ".join(gaps_pre)
            + "."
        )
    else:
        lines.append(
            "- **Where Secure-RAG (Medical) misses OOD entities Presidio catches:** "
            "no source-label bucket shows a >=20 percentage-point recall gap in "
            "this sample; inspect the source-label table for smaller gaps."
        )
    if gaps_secure:
        lines.append(
            "- **Where Secure-RAG (Medical) beats Presidio by >=20 points:** "
            + "; ".join(gaps_secure)
            + "."
        )

    lines.append("- **False-positive drivers (top predicted labels):**")
    for system_id in SYSTEM_ORDER:
        fp_labels = results[system_id]["entity_metrics"][
            "false_positives_by_predicted_label"
        ]
        top = list(fp_labels.items())[:4]
        top_text = (
            ", ".join(f"`{label}`={count}" for label, count in top)
            if top
            else "none"
        )
        lines.append(
            f"  - {SYSTEM_LABELS[system_id]}: {top_text} "
            f"(char FPR {_fmt(results[system_id]['char_metrics']['fpr'])})."
        )

    lines.append(
        "- **Masking vs entity recall:** exact entity metrics penalize wrong "
        f"labels/boundaries, while masking recall counts a present value as "
        f"removed whenever redaction covers it. On this sample the gap is "
        f"{_fmt(med['masking']['recall'] - med['entity_metrics']['recall'])} "
        f"for Secure-RAG (Medical) and "
        f"{_fmt(pre['masking']['recall'] - pre['entity_metrics']['recall'])} "
        "for Presidio (Default); residual-leak records still capture missed "
        "values at the record level."
    )
    lines.append(
        "- **Latency:** mean masking latency per record — "
        + ", ".join(
            f"{SYSTEM_LABELS[system_id]} "
            f"{_fmt(results[system_id]['latency']['mean_ms_per_record'], 2)} ms"
            for system_id in SYSTEM_ORDER
        )
        + "."
    )
    lines.append(
        "- **Support caveat:** the deterministic sample is not label-balanced; "
        "per-category support is "
        + ", ".join(
            f"{category}={med['entity_metrics']['by_category'][category]['gold_spans']}"
            for category in CATEGORIES
        )
        + " spans. Small buckets (especially PHONE, EMAIL, DATE, ID) make "
        "single-category differences noisy."
    )
    lines.append(
        "- **Scope caveat:** this is a synthetic English corpus, not real "
        "clinical text and not the JISA v1 Indian-PHI corpus; corpus-specific "
        "numbers are not evidence of end-to-end privacy or regulatory compliance."
    )
    return lines


def _render_markdown(data: Mapping[str, Any]) -> str:
    dataset = data["dataset"]
    results = data["results"]
    summary = data["summary"]
    lines: List[str] = []
    lines.append(
        "# JISA v2 Iteration 2 — Zero-Shot Out-of-Distribution (OOD) Public Dataset Evaluation"
    )
    lines.append("")
    lines.append(
        "Scope: **pre-embedding, document-side detection and masking only**. "
        "No query-side masking, no embeddings/retrieval/LLM answer generation, "
        "no detector/policy/masking code changes, and no threshold or rule "
        "tuning on the OOD sample. Every number is corpus-specific on "
        "synthetic data."
    )
    lines.append("")

    lines.append("## Dataset provenance and sampling")
    lines.append("")
    source = dataset["source"]
    license_info = dataset["license"]
    selection = dataset["selection"]
    lines.append(
        f"- **Source:** `{source['source_repository']}` "
        f"(upstream `{source['upstream_repository']}`), "
        f"`{source['source_path']}` at pinned commit "
        f"`{source['revision_commit']}`."
    )
    lines.append(
        f"- **Source URL:** {source['source_url']}"
    )
    lines.append(
        f"- **License:** {license_info['spdx']} "
        f"(© {license_info['copyright']}); license text SHA-256 "
        f"`{license_info['sha256']}`; {license_info['url']}."
    )
    lines.append(
        f"- **Source corpus:** {dataset['source_records']} synthetic English "
        f"records, {dataset['source_bytes']} bytes, SHA-256 "
        f"`{dataset['source_sha256']}`. Download cache: "
        f"`{dataset['cache_path']}` (gitignored)."
    )
    lines.append(
        f"- **Sample:** {selection['sample_size']} records deterministically "
        f"sampled with `random.Random({selection['seed']}).sample` from "
        f"{selection['eligible_records']} eligible records (records with ≥1 "
        f"gold span mapping to the six-category taxonomy), sampled indices "
        f"sorted ascending and assigned `OOD0001`–`OOD{selection['sample_size']:04d}`. "
        f"Sample SHA-256 `{selection['sample_sha256']}`; exact source indices "
        f"are in `reports/jisa_v2/iter2_ood_dataset_manifest.json`."
    )
    lines.append(
        f"- **Gold spans in sample:** {dataset['sample_gold_counts']['total_spans']} "
        "mapped spans across six categories: "
        + ", ".join(
            f"{category}="
            f"{dataset['sample_gold_counts']['by_category'][category]['spans']} "
            f"spans/{dataset['sample_gold_counts']['by_category'][category]['records']} "
            "records"
            for category in CATEGORIES
        )
        + "."
    )
    lines.append(
        "- **Gold label mapping:** "
        + ", ".join(
            f"`{raw}`→`{category}`"
            for raw, category in sorted(GOLD_LABEL_TO_CATEGORY.items())
        )
        + ". Source labels not in this mapping are excluded from gold "
        "(e.g., `ORGANIZATION`, `TITLE`, `AGE`, `NRP`, `DOMAIN_NAME`, "
        "`IP_ADDRESS`)."
    )
    lines.append("")
    lines.append("| Source gold label | Taxonomy category | Gold spans | Records |")
    lines.append("|---|---|---:|---:|")
    by_source = dataset["sample_gold_counts"]["by_source_label"]
    by_source_records = data["records_by_source_label"]
    for raw_label, category in sorted(
        GOLD_LABEL_TO_CATEGORY.items(),
        key=lambda item: (item[1], item[0]),
    ):
        count = by_source.get(raw_label, 0)
        record_count = by_source_records.get(raw_label, 0)
        lines.append(
            f"| `{raw_label}` | {category} | {count} | {record_count} |"
        )
    lines.append("")

    lines.append("## Systems compared (all frozen / zero-shot)")
    lines.append("")
    hyb_cfg = results["secure_rag_hybrid"]["configuration"]
    med_cfg = results["secure_rag_medical"]["configuration"]
    pre_cfg = results["presidio_default"]["configuration"]
    lines.append(
        f"- **Secure-RAG (Hybrid)** — general-purpose detector profile "
        f"`{hyb_cfg['detector_profile']}` (regex + spaCy NER + contextual "
        f"names), policy `{hyb_cfg['policy']}`, transform "
        f"`{hyb_cfg['transform']}` with `{hyb_cfg['placeholder_format']}` "
        "placeholders."
    )
    lines.append(
        f"- **Secure-RAG (Medical)** — production detector profile "
        f"`{med_cfg['detector_profile']}` (regex + domain terms/patterns + "
        f"spaCy NER + contextual names), policy `{med_cfg['policy']}`, "
        f"transform `{med_cfg['transform']}` with "
        f"`{med_cfg['placeholder_format']}` placeholders."
    )
    lines.append(
        f"- **Presidio (Default)** — analyzer `{pre_cfg['analyzer_version']}`, "
        f"anonymizer `{pre_cfg['anonymizer_version']}`, spaCy "
        f"`{pre_cfg['nlp_model']}`, {pre_cfg['recognizer_configuration']}; "
        f"replace placeholders `{pre_cfg['placeholder_format']}` "
        "(no custom recognizers, no threshold changes)."
    )
    lines.append("")

    lines.append(
        f"## Table 1. Head-to-head OOD results "
        f"({data['experiment']['sample_size']} records, "
        f"{dataset['sample_gold_counts']['total_spans']} gold spans)"
    )
    lines.append("")
    lines.append(
        "Entity precision/recall/F1/F2 use exact span boundaries + taxonomy "
        "category. FPR is character-level `fp/(fp+tn)` against gold spans, "
        "matching the repository's JISA v1/`privacy_eval` convention because "
        "there are no exhaustively annotated negative spans for entity-level "
        "TN. Masking recall is the fraction of present gold values removed "
        "from text (normalized substring + regex loose matching, same "
        "contract as `benchmarks/privacy_eval.py`). Residual-leak records "
        "have ≥1 unmasked gold PII value."
    )
    lines.append("")
    lines.append(
        "| System | Entity Precision | Entity Recall | Entity F1 | Entity F2 | "
        "FPR (char) | Masking Recall | Residual-Leak Records | "
        "Mean Latency (ms/record) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    sample_size = int(data["experiment"]["sample_size"])
    for system_id in SYSTEM_ORDER:
        item = summary[system_id]
        residual_display = (
            f"{item['residual_leak_records']} / {sample_size} "
            f"({_fmt(item['residual_leak_record_fraction'])})"
        )
        lines.append(
            f"| {item['label']} | {_fmt(item['entity_precision'])} | "
            f"{_fmt(item['entity_recall'])} | {_fmt(item['entity_f1'])} | "
            f"{_fmt(item['entity_f2'])} | {_fmt(item['fpr'])} | "
            f"{_fmt(item['masking_recall'])} "
            f"({item['masking_masked_values']}/{item['masking_present_values']}) | "
            f"{residual_display} | "
            f"{_fmt(item['mean_latency_ms_per_record'], 2)} |"
        )
    lines.append("")

    lines.append("## Table 2. Per-category recall breakdown")
    lines.append("")
    lines.append(
        "| Category | Gold spans | Secure-RAG Hybrid Entity Recall | "
        "Secure-RAG Medical Entity Recall | Presidio Default Entity Recall | "
        "Secure-RAG Hybrid Masking Recall | Secure-RAG Medical Masking Recall | "
        "Presidio Default Masking Recall |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for category in CATEGORIES:
        gold_count = results["secure_rag_medical"]["entity_metrics"][
            "by_category"
        ][category]["gold_spans"]
        entity_cells = []
        masking_cells = []
        for system_id in SYSTEM_ORDER:
            result = results[system_id]
            cat_entity = result["entity_metrics"]["by_category"][category]
            cat_masking = result["masking"]["per_category"][category]
            entity_cells.append(
                f"{_fmt(cat_entity['recall'])} "
                f"({cat_entity['tp']}/{cat_entity['gold_spans']})"
            )
            masking_cells.append(
                f"{_fmt(cat_masking['recall'])} "
                f"({cat_masking['masked']}/{cat_masking['present']})"
            )
        lines.append(
            f"| {category} | {gold_count} | "
            + " | ".join(entity_cells)
            + " | "
            + " | ".join(masking_cells)
            + " |"
        )
    lines.append("")

    lines.append("## Table 3. Per-source-gold-label entity recall (failure diagnosis)")
    lines.append("")
    lines.append(
        "| Source label | Category | Gold spans | Secure-RAG Hybrid | "
        "Secure-RAG Medical | Presidio Default |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    source_labels = sorted(
        results["secure_rag_medical"]["entity_metrics"]["by_source_label"].items(),
        key=lambda item: (item[1]["category"], item[0]),
    )
    for source_label, med_bucket in source_labels:
        gold_count = med_bucket["gold_spans"]
        cells = []
        for system_id in SYSTEM_ORDER:
            bucket = results[system_id]["entity_metrics"]["by_source_label"].get(
                source_label,
                {"matched": 0, "gold_spans": gold_count, "recall": 0.0},
            )
            cells.append(
                f"{_fmt(bucket['recall'])} "
                f"({bucket['matched']}/{bucket['gold_spans']})"
            )
        lines.append(
            f"| `{source_label}` | {med_bucket['category']} | {gold_count} | "
            + " | ".join(cells)
            + " |"
        )
    lines.append("")

    lines.append("## Failure analysis")
    lines.append("")
    lines.extend(_failure_analysis_lines(data))
    lines.append("")

    lines.append("## Method notes and scope")
    lines.append("")
    lines.append(
        "- **Zero-shot guarantee:** rules, detectors, policies, transforms, "
        "and Presidio recognizer thresholds were not edited or tuned for this "
        "OOD sample. Secure-RAG uses the existing library profiles/policies "
        "unchanged."
    )
    lines.append(
        "- **Entity metrics:** exact `(start, end, category)` match against "
        "mapped gold spans; predicted labels outside the six-category mapping "
        "become `OTHER` and still count as false positives. F1 and F2 use "
        "standard `beta=1` and `beta=2` harmonic means."
    )
    lines.append(
        "- **Masking metrics:** a present gold value counts as masked only if "
        "it is absent from the masked text under normalized substring plus "
        "regex loose matching (same contract as "
        "`benchmarks/privacy_eval.py`); residual-leak records contain ≥1 "
        "unmasked gold value. "
        "Duplicate values are counted per gold span."
    )
    lines.append(
        "- **Latency:** mean wall-clock masking time per record after a "
        "one-time warm-up of each engine; cold-start/model-loading time is "
        "excluded."
    )
    lines.append(
        "- **Reproduce:** `python3 benchmarks/run_ood_comparison.py`; the "
        "script downloads the pinned MIT dataset to `.cache/jisa_v2/` "
        "(gitignored), verifies its SHA-256, and rewrites the manifest, JSON, "
        "Markdown report, and `reports/jisa_v2/SHA256SUMS` entries."
    )
    lines.append(
        "- **Known caveats:** the Presidio Research synthetic corpus shares "
        "Presidio-oriented entity conventions and is English/synthetic; the "
        "deterministic sample is not label-balanced; this evaluates detection "
        "and masking only (not retrieval utility, LLM answers, embedding "
        "inversion, query-side privacy, or compliance). Numbers do not "
        "generalize to real clinical records or the JISA v1 corpus."
    )
    lines.append(
        "- **Artifact hashes:** `reports/jisa_v2/iter2_ood_dataset_manifest.json`, "
        "`reports/jisa_v2/iter2_ood_comparison.json`, and "
        "`reports/jisa_v2/iter2_ood_comparison.md` are hashed in "
        "`reports/jisa_v2/SHA256SUMS`."
    )
    lines.append("")
    return "\n".join(lines)


def update_sha256sums(
    sha_path: Path, artifact_paths: Sequence[Path], root: Path = ROOT
) -> None:
    """Update entries for generated OOD artifacts while preserving others."""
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


def run(
    *,
    cache_path: Path = DEFAULT_CACHE_PATH,
    report_dir: Path = REPORT_DIR,
) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    source_path = ensure_source_dataset(cache_path)
    source_records = load_source_records(source_path)
    records, eligible_count = select_ood_records(source_records)
    print(
        f"Selected {len(records)} OOD records from {eligible_count} eligible "
        f"of {len(source_records)} source records."
    )

    hybrid_policy = load_policy("default")
    hybrid_detectors = load_detector_stack("hybrid")
    medical_policy = load_policy("medical")
    medical_detectors = load_detector_stack("medical")
    adapter = PresidioAdapter()

    warmup_text = (
        "Warmup patient John Smith contact 9999999999 "
        "email test@example.com."
    )
    mask_document(
        warmup_text,
        policy=hybrid_policy,
        detectors=hybrid_detectors,
        transform="redaction",
    )
    mask_document(
        warmup_text,
        policy=medical_policy,
        detectors=medical_detectors,
        transform="redaction",
    )
    adapter.mask_text(warmup_text)

    print("Evaluating Secure-RAG (Hybrid)...")
    hybrid_result = _run_secure_system(
        records,
        "secure_rag_hybrid",
        "hybrid",
        "default",
        hybrid_policy,
        hybrid_detectors,
    )
    print("Evaluating Secure-RAG (Medical)...")
    medical_result = _run_secure_system(
        records,
        "secure_rag_medical",
        "medical",
        "medical",
        medical_policy,
        medical_detectors,
    )
    print("Evaluating Presidio (Default)...")
    presidio_result = _run_presidio_system(records, adapter)

    results = {
        "secure_rag_hybrid": hybrid_result,
        "secure_rag_medical": medical_result,
        "presidio_default": presidio_result,
    }
    summary = _summary_for_report(results)
    manifest = _build_manifest(
        records, source_records, source_path, eligible_count
    )

    gold_by_source_label = manifest["sample_gold_counts"]["by_source_label"]
    records_by_source_label = Counter()
    for record in records:
        for source_label in {span.source_label for span in record.gold_spans}:
            records_by_source_label[source_label] += 1
    sample_gold_by_category = {
        category: {
            "spans": manifest["sample_gold_counts"]["by_category"][category],
            "records": manifest["sample_gold_counts"]["records_by_category"][category],
        }
        for category in CATEGORIES
    }

    dataset_metadata = {
        "source": {
            "name": "Microsoft Presidio Research synthetic PII dataset v2",
            "source_repository": SOURCE_REPOSITORY,
            "upstream_repository": SOURCE_UPSTREAM_REPOSITORY,
            "source_repository_url": SOURCE_REPO_URL,
            "revision_commit": SOURCE_REVISION,
            "source_path": SOURCE_FILE,
            "source_url": SOURCE_URL,
        },
        "license": {
            "spdx": SOURCE_LICENSE,
            "copyright": SOURCE_LICENSE_HOLDER,
            "url": SOURCE_LICENSE_URL,
            "sha256": SOURCE_LICENSE_SHA256,
        },
        "source_sha256": _sha256_file(source_path),
        "source_bytes": source_path.stat().st_size,
        "source_records": len(source_records),
        "language": "English",
        "synthetic": True,
        "cache_path": str(cache_path.relative_to(ROOT))
        if cache_path.resolve().is_relative_to(ROOT.resolve())
        else str(cache_path),
        "selection": {
            "method": (
                "Deterministic uniform sample without replacement over "
                "records with >=1 mapped gold span; sampled source indices "
                "sorted ascending -> OOD0001..OOD0400."
            ),
            "eligible_records": eligible_count,
            "sample_size": len(records),
            "seed": SAMPLE_SEED,
            "sample_sha256": sample_sha256(records, source_records),
            "record_id_scheme": "OOD0001..OOD0400 in ascending source-index order",
        },
        "gold_label_to_category": GOLD_LABEL_TO_CATEGORY,
        "sample_gold_counts": {
            "total_spans": manifest["sample_gold_counts"]["total_spans"],
            "by_category": sample_gold_by_category,
            "by_source_label": gold_by_source_label,
        },
    }

    report = {
        "schema_version": "jisa-v2-iter2-ood-public-comparison",
        "generated_at": started_at,
        "experiment": {
            "name": "JISA v2 Iteration 2 — Zero-Shot OOD Public Dataset Evaluation",
            "category_taxonomy": list(CATEGORIES),
            "sample_size": len(records),
            "entity_matching": "exact (start, end, category)",
            "fpr_kind": "character-level fp/(fp+tn) against mapped gold spans",
            "masking_recall_matching": (
                "normalized substring or regex loose matching (same contract "
                "as benchmarks/privacy_eval.py); present gold value absent "
                "from masked text"
            ),
            "zero_shot": True,
        },
        "dataset": dataset_metadata,
        "records_by_source_label": dict(sorted(records_by_source_label.items())),
        "systems": {system_id: results[system_id] for system_id in SYSTEM_ORDER},
        "results": {system_id: results[system_id] for system_id in SYSTEM_ORDER},
        "summary": summary,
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
                    "secure-rag",
                )
            },
        },
        "source_files_sha256": {
            "benchmarks/run_ood_comparison.py": _sha256_file(
                Path(__file__).resolve()
            ),
            "benchmarks/baselines/presidio_adapter.py": _sha256_file(
                ROOT / "benchmarks" / "baselines" / "presidio_adapter.py"
            ),
        },
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = report_dir / "iter2_ood_dataset_manifest.json"
    report_json_path = report_dir / "iter2_ood_comparison.json"
    report_md_path = report_dir / "iter2_ood_comparison.md"
    sha_path = report_dir / "SHA256SUMS"

    _write_json(manifest_path, manifest)
    report["input_sha256"] = {
        "reports/jisa_v2/iter2_ood_dataset_manifest.json": _sha256_file(
            manifest_path
        ),
    }
    _write_json(report_json_path, report)
    report_md_path.write_text(_render_markdown(report), encoding="utf-8")
    update_sha256sums(sha_path, [manifest_path, report_json_path, report_md_path])

    print("")
    print(f"{'System':<24} {'P':>7} {'R':>7} {'F1':>7} {'F2':>7} {'FPR':>7} {'MaskR':>7} {'LeakRec':>8} {'ms/rec':>8}")
    for system_id in SYSTEM_ORDER:
        item = summary[system_id]
        print(
            f"{item['label']:<24} {item['entity_precision']:7.4f} "
            f"{item['entity_recall']:7.4f} {item['entity_f1']:7.4f} "
            f"{item['entity_f2']:7.4f} {item['fpr']:7.4f} "
            f"{item['masking_recall']:7.4f} "
            f"{item['residual_leak_records']:>8d} "
            f"{item['mean_latency_ms_per_record']:8.2f}"
        )
    print("")
    print(f"wrote {manifest_path}")
    print(f"wrote {report_json_path}")
    print(f"wrote {report_md_path}")
    print(f"updated {sha_path}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-path",
        default=str(DEFAULT_CACHE_PATH),
        help="Local cache path for the pinned source dataset (gitignored).",
    )
    args = parser.parse_args(argv)
    run(cache_path=Path(args.cache_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
