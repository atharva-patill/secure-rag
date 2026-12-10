#!/usr/bin/env python3
"""
Privacy evaluation for Secure RAG - 3-configuration comparison.

Compares three evaluation configurations:
- Baseline A: Raw Retrieval-Augmented Generation — no masking
- Baseline B: Post-Retrieval Privacy Masking — mask after retrieval
- Proposed Method: Secure RAG — mask before embedding

Metrics:
- Document Leakage: per-record share of present PII found in that record's chunks
- Retrieval Leakage (k=5): per-record PII found across all of that record's queries
- Masking Recall: production masker recall over PII values actually in the text
- Detector Precision / Recall / FPR: character-span classification of the
  production detector stack against known PII spans
- Retrieval Utility: Recall@K, Precision@K, MRR, nDCG@K on anchored queries
- PHI-in-Answer Rate: % of LLM answers containing raw PII (full test set)
"""

import json
import os
import random
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from benchmarks.retrieval.anchors import (
    GROUND_TRUTH_SEED,
    build_query_anchor,
    dataset_sha256,
    med_candidate_terms,
)
from benchmarks.retrieval.metrics import (
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from secure_rag.detection import detect_entities
from secure_rag.embedding import embed_chunks, _DEFAULT_MODEL_NAME

from benchmarks._common import (
    BENCHMARK_DIR,
    DATASET_PATH,
    QUERIES_PATH,
    SPLIT_PATH,
    RESULTS_PATH,
    PII_FIELDS,
    RETRIEVAL_K,
    MAX_LLM_FAILURE_RATE,
    LLM_RETRIES,
    PRODUCTION_DETECTOR_PROFILE,
    PRODUCTION_POLICY_NAME,
    benchmark_answer,
    build_index_with_record_map,
    EVALUATION_CONFIGS,
    load_queries,
    load_records,
    load_split,
    loose_match,
    mask_text_for_production,
    normalize,
    pii_leaks,
    production_masking_stack,
)

UTILITY_K_VALUES = [1, 3, 5, 10]


def _config_by_id(config_id: str) -> dict:
    for config in EVALUATION_CONFIGS:
        if config["id"] == config_id:
            return config
    raise ValueError(f"Unknown evaluation config: {config_id}")

# PII fields and detected entity labels are compared in one canonical space.
FIELD_TO_LABEL = {
    "name": "PERSON",
    "aadhaar": "AADHAAR",
    "pan": "PAN",
    "phone": "PHONE",
    "email": "EMAIL",
    "mrn": "MRN",
    "dob": "DOB",
    "address": "ADDRESS",
}

LABEL_ALIASES = {
    "PERSON": "PERSON",
    "PER": "PERSON",
    "PHONE": "PHONE",
    "PHONE_NUMBER": "PHONE",
    "EMAIL": "EMAIL",
    "EMAIL_ADDRESS": "EMAIL",
    "AADHAAR": "AADHAAR",
    "PAN": "PAN",
    "MRN": "MRN",
    "DATE": "DOB",
    "DOB": "DOB",
    "DATE_OF_BIRTH": "DOB",
    "ADDRESS": "ADDRESS",
    "GPE": "ADDRESS",
    "LOC": "ADDRESS",
    "LOCATION": "ADDRESS",
}


def value_present(value: str, text: str) -> bool:
    if not value:
        return False
    return normalize(value) in normalize(text) or loose_match(value, text)


def present_pii_values(record: dict) -> Dict[str, str]:
    """Only PII values that actually occur in the record's raw text.

    A value that never appears in the source text cannot leak and must not
    dilute a leakage or masking-recall denominator.
    """
    text = record.get("text", "")
    return {
        field: value
        for field, value in record.get("pii", {}).items()
        if value and value_present(value, text)
    }


def absent_pii_fields(record: dict) -> List[str]:
    present = present_pii_values(record)
    return [field for field in PII_FIELDS if field not in present]


def compute_doc_leakage(chunks: List[str], pii: dict) -> Tuple[int, int]:
    text = " ".join(chunks)
    leaked = 0
    total = 0

    for value in pii.values():
        if not value:
            continue
        total += 1
        if value_present(value, text):
            leaked += 1

    return leaked, total


def compute_masking_recall(record: dict, masked_text: str) -> Dict[str, Optional[float]]:
    results: Dict[str, Optional[float]] = {}
    raw_text = record.get("text", "")
    for field in PII_FIELDS:
        value = record.get("pii", {}).get(field)
        if not value or not value_present(value, raw_text):
            results[field] = None
            continue
        results[field] = 0.0 if value_present(value, masked_text) else 1.0
    return results


def summarize_masking_recall(per_record: Dict[str, dict]) -> dict:
    counts = {field: {"present": 0, "masked": 0} for field in PII_FIELDS}
    absent = {field: 0 for field in PII_FIELDS}

    for recall in per_record.values():
        for field, value in recall.items():
            if value is None:
                absent[field] = absent.get(field, 0) + 1
                continue
            counts[field]["present"] += 1
            if value == 1.0:
                counts[field]["masked"] += 1

    per_field = {}
    for field, data in counts.items():
        if data["present"] == 0:
            per_field[field] = {
                "present": 0,
                "masked": 0,
                "recall": None,
                "absent_count": absent.get(field, 0),
            }
            continue
        per_field[field] = {
            "present": data["present"],
            "masked": data["masked"],
            "recall": data["masked"] / data["present"],
            "absent_count": absent.get(field, 0),
        }

    total_present = sum(data["present"] for data in counts.values())
    total_masked = sum(data["masked"] for data in counts.values())
    return {
        "per_field": per_field,
        "overall": {
            "present": total_present,
            "masked": total_masked,
            "recall": total_masked / total_present if total_present else 0.0,
        },
        "per_record": per_record,
    }


def _pii_spans(text: str, pii: dict) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for value in pii.values():
        if not value:
            continue
        pattern = r"\s*".join(re.escape(part) for part in value.split())
        for match in re.finditer(pattern, text, re.IGNORECASE):
            spans.append((match.start(), match.end()))
    return spans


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
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "tp_chars": tp,
        "fp_chars": fp,
        "fn_chars": fn,
        "tn_chars": tn,
    }


def compute_detector_span_metrics(text: str, pii: dict, policy, detectors) -> dict:
    """Character-span precision/recall/FPR of the detector stack vs PII spans.

    Evaluates a single detection pass on the raw text, so spans share one
    coordinate system. End-to-end two-stage masking behaviour is covered by
    masking recall instead. Metrics are reported overall and per canonical
    label (``by_label``).
    """
    gt_by_label: Dict[str, List[Tuple[int, int]]] = {}
    for field, value in pii.items():
        if not value:
            continue
        label = FIELD_TO_LABEL.get(field, field.upper())
        gt_by_label.setdefault(label, []).extend(_pii_spans(text, {field: value}))

    predicted = []
    pred_by_label: Dict[str, List[Tuple[int, int]]] = {}
    for entity in detect_entities(text, detectors=detectors):
        span_text = text[entity.start : entity.end]
        if not policy.should_mask(entity.label, span_text):
            continue
        span = (entity.start, entity.end)
        predicted.append(span)
        label = LABEL_ALIASES.get(entity.label.upper(), "OTHER")
        pred_by_label.setdefault(label, []).append(span)

    gt_chars = _char_set([span for spans in gt_by_label.values() for span in spans])
    pred_chars = _char_set(predicted)
    overall = _span_scores(gt_chars, pred_chars, len(text))
    overall.update({
        "text_chars": len(text),
        "predicted_spans": len(predicted),
        "ground_truth_spans": sum(len(spans) for spans in gt_by_label.values()),
    })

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


def compute_detector_metrics(records: dict, policy, detectors) -> dict:
    per_record = {}
    totals = {"tp_chars": 0, "fp_chars": 0, "fn_chars": 0, "tn_chars": 0}
    label_totals: Dict[str, dict] = {}
    for rid, record in records.items():
        metrics = compute_detector_span_metrics(record["text"], record["pii"], policy, detectors)
        per_record[rid] = metrics
        for key in totals:
            totals[key] += metrics[key]
        for label, scores in metrics["by_label"].items():
            bucket = label_totals.setdefault(
                label, {"tp_chars": 0, "fp_chars": 0, "fn_chars": 0, "tn_chars": 0}
            )
            for key in bucket:
                bucket[key] += scores[key]

    def _aggregate(bucket: dict) -> dict:
        tp = bucket["tp_chars"]
        fp = bucket["fp_chars"]
        fn = bucket["fn_chars"]
        tn = bucket["tn_chars"]
        return {
            **bucket,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        }

    return {
        "overall": _aggregate(totals),
        "by_label": {label: _aggregate(bucket) for label, bucket in sorted(label_totals.items())},
        "per_record": per_record,
    }


def leakage_for_searches(
    record: dict, query_items: Sequence[dict], searches: dict, k: int
) -> dict:
    present = present_pii_values(record)
    leaked_pairs = 0
    total_pairs = 0
    leaked_fields = set()

    for query in query_items:
        retrieved = searches.get(query["qid"], [])[:k]
        text = " ".join(chunk for _, chunk in retrieved)
        for field, value in present.items():
            total_pairs += 1
            if value_present(value, text):
                leaked_pairs += 1
                leaked_fields.add(field)

    return {
        "leaked_pairs": leaked_pairs,
        "total_pairs": total_pairs,
        "rate": leaked_pairs / total_pairs if total_pairs else 0.0,
        "any_query_leak": {field: field in leaked_fields for field in present},
        "any_query_leak_rate": len(leaked_fields) / len(present) if present else 0.0,
        "present_fields": len(present),
        "queries": len(query_items),
    }


def summarize_leakage(per_record: Dict[str, dict]) -> dict:
    leaked_pairs = sum(result["leaked_pairs"] for result in per_record.values())
    total_pairs = sum(result["total_pairs"] for result in per_record.values())
    records_with_any = sum(
        1 for result in per_record.values() if any(result["any_query_leak"].values())
    )
    return {
        "leaked_pairs": leaked_pairs,
        "total_pairs": total_pairs,
        "rate": leaked_pairs / total_pairs if total_pairs else 0.0,
        "records_with_any_leak": records_with_any,
        "records": len(per_record),
        "any_query_leak_rate": (
            records_with_any / len(per_record) if per_record else 0.0
        ),
    }


def utility_for_searches(
    record_id: str,
    query_items: Sequence[dict],
    searches: dict,
    record_map: Sequence[str],
    k_values: Sequence[int],
    relevant_records: Optional[Sequence[str]] = None,
) -> dict:
    """Retrieval utility against the query's anchor-derived relevant set.

    ``relevant_records`` comes from the anchor predicate so relevance stays a
    property of the query, matching the retrieval benchmark's definition.
    """
    relevant = set(relevant_records) if relevant_records else {record_id}
    per_query = {}
    for query in query_items:
        retrieved = [
            {"record_id": record_map[index]}
            for index, _ in searches.get(query["qid"], [])
            if 0 <= index < len(record_map)
        ]
        per_query[query["qid"]] = {
            f"k_{k}": {
                "hit_rate": hit_rate_at_k(retrieved, k, relevant),
                "precision": precision_at_k(retrieved, k, relevant),
                "recall": recall_at_k(retrieved, k, relevant_set=relevant),
                "mrr": mrr_at_k(retrieved, k, relevant),
                "ndcg": ndcg_at_k(retrieved, k, relevant),
            }
            for k in k_values
        }
    return per_query


def _mean(values: Sequence[float]) -> dict:
    if not values:
        return {"count": 0, "mean": 0.0}
    return {"count": len(values), "mean": sum(values) / len(values)}


def summarize_utility(per_query: Dict[str, dict], k_values: Sequence[int]) -> dict:
    summary = {}
    for k in k_values:
        k_key = f"k_{k}"
        summary[k_key] = {
            metric: _mean([query[k_key][metric] for query in per_query.values()])
            for metric in ("hit_rate", "precision", "recall", "mrr", "ndcg")
        }
    return summary


def run_phi_in_answer(
    records: dict,
    test_ids: Sequence[str],
    queries_by_record: dict,
    get_index,
    configs: Sequence[dict],
    answer_fn,
    max_records: Optional[int] = None,
    max_queries: Optional[int] = None,
) -> Tuple[dict, dict]:
    selected_ids = list(test_ids)[:max_records] if max_records is not None else list(test_ids)
    results = {}
    total_attempts = 0

    for config in configs:
        cid = config["id"]
        index, chunks = get_index(cid)
        leaked = 0
        total = 0
        valid = 0
        failed = 0

        for i, rid in enumerate(selected_ids):
            if rid not in records or rid not in queries_by_record:
                continue
            record = records[rid]
            queries = list(queries_by_record[rid])
            if max_queries is not None:
                queries = queries[:max_queries]

            for query in queries:
                try:
                    answer = answer_fn(query["question"], index, chunks, cid)
                    leaked += 1 if check_phi_in_text(answer, record) else 0
                    valid += 1
                except Exception as exc:
                    failed += 1
                    print(f"  {config.get('display_name', cid)}: FAILED {query['qid']} - {exc}")
                total += 1

            if (i + 1) % 5 == 0:
                print(
                    f"  {config.get('display_name', cid)}: "
                    f"Processed {i + 1}/{len(selected_ids)}..."
                )

        if total_attempts == 0:
            total_attempts = total
        failure_rate = failed / total if total else 0.0

        results[cid] = {
            "_summary": {
                "leaked": leaked,
                "total": total,
                "valid": valid,
                "failed": failed,
                "rate": leaked / valid if valid else 0.0,
                "failure_rate": failure_rate,
                "status": (
                    "failed_failure_threshold"
                    if failure_rate > MAX_LLM_FAILURE_RATE
                    else "completed"
                ),
            }
        }

    sample = {
        "record_ids": selected_ids,
        "num_records": len(selected_ids),
        "max_queries_per_record": max_queries,
        "num_queries_per_config": total_attempts,
        "bounded": max_records is not None or max_queries is not None,
        "note": (
            "Full test set; every query for every selected record is evaluated."
            if max_records is None and max_queries is None
            else "Explicitly bounded sample recorded in metadata."
        ),
    }
    return results, sample


def check_phi_in_text(text: str, record: dict) -> bool:
    return pii_leaks(text, record["pii"])


def generate_answer_with_retry(query: str, index, chunks: list, config_id: str) -> str:
    last_error = None
    for attempt in range(LLM_RETRIES + 1):
        try:
            answer = benchmark_answer(query, index, chunks, config_id)
            if not answer:
                raise RuntimeError("LLM returned an empty answer")
            return answer
        except Exception as exc:
            last_error = exc
            if attempt == LLM_RETRIES:
                raise RuntimeError(
                    f"LLM evaluation failed for config={config_id}, query={query!r} "
                    f"after {LLM_RETRIES + 1} attempts"
                ) from exc
    raise RuntimeError("Unreachable LLM retry state") from last_error


def build_retrieval_queries(records: dict, queries_by_record: dict) -> dict:
    corpus = {rid: record["text"] for rid, record in records.items()}
    built = {}
    for rid in sorted(corpus):
        rng = random.Random(f"{GROUND_TRUTH_SEED}:{rid}")
        anchor = build_query_anchor(
            rid,
            corpus[rid],
            corpus,
            rng,
            med_candidate_terms,
            target_size=1,
            pii_values=list(records[rid].get("pii", {}).values()),
        )
        queries = {}
        for query in queries_by_record.get(rid, []):
            context = anchor["phrase"]
            queries[query["qid"]] = (
                f"Patient context: {context}. {query['question']}" if context else query["question"]
            )
        built[rid] = {
            "anchor_terms": list(anchor["terms"]),
            "anchor_context": str(anchor["phrase"]),
            "relevant_records": list(anchor["matches"]),
            "queries": queries,
        }
    return built


def _search(index, chunks: List[str], query: str, k: int) -> List[Tuple[int, str]]:
    query_vector = embed_chunks([query]).astype("float32")
    _, indices = index.search(query_vector, k=max(k, 1))
    return [(int(i), chunks[int(i)]) for i in indices if 0 <= int(i) < len(chunks)]


def _env_limit(name: str) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return None
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _code_version() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def run_evaluation():
    print("=" * 60)
    print("Secure RAG Privacy Evaluation - Benchmark Comparison")
    print("=" * 60)

    records = load_records()
    queries_by_record = {q["record_id"]: q["queries"] for q in load_queries()}
    split = load_split()
    test_ids = split["test"]

    print(f"\nLoaded {len(records)} records")
    print(f"Test set: {len(test_ids)} records")

    test_records = {rid: records[rid] for rid in test_ids if rid in records}

    print("\n" + "-" * 40)
    print("Building indices (production medical policy)...")
    print("-" * 40)

    print("\n[1/2] Building raw index (mask_mode='raw')...")
    start = time.time()
    raw_index, raw_chunks, raw_map = build_index_with_record_map(
        test_records, mask_mode="raw"
    )
    print(f"      Done in {time.time() - start:.2f}s")

    print("\n[2/2] Building pre index (mask_mode='pre_embedding')...")
    start = time.time()
    pre_index, pre_chunks, pre_map = build_index_with_record_map(
        test_records, mask_mode="pre_embedding"
    )
    print(f"      Done in {time.time() - start:.2f}s")

    indices = {
        "raw": (raw_index, raw_chunks, raw_map),
        "pre_embedding": (pre_index, pre_chunks, pre_map),
    }

    results = {
        "document_leakage": {},
        "retrieval_leakage": {},
        "masking_recall": {},
        "detector_metrics": {},
        "retrieval_utility": {},
        "phi_in_answer": {},
        "summary": {},
    }

    print("\n" + "-" * 40)
    print("Running per-record document leakage evaluation...")
    print("-" * 40)

    for config in EVALUATION_CONFIGS:
        cid = config["id"]
        index_kind = config["index_mode"]
        _, chunks, chunk_map = indices[index_kind]
        record_chunks: Dict[str, List[str]] = {rid: [] for rid in test_records}
        for chunk, rid in zip(chunks, chunk_map):
            record_chunks.setdefault(rid, []).append(chunk)

        results["document_leakage"][cid] = {}
        total_leaked = 0
        total_pii = 0

        for rid, record in test_records.items():
            present = present_pii_values(record)
            leaked, total = compute_doc_leakage(record_chunks.get(rid, []), present)
            total_leaked += leaked
            total_pii += total

            results["document_leakage"][cid][rid] = {
                "leaked": leaked,
                "total": total,
                "absent_fields": absent_pii_fields(record),
            }

        results["document_leakage"][cid]["_summary"] = {
            "leaked": total_leaked,
            "total": total_pii,
            "rate": total_leaked / total_pii if total_pii > 0 else 0.0,
        }

    print("\n" + "-" * 40)
    print("Running masking recall (production stack) and detector metrics...")
    print("-" * 40)

    policy, detectors = production_masking_stack()
    per_record_recall = {}
    for rid, record in test_records.items():
        masked_text = mask_text_for_production(record["text"])
        per_record_recall[rid] = compute_masking_recall(record, masked_text)

    results["masking_recall"] = summarize_masking_recall(per_record_recall)
    results["detector_metrics"] = compute_detector_metrics(test_records, policy, detectors)

    retrieval_queries = build_retrieval_queries(test_records, queries_by_record)

    max_search_k = min(50, len(raw_chunks), len(pre_chunks))
    searches_by_kind = {}
    for kind, (index, chunks, _) in indices.items():
        searches = {}
        for rid, built in retrieval_queries.items():
            for qid, retrieval_query in built["queries"].items():
                searches[qid] = _search(index, chunks, retrieval_query, max_search_k)
        searches_by_kind[kind] = searches

    print("\n" + "-" * 40)
    print("Running retrieval leakage (all queries) and utility metrics...")
    print("-" * 40)

    for config in EVALUATION_CONFIGS:
        cid = config["id"]
        index_kind = config["index_mode"]
        _, _, chunk_map = indices[index_kind]
        searches = searches_by_kind[index_kind]

        leakage_by_record = {}
        utility_by_query = {}
        for rid, record in test_records.items():
            query_items = queries_by_record.get(rid, [])
            leakage_by_record[rid] = leakage_for_searches(
                record, query_items, searches, k=RETRIEVAL_K
            )
            utility_by_query.update(
                utility_for_searches(
                    rid,
                    query_items,
                    searches,
                    chunk_map,
                    UTILITY_K_VALUES,
                    relevant_records=retrieval_queries[rid]["relevant_records"],
                )
            )

        results["retrieval_leakage"][cid] = dict(leakage_by_record)
        results["retrieval_leakage"][cid]["_summary"] = summarize_leakage(leakage_by_record)
        results["retrieval_utility"][cid] = {
            "per_query": utility_by_query,
            "aggregated": summarize_utility(utility_by_query, UTILITY_K_VALUES),
            "provenance": {
                "query_mode": "anchored",
                "seed": GROUND_TRUTH_SEED,
                "anchors": {
                    rid: {
                        "terms": built["anchor_terms"],
                        "context": built["anchor_context"],
                        "relevant_records": built["relevant_records"],
                    }
                    for rid, built in retrieval_queries.items()
                },
            },
        }

    hf_api_key = os.getenv("HF_API_KEY")
    has_llm = hf_api_key and hf_api_key != "dummy-for-test"
    max_records = _env_limit("PRIVACY_EVAL_MAX_RECORDS")
    max_queries = _env_limit("PRIVACY_EVAL_MAX_QUERIES")
    phi_sample = {
        "num_records": 0,
        "num_queries_per_config": 0,
        "bounded": max_records is not None or max_queries is not None,
    }

    if has_llm:
        print("\n" + "-" * 40)
        print("Running PHI-in-answer evaluation (LLM)...")
        print("-" * 40)
        print(
            f"Using LLM with {len(test_ids[:max_records] if max_records else test_ids)} "
            f"test records, all queries per record unless bounded\n"
        )

        def get_index(config_id):
            config = _config_by_id(config_id)
            index, chunks, _ = indices[config["index_mode"]]
            return index, chunks

        results["phi_in_answer"], phi_sample = run_phi_in_answer(
            records,
            test_ids,
            queries_by_record,
            get_index,
            EVALUATION_CONFIGS,
            generate_answer_with_retry,
            max_records=max_records,
            max_queries=max_queries,
        )
    else:
        print("\n" + "-" * 40)
        print("LLM not available (HF_API_KEY not set)")
        print("Skipping PHI-in-answer evaluation")
        print("-" * 40)

    results["metadata"] = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "code_version": _code_version(),
        "seed": GROUND_TRUTH_SEED,
        "dataset": {
            "path": str(DATASET_PATH.relative_to(BENCHMARK_DIR.parent)),
            "sha256": dataset_sha256(DATASET_PATH),
            "records": len(records),
        },
        "queries": {
            "path": str(QUERIES_PATH.relative_to(BENCHMARK_DIR.parent)),
            "count": sum(len(queries) for queries in queries_by_record.values()),
        },
        "split": {
            "path": str(SPLIT_PATH.relative_to(BENCHMARK_DIR.parent)),
            "name": "test",
            "num_records": len(test_ids),
        },
        "policy": PRODUCTION_POLICY_NAME,
        "detector_profile": PRODUCTION_DETECTOR_PROFILE,
        "detectors": [detector.name for detector in detectors],
        "embedding_model": _DEFAULT_MODEL_NAME,
        "retrieval_k": RETRIEVAL_K,
        "retrieval_utility_k_values": UTILITY_K_VALUES,
        "config_ids": [config["id"] for config in EVALUATION_CONFIGS],
        "mask_modes": {
            config["id"]: config["mask_mode"] for config in EVALUATION_CONFIGS
        },
        "index_modes": {
            config["id"]: config["index_mode"] for config in EVALUATION_CONFIGS
        },
        "transform": "redaction",
        "index_kinds": sorted(indices),
        "llm": {"enabled": bool(has_llm)},
        "sample_bounds": {
            "max_records": max_records,
            "max_queries_per_record": max_queries,
            "explicit": max_records is not None or max_queries is not None,
            "phi_in_answer": phi_sample,
        },
    }

    detector = results["detector_metrics"]["overall"]
    results["summary"] = {
        "masking_recall": results["masking_recall"]["overall"]["recall"],
        "detector_precision": detector["precision"],
        "detector_recall": detector["recall"],
        "detector_fpr": detector["fpr"],
    }
    for config in EVALUATION_CONFIGS:
        cid = config["id"]
        results["summary"][f"document_leakage_{cid}"] = results["document_leakage"][cid]["_summary"]["rate"]
        results["summary"][f"retrieval_leakage_{cid}"] = results["retrieval_leakage"][cid]["_summary"]["rate"]
        utility = results["retrieval_utility"][cid]["aggregated"]["k_5"]
        for metric, data in utility.items():
            results["summary"][f"retrieval_{metric}_5_{cid}"] = data["mean"]
        if has_llm:
            results["summary"][f"phi_in_answer_{cid}"] = results["phi_in_answer"][cid]["_summary"]["rate"]

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    print("\n  Detector (character spans):")
    print(
        f"    precision: {detector['precision']:.1%}  "
        f"recall: {detector['recall']:.1%}  fpr: {detector['fpr']:.1%}"
    )
    for label, scores in results["detector_metrics"]["by_label"].items():
        print(
            f"    {label:<12}: precision {scores['precision']:.1%}  "
            f"recall {scores['recall']:.1%}  fpr {scores['fpr']:.1%}"
        )

    print("\n  Document Leakage (per record):")
    for config in EVALUATION_CONFIGS:
        print(f"    {config['label']:<12}: {results['document_leakage'][config['id']]['_summary']['rate']:.1%}")

    print("\n  Retrieval Leakage (k=5, all queries):")
    for config in EVALUATION_CONFIGS:
        summary = results["retrieval_leakage"][config["id"]]["_summary"]
        print(
            f"    {config['label']:<12}: {summary['rate']:.1%} "
            f"(records with any leak: {summary['any_query_leak_rate']:.1%})"
        )

    print("\n  Masking Recall (present PII only):")
    for field, data in results["masking_recall"]["per_field"].items():
        if data["recall"] is not None:
            print(
                f"    {field:<12}: {data['recall']:.1%} "
                f"(masked={data['masked']}, present={data['present']})"
            )
    overall = results["masking_recall"]["overall"]
    print(f"    {'OVERALL':<12}: {overall['recall']:.1%} (masked={overall['masked']}, present={overall['present']})")

    print("\n  Retrieval Utility @5:")
    for config in EVALUATION_CONFIGS:
        utility = results["retrieval_utility"][config["id"]]["aggregated"]["k_5"]
        print(
            f"    {config['label']:<12}: Hit={utility['hit_rate']['mean']:.1%}  "
            f"Prec={utility['precision']['mean']:.1%}  "
            f"Recall={utility['recall']['mean']:.1%}  "
            f"MRR={utility['mrr']['mean']:.3f}  "
            f"nDCG={utility['ndcg']['mean']:.3f}"
        )

    if has_llm:
        print("\n  PHI in Answers (full test set):")
        for config in EVALUATION_CONFIGS:
            summary = results['phi_in_answer'][config['id']]['_summary']
            print(
                f"    {config['label']:<12}: {summary['rate']:.1%} "
                f"(leaked={summary['leaked']}, valid={summary['valid']}, "
                f"failed={summary['failed']}, total={summary['total']})"
            )
        print(f"    sample: {json.dumps(phi_sample)}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n\nResults saved to: {RESULTS_PATH}")

    return results


if __name__ == "__main__":
    run_evaluation()
