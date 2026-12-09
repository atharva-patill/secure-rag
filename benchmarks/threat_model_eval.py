"""Deterministic Paper 1 attacker-perspective evaluation.

The harness measures exposure in chunks and retrieved contexts. The embedding
probe is a retrieval probe only; it does not claim inversion of vector values.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

from benchmarks._common import build_index_with_record_map, loose_match, normalize
from secure_rag.embedding import embed_chunks

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "jisa_v1"
DATA_PATH = ROOT / "data" / "sample_patient_data.txt"
GT_PATH = ROOT / "benchmarks" / "retrieval" / "ground_truth_v3.json"
K = 5
PII = {
    "name": re.compile(r"(?m)^([^,\n]+), a \d+-year-old"),
    "mrn": re.compile(r"\bMRN\d+\b"),
    "phone": re.compile(r"\b\d{10}\b"),
    "aadhaar": re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _records() -> dict[str, dict]:
    blocks = [b.strip() for b in DATA_PATH.read_text().split("\n\n") if b.strip()]
    out = {}
    for text in blocks:
        match = re.search(r"Medical ID:\s*(MRN\d+)", text)
        if match:
            out[match.group(1)] = {"record_id": match.group(1), "text": text}
    return out


def _entities(text: str) -> list[str]:
    return [match.group(0) for pattern in PII.values() for match in pattern.finditer(text)]


def _entity_map(text: str) -> dict[str, list[str]]:
    return {label: [m.group(0) for m in pattern.finditer(text)] for label, pattern in PII.items()}


def _leak_values(values: list[str], text: str) -> list[str]:
    return [value for value in values if normalize(value) in normalize(text) or loose_match(value, text)]


def run() -> dict:
    records = _records()
    truth = json.loads(GT_PATH.read_text())
    values = {rid: _entities(record["text"]) for rid, record in records.items()}
    raw_build = build_index_with_record_map(records, mask_mode="raw")
    builds = {
        "raw": raw_build,
        "post_retrieval": raw_build,
        "pre_embedding": build_index_with_record_map(records, mask_mode="pre_embedding"),
    }

    storage = {}
    artifact_dir = REPORT_DIR / "storage_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    saved_chunks = {}
    for mode, (store, chunks, chunk_ids) in builds.items():
        artifact_mode = "raw" if mode in {"raw", "post_retrieval"} else "pre_embedding"
        if artifact_mode not in saved_chunks:
            rows = [{"chunk_id": i, "record_id": rid, "text": chunk} for i, (chunk, rid) in enumerate(zip(chunks, chunk_ids))]
            chunk_path = artifact_dir / f"{artifact_mode}_chunks.jsonl"
            chunk_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            vectors = store.index.reconstruct_n(0, store.index.ntotal)
            vector_path = artifact_dir / f"{artifact_mode}_vectors.npy"
            np.save(vector_path, np.asarray(vectors, dtype="float32"))
            persisted_rows = [json.loads(line) for line in chunk_path.read_text(encoding="utf-8").splitlines()]
            saved_chunks[artifact_mode] = {
                "chunks": [row["text"] for row in persisted_rows],
                "record_ids": [row["record_id"] for row in persisted_rows],
                "chunk_path": chunk_path,
                "vector_path": vector_path,
            }
        persisted = saved_chunks[artifact_mode]
        per_record = {}
        for rid in records:
            text = "\n".join(c for c, owner in zip(persisted["chunks"], persisted["record_ids"]) if owner == rid)
            per_record[rid] = _leak_values(values[rid], text)
        storage[mode] = {
            "records_with_residual_pii": sum(bool(v) for v in per_record.values()),
            "residual_values": sum(map(len, per_record.values())),
            "per_record_residual_values": per_record,
            "chunk_count": len(chunks),
            "vector_count": int(store.index.ntotal),
            "vector_bytes": int(store.index.ntotal * store.dimension * 4),
            "persisted_chunk_artifact": str(persisted["chunk_path"].relative_to(ROOT)),
            "persisted_vector_artifact": str(persisted["vector_path"].relative_to(ROOT)),
            "artifact_sha256": {
                "chunks": _sha(persisted["chunk_path"]),
                "vectors": _sha(persisted["vector_path"]),
            },
            "shared_index_with": "raw" if mode == "post_retrieval" else None,
        }

    payload = {"raw": {"values": 0, "payloads": 0}, "post_retrieval": {"values": 0, "payloads": 0}, "pre_embedding": {"values": 0, "payloads": 0}}
    retrieval = {mode: {"queries": 0, "leaking_queries": 0, "leaked_values": 0, "targeted_entity_queries": 0, "targeted_entity_recoveries": 0, "targeted_entity_values_recovered": 0, "top_k": K} for mode in builds}
    query_specs = [(q["question"], q.get("relevant_records", []), q["qid"]) for q in truth["queries"]]
    targeted_values = {}
    # Add explicit targeted sweeps: one query per record and entity category.
    for rid, record in records.items():
        for label, category_values in _entity_map(record["text"]).items():
            if category_values:
                qid = f"target:{rid}:{label}"
                query_specs.append((f"What is the patient's {label}? {category_values[0]}", [rid], qid))
                targeted_values[qid] = category_values[0]

    unique_queries = list(dict.fromkeys(q for q, _, _ in query_specs))
    query_vectors = embed_chunks(unique_queries)
    embedded_queries = {q: query_vectors[i : i + 1] for i, q in enumerate(unique_queries)}
    from benchmarks._common import mask_text_for_production

    post_masked_chunks = {chunk: mask_text_for_production(chunk) for chunk in builds["post_retrieval"][1]}
    for mode, (store, chunks, chunk_ids) in builds.items():
        for q, relevant_ids, qid in query_specs:
            q_vec = embedded_queries[q]
            distances, indices = store.search(q_vec, k=K)
            top = [int(idx) for idx in indices if idx >= 0]
            context = "\n".join(chunks[idx] for idx in top)
            exposed = []
            for idx in top:
                exposed.extend(_leak_values(values.get(chunk_ids[idx], []), chunks[idx]))
            # Post-retrieval is the exact context sent to generation after masking.
            if mode == "post_retrieval":
                context = "\n".join(post_masked_chunks[chunks[idx]] for idx in top)
                exposed = [v for rid in (chunk_ids[idx] for idx in top) for v in _leak_values(values.get(rid, []), context)]
            payload[mode]["payloads"] += 1
            payload[mode]["values"] += len(set(exposed))
            leaked = _leak_values([v for rid in (chunk_ids[idx] for idx in top) for v in values.get(rid, [])], context)
            retrieval[mode]["queries"] += 1
            retrieval[mode]["leaking_queries"] += bool(leaked)
            retrieval[mode]["leaked_values"] += len(set(leaked))
            if qid.startswith("target:"):
                retrieval[mode]["targeted_entity_queries"] += 1
                target_recovered = bool(_leak_values([targeted_values[qid]], context))
                retrieval[mode]["targeted_entity_recoveries"] += target_recovered
                retrieval[mode]["targeted_entity_values_recovered"] += target_recovered

    for mode in storage:
        storage[mode]["nearest_neighbor_entity_recovery_probe"] = {
            "targeted_queries": retrieval[mode]["targeted_entity_queries"],
            "recovered_target_entities": retrieval[mode]["targeted_entity_recoveries"],
            "recovery_rate": (
                retrieval[mode]["targeted_entity_recoveries"]
                / retrieval[mode]["targeted_entity_queries"]
                if retrieval[mode]["targeted_entity_queries"]
                else None
            ),
            "note": "Nearest-neighbor retrieval of source chunks; not embedding-vector inversion.",
        }

    answer_path = REPORT_DIR / "live_answer_status.json"
    if answer_path.exists():
        answer_status = json.loads(answer_path.read_text())
    else:
        answer_status = {
            "status": "live_status_not_recorded" if os.getenv("HF_API_KEY") and os.getenv("HF_API_KEY") != "dummy-for-test" else "skipped_no_HF_API_KEY",
            "traversed_answer_query_count": 0,
            "expected_queries_per_configuration": 100,
            "expected_configurations": 3,
            "expected_total_answer_queries": 300,
            "test_records": 20,
        }
    privacy_results_path = ROOT / "benchmarks" / "results.json"
    if answer_status.get("status") == "completed" and privacy_results_path.exists():
        privacy_results = json.loads(privacy_results_path.read_text())
        summaries = {name: data.get("_summary", {}) for name, data in privacy_results.get("phi_in_answer", {}).items()}
        answer_status["answer_summaries"] = summaries
        answer_status["traversed_answer_query_count"] = sum(int(v.get("total", 0)) for v in summaries.values())
    result = {
        "schema_version": "jisa-threat-model-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {"path": "data/sample_patient_data.txt", "sha256": _sha(DATA_PATH), "records": len(records)},
        "ground_truth": {"path": "benchmarks/retrieval/ground_truth_v3.json", "sha256": _sha(GT_PATH), "queries": len(truth["queries"])},
        "attacker_perspectives": {
            "storage_vector_db_attacker": storage,
            "service_external_provider_observer": {"context_payload_pii_exposure": payload, "phi_in_answer": answer_status},
            "retrieval_attacker": retrieval,
        },
        "interpretation": "Vector probes measure retrieval of entity-bearing source chunks, not inversion of embedding vectors.",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "threat_model.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({"records": result["dataset"]["records"], "ground_truth_queries": result["ground_truth"]["queries"], "attacker_sweeps": result["attacker_perspectives"]["retrieval_attacker"]["raw"]["queries"], "phi_in_answer": result["attacker_perspectives"]["service_external_provider_observer"]["phi_in_answer"]}, indent=2))
