"""Full seeded JISA retrieval, transform, and overhead evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.retrieval.metrics import mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from secure_rag.embedding import embed_chunks, _DEFAULT_MODEL_NAME
from secure_rag.pipeline import index_records
from secure_rag.policies import load_policy as load_medical_policy

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "jisa_v1"
DATA = ROOT / "data" / "sample_patient_data.txt"
GT = ROOT / "benchmarks" / "retrieval" / "ground_truth_v3.json"
SEEDS = (42, 43, 44)
K_VALUES = (1, 5, 10)


def run() -> dict:
    blocks = [b.strip() for b in DATA.read_text().split("\n\n") if b.strip()]
    records = {}
    for text in blocks:
        import re
        match = re.search(r"Medical ID:\s*(MRN\d+)", text)
        if match:
            records[match.group(1)] = text
    truth = json.loads(GT.read_text())
    queries = truth["queries"]
    query_vectors = {q["qid"]: embed_chunks([q["question"]]) for q in queries}
    policy = load_medical_policy("medical")
    rows = []
    timing = []
    for seed in SEEDS:
        ordered_ids = list(records)
        random.Random(seed).shuffle(ordered_ids)
        ordered = {rid: records[rid] for rid in ordered_ids}
        start = time.perf_counter()
        raw_build = index_records(ordered, mask_mode="raw", policy=policy, detector_profile="medical")
        raw_build_s = time.perf_counter() - start
        configs = [("raw", "redaction", raw_build, raw_build_s), ("post_retrieval", "redaction", raw_build, 0.0)]
        for transform in ("redaction", "pseudonymisation"):
            start = time.perf_counter()
            built = index_records(ordered, mask_mode="pre_embedding", policy=policy, detector_profile="medical", transform=transform)
            configs.append(("pre_embedding", transform, built, time.perf_counter() - start))
        for mode, transform, built, build_s in configs:
            q_latencies = []
            per_metric = {k: {name: [] for name in ("recall", "precision", "mrr", "ndcg")} for k in K_VALUES}
            for q in queries:
                qstart = time.perf_counter()
                _, indices = built.vector_store.search(query_vectors[q["qid"]], k=max(K_VALUES))
                q_latencies.append(time.perf_counter() - qstart)
                retrieved = [{"record_id": built.chunk_record_ids[int(idx)]} for idx in indices if int(idx) >= 0]
                relevant = set(q["relevant_records"])
                for k in K_VALUES:
                    per_metric[k]["recall"].append(recall_at_k(retrieved, k, relevant_set=relevant))
                    per_metric[k]["precision"].append(precision_at_k(retrieved, k, relevant_set=relevant))
                    per_metric[k]["mrr"].append(mrr_at_k(retrieved, k, relevant_set=relevant))
                    per_metric[k]["ndcg"].append(ndcg_at_k(retrieved, k, relevant_set=relevant))
            row = {"seed": seed, "mode": mode, "transform": transform, "num_records": len(records), "num_queries": len(queries), "index_chunks": len(built.chunks)}
            for k, metrics in per_metric.items():
                for metric, vals in metrics.items():
                    row[f"{metric}@{k}"] = sum(vals) / len(vals)
            rows.append(row)
            timing.append({"seed": seed, "mode": mode, "transform": transform, "indexing_seconds": build_s, "index_vectors": int(built.vector_store.index.ntotal), "vector_bytes": int(built.vector_store.index.ntotal * built.vector_store.dimension * 4), "mean_query_latency_ms": sum(q_latencies) / len(q_latencies) * 1000, "p95_query_latency_ms": sorted(q_latencies)[int(0.95 * (len(q_latencies) - 1))] * 1000})
            print(f"seed={seed} mode={mode} transform={transform} chunks={len(built.chunks)} index={build_s:.1f}s")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "retrieval_utility_by_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (REPORT_DIR / "runtime_storage_by_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(timing[0]))
        writer.writeheader(); writer.writerows(timing)
    manifest = {
        "schema_version": "jisa-eval-v1", "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {"path": "data/sample_patient_data.txt", "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "records": len(records)},
        "ground_truth": {"path": "benchmarks/retrieval/ground_truth_v3.json", "sha256": hashlib.sha256(GT.read_bytes()).hexdigest(), "queries": len(queries), "declared_seed": truth.get("seed")},
        "experiment_seeds": list(SEEDS), "k_values": list(K_VALUES), "embedding_model": _DEFAULT_MODEL_NAME,
        "configurations": ["raw", "post_retrieval", "pre_embedding/redaction", "pre_embedding/pseudonymisation"],
        "retrieval_utility": rows, "runtime_storage": timing,
        "limitations": "Query latency is vector search latency after query embedding; query embedding time is excluded. Vector size is exact float32 payload size for IndexFlatL2 and excludes FAISS metadata.",
    }
    (REPORT_DIR / "retrieval_utility.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    report = run()
    print(f"Saved {len(report['retrieval_utility'])} retrieval rows for {report['dataset']['records']} records / {report['ground_truth']['queries']} queries")
