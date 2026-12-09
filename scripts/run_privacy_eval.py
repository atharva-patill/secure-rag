"""Run the live answer check with a bounded provider wait and capture status."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "jisa_v1"
TIMEOUT_SECONDS = 180


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    load_dotenv(ROOT / ".env")
    from secure_rag.generator import LLM_PROVIDER

    live = bool(os.getenv("HF_API_KEY") and os.getenv("HF_API_KEY") != "dummy-for-test")
    if live and LLM_PROVIDER == "ollama":
        env = os.environ.copy()
        env["HF_API_KEY"] = "dummy-for-test"
        result = subprocess.run([sys.executable, "benchmarks/privacy_eval.py"], cwd=ROOT, env=env)
        status = {
            "status": "skipped_local_provider_disabled" if result.returncode == 0 else "privacy_eval_failed",
            "return_code": result.returncode,
            "traversed_answer_query_count": 0,
            "expected_queries_per_configuration": 100,
            "expected_configurations": 3,
            "expected_total_answer_queries": 300,
            "reason": "Local Ollama answer generation is disabled by the reproduction runner.",
        }
        (REPORTS / "live_answer_status.json").write_text(json.dumps(status, indent=2) + "\n")
        return result.returncode
    if not live:
        result = subprocess.run([sys.executable, "benchmarks/privacy_eval.py"], cwd=ROOT)
        status = {
            "status": "skipped_no_HF_API_KEY" if result.returncode == 0 else "privacy_eval_failed",
            "return_code": result.returncode,
            "traversed_answer_query_count": 0,
            "expected_queries_per_configuration": 100,
            "expected_configurations": 3,
            "expected_total_answer_queries": 300,
            "test_records": 20,
        }
        (REPORTS / "live_answer_status.json").write_text(json.dumps(status, indent=2) + "\n")
        return result.returncode

    log_path = REPORTS / "privacy_eval_live.log"
    started = time.monotonic()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                [sys.executable, "-u", "benchmarks/privacy_eval.py"], cwd=ROOT,
                stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS,
            )
        status = "completed" if completed.returncode == 0 else "failed"
        return_code = completed.returncode
    except subprocess.TimeoutExpired:
        status = "timed_out"
        return_code = None
    elapsed = time.monotonic() - started
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    progress = {}
    current = None
    for line in log_text.splitlines():
        if "Baseline A" in line:
            current = "baseline_a"
        elif "Baseline B" in line:
            current = "baseline_b"
        elif "Secure RAG" in line:
            current = "secure_rag"
        match = re.search(r"Processed (\d+)/(\d+)", line)
        if match and current:
            progress[current] = {"records_completed": int(match.group(1)), "records_total": int(match.group(2))}
    record_queries = 100
    completed_records = sum(item["records_completed"] for item in progress.values())
    attempted = completed_records * 5
    failed = sum(1 for line in log_text.splitlines() if "FAILED " in line)
    summary_path = ROOT / "benchmarks" / "results.json"
    answer_summaries = {}
    if status == "completed" and summary_path.exists():
        payload = json.loads(summary_path.read_text())
        answer_summaries = {key: value.get("_summary", {}) for key, value in payload.get("phi_in_answer", {}).items()}
        if any(item.get("failed", 0) for item in answer_summaries.values()):
            status = "completed_with_provider_failures"
    answer_total = sum(int(item.get("total", 0)) for item in answer_summaries.values())
    answer_valid = sum(int(item.get("valid", 0)) for item in answer_summaries.values())
    answer_failed = sum(int(item.get("failed", 0)) for item in answer_summaries.values())
    result = {
        "status": status,
        "return_code": return_code,
        "elapsed_seconds": round(elapsed, 2),
        "timeout_seconds": TIMEOUT_SECONDS,
        "expected_queries_per_configuration": record_queries,
        "expected_configurations": 3,
        "expected_total_answer_queries": record_queries * 3,
        "progress_checkpoints": progress,
        "attempted_answer_queries_lower_bound": attempted,
        "successful_answer_queries_lower_bound": max(0, attempted - failed),
        "failed_answer_queries": failed,
        "traversed_answer_query_count": answer_total or attempted,
        "valid_answer_count": answer_valid,
        "failed_answer_count": answer_failed or failed,
        "answer_summaries": answer_summaries,
        "log": "reports/jisa_v1/privacy_eval_live.log",
    }
    (REPORTS / "live_answer_status.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if log_text:
        print("\n".join(log_text.splitlines()[-35:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
