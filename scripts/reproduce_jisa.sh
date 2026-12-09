#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p reports/jisa_v1

python3 benchmarks/jisa_eval.py
python3 benchmarks/phase3_ablation.py
python3 scripts/run_privacy_eval.py
python3 benchmarks/threat_model_eval.py
python3 -m pytest tests/
python3 -m ruff check secure_rag tests benchmarks
python3 -m mypy secure_rag
python3 -m pip check
python3 -m build --no-isolation

python3 - <<'PY'
from pathlib import Path
import shutil

source = Path("reports/phase3/ablations.json")
target = Path("reports/jisa_v1/detector_transform_ablations.json")
if source.exists():
    shutil.copyfile(source, target)
privacy = Path("benchmarks/results.json")
if privacy.exists():
    shutil.copyfile(privacy, Path("reports/jisa_v1/privacy_eval.json"))
PY

python3 - <<'PY'
from pathlib import Path
import zipfile
import tarfile

files = list(Path("dist").glob("*.whl"))
if not files:
    raise SystemExit("No wheel found in dist/")
for wheel in files:
    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
        bad = [name for name in members if name.startswith(("tests/", "benchmarks/"))]
        if bad:
            raise SystemExit(f"Packaging hygiene failure in {wheel}: {bad[:5]}")
sdists = list(Path("dist").glob("*.tar.gz"))
if not sdists:
    raise SystemExit("No sdist found in dist/")
for sdist in sdists:
    with tarfile.open(sdist, "r:gz") as archive:
        members = archive.getnames()
        bad = [name for name in members if "/tests/" in name or "/benchmarks/" in name]
        if bad:
            raise SystemExit(f"Packaging hygiene failure in {sdist}: {bad[:5]}")
print(f"Packaging hygiene verified for {len(files)} wheel(s) and {len(sdists)} sdist(s)")
PY

python3 - <<'PY'
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess

root = Path("reports/jisa_v1")
dataset = Path("data/sample_patient_data.txt")
truth = Path("benchmarks/retrieval/ground_truth_v3.json")
outputs = sorted(p for p in root.rglob("*") if p.is_file() and p.name not in {"README.md", "seed_manifest.json", "SHA256SUMS"})
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
try:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
except Exception:
    commit = "unavailable"
source_files = (
    "benchmarks/jisa_eval.py", "benchmarks/threat_model_eval.py",
    "benchmarks/privacy_eval.py", "benchmarks/phase3_ablation.py",
    "secure_rag/pipeline.py", "benchmarks/_common.py",
)
input_files = (
    "data/sample_patient_data.txt", "benchmarks/retrieval/ground_truth_v3.json",
    "benchmarks/dataset.jsonl", "benchmarks/dataset_queries.json",
    "benchmarks/train_test_split.json",
)
packages = {}
for name in ("sentence-transformers", "transformers", "faiss-cpu", "spacy", "numpy"):
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        packages[name] = "not-installed"
manifest = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "source_commit": commit,
    "source_files_sha256": {name: digest(Path(name)) for name in source_files},
    "python": platform.python_version(),
    "packages": packages,
    "dataset": {"path": str(dataset), "sha256": digest(dataset), "records": 120},
    "ground_truth": {"path": str(truth), "sha256": digest(truth), "queries": 605},
    "input_sha256": {name: digest(Path(name)) for name in input_files if Path(name).exists()},
    "experiment_seeds": [42, 43, 44],
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "artifacts": {str(p.relative_to(root)): digest(p) for p in outputs},
}
(root / "seed_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
lines = [f"{digest(Path(name))}  {name}" for name in input_files if Path(name).exists()]
lines.extend(f"{digest(p)}  {p.relative_to(root)}" for p in outputs)
lines.append(f"{digest(root / 'seed_manifest.json')}  reports/jisa_v1/seed_manifest.json")
(root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
print(f"Wrote JISA manifest and hashes for {len(outputs)} frozen artifacts")
PY
