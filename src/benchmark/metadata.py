"""Identify experiments and record resolved settings and session hardware."""
from datetime import datetime, timezone
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

from . import ROOT, execution
from .results import save_json


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hardware():
    cpu = platform.processor() or platform.machine()
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo")
                    .read_text().splitlines() if line.startswith("model name")), cpu)
        limit = Path("/sys/fs/cgroup/memory.max")
        if limit.exists() and (value := limit.read_text().strip()).isdigit():
            ram = min(ram, int(value))
    elif sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return dict(cpu=cpu, ram_bytes=ram, os=platform.platform())


def experiment(collection, rows, configs, timeout):
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "openml", "xgboost",
                "threadpoolctl", "joblib", "pyarrow")
    versions = {name: version(name) for name in packages}
    versions["python"] = platform.python_version()
    sources = [ROOT / "src/columns.py"]
    for package in ("benchmark", "datasets", "pipelines"):
        # Inventory reports do not affect model training or benchmark resumption.
        sources.extend(path for path in (ROOT / "src" / package).rglob("*.py")
                       if path.name not in {"inventory.py", "audit.py", "groups.py"})
    hashes = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sources}
    files = ["dataset_summary.csv", "run_metadata.json"]
    inputs = {}
    # Hash all pinned splits even when a fresh checkout has no local JSON files.
    # Expanding the smoke selection must not change the batch identity.
    if (collection / "decisions.csv").exists():
        files.append("decisions.csv")
        with (collection / "decisions.csv").open(encoding="utf-8") as stream:
            ledger = {r["task_id"]: r["split_sha256"] for r in csv.DictReader(stream)
                      if r["decision"] in {"added", "reused"}}
        if ledger.keys() != {r["task_id"] for r in rows}:
            raise ValueError("Collection and split ledger disagree")
        for row in rows:
            expected = ledger[row["task_id"]]
            if len(expected) != 64 or len(bytes.fromhex(expected)) != 32:
                raise ValueError("Invalid split digest")
            inputs[row["split_file"]] = expected
    else:
        files.extend(r["split_file"] for r in rows)
    for name in files:
        try:
            inputs[name] = digest((collection / name).read_bytes())
        except OSError:
            inputs[name] = None
    return dict(protocol_sha256=digest((ROOT / "benchmark-protocol.md").read_bytes()),
                source_sha256=hashes, collection_sha256=inputs, versions=versions,
                overrides=configs, timeout_seconds=timeout,
                preparation_timeout_seconds=execution.PREPARATION_TIMEOUT_SECONDS,
                threads=1, seed=42, split_seed=42,
                preprocessing=dict(matrix="dense float64", numeric="training median or zero",
                                   categorical="training one-hot, unknown ignored, missing token M",
                                   standardized=["logistic_regression", "knn"]))


def configuration_name(row, name, batch):
    return f"{name}_{row['total_n_classes']}c_{batch}"


def add_configurations(metadata, rows, algorithms, configs):
    known = metadata["configurations"]
    pending = {}
    for row in rows:
        for name in algorithms:
            key = configuration_name(row, name, metadata["batch_id"])
            if key not in known:
                pending[key] = dict(algorithm=name, n_classes=int(row["total_n_classes"]),
                                    overrides=configs.get(name, {}))
    if pending:
        with TemporaryDirectory() as temp:
            result = execution.run_worker(Path(temp), dict(configurations=pending), None)
        if result["status"] != "ok":
            raise RuntimeError(result["error"])
        known.update(result["configurations"])


def start_session(collection, output, rows, selected, tasks, algorithms, configs, timeout, cache_dir):
    # Hash the full collection so expanding a task selection resumes the same batch.
    spec = experiment(collection, rows, configs, timeout)
    batch = digest(json.dumps(spec, sort_keys=True, allow_nan=False).encode())[:20]
    folder = output / batch
    (folder / "predictions").mkdir(parents=True, exist_ok=True)
    print(f"Batch directory: {folder}", flush=True)
    manifest = folder / "metadata.json"
    metadata = (json.loads(manifest.read_text()) if manifest.exists() else
                dict(batch_id=batch, experiment=spec, configurations={}, sessions={}))
    add_configurations(metadata, selected, algorithms, configs)
    session = uuid.uuid4().hex
    metadata["sessions"][session] = dict(
        started_utc=datetime.now(timezone.utc).isoformat(), collection=str(collection.resolve()),
        cache_directory=str(cache_dir), tasks=tasks, algorithms=algorithms,
        versions=spec["versions"], **hardware())
    save_json(manifest, metadata)
    return folder, session, spec["collection_sha256"]
