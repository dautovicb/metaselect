"""Run each job in a fresh process with a deadline and one numerical thread."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from . import ROOT
from .results import save_json

PREPARATION_TIMEOUT_SECONDS = 600

THREAD_ENV = {key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
              "BLIS_NUM_THREADS")}


def oom_kills():
    try:
        events = Path("/sys/fs/cgroup/memory.events").read_text().splitlines()
        return int(dict(line.split() for line in events)["oom_kill"])
    except (OSError, KeyError, ValueError):
        return None


def run_worker(directory, job, timeout):
    save_json(directory / "job.json", job)
    output = directory / "out.json"
    output.unlink(missing_ok=True)
    stage = directory / "stage"
    stage.write_text("setup")
    before = oom_kills()
    start = monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "src.benchmark.worker", str(directory)], cwd=ROOT,
            env={**os.environ, **THREAD_ENV, "PYTHONHASHSEED": "42"},
            timeout=timeout, capture_output=True, text=True, errors="replace",
        )
    except subprocess.TimeoutExpired:
        result = dict(status="timeout", stage=stage.read_text(), error_type="TimeoutExpired",
                      error=f"Exceeded {timeout} seconds")
    else:
        if proc.returncode or not output.exists():
            killed = proc.returncode == -9 and before is not None and (oom_kills() or 0) > before
            memory = killed or any(s in proc.stderr for s in ("MemoryError", "bad_alloc", "Out of memory"))
            result = dict(status="memory_limit" if memory else "error", stage=stage.read_text(),
                          error_type="WorkerExit", error=f"Exit {proc.returncode}: {proc.stderr}")
        else:
            result = json.loads(output.read_text())
            if proc.stderr:
                result["warnings"].append(proc.stderr)
    result["elapsed_seconds"] = monotonic() - start
    return result
