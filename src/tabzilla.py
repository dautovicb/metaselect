"""Build the TabZilla classification collection alongside the frozen CC18 inputs."""
import csv
import hashlib
import json
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .benchmark.inventory import audit_collection
from .datasets.collection import PROJECT_ROOT, collect_datasets
from .datasets.loader import load_saved_task

BASE = PROJECT_ROOT / "data/processed"
OUTPUT = PROJECT_ROOT / "data/tabzilla"
CACHE = PROJECT_ROOT / "data/cache/openml"
REVISION = "dd2f32cee8c404b30f61efa55577572c6680ab99"
# Same prediction problem under different OpenML IDs or encodings.
ALIASES = {
    3952: (2076, "chess endgame"),
    3953: (7592, "Adult training subset"),
    9987: (9986, "gas drift with concentration column"),
    146192: (146821, "car evaluation"),
    146206: (3954, "MAGIC telescope"),
    146818: (29, "Australian imputed credit approval"),
}


def records(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def fingerprint(row, cache):
    """Compare matching shapes independently of row order, index and column names."""
    X, y = load_saved_task(row, cache)
    frame = pd.concat([X, y], axis=1)
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(np.sort(hashes).tobytes()).hexdigest()


def deduplicate(rows, cache, original=frozenset()):
    """First retained task wins. Pass original CC18 rows first, then ascending IDs."""
    seen, shapes, duplicates = {}, {}, {}
    for row in rows:
        task = int(row["task_id"])
        shape = (row["total_n_samples"], row["total_n_features"])
        keys = [("dataset_id", row["dataset_id"])]
        if row["dataset_md5"]:
            keys.append(("dataset_md5", row["dataset_md5"]))
        match = next(((seen[key], key[0]) for key in keys if key in seen), None)
        if task in ALIASES:
            match = ALIASES[task]
        if not match and task not in original and shape in shapes:
            peers = shapes[shape]
            value = fingerprint(row, cache)
            for peer in peers:
                if "fingerprint" not in peer:
                    peer["fingerprint"] = fingerprint(peer, cache)
                if peer["fingerprint"] == value:
                    match = (int(peer["task_id"]), "same labeled rows")
                    break
        if match:
            duplicates[task] = match
        else:
            seen.update(dict.fromkeys(keys, task))
            shapes.setdefault(shape, []).append(row.copy())
    return duplicates


def build(directory, base=BASE, cache=CACHE):
    source = records(OUTPUT / "source.csv")
    expected = {int(r["task_id"]): int(r["dataset_id"]) for r in source
                if r["task_type"] == "classification"}
    if len({int(r["task_id"]) for r in source}) != len(source):
        raise ValueError("Duplicate task in source manifest")
    old = records(base / "dataset_summary.csv")
    original = {int(r["task_id"]) for r in old}
    additions = sorted(expected.keys() - original)
    manifest = collect_datasets(len(additions), directory, cache, tasks=additions)
    failures = records(directory / "failed_datasets.csv")
    # Keep the original protocol even for rare classes. Never publish a partial
    # collection because of a network, cache or extraction failure.
    if any(r["stage"] != "split" or r["error_type"] != "ValueError" for r in failures):
        raise RuntimeError((directory / "failed_datasets.csv").read_text())
    excluded = {int(r["task_id"]): r["reason"] for r in failures}

    rows = old + records(directory / "dataset_summary.csv")
    observed = {int(r["task_id"]): int(r["dataset_id"]) for r in rows + failures}
    if len(rows + failures) != len(expected) or observed != expected:
        raise ValueError("Task or dataset IDs differ from the pinned TabZilla manifest")
    duplicates = deduplicate(rows, cache, original)
    retained = sorted(expected.keys() - duplicates.keys() - excluded.keys())
    if original - set(retained) or any(ref not in retained for ref, _ in duplicates.values()):
        raise ValueError("Duplicate decision would drop a baseline or canonical task")

    for name in ("dataset_summary.csv", "meta_features.csv"):
        combined = records(base / name) + records(directory / name)
        with (directory / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=combined[0], lineterminator="\n")
            writer.writeheader()
            for row in sorted(combined, key=lambda r: int(r["task_id"])):
                if int(row["task_id"]) not in duplicates:
                    writer.writerow(row)

    for row in old:
        shutil.copyfile(base / row["split_file"], directory / row["split_file"])
    for task in duplicates:
        (directory / f"splits/task_{task}.json").unlink()

    manifest.update(source="tabzilla", revision=REVISION, reused_task_ids=sorted(original),
                    requested_limit=len(expected),
                    source_sha256=hashlib.sha256((OUTPUT / "source.csv").read_bytes()).hexdigest(),
                    baseline_sha256=hashlib.sha256((base / "run_metadata.json").read_bytes()).hexdigest(),
                    suite_task_ids=retained, successful_datasets=len(retained),
                    duplicate_tasks=len(duplicates), cache_directory="data/cache/openml")
    (directory / "run_metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
    inventory = audit_collection(directory)
    if not inventory.usability_status.eq("usable").all():
        raise ValueError("Expanded collection failed the inventory audit")
    inventory.to_csv(directory / "benchmark_inventory.csv", index=False)

    with (directory / "decisions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task_id", "decision", "canonical_task_id", "reason", "split_sha256"])
        for row in source:
            task = int(row["task_id"])
            if task in duplicates:
                writer.writerow([task, "duplicate", *duplicates[task], ""])
            elif task not in expected or task in excluded:
                writer.writerow([task, "excluded", "", excluded.get(task, row["task_type"]), ""])
            else:
                split = directory / f"splits/task_{task}.json"
                status = "reused" if task in original else "added"
                writer.writerow([task, status, task, "", hashlib.sha256(split.read_bytes()).hexdigest()])


def main():
    logging.basicConfig(level=logging.INFO)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        directory = Path(tmp)
        build(directory)
        for name in ("decisions.csv", "dataset_summary.csv", "meta_features.csv",
                     "benchmark_inventory.csv", "failed_datasets.csv"):
            saved = OUTPUT / name
            if saved.exists() and saved.read_bytes() != (directory / name).read_bytes():
                raise ValueError(f"Rebuilt {name} differs from frozen collection")
        for path in directory.iterdir():
            if path.name == "run_metadata.json" and (OUTPUT / path.name).exists():
                continue
            if path.is_dir():
                shutil.copytree(path, OUTPUT / path.name, dirs_exist_ok=True)
            else:
                path.replace(OUTPUT / path.name)


if __name__ == "__main__":
    main()
