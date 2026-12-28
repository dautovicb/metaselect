"""Reject dense training matrices that cannot fit before fitting any candidate."""
from pathlib import Path

from .metadata import hardware


def available_bytes(proc=Path("/proc/meminfo"), cgroup=Path("/sys/fs/cgroup")):
    limits = [hardware()["ram_bytes"]]
    if proc.exists():
        for line in proc.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
                break
    maximum, current = cgroup / "memory.max", cgroup / "memory.current"
    if maximum.exists() and current.exists():
        value = maximum.read_text().strip()
        if value.isdigit():
            limits.append(max(0, int(value) - int(current.read_text())))
    return min(limits)


def check_matrix(X, train, declared):
    from ..columns import split_columns
    from ..pipelines.preprocessing import category_tokens

    numeric, categorical = split_columns(X, declared)
    width = len(numeric)
    # Process one column at a time. Never materialize the one-hot matrix here.
    for position in categorical:
        column = X.iloc[train, [position]]
        width += category_tokens(column).iloc[:, 0].nunique()
    required = len(train) * width * 8
    available = available_bytes()
    if required > available:
        raise MemoryError(
            f"Dense float64 training matrix ({len(train)} x {width}) requires "
            f"{required} bytes, exceeding {available} available bytes"
        )
