"""Run selected candidate algorithms on saved holdouts."""
import argparse
import json
from pathlib import Path

from . import ALGORITHMS, ROOT, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--tasks", "--task", nargs="+", type=int)
    selection.add_argument("--all", action="store_true", help="All tasks in the summary")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--collection", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--cache-dir", type=Path, help="OpenML cache shared with the collector (default: data/cache/openml)")
    parser.add_argument("--output", type=Path, default=ROOT / "data/benchmarks")
    parser.add_argument("--config", type=Path, help="JSON estimator overrides by algorithm")
    args = parser.parse_args()
    configs = json.loads(args.config.read_text()) if args.config else {}
    if not isinstance(configs, dict) or not configs.keys() <= set(ALGORITHMS):
        parser.error("Expected a JSON object keyed by algorithm")
    for name, params in configs.items():
        if not isinstance(params, dict) or params.keys() & {
            "n_jobs", "nthread", "device", "random_state", "seed", "gpu_id", "tree_method"
        }:
            parser.error(f"{name}: provide estimator parameters without resource or seed overrides")
    try:
        run(args.collection, args.output, args.tasks, args.algorithms, configs, cache_dir=args.cache_dir)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
