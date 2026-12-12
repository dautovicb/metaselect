"""Collect OpenML tasks and save the training and test positions."""
import argparse
import logging
from pathlib import Path

from .collection import PROJECT_ROOT, collect_datasets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10,
                        help="Number of successful datasets requested (default: 10)")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "data/cache/openml")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = collect_datasets(args.limit, args.output_dir, args.cache_dir)
    return 0 if manifest["successful_datasets"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
