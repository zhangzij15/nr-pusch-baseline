"""Aggregate result directories that differ only in the channel seed."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from pusch_baseline.seed_aggregation import aggregate_directories


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dirs", nargs="+", type=Path,
                        help="Directories with a summary.json from run_uplink.py, run_ice_rce.py or pusch_baseline.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the aggregate.")
    args = parser.parse_args(argv)
    try:
        saved = aggregate_directories(args.result_dirs, args.output_dir)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"Seed aggregation failed: {exc}", file=sys.stderr)
        return 2
    print(f"Saved {saved.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
