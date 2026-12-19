"""Run the unittest suite in parallel across test modules.

Usage:
    python -B -m pusch_baseline.tests.run_parallel [--workers N] [-v]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
import os
from pathlib import Path
import sys
import time
import traceback
import unittest

from pusch_baseline.simulation import configure_worker_env

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_repo_root_on_path() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if root_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([root_str, *parts]) if parts else root_str


def _run_module(module_name: str, verbosity: int) -> tuple[str, int, bool, float, str]:
    from pusch_baseline.simulation import configure_runtime

    _ensure_repo_root_on_path()
    configure_runtime()
    t0 = time.perf_counter()
    buf = StringIO()
    try:
        suite = unittest.defaultTestLoader.loadTestsFromName(module_name)
        runner = unittest.TextTestRunner(stream=buf, verbosity=verbosity)
        result = runner.run(suite)
        elapsed = time.perf_counter() - t0
        return module_name, result.testsRun, result.wasSuccessful(), elapsed, buf.getvalue()
    except Exception:
        elapsed = time.perf_counter() - t0
        traceback.print_exc(file=buf)
        return module_name, 0, False, elapsed, buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run pusch_baseline unit tests in parallel by module.")
    parser.add_argument("--workers", type=int, default=4, help="Number of worker processes (default: 4).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print verbose unittest output per module.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    _ensure_repo_root_on_path()
    tests_dir = Path(__file__).resolve().parent
    # Schedule the heaviest test modules first (LPT) so one long module does not sit at the tail.
    heavy_order = {
        "test_dmrs_lmmse": 0,
        "test_adaptive_phy_graph": 1,
        "test_tier2_optimizations": 2,
        "test_low_rate_tb": 3,
        "test_simulation": 4,
        "test_rank_one_detector": 5,
        "test_tier1_optimizations": 6,
        "test_mcs_waterfall_channel": 7,
    }
    modules = sorted(
        (f"pusch_baseline.tests.{p.stem}" for p in tests_dir.glob("test_*.py")),
        key=lambda mod: (heavy_order.get(mod.rsplit(".", 1)[-1], 99), mod),
    )
    if not modules:
        print("No test modules found.", file=sys.stderr)
        return 1
    worker_count = min(args.workers, len(modules))
    configure_worker_env(worker_count, inter_threads=1)
    verbosity = 2 if args.verbose else 1
    t_start = time.perf_counter()
    total_tests = 0
    failures: list[tuple[str, str]] = []

    if worker_count == 1:
        results = [_run_module(mod, verbosity) for mod in modules]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            jobs = {pool.submit(_run_module, mod, verbosity): mod for mod in modules}
            try:
                for job in as_completed(jobs):
                    results.append(job.result())
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
        results.sort(key=lambda item: item[0])

    for mod, count, ok, elapsed, output in results:
        total_tests += count
        status = "OK" if ok else "FAIL"
        print(f"[{status:4s}] {mod:48s} ({count:2d} tests, {elapsed:5.2f}s)", flush=True)
        if not ok:
            failures.append((mod, output))
        elif args.verbose:
            print(output, end="", flush=True)

    wall = time.perf_counter() - t_start
    print("-" * 72, flush=True)
    print(f"Ran {total_tests} tests across {len(modules)} modules in {wall:.2f}s ({worker_count} workers)", flush=True)
    if failures:
        for mod, output in failures:
            print(f"\n=== FAILURE: {mod} ===\n{output}", file=sys.stderr)
        return 1
    print("OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
