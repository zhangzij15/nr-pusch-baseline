"""Combine runs that differ only in the channel seed."""

from __future__ import annotations

from io import BytesIO
from itertools import combinations
import json
from math import isclose, isfinite, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from .config import is_finite_number, loads_strict_json, normalize_config_value
from .outputs import (
    _observed_throughput_field, atomic_open, ensure_new_output_dir, format_antenna_tag, write_csv,
)
from .throughput_statistics import index_snr_points, validate_pairing_sources


def _mean_ci95(values):
    """Return the mean and Student-t 95% interval over independent seeds."""
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Seed aggregation requires finite numeric observations")
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(values.mean())
        if not isfinite(mean):
            raise ValueError("Mean over seeds overflowed to a non-finite value")
        if values.size < 2:
            return mean, None, None
        std = float(values.std(ddof=1))
        half = float(student_t.ppf(0.975, values.size - 1)) * std / sqrt(values.size)
        low, high = mean - half, mean + half
    if not (isfinite(std) and isfinite(half) and isfinite(low) and isfinite(high)):
        raise ValueError("Confidence interval over seeds overflowed to a non-finite value")
    return mean, std, [low, high]


def _is_run_record(value) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("config"), dict)
        and isinstance(value.get("points"), list)
        and ("metadata" not in value or isinstance(value["metadata"], dict))
    )


def _run_metadata(run) -> dict:
    if not isinstance(run, dict):
        raise ValueError("Each simulation run must be a JSON object")
    if "metadata" not in run:
        return {}
    metadata = run["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("Run metadata must be a JSON object when present")
    return metadata


def load_runs(summary_path: str | Path) -> dict[str, dict]:
    """Read a single-seed simulation summary.json written by any runner as {variant: run}."""
    data = loads_strict_json(Path(summary_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{summary_path} is not a simulation summary")
    if "runs" in data:
        runs = data["runs"]
        if not isinstance(runs, dict) or not runs or not all(_is_run_record(run) for run in runs.values()):
            raise ValueError(f"{summary_path} does not contain valid per-variant simulation runs")
        return runs
    if _is_run_record(data):
        return {"single": data}
    raise ValueError(f"{summary_path} is not a single-seed simulation summary")


def _seed_of(runs: dict[str, dict]) -> int:
    seeds = set()
    for run in runs.values():
        if not isinstance(run, dict) or not isinstance(run.get("config"), dict):
            raise ValueError("Each simulation run must contain a config object")
        sweep = run["config"].get("sweep")
        if not isinstance(sweep, dict):
            raise ValueError("Simulation config must contain a sweep object")
        if "seed" not in sweep or type(sweep["seed"]) is not int:
            raise ValueError("Simulation seed must be an integer")
        seeds.add(sweep["seed"])
    if len(seeds) != 1:
        raise ValueError("Every variant of one run must use the same seed")
    return seeds.pop()


def _canonical_config_without_seed(run: dict) -> str:
    config = run["config"]
    if not isinstance(config, dict):
        raise ValueError("Simulation config must be a JSON object")
    sweep = config.get("sweep", {})
    if not isinstance(sweep, dict):
        raise ValueError("Simulation config must contain a sweep object")
    normalized = normalize_config_value({**config, "sweep": {**sweep, "seed": None}})
    return json.dumps(normalized, sort_keys=True, allow_nan=False)


def _aligned_window(metadata):
    """Archived reanalyses keep the source sweep and record their actual TB window separately."""
    if "aligned_reanalysis" not in metadata:
        return None
    window = metadata["aligned_reanalysis"]
    if not isinstance(window, dict):
        raise ValueError("Invalid aligned reanalysis window")
    warmup, length = window.get("warmup_tb"), window.get("measurement_tb")
    if type(warmup) is not int or warmup < 0 or type(length) is not int or length < 1:
        raise ValueError("Invalid aligned reanalysis window")
    return warmup, length


def _validate_measurement(point, field, sweep, window, label):
    blocks, errors = point.get("num_tb"), point.get("tb_errors")
    if type(blocks) is not int or blocks < 1 or type(errors) is not int or not 0 <= errors <= blocks:
        raise ValueError(f"{label} requires integer counts with num_tb > 0 and 0 <= tb_errors <= num_tb")
    # Older summaries may omit the budget. With a recorded budget only the
    # configured error target can end a measurement before all TBs are sent.
    if window is not None and blocks != window[1]:
        raise ValueError(f"{label} has num_tb inconsistent with the aligned window")
    if "num_tb_per_snr" in sweep:
        budget = sweep["num_tb_per_snr"]
        target = sweep.get("target_block_errors")
        minimum = sweep.get("min_tb_per_snr", 1)
        if type(budget) is not int or blocks > budget:
            raise ValueError(f"{label} has num_tb exceeding or incompatible with num_tb_per_snr")
        if target is not None and (type(target) is not int or not 1 <= target <= budget
                                   or type(minimum) is not int or not 1 <= minimum <= budget):
            raise ValueError(f"{label} has invalid early stopping settings for num_tb_per_snr")
        if window is None and blocks < budget and (target is None or blocks < minimum or errors < target):
            raise ValueError(f"{label} has num_tb below budget without meeting the early stopping conditions")
    bler = point.get("bler")
    if type(bler) not in (int, float) or not 0 <= bler <= 1 or not isclose(bler, errors / blocks):
        raise ValueError(f"{label} has inconsistent BLER and transport block counts")
    throughput = point.get(field)
    if not is_finite_number(throughput) or throughput < 0:
        raise ValueError(f"{label} requires a finite nonnegative {field}")


def aggregate_seed_runs(runs_by_seed: dict[int, dict[str, dict]]) -> dict:
    """Average throughput and BLER over seeds and report between-seed intervals."""
    if not isinstance(runs_by_seed, dict) or not runs_by_seed:
        raise ValueError("At least one seeded run is required")
    if any(type(seed) is not int for seed in runs_by_seed):
        raise ValueError("Seed keys must be integers")
    seeds = sorted(runs_by_seed)
    if not all(isinstance(runs_by_seed[seed], dict) for seed in seeds):
        raise ValueError("Each seeded run must map variant names to run objects")
    names = list(runs_by_seed[seeds[0]])
    if not names:
        raise ValueError("Each seeded run must contain at least one variant")
    expected_names = set(names)
    expected_configs = None
    for seed in seeds:
        runs = runs_by_seed[seed]
        if runs.keys() != expected_names:
            raise ValueError(f"Seed {seed} has variants {list(runs)}, expected {names}")
        recorded_seed = _seed_of(runs)
        if seed != recorded_seed:
            raise ValueError(f"Seed key {seed} does not match recorded simulation seed {recorded_seed}")
        configs = {name: _canonical_config_without_seed(run) for name, run in runs.items()}
        if expected_configs is None:
            expected_configs = configs
        elif configs != expected_configs:
            raise ValueError("The runs differ in more than the channel seed")
    # Historical summaries identify TensorFlow by version. Older files without
    # runtime metadata can still be aggregated with each other.
    runtime_keys = ("backend", "sionna_version", "torch_version", "tensorflow_version", "device")
    runtimes = set()
    windows = set()
    for runs in runs_by_seed.values():
        for run in runs.values():
            metadata = _run_metadata(run)
            windows.add(_aligned_window(metadata))
            entry = []
            for key in runtime_keys:
                value = metadata.get(key)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"Run metadata.{key} must be a string when present")
                entry.append(value)
            runtimes.add(tuple(entry))
    if len(runtimes) != 1:
        raise ValueError("Seed aggregation requires the same simulator backend, versions and device")
    if len(windows) != 1:
        raise ValueError("Seed aggregation requires the same measurement window")
    window = windows.pop()
    tables = {name: {} for name in names}
    expected_snrs = {}
    for seed in seeds:
        runs = runs_by_seed[seed]
        if len(runs) > 1:
            validate_pairing_sources(runs)
        for name in names:
            points = index_snr_points(runs[name], f"Seed {seed} of {name}")
            if name not in expected_snrs:
                expected_snrs[name] = set(points)
            elif set(points) != expected_snrs[name]:
                raise ValueError(f"Seed {seed} of {name} covers different SNR points")
            known = tables[name]
            for snr, point in points.items():
                known.setdefault(snr, {})[seed] = point
    field = _observed_throughput_field([point for table in tables.values()
                                        for by_seed in table.values() for point in by_seed.values()])

    rows = []
    for name in names:
        table = tables[name]
        for snr in sorted(table):
            by_seed = table[snr]
            for seed, point in by_seed.items():
                sweep = runs_by_seed[seed][name]["config"]["sweep"]
                _validate_measurement(point, field, sweep, window, f"Seed {seed} of {name} at {snr:g} dB")
            thp = [by_seed[seed][field] for seed in seeds]
            mean, std, interval = _mean_ci95(thp)
            errors = sum(by_seed[seed]["tb_errors"] for seed in seeds)
            blocks = sum(by_seed[seed]["num_tb"] for seed in seeds)
            rows.append({
                "variant": name, "snr_db": snr, "num_seeds": len(seeds),
                "throughput_mean_mbps": mean, "throughput_std_mbps": std,
                "throughput_ci95_mbps": interval,
                "pooled_bler": errors / blocks, "pooled_num_tb": blocks,
                "per_seed_throughput_mbps": thp,
                "per_seed_bler": [by_seed[seed]["bler"] for seed in seeds],
            })

    differences = []
    for name_a, name_b in combinations(names, 2):
        if expected_snrs[name_a] != expected_snrs[name_b]:
            raise ValueError(f"Variants {name_a} and {name_b} cover different SNR points")
        for snr in sorted(tables[name_a]):
            diff = [tables[name_a][snr][seed][field] - tables[name_b][snr][seed][field] for seed in seeds]
            mean, std, interval = _mean_ci95(diff)
            differences.append({
                "variant_a": name_a, "variant_b": name_b, "snr_db": snr, "num_seeds": len(seeds),
                "difference_mean_mbps": mean, "difference_std_mbps": std,
                "difference_ci95_mbps": interval, "per_seed_difference_mbps": diff,
            })
    antenna_tags = {
        format_antenna_tag(run.get("config"), _run_metadata(run))
        for runs in runs_by_seed.values()
        for run in runs.values()
    }
    antenna_config = next(iter(antenna_tags)) if len(antenna_tags) == 1 and "" not in antenna_tags else None
    summary = {
        "throughput_field": field,
        "seeds": seeds,
        "method": ("each seed is one independent channel drop; mean over seeds with a Student-t 95% interval; "
                   "differences pair variants within each seed; BLER pools TBs over seeds"),
        "points": rows,
        "paired_differences": differences,
    }
    if antenna_config is not None:
        summary["antenna_config"] = antenna_config
    return summary


def _aggregate_figure(summary: dict) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7.2, 4.6), dpi=180, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    variants = list(dict.fromkeys(row["variant"] for row in summary["points"]))
    for index, name in enumerate(variants):
        rows = [row for row in summary["points"] if row["variant"] == name]
        snr = [row["snr_db"] for row in rows]
        mean = [row["throughput_mean_mbps"] for row in rows]
        intervals = [row["throughput_ci95_mbps"] for row in rows]
        yerr = None
        if all(interval is not None for interval in intervals):
            yerr = np.array([[m - low for m, (low, _) in zip(mean, intervals)],
                             [high - m for m, (_, high) in zip(mean, intervals)]])
        axes.errorbar(snr, mean, yerr=yerr, marker="os^Dv<>"[index % 7], markerfacecolor="none",
                      capsize=3, linewidth=1.6, label=name)
    count = len(summary["seeds"])
    ant_tag = summary.get("antenna_config")
    ant_suffix = f" ({ant_tag})" if isinstance(ant_tag, str) and ant_tag.strip() else ""
    axes.set_title(f"Mean throughput over {count} channel seed{'s' if count != 1 else ''}"
                   + (" (95% Student-t interval)" if count > 1 else "")
                   + ant_suffix)
    axes.set_xlabel("Reference SNR (dB)")
    axes.set_ylabel("Mean throughput (Mbit/s)")
    axes.set_ylim(bottom=0)
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(visible=True, axis="y", color="#DDE3EA", linewidth=0.7)
    axes.legend(framealpha=0.95, edgecolor="#DDE3EA", fontsize=8.5)
    with BytesIO() as stream:
        figure.canvas.print_png(stream)
        return stream.getvalue()


def write_seed_aggregate(output_dir: str | Path, runs_by_seed: dict[int, dict[str, dict]]) -> Path:
    """Write the multi-seed summary, CSV tables and mean throughput plot."""
    directory = ensure_new_output_dir(output_dir)
    summary = aggregate_seed_runs(runs_by_seed)
    text = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
    png = _aggregate_figure(summary)
    directory.mkdir(parents=True, exist_ok=False)
    with atomic_open(directory / "summary.json", "w", encoding="utf-8") as stream:
        stream.write(text + "\n")
    write_csv(directory / "results.csv", summary["points"])
    if summary["paired_differences"]:
        write_csv(directory / "paired_differences.csv", summary["paired_differences"])
    with atomic_open(directory / "THP_vs_SNR_seed_mean.png", "wb") as stream:
        stream.write(png)
    return directory


def aggregate_directories(result_dirs, output_dir) -> Path:
    """Aggregate existing result directories whose runs differ only in seed."""
    runs_by_seed = {}
    for result_dir in result_dirs:
        runs = load_runs(Path(result_dir) / "summary.json")
        seed = _seed_of(runs)
        if seed in runs_by_seed:
            raise ValueError(f"Seed {seed} appears more than once")
        runs_by_seed[seed] = runs
    return write_seed_aggregate(output_dir, runs_by_seed)
