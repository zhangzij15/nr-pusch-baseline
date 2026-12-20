"""Run a configured NR uplink sweep and save its plots."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sys

from pusch_baseline import load_config, simulate
from pusch_baseline.__main__ import _parse_snr
from pusch_baseline.outputs import target_throughput_report, write_results
from pusch_baseline.simulation import (
    add_adaptive_phy_argument, add_antenna_arguments, add_seed_arguments, add_worker_thread_arguments,
    apply_antenna_overrides, configure_worker_env, format_antenna_tag, simulate_codebook_comparison,
)


PROJECT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = PROJECT_DIR / "pusch_baseline"
DEFAULT_CONFIG = PACKAGE_DIR / "configs" / "cdl_c_4t64r_codebooks.json"


def _report(point: dict, *, name: str | None = None) -> None:
    prefix = f"[{name}] " if name else ""
    throughput = point.get("thp_wall_clock_mbps", point.get("thp_duty_cycle_mbps", point["thp_scheduled_mbps"]))
    thp_report = target_throughput_report(point) or f"THP {throughput:.3f} Mbps"
    print(
        f"{prefix}SNR {point['snr_db']:>6g} dB | "
        f"BLER {point['bler']:.5g} ({point['tb_errors']}/{point['num_tb']}) | "
        f"{thp_report}",
        flush=True,
    )


def _single_shard(cfg, *, compile_phy: bool = False):
    return simulate(cfg, compile_phy=compile_phy)


def _comparison_shard(cfg, snrs, *, compile_phy: bool = False):
    settings = replace(cfg.sweep, snr_db=snrs)
    return simulate_codebook_comparison(replace(cfg, sweep=settings), compile_phy=compile_phy)


def _shards_per_seed(num_seeds: int, num_snrs: int, workers: int) -> int:
    """Choose SNR shards per seed minimizing parallel waves while preserving CIR sharing."""
    if workers <= 1 or num_snrs <= 1:
        return 1
    if num_seeds == 1:
        return min(workers, num_snrs)
    max_k = min(workers, num_snrs)
    return min(
        range(1, max_k + 1),
        key=lambda k: (
            ((num_seeds * k + workers - 1) // workers) * ((num_snrs + k - 1) // k),
            k,
        ),
    )


def _merge_comparison_shards(shards: dict, snrs: tuple[float, ...]) -> dict:
    snr_list = list(snrs)
    if not snr_list:
        raise ValueError("snrs must contain at least one SNR point")
    first = shards[snr_list[0]][0]
    ordered = [shards[snr] for snr in snr_list]
    combined = {}
    for name, run in first.items():
        base_metadata = run["metadata"]
        if any(shard[name]["metadata"] != base_metadata for shard, _ in ordered):
            raise RuntimeError(f"Inconsistent metadata or channel fingerprints in {name} SNR shards")
        combined[name] = {
            **run,
            "config": {
                **run["config"],
                "sweep": {**run["config"]["sweep"], "snr_db": snr_list},
            },
            "metadata": dict(base_metadata),
            "points": [shard[name]["points"][index] for shard, index in ordered],
        }
    return combined


def _parallel_comparison(cfg, workers, *, compile_phy: bool = False):
    """Share channel generation within each SNR shard and merge in configured order."""
    snrs = cfg.sweep.snr_db
    shard_count = min(workers, len(snrs))
    groups = tuple(snrs[index::shard_count] for index in range(shard_count))
    shards = {}
    with ProcessPoolExecutor(max_workers=shard_count) as executor:
        pending = {
            executor.submit(_comparison_shard, cfg, group, compile_phy=compile_phy): group for group in groups
        }
        try:
            for job in as_completed(pending):
                shard = job.result()
                for index, snr in enumerate(pending[job]):
                    shards[snr] = shard, index
                for name, run in shard.items():
                    for point in run["points"]:
                        _report(point, name=name)
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    return _merge_comparison_shards(shards, snrs)


def _parallel_multi_seed(cfg, seeds: tuple[int, ...], workers: int, *, single: bool, compile_phy: bool = False):
    """Run all (seed, SNR-shard) tasks in a single ProcessPoolExecutor."""
    snrs = cfg.sweep.snr_db
    if single:
        worker_count = min(workers, len(seeds))
        runs_by_seed = {}
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            pending = {
                executor.submit(
                    _single_shard, replace(cfg, sweep=replace(cfg.sweep, seed=seed)), compile_phy=compile_phy,
                ): seed
                for seed in seeds
            }
            try:
                for job in as_completed(pending):
                    seed = pending[job]
                    run = job.result()
                    runs_by_seed[seed] = {"single": run}
                    for point in run["points"]:
                        _report(point, name=f"seed {seed}")
            except BaseException:
                executor.shutdown(wait=True, cancel_futures=True)
                raise
        return {seed: runs_by_seed[seed] for seed in seeds}

    shards_per_seed = _shards_per_seed(len(seeds), len(snrs), workers)
    tasks = []
    for seed in seeds:
        seed_cfg = replace(cfg, sweep=replace(cfg.sweep, seed=seed))
        for index in range(shards_per_seed):
            tasks.append((seed, seed_cfg, snrs[index::shards_per_seed]))
    worker_count = min(workers, len(tasks))
    shards_by_seed = {seed: {} for seed in seeds}
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        pending = {
            executor.submit(_comparison_shard, seed_cfg, group, compile_phy=compile_phy): (seed, group)
            for seed, seed_cfg, group in tasks
        }
        try:
            for job in as_completed(pending):
                seed, group = pending[job]
                shard = job.result()
                for index, snr in enumerate(group):
                    shards_by_seed[seed][snr] = shard, index
                for name, run in shard.items():
                    for point in run["points"]:
                        _report(point, name=f"seed {seed}/{name}")
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    return {seed: _merge_comparison_shards(shards_by_seed[seed], snrs) for seed in seeds}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and plot an NR PUSCH SNR sweep.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="JSON configuration (default: cdl_c_4t64r_codebooks.json).")
    add_antenna_arguments(parser)
    parser.add_argument("--single", action="store_true",
                        help="Run one sweep using the configured grant candidates.")
    parser.add_argument("--output-dir", type=Path, help="New directory for the outputs (default: results/uplink_<UTC>).")
    parser.add_argument("--snr", type=_parse_snr, help="Override the configured SNR list, e.g. --snr=-16,-8,0.")
    parser.add_argument("--num-tb", type=int, help="Override the evaluation TB count per SNR.")
    parser.add_argument("--warmup-tb", type=int, help="Override the OLLA calibration TB count per SNR.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel paired SNR shards for a codebook sweep.")
    add_worker_thread_arguments(parser)
    add_adaptive_phy_argument(parser)
    parser.add_argument("--ue-yaw-offsets", type=_parse_snr,
                        help="Comma-separated CDL UE yaw offsets in degrees, sampled per SRS period.")
    parser.add_argument("--tx-power-mode", choices=("full_power", "per_port"),
                        help="Override the adaptive PUSCH and SRS power model.")
    parser.add_argument("--channel-evolution", choices=("per_period", "continuous"),
                        help="Override CIR continuity across SRS periods.")
    add_seed_arguments(parser)
    args = parser.parse_args(argv)

    try:
        multi_seed = args.seeds is not None and len(args.seeds) > 1
        if args.workers < 1 or (args.single and args.workers != 1 and not multi_seed):
            raise ValueError("--workers must be positive; --single requires one worker unless multiple --seeds are given")
        cfg = load_config(args.config)
        cfg.validate()
        old_rx = cfg.num_rx_ant
        old_snr = cfg.sweep.snr_db
        cfg = apply_antenna_overrides(cfg, args, auto_shift_snr=(args.snr is None))
        snr_auto_shifted = args.snr is None and cfg.sweep.snr_db != old_snr
        if args.compile_phy and cfg.adaptation is None:
            raise ValueError("--compile-phy requires an adaptive configuration")
        sweep_overrides = {}
        if args.snr is not None:
            sweep_overrides["snr_db"] = args.snr
        if args.num_tb is not None:
            sweep_overrides["num_tb_per_snr"] = args.num_tb
        if args.seed is not None:
            sweep_overrides["seed"] = args.seed
        cfg = replace(cfg, sweep=replace(cfg.sweep, **sweep_overrides))
        cfg.sweep.validate()
        if args.ue_yaw_offsets is not None:
            cfg = replace(cfg, channel=replace(cfg.channel, ue_yaw_offsets_deg=args.ue_yaw_offsets))
        if args.tx_power_mode is not None:
            if cfg.adaptation is None:
                raise ValueError("--tx-power-mode requires an adaptive configuration")
            cfg = replace(cfg, adaptation=replace(cfg.adaptation, tx_power_mode=args.tx_power_mode))
        if args.channel_evolution is not None:
            if cfg.adaptation is None:
                raise ValueError("--channel-evolution requires an adaptive configuration")
            cfg = replace(cfg, adaptation=replace(cfg.adaptation, channel_evolution=args.channel_evolution))
        if args.warmup_tb is not None and (cfg.adaptation is None or cfg.adaptation.olla is None):
            raise ValueError("--warmup-tb requires adaptation.olla in the configuration")
        if cfg.adaptation is not None and cfg.adaptation.olla is not None and (
            args.warmup_tb is not None or args.num_tb is not None
        ):
            olla = cfg.adaptation.olla.fit_budget(cfg.sweep.num_tb_per_snr, args.warmup_tb)
            cfg = replace(cfg, adaptation=replace(cfg.adaptation, olla=olla))
        cfg.validate()
        if cfg.channel.kind == "custom":
            raise ValueError('Use the Python simulate API with channel.kind="custom".')
        if not args.single:
            if cfg.adaptation is None or cfg.pusch.num_antenna_ports != 4 or cfg.pusch.precoding != "codebook":
                raise ValueError("Codebook comparison requires adaptive four-port codebook PUSCH")
            if cfg.sweep.target_block_errors is not None:
                raise ValueError("Codebook comparison requires a fixed TB count for all subsets")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = args.output_dir or PROJECT_DIR / "results" / f"uplink_{stamp}"
        if output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {output_dir}")

        ant_tag = format_antenna_tag(cfg.to_dict())
        if cfg.channel.kind == "cdl":
            panel = cfg.channel.bs_panel
            print(
                f"Array {ant_tag} (BS panel {panel.rows}x{panel.cols} "
                f"{panel.polarization}/{panel.polarization_type})",
                flush=True,
            )
        elif ant_tag:
            print(f"Array {ant_tag} ({cfg.channel.kind})", flush=True)
        if snr_auto_shifted:
            print(
                f"Auto-shifted reference SNR for {ant_tag} (from {old_rx}R): "
                f"{', '.join(f'{s:g}' for s in cfg.sweep.snr_db)} dB",
                flush=True,
            )

        if cfg.adaptation is not None and cfg.adaptation.olla is not None:
            olla = cfg.adaptation.olla
            print(f"Target BLER {olla.target_bler:.1%} | {olla.warmup_tb} warmup TBs and "
                  f"{cfg.sweep.num_tb_per_snr} measurement TBs per SNR", flush=True)

        if args.seeds is None:
            effective_workers = 1 if args.single else min(args.workers, len(cfg.sweep.snr_db))
        elif args.single:
            effective_workers = min(args.workers, len(args.seeds))
        else:
            shards_per_seed = _shards_per_seed(len(args.seeds), len(cfg.sweep.snr_db), args.workers)
            effective_workers = min(args.workers, len(args.seeds) * shards_per_seed)
        configure_worker_env(
            effective_workers, override_intra_threads=args.intra_threads, override_inter_threads=args.inter_threads,
        )

        def run_once(run_cfg):
            if args.single:
                return {"single": simulate(run_cfg, on_point=_report, compile_phy=args.compile_phy)}

            def progress(phase, done, total):
                if total >= 200:
                    print(f"{phase} | {done}/{total} TB per SNR", flush=True)

            if args.workers > 1 and len(run_cfg.sweep.snr_db) > 1:
                runs = _parallel_comparison(run_cfg, args.workers, compile_phy=args.compile_phy)
            else:
                runs = simulate_codebook_comparison(
                    run_cfg, on_point=lambda name, point: _report(point, name=name), on_progress=progress,
                    compile_phy=args.compile_phy,
                )
            return runs

        def save_run(directory, runs):
            if args.single:
                return write_results(directory, **runs["single"])
            from pusch_baseline.comparison_outputs import write_comparison

            return write_comparison(directory, runs)

        if args.seeds is None:
            saved_dir = save_run(output_dir, run_once(cfg))
        else:
            from pusch_baseline.seed_aggregation import aggregate_seed_runs, write_seed_aggregate

            if effective_workers > 1:
                runs_by_seed = _parallel_multi_seed(
                    cfg, args.seeds, args.workers, single=args.single, compile_phy=args.compile_phy,
                )
            else:
                runs_by_seed = {}
                for seed in args.seeds:
                    print(f"=== Channel seed {seed} ===", flush=True)
                    seed_cfg = replace(cfg, sweep=replace(cfg.sweep, seed=seed))
                    runs_by_seed[seed] = run_once(seed_cfg)
            aggregate_seed_runs(runs_by_seed)
            output_dir.mkdir(parents=True, exist_ok=False)
            for seed in args.seeds:
                seed_dir = save_run(output_dir / f"seed_{seed}", runs_by_seed[seed])
                print(f"Saved {seed_dir.resolve()}", flush=True)
            saved_dir = write_seed_aggregate(output_dir / "aggregate", runs_by_seed)
        print(f"Saved {saved_dir.resolve()}")
        return 0
    except (AssertionError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"PUSCH simulation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
