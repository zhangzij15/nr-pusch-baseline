"""Measure and plot all usable rows of NR PUSCH MCS Table 1."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import json
from math import isfinite
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, gettempdir

from pusch_baseline.config import loads_strict_json, normalize_config_value
from pusch_baseline.mcs_waterfall import (
    WATERFALL_REVISION, checkpoint_source, sample_curve, validated_checkpoints, waterfall_snr_grid,
)
from pusch_baseline.outputs import atomic_open, format_antenna_tag, write_csv


PROJECT = Path(__file__).resolve().parent
PACKAGE = PROJECT / "pusch_baseline"
DEFAULT_CONFIG = PACKAGE / "configs" / "cdl_c_4t64r_codebooks.json"
MCS_ROWS = tuple(range(29))
_weight_locks = ()


def _mcs_lpt_key(mcs: int) -> tuple[int, int]:
    """Order heavier mid/high-rate 64-QAM and 16-QAM LDPC rows first for worker load balance."""
    if 17 <= mcs <= 24:
        return (0, -mcs)
    if 10 <= mcs <= 16:
        return (1, -mcs)
    if mcs >= 25:
        return (2, -mcs)
    return (3, -mcs)


def _init_worker(weight_locks):
    global _weight_locks
    _weight_locks = weight_locks


def _atomic_write_text(path: Path, text: str) -> None:
    with atomic_open(path, "w", encoding="utf-8") as stream:
        stream.write(text)


def _canonical_json(value) -> str:
    try:
        return json.dumps(normalize_config_value(value), sort_keys=True, allow_nan=False)
    except TypeError as exc:
        raise ValueError(f"Non-JSON-serializable waterfall metadata: {exc}") from exc


def _write_checkpoint(path, data):
    text = json.dumps(data, allow_nan=False)
    _atomic_write_text(Path(path), text)


def _system_link_ancestors() -> frozenset[Path]:
    """Return system-owned symlink/junction ancestors of temp/cwd roots (e.g. macOS /var)."""
    roots = (Path(gettempdir()), Path.cwd())
    return frozenset(
        anc for root in roots for anc in (root, *root.parents)
        if anc.is_symlink() or anc.is_junction()
    )


def _check_unlinked_directory_tree(path: Path, label: str = "checkpoint directory") -> None:
    """Keep writes inside the requested directory tree without following symlinks or junctions."""
    raw = Path(path)
    sys_links = _system_link_ancestors()
    if raw.is_absolute():
        current = Path(raw.anchor)
        components = raw.parts[1:]
    else:
        current = Path()
        components = raw.parts
    for part in components:
        current = current / part
        if part in ("", "."):
            continue
        if current.is_symlink() or current.is_junction():
            if current not in sys_links and (Path.cwd() / current) not in sys_links:
                raise ValueError(f"Expected an unlinked {label}: {current}")
        elif current.exists() and not current.is_dir():
            raise ValueError(f"Path exists and is not a directory ({label}): {current}")
    if raw.is_symlink() or raw.is_junction():
        if raw not in sys_links and (Path.cwd() / raw) not in sys_links:
            raise ValueError(f"Expected an unlinked {label}: {raw}")
    elif raw.exists() and not raw.is_dir():
        raise ValueError(f"Path exists and is not a directory ({label}): {raw}")


def _check_checkpoint_directory(path: Path) -> None:
    """Keep resumed writes inside the requested run, including on Windows."""
    if path.is_symlink() or path.is_junction() or (path.exists() and not path.is_dir()):
        raise ValueError(f"Expected an unlinked checkpoint directory: {path}")


def _restore_curve(config, bank, mcs, fixed_snrs, directory, min_snr_step):
    """Return either a complete, replayed row or verified points for an interrupted row."""
    row = directory / f"{mcs:02d}.json"
    point_files = directory / f"{mcs:02d}"
    _check_checkpoint_directory(directory)
    _check_checkpoint_directory(point_files)
    if not row.exists() and not point_files.exists():
        return None, []
    if bank is None:
        raise ValueError("missing channel_bank.json")
    source = checkpoint_source(config, bank)
    bank_snrs = {0.0 if float(s) == 0.0 else float(s) for s in bank["snrs"]}
    curve_snrs = (
        {0.0 if float(s) == 0.0 else float(s) for s in fixed_snrs}
        if fixed_snrs is not None else bank_snrs
    )

    def replay(points, *, strict_curve: bool):
        if not isinstance(points, list):
            raise ValueError("expected a list of points")
        allowed_snrs = curve_snrs if strict_curve else bank_snrs
        cached = validated_checkpoints(points, source, mcs, allowed_snrs, bank["num_tb"])
        result = sample_curve(config, bank, mcs, fixed_snrs, min_snr_step, cached.__getitem__)
        if strict_curve and len(result) != len(cached):
            raise ValueError("unexpected SNR points outside the sampled curve")
        return result

    if row.exists():
        try:
            return replay(loads_strict_json(row.read_text(encoding="utf-8")), strict_curve=True), []
        except (ValueError, KeyError, TypeError):
            # A damaged final row can be rebuilt only from independently verified points.
            pass
    partial = []
    for path in point_files.glob("*.json"):
        point = loads_strict_json(path.read_text(encoding="utf-8"))
        if not isinstance(point, dict) or path.stem != str(point.get("snr_db")):
            raise ValueError(f"invalid SNR checkpoint file {path.name}")
        partial.append(point)
    try:
        result = replay(partial, strict_curve=False)
    except KeyError as exc:
        if row.exists():
            raise ValueError(f"cannot restore damaged row, missing {exc.args[0]} dB") from exc
        return None, partial
    _write_checkpoint(row, result)
    return result, []


def _run_curve(config, bank, mcs, batch_size, fixed_snrs, directory, min_snr_step, completed):
    from pusch_baseline.simulation import configure_runtime

    configure_runtime()
    from pusch_baseline.mcs_waterfall import simulate_mcs_curve

    point_files = directory / f"{mcs:02d}"
    _check_checkpoint_directory(directory)
    _check_checkpoint_directory(point_files)
    point_files.mkdir(exist_ok=True)

    def report(point):
        snr = float(point["snr_db"])
        snr = 0.0 if snr == 0.0 else snr
        path = point_files / f"{snr}.json"
        _write_checkpoint(path, point)
        print(f"MCS {mcs:02d} | {point['snr_db']:+6g} dB | "
              f"{point['tb_errors']:3d}/{point['num_tb']} errors", flush=True)

    return simulate_mcs_curve(
        config, bank, mcs, batch_size, on_point=report, snr_points=fixed_snrs,
        completed_points=completed, min_snr_step=min_snr_step, weight_locks=_weight_locks,
    )


def _load_fixed_grid(summary_path, required=MCS_ROWS):
    data = loads_strict_json(summary_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("points"), list):
        raise ValueError("Fixed SNR grid summary must be a JSON object with a points list")
    points = {mcs: set() for mcs in MCS_ROWS}
    for point in data["points"]:
        if not isinstance(point, dict):
            raise ValueError("Fixed SNR grid point must be a JSON object")
        raw_mcs = point.get("mcs_index")
        raw_snr = point.get("snr_db")
        if type(raw_mcs) is not int or type(raw_snr) not in (int, float):
            raise ValueError("Fixed SNR grid has an invalid or duplicate measurement")
        mcs, snr = raw_mcs, float(raw_snr)
        if not isfinite(snr):
            raise ValueError("Fixed SNR grid has an invalid or duplicate measurement")
        snr = 0.0 if snr == 0.0 else snr
        if mcs not in points or snr in points[mcs]:
            raise ValueError("Fixed SNR grid has an invalid or duplicate measurement")
        points[mcs].add(snr)
    missing = [mcs for mcs in required if not points[mcs]]
    if missing:
        if tuple(required) == MCS_ROWS:
            raise ValueError("Fixed SNR grid must cover all 29 MCS rows")
        missing_rows = ", ".join(str(mcs) for mcs in missing)
        raise ValueError(f"Fixed SNR grid is missing requested MCS row(s): {missing_rows}")
    return {mcs: tuple(sorted(points[mcs])) for mcs in required}


def _restore_legacy_manifest_defaults(manifest):
    """Fill fields absent before fixed-yaw, full-power runs became configurable."""
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise ValueError("manifest.config must be a JSON object")
    channel = config.get("channel")
    if not isinstance(channel, dict):
        raise ValueError("manifest.config.channel must be a JSON object")
    adaptation = config.get("adaptation")
    if not isinstance(adaptation, dict):
        raise ValueError("manifest.config.adaptation must be a JSON object")
    if "olla" in adaptation and not isinstance(adaptation["olla"], dict):
        raise ValueError("manifest.config.adaptation.olla must be a JSON object")
    channel.setdefault("ue_yaw_offsets_deg", [])
    adaptation.setdefault("tx_power_mode", "full_power")
    if "olla" in adaptation:
        adaptation["olla"].setdefault("mcs_axis", "index")
    return manifest


def _restore_legacy_bank_defaults(bank):
    if not isinstance(bank, dict):
        raise ValueError("channel bank metadata must be a JSON object")
    return {"tx_power_mode": "full_power", "srs_estimator": "real", "srs_power_per_active_re": 1.0,
            "ue_yaw_offsets_deg": [], **bank}


def _tpmi_policy(bank_metadata: dict) -> str:
    sounding = "ideal noise-free SRS" if bank_metadata.get("srs_estimator") == "perfect" else "noisy SRS"
    tpmis = bank_metadata.get("tpmi_candidates")
    count = bank_metadata.get("num_tpmi_candidates", 28)
    if tpmis is None and count == 28:
        subset = "the full set of rank-one codebook precoders"
    else:
        subset = f"{count} configured rank-one codebook precoder(s)"
    return f"{sounding} selects from {subset}"


def _default_waterfall_snrs(cfg, snr_step: float):
    """Shift the default waterfall SNR grid for non-64R CDL receive arrays."""
    from pusch_baseline.config import rx_array_gain_shift_db

    if cfg.channel.kind == "cdl":
        shift = rx_array_gain_shift_db(cfg.num_rx_ant, 64)
        if shift != 0:
            return waterfall_snr_grid(snr_step, min_snr_db=-36 - shift, max_snr_db=12 - shift)
    return waterfall_snr_grid(snr_step)


def _projected_bank_bytes(cfg, num_tb: int) -> int:
    """Estimate combined channel.npy and noise.npy memmap bytes for a waterfall bank."""
    itemsize = 16 if cfg.precision == "double" else 8
    num_subcarriers = 12 * cfg.carrier.n_size_grid
    return num_tb * cfg.num_rx_ant * (cfg.pusch.num_antenna_ports + 1) * 14 * num_subcarriers * itemsize


def _write_summary(directory, manifest, bank_metadata, rows):
    from pusch_baseline.mcs_waterfall_plot import write_mcs_waterfall_figure

    if not rows:
        raise ValueError("At least one measured waterfall point is required to write summary")
    if not isinstance(bank_metadata, dict):
        raise ValueError("channel bank metadata must be a JSON object")
    metadata = {
        **manifest,
        "physical_channel_bank": bank_metadata,
        "snr_reference": "unit reference PUSCH data RE power / noise variance per receive antenna RE",
        "tpmi_policy": _tpmi_policy(bank_metadata),
        "sampling": "fixed MCS per curve; paired physical samples, standardized receiver noise and payload prefixes across SNR and MCS",
        "decoder": "Sionna PUSCH 20-iteration TB decoding with an RV0 rate-matching extension at low rates",
    }
    summary_text = json.dumps({"metadata": metadata, "points": rows}, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(directory / "summary.json", summary_text)
    write_csv(directory / "results.csv", rows)
    ant_tag = format_antenna_tag(manifest.get("config"))
    subtitle = f"{manifest['num_tb_per_point']:,} TBs per measured point"
    if ant_tag:
        subtitle = f"{ant_tag} · {subtitle}"
    if manifest["config"].get("adaptation", {}).get("channel_evolution") == "continuous":
        subtitle += " · continuous CIR"
    for suffix in ("png", "pdf"):
        write_mcs_waterfall_figure(
            rows, directory / f"BLER_vs_SNR_MCS_table1.{suffix}", mcs_table=1, subtitle=subtitle,
        )


def main(argv: list[str] | None = None):
    from pusch_baseline.config import checked_noise_variance, load_config, validate_grant_coderate
    from pusch_baseline.simulation import (
        add_antenna_arguments,
        add_worker_thread_arguments,
        apply_antenna_overrides,
        configure_runtime,
        configure_worker_env,
        default_intra_threads,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    add_antenna_arguments(parser)
    parser.add_argument("--output-dir", type=Path, help="Output or resume directory (default: results/mcs_waterfall_<UTC>).")
    parser.add_argument("--bank-dir", type=Path,
                        help="Parent directory for temporary channel bank memmaps (default: system temp dir).")
    parser.add_argument("--num-tb", type=int, default=64, help="Common measured TB count per (MCS, SNR).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    add_worker_thread_arguments(parser)
    parser.add_argument("--mcs", help="Comma-separated row subset for a partial sweep or verification.")
    snr_grid = parser.add_mutually_exclusive_group()
    snr_grid.add_argument("--snr-from", type=Path, help="Reuse the per-MCS SNR points of a waterfall summary.json.")
    snr_grid.add_argument("--snr-db", help="Use these comma-separated SNR points for every requested MCS.")
    parser.add_argument("--estimator", choices=("ls", "lmmse", "perfect"),
                        help="Override the configured DM-RS estimator.")
    parser.add_argument("--channel-evolution", choices=("per_period", "continuous"),
                        help="Override CIR continuity across SRS periods.")
    parser.add_argument("--snr-step", type=float, default=1.0,
                        help="Minimum adaptive SNR refinement step in dB (1, 0.5, 0.25, or 0.125).")
    parser.add_argument("--seed", type=int, help="Override the paired channel and pilot noise seed.")
    args = parser.parse_args(argv)
    if min(args.num_tb, args.batch_size, args.workers) <= 0:
        parser.error("TB, batch, and worker counts must be positive")
    try:
        required = MCS_ROWS if args.mcs is None else tuple(sorted({int(mcs) for mcs in args.mcs.split(",")}))
    except ValueError:
        parser.error("--mcs expects a comma-separated list of integers")
    if not required or not set(required).issubset(MCS_ROWS):
        parser.error("--mcs supports Table 1 indices 0 through 28")

    try:
        config = args.config.resolve()
        cfg = load_config(config)
        cfg = apply_antenna_overrides(cfg, args, auto_shift_snr=False)
        if args.estimator is not None:
            cfg = replace(cfg, channel=replace(cfg.channel, estimator=args.estimator))
        if args.channel_evolution is not None:
            if cfg.adaptation is None:
                raise ValueError("--channel-evolution requires an adaptive configuration")
            cfg = replace(cfg, adaptation=replace(cfg.adaptation, channel_evolution=args.channel_evolution))
        if args.seed is not None:
            cfg = replace(cfg, sweep=replace(cfg.sweep, seed=args.seed))
        grant = cfg.pusch
        if (grant.rank, grant.num_antenna_ports, grant.mcs_table, grant.precoding) != (1, 4, 1, "codebook"):
            raise ValueError("the waterfall requires Rank 1, four TX ports, and MCS Table 1 codebook PUSCH")
        if cfg.adaptation is None or cfg.adaptation.tdd_pattern is None:
            raise ValueError("the waterfall requires a TDD/SRS profile for the physical channel bank")
        if cfg.channel.kind == "custom":
            raise ValueError("the waterfall requires a built-in fading channel")
        if cfg.adaptation.rank_tpmi_candidates is not None and any(
            rank != 1 for rank, _ in cfg.adaptation.rank_tpmi_candidates
        ):
            raise ValueError("the waterfall only supports Rank 1 adaptation.rank_tpmi_candidates")
        cfg.validate()
        for mcs in required:
            validate_grant_coderate(cfg.carrier.n_size_grid, cfg.pusch, rank=1, mcs_index=mcs)
        fixed_grid = _load_fixed_grid(args.snr_from, required) if args.snr_from is not None else {}
        if args.snr_db is not None:
            raw_points = [float(snr) for snr in args.snr_db.split(",")]
            if not all(map(isfinite, raw_points)):
                raise ValueError("--snr-db requires distinct finite SNR points")
            points = tuple(sorted(0.0 if snr == 0.0 else snr for snr in raw_points))
            if len(set(points)) != len(points):
                raise ValueError("--snr-db requires distinct finite SNR points")
            fixed_grid = dict.fromkeys(required, points)
        default_snrs = _default_waterfall_snrs(cfg, args.snr_step)
        snrs = sorted({snr for group in fixed_grid.values() for snr in group}) if fixed_grid else default_snrs
        if not snrs or not all(map(isfinite, snrs)):
            raise ValueError("Noise variance is outside the numeric range")
        for snr in snrs:
            checked_noise_variance(float(snr), cfg.precision)
        if args.output_dir is not None:
            _check_unlinked_directory_tree(args.output_dir, "output directory")
        if args.bank_dir is not None:
            _check_unlinked_directory_tree(args.bank_dir, "channel bank directory")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    has_env_intra = bool(os.environ.get("PUSCH_INTRA_THREADS") or os.environ.get("TF_NUM_INTRAOP_THREADS"))
    blas_env_vars = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    preexisting_blas = {name for name in blas_env_vars if name in os.environ}
    initial_workers = min(args.workers, len(required))
    try:
        configure_worker_env(
            initial_workers, inter_threads=1,
            override_intra_threads=args.intra_threads, override_inter_threads=args.inter_threads,
        )
        runtime = configure_runtime()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    from pusch_baseline.mcs_waterfall_channel import write_channel_bank

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = (args.output_dir or PROJECT / "results" / f"mcs_waterfall_{stamp}").resolve()
    manifest = {
        "simulation_revision": WATERFALL_REVISION,
        **runtime,
        "config": loads_strict_json(json.dumps(cfg.to_dict(), allow_nan=False)),
        "num_tb_per_point": args.num_tb,
        "batch_size": args.batch_size,
        "snr_grid_db": list(snrs),
        "mcs_table": 1,
    }
    if fixed_grid:
        manifest["fixed_snr_by_mcs"] = {str(mcs): list(grid) for mcs, grid in fixed_grid.items()}
    manifest_text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    manifest_file = directory / "settings.json"
    bank_record = directory / "channel_bank.json"
    stored_bank = None
    if manifest_file.exists():
        try:
            stored_manifest = _restore_legacy_manifest_defaults(
                loads_strict_json(manifest_file.read_text(encoding="utf-8")),
            )
            stored_manifest_json = _canonical_json(stored_manifest)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"invalid existing waterfall manifest: {exc}")
        if (type(stored_manifest.get("simulation_revision")) is not int
                or stored_manifest["simulation_revision"] != WATERFALL_REVISION):
            parser.error("this waterfall was measured with a different simulator revision; use a new output directory")
        if stored_manifest_json != _canonical_json(manifest):
            parser.error("output directory contains a waterfall with different parameters")
        if bank_record.exists():
            try:
                stored_bank = _restore_legacy_bank_defaults(
                    loads_strict_json(bank_record.read_text(encoding="utf-8")),
                )
                stored_snrs = stored_bank.get("snrs")
                if (
                    type(stored_bank.get("num_tb")) is not int
                    or stored_bank["num_tb"] != args.num_tb
                    or not isinstance(stored_snrs, list)
                    or any(type(s) not in (int, float) or not isfinite(s) for s in stored_snrs)
                    or [0.0 if s == 0.0 else float(s) for s in stored_snrs]
                    != [0.0 if s == 0.0 else float(s) for s in snrs]
                ):
                    raise ValueError("channel bank does not match the TB count or the SNR grid")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                parser.error(f"invalid existing waterfall channel bank: {exc}")
    else:
        if directory.exists() and any(directory.iterdir()):
            parser.error("output directory must be empty or an existing matching waterfall")
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(manifest_file, manifest_text)

    checkpoint = directory / "mcs_checkpoints"
    try:
        _check_checkpoint_directory(checkpoint)
        checkpoint.mkdir(exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    completed_rows, partial = {}, {}
    for mcs in MCS_ROWS:
        # Adaptive sweeps can be extended one MCS at a time in the same directory.
        if mcs not in required and (fixed_grid or not (checkpoint / f"{mcs:02d}.json").exists()):
            continue
        try:
            result, partial[mcs] = _restore_curve(
                cfg, stored_bank, mcs, fixed_grid.get(mcs), checkpoint, args.snr_step,
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"invalid waterfall checkpoint for MCS {mcs:02d}: {exc}")
        if result is not None:
            completed_rows[mcs] = result
    pending = sorted(set(required) - completed_rows.keys(), key=_mcs_lpt_key)
    if pending:
        bank_parent = None
        if args.bank_dir is not None:
            _check_unlinked_directory_tree(args.bank_dir, "channel bank directory")
            bank_parent = args.bank_dir.resolve()
            _check_checkpoint_directory(bank_parent)
            bank_parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="pusch_mcs_bank_", dir=bank_parent) as temp:
            projected_bytes = _projected_bank_bytes(cfg, args.num_tb)
            if projected_bytes > 4 * 1024**3:
                projected_gib = projected_bytes / (1024**3)
                hint = "" if args.bank_dir is not None else " (use --bank-dir to place on another drive)"
                print(
                    f"Note: shared channel bank memmaps require ~{projected_gib:.1f} GiB in {temp}{hint}",
                    flush=True,
                )
            print(f"Preparing {args.num_tb} common PUSCH channel samples", flush=True)
            import torch

            prev_threads = torch.get_num_threads()
            bank_threads = (
                default_intra_threads(1)
                if (args.intra_threads is None and not has_env_intra and initial_workers > 1)
                else prev_threads
            )
            if bank_threads != prev_threads:
                torch.set_num_threads(bank_threads)
            try:
                write_channel_bank(
                    cfg, snrs, args.num_tb, Path(temp),
                    defer_weights=not fixed_grid,
                    on_progress=lambda done, total: print(f"Shared channels {done}/{total}", flush=True),
                )
            finally:
                if bank_threads != prev_threads:
                    torch.set_num_threads(prev_threads)
            bank = loads_strict_json((Path(temp) / "bank.json").read_text(encoding="utf-8"))
            if stored_bank is not None:
                if _canonical_json(stored_bank) != _canonical_json(bank):
                    raise RuntimeError("rerun produced a different common channel bank")
            else:
                stored_bank = bank
                _atomic_write_text(bank_record, json.dumps(bank, indent=2, allow_nan=False) + "\n")
            workers = min(args.workers, len(pending))
            if workers < initial_workers:
                if args.intra_threads is None and not has_env_intra:
                    os.environ["PUSCH_INTRA_THREADS"] = str(default_intra_threads(workers))
                if workers == 1:
                    for name in blas_env_vars:
                        if name not in preexisting_blas:
                            os.environ.pop(name, None)
            context = get_context()
            # An odd stripe count spreads the power-of-two SNR strides across locks.
            weight_locks = ()
            if workers > 1 and (Path(temp) / "srs.npy").is_file():
                weight_locks = tuple(context.Lock() for _ in range(2 * workers + 1))
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=context, initializer=_init_worker, initargs=(weight_locks,),
            ) as executor:
                jobs = {
                    executor.submit(
                        _run_curve, cfg, temp, mcs, args.batch_size, fixed_grid.get(mcs), checkpoint, args.snr_step,
                        partial[mcs],
                    ): mcs
                    for mcs in pending
                }
                failures = {}
                try:
                    for job in as_completed(jobs):
                        mcs = jobs[job]
                        try:
                            points = job.result()
                        except Exception as exc:
                            failures[mcs] = exc
                            print(f"MCS {mcs:02d} failed: {exc}", file=sys.stderr, flush=True)
                            continue
                        _write_checkpoint(checkpoint / f"{mcs:02d}.json", points)
                        completed_rows[mcs] = points
                        print(f"Completed MCS {mcs:02d} ({len(points)} SNR points)", flush=True)
                except BaseException:
                    executor.shutdown(wait=True, cancel_futures=True)
                    raise
                if failures:
                    failed_rows = ", ".join(str(mcs) for mcs in sorted(failures))
                    raise RuntimeError(f"Incomplete waterfall MCS rows: {failed_rows}") from next(iter(failures.values()))

    rows = [point for mcs in sorted(completed_rows) for point in completed_rows[mcs]]
    _write_summary(directory, manifest, stored_bank, rows)
    print(f"Saved {len(set(row['mcs_index'] for row in rows))} MCS curves to {directory}", flush=True)


if __name__ == "__main__":
    main()
