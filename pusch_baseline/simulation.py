"""Monte Carlo sweep for fixed-grant or SRS-adaptive single-UE PUSCH."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
import os
import platform
from typing import Any
import warnings

from .config import SimulationConfig, parse_bs_panel_spec, with_rx_antennas
from .outputs import format_antenna_tag, summarize_point


# Four-port CP-OFDM Type-I PUSCH TPMI counts per fixed rank. Each smaller
# coherence subset uses a prefix of the corresponding 38.212 DCI table.
_CODEBOOK_SIZES = {1: (28, 12, 4), 2: (22, 14, 6), 3: (7, 3, 1), 4: (5, 3, 1)}
_CODEBOOK_NAMES = ("full", "partial_noncoherent", "noncoherent")


def _positive_thread_count(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("thread count must be positive")
    return count


def add_worker_thread_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--intra-threads", "--tf-intra-threads", type=_positive_thread_count,
                        help="PyTorch threads per operation in each worker.")
    parser.add_argument("--inter-threads", "--tf-inter-threads", type=_positive_thread_count,
                        help="PyTorch threads for concurrent operations in each worker.")


def add_adaptive_phy_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--compile-phy", action="store_true",
                        help="Run adaptive PUSCH transmission, reception, and error counting with torch.compile.")


def _parse_seeds(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(seed) for seed in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integer seeds.") from exc
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise argparse.ArgumentTypeError("Seeds must be distinct integers in [0, 2**32).")
    return seeds


def _positive_antenna_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("RX antenna count must be a positive integer.") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("RX antenna count must be a positive integer.")
    return count


def add_antenna_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--rx-ant", type=_positive_antenna_count,
        help="Override BS RX antenna count (32, 64, 128, or 256 for canonical CDL panels; "
             "any positive integer for non-CDL channels).",
    )
    group.add_argument(
        "--bs-panel", type=str,
        help="Override CDL BS panel geometry as ROWSxCOLS[xPOL], e.g. 4x8, 8x16, 16x16, 4x4xdual, 8x16xcross.",
    )


def apply_antenna_overrides(
    cfg: SimulationConfig, args: argparse.Namespace, *, auto_shift_snr: bool = False,
) -> SimulationConfig:
    """Apply ``--rx-ant`` or ``--bs-panel`` CLI overrides to ``cfg``."""
    rx_ant = getattr(args, "rx_ant", None)
    bs_panel_spec = getattr(args, "bs_panel", None)
    if rx_ant is None and bs_panel_spec is None:
        return cfg
    if rx_ant is not None and bs_panel_spec is not None:
        raise ValueError("Cannot specify both --rx-ant and --bs-panel")
    if bs_panel_spec is not None:
        if cfg.channel.kind != "cdl":
            raise ValueError("--bs-panel requires a CDL channel configuration")
        panel = parse_bs_panel_spec(bs_panel_spec, cfg.channel.bs_panel)
        return with_rx_antennas(cfg, bs_panel=panel, shift_snr=auto_shift_snr)
    return with_rx_antennas(cfg, rx_ant=rx_ant, shift_snr=auto_shift_snr)


def add_seed_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, help="Override the channel, SRS-noise and payload seed.")
    group.add_argument("--seeds", type=_parse_seeds,
                       help="Comma-separated seeds. Run each as an independent channel drop and "
                            "write per-seed results plus a between-seed aggregate.")


def _require_positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def default_intra_threads(workers: int, *, cpu_count: int | None = None) -> int:
    """Budget PyTorch intra-op threads per worker from available CPU cores."""
    _require_positive_int("workers", workers)
    if cpu_count is not None:
        _require_positive_int("cpu_count", cpu_count)
    logical = max(1, (os.cpu_count() or 1) if cpu_count is None else cpu_count)
    physical = logical // 2 if logical >= 4 else logical
    if workers == 1:
        return min(logical, 16, max(4, physical))
    return max(1, min(8, physical // workers))


def configure_worker_env(
    workers: int = 1,
    *,
    intra_threads: int | None = None,
    inter_threads: int | None = None,
    override_intra_threads: int | None = None,
    override_inter_threads: int | None = None,
) -> None:
    """Configure spawned workers before importing the numerical runtime."""
    _require_positive_int("workers", workers)
    for name, value in (
        ("intra_threads", intra_threads),
        ("inter_threads", inter_threads),
        ("override_intra_threads", override_intra_threads),
        ("override_inter_threads", override_inter_threads),
    ):
        if value is not None:
            _require_positive_int(name, value)
    default_intra = default_intra_threads(workers)
    default_inter = 1 if workers > 1 else 2
    for kind, default, fallback, override in (
        ("INTRA", default_intra, intra_threads, override_intra_threads),
        ("INTER", default_inter, inter_threads, override_inter_threads),
    ):
        key = f"PUSCH_{kind}_THREADS"
        tf_inherited = (os.environ.get(f"TF_NUM_{kind}OP_THREADS") or "").strip()
        if tf_inherited == "0":
            tf_inherited = ""
        inherited = tf_inherited or str(default if fallback is None else fallback)
        if override is None:
            if not os.environ.get(key):
                os.environ[key] = inherited
        else:
            os.environ[key] = str(override)
    if workers > 1:
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")


def configure_runtime() -> dict:
    """Select the device and thread pools before creating Sionna blocks."""
    import sionna
    from sionna.phy import config
    import torch

    if sionna.__version__ not in ("2.2.0", "2.2.1"):
        raise RuntimeError(f"Expected Sionna 2.2.0 or 2.2.1. Found {sionna.__version__}.")
    configure_worker_env()
    requested_device = os.environ.get("PUSCH_DEVICE", "cpu")
    if requested_device == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        requested_device = f"cuda:{torch.cuda.current_device()}"
    config.device = requested_device
    for kind, current, update in (
        ("INTRA", torch.get_num_threads, torch.set_num_threads),
        ("INTER", torch.get_num_interop_threads, torch.set_num_interop_threads),
    ):
        count = os.environ.get(f"PUSCH_{kind}_THREADS")
        if count:
            parsed = int(count)
            if parsed < 1:
                raise ValueError(f"PUSCH_{kind}_THREADS must be positive")
            if parsed != current():
                try:
                    update(parsed)
                except RuntimeError:
                    if kind != "INTER":
                        raise
                    # PyTorch freezes its inter-op pool after the first parallel operation.
                    warnings.warn(f"This process already uses {current()} PyTorch inter-op threads; "
                                  f"start a fresh worker to apply {count}.", RuntimeWarning, stacklevel=2)
    return {
        "backend": "pytorch", "sionna_version": sionna.__version__,
        "torch_version": str(torch.__version__), "python_version": platform.python_version(),
        "device": config.device,
    }


def simulate(
    cfg: SimulationConfig,
    *,
    channel_model_factory: Callable[[SimulationConfig, Any], Any] | None = None,
    on_point: Callable[[dict], None] | None = None,
    compile_phy: bool = False,
) -> dict:
    """Return the configuration, link metadata and one result per SNR.

    For channel.kind="custom", the factory receives (cfg, resource_grid).
    It returns a Sionna CIR model callable with arguments (batch_size,
    num_time_steps, sampling_frequency) and return value (a, tau).
    Set compile_phy=True to execute the adaptive PUSCH PHY with torch.compile.
    """
    return _simulate(cfg, channel_model_factory, on_point, compile_phy=compile_phy)


def simulate_codebook_comparison(
    cfg: SimulationConfig,
    *,
    channel_model_factory: Callable[[SimulationConfig, Any], Any] | None = None,
    on_point: Callable[[str, dict], None] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
    compile_phy: bool = False,
) -> dict:
    """Sweep three standard four-port subsets at cfg.pusch.rank on paired slots."""
    cfg.validate()
    if cfg.adaptation is None or cfg.pusch.num_antenna_ports != 4 or cfg.pusch.precoding != "codebook":
        raise ValueError("Codebook comparison requires adaptive four-port codebook PUSCH")
    if cfg.sweep.target_block_errors is not None:
        raise ValueError("Codebook comparison requires a fixed TB count for all subsets")
    rank = cfg.pusch.rank
    codebooks = {name: range(size) for name, size in zip(_CODEBOOK_NAMES, _CODEBOOK_SIZES[rank])}
    full_candidates = tuple((rank, tpmi) for tpmi in codebooks["full"])
    cfg = replace(cfg, adaptation=replace(cfg.adaptation, rank_tpmi_candidates=full_candidates))
    return _simulate(
        cfg, channel_model_factory, on_point, codebooks=codebooks, on_progress=on_progress, compile_phy=compile_phy,
    )


def simulate_receiver_comparison(
    cfg: SimulationConfig,
    variants: Mapping[str, tuple[str, str]],
    *,
    compile_phy: bool = False,
) -> dict:
    """Sweep SRS/DM-RS estimator combinations on shared adaptive slots."""
    if cfg.adaptation is None or cfg.sweep.target_block_errors is not None:
        raise ValueError("Receiver comparison requires adaptive grants and fixed TB counts")
    if not isinstance(variants, Mapping) or not variants:
        raise ValueError("Receiver comparison requires a non-empty mapping of estimator combinations")
    normalized: dict[str, tuple[str, str]] = {}
    for name, estimators in variants.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Receiver comparison variant names must be non-empty strings")
        if not isinstance(estimators, (tuple, list)) or len(estimators) != 2:
            raise ValueError(f"Variant {name!r} must map to a (srs_estimator, dmrs_estimator) pair")
        srs_estimator, dmrs_estimator = estimators
        if not isinstance(srs_estimator, str) or not isinstance(dmrs_estimator, str):
            raise ValueError(f"Variant {name!r} estimators must be strings")
        replace(
            cfg,
            adaptation=replace(cfg.adaptation, srs_estimator=srs_estimator),
            channel=replace(cfg.channel, estimator=dmrs_estimator),
        ).validate()
        normalized[name] = (srs_estimator, dmrs_estimator)
    return _simulate(cfg, None, None, receiver_variants=normalized, compile_phy=compile_phy)


def _simulate(cfg, channel_model_factory, on_point, *, codebooks=None, on_progress=None,
              receiver_variants=None, compile_phy=False):
    cfg.validate()
    if compile_phy and cfg.adaptation is None:
        raise ValueError("PHY graph execution requires an adaptive configuration")
    if (cfg.channel.kind == "custom") != (channel_model_factory is not None):
        raise ValueError('Provide channel_model_factory exactly when channel.kind is "custom".')

    try:
        import torch
        from sionna.phy import config
        metadata = configure_runtime()
    except ImportError as exc:
        raise RuntimeError("Sionna PHY and PyTorch are required. See requirements.txt.") from exc
    config.seed = cfg.sweep.seed
    with torch.no_grad():
        return _run_link(cfg, channel_model_factory, on_point, codebooks, on_progress,
                         receiver_variants, compile_phy, metadata)


def _run_link(cfg, channel_model_factory, on_point, codebooks, on_progress,
              receiver_variants, compile_phy, metadata):
    from .link import PuschLink, make_adaptive_phy_graph_cache

    sweep = cfg.sweep
    metadata.update({
        "domain": "frequency",
        "num_ue": 1,
        "num_tx_ant": cfg.pusch.num_antenna_ports,
        "num_rx_ant": cfg.num_rx_ant,
        "antenna_config": f"{cfg.pusch.num_antenna_ports}T{cfg.num_rx_ant}R",
        "slot_duration_s": cfg.slot_duration_s,
        "occupied_bandwidth_hz": cfg.occupied_bandwidth_hz,
        "receiver": "LMMSE with max-log soft demapping",
        "noise_variance": "10^(-SNR_dB/10) per complex receive antenna RE",
        "tb_error_definition": "CRC failed or decoded payload differs from transmitted payload",
    })
    if cfg.channel.kind == "cdl":
        metadata["bs_panel"] = asdict(cfg.channel.bs_panel)
    if cfg.channel.kind in ("cdl", "tdl"):
        metadata["tr_38901_version"] = "16.1"
    if cfg.adaptation is not None:
        from .adaptive_simulation import simulate_adaptive

        phy_graph_cache = make_adaptive_phy_graph_cache() if compile_phy else None
        try:
            return simulate_adaptive(
                cfg, metadata, channel_model_factory, on_point, codebooks=codebooks, on_progress=on_progress,
                receiver_variants=receiver_variants, phy_graph_cache=phy_graph_cache,
            )
        finally:
            if phy_graph_cache is not None:
                # Cached bound methods retain their links until the cache is cleared.
                phy_graph_cache.cache_clear()

    link = PuschLink(cfg, channel_model_factory, allow_low_rate=True)
    points = []
    for snr_db in sweep.snr_db:
        link.rewind_channel()
        no = link.noise_variance(snr_db)
        num_tb = tb_errors = 0
        stop_reason = "max_tb"
        while num_tb < sweep.num_tb_per_snr:
            batch_size = min(sweep.batch_size, sweep.num_tb_per_snr - num_tb)
            tb_errors += link.count_block_errors(batch_size, no)
            num_tb += batch_size
            if (sweep.target_block_errors is not None
                    and num_tb >= sweep.min_tb_per_snr
                    and tb_errors >= sweep.target_block_errors):
                stop_reason = "target_block_errors"
                break
        point = summarize_point(
            snr_db, num_tb, tb_errors, link.tb_size_bits,
            cfg.slot_duration_s, sweep.ul_duty_cycle, stop_reason,
        )
        points.append(point)
        if on_point is not None:
            on_point(point.copy())
    metadata.update({
        "pusch": link.grant_metadata,
        "pairing": "same Sionna CIR random stream across SNR points",
        "snr_reference": "unit average QAM symbol energy per layer before precoding and channel",
        "sampling": "fixed TB count" if sweep.target_block_errors is None else
                    "TB and block-error limits checked at batch boundaries",
    })
    if cfg.channel.kind != "awgn":
        metadata["cir_symbol_clock"] = (
            "Built-in CDL/TDL use NR normal-CP symbol starts (TS 38.211 5.3.1). "
            "Custom callables receive a uniform symbol rate of 14 / slot_duration_s."
        )
    return {"config": cfg.to_dict(), "metadata": metadata, "points": points}
