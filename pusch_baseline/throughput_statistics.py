"""Bootstrap measured throughput on the SRS period timeline."""

from __future__ import annotations

from itertools import combinations
from math import ceil, inf, isfinite, isnan

import numpy as np

from .config import normalize_config_value


BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 0x535253
# Clarke/Jakes rule of thumb for the time over which the channel stays correlated.
COHERENCE_TIME_FACTOR = 0.423


def _nonnegative_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a nonnegative number or +inf")
    number = float(value)
    if isnan(number) or number < 0:
        raise ValueError(f"{name} must be a nonnegative number or +inf")
    return number


def bootstrap_block_length(num_clusters: int, coherence_clusters: float = 1.0) -> int:
    """Choose the circular-block length in SRS periods.

    The n**(1/3) term covers serial correlation from the outer loop. Channel
    memory adds the number of periods inside one coherence time. The block
    never exceeds half of the record, so a static channel still resamples.
    """
    if type(num_clusters) is not int or num_clusters < 0:
        raise ValueError("num_clusters must be a nonnegative integer")
    coherence = _nonnegative_float("coherence_clusters", coherence_clusters)
    if num_clusters < 2:
        return 1
    length = max(round(num_clusters ** (1 / 3)), ceil(coherence) if isfinite(coherence) else inf)
    return int(max(1, min(length, num_clusters // 2)))


def coherence_time_s(doppler_hz: float) -> float:
    doppler = _nonnegative_float("doppler_hz", doppler_hz)
    return COHERENCE_TIME_FACTOR / doppler if doppler > 0 else inf


def _ratio_ci95(payload_bits, slots, mbps_per_bit, block_length=1):
    bits = np.asarray(payload_bits, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    if bits.shape != slots.shape or bits.ndim != 1:
        raise ValueError("payload_bits and slots must be 1D sequences of the same length")
    if np.any(slots <= 0):
        raise ValueError("Cluster slot counts must be positive")
    if len(slots) < 2:
        return None
    count = len(slots)
    block_length = max(1, min(int(block_length), count))
    num_blocks = ceil(count / block_length)
    offsets = np.arange(block_length)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rates = np.empty(BOOTSTRAP_REPLICATES)
    # Bound temporary memory for long sweeps.
    draw_batch = max(1, 200_000 // count)
    for start in range(0, BOOTSTRAP_REPLICATES, draw_batch):
        stop = min(start + draw_batch, BOOTSTRAP_REPLICATES)
        starts = rng.integers(count, size=(stop - start, num_blocks))
        # Circular blocks keep neighbouring periods together. With unit blocks
        # this reproduces the independent-period bootstrap draw for draw.
        draw = ((starts[..., None] + offsets) % count).reshape(stop - start, -1)[:, :count]
        rates[start:stop] = mbps_per_bit * bits[draw].sum(axis=1) / slots[draw].sum(axis=1)
    return np.quantile(rates, (0.025, 0.975)).tolist()


_CLUSTER_THROUGHPUT_FIELDS = (
    "thp_wall_clock_mbps",
    "thp_including_srs_mbps",
    "thp_duty_cycle_mbps",
)


def _mbps_per_bit(point, field):
    if field not in _CLUSTER_THROUGHPUT_FIELDS:
        raise ValueError(f"Unsupported cluster-normalized throughput field: {field!r}")
    duty_cycle = point["ul_duty_cycle"] if field == "thp_duty_cycle_mbps" else 1.0
    return duty_cycle / (point["slot_seconds"] * 1e6)


def add_throughput_statistics(point, clusters, *, coherence_s: float = 0.0):
    """Record the observed periods and the CI for the wall-clock or duty-adjusted rate.

    ``coherence_s`` is the channel coherence time carried across SRS periods.
    It is zero when periods use independent channel draws.
    """
    field = "thp_wall_clock_mbps" if "thp_wall_clock_mbps" in point else "thp_duty_cycle_mbps"
    elapsed_s = sum(cluster["num_slots"] for cluster in clusters) * point["slot_seconds"]
    coherence_clusters = coherence_s / (elapsed_s / len(clusters)) if clusters and elapsed_s > 0 else 1.0
    block_length = bootstrap_block_length(len(clusters), coherence_clusters)
    point.update({
        "throughput_srs_clusters": clusters,
        "throughput_ci95_num_clusters": len(clusters),
        "throughput_ci95_block_length": block_length,
        "throughput_ci95_mbps": _ratio_ci95(
            [cluster["delivered_payload_bits"] for cluster in clusters],
            [cluster["num_slots"] for cluster in clusters],
            _mbps_per_bit(point, field),
            block_length,
        ),
    })


def _optional_mapping(parent: dict, key: str, label: str, *, allow_none: bool = False) -> dict:
    if key not in parent:
        return {}
    value = parent[key]
    if value is None and allow_none:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def index_snr_points(run, label):
    """Index one complete sweep without dropping repeated or unmeasured points."""
    if not isinstance(run, dict):
        raise ValueError(f"{label} must be a JSON object")
    raw = run.get("points")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{label} contains no completed SNR points")
    points = {}
    for point in raw:
        snr = point.get("snr_db") if isinstance(point, dict) else None
        if type(snr) not in (int, float) or not isfinite(snr):
            raise ValueError(f"{label} contains an invalid SNR point")
        if snr in points:
            raise ValueError(f"{label} contains duplicate SNR point {snr:g} dB")
        points[float(snr)] = point
    cfg = _optional_mapping(run, "config", f"{label} config")
    sweep = _optional_mapping(cfg, "sweep", f"{label} config.sweep")
    if "snr_db" in sweep:
        grid = sweep["snr_db"]
        if (not isinstance(grid, (list, tuple)) or len(grid) != len(points)
                or any(type(s) not in (int, float) or not isfinite(s) for s in grid)
                or set(grid) != points.keys()):
            raise ValueError(f"{label} does not match the configured SNR grid")
    return points


def _pairing_inputs(run, label="run"):
    """Identify the physical draw independently of codebook and receiver settings."""
    if not isinstance(run, dict):
        raise ValueError(f"{label} must be a JSON object")
    cfg = _optional_mapping(run, "config", f"{label} config")
    metadata = _optional_mapping(run, "metadata", f"{label} metadata")
    settings = _optional_mapping(cfg, "adaptation", f"{label} config.adaptation", allow_none=True)
    recorded = _optional_mapping(metadata, "adaptation", f"{label} metadata.adaptation")
    pusch = _optional_mapping(cfg, "pusch", f"{label} config.pusch")
    sweep = _optional_mapping(cfg, "sweep", f"{label} config.sweep")
    channel = _optional_mapping(cfg, "channel", f"{label} config.channel")
    olla = _optional_mapping(settings, "olla", f"{label} config.adaptation.olla", allow_none=True)
    if "seed" in sweep and type(sweep["seed"]) is not int:
        raise ValueError("Cannot pair runs with a non-integer seed")
    runtime = []
    for key in ("backend", "sionna_version", "torch_version", "tensorflow_version", "device"):
        value = metadata.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{label} metadata.{key} must be a string when present")
        runtime.append(value)
    inputs = {
        "seed": sweep.get("seed"),
        "runtime": tuple(runtime),
        "measurement_start_slot": recorded.get("measurement_start_slot"),
        "warmup_tb": olla.get("warmup_tb"),
        "carrier": cfg.get("carrier"),
        "channel": {k: v for k, v in channel.items() if k != "estimator"},
        "precision": cfg.get("precision"),
        "num_antenna_ports": pusch.get("num_antenna_ports"),
        "symbol_allocation": pusch.get("symbol_allocation"),
        "channel_evolution": recorded.get("channel_evolution", settings.get("channel_evolution", "per_period")),
    }
    for key in ("tdd_pattern", "srs_period_slots", "srs_start_symbol", "srs_sequence_id"):
        inputs[key] = settings.get(key)
    # The digest contains the SRS observation, which differs between ideal and real SRS.
    mode = recorded.get("srs_estimator", settings.get("srs_estimator", "real"))
    return normalize_config_value(inputs), mode, metadata.get("channel_fingerprints_sha256")


def paired_throughput_differences(runs, field):
    """Compute A minus B using identical SRS-period draws for both codebooks."""
    if field not in _CLUSTER_THROUGHPUT_FIELDS:
        raise ValueError(
            f"paired_throughput_differences requires a cluster-normalized throughput field "
            f"in {_CLUSTER_THROUGHPUT_FIELDS}, got {field!r}"
        )
    by_codebook = {name: index_snr_points(run, name) for name, run in runs.items()}
    sources = {name: _pairing_inputs(run, name) for name, run in runs.items()}
    rows = []
    for (name_a, points_a), (name_b, points_b) in combinations(by_codebook.items(), 2):
        if points_a.keys() != points_b.keys():
            raise ValueError(f"Cannot pair {name_a} and {name_b}: SNR grids differ")
        inputs_a, mode_a, digest_a = sources[name_a]
        inputs_b, mode_b, digest_b = sources[name_b]
        for key in inputs_a:
            if inputs_a[key] != inputs_b[key]:
                raise ValueError(f"Cannot pair {name_a} and {name_b}: {key} differs")
        if mode_a == mode_b and digest_a != digest_b:
            raise ValueError(f"Cannot pair {name_a} and {name_b}: channel fingerprints differ")
        for snr_db in sorted(points_a):
            a, b = points_a[snr_db], points_b[snr_db]
            clusters_a = a.get("throughput_srs_clusters")
            clusters_b = b.get("throughput_srs_clusters")
            if not clusters_a or not clusters_b:
                continue
            timeline_a = [(cluster["srs_slot_index"], cluster["num_slots"]) for cluster in clusters_a]
            timeline_b = [(cluster["srs_slot_index"], cluster["num_slots"]) for cluster in clusters_b]
            scale = _mbps_per_bit(a, field)
            if timeline_a != timeline_b or scale != _mbps_per_bit(b, field):
                raise ValueError(f"Cannot pair {name_a} and {name_b} at {snr_db:g} dB: timelines differ")
            # Both runs share the channel timeline, so use the longer of their blocks,
            # clamped to the number of clusters to match _ratio_ci95.
            raw_a = a.get("throughput_ci95_block_length", 1)
            raw_b = b.get("throughput_ci95_block_length", 1)
            block_a = 1 if raw_a is None else raw_a
            block_b = 1 if raw_b is None else raw_b
            if type(block_a) is not int or block_a < 1 or type(block_b) is not int or block_b < 1:
                raise ValueError(f"Invalid throughput_ci95_block_length for {name_a}/{name_b} at {snr_db:g} dB")
            block_length = min(max(block_a, block_b), len(clusters_a))
            differences = [x["delivered_payload_bits"] - y["delivered_payload_bits"]
                           for x, y in zip(clusters_a, clusters_b)]
            rows.append({
                "codebook_a": name_a,
                "codebook_b": name_b,
                "snr_db": snr_db,
                "difference_mbps": a[field] - b[field],
                "difference_ci95_mbps": _ratio_ci95(
                    differences, [slots for _, slots in timeline_a], scale, block_length,
                ),
                "num_srs_clusters": len(clusters_a),
                "block_length": block_length,
            })
    return rows
