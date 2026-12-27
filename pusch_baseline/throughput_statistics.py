"""Bootstrap measured throughput on the SRS period timeline."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
import json
from math import ceil, inf, isfinite, isnan

import numpy as np

from .config import is_finite_number, normalize_config_value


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


def _strict_int_array(values, name: str) -> np.ndarray:
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} must be a 1D integer sequence")
        if values.size and (int(values.min()) < -(1 << 63) or int(values.max()) >= (1 << 63)):
            raise ValueError(f"{name} values are outside the int64 range")
        return values.astype(np.int64, copy=False)
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 1D integer sequence")
    try:
        items = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a 1D integer sequence") from exc
    ints = []
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} entries must be integers, not {type(item).__name__}")
        val = int(item)
        if not -(1 << 63) <= val < (1 << 63):
            raise ValueError(f"{name} values are outside the int64 range")
        ints.append(val)
    return np.asarray(ints, dtype=np.int64)


def _ratio_ci95(payload_bits, slots, mbps_per_bit, block_length=1):
    bits = _strict_int_array(payload_bits, "payload_bits")
    slots = _strict_int_array(slots, "slots")
    if bits.shape != slots.shape or bits.ndim != 1:
        raise ValueError("payload_bits and slots must be 1D sequences of the same length")
    if isinstance(mbps_per_bit, (bool, np.bool_)) or not isinstance(mbps_per_bit, (int, float, np.integer, np.floating)):
        raise ValueError("mbps_per_bit must be a finite nonnegative number")
    scale = float(mbps_per_bit)
    if not isfinite(scale) or scale < 0:
        raise ValueError("mbps_per_bit must be a finite nonnegative number")
    if (isinstance(block_length, (bool, np.bool_))
            or not isinstance(block_length, (int, np.integer))
            or int(block_length) < 1):
        raise ValueError("block_length must be a positive integer")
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
        with np.errstate(over="ignore", invalid="ignore"):
            bit_totals = bits[draw].sum(axis=1, dtype=np.float64)
            slot_totals = slots[draw].sum(axis=1, dtype=np.float64)
            batch_rates = scale * (bit_totals / slot_totals)
        if not np.all(np.isfinite(batch_rates)):
            raise ValueError("Bootstrap throughput rate overflowed to a non-finite value")
        rates[start:stop] = batch_rates
    return np.quantile(rates, (0.025, 0.975)).tolist()


_CLUSTER_THROUGHPUT_FIELDS = (
    "thp_wall_clock_mbps",
    "thp_including_srs_mbps",
    "thp_duty_cycle_mbps",
)


def _mbps_per_bit(point, field):
    if field not in _CLUSTER_THROUGHPUT_FIELDS:
        raise ValueError(f"Unsupported cluster-normalized throughput field: {field!r}")
    raw_slot_s = point.get("slot_seconds")
    if isinstance(raw_slot_s, (bool, np.bool_)) or not isinstance(raw_slot_s, (int, float, np.integer, np.floating)):
        raise ValueError("slot_seconds must be a finite positive number")
    slot_s = float(raw_slot_s)
    if not isfinite(slot_s) or slot_s <= 0:
        raise ValueError("slot_seconds must be a finite positive number")
    if field == "thp_duty_cycle_mbps":
        raw_duty = point.get("ul_duty_cycle")
        if isinstance(raw_duty, (bool, np.bool_)) or not isinstance(raw_duty, (int, float, np.integer, np.floating)):
            raise ValueError("ul_duty_cycle must be a finite number in [0, 1]")
        duty_cycle = float(raw_duty)
        if not isfinite(duty_cycle) or not 0.0 <= duty_cycle <= 1.0:
            raise ValueError("ul_duty_cycle must be a finite number in [0, 1]")
    else:
        duty_cycle = 1.0
    scale = duty_cycle / (slot_s * 1e6)
    if not isfinite(scale):
        raise ValueError("slot_seconds is too small for finite throughput scaling")
    return scale


def add_throughput_statistics(point, clusters, *, coherence_s: float = 0.0):
    """Record the observed periods and the CI for the wall-clock or duty-adjusted rate.

    ``coherence_s`` is the channel coherence time carried across SRS periods.
    It is zero when periods use independent channel draws.
    """
    coherence = _nonnegative_float("coherence_s", coherence_s)
    field = "thp_wall_clock_mbps" if "thp_wall_clock_mbps" in point else "thp_duty_cycle_mbps"
    scale = _mbps_per_bit(point, field)
    bits_arr = _strict_int_array([cluster["delivered_payload_bits"] for cluster in clusters], "delivered_payload_bits")
    slots_arr = _strict_int_array([cluster["num_slots"] for cluster in clusters], "num_slots")
    if np.any(bits_arr < 0):
        raise ValueError("Cluster delivered_payload_bits must be nonnegative")
    if np.any(slots_arr <= 0):
        raise ValueError("Cluster slot counts must be positive")
    elapsed_s = sum(int(x) for x in slots_arr) * float(point["slot_seconds"])
    if not isfinite(elapsed_s):
        raise ValueError("Total cluster elapsed duration overflowed to a non-finite value")
    coherence_clusters = coherence / (elapsed_s / len(clusters)) if clusters and elapsed_s > 0 else 1.0
    block_length = bootstrap_block_length(len(clusters), coherence_clusters)
    point.update({
        "throughput_srs_clusters": clusters,
        "throughput_ci95_num_clusters": len(clusters),
        "throughput_ci95_block_length": block_length,
        "throughput_ci95_mbps": _ratio_ci95(bits_arr, slots_arr, scale, block_length),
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
        if not is_finite_number(snr):
            raise ValueError(f"{label} contains an invalid SNR point")
        snr_key = 0.0 if snr == 0.0 else float(snr)
        if snr_key in points:
            raise ValueError(f"{label} contains duplicate SNR point {snr:g} dB")
        points[snr_key] = point
    cfg = _optional_mapping(run, "config", f"{label} config")
    sweep = _optional_mapping(cfg, "sweep", f"{label} config.sweep")
    if "snr_db" in sweep:
        grid = sweep["snr_db"]
        if (not isinstance(grid, (list, tuple)) or len(grid) != len(points)
                or any(not is_finite_number(s) for s in grid)
                or {0.0 if s == 0.0 else float(s) for s in grid} != points.keys()):
            raise ValueError(f"{label} does not match the configured SNR grid")
    return points


def _canonical_json(value, label: str) -> str:
    try:
        return json.dumps(normalize_config_value(value), sort_keys=True, allow_nan=False)
    except TypeError as exc:
        raise ValueError(f"{label} contains non-JSON-serializable values") from exc


def _extract_clusters(clusters, label: str):
    if not isinstance(clusters, (list, tuple)):
        raise ValueError(f"{label} throughput_srs_clusters must be a list")
    timeline = []
    bits = []
    for cluster in clusters:
        if not isinstance(cluster, Mapping):
            raise ValueError(f"{label} cluster entry must be a JSON object")
        slot_index = cluster.get("srs_slot_index")
        num_slots = cluster.get("num_slots")
        delivered = cluster.get("delivered_payload_bits")
        if (isinstance(slot_index, (bool, np.bool_)) or not isinstance(slot_index, (int, np.integer))
                or int(slot_index) < 0
                or isinstance(num_slots, (bool, np.bool_)) or not isinstance(num_slots, (int, np.integer))
                or int(num_slots) < 1
                or isinstance(delivered, (bool, np.bool_)) or not isinstance(delivered, (int, np.integer))
                or int(delivered) < 0):
            raise ValueError(f"{label} cluster entry contains invalid integer fields")
        timeline.append((int(slot_index), int(num_slots)))
        bits.append(int(delivered))
    return timeline, bits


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
    digest = metadata.get("channel_fingerprints_sha256")
    if digest is None and "aligned_reanalysis" in metadata:
        digest = metadata.get("source_channel_fingerprints_sha256")
    return normalize_config_value(inputs), mode, digest


def validate_pairing_sources(runs):
    """Check that variants within one seed share a physical channel draw."""
    sources = {name: _pairing_inputs(run, name) for name, run in runs.items()}
    for name_a, name_b in combinations(sources, 2):
        inputs_a, mode_a, digest_a = sources[name_a]
        inputs_b, mode_b, digest_b = sources[name_b]
        for key in inputs_a:
            if (_canonical_json(inputs_a[key], f"{name_a} {key}")
                    != _canonical_json(inputs_b[key], f"{name_b} {key}")):
                raise ValueError(f"Cannot pair {name_a} and {name_b}: {key} differs")
        if (_canonical_json(mode_a, f"{name_a} srs_estimator")
                == _canonical_json(mode_b, f"{name_b} srs_estimator")
                and _canonical_json(digest_a, f"{name_a} channel_fingerprints_sha256")
                != _canonical_json(digest_b, f"{name_b} channel_fingerprints_sha256")):
            raise ValueError(f"Cannot pair {name_a} and {name_b}: channel fingerprints differ")


def paired_throughput_differences(runs, field, *, label_prefix: str = "codebook"):
    """Compute A minus B using identical SRS-period draws for both variants."""
    if not isinstance(runs, Mapping):
        raise ValueError("runs must be a mapping of variant names to run objects")
    if not isinstance(label_prefix, str) or not label_prefix:
        raise ValueError("label_prefix must be a non-empty string")
    if field not in _CLUSTER_THROUGHPUT_FIELDS:
        raise ValueError(
            f"paired_throughput_differences requires a cluster-normalized throughput field "
            f"in {_CLUSTER_THROUGHPUT_FIELDS}, got {field!r}"
        )
    by_codebook = {name: index_snr_points(run, name) for name, run in runs.items()}
    validate_pairing_sources(runs)
    rows = []
    for (name_a, points_a), (name_b, points_b) in combinations(by_codebook.items(), 2):
        if points_a.keys() != points_b.keys():
            raise ValueError(f"Cannot pair {name_a} and {name_b}: SNR grids differ")
        for snr_db in sorted(points_a):
            a, b = points_a[snr_db], points_b[snr_db]
            clusters_a = a.get("throughput_srs_clusters")
            clusters_b = b.get("throughput_srs_clusters")
            for side_name, clusters in ((name_a, clusters_a), (name_b, clusters_b)):
                if clusters is not None and not isinstance(clusters, (list, tuple)):
                    raise ValueError(f"{side_name} at {snr_db:g} dB throughput_srs_clusters must be a list")
            has_a = bool(clusters_a)
            has_b = bool(clusters_b)
            if has_a != has_b:
                raise ValueError(f"Cannot pair {name_a} and {name_b} at {snr_db:g} dB: timelines differ")
            if not has_a:
                continue
            timeline_a, bits_a = _extract_clusters(clusters_a, f"{name_a} at {snr_db:g} dB")
            timeline_b, bits_b = _extract_clusters(clusters_b, f"{name_b} at {snr_db:g} dB")
            scale = _mbps_per_bit(a, field)
            if timeline_a != timeline_b or scale != _mbps_per_bit(b, field):
                raise ValueError(f"Cannot pair {name_a} and {name_b} at {snr_db:g} dB: timelines differ")
            val_a, val_b = a.get(field), b.get(field)
            if (isinstance(val_a, (bool, np.bool_)) or not isinstance(val_a, (int, float, np.integer, np.floating))
                    or not isfinite(float(val_a)) or float(val_a) < 0.0
                    or isinstance(val_b, (bool, np.bool_)) or not isinstance(val_b, (int, float, np.integer, np.floating))
                    or not isfinite(float(val_b)) or float(val_b) < 0.0):
                raise ValueError(f"Invalid {field} for {name_a}/{name_b} at {snr_db:g} dB")
            diff_mbps = float(val_a) - float(val_b)
            if not isfinite(diff_mbps):
                raise ValueError(f"Throughput difference overflowed for {name_a}/{name_b} at {snr_db:g} dB")
            # Both runs share the channel timeline, so use the longer of their blocks,
            # clamped to the number of clusters to match _ratio_ci95.
            raw_a = a.get("throughput_ci95_block_length", 1)
            raw_b = b.get("throughput_ci95_block_length", 1)
            block_a = 1 if raw_a is None else raw_a
            block_b = 1 if raw_b is None else raw_b
            if type(block_a) is not int or block_a < 1 or type(block_b) is not int or block_b < 1:
                raise ValueError(f"Invalid throughput_ci95_block_length for {name_a}/{name_b} at {snr_db:g} dB")
            block_length = min(max(block_a, block_b), len(timeline_a))
            differences = [x - y for x, y in zip(bits_a, bits_b)]
            rows.append({
                f"{label_prefix}_a": name_a,
                f"{label_prefix}_b": name_b,
                "snr_db": snr_db,
                "difference_mbps": diff_mbps,
                "difference_ci95_mbps": _ratio_ci95(
                    differences, [slots for _, slots in timeline_a], scale, block_length,
                ),
                "num_srs_clusters": len(timeline_a),
                "block_length": block_length,
            })
    return rows
