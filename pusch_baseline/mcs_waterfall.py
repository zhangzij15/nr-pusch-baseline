"""Fixed-MCS PUSCH batches on a replayable multi-antenna channel bank."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import warnings

import numpy as np

from .config import loads_strict_json, normalize_config_value, rx_array_gain_shift_db

# Approximate 10% knees used only to choose the first measured SNRs.
_START_DB = (-26, -24, -23, -22, -21, -19, -18, -17, -16, -16,
             -14, -13, -12, -11, -10, -10, -9, -8, -8, -7,
             -7, -6, -6, -5, -4, -4, -3, -2, -1)
WATERFALL_SNRS = tuple(range(-36, 13))
# Revision 10 binds shifted non-64R CDL bracket centers and channel-bank physics checks.
WATERFALL_REVISION = 10


def waterfall_snr_grid(
    step_db: float = 1.0,
    *,
    min_snr_db: int = -36,
    max_snr_db: int = 12,
) -> tuple[int | float, ...]:
    """Return the [min_snr_db, max_snr_db] dB waterfall SNR grid at a power-of-two sub-dB step."""
    if type(step_db) not in (int, float) or not isfinite(step_db) or step_db <= 0:
        raise ValueError("step_db must be a finite positive number")
    if type(min_snr_db) is not int or type(max_snr_db) is not int:
        raise ValueError("min_snr_db and max_snr_db must be integers")
    if min_snr_db >= max_snr_db:
        raise ValueError("min_snr_db must be strictly less than max_snr_db")
    if step_db == 1.0:
        if min_snr_db == -36 and max_snr_db == 12:
            return WATERFALL_SNRS
        return tuple(range(min_snr_db, max_snr_db + 1))
    if not 2**-6 <= step_db <= 1.0:
        raise ValueError("step_db must be a power-of-two sub-dB step in [0.015625, 1.0] (e.g., 1, 0.5, 0.25, 0.125)")
    ratio = 1.0 / float(step_db)
    steps_per_db = round(ratio)
    if steps_per_db < 1 or abs(ratio - steps_per_db) > 1e-9 or steps_per_db & (steps_per_db - 1):
        raise ValueError("step_db must divide 1.0 by a power of two (e.g., 1, 0.5, 0.25, 0.125)")
    n_steps = (max_snr_db - min_snr_db) * steps_per_db
    return tuple(
        0.0 if round(min_snr_db + i / steps_per_db, 6) == 0.0 else round(min_snr_db + i / steps_per_db, 6)
        for i in range(n_steps + 1)
    )


def _channel_batch(channels, indices):
    if len(indices) == 1:
        return channels[indices[0]:indices[0] + 1]
    step = indices[1] - indices[0]
    if np.all(np.diff(indices) == step):
        return channels[indices[0]:indices[-1] + 1:step]
    return channels[indices]


def _fold_channel_batch(channel_batch: np.ndarray, batch_weights: np.ndarray, device):
    """Apply per-TB Rank-1 TX precoder weights in PyTorch (bit-exact to einsum, multi-threaded)."""
    import torch

    with warnings.catch_warnings():
        # Read-only memmap slices are never mutated; avoid copying the 4-port input tensor.
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        ch_t = torch.from_numpy(channel_batch)
    w_t = torch.as_tensor(batch_weights, dtype=ch_t.dtype)
    effective = ch_t[:, :, 0] * w_t[:, 0, None, None, None]
    for port in range(1, ch_t.shape[2]):
        effective.addcmul_(ch_t[:, :, port], w_t[:, port, None, None, None])
    return effective[:, None, :, None, None].to(device=device)


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def checkpoint_source(cfg, bank):
    return _digest(normalize_config_value([WATERFALL_REVISION, cfg.to_dict(), bank]))


def validated_checkpoints(points, source, mcs_index, snrs, count):
    """Reject mixed runs and damaged measurements before using any cached BLER."""
    if type(count) is not int or count < 1:
        raise ValueError("Checkpoint TB count must be a positive integer")
    by_snr = {}
    for point in points:
        if not isinstance(point, dict):
            raise ValueError("Measured checkpoint must be a JSON object")
        data = point.copy()
        checksum = data.pop("checkpoint_sha256", None)
        snr, errors = data.get("snr_db"), data.get("tb_errors")
        snr_key = None
        if type(snr) in (int, float) and isfinite(snr):
            snr_key = 0.0 if snr == 0.0 else float(snr)
        if (
            snr_key is None or snr_key not in snrs or snr_key in by_snr
            or type(data.get("mcs_index")) is not int or data["mcs_index"] != mcs_index
            or type(data.get("num_tb")) is not int or data["num_tb"] != count
            or type(errors) is not int or not 0 <= errors <= count
            or type(data.get("bler")) not in (int, float) or data["bler"] != errors / count
            or checksum != _digest([source, data])
        ):
            raise ValueError("Measured checkpoint is damaged or does not match the configuration or channel bank")
        by_snr[snr_key] = point
    return by_snr


def simulate_mcs_curve(cfg, bank_path, mcs_index, batch_size, on_point=None, *,
                       snr_points=None, completed_points=(), min_snr_step: float = 1.0,
                       weight_locks=()):
    """Measure one TS 38.214 Table 1 row. Resume only from unchanged points of this run."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(min_snr_step) not in (int, float) or not isfinite(min_snr_step) or min_snr_step <= 0:
        raise ValueError("min_snr_step must be a finite positive number")
    if cfg.precision not in ("single", "double"):
        raise ValueError("precision must be one of ('single', 'double')")
    cfg.carrier.validate()
    cfg.channel.validate(cfg.pusch)

    import torch

    from .config import validate_grant_coderate
    from .link import PuschLink
    from .mcs_waterfall_channel import WaterfallWeights, _close_memmap, slot_fingerprint
    from .paired_inputs import paired_payload_bits, paired_pusch_inputs

    bank_path = Path(bank_path)
    bank = loads_strict_json((bank_path / "bank.json").read_text(encoding="utf-8"))
    channels = None
    noise_bank = None
    weights = None
    try:
        weights = WaterfallWeights(cfg, bank_path, bank, locks=weight_locks)
        real_dtype = torch.float64 if cfg.precision == "double" else torch.float32
        complex_np_dtype = np.dtype("complex128" if cfg.precision == "double" else "complex64")
        channels = np.load(bank_path / "channel.npy", mmap_mode="r")
        if (not isinstance(channels, np.ndarray)
                or channels.shape != tuple(bank["shape"])
                or channels.dtype != complex_np_dtype):
            raise ValueError("Channel bank channel.npy shape or dtype does not match bank metadata")
        frame_slots = np.load(bank_path / "slots.npy")
        slots_per_frame = 10 * cfg.carrier.subcarrier_spacing_khz // 15
        if (not isinstance(frame_slots, np.ndarray)
                or frame_slots.ndim != 1
                or len(frame_slots) != bank["num_tb"]
                or not np.issubdtype(frame_slots.dtype, np.integer)
                or bool(np.any(frame_slots < 0))
                or bool(np.any(frame_slots >= slots_per_frame))):
            _close_memmap(frame_slots)
            raise ValueError(
                f"Channel bank slots.npy must be a 1D integer array in [0, {slots_per_frame - 1}] matching bank num_tb"
            )
        slots = {
            int(slot): np.flatnonzero(frame_slots == slot)
            for slot in sorted(set(frame_slots))
        }
        count = len(frame_slots)
        abs_slots_path = bank_path / "abs_slots.npy"
        if abs_slots_path.is_file():
            abs_slots = np.load(abs_slots_path)
            if (not isinstance(abs_slots, np.ndarray)
                    or abs_slots.ndim != 1
                    or len(abs_slots) != count
                    or not np.issubdtype(abs_slots.dtype, np.integer)
                    or bool(np.any(abs_slots < 0))):
                _close_memmap(abs_slots)
                raise ValueError("Channel bank abs_slots.npy must be a non-negative 1D integer array matching slots.npy")
        elif "slot_sha256" in bank:
            raise ValueError("Channel bank is missing abs_slots.npy required by slot_sha256")
        else:
            abs_slots = np.arange(count, dtype=np.int64)
        # Always verify the pairing before using cached noise, even on a fresh curve.
        fingerprint = slot_fingerprint(frame_slots, abs_slots)
        if bank.setdefault("slot_sha256", fingerprint) != fingerprint:
            raise ValueError("Measured checkpoint source: slots.npy or abs_slots.npy does not match bank slot_sha256")
        source = checkpoint_source(cfg, bank)
        table_snr_indices = {
            (0.0 if float(snr) == 0.0 else float(snr)): i
            for i, snr in enumerate(bank["snrs"])
        }
        if snr_points is not None:
            parsed_snrs = []
            for raw_snr in snr_points:
                if (isinstance(raw_snr, (bool, np.bool_))
                        or not isinstance(raw_snr, (int, float, np.integer, np.floating))
                        or not isfinite(float(raw_snr))):
                    raise ValueError(f"snr_points must contain finite real SNR values, got {raw_snr!r}")
                snr_val = float(raw_snr)
                snr_val = 0.0 if snr_val == 0.0 else snr_val
                if snr_val not in table_snr_indices:
                    raise ValueError(f"Requested SNR {snr_val:g} dB is not present in the channel bank")
                parsed_snrs.append(snr_val)
            if len(set(parsed_snrs)) != len(parsed_snrs):
                raise ValueError("snr_points must contain distinct SNR values")
            snr_points = tuple(parsed_snrs)
        completed = validated_checkpoints(completed_points, source, mcs_index, table_snr_indices, count)
        # The effective frequency response already includes the selected rank-one
        # precoder and its power scale. One logical port carries the data and DM-RS.
        grant = replace(
            cfg.pusch, num_antenna_ports=1, rank=1, precoding="non-codebook", tpmi=0,
            mcs_index=mcs_index,
        )
        grant.validate()
        validate_grant_coderate(cfg.carrier.n_size_grid, grant)
        decoder_cache = {}
        component_cache = {}
        links = {
            slot: PuschLink(
                replace(cfg, carrier=replace(cfg.carrier, slot_number=slot), pusch=grant),
                external_channel=True, tb_decoder_cache=decoder_cache, allow_low_rate=True,
                component_cache=component_cache,
            )
            for slot in slots
        }
        reference = next(iter(links.values()))
        first_symbol, num_symbols = grant.symbol_allocation
        allocated_channels = channels[..., first_symbol:first_symbol + num_symbols, :]
        grid = reference.resource_grid
        noise_tail_shape = (1, cfg.num_rx_ant, grid.num_ofdm_symbols, grid.fft_size)
        payload_bank = paired_payload_bits(cfg.sweep.seed, abs_slots, reference.tb_size_bits)
        noise_path = bank_path / "noise.npy"
        if (abs_slots_path.is_file() and noise_path.is_file()
                and type(bank.get("seed")) is int and bank["seed"] == cfg.sweep.seed):
            candidate_noise = np.load(noise_path, mmap_mode="r")
            if (isinstance(candidate_noise, np.ndarray)
                    and candidate_noise.shape == (count, *noise_tail_shape)
                    and candidate_noise.dtype == complex_np_dtype):
                noise_bank = candidate_noise
            else:
                _close_memmap(candidate_noise)
        # The transmitted OFDM grid depends only on (payload, slot, grant), not SNR.
        # Cache per-(slot, batch) grids up to 256 MiB to avoid re-running TBEncoder at every SNR.
        cache_tx_grids = (
            count * grid.num_ofdm_symbols * grid.fft_size * complex_np_dtype.itemsize
            <= 256 * 1024 * 1024
        )
        tx_grids = {}
        expected_qam = reference.grant_metadata["qam_bits_per_symbol"]
        expected_rate = reference.grant_metadata["target_coderate"]
        for point in completed.values():
            if (point.get("tb_size_bits") != reference.tb_size_bits
                    or point.get("qam_bits_per_symbol") != expected_qam
                    or point.get("target_coderate") != expected_rate):
                raise ValueError("Measured checkpoint does not match the grant")

        def get_point(snr):
            if snr in completed:
                return completed[snr]
            no = reference.noise_variance(snr)
            snr_weights = weights[table_snr_indices[snr]]
            errors = 0
            with torch.no_grad():
                for slot, indices in slots.items():
                    for start in range(0, len(indices), batch_size):
                        group = indices[start:start + batch_size]
                        h = _fold_channel_batch(
                            _channel_batch(allocated_channels, group), snr_weights[group], no.device,
                        )
                        if noise_bank is not None:
                            payload = torch.as_tensor(payload_bank[group], dtype=real_dtype, device=no.device)
                            standard_noise = torch.as_tensor(
                                np.array(_channel_batch(noise_bank, group), copy=True), device=no.device,
                            )
                        else:
                            payload, standard_noise = paired_pusch_inputs(
                                cfg.sweep.seed, abs_slots[group], reference.tb_size_bits, noise_tail_shape,
                                real_dtype, no.device,
                            )
                        tx_grid = None
                        if cache_tx_grids:
                            tx_key = (slot, start)
                            tx_grid = tx_grids.get(tx_key)
                            if tx_grid is None:
                                tx_grid = links[slot].transmit_grid(payload)
                                tx_grids[tx_key] = tx_grid
                        errors += links[slot].count_block_errors(
                            len(group), no, channel_response=h, payload=payload,
                            standard_noise=standard_noise, tx_grid=tx_grid,
                        )
            point = {
                "mcs_index": mcs_index,
                "qam_bits_per_symbol": expected_qam,
                "target_coderate": expected_rate,
                "tb_size_bits": reference.tb_size_bits,
                "snr_db": snr,
                "num_tb": count,
                "tb_errors": errors,
                "bler": errors / count,
            }
            point["checkpoint_sha256"] = _digest([source, point])
            if on_point is not None:
                on_point(point.copy())
            return point

        return sample_curve(cfg, bank, mcs_index, snr_points, min_snr_step, get_point)
    finally:
        if weights is not None:
            weights.close()
        _close_memmap(noise_bank)
        _close_memmap(channels)


def sample_curve(cfg, bank, mcs_index, snr_points, min_snr_step, get_point, *, points=None):
    """Run the same sampling decisions against either a decoder or a saved row."""
    if points is None:
        points = {}

    def measure(snr):
        snr = float(snr)
        if snr == 0.0:
            snr = 0.0
        if snr not in points:
            points[snr] = get_point(snr)
        return points[snr]["bler"]

    if snr_points is not None:
        snr_points = tuple(0.0 if float(snr) == 0.0 else float(snr) for snr in snr_points)
        for snr in snr_points:
            measure(snr)
        return [points[snr] for snr in snr_points]

    # The LMMSE receiver's transition lies below the original LS search hints.
    # The measured bounds still determine how far to extend each side.
    table_snr_indices = {0.0 if float(s) == 0.0 else float(s) for s in bank["snrs"]}
    if not table_snr_indices:
        raise ValueError("Channel bank contains no SNR points")
    available = sorted(table_snr_indices)
    min_snr, max_snr = available[0], available[-1]

    def nearest(target: float) -> float:
        idx = bisect_left(available, target)
        if idx == 0:
            return available[0]
        if idx == len(available):
            return available[-1]
        before, after = available[idx - 1], available[idx]
        return before if target - before <= after - target else after

    def step_down(current: float) -> float:
        target = max(min_snr, current - 2.0)
        if target in table_snr_indices:
            return target
        idx = bisect_left(available, current)
        if idx == 0:
            return current
        cand = nearest(target)
        return cand if cand < current else available[idx - 1]

    def step_up(current: float) -> float:
        target = min(max_snr, current + 2.0)
        if target in table_snr_indices:
            return target
        idx = bisect_left(available, current)
        if idx >= len(available) - 1:
            return current
        cand = nearest(target)
        return cand if cand > current else available[idx + 1]

    rx_shift = rx_array_gain_shift_db(cfg.num_rx_ant, 64) if cfg.channel.kind == "cdl" else 0
    center = float(_START_DB[mcs_index] - (5 if cfg.channel.estimator == "lmmse" else 0) - rx_shift)
    low = nearest(min(max_snr, max(min_snr, center - 4.0)))
    high = nearest(max(min_snr, min(max_snr, center + 4.0)))
    snr = low
    while True:
        measure(snr)
        if snr >= high - 1e-9:
            break
        next_snr = step_up(snr)
        if next_snr <= snr or next_snr > high + 1e-9:
            break
        snr = next_snr
    while measure(low) < 0.75 and low > min_snr:
        low = step_down(low)
    tail_target = 0.008 if (min_snr_step < 1.0 and bank["num_tb"] >= 256) else 0.03
    while measure(high) > tail_target and high < max_snr:
        high = step_up(high)
    measure(low)
    measure(high)

    # Iteratively refine brackets crossing the waterfall down to min_snr_step:
    # 0.5 dB across the full transition, and down to min_snr_step (e.g. 0.25 dB)
    # wherever BLER drops steeply or crosses the lower knee into zero errors.
    coarse_levels = (0.85, 0.6, 0.35, 0.15, 0.05, 0.015) if min_snr_step < 1.0 else (0.75, 0.4, 0.1, 0.03)
    while True:
        sampled = sorted(points)
        added = False
        for left, right in zip(sampled, sampled[1:]):
            gap = right - left
            if gap <= min_snr_step + 1e-9:
                continue
            lo = bisect_right(available, left)
            hi = bisect_left(available, right)
            candidates = [snr for snr in available[lo:hi] if snr not in points]
            if not candidates:
                continue
            mid_target = (left + right) / 2.0
            mid = min(candidates, key=lambda snr: abs(snr - mid_target))
            left_bler, right_bler = points[left]["bler"], points[right]["bler"]
            steep_drop = (
                min_snr_step < 1.0
                and left_bler >= 0.012
                and (right_bler == 0.0 or left_bler / right_bler >= 2.2)
            )
            if gap > 0.5 + 1e-9:
                refine = steep_drop or any(left_bler >= level > right_bler for level in coarse_levels)
            else:
                refine = steep_drop or (left_bler >= 0.12 and right_bler < 0.05)
            if refine:
                measure(mid)
                added = True
        if not added:
            break
    return [points[snr] for snr in sorted(points)]
