"""Reuse the same sampled PUSCH channel and sounded precoders for every MCS."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from operator import index as as_index
import os
from pathlib import Path

import numpy as np
import torch
from sionna.phy import config as sionna_config
from sionna.phy.nr import PUSCHConfig

from .adaptation import select_grants
from .adaptive_simulation import SoundingChannel, _sounding_epochs
from .config import SRS_BANDWIDTHS_PRB, checked_noise_variance, normalize_config_value
from .link import precoder_amplitude_scale
from .outputs import atomic_open
from .paired_inputs import write_paired_noise_memmap
from .simulation import _CODEBOOK_SIZES
from .srs import SrsEstimator, _to_complex_dtype


def _parse_snr(snr) -> float:
    if isinstance(snr, (bool, np.bool_)) or not isinstance(snr, (int, float, np.integer, np.floating)):
        raise ValueError(f"SNR must be a finite real number, got {snr!r}")
    try:
        value = float(snr)
    except OverflowError as exc:
        raise ValueError(f"SNR must be a finite real number, got {snr!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"SNR must be a finite real number, got {snr!r}")
    return 0.0 if value == 0.0 else value


def slot_fingerprint(frame_slots, abs_slots):
    """Bind the DM-RS slot indices and the paired payload/noise sample indices."""
    return sha256(np.asarray([frame_slots, abs_slots], dtype="<i8").tobytes()).hexdigest()


def _variance_by_snr(snrs, dtype):
    real_dtype = np.empty((), dtype=dtype).real.dtype
    precision = "double" if real_dtype == np.dtype(np.float64) else "single"
    return np.asarray(
        [checked_noise_variance(_parse_snr(snr), precision) for snr in snrs],
        dtype=real_dtype,
    )


def _weight_tpmis(cfg):
    settings = cfg.adaptation
    grant = cfg.pusch
    if settings is None or (grant.num_antenna_ports, grant.rank, grant.precoding) != (4, 1, "codebook"):
        raise ValueError("The channel bank requires SRS and a four-port Rank 1 codebook configuration")
    if settings.rank_tpmi_candidates is None:
        return tuple(range(_CODEBOOK_SIZES[1][0]))
    if any(rank != 1 for rank, _ in settings.rank_tpmi_candidates):
        raise ValueError("The channel bank only supports Rank 1 adaptation.rank_tpmi_candidates")
    return tuple(tpmi for _, tpmi in settings.rank_tpmi_candidates)


def _channel_physics_fingerprint(cfg) -> str:
    """Hash physical channel, carrier timing, and sounding schedule fields defining channel.npy."""
    channel_fields = asdict(cfg.channel)
    channel_fields.pop("estimator", None)
    payload = {
        "channel": channel_fields,
        "carrier": {
            "subcarrier_spacing_khz": cfg.carrier.subcarrier_spacing_khz,
            "n_size_grid": cfg.carrier.n_size_grid,
            "slot_number": cfg.carrier.slot_number,
        },
        "adaptation": {
            "channel_evolution": cfg.adaptation.channel_evolution,
            "tdd_pattern": cfg.adaptation.tdd_pattern,
            "srs_period_slots": cfg.adaptation.srs_period_slots,
            "srs_start_symbol": cfg.adaptation.srs_start_symbol,
        },
    }
    return sha256(
        json.dumps(normalize_config_value(payload), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _srs_precoders(cfg, *, power_per_active_re: float = 1.0):
    tpmis = _weight_tpmis(cfg)
    settings = cfg.adaptation
    grant = cfg.pusch
    estimator = SrsEstimator(
        grant.num_antenna_ports, cfg.carrier.n_size_grid, settings.srs_sequence_id,
        start_symbol=settings.srs_start_symbol if settings.tdd_pattern is not None else None,
        power_per_active_re=power_per_active_re,
    )
    # Only the 3GPP codebook precoding matrices are needed for SRS scoring;
    # avoid coupling lookup to cfg.pusch.mcs_index or TB rate planning.
    pusch = PUSCHConfig()
    pusch.num_antenna_ports = grant.num_antenna_ports
    pusch.num_layers = 1
    pusch.precoding = grant.precoding
    candidates = {}
    for tpmi in tpmis:
        pusch.tpmi = tpmi
        matrix = pusch.precoding_matrix
        scale = precoder_amplitude_scale(matrix, grant.num_antenna_ports, settings.tx_power_mode)
        candidates[(1, tpmi, grant.mcs_index)] = (matrix * scale, 0)
    return estimator, candidates


def _precoder_weights(estimator, candidates, observation, standard_noise, noise, srs_error):
    estimate = observation if standard_noise is None else estimator.estimate_from_observation(
        observation, noise, standard_noise,
    )
    key, _ = select_grants(
        estimate, noise, candidates, None, 0.0, {None: candidates}, srs_error_variance=srs_error,
    )[None]
    return candidates[key][0][:, 0]


def _close_memmap(array) -> None:
    if array is None:
        return
    mmap = getattr(array, "_mmap", None)
    if mmap is not None:
        mmap.close()
    elif hasattr(array, "close"):
        array.close()


class WaterfallWeights:
    """Read the bank's weights, sharing deferred calculations across MCS workers.

    For older banks, provide the original SRS sequence ID and start symbol:
    their metadata does not identify those settings.
    """

    def __init__(self, cfg, directory, bank, *, locks=()):
        if not isinstance(bank, dict):
            raise ValueError("Channel bank metadata must be a JSON object")
        if cfg.precision not in ("single", "double"):
            raise ValueError("precision must be one of ('single', 'double')")
        expected_dtype = np.dtype("complex128" if cfg.precision == "double" else "complex64")
        raw_dtype = bank.get("dtype")
        if not isinstance(raw_dtype, str):
            raise ValueError("Channel bank dtype must be a string")
        try:
            bank_dtype = np.dtype(raw_dtype)
        except TypeError as exc:
            raise ValueError("Requested precision does not match the channel bank") from exc
        if bank_dtype != expected_dtype:
            raise ValueError("Requested precision does not match the channel bank")
        tpmis = _weight_tpmis(cfg)
        settings = cfg.adaptation
        raw_tpmis = bank.get("tpmi_candidates")
        if raw_tpmis is None:
            stored_tpmis = list(range(_CODEBOOK_SIZES[1][0]))
        else:
            if not isinstance(raw_tpmis, (list, tuple)) or any(type(t) is not int for t in raw_tpmis):
                raise ValueError("Channel bank tpmi_candidates must be a list of integers")
            stored_tpmis = list(raw_tpmis)
        if sorted(stored_tpmis) != sorted(tpmis):
            raise ValueError("Requested TPMI candidates do not match the channel bank")
        num_tb = bank.get("num_tb")
        if type(num_tb) is not int or num_tb < 1:
            raise ValueError("Channel bank num_tb must be a positive integer")
        raw_shape = bank.get("shape")
        if (not isinstance(raw_shape, (list, tuple)) or len(raw_shape) != 5
                or any(type(dim) is not int for dim in raw_shape) or raw_shape[0] != num_tb):
            raise ValueError("Channel bank shape metadata is invalid")
        slot_shape = (cfg.num_rx_ant, cfg.pusch.num_antenna_ports, 14, 12 * cfg.carrier.n_size_grid)
        if tuple(raw_shape[1:]) != slot_shape:
            raise ValueError("Requested antenna or frequency grid dimensions do not match the channel bank")
        raw_snrs = bank.get("snrs")
        if not isinstance(raw_snrs, (list, tuple)) or not raw_snrs:
            raise ValueError("Channel bank snrs must be a non-empty list")
        parsed_snrs = [_parse_snr(snr) for snr in raw_snrs]
        if len(set(parsed_snrs)) != len(parsed_snrs):
            raise ValueError("Channel bank snrs must contain distinct values")
        for field, stored in (
            ("tx_power_mode", bank.get("tx_power_mode", "full_power")),
            ("srs_estimator", bank.get("srs_estimator", "real")),
            ("srs_sequence_id", bank.get("srs_sequence_id", settings.srs_sequence_id)),
            ("srs_start_symbol", bank.get("srs_start_symbol", settings.srs_start_symbol)),
        ):
            expected = getattr(settings, field)
            if type(stored) is not type(expected) or stored != expected:
                raise ValueError(f"Requested {field} does not match the channel bank")
        if "ue_yaw_offsets_deg" in bank:
            raw_yaws = bank["ue_yaw_offsets_deg"]
            if not isinstance(raw_yaws, (list, tuple)):
                raise ValueError("Channel bank ue_yaw_offsets_deg must be a list of finite numbers")
            stored_yaws = []
            for angle in raw_yaws:
                if isinstance(angle, (bool, np.bool_)) or not isinstance(
                    angle, (int, float, np.integer, np.floating)
                ):
                    raise ValueError("Channel bank ue_yaw_offsets_deg must be a list of finite numbers")
                try:
                    val = float(angle)
                except OverflowError as exc:
                    raise ValueError("Channel bank ue_yaw_offsets_deg must be a list of finite numbers") from exc
                if not np.isfinite(val):
                    raise ValueError("Channel bank ue_yaw_offsets_deg must be a list of finite numbers")
                stored_yaws.append(0.0 if val == 0.0 else val)
            expected_yaws = [0.0 if float(a) == 0.0 else float(a) for a in cfg.channel.ue_yaw_offsets_deg]
            if stored_yaws != expected_yaws:
                raise ValueError("Requested ue_yaw_offsets_deg does not match the channel bank")
        raw_srs_power = bank.get("srs_power_per_active_re", 1.0)
        if isinstance(raw_srs_power, (bool, np.bool_)) or not isinstance(
            raw_srs_power, (int, float, np.integer, np.floating)
        ):
            raise ValueError("Channel bank srs_power_per_active_re must be a finite positive number")
        try:
            srs_power = float(raw_srs_power)
        except OverflowError as exc:
            raise ValueError("Channel bank srs_power_per_active_re must be a finite positive number") from exc
        if not np.isfinite(srs_power) or srs_power <= 0.0:
            raise ValueError("Channel bank srs_power_per_active_re must be a finite positive number")
        port_amp = float(np.sqrt(srs_power / cfg.pusch.num_antenna_ports))
        if port_amp == 0.0 or not np.isfinite(1.0 / port_amp):
            raise ValueError("Channel bank srs_power_per_active_re is outside representable range")
        self._srs_power_per_active_re = srs_power
        if "channel_physics_sha256" in bank:
            stored_physics = bank["channel_physics_sha256"]
            if not isinstance(stored_physics, str) or stored_physics != _channel_physics_fingerprint(cfg):
                raise ValueError("Requested physical channel settings do not match the channel bank")
        self._directory = Path(directory)
        self._locks = locks
        self._eager = None
        self._srs_inputs = None
        self._dtype = expected_dtype
        self._shape = (num_tb, cfg.pusch.num_antenna_ports)
        try:
            weights_path = self._directory / "weights.npy"
            self._eager = np.load(weights_path, mmap_mode="r") if weights_path.is_file() else None
            if self._eager is not None:
                expected_eager_shape = (len(parsed_snrs), num_tb, cfg.pusch.num_antenna_ports)
                if (not isinstance(self._eager, np.ndarray)
                        or self._eager.shape != expected_eager_shape
                        or self._eager.dtype != expected_dtype):
                    raise ValueError("Channel bank weights.npy shape or dtype does not match bank metadata")
            else:
                # Old banks did not record the SRS sequence or symbol. Their
                # unqualified weight files may have been filled by another configuration.
                self._cache_prefix = "weights"
                if "srs_sequence_id" not in bank or "srs_start_symbol" not in bank:
                    self._cache_prefix = f"weights_srs{settings.srs_sequence_id}_sym{settings.srs_start_symbol}"
                self._cfg = cfg
                self._srs_inputs = np.load(self._directory / "srs.npy", mmap_mode="r")
                epoch_stops = np.load(self._directory / "epoch_stops.npy")
                if (not isinstance(epoch_stops, np.ndarray) or epoch_stops.ndim != 1
                        or epoch_stops.size < 1 or not np.issubdtype(epoch_stops.dtype, np.integer)):
                    _close_memmap(epoch_stops)
                    raise ValueError("Channel bank epoch_stops.npy must be a non-empty 1D integer array")
                if (int(epoch_stops[0]) < 0
                        or (epoch_stops.size > 1 and not bool(np.all(epoch_stops[1:] >= epoch_stops[:-1])))
                        or int(epoch_stops[-1]) != num_tb):
                    raise ValueError("Channel bank epoch_stops.npy must be non-decreasing in [0, num_tb] ending at num_tb")
                self._epoch_stops = epoch_stops
                self._srs_ideal = settings.srs_estimator == "perfect"
                if self._srs_ideal:
                    expected_srs_shape = (
                        len(epoch_stops), 12 * cfg.carrier.n_size_grid, cfg.num_rx_ant, cfg.pusch.num_antenna_ports,
                    )
                else:
                    valid_widths = [w for w in SRS_BANDWIDTHS_PRB if w <= cfg.carrier.n_size_grid]
                    if not valid_widths:
                        raise ValueError("SRS requires a grid with at least 4 PRBs")
                    expected_srs_shape = (len(epoch_stops), 2, cfg.num_rx_ant, 4, 6 * max(valid_widths))
                if (not isinstance(self._srs_inputs, np.ndarray)
                        or self._srs_inputs.shape != expected_srs_shape
                        or self._srs_inputs.dtype != expected_dtype):
                    raise ValueError("Channel bank srs.npy shape or dtype does not match bank metadata")
                self._noise = _variance_by_snr(parsed_snrs, self._dtype)
                self._scoring = None
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        _close_memmap(self._eager)
        self._eager = None
        _close_memmap(self._srs_inputs)
        self._srs_inputs = None

    def __enter__(self) -> WaterfallWeights:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _load_cached_weights(self, path: Path) -> np.ndarray:
        cached = np.load(path)
        if not isinstance(cached, np.ndarray) or cached.shape != self._shape or cached.dtype != self._dtype:
            _close_memmap(cached)
            raise ValueError(f"Cached waterfall weights file {path.name} does not match channel bank")
        return cached

    def __getitem__(self, snr_index: int) -> np.ndarray:
        if isinstance(snr_index, (bool, np.bool_)):
            raise TypeError("SNR index must be an integer")
        index = as_index(snr_index)
        if self._eager is not None:
            return self._eager[index]
        num_snrs = len(self._noise)
        if index < 0:
            index += num_snrs
        if not 0 <= index < num_snrs:
            raise IndexError("SNR index out of range")
        path = self._directory / f"{self._cache_prefix}_{index}.npy"
        if path.is_file():
            return self._load_cached_weights(path)
        lock = self._locks[index % len(self._locks)] if self._locks else nullcontext()
        with lock:
            if path.is_file():
                return self._load_cached_weights(path)
            if self._scoring is None:
                self._scoring = _srs_precoders(self._cfg, power_per_active_re=self._srs_power_per_active_re)
            estimator, candidates = self._scoring
            noise = float(self._noise[index])
            srs_error = None if self._srs_ideal else estimator.error_variance(noise)
            weights = np.empty(self._shape, dtype=self._dtype)
            start = 0
            for inputs, stop in zip(self._srs_inputs, self._epoch_stops, strict=True):
                observed, standard_noise = (inputs, None) if self._srs_ideal else inputs
                weights[start:stop] = _precoder_weights(
                    estimator, candidates, observed, standard_noise, noise, srs_error,
                )
                start = stop
            try:
                with atomic_open(path, "wb") as stream:
                    np.save(stream, weights)
            except PermissionError:
                # Another caller without shared worker locks may have published it.
                if not path.is_file():
                    raise
                return self._load_cached_weights(path)
            return weights


def write_channel_bank(cfg, snrs, num_tb, directory, *, on_progress=None, defer_weights=False):
    """Write physical channels, physical slot indices and the SRS inputs or weights."""
    cfg.validate()
    settings = cfg.adaptation
    grant = cfg.pusch
    if cfg.channel.kind == "custom":
        raise ValueError("The channel bank requires a built-in fading channel")
    if type(num_tb) is not int or num_tb < 1:
        raise ValueError("num_tb must be a positive integer")
    snrs = [_parse_snr(snr) for snr in snrs]
    if not snrs or len(set(snrs)) != len(snrs):
        raise ValueError("snrs must contain distinct finite SNR values")

    dtype = np.dtype("complex128" if cfg.precision == "double" else "complex64")
    noise_variance = _variance_by_snr(snrs, dtype)
    estimator, candidates = _srs_precoders(cfg)
    srs_ideal = settings.srs_estimator == "perfect"
    # Per-port power metadata is an average over the entire candidate SNR grid.
    defer_weights = defer_weights and settings.tx_power_mode == "full_power"

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    channel_path = directory / "channel.npy"
    weight_path = directory / "weights.npy"
    srs_path = directory / "srs.npy"
    stops_path = directory / "epoch_stops.npy"
    slots_path = directory / "slots.npy"
    abs_slots_path = directory / "abs_slots.npy"
    noise_path = directory / "noise.npy"
    metadata_path = directory / "bank.json"
    bank_files = (channel_path, weight_path, srs_path, stops_path, slots_path, abs_slots_path, noise_path, metadata_path)
    if any(os.path.lexists(path) for path in bank_files) or any(directory.glob("weights_*.npy")):
        raise FileExistsError(f"Channel bank files already exist in {directory}")

    # Every writer claims channel.npy first. A failed build must never remove
    # files that appeared after the initial directory check.
    created = {}

    def reserve(path: Path) -> Path:
        path.touch(exist_ok=False)
        created[path] = path.stat(follow_symlinks=False)
        return path

    shape = (num_tb, cfg.num_rx_ant, grant.num_antenna_ports, 14, 12 * cfg.carrier.n_size_grid)
    channels = None
    srs_inputs = None
    succeeded = False
    try:
        channels = np.lib.format.open_memmap(reserve(channel_path), mode="w+", dtype=dtype, shape=shape)
        weights = None
        if not defer_weights:
            weights = np.empty((len(snrs), num_tb, grant.num_antenna_ports), dtype=dtype)
            selected = np.empty((len(snrs), grant.num_antenna_ports), dtype=dtype)
            srs_errors = [None if srs_ideal else estimator.error_variance(float(noise)) for noise in noise_variance]
        slots = np.empty(num_tb, dtype=np.int32)
        abs_slots = np.empty(num_tb, dtype=np.int64)
        digest = sha256()
        sionna_config.seed = cfg.sweep.seed
        epochs = list(_sounding_epochs(settings, num_tb))
        total_slots = epochs[-1][-1] + 1
        channel = SoundingChannel(cfg, None, estimator, full_sounding_grid=srs_ideal, total_slots=total_slots)
        srs_noise = np.random.default_rng(cfg.sweep.seed)
        slots_per_frame = 10 * cfg.carrier.subcarrier_spacing_khz // 15

        index = 0
        progress_interval = max(1, num_tb // 10)
        epoch_stops = []
        with torch.no_grad():
            for epoch_index, epoch in enumerate(epochs):
                pilot_slot = epoch[0]
                responses = channel.slots(tuple(slot - pilot_slot for slot in epoch), start_slot=pilot_slot)
                sounding = np.ascontiguousarray(next(responses))
                digest.update(memoryview(sounding).cast("B"))
                # Draw the SRS noise seed in both modes so real and ideal banks stay paired.
                srs_seed = int(srs_noise.integers(0, 2**32))
                observed, standard_noise = (sounding, None) if srs_ideal else estimator.prepare_pilots(
                    sounding, np.random.default_rng(srs_seed),
                )
                if defer_weights:
                    if srs_inputs is None:
                        input_shape = observed.shape if srs_ideal else (2, *observed.shape)
                        srs_inputs = np.lib.format.open_memmap(
                            reserve(srs_path), mode="w+", dtype=dtype, shape=(len(epochs), *input_shape),
                        )
                    if srs_ideal:
                        srs_inputs[epoch_index] = _to_complex_dtype(observed, dtype)
                    else:
                        srs_inputs[epoch_index, 0] = _to_complex_dtype(observed, dtype)
                        srs_inputs[epoch_index, 1] = _to_complex_dtype(standard_noise, dtype)
                else:
                    for snr_index, (noise, srs_error) in enumerate(zip(noise_variance, srs_errors, strict=True)):
                        selected[snr_index] = _precoder_weights(
                            estimator, candidates, observed, standard_noise, float(noise), srs_error,
                        )

                for slot, response in zip(epoch[1:], responses, strict=True):
                    slot_ch = np.ascontiguousarray(response[0, 0, :, 0].detach().cpu().numpy(), dtype=dtype)
                    digest.update(memoryview(slot_ch).cast("B"))
                    channels[index] = slot_ch
                    if weights is not None:
                        weights[:, index] = selected
                    slots[index] = (cfg.carrier.slot_number + slot) % slots_per_frame
                    abs_slots[index] = slot
                    index += 1
                    if on_progress is not None and (index % progress_interval == 0 or index == num_tb):
                        on_progress(index, num_tb)
                if defer_weights:
                    epoch_stops.append(index)

        if index != num_tb:
            raise RuntimeError(f"Expected {num_tb} PUSCH slots, obtained {index}")
        channels.flush()
        if srs_inputs is not None:
            srs_inputs.flush()
        _close_memmap(srs_inputs)
        _close_memmap(channels)
        srs_inputs = channels = None

        if defer_weights:
            np.save(reserve(stops_path), np.asarray(epoch_stops, dtype=np.intp))
        else:
            np.save(reserve(weight_path), weights)
        np.save(reserve(slots_path), slots)
        np.save(reserve(abs_slots_path), abs_slots)
        write_paired_noise_memmap(
            cfg.sweep.seed,
            abs_slots,
            (1, cfg.num_rx_ant, 14, 12 * cfg.carrier.n_size_grid),
            dtype,
            reserve(noise_path),
        )
        # The noise writer atomically replaces the reservation.
        created[noise_path] = noise_path.stat(follow_symlinks=False)
        metadata = {
            "snrs": snrs,
            "num_tb": num_tb,
            "shape": list(shape),
            "dtype": dtype.name,
            "seed": cfg.sweep.seed,
            "num_tpmi_candidates": len(candidates),
            **({"tpmi_candidates": [key[1] for key in candidates]} if settings.rank_tpmi_candidates is not None else {}),
            "tx_power_mode": settings.tx_power_mode,
            "srs_estimator": settings.srs_estimator,
            "srs_sequence_id": settings.srs_sequence_id,
            "srs_start_symbol": estimator.symbol_indices[0],
            "srs_power_per_active_re": estimator.power_per_active_re,
            "mean_data_re_tx_power": (1.0 if settings.tx_power_mode == "full_power" else
                                      float(np.mean(np.sum(np.abs(weights)**2, axis=-1)))),
            "ue_yaw_offsets_deg": list(cfg.channel.ue_yaw_offsets_deg),
            "channel_physics_sha256": _channel_physics_fingerprint(cfg),
            "physical_sha256": digest.hexdigest(),
            "slot_sha256": slot_fingerprint(slots, abs_slots),
            "physical_sha256_definition": (
                "C-order complex bytes of each epoch's SRS observation (raw pilot CFR, or the "
                "full-band CFR averaged over SRS symbols for an ideal SRS estimator) followed "
                "by full PUSCH slot CFRs, in physical-slot order"
            ),
        }
        metadata_text = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        # channel.npy already excludes concurrent bank builders. Publish the
        # completion marker in one step so readers never see an empty bank.json.
        with atomic_open(metadata_path, "w", encoding="utf-8") as stream:
            stream.write(metadata_text)
            if os.path.lexists(metadata_path):
                raise FileExistsError(f"Channel bank metadata already exists: {metadata_path}")
        succeeded = True
        return metadata
    finally:
        _close_memmap(srs_inputs)
        _close_memmap(channels)
        srs_inputs = channels = None
        if not succeeded:
            for path, original in created.items():
                try:
                    if os.path.samestat(original, path.stat(follow_symlinks=False)):
                        path.unlink()
                except FileNotFoundError:
                    pass
