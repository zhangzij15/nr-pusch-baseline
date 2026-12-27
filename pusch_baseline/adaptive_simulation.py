"""SRS-driven, single-UE uplink simulation on a slot timeline."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from itertools import count
import math

import numpy as np
import torch
from scipy.constants import speed_of_light
from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.nr.utils import calculate_tb_size
from sionna.phy.ofdm import ResourceGrid

from .adaptation import select_grants, select_mcs_for_precoder
from .continuous_channel import ContinuousCir, _normal_cp_symbol_starts
from .link import PuschLink, _pusch_config, build_cir_model, precoder_amplitude_scale
from .mcs_stability import assess_mcs_stability
from .olla import McsIndexController, OllaController
from .paired_inputs import paired_pusch_inputs
from .srs import SrsEstimator
from .throughput_statistics import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, add_throughput_statistics, coherence_time_s,
)


def _build_tap_response(frequencies, delays):
    if delays.ndim != 4:
        return None
    delays = delays.to(device=frequencies.device, dtype=frequencies.dtype)
    phase = (-2 * np.pi * frequencies) * delays[..., None]
    return torch.exp(torch.complex(torch.zeros_like(phase), phase))


def _ofdm_frequency_response(frequencies, path_gains, delays, *, tap_response=None):
    complex_dtype = torch.complex128 if frequencies.dtype == torch.float64 else torch.complex64
    path_gains = path_gains.to(device=frequencies.device, dtype=complex_dtype)
    if tap_response is None:
        delays = delays.to(device=frequencies.device, dtype=frequencies.dtype)
        if delays.ndim != 4:
            return cir_to_ofdm_channel(frequencies, path_gains, delays)

        # Common delays let all antenna pairs and OFDM symbols share one tap
        # Fourier matrix per link, avoiding a full path-by-subcarrier tensor.
        phase = (-2 * np.pi * frequencies) * delays[..., None]
        tap_response = torch.exp(torch.complex(torch.zeros_like(phase), phase))
    batch, rx, rx_ports, tx, tx_ports, num_paths, num_symbols = path_gains.shape
    gains_by_link = path_gains.permute(0, 1, 3, 2, 4, 6, 5).reshape(
        batch, rx, tx, rx_ports * tx_ports * num_symbols, num_paths,
    )
    response = (gains_by_link @ tap_response).reshape(
        batch, rx, tx, rx_ports, tx_ports, num_symbols, tap_response.shape[-1],
    )
    return response.transpose(2, 3)


def _scale_complex_by_f64(tensor: torch.Tensor, scale_f64: float) -> torch.Tensor:
    """Divide a complex tensor by a positive float64 scalar without float32 reciprocal overflow."""
    real_view = torch.view_as_real(tensor.resolve_conj()).to(torch.float64) / scale_f64
    return torch.view_as_complex(real_view.to(tensor.real.dtype).contiguous())


class SoundingChannel:
    """Sample CIR responses for a sounding slot and its following data slots.

    In ``per_period`` mode each SRS epoch draws an independent CIR trajectory.
    In ``continuous`` mode a single physical CIR realization evolves smoothly
    across all SRS periods using exact OFDM symbol timestamps.
    """

    def __init__(self, cfg, channel_model_factory, estimator, *,
                 full_sounding_grid: bool = False, total_slots: int | None = None):
        num_subcarriers = cfg.carrier.n_size_grid * 12
        subcarrier_spacing = cfg.carrier.subcarrier_spacing_khz * 1000
        self._frequencies = subcarrier_frequencies(
            num_subcarriers, subcarrier_spacing, precision=cfg.precision,
        )
        self._estimator = estimator
        self._full_sounding_grid = full_sounding_grid
        self._pilot_tones = torch.tensor(estimator.subcarrier_indices, device=self._frequencies.device)
        self._pilot_symbols = torch.tensor(estimator.symbol_indices, device=self._frequencies.device)
        self._pilot_frequencies = self._frequencies[self._pilot_tones]
        self._num_rx_ant = cfg.num_rx_ant
        self._num_tx_ports = cfg.pusch.num_antenna_ports
        self._normalize = cfg.channel.normalize
        self._custom_delays = cfg.channel.kind == "custom"
        self._continuous = (
            cfg.adaptation is not None and cfg.adaptation.channel_evolution == "continuous"
        )
        self._sampled_epoch = False
        self._drop_rms = None
        self._drop_rms_f64 = None
        self._tap_cache = None
        if cfg.channel.kind == "awgn":
            dtype = torch.complex128 if cfg.precision == "double" else torch.complex64
            self._awgn_response = torch.ones(
                (1, 1, cfg.num_rx_ant, 1, 1, 14, num_subcarriers),
                dtype=dtype, device=self._frequencies.device,
            )
            self._model = None
        else:
            # The grid represents occupied tones with an integer CP. Physical
            # CIR timing is independent of FFT size and PRB allocation.
            average_cp = round(num_subcarriers * (cfg.slot_duration_s * subcarrier_spacing / 14 - 1))
            resource_grid = ResourceGrid(
                num_ofdm_symbols=14, fft_size=num_subcarriers,
                subcarrier_spacing=subcarrier_spacing, num_tx=1,
                cyclic_prefix_length=average_cp,
                num_streams_per_tx=cfg.pusch.num_antenna_ports, precision=cfg.precision,
            )
            self._sampling_frequency = 14 / cfg.slot_duration_s
            self._spacing_khz = cfg.carrier.subcarrier_spacing_khz
            self._first_carrier_symbol = 14 * cfg.carrier.slot_number
            cir = build_cir_model(cfg, resource_grid, channel_model_factory)
            total_symbols = total_slots * 14 if self._continuous and total_slots is not None else None
            self._model = ContinuousCir(
                cir, cfg.sweep.seed, total_symbols=total_symbols, precision=cfg.precision,
            )

    def _ideal_sounding(self, channel_slot):
        symbols = channel_slot.index_select(2, self._pilot_symbols)
        return symbols.mean(dim=2).movedim(-1, 0).detach().cpu().numpy()

    def _pilot_sounding(self, channel_slot):
        pilots = channel_slot.index_select(2, self._pilot_symbols).index_select(-1, self._pilot_tones)
        return pilots.detach().cpu().numpy()

    def slots(self, offsets, *, start_slot: int = 0, paired_sounding: bool = False):
        """Yield sounding channel info, then full responses on active data slots."""
        if isinstance(start_slot, (bool, np.bool_)) or not isinstance(start_slot, (int, np.integer)) or int(start_slot) < 0:
            raise ValueError("start_slot must be a nonnegative integer")
        start_slot = int(start_slot)
        ideal_srs = self._full_sounding_grid or paired_sounding
        real_srs = not self._full_sounding_grid or paired_sounding
        if self._model is None:
            slot = self._awgn_response[0, 0, :, 0]
            ideal = self._ideal_sounding(slot) if ideal_srs else None
            real = self._pilot_sounding(slot) if real_srs else None
            yield {"perfect": ideal, "real": real} if paired_sounding else (ideal if ideal_srs else real)
            for _ in offsets[1:]:
                yield self._awgn_response
            return

        if not self._continuous and self._sampled_epoch:
            self._model.next_drop()
            self._drop_rms = None
            self._drop_rms_f64 = None
            self._tap_cache = None
        self._sampled_epoch = True
        srs_abs_slot = start_slot + offsets[0]
        need_full_srs_slot = self._normalize and self._drop_rms is None and self._drop_rms_f64 is None
        srs_syms = (
            np.arange(14, dtype=np.int32) if need_full_srs_slot
            else np.asarray(self._estimator.symbol_indices, dtype=np.int32)
        )
        chunks = [srs_abs_slot * 14 + srs_syms]
        for off in offsets[1:]:
            chunks.append((start_slot + off) * 14 + np.arange(14, dtype=np.int32))
        all_indices = np.concatenate(chunks)
        origin = 0 if self._continuous else srs_abs_slot * 14
        times = _normal_cp_symbol_starts(all_indices + self._first_carrier_symbol, self._spacing_khz)
        times -= _normal_cp_symbol_starts(origin + self._first_carrier_symbol, self._spacing_khz)
        path_gains, delays = self._model.sample(
            all_indices - origin, self._sampling_frequency, sample_times=times,
        )
        expected_head = (1, 1, self._num_rx_ant, 1, self._num_tx_ports)
        if (
            not isinstance(path_gains, torch.Tensor)
            or path_gains.ndim != 7
            or path_gains.shape[:5] != expected_head
            or path_gains.shape[5] < 1
            or path_gains.shape[6] != len(all_indices)
        ):
            raise ValueError(
                f"CIR path_gains must have shape (*{expected_head}, num_paths, {len(all_indices)}), "
                f"got {getattr(path_gains, 'shape', None)!r}"
            )
        num_paths = path_gains.shape[5]
        if not isinstance(delays, torch.Tensor) or not (
            (delays.ndim == 4 and delays.shape == (1, 1, 1, num_paths))
            or (delays.ndim == 6 and delays.shape == (*expected_head, num_paths))
        ):
            raise ValueError(
                f"CIR delays must have 4D shape (1, 1, 1, {num_paths}) or 6D shape {(*expected_head, num_paths)}, "
                f"got {getattr(delays, 'shape', None)!r}"
            )

        n_srs = len(srs_syms)
        srs_gains = path_gains[..., :n_srs]
        # Native drop delays have stable identity. A custom CIR may update its
        # tensor (including a NumPy-backed tensor) in place, so compare a snapshot.
        cached = self._tap_cache
        reuse_taps = cached is not None and (
            cached[0] is delays
            or (
                self._custom_delays
                and cached[0].device == delays.device
                and cached[0].dtype == delays.dtype
                and cached[0].shape == delays.shape
                and torch.equal(cached[0], delays)
            )
        )
        if reuse_taps:
            full_tap, pilot_tap = cached[1:]
        else:
            full_tap = _build_tap_response(self._frequencies, delays)
            pilot_tap = None
        if need_full_srs_slot:
            sounding = _ofdm_frequency_response(self._frequencies, srs_gains, delays, tap_response=full_tap)
            real_dtype = sounding.real.dtype
            real_view = torch.view_as_real(sounding.resolve_conj())
            lo_t, hi_t = real_view.aminmax()
            peak = float(hi_t.abs().maximum(lo_t.abs()).item())
            safe_lo, safe_hi = (1e-15, 1e18) if real_dtype == torch.float32 else (1e-140, 1e140)
            if peak == 0.0:
                self._drop_rms = torch.ones((), dtype=sounding.dtype, device=sounding.device)
                self._drop_rms_f64 = None
                scaled = sounding[0, 0, :, 0] / self._drop_rms
            elif safe_lo <= peak <= safe_hi or not math.isfinite(peak):
                power = sounding.abs().square()
                if power.device.type == "cpu":
                    # A global torch CPU reduction partitions the sum by thread count.
                    # Use NumPy's fixed reduction order and float64 sqrt so subnormal
                    # intermediate float32 mean powers cannot underflow before sqrt.
                    rms = power.new_tensor(math.sqrt(float(power.detach().numpy().mean(dtype=np.float64))))
                else:
                    rms = power.mean(dtype=torch.float64).sqrt().to(real_dtype)
                del power
                self._drop_rms = torch.where(rms > 0, rms, torch.ones_like(rms)).to(sounding.dtype)
                self._drop_rms_f64 = None
                scaled = sounding[0, 0, :, 0] / self._drop_rms
            else:
                # Peak-scaled float64 RMS avoids float32/float64 overflow above ~1.8e19
                # and underflow below ~1e-19 while preserving deterministic CPU reduction order.
                if sounding.device.type == "cpu":
                    arr64 = np.ascontiguousarray(sounding.detach().numpy(), dtype=np.complex128).view(np.float64)
                    scaled64 = arr64 / peak
                    mean_scaled = float((scaled64 * scaled64).mean(dtype=np.float64)) * 2.0
                    rms_val = peak * math.sqrt(mean_scaled)
                else:
                    scale_t = torch.tensor(peak, dtype=torch.float64, device=sounding.device)
                    scaled64 = real_view.to(torch.float64) / scale_t
                    rms_val = float((scale_t * ((scaled64 * scaled64).mean() * 2.0).sqrt()).item())
                finfo = torch.finfo(real_dtype)
                if rms_val == 0.0:
                    self._drop_rms = torch.ones((), dtype=sounding.dtype, device=sounding.device)
                    self._drop_rms_f64 = None
                    scaled = sounding[0, 0, :, 0] / self._drop_rms
                elif finfo.tiny * 16.0 <= rms_val <= finfo.max / 16.0:
                    self._drop_rms = torch.tensor(rms_val, dtype=sounding.dtype, device=sounding.device)
                    self._drop_rms_f64 = None
                    scaled = sounding[0, 0, :, 0] / self._drop_rms
                else:
                    self._drop_rms = None
                    self._drop_rms_f64 = rms_val
                    scaled = _scale_complex_by_f64(sounding[0, 0, :, 0], rms_val)
            ideal = self._ideal_sounding(scaled) if ideal_srs else None
            real = self._pilot_sounding(scaled) if real_srs else None
            del scaled, sounding

        if not reuse_taps and full_tap is not None:
            if self._drop_rms is not None:
                full_tap = full_tap / self._drop_rms
            pilot_tap = full_tap.index_select(-1, self._pilot_tones).contiguous()
            cached_delays = delays.detach().clone() if self._custom_delays else delays
            self._tap_cache = (cached_delays, full_tap, pilot_tap)
        if not need_full_srs_slot:
            ideal = real = None
            if ideal_srs:
                sounding = _ofdm_frequency_response(
                    self._frequencies, srs_gains, delays, tap_response=full_tap,
                )
                if self._drop_rms_f64 is not None:
                    sounding = _scale_complex_by_f64(sounding, self._drop_rms_f64)
                elif full_tap is None and self._drop_rms is not None:
                    sounding = sounding / self._drop_rms
                ideal = sounding[0, 0, :, 0].mean(dim=2).movedim(-1, 0).detach().cpu().numpy()
                del sounding
            if real_srs:
                # Project pilot tones directly so paired sounding matches solo real-SRS
                # GEMM shapes and rounding (notably on CUDA cuBLAS) bit-for-bit.
                sounding = _ofdm_frequency_response(
                    self._pilot_frequencies, srs_gains, delays, tap_response=pilot_tap,
                )
                if self._drop_rms_f64 is not None:
                    sounding = _scale_complex_by_f64(sounding, self._drop_rms_f64)
                elif pilot_tap is None and self._drop_rms is not None:
                    sounding = sounding / self._drop_rms
                real = sounding[0, 0, :, 0].detach().cpu().numpy()
                del sounding
        yield {"perfect": ideal, "real": real} if paired_sounding else (ideal if ideal_srs else real)

        cursor = n_srs
        for _ in offsets[1:]:
            response = _ofdm_frequency_response(
                self._frequencies, path_gains[..., cursor:cursor + 14], delays, tap_response=full_tap,
            )
            cursor += 14
            if self._drop_rms_f64 is not None:
                response = _scale_complex_by_f64(response, self._drop_rms_f64)
            elif full_tap is None and self._drop_rms is not None:
                response = response / self._drop_rms
            yield response


def _sounding_epochs(settings, tb_limit, *, start_slot=0):
    """Yield an SRS slot followed by its PUSCH slots on the physical timeline.

    With a TDD pattern, ``srs_period_slots`` is the minimum gap between soundings.
    Use the first S slot, then the first S slot at or beyond that gap after
    each sounding. The actual intervals can vary with the pattern.
    """
    if isinstance(tb_limit, (bool, np.bool_)) or not isinstance(tb_limit, (int, np.integer)) or tb_limit < 0:
        raise ValueError("tb_limit must be a nonnegative integer")
    if isinstance(start_slot, (bool, np.bool_)) or not isinstance(start_slot, (int, np.integer)) or start_slot < 0:
        raise ValueError("start_slot must be a nonnegative integer")
    start_slot = int(start_slot)
    if tb_limit == 0:
        return
    settings.validate_sounding_schedule()
    pattern = settings.tdd_pattern
    if pattern is None:
        data_per_epoch = settings.srs_period_slots - 1
        for sent in range(0, tb_limit, data_per_epoch):
            start = start_slot + sent + sent // data_per_epoch
            length = 1 + min(data_per_epoch, tb_limit - sent)
            yield range(start, start + length)
        return

    epoch = []
    sent = 0
    for slot in count(start_slot):
        kind = pattern[slot % len(pattern)]
        if kind == "S" and (not epoch or slot - epoch[0] >= settings.srs_period_slots):
            if epoch:
                yield epoch
            epoch = [slot]
        elif kind == "U" and epoch:
            epoch.append(slot)
            sent += 1
            if sent == tb_limit:
                yield epoch
                return


sounding_epochs = _sounding_epochs


def _grant_configurations(cfg, mcs_indices):
    options = {}
    candidates = {}
    sizes = {}
    for rank, tpmi in cfg.adaptation.rank_tpmi(cfg.pusch):
        grant = replace(cfg.pusch, rank=rank, tpmi=tpmi)
        pc = _pusch_config(replace(cfg, pusch=replace(grant, mcs_index=mcs_indices[0])))
        matrix = pc.precoding_matrix
        if matrix is None:
            matrix = np.eye(rank, dtype=np.complex128)
        matrix = matrix * precoder_amplitude_scale(
            matrix, cfg.pusch.num_antenna_ports, cfg.adaptation.tx_power_mode,
        )
        for mcs in mcs_indices:
            key = (rank, tpmi, mcs)
            if (rank, mcs) not in sizes:
                try:
                    pc.tb.mcs_index = mcs
                    tbs = int(pc.tb_size)
                    _, cb_size, _, _, _, cw_lengths = calculate_tb_size(
                        target_tb_size=tbs, num_coded_bits=pc.num_coded_bits,
                        target_coderate=pc.tb.target_coderate,
                        modulation_order=pc.tb.num_bits_per_symbol, num_layers=rank,
                    )
                    effective_rate = int(cb_size) / int(cw_lengths.max())
                    if effective_rate > 0.95:
                        raise ValueError(f"Sionna cannot encode effective LDPC rate {effective_rate:.3f}")
                    sizes[rank, mcs] = tbs
                except (AssertionError, ValueError) as exc:
                    raise ValueError(f"Invalid adaptation candidate (rank={rank}, TPMI={tpmi}, "
                                     f"MCS={mcs}): {exc}") from exc
            candidates[key] = (matrix, sizes[rank, mcs])
            options[key] = replace(grant, mcs_index=mcs)
    return options, candidates


def _summarize_point(cfg, candidates, snr_db, num_slots, num_srs_slots, counts, srs_grants, stop_reason):
    num_tb = sum(count for count, _ in counts.values())
    tb_errors = sum(errors for _, errors in counts.values())
    attempted_bits = sum(count * candidates[key][1] for key, (count, _) in counts.items())
    delivered_bits = sum((count - errors) * candidates[key][1]
                         for key, (count, errors) in counts.items())
    slot_seconds = cfg.slot_duration_s
    net_thp = delivered_bits / (num_slots * slot_seconds * 1e6)
    snr_val = float(snr_db)
    point = {
        "snr_db": 0.0 if snr_val == 0.0 else snr_val,
        "num_tb": num_tb,
        "tb_errors": tb_errors,
        "successful_tb": num_tb - tb_errors,
        "num_slots": num_slots,
        "num_srs_slots": num_srs_slots,
        "attempted_payload_bits": attempted_bits,
        "delivered_payload_bits": delivered_bits,
        "slot_seconds": slot_seconds,
        "ul_duty_cycle": cfg.sweep.ul_duty_cycle,
        "bler": tb_errors / num_tb,
        "thp_scheduled_mbps": delivered_bits / (num_tb * slot_seconds * 1e6),
        "thp_including_srs_mbps": net_thp,
        "thp_duty_cycle_mbps": net_thp * cfg.sweep.ul_duty_cycle,
        "thp_peak_mbps": attempted_bits / (num_tb * slot_seconds * 1e6),
        "stop_reason": stop_reason,
        "grant_counts": [
            {"rank": rank, "tpmi": tpmi, "mcs_index": mcs, "num_tb": count,
             "tb_errors": errors, "tb_size_bits": candidates[(rank, tpmi, mcs)][1]}
            for (rank, tpmi, mcs), (count, errors) in sorted(counts.items())
        ],
    }
    if cfg.adaptation.tdd_pattern is not None:
        point["num_idle_slots"] = num_slots - num_tb - num_srs_slots
        point["thp_wall_clock_mbps"] = net_thp
    if srs_grants:
        point["srs_grants"] = srs_grants
    return point


@dataclass
class _SweepPoint:
    noise_variance: torch.Tensor
    srs_error_variance: np.ndarray
    counts: dict
    srs_grants: dict
    mcs_trace: dict = field(default_factory=lambda: defaultdict(list))
    throughput_clusters: dict = field(default_factory=lambda: defaultdict(list))
    num_tb: int = 0
    num_slots: int = 0
    num_srs_slots: int = 0
    tb_errors: int = 0
    stop_reason: str = "max_tb"
    last_abs_srs_slot: int | None = None
    last_abs_data_slot: int | None = None


def _can_fold_precoder(cfg, rank: int) -> bool:
    """Fold codebook precoders into the effective channel for Sionna-supported port counts."""
    return cfg.pusch.precoding == "codebook" and rank in (1, 2, 4)


def _slot_pusch_inputs(seed, absolute_slot, max_tb_size, noise_shape, real_dtype, device="cpu"):
    """Pair the payload prefix and unit-variance complex noise by physical slot."""
    return paired_pusch_inputs(seed, (absolute_slot,), max_tb_size, noise_shape[1:], real_dtype, device)


def _stability(trace, window_tb, olla, *, check_drift: bool = True):
    return assess_mcs_stability(
        [(sample["mcs_index"], sample["tb_error"]) for sample in trace],
        window_tb=window_tb, target_bler=olla.target_bler, bler_tolerance=olla.tolerance,
        max_mcs_spread=olla.max_mcs_spread if check_drift else None,
    )


def _check_calibration(summary, trace, olla, lowest_mcs, highest_mcs, *, check_drift: bool = True):
    stats = _stability(trace, olla.window_tb, olla, check_drift=check_drift)
    recent = trace[-3 * olla.window_tb:]
    trailing = trace[-olla.window_tb:]
    all_lowest = bool(trailing) and all(sample["mcs_index"] == lowest_mcs for sample in trailing)
    all_highest = bool(trailing) and all(sample["mcs_index"] == highest_mcs for sample in trailing)
    if stats["stable"]:
        status = "converged"
    elif stats["status"] != "bler_outside_window":
        status = stats["status"]
    elif stats["pooled_bler"] > olla.target_bler:
        status = "at_mcs_floor" if all_lowest else "above_target"
    else:
        status = "at_mcs_ceiling" if all_highest else "below_target"
    return {
        **summary, "calibration_bler": stats["pooled_bler"],
        "calibration_num_tb": len(recent), "calibration_status": status,
        "calibration_all_lowest_mcs": all_lowest, "calibration_all_highest_mcs": all_highest,
        "calibration_stability": stats,
    }


def _add_target_result(point, calibration, settings, highest_mcs, measurement_stability=None):
    bler = point["bler"]
    at_ceiling = all(grant["mcs_index"] == highest_mcs for grant in point["grant_counts"])
    if measurement_stability is not None and calibration["calibration_status"] == "at_mcs_floor":
        status = "at_mcs_floor"
    elif calibration["calibration_status"] not in {"converged", "at_mcs_ceiling"}:
        status = "calibration_not_converged"
    elif point["num_tb"] < settings.window_tb:
        status = "insufficient_samples"
    elif settings.in_target_window(bler):
        status = "at_target" if calibration["calibration_status"] == "converged" else "at_mcs_ceiling"
        if status == "at_target" and measurement_stability is not None and not measurement_stability["stable"]:
            status = "measurement_" + measurement_stability["status"]
    elif bler > settings.target_bler:
        status = "above_target"
    else:
        status = "at_mcs_ceiling" if at_ceiling else "below_target"

    point.update(calibration)
    point.update({
        "target_bler": settings.target_bler,
        "bler_tolerance": settings.tolerance,
        "target_status": status,
        "thp_at_target_mbps": point["thp_duty_cycle_mbps"] if status == "at_target" else None,
    })


def _record_cluster_start(clusters: list[dict], srs_slot: int, prev_slots: int, lead_in: int = 0) -> None:
    if clusters:
        gap = srs_slot - prev_slots
        next_lead = min(lead_in, gap)
        # Charge trailing idle slots to the preceding period and leading slots to the new one.
        clusters[-1]["num_slots"] += gap - next_lead
        initial_slots = next_lead + 1
    else:
        initial_slots = srs_slot + 1
    clusters.append({
        "srs_slot_index": srs_slot,
        "num_slots": initial_slots,
        "delivered_payload_bits": 0,
    })


def _schedule_grants(grants, controllers_at_snr, candidates, thresholds, margin_db, direct_mcs):
    if controllers_at_snr is None:
        return {name: key for name, (key, _) in grants.items()}
    if direct_mcs:
        return {name: (*key[:2], controllers_at_snr[name].mcs_index) for name, (key, _) in grants.items()}
    return {
        name: select_mcs_for_precoder(
            key[:2], sinr_db, candidates, thresholds, margin_db + controllers_at_snr[name].margin_offset_db,
        ) for name, (key, sinr_db) in grants.items()
    }


def _channel_coherence_s(cfg) -> float:
    """Coherence time carried across SRS periods, or zero for independent periods."""
    channel = cfg.channel
    if cfg.adaptation.channel_evolution != "continuous" or channel.kind not in ("tdl", "cdl"):
        return 0.0
    doppler_hz = channel.ue_speed_kmh / 3.6 * channel.carrier_frequency_ghz * 1e9 / speed_of_light
    coherence = coherence_time_s(doppler_hz)
    # JSON metadata cannot hold infinity. A static trajectory saturates the block length anyway.
    return coherence if np.isfinite(coherence) else float(np.finfo(float).max)


def _next_sounding_slot(settings, last_srs: int) -> int:
    """Find the next eligible sounding occasion on the same physical timeline."""
    earliest = last_srs + settings.srs_period_slots
    pattern = settings.tdd_pattern
    if pattern is None:
        return earliest
    return next(slot for slot in count(earliest) if pattern[slot % len(pattern)] == "S")


def _build_adaptive_metadata(
    cfg, metadata, estimator, *, direct_mcs, check_stability, mcs_indices, warmup_hash, measurement_hash,
):
    settings = cfg.adaptation
    olla = settings.olla
    tdd = settings.tdd_pattern is not None
    continuous = settings.channel_evolution == "continuous"
    metadata.update({
        "snr_reference": "nominal unit UE data-RE power budget before precoding, per-RX RE noise",
        "sampling": (
            "continuous CIR trajectory across all SRS periods"
            if continuous else
            "SRS-led channel trajectories with potentially correlated TBs per cycle"
        ),
        "throughput_bootstrap": {
            "unit": "SRS period",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
            "method": ("circular block bootstrap of SRS periods; percentile interval of resampled payload bits "
                       "divided by resampled elapsed time"),
            "block_length": ("max(round(n**(1/3)), SRS periods per channel coherence time 0.423 / f_D), "
                             "capped at n // 2; coherence applies to continuous built-in fading only"),
            "channel_coherence_s": _channel_coherence_s(cfg),
            "scope": ("observed measurement stage and controller trajectory of one channel seed; no warmup "
                      "resampling and no variation between seeds"),
        },
        "snr_pairing": "shared CIR, standardized SRS and PUSCH noise, and common payload prefixes per physical slot",
        "adaptation": {
            "srs_symbols": estimator.symbol_indices,
            "srs_cyclic_shifts": estimator.cyclic_shifts,
            "srs_sounded_prbs": estimator.num_sounded_prbs,
            "srs_estimator": settings.srs_estimator,
            "channel_evolution": settings.channel_evolution,
            "tx_power_mode": settings.tx_power_mode,
            "srs_power_per_active_re": estimator.power_per_active_re,
            "srs_power_per_port_active_re": estimator.power_per_port_active_re,
            "pusch_total_data_re_power": 1.0 if settings.tx_power_mode == "full_power" else None,
            "pusch_port_data_re_power_limit": (
                1 / cfg.pusch.num_antenna_ports if settings.tx_power_mode == "per_port" else None
            ),
            "ue_yaw_selection": (
                "uniform offset drawn once per continuous trajectory" if continuous and cfg.channel.ue_yaw_offsets_deg
                else "uniform offset drawn once per SRS period" if cfg.channel.ue_yaw_offsets_deg
                else "fixed"
            ),
            "policy": ("SRS selects rank and TPMI by sum mutual information across layers and ACK/NACK updates the MCS index"
                       if direct_mcs else "configured thresholds on MI-averaged post-LMMSE SINR"),
            "spatial_scoring": "12-tone PRB Gram averages for both SRS estimators, with noise debiasing for real SRS",
            "pusch_channel_estimator": cfg.channel.estimator,
            "tb_decoder": "shared PyTorch decoders for native Sionna and low-rate RV0",
        },
    })
    if cfg.channel.kind != "awgn":
        metadata["adaptation"]["cir_symbol_clock"] = (
            "Built-in CDL/TDL use NR normal-CP symbol starts (TS 38.211 5.3.1). "
            "Custom callables receive a uniform symbol rate of 14 / slot_duration_s."
        )
    if olla is not None:
        metadata["adaptation"]["target_bler"] = olla.target_bler
        metadata["adaptation"]["feedback_control"] = olla.control
        metadata["adaptation"]["calibration"] = (
            "disjoint warmup and measurement samples; OLLA updates after every TB in both stages"
        )
    if direct_mcs:
        metadata["adaptation"]["mcs_axis"] = olla.mcs_axis
        metadata["adaptation"]["mcs_indices"] = mcs_indices
    if check_stability:
        metadata["adaptation"]["stability"] = {
            "windows": 3, "warmup_window_tb": olla.window_tb,
            "measurement_window_tb": cfg.sweep.num_tb_per_snr // 3,
            "max_mcs_spread": olla.max_mcs_spread,
            "mcs_drift_gate": not continuous,
        }
        metadata["channel_fingerprints_sha256"] = {"warmup": warmup_hash, "measurement": measurement_hash}
        metadata["channel_fingerprint_definition"] = (
            "C-order complex bytes of each epoch's noiseless SRS observation for this estimator, "
            "followed by full PUSCH slot frequency responses in physical-slot order"
        )
    if tdd:
        metadata["adaptation"]["tdd_pattern"] = settings.tdd_pattern
        metadata["adaptation"]["srs_trigger"] = (
            "first S slot, then the first S slot at least srs_period_slots after the previous SRS"
        )


def simulate_adaptive(cfg, metadata, channel_model_factory, on_point, *,
                      codebooks=None, receiver_variants=None, on_progress=None, phy_graph_cache=None):
    settings = cfg.adaptation
    sweep = cfg.sweep
    if codebooks is not None and receiver_variants is not None:
        raise ValueError("simulate_adaptive accepts codebooks or receiver_variants, not both")
    if (codebooks is not None or receiver_variants is not None) and sweep.target_block_errors is not None:
        raise ValueError("Multi-variant adaptive simulations require fixed TB counts")
    if codebooks is not None:
        if cfg.pusch.precoding != "codebook":
            raise ValueError("codebooks subset evaluation requires codebook PUSCH precoding")
        if not isinstance(codebooks, Mapping) or not codebooks:
            raise ValueError("codebooks must be a non-empty mapping")
        normalized_codebooks = {}
        for name, tpmis in codebooks.items():
            if not isinstance(name, str) or not name:
                raise ValueError("codebooks subset names must be non-empty strings")
            if isinstance(tpmis, (str, bytes, bytearray)):
                raise ValueError(f"codebooks[{name!r}] must be an iterable of integer TPMIs")
            try:
                tpmi_items = tuple(tpmis)
            except TypeError as exc:
                raise ValueError(f"codebooks[{name!r}] must be an iterable of integer TPMIs") from exc
            if not tpmi_items or any(
                isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer))
                for item in tpmi_items
            ):
                raise ValueError(f"codebooks[{name!r}] must contain at least one integer TPMI")
            normalized_tpmis = tuple(int(item) for item in tpmi_items)
            if len(set(normalized_tpmis)) != len(normalized_tpmis):
                raise ValueError(f"codebooks[{name!r}] must not contain duplicate TPMIs")
            normalized_codebooks[name] = normalized_tpmis
        codebooks = normalized_codebooks
    if receiver_variants is not None:
        if not isinstance(receiver_variants, Mapping) or not receiver_variants:
            raise ValueError("receiver_variants must be a non-empty mapping")
        for name, spec in receiver_variants.items():
            if not isinstance(name, str) or not name:
                raise ValueError("receiver_variants names must be non-empty strings")
            if isinstance(spec, (str, bytes, bytearray)) or not isinstance(spec, Sequence) or len(spec) != 2:
                raise ValueError(f"receiver_variants[{name!r}] must be a (srs_estimator, dmrs_estimator) pair")
            srs_mode, dmrs_mode = spec
            if srs_mode not in ("real", "perfect") or dmrs_mode not in ("perfect", "lmmse", "ls"):
                raise ValueError(f"Invalid receiver variant {name!r}: {spec!r}")
    tdd = settings.tdd_pattern is not None
    thresholds = dict(settings.mcs_thresholds_db)
    olla = settings.olla
    direct_mcs = olla is not None and olla.control == "mcs_index"
    check_stability = direct_mcs and olla.max_mcs_spread is not None
    mcs_indices = tuple(sorted(settings.mcs_indices or thresholds)) if direct_mcs else tuple(thresholds)
    lowest_mcs, highest_mcs = min(mcs_indices), max(mcs_indices)
    options, candidates = _grant_configurations(cfg, mcs_indices)
    srs_candidates = tuple(key for key in candidates if not direct_mcs or key[2] == lowest_mcs)
    if codebooks is None:
        codebook_keys = {None: srs_candidates}
    else:
        available_tpmis = {key[1] for key in srs_candidates}
        codebook_keys = {}
        for name, tpmi in codebooks.items():
            missing = [item for item in tpmi if item not in available_tpmis]
            if missing:
                raise ValueError(
                    f"codebooks[{name!r}] contains TPMI(s) {missing!r} not in configured grant candidates"
                )
            tpmi_set = set(tpmi)
            codebook_keys[name] = tuple(key for key in srs_candidates if key[1] in tpmi_set)
    variant_configs = {
        name: replace(cfg, channel=replace(cfg.channel, estimator=dmrs_mode),
                      adaptation=replace(settings, srs_estimator=srs_mode))
        for name, (srs_mode, dmrs_mode) in (receiver_variants or {}).items()
    }
    if variant_configs:
        codebook_keys = dict.fromkeys(variant_configs, srs_candidates)
    srs_groups = {}
    dmrs_modes = {}
    for name, keys in codebook_keys.items():
        variant = variant_configs.get(name, cfg)
        srs_groups.setdefault(variant.adaptation.srs_estimator, {})[name] = keys
        dmrs_modes[name] = variant.channel.estimator
    paired_sounding = len(srs_groups) > 1
    channel_by_dmrs = {variant.channel.estimator: variant.channel for variant in variant_configs.values()}
    channel_by_dmrs[cfg.channel.estimator] = cfg.channel
    estimator = SrsEstimator(
        cfg.pusch.num_antenna_ports, cfg.carrier.n_size_grid, settings.srs_sequence_id,
        start_symbol=settings.srs_start_symbol if tdd else None,
        power_per_active_re=1.0,
    )
    warmup_epochs = list(_sounding_epochs(settings, olla.warmup_tb)) if olla else []
    measurement_start = first_sounding = 0
    if warmup_epochs:
        first_sounding = _next_sounding_slot(settings, warmup_epochs[-1][0])
        last_warmup_slot = warmup_epochs[-1][-1]
        if tdd:
            pattern = settings.tdd_pattern
            last_warmup_slot = max(
                (slot for slot in range(last_warmup_slot + 1, first_sounding)
                 if pattern[slot % len(pattern)] == "U"),
                default=last_warmup_slot,
            )
        # Preserve the initial lead-in before sounding when it fits after warmup.
        measurement_start = max(last_warmup_slot + 1, first_sounding - warmup_epochs[0][0])
    measurement_epochs = list(_sounding_epochs(settings, sweep.num_tb_per_snr, start_slot=first_sounding))
    total_slots = measurement_epochs[-1][-1] + 1
    channel = SoundingChannel(
        cfg, channel_model_factory, estimator, full_sounding_grid="perfect" in srs_groups, total_slots=total_slots,
    )
    slots_per_frame = 10 * cfg.carrier.subcarrier_spacing_khz // 15
    srs_noise = np.random.default_rng(sweep.seed)
    tb_decoder_cache = {}
    component_cache = {}

    @lru_cache(maxsize=512 * len(set(dmrs_modes.values())))
    def link(dmrs_mode, link_key, slot_number):
        carrier = replace(cfg.carrier, slot_number=slot_number)
        if len(link_key) == 2:
            rank, mcs = link_key
            grant = replace(
                cfg.pusch, num_antenna_ports=rank, rank=rank,
                precoding="non-codebook", tpmi=0, mcs_index=mcs,
            )
            folded = True
        else:
            grant = options[link_key]
            folded = False
        return PuschLink(
            replace(cfg, carrier=carrier, pusch=grant, channel=channel_by_dmrs[dmrs_mode]),
            external_channel=True, tb_decoder_cache=tb_decoder_cache, allow_low_rate=True,
            phy_graph_cache=phy_graph_cache, precoder_folded=folded, component_cache=component_cache,
        )

    first_key = next(iter(candidates))
    first_link_key = (first_key[0], first_key[2]) if _can_fold_precoder(cfg, first_key[0]) else first_key
    first_epoch = warmup_epochs[0] if warmup_epochs else measurement_epochs[0]
    reference_slot = (
        (cfg.carrier.slot_number + first_epoch[1]) % slots_per_frame
        if len(first_epoch) > 1 else cfg.carrier.slot_number
    )
    reference_link = link(next(iter(dmrs_modes.values())), first_link_key, reference_slot)
    max_tb_size = max(size for _, size in candidates.values())
    grid = reference_link.resource_grid
    noise_shape = (1, 1, cfg.num_rx_ant, grid.num_ofdm_symbols, grid.fft_size)
    noise_points = {snr_db: reference_link.noise_variance(snr_db) for snr_db in sweep.snr_db}
    controllers = None
    if olla is not None:
        controllers = {
            snr_db: {
                name: (McsIndexController(olla, cfg.pusch.mcs_index, mcs_indices)
                       if direct_mcs else OllaController(olla))
                for name in codebook_keys
            } for snr_db in noise_points
        }

    def run_stage(epochs, tb_limit, *, calibrating=False, slot_offset: int = 0, lead_in: int = 0):
        states = {
            snr_db: _SweepPoint(
                no, estimator.error_variance(float(no)),
                {name: defaultdict(lambda: [0, 0]) for name in codebook_keys},
                {name: [] for name in codebook_keys},
            ) for snr_db, no in noise_points.items()
        }
        channel_hashes = {mode: sha256() for mode in srs_groups} if check_stability else {}
        phase = "warmup" if calibrating else "measurement"
        progress_interval = max(1, tb_limit // 10)
        last_reported_done = 0
        for epoch in epochs:
            active = {snr_db: state for snr_db, state in states.items() if state.stop_reason == "max_tb"}
            if not active:
                break
            srs_slot = epoch[0] - slot_offset
            responses = channel.slots(
                tuple(slot - epoch[0] for slot in epoch), start_slot=epoch[0], paired_sounding=paired_sounding,
            )
            sounding = next(responses)
            if not paired_sounding:
                sounding = {next(iter(srs_groups)): sounding}
            for mode, digest in channel_hashes.items():
                digest.update(sounding[mode].tobytes())
            srs_seed = int(srs_noise.integers(0, 2**32))
            if "real" in sounding:
                observed, srs_standard_noise = estimator.prepare_pilots(sounding["real"], np.random.default_rng(srs_seed))
            decisions = {}
            for snr_db, state in active.items():
                if not calibrating:
                    for name in codebook_keys:
                        _record_cluster_start(state.throughput_clusters[name], srs_slot, state.num_slots, lead_in)
                state.num_slots = srs_slot + 1
                state.num_srs_slots += 1
                state.last_abs_srs_slot = epoch[0]
                noise = float(state.noise_variance)
                offsets = None if controllers is None or direct_mcs else {
                    name: controller.margin_offset_db for name, controller in controllers[snr_db].items()
                }
                grants = {}
                for mode, group in srs_groups.items():
                    ideal = mode == "perfect"
                    estimate = sounding[mode] if ideal else estimator.estimate_from_observation(
                        observed, noise, srs_standard_noise,
                    )
                    grants.update(select_grants(
                        estimate, noise, candidates, None if direct_mcs else thresholds,
                        settings.sinr_margin_db, group,
                        srs_error_variance=None if ideal else state.srs_error_variance,
                        margin_offsets_db=offsets,
                    ))
                decisions[snr_db] = grants
                if not calibrating and (tdd or codebooks is not None):
                    for name, ((rank, tpmi, mcs), sinr_db) in grants.items():
                        state.srs_grants[name].append({
                            "slot_index": srs_slot, "rank": rank, "tpmi": tpmi,
                            "mcs_index": controllers[snr_db][name].mcs_index if direct_mcs else mcs,
                            "effective_sinr_db": sinr_db,
                        })
            for absolute_data_slot, response in zip(epoch[1:], responses):
                data_slot = absolute_data_slot - slot_offset
                if channel_hashes:
                    channel_bytes = response.detach().cpu().contiguous().numpy()
                    for digest in channel_hashes.values():
                        digest.update(channel_bytes)
                    del channel_bytes
                # DM-RS and scrambling follow the physical slot of the shared CIR timeline.
                slot_number = (cfg.carrier.slot_number + absolute_data_slot) % slots_per_frame
                payload, standard_noise = _slot_pusch_inputs(
                    sweep.seed, absolute_data_slot, max_tb_size, noise_shape, response.real.dtype, response.device,
                )
                # Pre-schedule active SNRs in this slot so we only cache shared
                # noiseless signals and transmit grids that are actually reused.
                slot_work = []
                distinct_keys = set()
                key_uses = Counter()
                for snr_db, grants in decisions.items():
                    state = states[snr_db]
                    if state.stop_reason != "max_tb":
                        continue
                    scheduled = _schedule_grants(
                        grants, None if controllers is None else controllers[snr_db],
                        candidates, thresholds, settings.sinr_margin_db, direct_mcs,
                    )
                    decodes = {name: (dmrs_modes[name], key) for name, key in scheduled.items()}
                    unique_decodes = tuple(dict.fromkeys(decodes.values()))
                    for _, key in unique_decodes:
                        distinct_keys.add(key)
                        key_uses[key] += 1
                    slot_work.append((snr_db, state, scheduled, decodes, unique_decodes))
                tx_key_uses = Counter(
                    (key[0], key[2]) if _can_fold_precoder(cfg, key[0]) else key
                    for key in distinct_keys
                )
                # Within a slot the grant fixes the transmit grid and payload prefix.
                clean_signals = {}
                tx_grids = {}
                effective_channels = {}
                for snr_db, state, scheduled, decodes, unique_decodes in slot_work:
                    errors = {}
                    for dmrs_mode, key in unique_decodes:
                        rank, tpmi, mcs = key
                        folded = _can_fold_precoder(cfg, rank)
                        pusch_link = link(dmrs_mode, (rank, mcs) if folded else key, slot_number)
                        symbols = pusch_link.resource_grid.num_ofdm_symbols
                        if folded:
                            eff_key = (rank, tpmi, symbols)
                            channel_for_link = effective_channels.get(eff_key)
                            if channel_for_link is None:
                                precoder = torch.as_tensor(candidates[key][0], dtype=response.dtype, device=response.device)
                                h_slice = response[..., :symbols, :]
                                batch, rx, rx_ant, tx, tx_ant, n_sym, n_sc = h_slice.shape
                                h_flat = (
                                    h_slice.reshape(-1, tx_ant, n_sym * n_sc) if h_slice.is_contiguous()
                                    else h_slice.contiguous().reshape(-1, tx_ant, n_sym * n_sc)
                                )
                                channel_for_link = torch.matmul(precoder.T, h_flat).reshape(
                                    batch, rx, rx_ant, tx, rank, n_sym, n_sc,
                                )
                                effective_channels[eff_key] = channel_for_link
                        else:
                            channel_for_link = response[..., :symbols, :]
                        payload_slice = payload[..., :pusch_link.tb_size_bits]
                        share_signal = key_uses[key] > 1
                        cached_signal = clean_signals.get(key) if share_signal else None
                        tx_key = (rank, mcs) if folded else key
                        tx_grid = None
                        if cached_signal is None and tx_key_uses[tx_key] > 1:
                            tx_grid = tx_grids.get(tx_key)
                            if tx_grid is None:
                                tx_grid = pusch_link.transmit_grid(payload_slice)
                                tx_grids[tx_key] = tx_grid
                        if share_signal and cached_signal is None:
                            cached_signal = pusch_link.noiseless_signal(
                                payload_slice, channel_for_link, tx_grid=tx_grid,
                            )
                            clean_signals[key] = cached_signal
                        errors[dmrs_mode, key] = pusch_link.count_block_errors(
                            1, state.noise_variance, channel_response=channel_for_link, payload=payload_slice,
                            standard_noise=standard_noise, noiseless_signal=cached_signal,
                            tx_grid=None if cached_signal is not None else tx_grid,
                        )
                    for name, key in scheduled.items():
                        failed = errors[decodes[name]]
                        if controllers is not None:
                            controller = controllers[snr_db][name]
                            before = controller.mcs_state if direct_mcs else None
                            controller.observe(
                                bool(failed), lowest_mcs=key[2] == lowest_mcs, highest_mcs=key[2] == highest_mcs,
                            )
                            if direct_mcs and (not calibrating or check_stability):
                                state.mcs_trace[name].append({
                                    "slot_index": data_slot, "mcs_index": key[2], "tb_error": bool(failed),
                                    "mcs_state_before": before, "mcs_state_after": controller.mcs_state,
                                })
                        if not calibrating:
                            totals = state.counts[name][key]
                            totals[0] += 1
                            totals[1] += failed
                            cluster = state.throughput_clusters[name][-1]
                            cluster["num_slots"] += data_slot + 1 - state.num_slots
                            if not failed:
                                cluster["delivered_payload_bits"] += candidates[key][1]
                    state.num_tb += 1
                    state.num_slots = data_slot + 1
                    state.last_abs_data_slot = absolute_data_slot
                    if sweep.target_block_errors is not None:
                        state.tb_errors += errors[decodes[None]]
                        if state.num_tb >= sweep.min_tb_per_snr and state.tb_errors >= sweep.target_block_errors:
                            state.stop_reason = "target_block_errors"
                if on_progress is not None:
                    done = min(
                        tb_limit if state.stop_reason != "max_tb" else state.num_tb
                        for state in states.values()
                    )
                    if done > last_reported_done and (done == tb_limit or done % progress_interval == 0):
                        last_reported_done = done
                        on_progress(phase, done, tb_limit)
        if not calibrating and tdd:
            pattern = settings.tdd_pattern
            for state in states.values():
                if state.last_abs_srs_slot is None or state.last_abs_data_slot is None:
                    continue
                next_srs = _next_sounding_slot(settings, state.last_abs_srs_slot)
                # Close the final TDD period only when all U slots of that epoch were transmitted.
                if any(pattern[slot % len(pattern)] == "U"
                       for slot in range(state.last_abs_data_slot + 1, next_srs)):
                    continue
                period_end = max(state.last_abs_data_slot + 1, next_srs - lead_in)
                trailing = period_end - (slot_offset + state.num_slots)
                if trailing > 0:
                    state.num_slots += trailing
                    for name in codebook_keys:
                        state.throughput_clusters[name][-1]["num_slots"] += trailing
        return states, {mode: digest.hexdigest() for mode, digest in channel_hashes.items()}

    check_drift = settings.channel_evolution != "continuous"
    measurement_lead_in = (measurement_epochs[0][0] - measurement_start) if (tdd and measurement_epochs) else 0
    warmup_hash = {}
    if controllers is not None:
        warmup, warmup_hash = run_stage(warmup_epochs, olla.warmup_tb, calibrating=True)
        calibration = {
            snr_db: {name: controller.summary() for name, controller in group.items()}
            for snr_db, group in controllers.items()
        }
        if check_stability:
            for snr_db, group in calibration.items():
                for name, summary in group.items():
                    group[name] = _check_calibration(
                        summary, warmup[snr_db].mcs_trace[name], olla, lowest_mcs, highest_mcs,
                        check_drift=check_drift,
                    )
    states, measurement_hash = run_stage(
        measurement_epochs, sweep.num_tb_per_snr, slot_offset=measurement_start, lead_in=measurement_lead_in,
    )

    points = {name: [] for name in codebook_keys}
    coherence_s = _channel_coherence_s(cfg)
    for snr_db, state in states.items():
        for name in codebook_keys:
            point = _summarize_point(
                cfg, candidates, snr_db, state.num_slots, state.num_srs_slots,
                state.counts[name], state.srs_grants[name], state.stop_reason,
            )
            add_throughput_statistics(point, state.throughput_clusters[name], coherence_s=coherence_s)
            if controllers is not None:
                measured = (
                    _stability(state.mcs_trace[name], state.num_tb // 3, olla, check_drift=check_drift)
                    if check_stability else None
                )
                if measured is not None:
                    point["measurement_stability"] = measured
                _add_target_result(point, calibration[snr_db][name], olla, highest_mcs, measured)
                controller = controllers[snr_db][name]
                if direct_mcs:
                    point["measurement_mcs_state"] = controller.mcs_state
                    point["mcs_trace"] = state.mcs_trace[name]
                else:
                    point["measurement_margin_offset_db"] = controller.margin_offset_db
            points[name].append(point)
            if on_point is not None:
                on_point(deepcopy(point)) if name is None else on_point(name, deepcopy(point))

    def run_metadata(variant, mode):
        output = metadata.copy()
        _build_adaptive_metadata(
            variant, output, estimator, direct_mcs=direct_mcs, check_stability=check_stability,
            mcs_indices=mcs_indices, warmup_hash=warmup_hash.get(mode), measurement_hash=measurement_hash.get(mode),
        )
        output["adaptation"]["measurement_start_slot"] = measurement_start
        return output

    if variant_configs:
        return {
            name: {"config": variant.to_dict(), "metadata": run_metadata(variant, variant.adaptation.srs_estimator),
                   "points": points[name]}
            for name, variant in variant_configs.items()
        }
    metadata = run_metadata(cfg, settings.srs_estimator)
    if codebooks is None:
        return {"config": cfg.to_dict(), "metadata": metadata, "points": points[None]}

    runs = {}
    for name, tpmi in codebooks.items():
        matched_pairs = tuple(dict.fromkeys((key[0], key[1]) for key in codebook_keys[name]))
        matched_ranks = {rank for rank, _ in matched_pairs}
        variant_settings = replace(settings, rank_tpmi_candidates=matched_pairs)
        run_meta = {
            **metadata,
            "codebook_tpmi": list(tpmi),
            "pairing": ("shared channel, SRS, standardized PUSCH noise and payload prefixes "
                        "with one decode per distinct grant"),
        }
        if len(matched_ranks) == 1:
            run_meta["fixed_rank"] = next(iter(matched_ranks))
        runs[name] = {
            "config": replace(cfg, adaptation=variant_settings).to_dict(),
            "metadata": run_meta,
            "points": points[name],
        }
    return runs
