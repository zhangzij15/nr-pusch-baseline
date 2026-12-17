"""Frequency-domain NR SRS resources and least-squares channel estimation."""

from __future__ import annotations

from math import isfinite, isqrt, sqrt
from sys import float_info

import numpy as np

from .config import SRS_BANDWIDTHS_PRB


# 3GPP TS 38.211 Table 5.2.2.2-4, one row per sequence group u.
_SHORT_PHASE = np.array([
    [-1, -3, 3, -1, 3, 1, 3, -1, 1, -3, -1, -3, -1, 1, 3, -3, -1, -3, 3, 3, 3, -3, -3, -3],
    [-1, -3, 3, 1, 1, -3, 1, -3, -3, 1, -3, -1, -1, 3, -3, 3, 3, 3, -3, 1, 3, 3, -3, -3],
    [-1, -3, -3, 1, -1, -1, -3, 1, 3, -1, -3, -1, -1, -3, 1, 1, 3, 1, -3, -1, -1, 3, -3, -3],
    [1, -3, 3, -1, -3, -1, 3, 3, 1, -1, 1, 1, 3, -3, -1, -3, -3, -3, -1, 3, -3, -1, -3, -3],
    [-1, 3, -3, -3, -1, 3, -1, -1, 1, 3, 1, 3, -1, -1, -3, 1, 3, 1, -1, -3, 1, -1, -3, -3],
    [-3, -1, 1, -3, -3, 1, 1, -3, 3, -1, -1, -3, 1, 3, 1, -1, -3, -1, -3, 1, -3, -3, -3, -3],
    [-3, 3, 1, 3, -1, 1, -3, 1, -3, 1, -1, -3, -1, -3, -3, -3, -3, -1, -1, -1, 1, 1, -3, -3],
    [-3, 1, 3, -1, 1, -1, 3, -3, 3, -1, -3, -1, -3, 3, -1, -1, -1, -3, -1, -1, -3, 3, 3, -3],
    [-3, 1, -3, 3, -1, -1, -1, -3, 3, 1, -1, -3, -1, 1, 3, -1, 1, -1, 1, -3, -3, -3, -3, -3],
    [1, 1, -1, -3, -1, 1, 1, -3, 1, -1, 1, -3, 3, -3, -3, 3, -1, -3, 1, 3, -3, 1, -3, -3],
    [-3, -3, -3, -1, 3, -3, 3, 1, 3, 1, -3, -1, -1, -3, 1, 1, 3, 1, -1, -3, 3, 1, 3, -3],
    [-3, 3, -1, 3, 1, -1, -1, -1, 3, 3, 1, 1, 1, 3, 3, 1, -3, -3, -1, 1, -3, 1, 3, -3],
    [3, -3, 3, -1, -3, 1, 3, 1, -1, -1, -3, -1, 3, -3, 3, -1, -1, 3, 3, -3, -3, 3, -3, -3],
    [-3, 3, -1, 3, -1, 3, 3, 1, 1, -3, 1, 3, -3, 3, -3, -3, -1, 1, 3, -3, -1, -1, -3, -3],
    [-3, 1, -3, -1, -1, 3, 1, 3, -3, 1, -1, 3, 3, -1, -3, 3, -3, -1, -1, -3, -3, -3, 3, -3],
    [-3, -1, -1, -3, 1, -3, -3, -1, -1, 3, -1, 1, -1, 3, 1, -3, -1, 3, 1, 1, -1, -1, -3, -3],
    [-3, -3, 1, -1, 3, 3, -3, -1, 1, -1, -1, 1, 1, -1, -1, 3, -3, 1, -3, 1, -1, -1, -1, -3],
    [3, -1, 3, -1, 1, -3, 1, 1, -3, -3, 3, -3, -1, -1, -1, -1, -1, -3, -3, -1, 1, 1, -3, -3],
    [-3, 1, -3, 1, -3, -3, 1, -3, 1, -3, -3, -3, -3, -3, 1, -3, -3, 1, 1, -3, 1, 1, -3, -3],
    [-3, -3, 3, 3, 1, -1, -1, -1, 1, -3, -1, 1, -1, 3, -3, -1, -3, -1, -1, 1, -3, 3, -1, -3],
    [-3, -3, -1, -1, -1, -3, 1, -1, -3, -1, 3, -3, 1, -3, 3, -3, 3, 3, 1, -1, -1, 1, -3, -3],
    [3, -1, 1, -1, 3, -3, 1, 1, 3, -1, -3, 3, 1, -3, 3, -1, -1, -1, -1, 1, -3, -3, -3, -3],
    [-3, 1, -3, 3, -3, 1, -3, 3, 1, -1, -3, -1, -3, -3, -3, -3, 1, 3, -1, 1, 3, 3, 3, -3],
    [-3, -1, 1, -3, -1, -1, 1, 1, 1, 3, 3, -1, 1, -1, 1, -1, -1, -3, -3, -3, 3, 1, -1, -3],
    [-3, 3, -1, -3, -1, -1, -1, 3, -1, -1, 3, -3, -1, 3, -3, 3, -3, -1, 3, 1, 1, -1, -3, -3],
    [-3, 1, -1, -3, -3, -1, 1, -3, -1, -3, 1, 1, -1, 1, 1, 3, 3, 3, -1, 1, -1, 1, -1, -3],
    [-1, 3, -1, -1, 3, 3, -1, -1, -1, 3, -1, -3, 1, 3, 1, 1, -3, -3, -3, -1, -3, -1, -3, -3],
    [3, -3, -3, -1, 3, 3, -3, -1, 3, 1, 1, 1, 3, -1, 3, -3, -1, 3, -1, 3, 1, -1, -3, -3],
    [-3, 1, -3, 1, -3, 1, 1, 3, 1, -3, -3, -1, 1, 3, -1, -3, 3, 1, -1, -3, -3, -3, -3, -3],
    [3, -3, -1, 1, 3, -1, -1, -3, -1, 3, -1, -3, -1, -3, 3, -1, 3, 1, 1, -3, 3, -3, -3, -3],
], dtype=np.int8)


def _sequence(length: int, group: int) -> np.ndarray:
    if length == 24:
        return np.exp((1j * np.pi / 4) * _SHORT_PHASE[group])

    # TS 38.211 §5.2.2.1, with v=0 for SRS without group or sequence hopping.
    prime = next(
        n for n in range(length - 1, 1, -1)
        if all(n % divisor for divisor in range(2, isqrt(n) + 1))
    )
    root = (2 * prime * (group + 1) + 31) // 62
    index = np.arange(length) % prime
    return np.exp((-1j * np.pi * root / prime) * index * (index + 1))


def _checked_noise_variance(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("SRS noise_variance must be a finite nonnegative real number")
    variance = float(value)
    if not isfinite(variance) or variance < 0:
        raise ValueError("SRS noise_variance must be finite and nonnegative")
    return variance


class _PromotedSrsObservation(np.ndarray):
    """Complex128 SRS observation remembering single-precision output contract."""

    _srs_out_dtype: np.dtype | None = None

    def __array_finalize__(self, obj) -> None:
        if obj is None:
            return
        self._srs_out_dtype = getattr(obj, "_srs_out_dtype", None)


def _to_complex_dtype(array: np.ndarray, dtype: np.dtype) -> np.ndarray:
    base = np.asarray(array)
    if type(base) is not np.ndarray:
        base = base.view(np.ndarray)
    target = np.dtype(dtype)
    if base.dtype == target:
        return base
    if target == np.dtype(np.complex64):
        c128 = np.ascontiguousarray(base, dtype=np.complex128)
        if c128.size > 0:
            f64 = c128.view(np.float64)
            lo, hi = float(f64.min()), float(f64.max())
            f32_max = float(np.finfo(np.float32).max)
            if isfinite(lo) and isfinite(hi) and max(abs(lo), abs(hi)) > f32_max:
                c128 = np.clip(f64, -f32_max, f32_max).view(np.complex128).reshape(base.shape)
        return c128.astype(np.complex64)
    return base.astype(target, copy=False)


class SrsEstimator:
    """Sound all physical TX ports with a single multi-port NR SRS resource.

    Per 3GPP TS 38.211 §6.4.1.4 and TS 38.214 §6.1.1.1, a single resource with
    N_ap = num_tx_ports ports (1000..1000+N_ap-1) occupies N_symb = N_ap
    consecutive repeated OFDM symbols with comb 2, comb offset 0, B_SRS=0, and
    no hopping. Ports share the comb subcarriers via orthogonal cyclic shifts
    n_SRS^cs,i = (8 * i / N_ap) mod 8 (0; 0/4; or 0/2/4/6) and split the
    configured total active-RE power equally (1 / N_ap per port).
    """

    def __init__(self, num_tx_ports: int, num_prbs: int, sequence_id: int, *,
                 start_symbol: int | None = None, power_per_active_re: float = 1.0):
        if type(num_tx_ports) is not int or num_tx_ports not in (1, 2, 4):
            raise ValueError("SRS supports 1, 2, or 4 TX ports")
        if type(num_prbs) is not int or not 4 <= num_prbs <= 275:
            raise ValueError("SRS requires a grid of 4 to 275 PRBs")
        if type(sequence_id) is not int or not 0 <= sequence_id <= 1023:
            raise ValueError("SRS sequence_id must be an integer in [0, 1023]")
        if (
            isinstance(power_per_active_re, (bool, np.bool_))
            or not isinstance(power_per_active_re, (int, float, np.integer, np.floating))
            or not isfinite(power_per_active_re)
            or power_per_active_re <= 0
        ):
            raise ValueError("SRS power_per_active_re must be finite and positive")
        num_symbols = num_tx_ports
        last_start = 14 - num_symbols
        if start_symbol is None:
            start_symbol = last_start
        elif type(start_symbol) is not int or not 0 <= start_symbol <= last_start:
            raise ValueError(f"SRS start_symbol must be an integer in [0, {last_start}]")

        self._num_subcarriers = 12 * num_prbs
        self._num_tx_ports = num_tx_ports
        self._num_symbols = num_symbols
        self.power_per_active_re = float(power_per_active_re)
        self.power_per_port_active_re = self.power_per_active_re / num_tx_ports
        self.num_sounded_prbs = max(width for width in SRS_BANDWIDTHS_PRB if width <= num_prbs)
        self.symbol_indices = tuple(range(start_symbol, start_symbol + num_symbols))
        self.cyclic_shifts = tuple(8 * port // num_tx_ports for port in range(num_tx_ports))
        self.subcarrier_indices = np.arange(0, 12 * self.num_sounded_prbs, 2)
        self.reference_sequence = _sequence(self.subcarrier_indices.size, sequence_id % 30)
        pilot_index = np.arange(self.subcarrier_indices.size)
        shifts = np.asarray(self.cyclic_shifts)[:, None]
        self.port_sequences = self.reference_sequence[None, :] * np.exp(
            (1j * 2 * np.pi / 8) * shifts * pilot_index[None, :]
        )
        self.subcarrier_indices.setflags(write=False)
        self.reference_sequence.setflags(write=False)
        self.port_sequences.setflags(write=False)

        # Orthogonal block OCC demodulator over N_ap consecutive comb pilots.
        # Since sounded PRBs are a multiple of 4, pilot count 6*N_PRB is divisible by 1, 2, 4.
        block_offset = np.arange(num_tx_ports)[:, None]
        self._cdm_demod = np.exp(
            (-1j * 2 * np.pi / 8) * block_offset * np.asarray(self.cyclic_shifts)[None, :]
        ) / num_tx_ports
        num_blocks = self.subcarrier_indices.size // num_tx_ports
        block_centers = np.arange(num_blocks) * (2 * num_tx_ports) + (num_tx_ports - 1)
        subcarriers = np.arange(self._num_subcarriers)
        left = np.clip(np.searchsorted(block_centers, subcarriers, side="right") - 1, 0, num_blocks - 2)
        self._interp_left = left
        self._interp_right = left + 1
        span = float(2 * num_tx_ports)
        self._interp_weight = np.clip((subcarriers - block_centers[left]) / span, 0.0, 1.0)
        self._interp_variance_scale = (1.0 - self._interp_weight) ** 2 + self._interp_weight ** 2
        self._pilot_positions = np.arange(self.subcarrier_indices.size, dtype=np.float64)
        self._subcarrier_positions = subcarriers.astype(np.float64)
        port_amplitude = sqrt(self.power_per_port_active_re)
        if port_amplitude == 0.0 or not isfinite(1.0 / port_amplitude):
            raise ValueError("SRS power_per_active_re is outside representable range")
        tx_seq_128 = (port_amplitude * self.port_sequences).astype(np.complex128)
        despread_128 = (self.reference_sequence.conj() / port_amplitude).astype(np.complex128)
        cdm_128 = self._cdm_demod.astype(np.complex128)
        w128 = self._interp_weight.astype(np.float64)
        self._typed_buffers = {
            np.dtype(np.complex128): (
                tx_seq_128,
                despread_128,
                cdm_128,
                w128,
                1.0 - w128,
            ),
        }
        f32 = np.finfo(np.float32)
        f32_tiny, f32_max = float(f32.tiny), float(f32.max)
        if f32_tiny < port_amplitude < f32_max and f32_tiny < (1.0 / port_amplitude) < f32_max:
            w64 = self._interp_weight.astype(np.float32)
            self._typed_buffers[np.dtype(np.complex64)] = (
                tx_seq_128.astype(np.complex64),
                despread_128.astype(np.complex64),
                cdm_128.astype(np.complex64),
                w64,
                (1.0 - w64).astype(np.float32),
            )

    def error_variance(self, noise_variance: float) -> np.ndarray:
        """Return per-subcarrier variance from AWGN on the SRS observations."""
        noise_variance = _checked_noise_variance(noise_variance)
        # Across N_symb symbols and N_ap pilots per OCC block, each port collects
        # N_symb * N_ap * (power_per_active_re / N_ap) = N_symb * power_per_active_re.
        block_variance = noise_variance / (self._num_symbols * self.power_per_active_re)
        return block_variance * self._interp_variance_scale

    def sample_pilots(self, channel) -> np.ndarray:
        """Extract [RX,TX,symbol,pilot] from an [RX,TX,14,subcarrier] channel."""
        channel = np.asarray(channel)
        if channel.dtype.kind not in ("f", "c", "i", "u"):
            raise ValueError("SRS channel must have a numeric dtype")
        if (channel.ndim != 4 or channel.shape[0] < 1
                or channel.shape[1:] != (self._num_tx_ports, 14, self._num_subcarriers)):
            raise ValueError("SRS channel must have shape [RX,TX,14,subcarrier]")
        pilot_channel = channel[:, :, self.symbol_indices, :]
        return pilot_channel[..., self.subcarrier_indices]

    def estimate(self, channel, noise_variance: float, rng: np.random.Generator) -> np.ndarray:
        """Return [subcarrier,RX,TX] from an [RX,TX,14,subcarrier] channel."""
        return self.estimate_from_pilots(self.sample_pilots(channel), noise_variance, rng)

    def _needs_c128_superposition(self, pilot_channel: np.ndarray, out_dtype: np.dtype) -> bool:
        if out_dtype != np.dtype(np.complex64):
            return False
        if out_dtype not in self._typed_buffers:
            return True
        if pilot_channel.size == 0:
            return False
        c64 = np.ascontiguousarray(pilot_channel, dtype=np.complex64)
        rv = c64.view(np.float32)
        lo, hi = float(rv.min()), float(rv.max())
        if not (isfinite(lo) and isfinite(hi)):
            return False
        peak = max(abs(lo), abs(hi))
        if peak == 0.0:
            return False
        f32 = np.finfo(np.float32)
        port_amp = sqrt(self.power_per_port_active_re)
        return (
            peak * port_amp * self._num_tx_ports > float(f32.max) * 0.25
            or peak * port_amp < float(f32.tiny) * 16.0
        )

    def _validated_pilot_channel(self, pilot_channel) -> np.ndarray:
        pilot_arr = np.asarray(pilot_channel)
        if pilot_arr.dtype.kind not in ("f", "c", "i", "u"):
            raise ValueError("SRS pilot channel must have a numeric dtype")
        expected_tail = (self._num_tx_ports, self._num_symbols, self.subcarrier_indices.size)
        if pilot_arr.ndim != 4 or pilot_arr.shape[0] < 1 or pilot_arr.shape[1:] != expected_tail:
            raise ValueError("SRS pilot channel must have shape [RX,TX,symbol,pilot]")
        return pilot_arr

    def estimate_from_pilots(
        self, pilot_channel, noise_variance: float, rng: np.random.Generator
    ) -> np.ndarray:
        """Estimate [subcarrier,RX,TX] from the true channel on active pilot REs."""
        noise_variance = _checked_noise_variance(noise_variance)
        pilot_arr = self._validated_pilot_channel(pilot_channel)
        out_dtype = np.result_type(pilot_arr.dtype, np.complex64)
        if out_dtype == np.dtype(np.complex64) and noise_variance > float(np.finfo(np.float32).max):
            raise ValueError("SRS noise_variance is outside the numeric range for single-precision channels")
        if noise_variance == 0:
            return self.estimate_from_observation(self._pilot_observation(pilot_arr), noise_variance)
        observed, standard_noise = self.prepare_pilots(pilot_arr, rng)
        return self.estimate_from_observation(observed, noise_variance, standard_noise)

    def _pilot_observation(self, pilot_channel, *, work_dtype=None) -> np.ndarray:
        pilot_channel = self._validated_pilot_channel(pilot_channel)
        dtype = np.result_type(pilot_channel.dtype, np.complex64) if work_dtype is None else np.dtype(work_dtype)
        if self._needs_c128_superposition(pilot_channel, dtype):
            tx_sequences = self._typed_buffers[np.dtype(np.complex128)][0]
            pc128 = pilot_channel.astype(np.complex128, copy=False)
            out128 = pc128[:, 0] * tx_sequences[0]
            for port in range(1, self._num_tx_ports):
                out128 = out128 + pc128[:, port] * tx_sequences[port]
            if work_dtype is None and dtype == np.dtype(np.complex64):
                promoted = np.ascontiguousarray(out128, dtype=np.complex128).view(_PromotedSrsObservation)
                promoted._srs_out_dtype = dtype
                return promoted
            return _to_complex_dtype(out128, dtype)
        buffers = self._typed_buffers.get(dtype)
        if buffers is not None:
            tx_sequences = buffers[0]
        else:
            tx_sequences = (sqrt(self.power_per_port_active_re) * self.port_sequences).astype(dtype, copy=False)
        # All TX ports transmit simultaneously on every SRS symbol via cyclic-shift CDM.
        out = pilot_channel[:, 0] * tx_sequences[0]
        for port in range(1, self._num_tx_ports):
            out = out + pilot_channel[:, port] * tx_sequences[port]
        return out.astype(dtype, copy=False)

    def prepare_pilots(self, pilot_channel, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Prepare one noiseless observation and Gaussian draw for all SNRs in an epoch."""
        observed = self._pilot_observation(pilot_channel)
        promoted_out = getattr(observed, "_srs_out_dtype", None)
        draw_dtype = np.dtype(promoted_out).newbyteorder("=").char
        real_dtype = np.float32 if draw_dtype == "F" else observed.real.dtype
        noise_real = rng.standard_normal(observed.shape, dtype=real_dtype)
        noise_imag = rng.standard_normal(observed.shape, dtype=real_dtype)
        std_noise = noise_real + 1j * noise_imag
        if std_noise.dtype != observed.dtype:
            std_noise = std_noise.astype(observed.dtype)
        return observed, std_noise

    def estimate_from_observation(
        self, observed: np.ndarray, noise_variance: float, standard_noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """Scale the prepared noise and estimate [subcarrier,RX,TX].

        The block CDM despreader assumes a flat channel across 2 * N_ap
        subcarriers. A common propagation delay rotates the channel across
        that span and leaks power between cyclic shifts. When the pooled
        adjacent-block correlation exceeds the AWGN null floor, remove the
        mean phase slope over the sounded band first, despread and
        interpolate the residual, then restore the slope.
        """
        noise_variance = _checked_noise_variance(noise_variance)
        promoted_out_dtype = getattr(observed, "_srs_out_dtype", None)
        observed = np.asarray(observed)
        if type(observed) is not np.ndarray:
            observed = observed.view(np.ndarray)
        expected_tail = (self._num_symbols, self.subcarrier_indices.size)
        if observed.ndim != 3 or observed.shape[0] < 1 or observed.shape[1:] != expected_tail:
            raise ValueError("SRS observation must have shape [RX,symbol,pilot]")
        if not np.issubdtype(observed.dtype, np.complexfloating):
            raise ValueError("SRS observation must have a complex dtype")
        dtype = observed.dtype
        out_dtype = dtype if promoted_out_dtype is None else np.dtype(promoted_out_dtype)
        if out_dtype == np.dtype(np.complex64) and noise_variance > float(np.finfo(np.float32).max):
            raise ValueError("SRS noise_variance is outside the numeric range for single-precision observations")
        if noise_variance > 0:
            if standard_noise is None:
                raise ValueError("Standardized SRS noise is required for positive noise variance")
            standard_noise = np.asarray(standard_noise)
            if standard_noise.shape != observed.shape:
                raise ValueError("Standardized SRS noise must match the observation shape")
            if not np.issubdtype(standard_noise.dtype, np.complexfloating):
                raise ValueError("Standardized SRS noise must have a complex dtype")
        if dtype == np.dtype(np.complex64):
            obs_view = np.ascontiguousarray(observed).view(np.float32)
            lo_o, hi_o = float(obs_view.min()), float(obs_view.max())
            obs_peak = max(abs(lo_o), abs(hi_o))
            port_amp = sqrt(self.power_per_port_active_re)
            noise_amp = 0.0
            if noise_variance > 0:
                sn_view = np.ascontiguousarray(standard_noise, dtype=np.complex128).view(np.float64)
                sn_peak = max(abs(float(sn_view.min())), abs(float(sn_view.max())))
                noise_amp = sn_peak * sqrt(noise_variance * 0.5)
            despread_peak = (obs_peak + noise_amp) / port_amp if isfinite(obs_peak) and isfinite(noise_amp) else 0.0
            despread_low = obs_peak / port_amp if isfinite(obs_peak) else 0.0
            if (
                dtype not in self._typed_buffers
                or (isfinite(obs_peak) and (obs_peak > 1e18 or (0.0 < obs_peak < 1e-18)))
                or not isfinite(despread_peak)
                or despread_peak > 1e18
                or (0.0 < despread_low < 1e-18)
                or noise_variance > 1e35
                or noise_variance / self.power_per_port_active_re > 1e35
            ):
                sn128 = None if standard_noise is None else standard_noise.astype(np.complex128, copy=False)
                est128 = self.estimate_from_observation(
                    observed.astype(np.complex128), noise_variance, sn128,
                )
                return _to_complex_dtype(est128, out_dtype)
        buffers = self._typed_buffers.get(dtype)
        if buffers is not None:
            _, despread_seq, cdm_demod, weight, one_minus_weight = buffers
        else:
            port_amplitude = sqrt(self.power_per_port_active_re)
            despread_seq = (self.reference_sequence.conj() / port_amplitude).astype(dtype, copy=False)
            cdm_demod = self._cdm_demod.astype(dtype, copy=False)
            weight = self._interp_weight.astype(observed.real.dtype)
            one_minus_weight = (1.0 - weight).astype(observed.real.dtype)
        # Average over repeated SRS symbols before scaling noise (linear operator).
        mean_obs = observed.mean(axis=1)
        if noise_variance > 0:
            if standard_noise.dtype != dtype:
                standard_noise = standard_noise.astype(dtype, copy=False)
            scale = observed.real.dtype.type(sqrt(noise_variance / 2))
            mean_obs = mean_obs + scale * standard_noise.mean(axis=1)
        despread = mean_obs * despread_seq
        coarse = self._block_ls(despread, cdm_demod)
        slope = self._delay_slope(coarse, noise_variance)
        if slope == 0.0:
            ls = np.ascontiguousarray(coarse)
            result = (
                one_minus_weight[:, None, None] * ls[self._interp_left]
                + weight[:, None, None] * ls[self._interp_right]
            )
            return _to_complex_dtype(result, out_dtype)
        ls = np.ascontiguousarray(
            self._block_ls(despread * np.exp((-1j * slope) * self._pilot_positions).astype(dtype), cdm_demod)
        )
        # Pilot k occupies subcarrier 2k, so the slope per subcarrier is half as large.
        # Fold phase restoration into the 1D interpolation weights to avoid a full-grid pass.
        restore = np.exp((0.5j * slope) * self._subcarrier_positions).astype(dtype)
        w_left = (one_minus_weight * restore)[:, None, None]
        w_right = (weight * restore)[:, None, None]
        return _to_complex_dtype(w_left * ls[self._interp_left] + w_right * ls[self._interp_right], out_dtype)

    def _delay_slope(self, coarse: np.ndarray, noise_variance: float = 0.0) -> float:
        """Estimate the common per-pilot delay phase slope from adjacent OCC blocks."""
        noise_variance = _checked_noise_variance(noise_variance)
        # Pool adjacent-block correlations over RX antennas and ports. Every
        # block spans N_ap pilots, so the angle divided by N_ap is the slope per pilot.
        lo_r, hi_r = float(coarse.real.min()), float(coarse.real.max())
        lo_i, hi_i = float(coarse.imag.min()), float(coarse.imag.max())
        max_abs = max(abs(lo_r), abs(hi_r), abs(lo_i), abs(hi_i))
        if max_abs == 0.0 or not isfinite(max_abs):
            return 0.0

        safe_lo, safe_hi = (1e-18, 1e18) if coarse.dtype == np.complex64 else (1e-140, 1e140)
        denom = self._num_symbols * self.power_per_active_re
        factor = sqrt((coarse.shape[0] - 1) * coarse.shape[1] * coarse.shape[2])
        if safe_lo <= max_abs <= safe_hi and (
            noise_variance == 0.0 or noise_variance <= float_info.max / (4.0 * factor / min(denom, 1.0))
        ):
            correlation = np.sum(coarse[1:] * coarse[:-1].conj(), dtype=np.complex128)
            if noise_variance > 0.0:
                block_noise_var = noise_variance / denom
                sigma_corr = factor * block_noise_var
                if abs(correlation) < 4.0 * sigma_corr:
                    return 0.0
        else:
            # Rescale in complex128 to avoid complex64/complex128 product overflow or underflow.
            c128 = np.ascontiguousarray(coarse, dtype=np.complex128)
            scaled = (c128.view(np.float64) / max_abs).view(np.complex128)
            correlation = np.sum(scaled[1:] * scaled[:-1].conj(), dtype=np.complex128)
            if noise_variance > 0.0:
                scaled_nv = ((noise_variance / max_abs) / max_abs) / denom
                if not isfinite(scaled_nv) or scaled_nv > float_info.max / (4.0 * factor):
                    return 0.0
                if abs(correlation) < 4.0 * factor * scaled_nv:
                    return 0.0

        if correlation == 0 or not (isfinite(correlation.real) and isfinite(correlation.imag)):
            return 0.0
        # Unwrap into (-1.5*pi, +0.5*pi] so causal delays up to 133% of NR normal CP
        # never wrap to positive angles and cyclically permute TX ports.
        angle = float(np.angle(correlation))
        if angle > 0.5 * np.pi:
            angle -= 2.0 * np.pi
        return angle / self._num_tx_ports

    def _block_ls(self, despread: np.ndarray, cdm_demod: np.ndarray | None = None) -> np.ndarray:
        """Separate cyclic shifts in each N_ap-pilot block, returning [block, RX, TX]."""
        blocks = despread.reshape(despread.shape[0], -1, self._num_tx_ports)
        if cdm_demod is None:
            cdm_demod = self._cdm_demod.astype(despread.dtype, copy=False)
        return np.moveaxis(blocks @ cdm_demod, 1, 0)
