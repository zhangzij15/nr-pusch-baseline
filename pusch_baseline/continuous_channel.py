"""Continuous cross-period CIR samplers matching Sionna CDL and TDL physics."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from sionna.phy import PI, config as sionna_config
from sionna.phy.channel.tr38901 import CDL, TDL

from .link import _OrientationSampledCdl


def _normal_cp_symbol_starts(symbol_indices, spacing_khz):
    """NR symbol starts in seconds, including the longer CP every half subframe."""
    indices = np.asarray(symbol_indices, dtype=np.int64)
    slots_per_subframe = spacing_khz // 15
    symbols_per_half_ms = 7 * slots_per_subframe
    half_ms, symbol = np.divmod(indices, symbols_per_half_ms)
    # TS 38.211 5.3.1, expressed in units of 1 / 30.72 MHz.
    ticks = symbol * (2048 + 144) / slots_per_subframe + (symbol != 0) * 16
    return half_ms * 0.0005 + ticks / 30_720_000


def _precision_dtypes(precision: str | None) -> tuple[torch.dtype | None, torch.dtype | None]:
    if precision is None:
        return None, None
    if precision == "double":
        return torch.complex128, torch.float64
    if precision == "single":
        return torch.complex64, torch.float32
    raise ValueError(f"Unsupported CIR precision: {precision!r}")


def _normalize_device(device) -> str | None:
    return None if device is None else str(device)


class ContinuousCir:
    """Evolve a single CIR realization continuously over arbitrary symbol indices.

    For built-in Sionna CDL and TDL models, drop-level random parameters
    (velocity, ray coupling, initial phases, LoS phase) are drawn once from a
    dedicated Sionna RNG stream, then evaluated analytically at any physical
    OFDM symbol indices without allocating the full timeline in memory.
    """

    def __init__(self, model, seed: int, *, total_symbols: int | None = None,
                 precision: str | None = None):
        self._raw_model = model
        self._device = _normalize_device(getattr(model, "device", None))
        self._complex_dtype, self._real_dtype = _precision_dtypes(precision)
        channel_seed = seed ^ 0x9E3779B9
        self._initial_state = torch.Generator(
            device=self._torch_rng().device,
        ).manual_seed(channel_seed).get_state()
        self._total_symbols = total_symbols
        self.rewind()

    def _torch_rng(self) -> torch.Generator:
        return sionna_config.torch_rng(self._device)

    def rewind(self) -> None:
        self._next_state = self._initial_state
        if isinstance(self._raw_model, _OrientationSampledCdl):
            self._raw_model.rewind()
        self.next_drop()

    @contextmanager
    def _fading_stream(self):
        rng = self._torch_rng()
        caller_state = rng.get_state()
        rng.set_state(self._next_state)
        try:
            yield
            self._next_state = rng.get_state()
        finally:
            rng.set_state(caller_state)

    def next_drop(self) -> None:
        """Draw the next independent period from the isolated fading stream."""
        self._cached_custom = None
        with self._fading_stream():
            model = self._raw_model
            if isinstance(model, _OrientationSampledCdl):
                model = model._models[model._rng.integers(len(model._models))]
            self._model = model
            if isinstance(model, CDL):
                self._kind = "cdl"
                self._state = self._init_cdl(model)
            elif isinstance(model, TDL):
                self._kind = "tdl"
                self._state = self._init_tdl(model)
            else:
                self._kind = "custom"

    @staticmethod
    def _init_cdl(cdl: CDL, batch_size: int = 1):
        # Use the same draw order and geometry as CDL.__call__, and freeze the
        # random terms before step 11 so it can be evaluated at arbitrary times.
        velocity = cdl._get_velocity(batch_size)
        topology = cdl._create_topology(batch_size, velocity)
        rays = cdl._create_rays(batch_size)
        k_factor = cdl._get_k_factor(batch_size)
        phases = cdl._cir_gen._step_10(rays.aoa.shape)
        return phases, topology, k_factor, rays

    @staticmethod
    def _sample_cdl_state(cdl: CDL, state, times):
        h, delays = cdl._cir_gen._step_11(*state, times, None)
        return h.permute(0, 2, 4, 1, 5, 3, 6).detach(), delays.permute(0, 2, 1, 3).detach()

    @staticmethod
    def _init_tdl(tdl: TDL, batch_size: int = 1):
        # TDL.__call__ draws one maximum Doppler per link, an angle per
        # cluster/sinusoid, and an independent phase per antenna pair.
        rng = {"device": tdl.device, "dtype": tdl.dtype, "generator": tdl.torch_rng}
        doppler = (torch.rand((batch_size, 1, 1, 1, 1, 1, 1, 1), **rng)
                   * (tdl._max_doppler - tdl._min_doppler) + tdl._min_doppler)
        theta = (torch.rand((batch_size, 1, 1, 1, 1, tdl.num_clusters, 1, tdl._num_sinusoids), **rng)
                 * (2 * PI / tdl._num_sinusoids) - PI / tdl._num_sinusoids)
        alpha = tdl._alpha_const + theta
        phase_shape = (batch_size, 1, tdl._num_rx_ant, 1, tdl._num_tx_ant,
                       tdl.num_clusters, 1, tdl._num_sinusoids)
        phi = torch.rand(phase_shape, **rng) * 2 * PI - PI
        phi_0 = torch.rand((batch_size, 1, 1, 1, 1, 1, 1), **rng) * 2 * PI - PI if tdl.los else None
        delays = tdl.delays.reshape(1, 1, 1, -1).expand(batch_size, -1, -1, -1)
        return doppler, alpha, phi, phi_0, delays

    def sample(self, symbol_indices, sampling_frequency: float, *, sample_times=None):
        """Sample built-ins at optional physical times; custom CIRs take a uniform rate."""
        if self._kind != "custom":
            placement = {"dtype": self._model.dtype, "device": self._model.device}
            times = (torch.as_tensor(symbol_indices, **placement) / sampling_frequency
                     if sample_times is None else torch.as_tensor(sample_times, **placement))
            if self._kind == "cdl":
                return self._sample_cdl_state(self._model, self._state, times)
            return self._sample_tdl_state(self._model, self._state, times)

        indices = torch.as_tensor(symbol_indices, dtype=torch.long)
        last_symbol = int(indices.max())
        if self._cached_custom is None:
            needed = max(self._total_symbols or 0, last_symbol + 1)
            with self._fading_stream():
                gains, delays = self._model(1, needed, sampling_frequency)
                target_device = self._torch_rng().device
                self._cached_custom = (
                    torch.as_tensor(gains, device=target_device, dtype=self._complex_dtype),
                    torch.as_tensor(delays, device=target_device, dtype=self._real_dtype),
                )
        path_gains, delays = self._cached_custom
        available = path_gains.shape[-1]
        if last_symbol >= available:
            raise ValueError(
                f"Custom continuous CIR holds {available} OFDM symbols; pass total_slots to "
                "SoundingChannel (or total_symbols to ContinuousCir) to cover the whole timeline"
            )
        return path_gains.index_select(-1, indices.to(path_gains.device)), delays

    @staticmethod
    def _sample_tdl_state(tdl: TDL, state, sample_times):
        doppler, alpha, phi, phi_0, delays = state
        times = sample_times.reshape(1, 1, 1, 1, 1, 1, -1, 1)
        argument = doppler * times * alpha.cos() + phi
        h = torch.complex(argument.cos(), argument.sin()).sum(dim=-1)
        norm = torch.tensor(tdl._num_sinusoids, dtype=tdl.dtype, device=tdl.device).sqrt().reciprocal()
        h = tdl._mean_powers.sqrt().reshape(1, 1, 1, 1, 1, -1, 1) * (norm * h)

        if tdl.los:
            specular_phase = doppler.squeeze(-1) * times.squeeze(-1) * tdl._los_angle_of_arrival.cos() + phi_0
            specular = torch.complex(specular_phase.cos(), specular_phase.sin()) * tdl._los_power.sqrt()
            h = torch.cat((specular + h[..., :1, :], h[..., 1:, :]), dim=5)

        if tdl._spatial_corr_mat_sqrt is not None:
            antenna_pairs = h.permute(0, 1, 3, 5, 6, 2, 4).flatten(-2).unsqueeze(-1)
            correlated = (tdl._spatial_corr_mat_sqrt @ antenna_pairs).squeeze(-1)
            h = correlated.unflatten(-1, (tdl._num_rx_ant, tdl._num_tx_ant)).permute(0, 1, 5, 2, 6, 3, 4)
        elif tdl._rx_corr_mat_sqrt is not None or tdl._tx_corr_mat_sqrt is not None:
            h = h.permute(0, 1, 3, 5, 6, 2, 4)
            if tdl._rx_corr_mat_sqrt is not None:
                h = tdl._rx_corr_mat_sqrt @ h
            if tdl._tx_corr_mat_sqrt is not None:
                h = h @ tdl._tx_corr_mat_sqrt.mH
            h = h.permute(0, 1, 5, 2, 6, 3, 4)
        return h.detach(), delays.detach()


def sample_slot_cir(model, batch_size: int, sample_times, sampling_frequency: float, *,
                    precision: str | None = None):
    """Draw independent single-slot CIR batches on the NR normal-CP symbol clock."""
    batch_size = int(batch_size)
    if isinstance(model, _OrientationSampledCdl):
        model = model._models[model._rng.integers(len(model._models))]
    if isinstance(model, (CDL, TDL)):
        times = torch.as_tensor(sample_times, dtype=model.dtype, device=model.device)
        if isinstance(model, CDL):
            return ContinuousCir._sample_cdl_state(model, ContinuousCir._init_cdl(model, batch_size), times)
        return ContinuousCir._sample_tdl_state(model, ContinuousCir._init_tdl(model, batch_size), times)
    complex_dtype, real_dtype = _precision_dtypes(precision)
    gains, delays = model(batch_size, len(sample_times), sampling_frequency)
    return (torch.as_tensor(gains, device=sionna_config.device, dtype=complex_dtype),
            torch.as_tensor(delays, device=sionna_config.device, dtype=real_dtype))
