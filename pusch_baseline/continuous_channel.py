"""Continuous cross-period CIR samplers matching Sionna CDL and TDL physics."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from sionna.phy import PI, config as sionna_config
from sionna.phy.channel.tr38901 import CDL, TDL
from sionna.phy.channel.tr38901.channel_coefficients import Topology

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
        times_f64 = torch.as_tensor(times, dtype=torch.float64, device=cdl.device).reshape(-1)
        if cdl.dtype == torch.float64 or times_f64.numel() == 0:
            h, delays = cdl._cir_gen._step_11(*state, times_f64.to(cdl.dtype), None)
            return h.permute(0, 2, 4, 1, 5, 3, 6).detach(), delays.permute(0, 2, 1, 3).detach()

        phases, topology, k_factor, rays = state
        cir_gen = cdl._cir_gen
        two_pi = 2.0 * np.pi
        lambda_0 = cir_gen._lambda_0.to(torch.float64)
        v_bar = topology.velocities.to(torch.float64).unsqueeze(-1)
        if topology.moving_end == "rx":
            v_bar = v_bar.unsqueeze(1).unsqueeze(-3).unsqueeze(-3)
            dir_nlos = cir_gen._unit_sphere_vector(rays.zoa.to(torch.float64), rays.aoa.to(torch.float64))
            los_z, los_a = topology.los_zoa.to(torch.float64), topology.los_aoa.to(torch.float64)
        else:
            v_bar = v_bar.unsqueeze(2).unsqueeze(-3).unsqueeze(-3)
            dir_nlos = cir_gen._unit_sphere_vector(rays.zod.to(torch.float64), rays.aod.to(torch.float64))
            los_z, los_a = topology.los_zod.to(torch.float64), topology.los_aod.to(torch.float64)

        nlos_rate = (two_pi / lambda_0) * (dir_nlos * v_bar).sum(dim=-2)
        dir_los = cir_gen._unit_sphere_vector(los_z.unsqueeze(3).unsqueeze(4), los_a.unsqueeze(3).unsqueeze(4))
        los_rate = (two_pi / lambda_0) * (dir_los * v_bar).sum(dim=-2)
        los_rate = los_rate.squeeze(-1).squeeze(-1).squeeze(-1)

        max_rate = max(
            float(nlos_rate.abs().max().item()) if nlos_rate.numel() else 0.0,
            float(los_rate.abs().max().item()) if los_rate.numel() else 0.0,
        )
        t_min = float(times_f64.min().item())
        t_max = float(times_f64.max().item())
        max_phase_span = 16.0
        # Preserve bit-exact parity with native Sionna CDL on short runs starting at t=0.
        if t_min == 0.0 and t_max * max_rate <= max_phase_span:
            h, delays = cir_gen._step_11(*state, times_f64.to(cdl.dtype), None)
            return h.permute(0, 2, 4, 1, 5, 3, 6).detach(), delays.permute(0, 2, 1, 3).detach()

        # Partition timestamps into narrow phase spans so float32 dt stays accurate
        # while absorbing each chunk's midpoint shift into phases and d3d in float64.
        chunks: list[tuple[int, int]] = []
        if (t_max - t_min) * max_rate <= max_phase_span:
            chunks.append((0, int(times_f64.numel())))
        else:
            t_vals = times_f64.detach().cpu().tolist()
            start = 0
            lo = hi = t_vals[0]
            for idx in range(1, len(t_vals)):
                val = t_vals[idx]
                next_lo = val if val < lo else lo
                next_hi = val if val > hi else hi
                if (next_hi - next_lo) * max_rate > max_phase_span:
                    chunks.append((start, idx))
                    start = idx
                    lo = hi = val
                else:
                    lo, hi = next_lo, next_hi
            chunks.append((start, len(t_vals)))

        phases64 = phases.to(torch.float64)
        d3d64 = topology.distance_3d.to(torch.float64)
        d3d_scale = lambda_0 / two_pi
        h_parts = []
        delays = None
        for start, stop in chunks:
            seg = times_f64[start:stop]
            t0 = 0.5 * (seg.min() + seg.max())
            dt = (seg - t0).to(cdl.dtype)
            delta_nlos = torch.remainder(nlos_rate * t0, two_pi)
            phases_shifted = torch.remainder(phases64 + delta_nlos, two_pi).to(cdl.dtype)
            delta_los = torch.remainder(los_rate * t0, two_pi)
            d3d_shifted = torch.remainder(d3d64 - delta_los * d3d_scale, lambda_0).to(cdl.dtype)
            topo_shifted = Topology(
                velocities=topology.velocities,
                moving_end=topology.moving_end,
                los_aoa=topology.los_aoa,
                los_aod=topology.los_aod,
                los_zoa=topology.los_zoa,
                los_zod=topology.los_zod,
                los=topology.los,
                distance_3d=d3d_shifted,
                tx_orientations=topology.tx_orientations,
                rx_orientations=topology.rx_orientations,
            )
            h_seg, delays = cir_gen._step_11(phases_shifted, topo_shifted, k_factor, rays, dt, None)
            h_parts.append(h_seg)
        h = h_parts[0] if len(h_parts) == 1 else torch.cat(h_parts, dim=-1)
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
            times = (
                torch.as_tensor(symbol_indices, dtype=torch.float64, device=self._model.device)
                / float(sampling_frequency)
                if sample_times is None
                else torch.as_tensor(sample_times, dtype=torch.float64, device=self._model.device)
            )
            if self._kind == "cdl":
                return self._sample_cdl_state(self._model, self._state, times)
            return self._sample_tdl_state(self._model, self._state, times)

        indices = torch.as_tensor(symbol_indices, dtype=torch.long).reshape(-1)
        if indices.numel() > 0 and int(indices.min()) < 0:
            raise ValueError("Custom continuous CIR symbol indices must be nonnegative.")
        if indices.numel() == 0:
            if self._cached_custom is not None:
                path_gains, delays = self._cached_custom
                return path_gains[..., :0], delays
            if self._total_symbols is not None and self._total_symbols > 0:
                with self._fading_stream():
                    gains, delays = self._model(1, self._total_symbols, sampling_frequency)
                    target_device = self._torch_rng().device
                    self._cached_custom = (
                        torch.as_tensor(gains, device=target_device, dtype=self._complex_dtype),
                        torch.as_tensor(delays, device=target_device, dtype=self._real_dtype),
                    )
                path_gains, delays = self._cached_custom
                return path_gains[..., :0], delays
            rng = self._torch_rng()
            caller_state = rng.get_state()
            rng.set_state(self._next_state)
            try:
                gains, delays = self._model(1, 0, sampling_frequency)
                target_device = rng.device
                return (
                    torch.as_tensor(gains, device=target_device, dtype=self._complex_dtype)[..., :0],
                    torch.as_tensor(delays, device=target_device, dtype=self._real_dtype),
                )
            finally:
                rng.set_state(caller_state)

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
        two_pi = 2.0 * np.pi
        times = torch.as_tensor(sample_times, dtype=torch.float64, device=tdl.device).reshape(
            1, 1, 1, 1, 1, 1, -1, 1,
        )
        doppler64 = doppler.to(torch.float64)
        argument = torch.remainder(
            doppler64 * times * alpha.to(torch.float64).cos() + phi.to(torch.float64),
            two_pi,
        )
        h = torch.complex(argument.cos().to(tdl.dtype), argument.sin().to(tdl.dtype)).sum(dim=-1)
        norm = torch.tensor(tdl._num_sinusoids, dtype=tdl.dtype, device=tdl.device).sqrt().reciprocal()
        h = tdl._mean_powers.sqrt().reshape(1, 1, 1, 1, 1, -1, 1) * (norm * h)

        if tdl.los:
            los_cos = tdl._los_angle_of_arrival.to(torch.float64).cos()
            specular_phase = torch.remainder(
                doppler64.squeeze(-1) * times.squeeze(-1) * los_cos + phi_0.to(torch.float64),
                two_pi,
            )
            specular = (
                torch.complex(specular_phase.cos().to(tdl.dtype), specular_phase.sin().to(tdl.dtype))
                * tdl._los_power.sqrt()
            )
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
        if batch_size == 1:
            model = model._models[int(model._rng.integers(len(model._models)))]
        elif batch_size > 1:
            indices = model._rng.integers(len(model._models), size=batch_size)
            unique_ids = np.unique(indices)
            if unique_ids.size == 1:
                model = model._models[int(unique_ids[0])]
            else:
                gains_out = None
                delays_out = None
                for model_idx in unique_ids:
                    positions = np.flatnonzero(indices == model_idx)
                    sub_gains, sub_delays = sample_slot_cir(
                        model._models[int(model_idx)],
                        int(positions.size),
                        sample_times,
                        sampling_frequency,
                        precision=precision,
                    )
                    if gains_out is None:
                        gains_out = torch.empty(
                            (batch_size, *sub_gains.shape[1:]),
                            dtype=sub_gains.dtype, device=sub_gains.device,
                        )
                        delays_out = torch.empty(
                            (batch_size, *sub_delays.shape[1:]),
                            dtype=sub_delays.dtype, device=sub_delays.device,
                        )
                    pos_tensor = torch.as_tensor(positions, dtype=torch.long, device=gains_out.device)
                    gains_out.index_copy_(0, pos_tensor, sub_gains)
                    delays_out.index_copy_(0, pos_tensor, sub_delays)
                return gains_out, delays_out
        else:
            model = model._models[0]
    if isinstance(model, (CDL, TDL)):
        times = torch.as_tensor(sample_times, dtype=torch.float64, device=model.device)
        if isinstance(model, CDL):
            return ContinuousCir._sample_cdl_state(model, ContinuousCir._init_cdl(model, batch_size), times)
        return ContinuousCir._sample_tdl_state(model, ContinuousCir._init_tdl(model, batch_size), times)
    complex_dtype, real_dtype = _precision_dtypes(precision)
    gains, delays = model(batch_size, len(sample_times), sampling_frequency)
    return (torch.as_tensor(gains, device=sionna_config.device, dtype=complex_dtype),
            torch.as_tensor(delays, device=sionna_config.device, dtype=real_dtype))
