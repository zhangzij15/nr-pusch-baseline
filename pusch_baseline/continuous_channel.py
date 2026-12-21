"""Continuous cross-period CIR samplers matching Sionna CDL and TDL physics."""

from __future__ import annotations

from contextlib import contextmanager
import math

import numpy as np
import torch
from sionna.phy import PI, config as sionna_config
from sionna.phy.channel.tr38901 import CDL, TDL

from .link import _OrientationSampledCdl


def _normal_cp_symbol_starts(symbol_indices, spacing_khz):
    """NR symbol starts in seconds, including the longer CP every half subframe."""
    if (
        isinstance(spacing_khz, (bool, np.bool_))
        or not isinstance(spacing_khz, (int, np.integer))
        or int(spacing_khz) not in (15, 30, 60, 120)
    ):
        raise ValueError(f"spacing_khz must be one of (15, 30, 60, 120), got {spacing_khz!r}")
    spacing_khz = int(spacing_khz)
    indices = np.asarray(symbol_indices, dtype=np.int64)
    slots_per_subframe = spacing_khz // 15
    symbols_per_half_ms = 7 * slots_per_subframe
    half_ms, symbol = np.divmod(indices, symbols_per_half_ms)
    # TS 38.211 5.3.1, expressed in units of 1 / 30.72 MHz.
    ticks = symbol * (2048 + 144) / slots_per_subframe + (symbol != 0) * 16
    return half_ms * 0.0005 + ticks / 30_720_000


def _checked_sampling_frequency(sampling_frequency: float) -> float:
    if (
        isinstance(sampling_frequency, (bool, np.bool_))
        or not isinstance(sampling_frequency, (int, float, np.integer, np.floating))
    ):
        raise ValueError("sampling_frequency must be a finite positive real number")
    rate = float(sampling_frequency)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("sampling_frequency must be finite and positive")
    return rate


def _has_bool_elements(values) -> bool:
    if isinstance(values, (list, tuple)):
        return any(isinstance(item, (bool, np.bool_)) for item in values)
    return False


def _checked_sample_times(sample_times, device) -> torch.Tensor:
    if isinstance(sample_times, torch.Tensor):
        if sample_times.dtype == torch.bool or sample_times.is_complex():
            raise ValueError("sample_times must contain finite real values")
        times = sample_times.to(dtype=torch.float64, device=device)
    else:
        if _has_bool_elements(sample_times):
            raise ValueError("sample_times must contain finite real values")
        arr = np.asarray(sample_times)
        if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.complexfloating):
            raise ValueError("sample_times must contain finite real values")
        if arr.size > 0 and not (
            np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
        ):
            raise ValueError("sample_times must contain finite real values")
        times = torch.as_tensor(arr, dtype=torch.float64, device=device)
    if times.ndim != 1:
        raise ValueError(f"sample_times must be a 1D sequence, got shape {tuple(times.shape)}")
    if times.numel() > 0 and not bool(torch.isfinite(times).all().item()):
        raise ValueError("sample_times must contain only finite values")
    return times


def _checked_symbol_indices(symbol_indices, device, *, require_nonneg_int: bool) -> torch.Tensor:
    if isinstance(symbol_indices, torch.Tensor):
        if symbol_indices.dtype == torch.bool or symbol_indices.is_complex():
            raise ValueError("symbol_indices must contain real numeric values")
        if require_nonneg_int:
            if symbol_indices.is_floating_point():
                raise ValueError("Custom continuous CIR symbol indices must be integers")
            indices = symbol_indices.to(dtype=torch.long)
        else:
            indices = symbol_indices.to(dtype=torch.float64, device=device)
    else:
        if _has_bool_elements(symbol_indices):
            raise ValueError("symbol_indices must contain real numeric values")
        arr = np.asarray(symbol_indices)
        if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.complexfloating):
            raise ValueError("symbol_indices must contain real numeric values")
        if require_nonneg_int:
            if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
                raise ValueError("Custom continuous CIR symbol indices must be integers")
            indices = torch.as_tensor(arr, dtype=torch.long)
        else:
            if arr.size > 0 and not (
                np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
            ):
                raise ValueError("symbol_indices must contain finite real values")
            indices = torch.as_tensor(arr, dtype=torch.float64, device=device)
    if indices.ndim != 1:
        raise ValueError(f"symbol_indices must be a 1D sequence, got shape {tuple(indices.shape)}")
    if require_nonneg_int:
        if indices.numel() > 0 and int(indices.min()) < 0:
            raise ValueError("Custom continuous CIR symbol indices must be nonnegative.")
    elif indices.numel() > 0 and not bool(torch.isfinite(indices).all().item()):
        raise ValueError("symbol_indices must contain only finite values")
    return indices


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


def _check_builtin_precision(model, precision: str | None) -> None:
    if precision is None:
        return
    _precision_dtypes(precision)
    targets = model._models if isinstance(model, _OrientationSampledCdl) else (model,)
    for target in targets:
        if isinstance(target, (CDL, TDL)) and target.precision != precision:
            raise ValueError(
                f"Requested CIR precision {precision!r} does not match model precision {target.precision!r}"
            )


def _tensor_sig(value):
    if isinstance(value, torch.Tensor):
        return (id(value), value._version)
    return value


class ContinuousCir:
    """Evolve a single CIR realization continuously over arbitrary symbol indices.

    For built-in Sionna CDL and TDL models, drop-level random parameters
    (velocity, ray coupling, initial phases, LoS phase) are drawn once from a
    dedicated Sionna RNG stream, then evaluated analytically at any physical
    OFDM symbol indices without allocating the full timeline in memory.
    """

    def __init__(self, model, seed: int, *, total_symbols: int | None = None,
                 precision: str | None = None):
        if not callable(model):
            raise TypeError("CIR model must be callable")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        seed = int(seed)
        if total_symbols is not None:
            if isinstance(total_symbols, (bool, np.bool_)) or not isinstance(total_symbols, (int, np.integer)):
                raise ValueError("total_symbols must be a nonnegative integer or None")
            total_symbols = int(total_symbols)
            if total_symbols < 0:
                raise ValueError(f"total_symbols must be nonnegative, got {total_symbols}")
        _check_builtin_precision(model, precision)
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
        self._cdl_cache = None
        self._tdl_cache = None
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
    def _cdl_state_signature(cdl: CDL, state):
        phases, topology, k_factor, rays = state
        cir_gen = cdl._cir_gen
        blockage = getattr(rays, "blockage_loss_db", None)
        los_blockage = getattr(rays, "los_blockage_loss_db", None)
        watched = (
            phases, k_factor,
            topology.velocities, topology.los,
            topology.los_aoa, topology.los_aod, topology.los_zoa, topology.los_zod,
            topology.distance_3d, topology.tx_orientations, topology.rx_orientations,
            rays.aoa, rays.aod, rays.zoa, rays.zod, rays.delays, rays.powers, rays.xpr,
            blockage, los_blockage, cir_gen._lambda_0,
        )
        sig = (
            id(cdl), id(topology), topology.moving_end,
            bool(getattr(cir_gen, "_subclustering", False)),
            bool(getattr(rays, "blockage_loss_applied_to_powers", False)),
            *(_tensor_sig(item) for item in watched),
        )
        return sig, watched

    @staticmethod
    def _prepare_cdl_cache(cdl: CDL, state):
        phases, topology, k_factor, rays = state
        cir_gen = cdl._cir_gen
        if getattr(cir_gen, "_subclustering", False):
            raise NotImplementedError("ContinuousCir does not support CDL subclustering without c_ds")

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

        h_phase = cir_gen._step_11_phase_matrix(phases, rays)
        h_field = cir_gen._step_11_field_matrix(
            topology, rays.aoa, rays.aod, rays.zoa, rays.zod, h_phase,
        )
        h_array = cir_gen._step_11_array_offsets(
            topology, rays.aoa, rays.aod, rays.zoa, rays.zod,
        )
        w_nlos = h_field * h_array

        blockage_loss = getattr(rays, "blockage_loss_db", None)
        if blockage_loss is not None and not getattr(rays, "blockage_loss_applied_to_powers", False):
            blockage_scale = torch.pow(
                torch.tensor(10.0, dtype=cdl.dtype, device=cdl.device), -blockage_loss / 20.0,
            )
            w_nlos = w_nlos * blockage_scale.reshape(
                *blockage_scale.shape, *([1] * (w_nlos.ndim - blockage_scale.ndim)),
            )

        power_scale = torch.sqrt(rays.powers / w_nlos.shape[4])
        w_nlos = w_nlos * power_scale.reshape(*power_scale.shape, *([1] * (w_nlos.ndim - power_scale.ndim)))

        delays_ind = torch.argsort(rays.delays, dim=-1)
        delays_sorted = torch.gather(rays.delays, dim=3, index=delays_ind)
        delays_out = delays_sorted.permute(0, 2, 1, 3).detach().contiguous()
        idx_w = delays_ind[..., None, None, None].expand(
            -1, -1, -1, -1, w_nlos.shape[4], w_nlos.shape[5], w_nlos.shape[6],
        )
        w_nlos = torch.gather(w_nlos, dim=3, index=idx_w)
        idx_rate = delays_ind[..., None, None].expand(-1, -1, -1, -1, nlos_rate.shape[4], 1)
        nlos_rate = torch.gather(nlos_rate, dim=3, index=idx_rate).contiguous()

        k_exp = k_factor.reshape(*k_factor.shape, *([1] * (w_nlos.ndim - k_factor.ndim)))
        los_exp = topology.los.reshape(*topology.los.shape, *([1] * (w_nlos.ndim - topology.los.ndim)))
        nlos_k_scale = torch.where(los_exp, torch.rsqrt(k_exp + 1.0), torch.ones_like(k_exp))
        w_nlos = w_nlos * nlos_k_scale

        batch, num_tx, num_rx, num_clusters, num_rays, num_rx_ant, num_tx_ant = w_nlos.shape
        w_gemm = w_nlos.permute(0, 1, 2, 3, 5, 6, 4).reshape(
            batch, num_tx, num_rx, num_clusters, num_rx_ant * num_tx_ant, num_rays,
        ).contiguous()

        w_los = None
        los_rate = None
        if bool(topology.los.any().item()):
            aoa = topology.los_aoa.unsqueeze(3).unsqueeze(4)
            aod = topology.los_aod.unsqueeze(3).unsqueeze(4)
            zoa = topology.los_zoa.unsqueeze(3).unsqueeze(4)
            zod = topology.los_zod.unsqueeze(3).unsqueeze(4)
            h_phase_los = cir_gen._h_phase_los_const.reshape(1, 1, 1, 1, 1, 2, 2)
            h_field_los = cir_gen._step_11_field_matrix(topology, aoa, aod, zoa, zod, h_phase_los).squeeze(4)
            h_array_los = cir_gen._step_11_array_offsets(topology, aoa, aod, zoa, zod).squeeze(4)
            d3d64 = topology.distance_3d.to(torch.float64)
            phase_delay = torch.remainder(-two_pi * d3d64 / lambda_0, two_pi)
            h_delay = torch.complex(
                phase_delay.cos().to(cdl.dtype), phase_delay.sin().to(cdl.dtype),
            )[..., None, None, None]
            w_los = h_field_los * h_array_los * h_delay
            los_blockage = getattr(rays, "los_blockage_loss_db", None)
            if los_blockage is not None:
                los_b_scale = torch.pow(
                    torch.tensor(10.0, dtype=cdl.dtype, device=cdl.device), -los_blockage / 20.0,
                )
                w_los = w_los * los_b_scale.reshape(*los_b_scale.shape, *([1] * (w_los.ndim - los_b_scale.ndim)))
            los_k_scale = torch.where(
                topology.los, torch.sqrt(k_factor / (k_factor + 1.0)), torch.zeros_like(k_factor),
            )
            w_los = (w_los * los_k_scale[..., None, None, None]).contiguous()
            dir_los = cir_gen._unit_sphere_vector(los_z.unsqueeze(3).unsqueeze(4), los_a.unsqueeze(3).unsqueeze(4))
            los_rate = ((two_pi / lambda_0) * (dir_los * v_bar).sum(dim=-2)).squeeze(4).contiguous()

        sig, refs = ContinuousCir._cdl_state_signature(cdl, state)
        return (
            sig, refs,
            w_gemm, nlos_rate, w_los, los_rate, delays_out,
            (batch, num_tx, num_rx, num_clusters, num_rx_ant, num_tx_ant),
            cdl.dtype,
        )

    @staticmethod
    def _eval_cdl_cache(cache, times_f64):
        _, _, w_gemm, nlos_rate, w_los, los_rate, delays_out, dims, real_dtype = cache
        batch, num_tx, num_rx, num_clusters, num_rx_ant, num_tx_ant = dims
        num_steps = int(times_f64.numel())
        if num_steps == 0:
            empty = torch.empty(
                (batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_clusters, 0),
                dtype=w_gemm.dtype, device=w_gemm.device,
            )
            return empty, delays_out
        two_pi = 2.0 * np.pi
        phase = torch.remainder(nlos_rate * times_f64, two_pi)
        doppler = torch.complex(phase.cos().to(real_dtype), phase.sin().to(real_dtype))
        h = torch.matmul(w_gemm, doppler).reshape(
            batch, num_tx, num_rx, num_clusters, num_rx_ant, num_tx_ant, num_steps,
        )
        if w_los is not None:
            phase_los = torch.remainder(los_rate * times_f64, two_pi)
            doppler_los = torch.complex(
                phase_los.cos().to(real_dtype), phase_los.sin().to(real_dtype),
            ).unsqueeze(-2).unsqueeze(-2)
            h[:, :, :, 0:1].add_(w_los.unsqueeze(-1) * doppler_los)
        return h.permute(0, 2, 4, 1, 5, 3, 6).detach(), delays_out

    @staticmethod
    def _sample_cdl_state(cdl: CDL, state, times):
        times_f64 = torch.as_tensor(times, dtype=torch.float64, device=cdl.device).reshape(-1)
        cache = ContinuousCir._prepare_cdl_cache(cdl, state)
        return ContinuousCir._eval_cdl_cache(cache, times_f64)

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

    def _slice_custom_gains(self, raw_gains, indices: torch.Tensor, target_device) -> torch.Tensor:
        if isinstance(raw_gains, torch.Tensor):
            sliced = (
                raw_gains[..., :0]
                if indices.numel() == 0
                else raw_gains.index_select(-1, indices.to(device=raw_gains.device))
            )
            return sliced.to(device=target_device, dtype=self._complex_dtype)
        arr = raw_gains if isinstance(raw_gains, np.ndarray) else np.asarray(raw_gains)
        sliced_np = arr[..., :0] if indices.numel() == 0 else np.take(arr, indices.cpu().numpy(), axis=-1)
        return torch.as_tensor(sliced_np, device=target_device, dtype=self._complex_dtype)

    def _custom_delays_tensor(self, raw_delays, target_device) -> torch.Tensor:
        return torch.as_tensor(raw_delays, device=target_device, dtype=self._real_dtype)

    def sample(self, symbol_indices, sampling_frequency: float, *, sample_times=None):
        """Sample built-ins at optional physical times; custom CIRs take a uniform rate."""
        rate = _checked_sampling_frequency(sampling_frequency)
        if self._kind != "custom":
            checked_indices = _checked_symbol_indices(
                symbol_indices, self._model.device, require_nonneg_int=False,
            )
            if sample_times is None:
                times_f64 = checked_indices / rate
            else:
                times_f64 = _checked_sample_times(sample_times, self._model.device)
                if times_f64.numel() != checked_indices.numel():
                    raise ValueError(
                        f"sample_times length ({times_f64.numel()}) must match "
                        f"symbol_indices length ({checked_indices.numel()})"
                    )
            if self._kind == "cdl":
                sig, _ = self._cdl_state_signature(self._model, self._state)
                if self._cdl_cache is None or self._cdl_cache[0] != sig:
                    self._cdl_cache = self._prepare_cdl_cache(self._model, self._state)
                return self._eval_cdl_cache(self._cdl_cache, times_f64)
            sig, _ = self._tdl_state_signature(self._model, self._state)
            if self._tdl_cache is None or self._tdl_cache[0] != sig:
                self._tdl_cache = self._prepare_tdl_cache(self._model, self._state)
            return self._eval_tdl_cache(self._tdl_cache, times_f64)

        indices = _checked_symbol_indices(symbol_indices, "cpu", require_nonneg_int=True)
        if sample_times is not None:
            checked_times = _checked_sample_times(sample_times, "cpu")
            if checked_times.numel() != indices.numel():
                raise ValueError(
                    f"sample_times length ({checked_times.numel()}) must match "
                    f"symbol_indices length ({indices.numel()})"
                )
        if indices.numel() == 0:
            if self._cached_custom is not None:
                raw_gains, raw_delays, target_device = self._cached_custom
                return (
                    self._slice_custom_gains(raw_gains, indices, target_device),
                    self._custom_delays_tensor(raw_delays, target_device),
                )
            if self._total_symbols is not None and self._total_symbols > 0:
                with self._fading_stream():
                    gains, delays = self._model(1, self._total_symbols, rate)
                    target_device = self._torch_rng().device
                    self._cached_custom = (gains, delays, target_device)
                return (
                    self._slice_custom_gains(gains, indices, target_device),
                    self._custom_delays_tensor(delays, target_device),
                )
            rng = self._torch_rng()
            caller_state = rng.get_state()
            rng.set_state(self._next_state)
            try:
                gains, delays = self._model(1, 0, rate)
                target_device = rng.device
                return (
                    self._slice_custom_gains(gains, indices, target_device),
                    self._custom_delays_tensor(delays, target_device),
                )
            finally:
                rng.set_state(caller_state)

        last_symbol = int(indices.max())
        if self._total_symbols is not None and last_symbol >= self._total_symbols:
            raise ValueError(
                f"Custom continuous CIR holds {self._total_symbols} OFDM symbols; pass total_slots to "
                "SoundingChannel (or total_symbols to ContinuousCir) to cover the whole timeline"
            )
        if self._cached_custom is None:
            needed = self._total_symbols if self._total_symbols is not None else last_symbol + 1
            with self._fading_stream():
                gains, delays = self._model(1, needed, rate)
                target_device = self._torch_rng().device
                self._cached_custom = (gains, delays, target_device)
        raw_gains, raw_delays, target_device = self._cached_custom
        available = raw_gains.shape[-1] if hasattr(raw_gains, "shape") else np.asarray(raw_gains).shape[-1]
        if last_symbol >= available:
            raise ValueError(
                f"Custom continuous CIR holds {available} OFDM symbols; pass total_slots to "
                "SoundingChannel (or total_symbols to ContinuousCir) to cover the whole timeline"
            )
        return (
            self._slice_custom_gains(raw_gains, indices, target_device),
            self._custom_delays_tensor(raw_delays, target_device),
        )

    @staticmethod
    def _tdl_state_signature(tdl: TDL, state):
        doppler, alpha, phi, phi_0, delays = state
        watched = (
            doppler, alpha, phi, phi_0, delays,
            tdl._mean_powers,
            getattr(tdl, "_los_power", None),
            getattr(tdl, "_los_angle_of_arrival", None),
            getattr(tdl, "_spatial_corr_mat_sqrt", None),
            getattr(tdl, "_rx_corr_mat_sqrt", None),
            getattr(tdl, "_tx_corr_mat_sqrt", None),
        )
        sig = (
            id(tdl), bool(tdl.los), int(tdl._num_sinusoids),
            *(_tensor_sig(item) for item in watched),
        )
        return sig, watched

    @staticmethod
    def _apply_tdl_spatial_corr(tdl: TDL, h: torch.Tensor) -> torch.Tensor:
        if tdl._spatial_corr_mat_sqrt is not None:
            corr_sqrt = tdl._spatial_corr_mat_sqrt.to(device=h.device, dtype=h.dtype)
            antenna_pairs = h.permute(0, 1, 3, 5, 6, 2, 4).flatten(-2).unsqueeze(-1)
            correlated = (corr_sqrt @ antenna_pairs).squeeze(-1)
            return correlated.unflatten(-1, (tdl._num_rx_ant, tdl._num_tx_ant)).permute(0, 1, 5, 2, 6, 3, 4)
        if tdl._rx_corr_mat_sqrt is not None or tdl._tx_corr_mat_sqrt is not None:
            h = h.permute(0, 1, 3, 5, 6, 2, 4)
            if tdl._rx_corr_mat_sqrt is not None:
                h = tdl._rx_corr_mat_sqrt.to(device=h.device, dtype=h.dtype) @ h
            if tdl._tx_corr_mat_sqrt is not None:
                h = h @ tdl._tx_corr_mat_sqrt.to(device=h.device, dtype=h.dtype).mH
            return h.permute(0, 1, 5, 2, 6, 3, 4)
        return h

    @staticmethod
    def _prepare_tdl_cache(tdl: TDL, state):
        doppler, alpha, phi, phi_0, delays = state
        batch, _, num_rx, _, num_tx, num_clusters, _, num_sin = phi.shape
        phi64 = phi.to(torch.float64)
        # Factor exp(j*(omega*t + phi)) = exp(j*phi) * exp(j*omega*t) so the
        # antenna-pair phase matrix and spatial correlation are computed once per drop.
        w = torch.complex(phi64.cos().to(tdl.dtype), phi64.sin().to(tdl.dtype)).squeeze(6)
        norm = torch.tensor(tdl._num_sinusoids, dtype=tdl.dtype, device=tdl.device).sqrt().reciprocal()
        w = tdl._mean_powers.sqrt().reshape(1, 1, 1, 1, 1, -1, 1) * (norm * w)
        w = ContinuousCir._apply_tdl_spatial_corr(tdl, w)
        w_gemm = w[:, 0, :, 0, :, :, :].permute(0, 3, 1, 2, 4).reshape(
            batch, num_clusters, num_rx * num_tx, num_sin,
        ).contiguous()
        omega64 = (doppler.to(torch.float64) * alpha.to(torch.float64).cos()).reshape(
            batch, num_clusters, num_sin, 1,
        ).contiguous()

        w_los = None
        los_omega64 = None
        if tdl.los:
            phi0_64 = phi_0.to(torch.float64)
            spec = (
                torch.complex(phi0_64.cos().to(tdl.dtype), phi0_64.sin().to(tdl.dtype))
                * tdl._los_power.sqrt()
            ).expand(batch, 1, num_rx, 1, num_tx, 1, 1)
            w_los = ContinuousCir._apply_tdl_spatial_corr(tdl, spec).contiguous()
            los_cos = tdl._los_angle_of_arrival.to(torch.float64).cos()
            los_omega64 = (doppler.to(torch.float64).squeeze(-1) * los_cos).contiguous()

        sig, refs = ContinuousCir._tdl_state_signature(tdl, state)
        return (
            sig, refs,
            w_gemm, omega64, w_los, los_omega64, delays.detach().contiguous(),
            (batch, num_rx, num_tx, num_clusters),
            tdl.dtype,
        )

    @staticmethod
    def _eval_tdl_cache(cache, times_f64):
        _, _, w_gemm, omega64, w_los, los_omega64, delays, dims, real_dtype = cache
        batch, num_rx, num_tx, num_clusters = dims
        num_steps = int(times_f64.numel())
        if num_steps == 0:
            empty = torch.empty(
                (batch, 1, num_rx, 1, num_tx, num_clusters, 0),
                dtype=w_gemm.dtype, device=w_gemm.device,
            )
            return empty, delays
        two_pi = 2.0 * np.pi
        phase = torch.remainder(omega64 * times_f64.reshape(1, 1, 1, num_steps), two_pi)
        e_time = torch.complex(phase.cos().to(real_dtype), phase.sin().to(real_dtype))
        h = torch.matmul(w_gemm, e_time).reshape(
            batch, num_clusters, num_rx, num_tx, num_steps,
        ).permute(0, 2, 3, 1, 4).unsqueeze(1).unsqueeze(3)
        if w_los is not None:
            spec_phase = torch.remainder(los_omega64 * times_f64.reshape(1, 1, 1, 1, 1, 1, num_steps), two_pi)
            e_los = torch.complex(spec_phase.cos().to(real_dtype), spec_phase.sin().to(real_dtype))
            h = h.contiguous()
            h[..., 0:1, :].add_(w_los * e_los)
        return h.detach(), delays

    @staticmethod
    def _sample_tdl_state(tdl: TDL, state, sample_times):
        times_f64 = torch.as_tensor(sample_times, dtype=torch.float64, device=tdl.device).reshape(-1)
        cache = ContinuousCir._prepare_tdl_cache(tdl, state)
        return ContinuousCir._eval_tdl_cache(cache, times_f64)


def sample_slot_cir(model, batch_size: int, sample_times, sampling_frequency: float, *,
                    precision: str | None = None):
    """Draw independent single-slot CIR batches on the NR normal-CP symbol clock."""
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
        raise ValueError("batch_size must be a positive integer")
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    rate = _checked_sampling_frequency(sampling_frequency)
    _check_builtin_precision(model, precision)
    checked_times = _checked_sample_times(sample_times, "cpu")
    if isinstance(model, _OrientationSampledCdl):
        if batch_size == 1:
            model = model._models[int(model._rng.integers(len(model._models)))]
        else:
            choices = model._rng.integers(len(model._models), size=batch_size).tolist()
            groups: dict[int, list[int]] = {}
            for index, choice in enumerate(choices):
                groups.setdefault(choice, []).append(index)
            if len(groups) == 1:
                model = model._models[next(iter(groups))]
            else:
                gains_out = None
                delays_out = None
                for model_idx in sorted(groups):
                    positions = groups[model_idx]
                    sub_gains, sub_delays = sample_slot_cir(
                        model._models[model_idx],
                        len(positions),
                        checked_times,
                        rate,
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
    if isinstance(model, (CDL, TDL)):
        times = checked_times.to(device=model.device)
        if isinstance(model, CDL):
            return ContinuousCir._sample_cdl_state(model, ContinuousCir._init_cdl(model, batch_size), times)
        return ContinuousCir._sample_tdl_state(model, ContinuousCir._init_tdl(model, batch_size), times)
    complex_dtype, real_dtype = _precision_dtypes(precision)
    gains, delays = model(batch_size, int(checked_times.numel()), rate)
    return (torch.as_tensor(gains, device=sionna_config.device, dtype=complex_dtype),
            torch.as_tensor(delays, device=sionna_config.device, dtype=real_dtype))
