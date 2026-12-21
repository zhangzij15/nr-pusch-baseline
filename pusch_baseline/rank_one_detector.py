"""Unbiased Rank 1 LMMSE detection for the single-UE PUSCH link."""

import math

import numpy as np
import torch
from sionna.phy import Block
from sionna.phy.mapping import Constellation
from sionna.phy.ofdm import RemoveNulledSubcarriers
from sionna.phy.utils import expand_to_rank, flatten_last_dims


def _checked_real_nonneg_tensor(value, name: str, dtype: torch.dtype, device, *, compiling: bool) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise ValueError(f"{name} must be real and nonnegative.")
        tensor = value.to(dtype=dtype, device=device)
    else:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be real and nonnegative.")
        if isinstance(value, (int, float, np.integer, np.floating)):
            scalar = float(value)
            if math.isnan(scalar) or scalar < 0.0:
                raise ValueError(f"{name} must be nonnegative and not NaN.")
        else:
            arr = np.asarray(value)
            if arr.dtype.kind not in ("f", "i", "u"):
                raise ValueError(f"{name} must be real and nonnegative.")
        tensor = torch.as_tensor(value, dtype=dtype, device=device)
    if not compiling and tensor.numel() > 0:
        if tensor.numel() == 1:
            val = tensor.item()
            if math.isnan(val) or val < 0.0:
                raise ValueError(f"{name} must be nonnegative and not NaN.")
        else:
            lo, _ = tensor.aminmax()
            lo_val = lo.item()
            if math.isnan(lo_val) or lo_val < 0.0:
                raise ValueError(f"{name} must be nonnegative and not NaN.")
    return tensor


def _align_err_var(err_var, h_shape, dtype, device, *, compiling: bool = False):
    """Align a broadcastable Sionna estimate variance or compact channel axes."""
    tensor = _checked_real_nonneg_tensor(err_var, "err_var", dtype, device, compiling=compiling)
    if tensor.ndim == 0:
        return tensor
    full_shape = (*h_shape[:3], 1, 1, *h_shape[3:])
    if tensor.ndim <= 7 and all(
        dim in (1, target) for dim, target in zip(tensor.shape, full_shape[-tensor.ndim:])
    ):
        return expand_to_rank(tensor, 7, 0)[:, :, :, 0, 0]
    if tensor.ndim <= 5 and all(dim in (1, target) for dim, target in zip(tensor.shape, h_shape)):
        return expand_to_rank(tensor, 5, -1)
    # An [A,S,F] array is a compact antenna grid. Padding it directly to
    # seven axes would put A on the stream axis and silently discard A > 0.
    if tensor.ndim <= 5 and all(
        dim in (1, target) for dim, target in zip(tensor.shape, h_shape[-tensor.ndim:])
    ):
        return expand_to_rank(tensor, 5, 0)
    raise ValueError(f"err_var shape {tuple(tensor.shape)} is incompatible with channel shape {full_shape}.")


def _qam_pam_tables(num_bits_per_symbol: int, precision: str, dtype: torch.dtype, device):
    """Extract exact 1D PAM constellation coordinates and bit masks for square Gray QAM."""
    if (
        isinstance(num_bits_per_symbol, (bool, np.bool_))
        or not isinstance(num_bits_per_symbol, (int, np.integer))
        or int(num_bits_per_symbol) <= 0
        or int(num_bits_per_symbol) % 2 != 0
    ):
        raise ValueError(f"Expected positive even integer QAM bits per symbol, got {num_bits_per_symbol!r}")
    num_bits_per_symbol = int(num_bits_per_symbol)
    bits_per_axis = num_bits_per_symbol // 2
    n_pam = 1 << bits_per_axis
    pts = Constellation("qam", num_bits_per_symbol, precision=precision, device=device).points
    # Sionna's qam() maps even bits b[0::2] to real (I) and odd bits b[1::2] to imag (Q).
    # Picking constellation entries whose odd bits are 0 recovers the exact 1D PAM levels.
    idx_i = []
    for p in range(n_pam):
        full = 0
        for j in range(bits_per_axis):
            bit = (p >> (bits_per_axis - 1 - j)) & 1
            full |= bit << (2 * (bits_per_axis - 1 - j) + 1)
        idx_i.append(full)
    pam_points = pts[idx_i].real.to(dtype=dtype, device=device)
    idx0 = []
    idx1 = []
    for j in range(bits_per_axis):
        mask = 1 << (bits_per_axis - 1 - j)
        idx0.append([p for p in range(n_pam) if not (p & mask)])
        idx1.append([p for p in range(n_pam) if (p & mask)])
    return (
        pam_points,
        torch.tensor(idx0, dtype=torch.long, device=device),
        torch.tensor(idx1, dtype=torch.long, device=device),
    )


class RankOneDetector(Block):
    """Match Sionna's linear detector without forming receive covariance matrices."""

    def __init__(self, resource_grid, num_bits_per_symbol, *, precision):
        super().__init__(precision=precision, device=resource_grid.device)
        full_mask = resource_grid.pilot_pattern.mask
        if full_mask.shape[:2] != (1, 1):
            raise ValueError(
                f"RankOneDetector requires num_tx=1 and num_streams_per_tx=1, got {tuple(full_mask.shape[:2])}."
            )
        mask = full_mask[0, 0]
        self.register_buffer("_data_indices", torch.nonzero(mask.flatten() == 0).flatten())
        self._num_data_symbols = int(self._data_indices.numel())
        row_has_data = (mask == 0).any(dim=1)
        row_all_data = (mask == 0).all(dim=1)
        self._all_symbols_full = bool(torch.equal(row_has_data, row_all_data))
        if self._all_symbols_full:
            self.register_buffer("_data_symbols", torch.nonzero(row_all_data).flatten())
        else:
            self._data_symbols = None

        self._remove_nulls = RemoveNulledSubcarriers(resource_grid, precision=precision, device=self.device)
        eff_sc = np.asarray(resource_grid.effective_subcarrier_ind)
        self._expected_y_tail = (int(resource_grid.num_ofdm_symbols), int(resource_grid.fft_size))
        self._expected_h_tail = (1, 1, int(resource_grid.num_ofdm_symbols), int(eff_sc.size))
        self._has_null_subcarriers = not np.array_equal(
            eff_sc, np.arange(resource_grid.fft_size),
        )

        if (
            isinstance(num_bits_per_symbol, (bool, np.bool_))
            or not isinstance(num_bits_per_symbol, (int, np.integer))
        ):
            raise ValueError(f"Expected positive even integer QAM bits per symbol, got {num_bits_per_symbol!r}")
        self._num_bits_per_symbol = int(num_bits_per_symbol)
        pam_points, pam_idx0, pam_idx1 = _qam_pam_tables(
            self._num_bits_per_symbol, precision, self.dtype, self.device,
        )
        self.register_buffer("_pam_points", pam_points)
        self.register_buffer("_pam_idx0", pam_idx0)
        self.register_buffer("_pam_idx1", pam_idx1)
        self._qpsk_scale = float(-4.0 * pam_points[0].item())

        # Keep effective variance above the overflow margin of the max-log demapper
        # while staying far below any physical SNR variance.
        finfo = torch.finfo(self.dtype)
        self._min_eff_var = float(finfo.eps) ** 3
        self._no_threshold = float(finfo.tiny)
        self._max_val = float(finfo.max)
        self._min_safe_y = float(finfo.tiny) * 1e4
        self._sqrt_max = float(finfo.max) ** 0.5

    def _demap_1d(self, sym_r: torch.Tensor, sym_i: torch.Tensor, eff_var: torch.Tensor) -> torch.Tensor:
        """Exact separable 1D PAM max-log demapper matching Sionna's 2D QAM Demapper."""
        no_safe = eff_var.clamp_min(self._no_threshold)
        if self._num_bits_per_symbol == 2:
            llr_i = (self._qpsk_scale * sym_r) / no_safe
            llr_q = (self._qpsk_scale * sym_i) / no_safe
            return torch.stack((llr_i, llr_q), dim=-1).flatten(-2)

        iq = torch.stack((sym_r, sym_i), dim=-1)  # [..., N, 2]
        diff = iq.unsqueeze(-1) - self._pam_points  # [..., N, 2, n_pam]
        d2 = diff * diff
        d0 = d2[..., self._pam_idx0].amin(dim=-1)  # [..., N, 2, k]
        d1 = d2[..., self._pam_idx1].amin(dim=-1)  # [..., N, 2, k]
        llr = (d0 - d1) / no_safe.unsqueeze(-1).unsqueeze(-1)
        return llr.transpose(-2, -1).reshape(*sym_r.shape[:-1], sym_r.shape[-1] * self._num_bits_per_symbol)

    def call(self, y, h_hat, err_var, no):
        if y.ndim != 5 or y.shape[3:] != self._expected_y_tail:
            raise ValueError(
                f"RankOneDetector requires 5D y with trailing shape {self._expected_y_tail}, got shape {tuple(y.shape)}."
            )
        if h_hat.ndim != 7 or h_hat.shape[:3] != y.shape[:3] or h_hat.shape[3:] != self._expected_h_tail:
            raise ValueError(
                f"RankOneDetector requires 7D h_hat matching y[:3] and trailing shape {self._expected_h_tail}, "
                f"got shape {tuple(h_hat.shape)}."
            )
        compiling = torch.compiler.is_compiling()
        h = h_hat[:, :, :, 0, 0]
        estimate_variance = _align_err_var(err_var, h.shape, self.dtype, y.device, compiling=compiling)
        noise = _checked_real_nonneg_tensor(no, "no", self.dtype, y.device, compiling=compiling)
        if noise.ndim > 5 or any(dim not in (1, target) for dim, target in zip(noise.shape, h.shape)):
            raise ValueError(f"no shape {tuple(noise.shape)} is incompatible with channel shape {tuple(h.shape)}.")
        noise = expand_to_rank(noise, 5, -1)
        if y.numel() == 0 or self._num_data_symbols == 0:
            return y.real.new_empty(
                (y.shape[0], y.shape[1], 1, self._num_data_symbols * self._num_bits_per_symbol),
                dtype=self.dtype,
            )
        if self._has_null_subcarriers:
            y = self._remove_nulls(y)
        if self._all_symbols_full:
            y = y.index_select(-2, self._data_symbols)
            h = h.index_select(-2, self._data_symbols)
            if estimate_variance.ndim >= 4 and estimate_variance.shape[-2] > 1:
                estimate_variance = estimate_variance.index_select(-2, self._data_symbols)
            if noise.shape[-2] > 1:
                noise = noise.index_select(-2, self._data_symbols)
        variance = noise + estimate_variance

        h_real, h_imag = h.real, h.imag
        y_real, y_imag = y.real, y.imag

        if variance.shape[2] == 1:
            # Uniform noise+CSI variance across all RX antennas: r == 1 on all active
            # antennas whenever variance is finite, avoiding per-antenna weighting copies.
            var_2d = variance.squeeze(2)
            valid_var = torch.isfinite(var_2d) & (var_2d >= 0)
            h_scale = h_real.abs().maximum(h_imag.abs()).amax(dim=2, keepdim=True)
            has_signal = h_scale > 0
            safe_h_scale = torch.where(has_signal, h_scale, torch.ones_like(h_scale))
            # Where has_signal is False, h_real == h_imag == 0 so dividing by 1 yields 0 directly.
            ur = h_real / safe_h_scale
            ui = h_imag / safe_h_scale
            norm_gain = (ur * ur + ui * ui).sum(dim=2)
            has_gain = has_signal.squeeze(2) & (norm_gain > 0) & valid_var
            safe_gain = torch.where(has_gain, norm_gain, torch.ones_like(norm_gain))
            h_scale_2d = safe_h_scale.squeeze(2)

            safe_var = torch.where(valid_var, var_2d, torch.zeros_like(var_2d))
            inv_snr_amp = (safe_var.sqrt() / h_scale_2d) / safe_gain.sqrt()
            effective_variance = torch.where(
                has_gain,
                (inv_snr_amp * inv_snr_amp).clamp_min(self._min_eff_var),
                torch.full_like(norm_gain, float("inf")),
            )

            # Guard u^* y at extreme magnitudes. Only lazy conjugate views need
            # to be materialized before viewing the real and imaginary parts.
            y_real_view = torch.view_as_real(y.resolve_conj())
            max_safe_y = self._max_val / (4.0 * y.shape[2])
            if y.shape[0] == 1 and y.shape[1] == 1:
                y_min, y_max = y_real_view.aminmax()
                y_peak = y_max.abs().maximum(y_min.abs())
                need_down = torch.isfinite(y_peak) & (y_peak > max_safe_y)
                need_up = (y_peak > 0) & (y_peak < self._min_safe_y)
                y_shift = torch.where(
                    need_down,
                    y_peak / max_safe_y,
                    torch.where(need_up, y_peak / self._min_safe_y, torch.ones_like(y_peak)),
                )
                inv_shift = 1.0 / y_shift
                ur = ur * inv_shift
                ui = ui * inv_shift
                y_scale_2d = y_shift
            else:
                y_min, y_max = y_real_view.flatten(2).aminmax(dim=-1)
                y_peak = y_max.abs().maximum(y_min.abs())
                need_down = torch.isfinite(y_peak) & (y_peak > max_safe_y)
                need_up = (y_peak > 0) & (y_peak < self._min_safe_y)
                y_shift = torch.where(
                    need_down,
                    y_peak / max_safe_y,
                    torch.where(need_up, y_peak / self._min_safe_y, torch.ones_like(y_peak)),
                )
                inv_shift = (1.0 / y_shift)[:, :, None, None, None]
                ur = ur * inv_shift
                ui = ui * inv_shift
                y_scale_2d = y_shift[:, :, None, None]
            proj_r = (ur * y_real + ui * y_imag).sum(dim=2) / safe_gain
            proj_i = (ur * y_imag - ui * y_real).sum(dim=2) / safe_gain
        else:
            # General per-antenna diagonal C: rescale antenna variances by their minimum
            # positive active value and normalize weighted channel/signal amplitudes.
            active = (h_real != 0) | (h_imag != 0)
            valid_ant_var = torch.isfinite(variance) & (variance >= 0)
            zero_var = variance == 0
            active_zero = zero_var & active
            use_mrc = active_zero.any(dim=2, keepdim=True)
            pos_var = torch.where(
                zero_var | ~active | ~valid_ant_var,
                torch.full_like(active_zero, float("inf"), dtype=self.dtype),
                variance,
            )
            scale = pos_var.amin(dim=2, keepdim=True)
            finite_scale = torch.isfinite(scale)
            valid_pos = ~zero_var & active & finite_scale & valid_ant_var
            safe_pos_var = torch.where(valid_pos, variance, torch.ones_like(active_zero, dtype=self.dtype))
            safe_scale = torch.where(finite_scale, scale, torch.zeros_like(scale))
            lmmse_r = torch.where(
                valid_pos,
                safe_scale.sqrt() / safe_pos_var.sqrt(),
                torch.zeros_like(active_zero, dtype=self.dtype),
            )
            r = torch.where(use_mrc, active_zero.to(dtype=self.dtype), lmmse_r)
            eff_scale = torch.where(use_mrc, torch.zeros_like(scale), scale).squeeze(2)

            r_pos = r > 0
            hr = torch.where(r_pos, h_real, torch.zeros_like(h_real)) * r
            hi = torch.where(r_pos, h_imag, torch.zeros_like(h_imag)) * r
            h_scale = hr.abs().maximum(hi.abs()).amax(dim=2, keepdim=True)
            has_signal = h_scale > 0
            safe_h_scale = torch.where(has_signal, h_scale, torch.ones_like(h_scale))
            ur = torch.where(has_signal, hr / safe_h_scale, torch.zeros_like(hr))
            ui = torch.where(has_signal, hi / safe_h_scale, torch.zeros_like(hi))
            norm_gain = (ur * ur + ui * ui).sum(dim=2)
            has_gain = has_signal.squeeze(2) & (norm_gain > 0)
            safe_gain = torch.where(has_gain, norm_gain, torch.ones_like(norm_gain))
            h_scale_2d = safe_h_scale.squeeze(2)

            inv_snr_amp = (eff_scale.sqrt() / h_scale_2d) / safe_gain.sqrt()
            effective_variance = torch.where(
                has_gain,
                (inv_snr_amp * inv_snr_amp).clamp_min(self._min_eff_var),
                torch.full_like(norm_gain, float("inf")),
            )

            yr = torch.where(r_pos, y_real, torch.zeros_like(y_real)) * r
            yi = torch.where(r_pos, y_imag, torch.zeros_like(y_imag)) * r
            y_scale = yr.abs().maximum(yi.abs()).amax(dim=2, keepdim=True)
            has_y = y_scale > 0
            safe_y_scale = torch.where(has_y, y_scale, torch.ones_like(y_scale))
            vr = torch.where(has_y, yr / safe_y_scale, torch.zeros_like(yr))
            vi = torch.where(has_y, yi / safe_y_scale, torch.zeros_like(yi))
            proj_r = (ur * vr + ui * vi).sum(dim=2) / safe_gain
            proj_i = (ur * vi - ui * vr).sum(dim=2) / safe_gain
            y_scale_2d = y_scale.squeeze(2)

        proj_scale = proj_r.abs().maximum(proj_i.abs())
        has_proj = proj_scale > 0
        safe_proj_scale = torch.where(has_proj, proj_scale, torch.ones_like(proj_scale))
        p_unit_r = torch.where(has_proj, proj_r / safe_proj_scale, torch.zeros_like(proj_r))
        p_unit_i = torch.where(has_proj, proj_i / safe_proj_scale, torch.zeros_like(proj_i))

        yh_ratio = y_scale_2d / h_scale_2d
        raw_sym_scale = torch.where(
            torch.isfinite(yh_ratio),
            proj_scale * yh_ratio,
            (proj_scale * y_scale_2d) / h_scale_2d,
        )
        valid = has_gain & has_proj & torch.isfinite(effective_variance)
        max_sym = (0.25 * self._sqrt_max) * effective_variance.clamp_max(1.0).sqrt()
        sym_scale = torch.where(valid, raw_sym_scale.clamp_max(max_sym), torch.zeros_like(raw_sym_scale))
        sym_r = p_unit_r * sym_scale
        sym_i = p_unit_i * sym_scale

        # [batch, 1, 1, data symbols], with the same RE ordering as PUSCH mapping.
        if self._all_symbols_full:
            sym_r = flatten_last_dims(sym_r)
            sym_i = flatten_last_dims(sym_i)
            effective_variance = flatten_last_dims(effective_variance)
        else:
            sym_r = flatten_last_dims(sym_r).index_select(-1, self._data_indices)
            sym_i = flatten_last_dims(sym_i).index_select(-1, self._data_indices)
            effective_variance = flatten_last_dims(effective_variance).index_select(-1, self._data_indices)
        return self._demap_1d(sym_r[:, :, None], sym_i[:, :, None], effective_variance[:, :, None])
