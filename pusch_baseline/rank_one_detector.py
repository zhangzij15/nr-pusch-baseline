"""Unbiased Rank 1 LMMSE detection for the single-UE PUSCH link."""

import torch
from sionna.phy import Block
from sionna.phy.mapping import Demapper
from sionna.phy.ofdm import RemoveNulledSubcarriers
from sionna.phy.utils import expand_to_rank, flatten_last_dims


def _align_err_var(err_var, h_shape, dtype, device):
    """Align scalar, 7D [B,1,A,1,1,S,F], 6D broadcast, or <=5D err_var to h_shape."""
    tensor = (
        err_var.to(dtype=dtype, device=device)
        if isinstance(err_var, torch.Tensor)
        else torch.as_tensor(err_var, dtype=dtype, device=device)
    )
    if tensor.ndim == 0:
        return tensor
    if tensor.ndim == 7:
        return tensor[:, :, :, 0, 0]
    if tensor.ndim <= 5 and all(dim in (1, target) for dim, target in zip(tensor.shape, h_shape)):
        return expand_to_rank(tensor, 5, -1)
    return expand_to_rank(tensor, 7, 0)[:, :, :, 0, 0]


class RankOneDetector(Block):
    """Match Sionna's linear detector without forming receive covariance matrices."""

    def __init__(self, resource_grid, num_bits_per_symbol, *, precision):
        super().__init__(precision=precision, device=resource_grid.device)
        mask = resource_grid.pilot_pattern.mask[0, 0]
        self.register_buffer("_data_indices", torch.nonzero(mask.flatten() == 0).flatten())
        self._remove_nulls = RemoveNulledSubcarriers(resource_grid, precision=precision, device=self.device)
        self._demapper = Demapper("maxlog", "qam", num_bits_per_symbol, precision=precision, device=self.device)
        # Keep effective variance above the overflow margin of the max-log demapper
        # while staying far below any physical SNR variance.
        finfo = torch.finfo(self.dtype)
        self._min_eff_var = float(finfo.eps) ** 3
        self._sqrt_max = float(finfo.max) ** 0.5

    def call(self, y, h_hat, err_var, no):
        y = self._remove_nulls(y)
        h = h_hat[:, :, :, 0, 0]
        estimate_variance = _align_err_var(err_var, h.shape, self.dtype, y.device)
        noise = (
            no.to(dtype=self.dtype, device=y.device)
            if isinstance(no, torch.Tensor)
            else torch.as_tensor(no, dtype=self.dtype, device=y.device)
        )
        variance = expand_to_rank(noise, 5, -1) + estimate_variance

        # A single desired stream and independent receive errors give diagonal
        # C. Rescaling antenna variances by their minimum positive active value
        # and normalizing weighted channel/signal amplitudes prevents subnormal
        # underflow and overflow in |h|^2, h^* y, and the max-log demapper.
        h_real, h_imag = h.real, h.imag
        y_real, y_imag = y.real, y.imag
        active = (h_real != 0) | (h_imag != 0)
        zero_var = variance == 0
        active_zero = zero_var & active
        use_mrc = active_zero.any(dim=2, keepdim=True)
        pos_var = torch.where(
            zero_var | ~active,
            torch.full_like(active_zero, float("inf"), dtype=self.dtype),
            variance,
        )
        scale = pos_var.amin(dim=2, keepdim=True)
        finite_scale = torch.isfinite(scale)
        valid_pos = ~zero_var & active & finite_scale & torch.isfinite(variance)
        safe_pos_var = torch.where(valid_pos, variance, torch.ones_like(active_zero, dtype=self.dtype))
        safe_scale = torch.where(finite_scale, scale, torch.zeros_like(scale))
        lmmse_r = torch.where(
            valid_pos,
            safe_scale.sqrt() / safe_pos_var.sqrt(),
            torch.zeros_like(active_zero, dtype=self.dtype),
        )
        r = torch.where(use_mrc, active_zero.to(dtype=self.dtype), lmmse_r)
        eff_scale = torch.where(use_mrc, torch.zeros_like(scale), scale).squeeze(2)

        hr = h_real * r
        hi = h_imag * r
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

        yr = y_real * r
        yi = y_imag * r
        y_scale = yr.abs().maximum(yi.abs()).amax(dim=2, keepdim=True)
        has_y = y_scale > 0
        safe_y_scale = torch.where(has_y, y_scale, torch.ones_like(y_scale))
        vr = torch.where(has_y, yr / safe_y_scale, torch.zeros_like(yr))
        vi = torch.where(has_y, yi / safe_y_scale, torch.zeros_like(yi))
        proj_r = (ur * vr + ui * vi).sum(dim=2) / safe_gain
        proj_i = (ur * vi - ui * vr).sum(dim=2) / safe_gain

        proj_scale = proj_r.abs().maximum(proj_i.abs())
        has_proj = proj_scale > 0
        safe_proj_scale = torch.where(has_proj, proj_scale, torch.ones_like(proj_scale))
        p_unit_r = torch.where(has_proj, proj_r / safe_proj_scale, torch.zeros_like(proj_r))
        p_unit_i = torch.where(has_proj, proj_i / safe_proj_scale, torch.zeros_like(proj_i))

        y_scale_2d = y_scale.squeeze(2)
        yh_ratio = y_scale_2d / h_scale_2d
        raw_sym_scale = torch.where(
            torch.isfinite(yh_ratio),
            proj_scale * yh_ratio,
            (proj_scale * y_scale_2d) / h_scale_2d,
        )
        valid = has_gain & has_y.squeeze(2) & has_proj & torch.isfinite(effective_variance)
        max_sym = (0.25 * self._sqrt_max) * effective_variance.clamp_max(1.0).sqrt()
        sym_scale = torch.where(valid, raw_sym_scale.clamp_max(max_sym), torch.zeros_like(raw_sym_scale))
        symbols = torch.complex(p_unit_r * sym_scale, p_unit_i * sym_scale)

        # [batch, 1, 1, data symbols], with the same RE ordering as PUSCH mapping.
        symbols = flatten_last_dims(symbols).index_select(-1, self._data_indices)
        effective_variance = flatten_last_dims(effective_variance).index_select(-1, self._data_indices)
        return self._demapper(symbols[:, :, None], effective_variance[:, :, None])
