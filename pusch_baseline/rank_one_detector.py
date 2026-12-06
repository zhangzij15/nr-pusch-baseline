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
        self._min_eff_var = float(torch.finfo(self.dtype).eps) ** 3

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
        # C. Rescaling by the minimum positive antenna variance prevents
        # overflow at extreme SNR, and falls back to MRC when variance is zero.
        zero_var = variance == 0
        active_zero = zero_var & ((h.real != 0) | (h.imag != 0))
        use_mrc = active_zero.any(dim=2, keepdim=True)
        pos_var = torch.where(zero_var, torch.full_like(variance, float("inf")), variance)
        scale = pos_var.amin(dim=2, keepdim=True)
        finite_scale = torch.isfinite(scale)
        safe_pos_var = torch.where(zero_var, torch.ones_like(variance), variance)
        lmmse_inv_rel = torch.where(
            zero_var | ~finite_scale,
            torch.zeros_like(variance),
            scale / safe_pos_var,
        )
        inv_rel = torch.where(use_mrc, active_zero.to(dtype=variance.dtype), lmmse_inv_rel)
        eff_scale = torch.where(use_mrc, torch.zeros_like(scale), scale).squeeze(2)

        weights = h.conj() * inv_rel
        scaled_gain = (weights * h).real.sum(dim=2)
        scaled_num = (weights * y).sum(dim=2)
        has_signal = scaled_gain > 0
        safe_gain = torch.where(has_signal, scaled_gain, torch.ones_like(scaled_gain))
        symbols = torch.where(has_signal, scaled_num / safe_gain, torch.zeros_like(scaled_num))
        effective_variance = torch.where(
            has_signal,
            (eff_scale / safe_gain).clamp_min(self._min_eff_var),
            torch.full_like(scaled_gain, float("inf")),
        )

        # [batch, 1, 1, data symbols], with the same RE ordering as PUSCH mapping.
        symbols = flatten_last_dims(symbols).index_select(-1, self._data_indices)
        effective_variance = flatten_last_dims(effective_variance).index_select(-1, self._data_indices)
        return self._demapper(symbols[:, :, None], effective_variance[:, :, None])
