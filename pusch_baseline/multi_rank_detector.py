"""Diagonal-covariance multi-rank LMMSE detector for single-UE PUSCH links."""

from __future__ import annotations

import numpy as np
import torch
from sionna.phy import Block
from sionna.phy.ofdm import RemoveNulledSubcarriers
from sionna.phy.utils import expand_to_rank, flatten_last_dims

from .rank_one_detector import _checked_real_nonneg_tensor, _qam_pam_tables


def _sum_err_var_over_streams(
    err_var,
    h_shape: tuple[int, ...],
    dtype: torch.dtype,
    device,
    *,
    compiling: bool = False,
) -> torch.Tensor:
    """Broadcast err_var like Sionna's OFDMDetector and sum over streams without RX expansion."""
    tensor = _checked_real_nonneg_tensor(err_var, "err_var", dtype, device, compiling=compiling)
    num_streams = h_shape[4]
    if tensor.ndim == 0:
        return (tensor * float(num_streams)).reshape(1, 1, 1, 1, 1)
    if tensor.ndim <= 7 and all(dim in (1, target) for dim, target in zip(tensor.shape, h_shape[-tensor.ndim:])):
        aligned = expand_to_rank(tensor, 7, 0)
        if aligned.shape[4] == num_streams:
            return aligned[:, :, :, 0].sum(dim=3)
        return aligned[:, :, :, 0, 0] * float(num_streams)
    compact_shape = (*h_shape[:3], *h_shape[5:])
    if tensor.ndim <= 5 and all(dim in (1, target) for dim, target in zip(tensor.shape, compact_shape)):
        return expand_to_rank(tensor, 5, -1) * float(num_streams)
    raise ValueError(f"err_var shape {tuple(tensor.shape)} is incompatible with channel shape {h_shape}.")


class MultiRankLmmseDetector(Block):
    """Unbiased single-UE LMMSE detector avoiding N_rx x N_rx covariance matrices.

    Matches Sionna's ``LinearDetector("lmmse", "bit", "maxlog")`` for single-UE
    PUSCH (diagonal thermal-noise plus CSI-error covariance) while extracting
    data REs before equalization and solving an ``L x L`` Gram system
    (``L = num_streams <= 4``) instead of an ``N_rx x N_rx`` Cholesky inversion.
    """

    def __init__(self, resource_grid, num_bits_per_symbol: int, *, precision: str):
        super().__init__(precision=precision, device=resource_grid.device)
        full_mask = resource_grid.pilot_pattern.mask
        if full_mask.ndim != 4 or full_mask.shape[0] != 1 or full_mask.shape[1] < 1:
            raise ValueError(
                f"MultiRankLmmseDetector requires num_tx=1 and num_streams>=1, got {tuple(full_mask.shape[:2])}."
            )
        mask = full_mask[0]  # [L, N_sym, N_eff_sc]
        self._num_streams = int(mask.shape[0])
        is_data = mask == 0
        self._shared_mask = bool(torch.equal(is_data, is_data[:1].expand_as(is_data)))

        if self._shared_mask:
            mask0 = is_data[0]
            data_indices = torch.nonzero(mask0.flatten()).flatten()
            self.register_buffer("_data_indices", data_indices)
            self._num_data_symbols = int(data_indices.numel())
            row_has_data = mask0.any(dim=1)
            row_all_data = mask0.all(dim=1)
            self._all_symbols_full = bool(torch.equal(row_has_data, row_all_data))
            if self._all_symbols_full:
                self.register_buffer("_data_symbols", torch.nonzero(row_all_data).flatten())
            else:
                self._data_symbols = None
            self._stream_gather = None
        else:
            union_mask = is_data.any(dim=0)
            union_indices = torch.nonzero(union_mask.flatten()).flatten()
            self.register_buffer("_data_indices", union_indices)
            self._all_symbols_full = False
            self._data_symbols = None
            num_data_symbols = int(resource_grid.pilot_pattern.num_data_symbols)
            self._num_data_symbols = num_data_symbols
            pos_in_union = torch.full(
                (union_mask.numel(),), -1, dtype=torch.long, device=union_mask.device,
            )
            pos_in_union[union_indices] = torch.arange(
                union_indices.numel(), dtype=torch.long, device=union_mask.device,
            )
            flat_mask = flatten_last_dims(mask)
            data_ind = torch.argsort(flat_mask, dim=-1, descending=False, stable=True)[..., :num_data_symbols]
            self.register_buffer("_stream_gather", pos_in_union[data_ind].to(device=self.device))

        self._remove_nulls = RemoveNulledSubcarriers(resource_grid, precision=precision, device=self.device)
        eff_sc = np.asarray(resource_grid.effective_subcarrier_ind)
        self._expected_y_tail = (int(resource_grid.num_ofdm_symbols), int(resource_grid.fft_size))
        self._expected_h_tail = (1, self._num_streams, int(resource_grid.num_ofdm_symbols), int(eff_sc.size))
        self._has_null_subcarriers = not np.array_equal(eff_sc, np.arange(resource_grid.fft_size))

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

        finfo = torch.finfo(self.dtype)
        self._min_eff_var = float(finfo.eps) ** 3
        self._no_threshold = float(finfo.tiny)
        self._sqrt_max = float(finfo.max) ** 0.5
        self.register_buffer(
            "_eye_l",
            torch.eye(self._num_streams, dtype=torch.complex128, device=self.device),
        )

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

    def _extract_grid_re(self, tensor: torch.Tensor, *, sym_dim: int, sc_dim: int) -> torch.Tensor:
        """Extract active data REs along (sym_dim, sc_dim), collapsing them into one axis."""
        if tensor.shape[sym_dim] == 1 and tensor.shape[sc_dim] == 1:
            return tensor.flatten(sym_dim, sc_dim)
        target_sc = self._expected_h_tail[3]
        if self._all_symbols_full:
            if tensor.shape[sym_dim] > 1:
                tensor = tensor.index_select(sym_dim, self._data_symbols)
            target_sym = int(self._data_symbols.shape[0])
            if tensor.shape[sym_dim] != target_sym or tensor.shape[sc_dim] != target_sc:
                shape = list(tensor.shape)
                shape[sym_dim] = target_sym
                shape[sc_dim] = target_sc
                tensor = tensor.expand(*shape)
            return tensor.flatten(sym_dim, sc_dim)
        target_sym = self._expected_y_tail[0]
        if tensor.shape[sym_dim] != target_sym or tensor.shape[sc_dim] != target_sc:
            shape = list(tensor.shape)
            shape[sym_dim] = target_sym
            shape[sc_dim] = target_sc
            tensor = tensor.expand(*shape)
        return tensor.flatten(sym_dim, sc_dim).index_select(sym_dim, self._data_indices)

    def _solve_gram_system(
        self,
        gram: torch.Tensor,
        rhs: torch.Tensor,
        sigma_bar_sq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve (K + sigma_bar^2 I) [P, z] = [I, rhs] in float64/complex128 for L x L systems."""
        l_dim = self._num_streams
        eye = self._eye_l
        reg = sigma_bar_sq.unsqueeze(-1).unsqueeze(-1)
        b_mat = gram + reg * eye
        # Ensure exact Hermitian symmetry before factorization.
        b_mat = 0.5 * (b_mat + b_mat.mH)

        if l_dim == 1:
            b00 = b_mat[..., 0, 0].real
            k00 = gram[..., 0, 0].real
            ok = b00 > 0.0
            safe_b00 = torch.where(ok, b00, torch.ones_like(b00))
            p_diag = torch.where(ok, 1.0 / safe_b00, torch.zeros_like(b00)).unsqueeze(-1)
            d_vec = torch.where(ok, k00 / safe_b00, torch.zeros_like(b00)).unsqueeze(-1)
            z_vec = torch.where(ok.unsqueeze(-1), rhs.squeeze(-1) / safe_b00.unsqueeze(-1), torch.zeros_like(rhs.squeeze(-1)))
            return d_vec, sigma_bar_sq.unsqueeze(-1) * p_diag, z_vec

        if l_dim == 2:
            b00 = b_mat[..., 0, 0].real
            b11 = b_mat[..., 1, 1].real
            b01 = b_mat[..., 0, 1]
            det = b00 * b11 - (b01.real * b01.real + b01.imag * b01.imag)
            # Only singular when sigma_bar == 0 and columns are collinear/zero.
            trace_scale = (gram[..., 0, 0].real + gram[..., 1, 1].real).clamp_min(1.0)
            fb_reg = 1e-12 * trace_scale
            need_fb = det <= 0.0
            eff_reg = torch.where(need_fb, sigma_bar_sq + fb_reg, sigma_bar_sq)
            b00_u = torch.where(need_fb, b00 + fb_reg, b00)
            b11_u = torch.where(need_fb, b11 + fb_reg, b11)
            det_u = b00_u * b11_u - (b01.real * b01.real + b01.imag * b01.imag)
            ok = det_u > 0.0
            inv_det = torch.where(ok, 1.0 / torch.where(ok, det_u, torch.ones_like(det_u)), torch.zeros_like(det_u))
            p00 = b11_u * inv_det
            p11 = b00_u * inv_det
            p01 = -b01 * inv_det
            k00 = gram[..., 0, 0].real
            k11 = gram[..., 1, 1].real
            k01 = gram[..., 0, 1]
            # d_l = Re((P K)_ll)
            cross = p01.real * k01.real + p01.imag * k01.imag
            d0 = p00 * k00 + cross
            d1 = p11 * k11 + cross
            d_vec = torch.stack((d0, d1), dim=-1)
            err_num = eff_reg.unsqueeze(-1) * torch.stack((p00, p11), dim=-1)
            r0 = rhs[..., 0, 0]
            r1 = rhs[..., 1, 0]
            z0 = p00 * r0 + p01 * r1
            z1 = p01.conj() * r0 + p11 * r1
            z_vec = torch.stack((z0, z1), dim=-1)
            return d_vec, err_num, z_vec

        # General L >= 3 (Rank 3, 4, ...): tiny L x L batched Cholesky in complex128.
        chol, info = torch.linalg.cholesky_ex(b_mat, check_errors=False)
        need_fb = info != 0
        trace_scale = torch.diagonal(gram, dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(1.0)
        fb_reg = 1e-12 * trace_scale
        eff_reg = torch.where(need_fb, sigma_bar_sq + fb_reg, sigma_bar_sq)
        if torch.compiler.is_compiling() or bool(need_fb.any()):
            b_fb = b_mat + fb_reg.unsqueeze(-1).unsqueeze(-1) * eye
            chol_fb, _ = torch.linalg.cholesky_ex(b_fb, check_errors=False)
            chol = torch.where(need_fb.unsqueeze(-1).unsqueeze(-1), chol_fb, chol)

        eye_exp = eye.expand(*b_mat.shape)
        rhs_all = torch.cat((eye_exp, rhs), dim=-1)  # [..., L, L + 1]
        y_tri = torch.linalg.solve_triangular(chol, rhs_all, upper=False)
        sol = torch.linalg.solve_triangular(chol.mH, y_tri, upper=True)
        p_mat = sol[..., :l_dim]
        z_vec = sol[..., l_dim]
        # d_l = Re(sum_j P_{lj} K_{jl}) = Re(sum_j P_{lj} K_{lj}^*) since K is Hermitian.
        d_vec = (p_mat.real * gram.real + p_mat.imag * gram.imag).sum(dim=-1)
        p_diag = torch.diagonal(p_mat, dim1=-2, dim2=-1).real
        err_num = eff_reg.unsqueeze(-1) * p_diag
        return d_vec, err_num, z_vec

    def call(self, y: torch.Tensor, h_hat: torch.Tensor, err_var, no) -> torch.Tensor:
        if y.ndim != 5 or y.shape[1] != 1 or y.shape[3:] != self._expected_y_tail:
            raise ValueError(
                f"MultiRankLmmseDetector requires 5D y with num_rx=1 and trailing shape {self._expected_y_tail}, "
                f"got shape {tuple(y.shape)}."
            )
        if h_hat.ndim != 7 or h_hat.shape[:3] != y.shape[:3] or h_hat.shape[3:] != self._expected_h_tail:
            raise ValueError(
                f"MultiRankLmmseDetector requires 7D h_hat matching y[:3] and trailing shape {self._expected_h_tail}, "
                f"got shape {tuple(h_hat.shape)}."
            )
        compiling = torch.compiler.is_compiling()
        h = h_hat[:, :, :, 0]  # [B, 1, M, L, N_sym, N_eff_sc]
        err_sum = _sum_err_var_over_streams(err_var, tuple(h_hat.shape), self.dtype, y.device, compiling=compiling)
        noise = _checked_real_nonneg_tensor(no, "no", self.dtype, y.device, compiling=compiling)
        compact_shape = (*h_hat.shape[:3], *h_hat.shape[5:])
        if noise.ndim > 5 or any(dim not in (1, target) for dim, target in zip(noise.shape, compact_shape)):
            raise ValueError(f"no shape {tuple(noise.shape)} is incompatible with channel shape {compact_shape}.")
        noise = expand_to_rank(noise, 5, -1)

        if y.numel() == 0:
            return y.real.new_empty(
                (y.shape[0], 1, self._num_streams, self._num_data_symbols * self._num_bits_per_symbol),
                dtype=self.dtype,
            )

        if self._has_null_subcarriers:
            y = self._remove_nulls(y)

        # Extract active data REs before any whitening or Gram computation.
        y_re = self._extract_grid_re(y, sym_dim=3, sc_dim=4).to(dtype=self.cdtype)  # [B, 1, M, N_re]
        h_re = self._extract_grid_re(h, sym_dim=4, sc_dim=5).to(dtype=self.cdtype)  # [B, 1, M, L, N_re]
        var_grid = noise + err_sum  # [B', 1, M', N_sym', N_sc']
        var_re = self._extract_grid_re(var_grid, sym_dim=3, sc_dim=4)  # [B', 1, M', N_re']

        # Put (M, L) last for batched BLAS GEMM: [B, 1, N_re, M, L] and [B, 1, N_re, M].
        h_mat = h_re.permute(0, 1, 4, 2, 3)
        y_vec = y_re.permute(0, 1, 3, 2)
        v_vec = var_re.permute(0, 1, 3, 2)  # [B', 1, N_re', M']

        if v_vec.shape[-1] == 1:
            # Uniform noise+CSI variance across all RX antennas.
            v_scalar = v_vec.squeeze(-1)  # [B', 1, N_re']
            valid_var = torch.isfinite(v_scalar) & (v_scalar >= 0.0)
            safe_var = torch.where(valid_var, v_scalar, torch.zeros_like(v_scalar))
            h_work = h_mat
            y_work = y_vec
        else:
            # Per-antenna diagonal variance: rescale by min active positive variance.
            active_ant = (h_mat.real != 0.0).any(dim=-1) | (h_mat.imag != 0.0).any(dim=-1)
            valid_ant_var = torch.isfinite(v_vec) & (v_vec >= 0.0)
            zero_var = v_vec == 0.0
            active_zero = zero_var & active_ant
            use_mrc = active_zero.any(dim=-1, keepdim=True)
            pos_var = torch.where(
                zero_var | ~active_ant | ~valid_ant_var,
                torch.full_like(active_zero, float("inf"), dtype=self.dtype),
                v_vec,
            )
            scale = pos_var.amin(dim=-1, keepdim=True)
            finite_scale = torch.isfinite(scale)
            valid_pos = ~zero_var & active_ant & finite_scale & valid_ant_var
            safe_pos_var = torch.where(valid_pos, v_vec, torch.ones_like(active_zero, dtype=self.dtype))
            safe_scale = torch.where(finite_scale, scale, torch.zeros_like(scale))
            lmmse_r = torch.where(
                valid_pos,
                safe_scale.sqrt() / safe_pos_var.sqrt(),
                torch.zeros_like(active_zero, dtype=self.dtype),
            )
            r = torch.where(use_mrc, active_zero.to(dtype=self.dtype), lmmse_r)
            valid_var = (use_mrc | finite_scale).squeeze(-1)
            safe_var = torch.where(use_mrc, torch.zeros_like(scale), safe_scale).squeeze(-1)
            h_work = h_mat * r.unsqueeze(-1)
            y_work = y_vec * r

        # Normalize H and y per RE into [-1, 1] before complex64 matmuls so K_U = U^H U
        # and m_U = U^H y_bar never overflow or underflow regardless of SNR or scale.
        h_scale = h_work.real.abs().maximum(h_work.imag.abs()).amax(dim=(-2, -1))  # [B, 1, N_re]
        has_channel = h_scale > 0.0
        safe_h_scale = torch.where(has_channel, h_scale, torch.ones_like(h_scale))
        u_mat = torch.complex(
            h_work.real / safe_h_scale.unsqueeze(-1).unsqueeze(-1),
            h_work.imag / safe_h_scale.unsqueeze(-1).unsqueeze(-1),
        )

        y_scale = y_work.real.abs().maximum(y_work.imag.abs()).amax(dim=-1)  # [B, 1, N_re]
        has_y = y_scale > 0.0
        safe_y_scale = torch.where(has_y, y_scale, torch.ones_like(y_scale))
        y_bar = torch.complex(
            y_work.real / safe_y_scale.unsqueeze(-1),
            y_work.imag / safe_y_scale.unsqueeze(-1),
        )

        # Batched O(M L^2) Gram and O(M L) matched filter — zero M x M matrices.
        gram_u = torch.matmul(u_mat.mH, u_mat).to(dtype=torch.complex128)  # [B, 1, N_re, L, L]
        rhs_u = torch.matmul(u_mat.mH, y_bar.unsqueeze(-1)).to(dtype=torch.complex128)  # [B, 1, N_re, L, 1]

        # Scale the tiny L x L system in float64 by beta = max(1, v / h_scale^2) so
        # K_s = K_U / beta and reg = alpha / beta stay bounded in [0, 1] without
        # float32 underflow at extreme negative SNRs.
        h_s64 = safe_h_scale.to(dtype=torch.float64)
        sigma64 = safe_var.to(dtype=torch.float64).sqrt()
        alpha = (sigma64 / h_s64).square()  # [B, 1, N_re]
        alpha_finite = torch.isfinite(alpha)
        safe_alpha = torch.where(alpha_finite, alpha, torch.zeros_like(alpha))
        beta = safe_alpha.clamp_min(1.0)
        inv_beta = 1.0 / beta
        gram_s = gram_u * inv_beta.unsqueeze(-1).unsqueeze(-1)
        rhs_s = rhs_u * inv_beta.unsqueeze(-1).unsqueeze(-1)
        reg = safe_alpha * inv_beta  # in [0, 1]

        d_vec, err_num, z_vec = self._solve_gram_system(gram_s, rhs_s, reg)

        # Unbiased symbol estimate and effective variance per stream (in float64 before cast).
        d_pos = d_vec.clamp_min(0.0)
        has_stream = (has_channel & valid_var & alpha_finite).unsqueeze(-1) & (d_pos > 0.0)
        safe_d = torch.where(has_stream, d_pos, torch.ones_like(d_pos))

        raw_eff_var = (err_num.clamp_min(0.0) / safe_d).to(dtype=self.dtype)
        eff_var = torch.where(
            has_stream,
            raw_eff_var.clamp_min(self._min_eff_var),
            torch.full_like(raw_eff_var, float("inf")),
        )

        # x_hat = (y_scale / h_scale) * (z_vec / d_vec), normalized before scaling
        # so extreme ratios never produce inf * 0 = NaN.
        z_mag = z_vec.real.abs().maximum(z_vec.imag.abs())
        has_z = torch.isfinite(z_mag) & (z_mag > 0.0)
        safe_z_mag = torch.where(has_z, z_mag, torch.ones_like(z_mag))
        z_unit_r = torch.where(has_z, z_vec.real / safe_z_mag, torch.zeros_like(z_mag))
        z_unit_i = torch.where(has_z, z_vec.imag / safe_z_mag, torch.zeros_like(z_mag))

        y_s64 = safe_y_scale.to(dtype=torch.float64).unsqueeze(-1)
        h_s64_u = h_s64.unsqueeze(-1)
        ratio_f64 = y_s64 / h_s64_u
        z_over_d = z_mag / safe_d
        raw_sym_scale = torch.where(
            torch.isfinite(ratio_f64),
            z_over_d * ratio_f64,
            (z_over_d * y_s64) / h_s64_u,
        )
        valid_sym = has_stream & has_y.unsqueeze(-1) & has_z & torch.isfinite(eff_var)
        max_sym = (0.25 * self._sqrt_max) * eff_var.clamp_max(1.0).sqrt().to(dtype=torch.float64)
        sym_scale = torch.where(valid_sym, raw_sym_scale.clamp_max(max_sym), torch.zeros_like(raw_sym_scale))
        sym_r = (z_unit_r * sym_scale).to(dtype=self.dtype)
        sym_i = (z_unit_i * sym_scale).to(dtype=self.dtype)

        # Transpose [B, 1, N_re, L] -> [B, 1, L, N_re].
        sym_r = sym_r.transpose(-2, -1)
        sym_i = sym_i.transpose(-2, -1)
        eff_var = eff_var.transpose(-2, -1)

        if not self._shared_mask:
            gather_idx = self._stream_gather.reshape(1, 1, self._num_streams, self._num_data_symbols).expand(
                sym_r.shape[0], 1, -1, -1,
            )
            sym_r = torch.gather(sym_r, -1, gather_idx)
            sym_i = torch.gather(sym_i, -1, gather_idx)
            eff_var = torch.gather(eff_var, -1, gather_idx)

        return self._demap_1d(sym_r, sym_i, eff_var)
