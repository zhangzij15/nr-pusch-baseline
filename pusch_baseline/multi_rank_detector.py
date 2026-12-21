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


def _hermitian_eigh_jacobi(a: torch.Tensor, *, n_sweeps: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch vectorized Hermitian eigensolver in float64/complex128 for L <= 4.

    Avoids CUDA cuSOLVER batched-eigh workspace blowup (~536 KB/matrix) while
    staying exact to ~1e-15 across rank-deficient and subnormal inputs and
    remaining torch.compile(fullgraph=True) compatible.
    """
    l_dim = a.shape[-1]
    batch_shape = a.shape[:-2]
    is_complex = a.is_complex()
    out_rdtype = a.real.dtype if is_complex else a.dtype
    out_cdtype = a.dtype if is_complex else torch.complex128
    a128 = a.to(dtype=torch.complex128)
    a_herm = 0.5 * a128 + 0.5 * a128.mH
    if l_dim == 1:
        vals1 = a_herm[..., 0, 0].real.unsqueeze(-1).to(dtype=out_rdtype)
        return vals1, torch.ones_like(a)

    # Prescale each matrix into [-1, 1] so subnormal/huge scales never lose
    # eigenvector orthogonality or overflow intermediate products.
    a_flat = a_herm.reshape(-1, l_dim, l_dim)
    a_scale = a_flat.real.abs().maximum(a_flat.imag.abs()).amax(dim=(-2, -1))
    has_scale = a_scale > 0.0
    safe_scale = torch.where(has_scale, a_scale, torch.ones_like(a_scale))
    a_unit = torch.complex(
        a_flat.real / safe_scale.unsqueeze(-1).unsqueeze(-1),
        a_flat.imag / safe_scale.unsqueeze(-1).unsqueeze(-1),
    )

    if l_dim == 2:
        a00 = a_unit[:, 0, 0].real
        a11 = a_unit[:, 1, 1].real
        b = a_unit[:, 0, 1]
        m = 0.5 * (a00 + a11)
        delta = 0.5 * (a00 - a11)
        r_raw = torch.hypot(b.real, b.imag)
        pos_r = r_raw > 1e-30
        r = torch.where(pos_r, r_raw, torch.zeros_like(r_raw))
        h = torch.hypot(delta, r)
        lam0 = m - h
        lam1 = m + h
        safe_r = torch.where(pos_r, r, torch.ones_like(r))
        ph_r = torch.where(pos_r, b.real / safe_r, torch.ones_like(r))
        ph_i = torch.where(pos_r, -b.imag / safe_r, torch.zeros_like(r))
        pos_h = h > 0.0
        safe_2h = torch.where(pos_h, 2.0 * h, torch.ones_like(h))
        sum_hd = h + delta.abs()
        big = torch.sqrt(torch.where(pos_h, sum_hd / safe_2h, torch.ones_like(h)))
        small = torch.where(pos_h, (r / safe_2h) / big, torch.zeros_like(r))
        ge = delta >= 0.0
        c1 = torch.where(ge, big, small)
        s1 = torch.where(ge, small, big)
        z = torch.zeros_like(c1)
        row0 = torch.stack((torch.complex(-s1, z), torch.complex(c1, z)), dim=-1)
        row1 = torch.stack((torch.complex(c1 * ph_r, c1 * ph_i), torch.complex(s1 * ph_r, s1 * ph_i)), dim=-1)
        vecs = torch.stack((row0, row1), dim=-2)
        vals = torch.stack((lam0, lam1), dim=-1) * torch.where(has_scale, a_scale, torch.zeros_like(a_scale)).unsqueeze(-1)
        out_vecs = vecs.to(dtype=out_cdtype) if is_complex else vecs.real.to(dtype=out_rdtype)
        return vals.to(dtype=out_rdtype).reshape(*batch_shape, 2), out_vecs.reshape(*batch_shape, 2, 2)

    n = a_unit.shape[0]
    dev = a.device
    eye = torch.eye(l_dim, dtype=torch.complex128, device=dev)
    d = [a_unit[:, i, i].real for i in range(l_dim)]
    off = {(p, q): a_unit[:, p, q] for p in range(l_dim) for q in range(p + 1, l_dim)}
    v = [eye[:, i].unsqueeze(0).expand(n, l_dim).contiguous() for i in range(l_dim)]
    zeros_c = torch.zeros(n, dtype=torch.complex128, device=dev)

    if l_dim == 3:
        ones = torch.ones(n, dtype=torch.float64, device=dev)
        for _ in range(n_sweeps):
            for p, q in ((0, 1), (0, 2), (1, 2)):
                b = off[(p, q)]
                r = torch.hypot(b.real, b.imag)
                active = r > 1e-30
                safe_r = torch.where(active, r, ones)
                delta = 0.5 * (d[q] - d[p])
                h = torch.hypot(delta, r)
                t = torch.where(
                    active,
                    -torch.copysign(r, delta) / torch.where(active, delta.abs() + h, ones),
                    0.0,
                )
                c = torch.rsqrt(1.0 + t * t)
                s_r = c * t
                s = torch.complex((b.real / safe_r) * s_r, -(b.imag / safe_r) * s_r)
                sc = s.conj()
                tr = t * r
                d[p] = d[p] + tr
                d[q] = d[q] - tr
                off[(p, q)] = zeros_c
                k = 3 - p - q
                akp = off[(k, p)] if k < p else off[(p, k)].conj()
                akq = off[(k, q)] if k < q else off[(q, k)].conj()
                np_k = c * akp + s * akq
                nq_k = c * akq - sc * akp
                if k < p:
                    off[(k, p)] = np_k
                else:
                    off[(p, k)] = np_k.conj()
                if k < q:
                    off[(k, q)] = nq_k
                else:
                    off[(q, k)] = nq_k.conj()
                vp, vq = v[p], v[q]
                cu, su, scu = c.unsqueeze(-1), s.unsqueeze(-1), sc.unsqueeze(-1)
                v[p] = cu * vp + su * vq
                v[q] = cu * vq - scu * vp
    elif l_dim == 4:
        ones2 = torch.ones((n, 2), dtype=torch.float64, device=dev)
        pairings = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
        for _ in range(n_sweeps):
            for p0, q0, p1, q1 in pairings:
                b2 = torch.stack((off[(p0, q0)], off[(p1, q1)]), dim=-1)
                dp2 = torch.stack((d[p0], d[p1]), dim=-1)
                dq2 = torch.stack((d[q0], d[q1]), dim=-1)
                r2 = torch.hypot(b2.real, b2.imag)
                act2 = r2 > 1e-30
                safe_r2 = torch.where(act2, r2, ones2)
                delta2 = 0.5 * (dq2 - dp2)
                h2 = torch.hypot(delta2, r2)
                t2 = torch.where(
                    act2,
                    -torch.copysign(r2, delta2) / torch.where(act2, delta2.abs() + h2, ones2),
                    0.0,
                )
                c2 = torch.rsqrt(1.0 + t2 * t2)
                sr2 = c2 * t2
                s2 = torch.complex((b2.real / safe_r2) * sr2, -(b2.imag / safe_r2) * sr2)
                sc2 = s2.conj()
                tr2 = t2 * r2
                d[p0] = d[p0] + tr2[:, 0]
                d[q0] = d[q0] - tr2[:, 0]
                d[p1] = d[p1] + tr2[:, 1]
                d[q1] = d[q1] - tr2[:, 1]
                off[(p0, q0)] = zeros_c
                off[(p1, q1)] = zeros_c

                x00 = off[(p0, p1)] if p0 < p1 else off[(p1, p0)].conj()
                x01 = off[(p0, q1)] if p0 < q1 else off[(q1, p0)].conj()
                x10 = off[(q0, p1)] if q0 < p1 else off[(p1, q0)].conj()
                x11 = off[(q0, q1)] if q0 < q1 else off[(q1, q0)].conj()
                c0, c1 = c2[:, 0:1], c2[:, 1:2]
                s0, s1 = s2[:, 0:1], s2[:, 1:2]
                sc0, sc1 = sc2[:, 0:1], sc2[:, 1:2]
                col_p1 = torch.stack((x00, x10), dim=-1)
                col_q1 = torch.stack((x01, x11), dim=-1)
                y_p1 = c1 * col_p1 + s1 * col_q1
                y_q1 = c1 * col_q1 - sc1 * col_p1
                row_p0 = torch.stack((y_p1[:, 0], y_q1[:, 0]), dim=-1)
                row_q0 = torch.stack((y_p1[:, 1], y_q1[:, 1]), dim=-1)
                z_p0 = c0 * row_p0 + sc0 * row_q0
                z_q0 = c0 * row_q0 - s0 * row_p0
                for i_idx, j_idx, val in (
                    (p0, p1, z_p0[:, 0]),
                    (p0, q1, z_p0[:, 1]),
                    (q0, p1, z_q0[:, 0]),
                    (q0, q1, z_q0[:, 1]),
                ):
                    if i_idx < j_idx:
                        off[(i_idx, j_idx)] = val
                    else:
                        off[(j_idx, i_idx)] = val.conj()

                vp = torch.stack((v[p0], v[p1]), dim=-1)
                vq = torch.stack((v[q0], v[q1]), dim=-1)
                c2u, s2u, sc2u = c2.unsqueeze(1), s2.unsqueeze(1), sc2.unsqueeze(1)
                nvp = c2u * vp + s2u * vq
                nvq = c2u * vq - sc2u * vp
                v[p0], v[p1] = nvp[:, :, 0], nvp[:, :, 1]
                v[q0], v[q1] = nvq[:, :, 0], nvq[:, :, 1]
    else:
        raise ValueError(f"_hermitian_eigh_jacobi only supports L <= 4, got L={l_dim}.")

    scale_out = torch.where(has_scale, a_scale, torch.zeros_like(a_scale)).unsqueeze(-1)
    vals = torch.stack(d, dim=-1) * scale_out
    vecs = torch.stack(v, dim=-1)
    order = torch.argsort(vals, dim=-1)
    vals = torch.gather(vals, -1, order)
    vecs = torch.gather(vecs, -1, order.unsqueeze(-2).expand(-1, l_dim, -1))
    out_vecs = vecs.to(dtype=out_cdtype) if is_complex else vecs.real.to(dtype=out_rdtype)
    return vals.to(dtype=out_rdtype).reshape(*batch_shape, l_dim), out_vecs.reshape(*batch_shape, l_dim, l_dim)


def _hermitian_eigh(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Hermitian eigendecomposition avoiding CUDA cuSOLVER workspace blowup."""
    l_dim = a.shape[-1]
    if l_dim <= 2:
        return _hermitian_eigh_jacobi(a)
    if a.is_cuda:
        if l_dim <= 4:
            return _hermitian_eigh_jacobi(a)
        # Chunk L > 4 on CUDA so cuSOLVER workspace stays bounded.
        batch_shape = a.shape[:-2]
        a_flat = a.reshape(-1, l_dim, l_dim)
        n = a_flat.shape[0]
        if n <= 256:
            return torch.linalg.eigh(a)
        val_chunks = []
        vec_chunks = []
        for start in range(0, n, 256):
            ev, vec = torch.linalg.eigh(a_flat[start : start + 256])
            val_chunks.append(ev)
            vec_chunks.append(vec)
        return (
            torch.cat(val_chunks, dim=0).reshape(*batch_shape, l_dim),
            torch.cat(vec_chunks, dim=0).reshape(*batch_shape, l_dim, l_dim),
        )
    return torch.linalg.eigh(a)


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
        self._rank_rel_tol = 1e-11 if self.dtype == torch.float32 else 1e-12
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

    def _extract_grid_re(
        self,
        tensor: torch.Tensor,
        *,
        sym_dim: int,
        sc_dim: int,
        allow_broadcast: bool = False,
    ) -> torch.Tensor:
        """Extract active data REs along (sym_dim, sc_dim), collapsing them into one axis."""
        if allow_broadcast and tensor.shape[sym_dim] == 1 and tensor.shape[sc_dim] == 1:
            return tensor.flatten(sym_dim, sc_dim)
        target_sc = self._expected_h_tail[3]
        if self._all_symbols_full:
            if not allow_broadcast or tensor.shape[sym_dim] > 1:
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

    def _compute_gram_and_rhs(
        self,
        h_work: torch.Tensor,
        y_work: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize H and y per RE and form K_U = U^H U, m_U = U^H y_bar in complex128.

        Processes REs via bounded 3D bmm chunks (<= 4096 matrices/chunk) so peak
        complex128 memory stays small even for large batches at 256R without any
        M x M allocations or 5D matmul dispatch overhead.
        """
        h_scale = h_work.real.abs().maximum(h_work.imag.abs()).amax(dim=(-2, -1))  # [B, 1, N_re]
        has_channel = h_scale > 0.0
        safe_h_scale = torch.where(has_channel, h_scale, torch.ones_like(h_scale))

        y_scale = y_work.real.abs().maximum(y_work.imag.abs()).amax(dim=-1)  # [B, 1, N_re]
        has_y = y_scale > 0.0
        safe_y_scale = torch.where(has_y, y_scale, torch.ones_like(y_scale))

        b_dim, _, n_re, m_dim, l_dim = h_work.shape
        n_total = b_dim * n_re
        chunk_limit = 4096

        if n_total <= chunk_limit:
            u_flat = torch.complex(
                h_work.real / safe_h_scale.unsqueeze(-1).unsqueeze(-1),
                h_work.imag / safe_h_scale.unsqueeze(-1).unsqueeze(-1),
            ).to(dtype=torch.complex128).contiguous().reshape(n_total, m_dim, l_dim)
            y_flat = torch.complex(
                y_work.real / safe_y_scale.unsqueeze(-1),
                y_work.imag / safe_y_scale.unsqueeze(-1),
            ).to(dtype=torch.complex128).contiguous().reshape(n_total, m_dim, 1)
            gram_u = torch.bmm(u_flat.mH, u_flat).reshape(b_dim, 1, n_re, l_dim, l_dim)
            rhs_u = torch.bmm(u_flat.mH, y_flat).reshape(b_dim, 1, n_re, l_dim, 1)
            return gram_u, rhs_u, safe_h_scale, has_channel, safe_y_scale, has_y

        re_chunk = max(1, chunk_limit // max(1, b_dim))
        gram_chunks = []
        rhs_chunks = []
        for start in range(0, n_re, re_chunk):
            end = min(start + re_chunk, n_re)
            n_sub = b_dim * (end - start)
            h_c = h_work[:, :, start:end]
            sh_c = safe_h_scale[:, :, start:end].unsqueeze(-1).unsqueeze(-1)
            y_c = y_work[:, :, start:end]
            sy_c = safe_y_scale[:, :, start:end].unsqueeze(-1)
            u_c = torch.complex(
                h_c.real / sh_c,
                h_c.imag / sh_c,
            ).to(dtype=torch.complex128).contiguous().reshape(n_sub, m_dim, l_dim)
            y_c64 = torch.complex(
                y_c.real / sy_c,
                y_c.imag / sy_c,
            ).to(dtype=torch.complex128).contiguous().reshape(n_sub, m_dim, 1)
            gram_chunks.append(torch.bmm(u_c.mH, u_c).reshape(b_dim, 1, end - start, l_dim, l_dim))
            rhs_chunks.append(torch.bmm(u_c.mH, y_c64).reshape(b_dim, 1, end - start, l_dim, 1))
        gram_u = torch.cat(gram_chunks, dim=2)
        rhs_u = torch.cat(rhs_chunks, dim=2)
        return gram_u, rhs_u, safe_h_scale, has_channel, safe_y_scale, has_y

    def _solve_gram_eigh(
        self,
        gram: torch.Tensor,
        rhs: torch.Tensor,
        sigma_bar_sq: torch.Tensor,
        eig_tol: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Hermitian eigen-solver for singular or near-zero-noise L x L Gram systems."""
        safe_gram = torch.where(torch.isfinite(gram), gram, torch.zeros_like(gram))
        eigvals, eigvecs = _hermitian_eigh(safe_gram)
        active_eig = eigvals > eig_tol.unsqueeze(-1)
        lam = torch.where(active_eig, eigvals, torch.zeros_like(eigvals))
        reg_u = sigma_bar_sq.unsqueeze(-1)
        denom = lam + reg_u
        pos_denom = denom > 0.0
        safe_denom = torch.where(pos_denom, denom, torch.ones_like(denom))
        v_sq = eigvecs.real * eigvecs.real + eigvecs.imag * eigvecs.imag
        w_sig = torch.where(pos_denom, lam / safe_denom, torch.zeros_like(lam))
        w_err = torch.where(
            pos_denom,
            reg_u / safe_denom,
            (~active_eig).to(dtype=lam.dtype),
        )
        d_vec = (v_sq * w_sig.unsqueeze(-2)).sum(dim=-1)
        err_num = (v_sq * w_err.unsqueeze(-2)).sum(dim=-1)
        inv_denom = torch.where(active_eig & pos_denom, 1.0 / safe_denom, torch.zeros_like(lam))
        vh_rhs = torch.matmul(eigvecs.mH, rhs).squeeze(-1)
        z_vec = torch.matmul(eigvecs, (inv_denom * vh_rhs).unsqueeze(-1)).squeeze(-1)
        return d_vec, err_num, z_vec

    def _blend_gram_eigh_fallback(
        self,
        need_fb: torch.Tensor,
        gram: torch.Tensor,
        rhs: torch.Tensor,
        sigma_bar_sq: torch.Tensor,
        eig_tol: torch.Tensor,
        d_vec: torch.Tensor,
        err_num: torch.Tensor,
        z_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run exact Hermitian eigensolver only when any RE triggers the fallback."""
        if torch.compiler.is_compiling():
            def _run_fb(n_fb, g, r, s, t, d, e, z):
                d_fb, err_fb, z_fb = self._solve_gram_eigh(g, r, s, t)
                fb_mask = n_fb.unsqueeze(-1)
                return (
                    torch.where(fb_mask, d_fb, d),
                    torch.where(fb_mask, err_fb, e),
                    torch.where(fb_mask, z_fb, z),
                )

            def _keep(n_fb, g, r, s, t, d, e, z):
                return d.clone(), e.clone(), z.clone()

            return torch.cond(
                need_fb.any(),
                _run_fb,
                _keep,
                (need_fb, gram, rhs, sigma_bar_sq, eig_tol, d_vec, err_num, z_vec),
            )
        if not bool(need_fb.any()):
            return d_vec, err_num, z_vec
        d_fb, err_fb, z_fb = self._solve_gram_eigh(gram, rhs, sigma_bar_sq, eig_tol)
        fb_mask = need_fb.unsqueeze(-1)
        return (
            torch.where(fb_mask, d_fb, d_vec),
            torch.where(fb_mask, err_fb, err_num),
            torch.where(fb_mask, z_fb, z_vec),
        )

    def _solve_gram_system(
        self,
        gram: torch.Tensor,
        rhs: torch.Tensor,
        sigma_bar_sq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve (K + sigma_bar^2 I) [P, z] = [I, rhs] in float64/complex128 for L x L systems."""
        l_dim = self._num_streams
        eye = self._eye_l
        # Ensure exact Hermitian symmetry on K before factorization.
        gram = 0.5 * (gram + gram.mH)
        reg = sigma_bar_sq.unsqueeze(-1).unsqueeze(-1)
        b_mat = gram + reg * eye

        if l_dim == 1:
            b00 = b_mat[..., 0, 0].real
            k00 = gram[..., 0, 0].real
            ok = b00 > 0.0
            safe_b00 = torch.where(ok, b00, torch.ones_like(b00))
            p_diag = torch.where(ok, 1.0 / safe_b00, torch.zeros_like(b00)).unsqueeze(-1)
            d_vec = torch.where(ok, k00 / safe_b00, torch.zeros_like(b00)).unsqueeze(-1)
            z_vec = torch.where(ok.unsqueeze(-1), rhs.squeeze(-1) / safe_b00.unsqueeze(-1), torch.zeros_like(rhs.squeeze(-1)))
            return d_vec, sigma_bar_sq.unsqueeze(-1) * p_diag, z_vec

        rank_rel_tol = 1e-11 if self.dtype == torch.float32 else 1e-12
        trace_k = torch.diagonal(gram, dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(0.0)
        eig_tol = rank_rel_tol * trace_k

        if l_dim == 2:
            b00 = b_mat[..., 0, 0].real
            b11 = b_mat[..., 1, 1].real
            b01 = b_mat[..., 0, 1]
            det = b00 * b11 - (b01.real * b01.real + b01.imag * b01.imag)
            need_fb = (det <= 0.0) | ((sigma_bar_sq <= eig_tol) & (det <= eig_tol * trace_k))
            ok = (~need_fb) & (det > 0.0)
            inv_det = torch.where(ok, 1.0 / torch.where(ok, det, torch.ones_like(det)), torch.zeros_like(det))
            p00 = b11 * inv_det
            p11 = b00 * inv_det
            p01 = -b01 * inv_det
            k00 = gram[..., 0, 0].real
            k11 = gram[..., 1, 1].real
            k01 = gram[..., 0, 1]
            # d_l = Re((P K)_ll)
            cross = p01.real * k01.real + p01.imag * k01.imag
            d0 = p00 * k00 + cross
            d1 = p11 * k11 + cross
            d_vec = torch.stack((d0, d1), dim=-1)
            err_num = sigma_bar_sq.unsqueeze(-1) * torch.stack((p00, p11), dim=-1)
            r0 = rhs[..., 0, 0]
            r1 = rhs[..., 1, 0]
            z0 = p00 * r0 + p01 * r1
            z1 = p01.conj() * r0 + p11 * r1
            z_vec = torch.stack((z0, z1), dim=-1)
            return self._blend_gram_eigh_fallback(
                need_fb, gram, rhs, sigma_bar_sq, eig_tol, d_vec, err_num, z_vec,
            )

        # General L >= 3 (Rank 3, 4, ...): tiny L x L batched Cholesky in complex128,
        # falling back to exact Hermitian eigh whenever Cholesky fails or noise is at
        # or below the rank-deficiency tolerance.
        chol, info = torch.linalg.cholesky_ex(b_mat, check_errors=False)
        need_fb = (info != 0) | (sigma_bar_sq <= eig_tol)
        safe_chol = torch.where(need_fb.unsqueeze(-1).unsqueeze(-1), eye, chol)
        eye_exp = eye.expand(*b_mat.shape)
        rhs_all = torch.cat((eye_exp, rhs), dim=-1)  # [..., L, L + 1]
        y_tri = torch.linalg.solve_triangular(safe_chol, rhs_all, upper=False)
        sol = torch.linalg.solve_triangular(safe_chol.mH, y_tri, upper=True)
        p_mat = sol[..., :l_dim]
        z_vec = sol[..., l_dim]
        # d_l = Re(sum_j P_{lj} K_{jl}) = Re(sum_j P_{lj} K_{lj}^*) since K is Hermitian.
        d_vec = (p_mat.real * gram.real + p_mat.imag * gram.imag).sum(dim=-1)
        p_diag = torch.diagonal(p_mat, dim1=-2, dim2=-1).real
        err_num = sigma_bar_sq.unsqueeze(-1) * p_diag
        return self._blend_gram_eigh_fallback(
            need_fb, gram, rhs, sigma_bar_sq, eig_tol, d_vec, err_num, z_vec,
        )

    def _solve_mixed_zero_var(
        self,
        h_mat: torch.Tensor,
        y_vec: torch.Tensor,
        lmmse_r: torch.Tensor,
        safe_scale: torch.Tensor,
        k0_raw: torch.Tensor,
        m0_raw: torch.Tensor,
        safe_h0_scale: torch.Tensor,
        has_h0: torch.Tensor,
        safe_y0_scale: torch.Tensor,
        has_y0: torch.Tensor,
        eye: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact LMMSE limit when some active RX antennas have v_m == 0 and others have v_m > 0."""

        rank_rel_tol = 1e-11 if self.dtype == torch.float32 else 1e-12
        # 1. Reuse the noiseless subspace Gram/RHS already computed on use_mrc REs.
        k0 = 0.5 * (k0_raw + k0_raw.mH)
        k0 = torch.where(torch.isfinite(k0), k0, torch.zeros_like(k0))
        m0 = m0_raw.squeeze(-1)
        lam0, q0 = _hermitian_eigh(k0)
        tr0 = torch.diagonal(k0, dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(0.0)
        tol0 = rank_rel_tol * tr0
        active0 = has_h0.unsqueeze(-1) & (lam0 > tol0.unsqueeze(-1))
        safe_lam0 = torch.where(active0, lam0, torch.ones_like(lam0))
        qh_m0 = torch.matmul(q0.mH, m0.unsqueeze(-1)).squeeze(-1)
        u1 = torch.where(active0, qh_m0 / safe_lam0, torch.zeros_like(qh_m0))
        z0 = torch.matmul(q0, u1.unsqueeze(-1)).squeeze(-1)
        h0_s64 = safe_h0_scale.to(dtype=torch.float64).unsqueeze(-1)
        y0_s64 = safe_y0_scale.to(dtype=torch.float64).unsqueeze(-1)
        ratio0 = y0_s64 / h0_s64
        x0 = torch.where(
            (has_h0 & has_y0).unsqueeze(-1) & torch.isfinite(ratio0),
            z0 * ratio0,
            torch.zeros_like(z0),
        )

        # 2. LMMSE on the orthogonal complement Q_2 using positive-variance active antennas.
        lr_pos = lmmse_r > 0.0
        hp = torch.where(lr_pos.unsqueeze(-1), h_mat, torch.zeros_like(h_mat)) * lmmse_r.unsqueeze(-1)
        yp = torch.where(lr_pos, y_vec, torch.zeros_like(y_vec)) * lmmse_r
        kp_u, rhs_p, safe_hp_scale, has_hp, safe_yp_scale, has_yp = self._compute_gram_and_rhs(hp, yp)
        kp_u = 0.5 * (kp_u + kp_u.mH)
        mp_u = rhs_p.squeeze(-1)
        hp_s64 = safe_hp_scale.to(dtype=torch.float64)
        sigp_64 = safe_scale.squeeze(-1).to(dtype=torch.float64).sqrt()
        alpha_p = (sigp_64 / hp_s64).square()
        valid_p = has_hp & torch.isfinite(alpha_p) & (alpha_p >= 0.0)
        safe_alpha_p = torch.where(valid_p, alpha_p, torch.ones_like(alpha_p))
        beta_p = safe_alpha_p.clamp_min(1.0)
        inv_beta_p = 1.0 / beta_p
        kp_s = torch.where(
            valid_p.unsqueeze(-1).unsqueeze(-1),
            kp_u * inv_beta_p.unsqueeze(-1).unsqueeze(-1),
            torch.zeros_like(kp_u),
        )
        reg_p = torch.where(valid_p, safe_alpha_p * inv_beta_p, torch.ones_like(safe_alpha_p))

        # Diagonalize kp_q2 before adding reg_p so tiny positive reg_p (<= 1e-16) is
        # never wiped out by float64 addition on rank-deficient Q_2 subspaces.
        kp_q = torch.matmul(torch.matmul(q0.mH, kp_s), q0)
        kp_q = 0.5 * (kp_q + kp_q.mH)
        p1 = active0.to(dtype=torch.float64)
        p2 = (~active0).to(dtype=torch.float64)
        p2_mat = p2.unsqueeze(-1) * p2.unsqueeze(-2)
        kp_q2 = 0.5 * (kp_q * p2_mat + (kp_q * p2_mat).mH)
        kp_q2 = torch.where(torch.isfinite(kp_q2), kp_q2, torch.zeros_like(kp_q2))
        tr_q2 = torch.diagonal(kp_q2, dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(0.0)
        tol_q2 = (rank_rel_tol * tr_q2).unsqueeze(-1)
        shift_p1 = -(tr_q2.unsqueeze(-1) + 1.0) * p1
        k_block = kp_q2 + torch.diag_embed(shift_p1.to(dtype=torch.complex128))
        ev_k, vec_k = _hermitian_eigh(k_block)
        is_q2 = ev_k > -0.5
        active_q2 = is_q2 & (ev_k > tol_q2)
        lam_q2 = torch.where(active_q2, ev_k, torch.zeros_like(ev_k))
        reg_u = reg_p.unsqueeze(-1)
        denom_q2 = lam_q2 + reg_u
        pos_denom_q2 = denom_q2 > 0.0
        safe_denom_q2 = torch.where(pos_denom_q2, denom_q2, torch.ones_like(denom_q2))
        w_sig_q2 = torch.where(active_q2 & pos_denom_q2, lam_q2 / safe_denom_q2, torch.zeros_like(lam_q2))
        w_err_q2 = torch.where(active_q2 & pos_denom_q2, reg_u / safe_denom_q2, torch.ones_like(lam_q2))
        w_sig = torch.where(is_q2, w_sig_q2, torch.ones_like(lam_q2))
        w_err = torch.where(is_q2, w_err_q2, torch.zeros_like(lam_q2))
        inv_ev_q2 = torch.where(active_q2 & pos_denom_q2, 1.0 / safe_denom_q2, torch.zeros_like(lam_q2))

        q_full = torch.matmul(q0, vec_k)
        qf_sq = q_full.real * q_full.real + q_full.imag * q_full.imag
        d_vec = (qf_sq * w_sig.unsqueeze(-2)).sum(dim=-1).clamp_min(0.0)
        err_num = (qf_sq * w_err.unsqueeze(-2)).sum(dim=-1).clamp_min(0.0)

        # Residual RHS in physical x units: (yp_scale/hp_scale)*(mp_u/beta_p) - kp_s @ x0.
        yp_s64 = safe_yp_scale.to(dtype=torch.float64).unsqueeze(-1)
        hp_s64_u = hp_s64.unsqueeze(-1)
        ratio_p = yp_s64 / hp_s64_u
        mp_scaled = torch.where(
            (valid_p & has_yp).unsqueeze(-1) & torch.isfinite(ratio_p),
            (mp_u * inv_beta_p.unsqueeze(-1)) * ratio_p,
            torch.zeros_like(mp_u),
        )
        rhs_phys = mp_scaled - torch.matmul(kp_s, x0.unsqueeze(-1)).squeeze(-1)
        qf_rhs = torch.matmul(q_full.mH, rhs_phys.unsqueeze(-1)).squeeze(-1)
        u2_vec = inv_ev_q2.to(dtype=torch.complex128) * qf_rhs
        x_tilde = x0 + torch.matmul(q_full, u2_vec.unsqueeze(-1)).squeeze(-1)
        return d_vec, err_num, x_tilde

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

        if y.numel() == 0 or self._num_data_symbols == 0:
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
        var_re = self._extract_grid_re(var_grid, sym_dim=3, sc_dim=4, allow_broadcast=True)  # [B', 1, M', N_re']

        # Put (M, L) last for batched BLAS GEMM: [B, 1, N_re, M, L] and [B, 1, N_re, M].
        h_mat = h_re.permute(0, 1, 4, 2, 3)
        y_vec = y_re.permute(0, 1, 3, 2)
        v_vec = var_re.permute(0, 1, 3, 2)  # [B', 1, N_re', M']

        has_mixed_mask = None
        mixed_args = None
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
            if self._num_streams > 1:
                mixed_zero_pos = (use_mrc & finite_scale).squeeze(-1)
                if compiling or bool(mixed_zero_pos.any()):
                    has_mixed_mask = mixed_zero_pos
                    mixed_args = (lmmse_r, safe_scale)
            r = torch.where(use_mrc, active_zero.to(dtype=self.dtype), lmmse_r)
            valid_var = (use_mrc | finite_scale).squeeze(-1)
            safe_var = torch.where(use_mrc, torch.zeros_like(scale), safe_scale).squeeze(-1)
            r_pos = r > 0.0
            h_work = torch.where(r_pos.unsqueeze(-1), h_mat, torch.zeros_like(h_mat)) * r.unsqueeze(-1)
            y_work = torch.where(r_pos, y_vec, torch.zeros_like(y_vec)) * r

        gram_u, rhs_u, safe_h_scale, has_channel, safe_y_scale, has_y = self._compute_gram_and_rhs(
            h_work, y_work,
        )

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
        y_s64 = safe_y_scale.to(dtype=torch.float64).unsqueeze(-1)
        h_s64_u = h_s64.unsqueeze(-1)
        has_y_stream = has_y.unsqueeze(-1)
        re_ok = (has_channel & valid_var & alpha_finite).unsqueeze(-1)

        if has_mixed_mask is not None and mixed_args is not None:
            lmmse_r_arg, safe_scale_arg = mixed_args

            def _apply_mixed(
                hm, yv, lr, ss, gu, ru, sh, hc, sy, hy, mask_m, eye_m, dv, en, zv,
            ):
                d_mix, err_mix, x_tilde_mix = self._solve_mixed_zero_var(
                    hm, yv, lr, ss, gu, ru, sh, hc, sy, hy, eye_m,
                )
                mix_u = mask_m.unsqueeze(-1)
                return (
                    torch.where(mix_u, d_mix, dv),
                    torch.where(mix_u, err_mix, en),
                    torch.where(mix_u, x_tilde_mix, zv),
                )

            if compiling:
                def _keep_mixed(
                    hm, yv, lr, ss, gu, ru, sh, hc, sy, hy, mask_m, eye_m, dv, en, zv,
                ):
                    return dv.clone(), en.clone(), zv.clone()

                d_vec, err_num, z_vec = torch.cond(
                    has_mixed_mask.any(),
                    _apply_mixed,
                    _keep_mixed,
                    (
                        h_mat,
                        y_vec,
                        lmmse_r_arg,
                        safe_scale_arg,
                        gram_u,
                        rhs_u,
                        safe_h_scale,
                        has_channel,
                        safe_y_scale,
                        has_y,
                        has_mixed_mask,
                        self._eye_l,
                        d_vec,
                        err_num,
                        z_vec,
                    ),
                )
            else:
                d_vec, err_num, z_vec = _apply_mixed(
                    h_mat,
                    y_vec,
                    lmmse_r_arg,
                    safe_scale_arg,
                    gram_u,
                    rhs_u,
                    safe_h_scale,
                    has_channel,
                    safe_y_scale,
                    has_y,
                    has_mixed_mask,
                    self._eye_l,
                    d_vec,
                    err_num,
                    z_vec,
                )
            mix_u = has_mixed_mask.unsqueeze(-1)
            ones_s = torch.ones_like(y_s64)
            y_s64 = torch.where(mix_u, ones_s, y_s64)
            h_s64_u = torch.where(mix_u, ones_s, h_s64_u)
            has_y_stream = torch.where(mix_u, torch.ones_like(has_y_stream), has_y_stream)
            re_ok = torch.where(mix_u, torch.ones_like(re_ok), re_ok)

        # Unbiased symbol estimate and effective variance per stream (in float64 before cast).
        d_pos = d_vec.clamp_min(0.0)
        has_stream = re_ok & (d_pos > 0.0)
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

        ratio_f64 = y_s64 / h_s64_u
        z_over_d = z_mag / safe_d
        raw_sym_scale = torch.where(
            torch.isfinite(ratio_f64),
            z_over_d * ratio_f64,
            (z_over_d * y_s64) / h_s64_u,
        )
        valid_sym = has_stream & has_y_stream & has_z & torch.isfinite(eff_var)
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
