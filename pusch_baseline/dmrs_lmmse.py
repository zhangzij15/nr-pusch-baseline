"""DM-RS channel estimation (Rank 1-4) with a separable time-frequency covariance prior."""

from functools import lru_cache
import math

import numpy as np
import torch
from scipy.special import j0
from sionna.phy import Block
from sionna.phy.ofdm import RemoveNulledSubcarriers
from sionna.phy.utils import expand_to_rank


@lru_cache(maxsize=64)
def _axis_covariance(size, positions, scale, axis, coordinates=None):
    """Return full grid-to-pilot and pilot-to-pilot covariance matrices for one axis."""
    coords = np.arange(size) if coordinates is None else np.asarray(coordinates)
    pos_coords = coords[list(positions)]
    delta = coords[:, None] - pos_coords[None, :]
    full = j0(scale * delta) if axis == "time" else 1 / (1 + 1j * scale * delta)
    return full, full[list(positions)]


@lru_cache(maxsize=64)
def _cdm_basis(size, positions, scale, axis, occ_vectors, coordinates=None):
    """Cache the dominant eigenmodes of the summed CDM-group pilot covariance."""
    full, pilot = _axis_covariance(size, positions, scale, axis, coordinates)
    occ = np.asarray(occ_vectors, dtype=np.complex128)
    weights = occ.T @ occ.conj()
    n = len(positions)
    # Orthogonal OCC sets (e.g., [+1,+1,...] and [+1,-1,...]) decouple into
    # disjoint index components; diagonalize each component separately.
    adj = np.abs(weights) > 1e-12
    visited = np.zeros(n, dtype=bool)
    comps = []
    for i in range(n):
        if not visited[i]:
            stack = [i]
            visited[i] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.flatnonzero(adj[u] & ~visited):
                    visited[v] = True
                    stack.append(v)
            comps.append(np.sort(comp))

    if len(comps) == 1:
        values, vectors = np.linalg.eigh(weights * pilot)
        active = values > values[-1] * 1e-6
        return values[active], vectors[:, active], full, pilot

    all_vals = []
    all_vecs = []
    prev_block = None
    prev_eig = None
    for comp in comps:
        sub = weights[np.ix_(comp, comp)] * pilot[np.ix_(comp, comp)]
        if (
            prev_block is not None
            and sub.shape == prev_block.shape
            and np.allclose(sub, prev_block, atol=1e-13, rtol=1e-13)
        ):
            vals, vecs = prev_eig
        else:
            vals, vecs = np.linalg.eigh(sub)
            prev_block, prev_eig = sub, (vals, vecs)
        all_vals.append(vals)
        all_vecs.append((comp, vecs))

    # Tiny modes contribute negligible power and are poorly conditioned.
    threshold = max(vals[-1] for vals in all_vals) * 1e-6
    kept_vals = []
    kept_cols = []
    for vals, (comp, vecs) in zip(all_vals, all_vecs):
        active = vals > threshold
        if np.any(active):
            kept_vals.append(vals[active])
            lifted = np.zeros((n, int(active.sum())), dtype=np.complex128)
            lifted[comp] = vecs[:, active]
            kept_cols.append(lifted)
    values = np.concatenate(kept_vals)
    vectors = np.concatenate(kept_cols, axis=1)
    order = np.argsort(values)
    return values[order], vectors[:, order], full, pilot


@lru_cache(maxsize=32)
def _nonseparable_basis(
    num_symbols, symbols, time_scale, unique_wt,
    num_subcarriers, subcarriers, freq_scale, unique_wf, occ_pairs,
    freq_coordinates=None,
):
    """Cache exact eigenmodes of the non-separable pilot covariance in the compressed subspace."""
    _, pilot_t, _, raw_t = _cdm_basis(num_symbols, symbols, time_scale, "time", unique_wt)
    _, pilot_f, _, raw_f = _cdm_basis(
        num_subcarriers, subcarriers, freq_scale, "frequency", unique_wf, freq_coordinates,
    )
    kt, kf = pilot_t.shape[1], pilot_f.shape[1]

    rt_by_wt = {}
    rf_by_wf = {}
    wf_sum_by_wt = {}
    for c_wt, c_wf in occ_pairs:
        if c_wt not in rt_by_wt:
            wt = np.asarray(c_wt, dtype=np.complex128)
            rt_by_wt[c_wt] = (pilot_t.conj().T * wt[None, :]) @ raw_t @ (wt.conj()[:, None] * pilot_t)
        if c_wf not in rf_by_wf:
            wf = np.asarray(c_wf, dtype=np.complex128)
            rf_by_wf[c_wf] = (pilot_f.conj().T * wf[None, :]) @ raw_f @ (wf.conj()[:, None] * pilot_f)
        if c_wt in wf_sum_by_wt:
            wf_sum_by_wt[c_wt] = wf_sum_by_wt[c_wt] + rf_by_wf[c_wf]
        else:
            wf_sum_by_wt[c_wt] = rf_by_wf[c_wf]

    # Exploit exact time-reversal block structure when all time covariances commute with reversal.
    joint_vals = joint_vecs = None
    nt = raw_t.shape[0]
    rev = np.arange(nt - 1, -1, -1)
    if kt >= 2 and np.allclose(raw_t[np.ix_(rev, rev)], raw_t, atol=1e-12):
        p_proj = pilot_t.conj().T @ pilot_t[rev]
        p_herm = 0.5 * (p_proj + p_proj.conj().T)
        if np.allclose(p_herm @ p_herm, np.eye(kt), atol=1e-10):
            p_vals, u_t = np.linalg.eigh(p_herm)
            pos = p_vals > 0
            neg = ~pos
            if np.any(pos) and np.any(neg):
                u_pos, u_neg = u_t[:, pos], u_t[:, neg]
                if all(np.allclose(u_pos.conj().T @ rt @ u_neg, 0, atol=1e-11) for rt in rt_by_wt.values()):
                    block_vals = []
                    block_vecs = []
                    for ub in (u_pos, u_neg):
                        cov_b = sum(
                            np.kron(ub.conj().T @ rt_by_wt[c_wt] @ ub, rf_sum)
                            for c_wt, rf_sum in wf_sum_by_wt.items()
                        )
                        bv, be = np.linalg.eigh(cov_b)
                        be_lifted = np.einsum(
                            "ab,bmk->amk", ub, be.reshape(ub.shape[1], kf, -1), optimize=True,
                        ).reshape(kt * kf, -1)
                        block_vals.append(bv)
                        block_vecs.append(be_lifted)
                    vals_cat = np.concatenate(block_vals)
                    vecs_cat = np.concatenate(block_vecs, axis=1)
                    order = np.argsort(vals_cat)
                    joint_vals, joint_vecs = vals_cat[order], vecs_cat[:, order]

    if joint_vals is None:
        joint_cov = sum(np.kron(rt_by_wt[c_wt], rf_sum) for c_wt, rf_sum in wf_sum_by_wt.items())
        joint_vals, joint_vecs = np.linalg.eigh(joint_cov)

    active = joint_vals > joint_vals[-1] * 1e-12
    return joint_vals[active], joint_vecs[:, active]


def _canonical_occ(vector: np.ndarray) -> tuple[complex, ...]:
    rounded = np.round(vector.real, 6) + 1j * np.round(vector.imag, 6)
    return tuple(complex(x) for x in rounded)


def _uniform_slice(indices: tuple[int, ...]) -> slice | None:
    """Return a slice equivalent to sorted integer indices when uniformly strided."""
    if not indices:
        return None
    if len(indices) == 1:
        return slice(indices[0], indices[0] + 1)
    step = indices[1] - indices[0]
    if step > 0 and all(b - a == step for a, b in zip(indices, indices[1:])):
        return slice(indices[0], indices[-1] + 1, step)
    return None


def _clamped_mul_real(z: torch.Tensor, scale: torch.Tensor, max_val: float) -> torch.Tensor:
    """Multiply complex tensor z by nonnegative real scale without overflowing max_val."""
    positive = scale > 0
    finite_pos = positive & torch.isfinite(scale)
    safe_scale = torch.where(finite_pos, scale, torch.ones_like(scale))
    # Keep a small ULP headroom below max_val so float32 division-then-multiply
    # rounding can never push clamp(-cap, cap) * safe_scale to +/-inf.
    safe_max = max_val * (1.0 - 4.0 * float(torch.finfo(scale.dtype).eps))
    cap = safe_max / safe_scale
    zr_fin = (z.real.clamp(min=-cap, max=cap) * safe_scale).clamp(min=-safe_max, max=safe_max)
    zi_fin = (z.imag.clamp(min=-cap, max=cap) * safe_scale).clamp(min=-safe_max, max=safe_max)
    zr = torch.where(
        finite_pos,
        zr_fin,
        torch.where(positive, torch.sign(z.real) * safe_max, torch.zeros_like(z.real)),
    )
    zi = torch.where(
        finite_pos,
        zi_fin,
        torch.where(positive, torch.sign(z.imag) * safe_max, torch.zeros_like(z.imag)),
    )
    return torch.complex(zr, zi)


def _scaled_hw_norm(hw: torch.Tensor, num_rx_ant: int, max_val: float):
    """Compute per-stream RX norm without complex64 sum-of-squares overflow."""
    hw_safe_max = (max_val / (4.0 * max(1, num_rx_ant))) ** 0.5
    hw_real_view = torch.view_as_real(hw.resolve_conj())
    if hw.shape[0] == 1 and hw.shape[1] == 1:
        hw_min, hw_max = hw_real_view.aminmax()
        hw_peak = hw_max.abs().maximum(hw_min.abs())
        if not torch.compiler.is_compiling() and (not torch.isfinite(hw_peak).item() or hw_peak.item() <= hw_safe_max):
            hw_norm = (hw.real * hw.real + hw.imag * hw.imag).sum(dim=2, keepdim=True).sqrt()
            return hw, hw_norm, 1.0
        hw_scale = torch.where(
            torch.isfinite(hw_peak) & (hw_peak > hw_safe_max),
            hw_peak / hw_safe_max,
            torch.ones_like(hw_peak),
        )
        inv_hw_scale = 1.0 / hw_scale
    else:
        hw_min, hw_max = hw_real_view.flatten(2).aminmax(dim=-1)
        hw_peak = hw_max.abs().maximum(hw_min.abs())
        if not torch.compiler.is_compiling() and not bool((torch.isfinite(hw_peak) & (hw_peak > hw_safe_max)).any()):
            hw_norm = (hw.real * hw.real + hw.imag * hw.imag).sum(dim=2, keepdim=True).sqrt()
            return hw, hw_norm, 1.0
        hw_scale = torch.where(
            torch.isfinite(hw_peak) & (hw_peak > hw_safe_max),
            hw_peak / hw_safe_max,
            torch.ones_like(hw_peak),
        )
        inv_hw_scale = (1.0 / hw_scale)[:, :, None, None, None, None, None]
    hw_s = hw * inv_hw_scale
    hw_s_norm = (hw_s.real * hw_s.real + hw_s.imag * hw_s.imag).sum(dim=2, keepdim=True).sqrt()
    return hw_s, hw_s_norm, inv_hw_scale


class DmrsLmmseEstimator(Block):
    """Separable time-frequency LMMSE estimator supporting Rank 1-4 NR DM-RS.

    A causal exponential power-delay profile gives frequency covariance and
    Jakes' model gives time covariance. Ports occupying distinct CDM groups are
    estimated independently on their disjoint pilot REs. Ports sharing a CDM
    group via separable FD-OCC and/or TD-OCC are separated jointly in the
    summed-covariance eigenbasis without a flat-channel approximation,
    eliminating inter-port OCC leakage even under high delay spreads.
    """

    def __init__(self, resource_grid, delay_spread_s, doppler_hz, *, precision, symbol_duration_s=None):
        if (
            isinstance(delay_spread_s, (bool, np.bool_))
            or not isinstance(delay_spread_s, (int, float, np.integer, np.floating))
            or not math.isfinite(float(delay_spread_s))
            or float(delay_spread_s) < 0.0
        ):
            raise ValueError("delay_spread_s must be finite and nonnegative.")
        if (
            isinstance(doppler_hz, (bool, np.bool_))
            or not isinstance(doppler_hz, (int, float, np.integer, np.floating))
            or not math.isfinite(float(doppler_hz))
            or float(doppler_hz) < 0.0
        ):
            raise ValueError("doppler_hz must be finite and nonnegative.")
        if symbol_duration_s is not None and (
            isinstance(symbol_duration_s, (bool, np.bool_))
            or not isinstance(symbol_duration_s, (int, float, np.integer, np.floating))
            or not math.isfinite(float(symbol_duration_s))
            or float(symbol_duration_s) <= 0.0
        ):
            raise ValueError("symbol_duration_s must be finite and positive.")
        delay_spread_s = float(delay_spread_s)
        doppler_hz = float(doppler_hz)
        super().__init__(precision=precision, device=resource_grid.device)
        pattern = resource_grid.pilot_pattern
        raw_mask = pattern.mask.numpy(force=True)
        if raw_mask.shape[0] != 1:
            raise ValueError(
                f"DM-RS LMMSE requires a single transmitter (num_tx=1), got num_tx={raw_mask.shape[0]}."
            )
        mask = raw_mask[0].astype(bool)
        pilots = pattern.pilots.numpy(force=True)[0]
        num_streams, num_symbols, num_subcarriers = mask.shape
        if num_streams < 1:
            raise ValueError("DM-RS LMMSE requires at least one stream.")

        occupied = np.zeros(mask.shape, dtype=pilots.dtype)
        groups = {}
        for stream in range(num_streams):
            occupied[stream][mask[stream]] = pilots[stream]
            active = occupied[stream] != 0
            symbols = tuple(int(i) for i in np.flatnonzero(active.any(axis=1)))
            subcarriers = tuple(int(i) for i in np.flatnonzero(active.any(axis=0)))
            if not symbols or not subcarriers or not np.all(active[np.ix_(symbols, subcarriers)]):
                raise ValueError("DM-RS LMMSE requires a rectangular pilot grid per port.")
            groups.setdefault((symbols, subcarriers), []).append(stream)

        symbol_duration = resource_grid.ofdm_symbol_duration if symbol_duration_s is None else float(symbol_duration_s)
        time_scale = 2 * np.pi * doppler_hz * symbol_duration
        freq_scale = 2 * np.pi * delay_spread_s * resource_grid.subcarrier_spacing
        self._remove_nulls = RemoveNulledSubcarriers(resource_grid, precision=precision, device=self.device)
        self._expected_y_tail = (int(resource_grid.num_ofdm_symbols), int(resource_grid.fft_size))
        eff_sc = np.asarray(resource_grid.effective_subcarrier_ind, dtype=np.int64)
        self._has_null_subcarriers = not np.array_equal(eff_sc, np.arange(resource_grid.fft_size))
        freq_coordinates = (
            None
            if eff_sc.size == 0 or np.array_equal(eff_sc - eff_sc[0], np.arange(eff_sc.size))
            else tuple(int(i) for i in (eff_sc - eff_sc[0]))
        )
        self._num_streams = num_streams
        finfo = torch.finfo(self.dtype)
        self._eps = float(finfo.eps)
        self._min_noise = float(finfo.tiny) * 16.0
        self._max_val = float(finfo.max)
        self._safe_max_val = self._max_val * (1.0 - 4.0 * self._eps)
        self._zero_err_floor = self._min_noise * 2.0
        self._min_stream_snr = 1e-16 if self.dtype == torch.float32 else 1e-24
        self._min_stream_snr_sqrt = self._min_stream_snr ** 0.5
        self._groups = torch.nn.ModuleList()

        for (symbols, subcarriers), members in groups.items():
            ref = occupied[members[0]][np.ix_(symbols, subcarriers)]
            ref64 = ref.astype(np.complex128)
            power = np.abs(ref64) ** 2
            if (
                not power.size
                or not np.isfinite(power).all()
                or not np.allclose(power, power.flat[0])
                or power.flat[0] <= 0
            ):
                raise ValueError("DM-RS LMMSE requires constant-power pilot symbols.")
            pilot_inv_amp_val = 1.0 / np.sqrt(power.flat[0])
            if not np.isfinite(pilot_inv_amp_val) or pilot_inv_amp_val > self._max_val:
                raise ValueError("DM-RS LMMSE pilot amplitude is outside representable range.")

            member_occ = []
            unique_wt = []
            unique_wf = []
            seen_wt = set()
            seen_wf = set()
            for stream in members:
                grid = occupied[stream][np.ix_(symbols, subcarriers)]
                ratio = grid / ref
                wt = ratio[:, 0]
                wf = ratio[0, :] / wt[0]
                if (not np.allclose(ratio, np.outer(wt, wf), atol=1e-6)
                        or not np.allclose(np.abs(wt), 1.0, atol=1e-6)
                        or not np.allclose(np.abs(wf), 1.0, atol=1e-6)):
                    raise ValueError("DM-RS LMMSE requires unit-modulus separable OCC within each CDM group.")
                c_wt = _canonical_occ(wt)
                c_wf = _canonical_occ(wf)
                if c_wt not in seen_wt:
                    seen_wt.add(c_wt)
                    unique_wt.append(c_wt)
                if c_wf not in seen_wf:
                    seen_wf.add(c_wf)
                    unique_wf.append(c_wf)
                member_occ.append((stream, wt, wf, c_wt, c_wf))

            eig_t, pilot_t, full_t, raw_t = _cdm_basis(
                num_symbols, symbols, time_scale, "time", tuple(unique_wt),
            )
            eig_f, pilot_f, full_f, raw_f = _cdm_basis(
                num_subcarriers, subcarriers, freq_scale, "frequency", tuple(unique_wf), freq_coordinates,
            )

            separable = len(members) == len(unique_wt) * len(unique_wf)
            # Register the fixed covariance basis and per-stream projections with
            # the module, so PyTorch sees them as buffers during graph capture.
            group = torch.nn.Module()
            group.separable = separable
            group.num_symbols = num_symbols
            group.num_subcarriers = num_subcarriers
            group.kt = pilot_t.shape[1]
            group.kf = pilot_f.shape[1]
            group.sym_slice = _uniform_slice(symbols)
            group.sc_slice = _uniform_slice(subcarriers)
            group.max_safe_pilot_y = self._max_val / (
                4.0 * max(1, len(symbols) * len(subcarriers)) * max(1.0, float(pilot_inv_amp_val))
            )
            group.max_safe_mode_amp = self._max_val / (4.0 * max(1, group.kt * group.kf) * 1e6)
            group.projections = torch.nn.ModuleList()

            if separable:
                mode_power = eig_t[:, None] * eig_f[None, :]
                for stream, wt, wf, _, _ in member_occ:
                    grid_t = full_t @ (wt.conj()[:, None] * pilot_t)
                    grid_f = (full_f @ (wf.conj()[:, None] * pilot_f)).T
                    projection = torch.nn.Module()
                    projection.stream = stream
                    for name, value, dtype in (
                        ("grid_t", grid_t, self.cdtype),
                        ("grid_f", grid_f, self.cdtype),
                        ("grid_t_power", np.abs(grid_t) ** 2, self.dtype),
                        ("grid_f_power", np.abs(grid_f) ** 2, self.dtype),
                    ):
                        projection.register_buffer(name, torch.as_tensor(value, dtype=dtype, device=self.device))
                    group.projections.append(projection)
            else:
                # Non-Cartesian OCC sets yield a non-separable pilot covariance.
                # Diagonalize it exactly inside the compressed (K_t * K_f) subspace.
                mode_power, joint_vecs = _nonseparable_basis(
                    num_symbols, symbols, time_scale, tuple(unique_wt),
                    num_subcarriers, subcarriers, freq_scale, tuple(unique_wf),
                    tuple((c_wt, c_wf) for _, _, _, c_wt, c_wf in member_occ),
                    freq_coordinates,
                )
                work_cdtype = np.complex64 if self.dtype == torch.float32 else np.complex128
                joint_basis = joint_vecs.reshape(group.kt, group.kf, -1).astype(work_cdtype, copy=False)
                group.register_buffer(
                    "joint_proj", torch.as_tensor(joint_vecs.conj(), dtype=self.cdtype, device=self.device),
                )
                group.register_buffer(
                    "joint_recon", torch.as_tensor(joint_vecs.T, dtype=self.cdtype, device=self.device),
                )
                grid_t_by_wt = {}
                grid_f_by_wf = {}
                freq_proj_by_wf = {}
                for stream, wt, wf, c_wt, c_wf in member_occ:
                    if c_wt not in grid_t_by_wt:
                        grid_t_by_wt[c_wt] = (full_t @ (wt.conj()[:, None] * pilot_t)).astype(work_cdtype, copy=False)
                    if c_wf not in grid_f_by_wf:
                        gf = (full_f @ (wf.conj()[:, None] * pilot_f)).T.astype(work_cdtype, copy=False)
                        grid_f_by_wf[c_wf] = gf
                        freq_proj_by_wf[c_wf] = np.einsum("abm,bf->amf", joint_basis, gf, optimize=True)
                    grid_t = grid_t_by_wt[c_wt]
                    grid_f = grid_f_by_wf[c_wf]
                    joint_grid = np.einsum("ta,amf->mtf", grid_t, freq_proj_by_wf[c_wf], optimize=True)
                    joint_grid_power = (joint_grid.real ** 2 + joint_grid.imag ** 2).reshape(mode_power.size, -1)
                    projection = torch.nn.Module()
                    projection.stream = stream
                    for name, value, dtype in (
                        ("grid_t", grid_t, self.cdtype),
                        ("grid_f", grid_f, self.cdtype),
                        ("joint_grid_power", joint_grid_power, self.dtype),
                    ):
                        projection.register_buffer(name, torch.as_tensor(value, dtype=dtype, device=self.device))
                    group.projections.append(projection)

            for name, value, dtype in (
                ("symbols", symbols, torch.long),
                ("subcarriers", subcarriers, torch.long),
                ("pilot_inverse", 1 / ref64, self.cdtype),
                ("pilot_power", min(float(power.flat[0]), self._max_val), self.dtype),
                ("pilot_inv_amp", pilot_inv_amp_val, self.dtype),
                ("mode_power", mode_power, self.dtype),
                ("mode_energy", np.sum(mode_power ** 2), self.dtype),
                ("pilot_time", pilot_t.conj().T, self.cdtype),
                ("pilot_freq", pilot_f.conj(), self.cdtype),
            ):
                group.register_buffer(name, torch.as_tensor(value, dtype=dtype, device=self.device))
            self._groups.append(group)

    @property
    def _grid_time(self):
        return self._groups[0].projections[0].grid_t

    def call(self, y, no):
        compiling = torch.compiler.is_compiling()
        if isinstance(no, torch.Tensor):
            if no.dtype == torch.bool or no.is_complex():
                raise ValueError("Noise variance must be real and nonnegative.")
            no = no.to(dtype=self.dtype, device=y.device)
        else:
            if isinstance(no, (bool, np.bool_)):
                raise ValueError("Noise variance must be finite and nonnegative.")
            if isinstance(no, (int, float, np.integer, np.floating)):
                no_scalar = float(no)
                if not math.isfinite(no_scalar) or no_scalar < 0.0:
                    raise ValueError("Noise variance must be finite and nonnegative.")
            else:
                no_arr = np.asarray(no)
                if no_arr.dtype.kind not in ("f", "i", "u"):
                    raise ValueError("Noise variance must be real and nonnegative.")
            no = torch.as_tensor(no, dtype=self.dtype, device=y.device)
        if not compiling and no.numel() > 0:
            if no.numel() == 1:
                no_val = no.item()
                if not math.isfinite(no_val) or no_val < 0.0:
                    raise ValueError("Noise variance must be finite and nonnegative.")
            else:
                no_min, no_max = no.aminmax()
                if not (torch.isfinite(no_min).item() and torch.isfinite(no_max).item()) or no_min.item() < 0.0:
                    raise ValueError("Noise variance must be finite and nonnegative.")
        elif compiling:
            no = torch.where(
                torch.isfinite(no) & (no >= 0),
                no,
                torch.where(no > 0, torch.full_like(no, self._max_val), torch.zeros_like(no)),
            )
        if y.ndim != 5 or y.shape[3:] != self._expected_y_tail:
            raise ValueError(
                f"Received grid y must be 5D with trailing shape {self._expected_y_tail}, got shape {tuple(y.shape)}."
            )
        if no.ndim > 3:
            if no.ndim > 5 or any(size != 1 for size in no.shape[3:]):
                raise ValueError(
                    f"Noise variance must broadcast to [batch, num_rx, num_rx_ant], got shape {tuple(no.shape)}."
                )
            no = no.reshape(no.shape[:3])
        no = expand_to_rank(no, 3, -1)
        if any(dim not in (1, target) for dim, target in zip(no.shape, y.shape[:3])):
            raise ValueError(
                f"Noise variance shape {tuple(no.shape)} is incompatible with received grid shape {tuple(y.shape[:3])}."
            )
        if y.numel() == 0:
            num_sym = self._groups[0].num_symbols
            num_sc = self._groups[0].num_subcarriers
            return (
                y.new_empty(
                    (y.shape[0], y.shape[1], y.shape[2], 1, self._num_streams, num_sym, num_sc),
                    dtype=self.cdtype,
                ),
                y.real.new_empty(
                    (y.shape[0], y.shape[1], no.shape[2], 1, self._num_streams, num_sym, num_sc),
                    dtype=self.dtype,
                ),
            )
        if self._has_null_subcarriers:
            y = self._remove_nulls(y)
        no_sep = no[:, :, :, None, None]
        no_joint = no[:, :, :, None]
        eps = self._eps
        single_stream = self._num_streams == 1
        uniform_no = no.shape[2] == 1
        fast_rank1 = single_stream and uniform_no
        estimates = [None] * self._num_streams
        errors = [None] * self._num_streams
        rank1_safe_amp = None
        rank1_pre_scale = None

        for group in self._groups:
            pilot_y = y[..., group.sym_slice, :] if group.sym_slice is not None else y.index_select(-2, group.symbols)
            pilot_y = pilot_y[..., group.sc_slice] if group.sc_slice is not None else pilot_y.index_select(-1, group.subcarriers)
            pilot_y_real = torch.view_as_real(pilot_y.resolve_conj())
            if pilot_y.shape[0] == 1 and pilot_y.shape[1] == 1:
                py_min, py_max = pilot_y_real.aminmax()
                pilot_y_peak = py_max.abs().maximum(py_min.abs())
                no_prescale = not compiling and (
                    not torch.isfinite(pilot_y_peak).item() or pilot_y_peak.item() <= group.max_safe_pilot_y
                )
                if no_prescale:
                    pre_scale = None
                    inv_pre_scale = None
                else:
                    pre_scale = torch.where(
                        torch.isfinite(pilot_y_peak) & (pilot_y_peak > group.max_safe_pilot_y),
                        pilot_y_peak / group.max_safe_pilot_y,
                        torch.ones_like(pilot_y_peak),
                    )
                    inv_pre_scale = 1.0 / pre_scale
            else:
                py_min, py_max = pilot_y_real.flatten(2).aminmax(dim=-1)
                pilot_y_peak = py_max.abs().maximum(py_min.abs())
                no_prescale = not compiling and not bool(
                    (torch.isfinite(pilot_y_peak) & (pilot_y_peak > group.max_safe_pilot_y)).any()
                )
                if no_prescale:
                    pre_scale = None
                    inv_pre_scale = None
                else:
                    pre_scale = torch.where(
                        torch.isfinite(pilot_y_peak) & (pilot_y_peak > group.max_safe_pilot_y),
                        pilot_y_peak / group.max_safe_pilot_y,
                        torch.ones_like(pilot_y_peak),
                    )[:, :, None, None, None]
                    inv_pre_scale = 1.0 / pre_scale
            if no_prescale:
                pilot_h = pilot_y * group.pilot_inverse
            else:
                pilot_h = (pilot_y * inv_pre_scale) * group.pilot_inverse
            modes = group.pilot_time @ pilot_h @ group.pilot_freq

            if group.separable:
                pilot_noise_amp = no_sep.sqrt() * group.pilot_inv_amp
                if not no_prescale:
                    pilot_noise_amp = pilot_noise_amp * inv_pre_scale
                modes_amp = modes.real.abs().maximum(modes.imag.abs()).amax(dim=(-3, -2, -1), keepdim=True)
                amp = modes_amp.maximum(pilot_noise_amp.amax(dim=2, keepdim=True))
                safe_amp = torch.where(amp > 0, amp, torch.ones_like(amp))
                norm_r = modes.real / safe_amp
                norm_i = modes.imag / safe_amp
                # Fit one per-port channel-power scale per batch and receiver by matching
                # projected pilot power, pooling RX antennas and emphasizing strong modes.
                # Rescaling by the per-(batch, rx) peak amplitude prevents overflow in
                # mode_energy * mode_power and denominator at extreme negative SNRs.
                norm_mode_energy = norm_r * norm_r + norm_i * norm_i
                noise_ratio = pilot_noise_amp / safe_amp
                norm_pilot_noise = noise_ratio * noise_ratio
                norm_mean_noise = norm_pilot_noise.mean(dim=2, keepdim=True)
                norm_signal_energy = norm_mode_energy.mean(dim=2, keepdim=True) - norm_mean_noise
                norm_power = (norm_signal_energy * group.mode_power).sum(dim=(-2, -1), keepdim=True) / group.mode_energy
                # Keep a tiny positive floor when noisy so multi-rank linear detectors do
                # not divide 0/0 into NaN LLRs on deeply faded or low-SNR CDM groups.
                norm_power = torch.maximum(norm_power, norm_mean_noise * 1e-6).clamp_min(0)
                norm_denom = norm_power * group.mode_power + norm_pilot_noise
                nonzero = norm_denom != 0
                weight = torch.where(nonzero, norm_power, 0) / torch.where(nonzero, norm_denom, 1)
                # Build O(1) normalized modes from already-computed real/imag quotients,
                # avoiding complex-by-real reciprocal overflow on subnormal inputs.
                weighted_unit = torch.complex(norm_r, norm_i) * weight
                phys_amp = amp if no_prescale else amp.clamp_max(self._safe_max_val / pre_scale) * pre_scale
                if fast_rank1:
                    # Reconstruct O(1)-normalized channel directly so RX norm cannot
                    # overflow or underflow at extreme SNRs without allocating hw.
                    rank1_safe_amp = safe_amp
                    rank1_pre_scale = pre_scale
                    for projection in group.projections:
                        estimates[projection.stream] = projection.grid_t @ weighted_unit @ projection.grid_f
                        explained = projection.grid_t_power @ weight @ projection.grid_f_power
                        residual = (1 - explained).clamp_min(eps)
                        errors[projection.stream] = phys_amp * (phys_amp * (norm_power * residual))
                elif no_prescale and bool((safe_amp <= group.max_safe_mode_amp).all()):
                    weighted_modes = weighted_unit * safe_amp
                    for projection in group.projections:
                        estimates[projection.stream] = projection.grid_t @ weighted_modes @ projection.grid_f
                        explained = projection.grid_t_power @ weight @ projection.grid_f_power
                        residual = (1 - explained).clamp_min(eps)
                        errors[projection.stream] = phys_amp * (phys_amp * (norm_power * residual))
                else:
                    for projection in group.projections:
                        h_unit = projection.grid_t @ weighted_unit @ projection.grid_f
                        h_scaled = _clamped_mul_real(h_unit, safe_amp, self._max_val)
                        estimates[projection.stream] = (
                            h_scaled if no_prescale else _clamped_mul_real(h_scaled, pre_scale, self._max_val)
                        )
                        explained = projection.grid_t_power @ weight @ projection.grid_f_power
                        residual = (1 - explained).clamp_min(eps)
                        errors[projection.stream] = phys_amp * (phys_amp * (norm_power * residual))
            else:
                joint_modes = modes.flatten(-2) @ group.joint_proj
                pilot_noise_amp = no_joint.sqrt() * group.pilot_inv_amp
                if not no_prescale:
                    pre_scale_4d = pre_scale if pre_scale.ndim == 0 else pre_scale.squeeze(-1)
                    inv_pre_scale_4d = inv_pre_scale if inv_pre_scale.ndim == 0 else inv_pre_scale.squeeze(-1)
                    pilot_noise_amp = pilot_noise_amp * inv_pre_scale_4d
                modes_amp = joint_modes.real.abs().maximum(joint_modes.imag.abs()).amax(dim=(-2, -1), keepdim=True)
                amp = modes_amp.maximum(pilot_noise_amp.amax(dim=2, keepdim=True))
                safe_amp = torch.where(amp > 0, amp, torch.ones_like(amp))
                norm_r = joint_modes.real / safe_amp
                norm_i = joint_modes.imag / safe_amp
                norm_mode_energy = norm_r * norm_r + norm_i * norm_i
                noise_ratio = pilot_noise_amp / safe_amp
                norm_pilot_noise = noise_ratio * noise_ratio
                norm_mean_noise = norm_pilot_noise.mean(dim=2, keepdim=True)
                norm_signal_energy = norm_mode_energy.mean(dim=2, keepdim=True) - norm_mean_noise
                norm_power = (norm_signal_energy * group.mode_power).sum(dim=-1, keepdim=True) / group.mode_energy
                norm_power = torch.maximum(norm_power, norm_mean_noise * 1e-6).clamp_min(0)
                norm_denom = norm_power * group.mode_power + norm_pilot_noise
                nonzero = norm_denom != 0
                weight = torch.where(nonzero, norm_power, 0) / torch.where(nonzero, norm_denom, 1)
                weighted_joint_unit = torch.complex(norm_r, norm_i) * weight
                weighted_modes_unit = (weighted_joint_unit @ group.joint_recon).reshape(
                    *weighted_joint_unit.shape[:-1], group.kt, group.kf,
                )
                safe_amp_5d = safe_amp.unsqueeze(-1)
                phys_amp_5d = (
                    amp if no_prescale else amp.clamp_max(self._safe_max_val / pre_scale_4d) * pre_scale_4d
                ).unsqueeze(-1)
                norm_power_5d = norm_power.unsqueeze(-1)
                if no_prescale and bool((safe_amp <= group.max_safe_mode_amp).all()):
                    weighted_modes = weighted_modes_unit * safe_amp_5d
                    for projection in group.projections:
                        estimates[projection.stream] = projection.grid_t @ weighted_modes @ projection.grid_f
                        explained = (weight @ projection.joint_grid_power).reshape(
                            *weight.shape[:-1], group.num_symbols, group.num_subcarriers,
                        )
                        residual = (1 - explained).clamp_min(eps)
                        errors[projection.stream] = phys_amp_5d * (phys_amp_5d * (norm_power_5d * residual))
                else:
                    for projection in group.projections:
                        h_unit = projection.grid_t @ weighted_modes_unit @ projection.grid_f
                        h_scaled = _clamped_mul_real(h_unit, safe_amp_5d, self._max_val)
                        estimates[projection.stream] = (
                            h_scaled if no_prescale else _clamped_mul_real(h_scaled, pre_scale, self._max_val)
                        )
                        explained = (weight @ projection.joint_grid_power).reshape(
                            *weight.shape[:-1], group.num_symbols, group.num_subcarriers,
                        )
                        residual = (1 - explained).clamp_min(eps)
                        errors[projection.stream] = phys_amp_5d * (phys_amp_5d * (norm_power_5d * residual))

        # Ensure the combined noise+CSI variance is strictly positive (preventing
        # singular whitening at no=0) and finite (preventing overflow at extreme
        # negative SNRs), and guard zero-observation streams so Sionna's
        # multi-rank linear detector never divides 0/0 into NaN LLRs. For multi-rank
        # links, place each missing stream's fallback orthogonal to active streams in
        # the whitened RX space so high-SNR MMSE cannot cancel its gain to zero.
        no_7d = no[:, :, :, None, None, None, None]
        if single_stream:
            h_hat = estimates[0].unsqueeze(3).unsqueeze(3)
            err_var = errors[0].unsqueeze(3).unsqueeze(3)
            max_err = (self._max_val - no_7d).clamp_min(0) * 0.5
            err_var = torch.minimum(err_var, max_err)
            total_noise = no_7d + err_var
            err_var = torch.where(total_noise > self._min_noise, err_var, self._zero_err_floor)
            total_noise = no_7d + err_var
            if fast_rank1 and rank1_safe_amp is not None:
                safe_amp_7d = rank1_safe_amp.unsqueeze(3).unsqueeze(3)
                h_unit_norm = (h_hat.real * h_hat.real + h_hat.imag * h_hat.imag).sum(dim=2, keepdim=True).sqrt()
                if rank1_pre_scale is None:
                    stream_snr_sqrt = h_unit_norm * (safe_amp_7d * total_noise.rsqrt())
                    missing = stream_snr_sqrt < self._min_stream_snr_sqrt
                    h_hat = _clamped_mul_real(h_hat, safe_amp_7d, self._max_val)
                else:
                    pre_scale_7d = rank1_pre_scale if rank1_pre_scale.ndim == 0 else rank1_pre_scale.unsqueeze(3).unsqueeze(3)
                    stream_snr_sqrt = h_unit_norm * ((safe_amp_7d * total_noise.rsqrt()) * pre_scale_7d)
                    missing = stream_snr_sqrt < self._min_stream_snr_sqrt
                    h_hat = _clamped_mul_real(
                        _clamped_mul_real(h_hat, safe_amp_7d, self._max_val),
                        pre_scale_7d,
                        self._max_val,
                    )
                if compiling or bool(missing.any()):
                    fallback_0 = (total_noise.sqrt() * 1e-5).to(dtype=self.cdtype)
                    h_hat.masked_fill_(missing, 0)
                    h_hat[:, :, :1].copy_(torch.where(missing, fallback_0, h_hat[:, :, :1]))
            else:
                num_rx_ant = y.shape[2]
                hw = h_hat * total_noise.rsqrt()
                _, hw_s_norm, inv_hw_scale = _scaled_hw_norm(hw, num_rx_ant, self._max_val)
                missing = hw_s_norm < self._min_stream_snr_sqrt * inv_hw_scale
                if compiling or bool(missing.any()):
                    rx_mask = (torch.arange(num_rx_ant, device=y.device) == 0).to(dtype=self.dtype).reshape(
                        1, 1, num_rx_ant, 1, 1, 1, 1,
                    )
                    fallback_h = (total_noise.sqrt() * 1e-5 * rx_mask).to(dtype=self.cdtype)
                    h_hat = torch.where(missing, fallback_h, h_hat)
            return h_hat, err_var

        h_hat = torch.stack(estimates, dim=3).unsqueeze(3)
        err_var = torch.stack(errors, dim=3).unsqueeze(3)
        max_err = (self._max_val - no_7d).clamp_min(0) * (0.5 / self._num_streams)
        err_var = torch.minimum(err_var, max_err)
        total_noise = no_7d + err_var.sum(dim=4, keepdim=True)
        err_var = torch.where(total_noise > self._min_noise, err_var, self._zero_err_floor)
        total_noise = no_7d + err_var.sum(dim=4, keepdim=True)
        num_rx_ant = y.shape[2]
        hw = h_hat * total_noise.rsqrt()
        hw_s, hw_s_norm, inv_hw_scale = _scaled_hw_norm(hw, num_rx_ant, self._max_val)
        missing = hw_s_norm < self._min_stream_snr_sqrt * inv_hw_scale
        if not compiling and not bool(missing.any()):
            return h_hat, err_var
        num_streams = self._num_streams
        num_candidates = min(num_rx_ant, num_streams)
        hw_cols = [hw_s[:, :, :, 0, k] for k in range(num_streams)]
        hw_norm_cols = [hw_s_norm[:, :, :, 0, k] for k in range(num_streams)]
        miss_cols = [missing[:, :, :, 0, k] for k in range(num_streams)]
        basis = []
        for k in range(num_streams):
            v_norm = hw_norm_cols[k]
            v_valid = ~miss_cols[k] & (v_norm > self._min_noise)
            safe_v_norm = torch.where(v_valid, v_norm, torch.ones_like(v_norm))
            v = torch.where(v_valid, hw_cols[k] / safe_v_norm, torch.zeros_like(hw_cols[k]))
            for u in basis:
                proj = (u.conj() * v).sum(dim=2, keepdim=True)
                v = v - proj * u
            norm_sq = (v.real * v.real + v.imag * v.imag).sum(dim=2, keepdim=True)
            valid = norm_sq > self._min_noise
            safe_norm = torch.where(valid, norm_sq, torch.ones_like(norm_sq)).sqrt()
            basis.append(torch.where(valid, v / safe_norm, torch.zeros_like(v)))

        eye = torch.eye(num_rx_ant, num_candidates, dtype=self.cdtype, device=y.device).reshape(
            1, 1, num_rx_ant, num_candidates, 1, 1,
        )
        noise_amp = total_noise[:, :, :, 0, 0].sqrt() * 1e-5
        out_cols = []
        for k in range(num_streams):
            cand = eye
            for u in basis:
                u_exp = u.unsqueeze(3)
                proj = (u_exp.conj() * cand).sum(dim=2, keepdim=True)
                cand = cand - proj * u_exp
            cand_norm_sq = (cand.real * cand.real + cand.imag * cand.imag).sum(dim=2)
            best_idx = cand_norm_sq.argmax(dim=2, keepdim=True)
            gather_idx = best_idx.unsqueeze(2).expand(-1, -1, num_rx_ant, -1, -1, -1)
            best_v = cand.gather(3, gather_idx).squeeze(3)
            best_norm_sq = cand_norm_sq.gather(2, best_idx)
            has_orth = best_norm_sq > self._min_noise
            safe_norm = torch.where(has_orth, best_norm_sq, torch.ones_like(best_norm_sq)).sqrt()
            default_vec = eye[:, :, :, k % num_candidates, :, :]
            q = torch.where(has_orth, best_v / safe_norm, default_vec)
            basis[k] = torch.where(miss_cols[k], q, basis[k])
            fallback_k = q * noise_amp
            out_cols.append(torch.where(miss_cols[k], fallback_k, h_hat[:, :, :, 0, k]))
        h_hat = torch.stack(out_cols, dim=3).unsqueeze(3)
        return h_hat, err_var
