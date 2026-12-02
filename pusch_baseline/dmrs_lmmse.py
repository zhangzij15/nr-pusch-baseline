"""DM-RS channel estimation (Rank 1-4) with a separable time-frequency covariance prior."""

from functools import lru_cache

import numpy as np
import torch
from scipy.special import j0
from sionna.phy import Block
from sionna.phy.ofdm import RemoveNulledSubcarriers
from sionna.phy.utils import expand_to_rank


@lru_cache(maxsize=64)
def _axis_covariance(size, positions, scale, axis):
    """Return full grid-to-pilot and pilot-to-pilot covariance matrices for one axis."""
    delta = np.arange(size)[:, None] - np.asarray(positions)[None, :]
    full = j0(scale * delta) if axis == "time" else 1 / (1 + 1j * scale * delta)
    return full, full[list(positions)]


@lru_cache(maxsize=64)
def _cdm_basis(size, positions, scale, axis, occ_vectors):
    """Cache the dominant eigenmodes of the summed CDM-group pilot covariance."""
    full, pilot = _axis_covariance(size, positions, scale, axis)
    effective = sum(np.outer(vec, np.conj(vec)) * pilot for vec in occ_vectors)
    values, vectors = np.linalg.eigh(effective)
    # Tiny modes contribute negligible power and are poorly conditioned.
    active = values > values[-1] * 1e-6
    return values[active], vectors[:, active], full, pilot


def _canonical_occ(vector: np.ndarray) -> tuple[complex, ...]:
    rounded = np.round(vector.real, 6) + 1j * np.round(vector.imag, 6)
    return tuple(complex(x) for x in rounded)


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
        super().__init__(precision=precision, device=resource_grid.device)
        pattern = resource_grid.pilot_pattern
        mask = pattern.mask.numpy(force=True)[0].astype(bool)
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
        self._num_streams = num_streams
        self._groups = torch.nn.ModuleList()

        for (symbols, subcarriers), members in groups.items():
            ref = occupied[members[0]][np.ix_(symbols, subcarriers)]
            power = np.abs(ref) ** 2
            if not power.size or not np.allclose(power, power.flat[0]) or power.flat[0] <= 0:
                raise ValueError("DM-RS LMMSE requires constant-power pilot symbols.")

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
                member_occ.append((stream, wt, wf))

            eig_t, pilot_t, full_t, raw_t = _cdm_basis(
                num_symbols, symbols, time_scale, "time", tuple(unique_wt),
            )
            eig_f, pilot_f, full_f, raw_f = _cdm_basis(
                num_subcarriers, subcarriers, freq_scale, "frequency", tuple(unique_wf),
            )

            if len(members) == len(unique_wt) * len(unique_wf):
                mode_power = eig_t[:, None] * eig_f[None, :]
            else:
                mode_power = np.zeros((eig_t.size, eig_f.size), dtype=np.float64)
                for _, wt, wf in member_occ:
                    dt = np.real(np.sum(pilot_t.conj() * ((np.outer(wt, wt.conj()) * raw_t) @ pilot_t), axis=0))
                    df = np.real(np.sum(pilot_f.conj() * ((np.outer(wf, wf.conj()) * raw_f) @ pilot_f), axis=0))
                    mode_power += dt[:, None] * df[None, :]

            # Register the fixed covariance basis and per-stream projections with
            # the module, so PyTorch sees them as buffers during graph capture.
            group = torch.nn.Module()
            group.projections = torch.nn.ModuleList()
            for stream, wt, wf in member_occ:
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

            for name, value, dtype in (
                ("symbols", symbols, torch.long),
                ("subcarriers", subcarriers, torch.long),
                ("pilot_inverse", 1 / ref, self.cdtype),
                ("pilot_power", power.flat[0], self.dtype),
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
        y = self._remove_nulls(y)
        estimates = [None] * self._num_streams
        errors = [None] * self._num_streams

        for group in self._groups:
            pilot_y = y.index_select(-2, group.symbols).index_select(-1, group.subcarriers)
            pilot_h = pilot_y * group.pilot_inverse
            modes = group.pilot_time @ pilot_h @ group.pilot_freq
            pilot_noise = expand_to_rank(no, 5, -1) / group.pilot_power

            # Fit one per-port channel-power scale per batch and receiver by matching
            # projected pilot power, pooling RX antennas and emphasizing strong modes.
            mode_energy = (modes * modes.conj()).real
            signal_energy = mode_energy.mean(dim=2, keepdim=True) - pilot_noise.mean(dim=2, keepdim=True)
            power = (signal_energy * group.mode_power).sum(dim=(-2, -1), keepdim=True)
            power = (power / group.mode_energy).clamp_min(0)
            denominator = power * group.mode_power + pilot_noise
            nonzero = denominator != 0
            weight = torch.where(nonzero, power, 0) / torch.where(nonzero, denominator, 1)
            weighted_modes = modes * weight
            for projection in group.projections:
                estimates[projection.stream] = projection.grid_t @ weighted_modes @ projection.grid_f
                explained = projection.grid_t_power @ weight @ projection.grid_f_power
                errors[projection.stream] = power * (1 - explained).clamp_min(0)

        return torch.stack(estimates, dim=3).unsqueeze(3), torch.stack(errors, dim=3).unsqueeze(3)
