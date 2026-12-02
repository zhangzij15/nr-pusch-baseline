"""Unbiased Rank 1 LMMSE detection for the single-UE PUSCH link."""

import torch
from sionna.phy import Block
from sionna.phy.mapping import Demapper
from sionna.phy.ofdm import RemoveNulledSubcarriers
from sionna.phy.utils import expand_to_rank, flatten_last_dims


class RankOneDetector(Block):
    """Match Sionna's linear detector without forming receive covariance matrices."""

    def __init__(self, resource_grid, num_bits_per_symbol, *, precision):
        super().__init__(precision=precision, device=resource_grid.device)
        mask = resource_grid.pilot_pattern.mask[0, 0]
        self.register_buffer("_data_indices", torch.nonzero(mask.flatten() == 0).flatten())
        self._remove_nulls = RemoveNulledSubcarriers(resource_grid, precision=precision, device=self.device)
        self._demapper = Demapper("maxlog", "qam", num_bits_per_symbol, precision=precision, device=self.device)

    def call(self, y, h_hat, err_var, no):
        y = self._remove_nulls(y)
        h = h_hat[:, :, :, 0, 0]
        estimate_variance = expand_to_rank(err_var, 7, 0)[:, :, :, 0, 0]
        variance = expand_to_rank(no, 5, -1) + estimate_variance

        # A single desired stream and independent receive errors give diagonal
        # C. Debiasing the LMMSE estimate cancels its scalar shrinkage, leaving
        # x_hat = (h^H C^-1 y)/(h^H C^-1 h) and no_eff = 1/(h^H C^-1 h).
        weights = h.conj() / variance
        gain = (weights * h).real.sum(dim=2)
        numerator = (weights * y).sum(dim=2)
        symbols = torch.where(gain > 0, numerator / gain, 0)
        effective_variance = gain.reciprocal()

        # [batch, 1, 1, data symbols], with the same RE ordering as PUSCH mapping.
        symbols = flatten_last_dims(symbols).index_select(-1, self._data_indices)
        effective_variance = flatten_last_dims(effective_variance).index_select(-1, self._data_indices)
        return self._demapper(symbols[:, :, None], effective_variance[:, :, None])
