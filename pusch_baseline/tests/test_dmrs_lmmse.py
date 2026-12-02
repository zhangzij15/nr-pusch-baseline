"""Regression tests for the Rank 1 DM-RS channel estimator."""

import unittest
from dataclasses import replace

import numpy as np
import torch
from scipy.special import j0
from sionna.phy.nr import PUSCHTransmitter

from pusch_baseline.config import SimulationConfig
from pusch_baseline.link import _pusch_config
from pusch_baseline.dmrs_lmmse import DmrsLmmseEstimator


class DmrsLmmseTests(unittest.TestCase):
    def test_estimate_and_error_match_dense_posterior(self):
        base = SimulationConfig(precision="double")
        dmrs = replace(base.pusch.dmrs, config_type=2, length=2, port_set=(8,))
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=2),
                      pusch=replace(base.pusch, dmrs=dmrs))
        grid = PUSCHTransmitter(_pusch_config(cfg), precision=cfg.precision).resource_grid
        delay_s, doppler_hz = 3e-6, 1100
        estimator = DmrsLmmseEstimator(grid, delay_s, doppler_hz, precision=cfg.precision)
        mask = grid.pilot_pattern.mask.numpy(force=True)[0, 0]
        pilots = grid.pilot_pattern.pilots.numpy(force=True)[0, 0]
        pilot_re = np.argwhere(mask)[np.abs(pilots) > 0]
        pilot_values = pilots[np.abs(pilots) > 0]
        num_symbols, num_subcarriers = mask.shape
        all_re = np.argwhere(np.ones(mask.shape))

        def covariance(left, right):
            delta = left[:, None] - right[None, :]
            time = j0(2 * np.pi * doppler_hz * grid.ofdm_symbol_duration * delta[..., 0])
            freq = 1 / (1 + 2j * np.pi * delay_s * grid.subcarrier_spacing * delta[..., 1])
            return time * freq

        prior = covariance(pilot_re, pilot_re)
        cross = covariance(all_re, pilot_re)
        rng = np.random.default_rng(12)
        color = np.linalg.cholesky(prior + 1e-13 * np.eye(len(prior)))
        sample = rng.standard_normal((2, len(prior), 2)).view(np.complex128)[..., 0]
        sample = sample @ color.T
        noise = np.asarray([0.3, 0.8])
        pilot_noise = noise / np.abs(pilot_values[0])**2
        y = np.zeros((1, 1, 2, num_symbols, num_subcarriers), dtype=np.complex128)
        y[..., pilot_re[:, 0], pilot_re[:, 1]] = sample * pilot_values

        power = np.mean(np.einsum("ai,ij,aj->a", sample.conj(), prior, sample).real
                        - np.trace(prior).real * pilot_noise) / np.sum(np.abs(prior)**2)
        expected_mean = []
        expected_error = []
        for branch, branch_noise in zip(sample, pilot_noise, strict=True):
            inverse = np.linalg.inv(power * prior + branch_noise * np.eye(len(prior)))
            expected_mean.append(power * cross @ inverse @ branch)
            expected_error.append(power - power**2 *
                                  np.sum(((cross @ inverse) * cross.conj()).real, axis=1))

        estimate, variance = torch.compile(estimator, backend="eager", fullgraph=True)(torch.tensor(y), torch.tensor(noise[None, None]))
        np.testing.assert_allclose(estimate.numpy(force=True).reshape(2, -1), expected_mean, atol=2e-5)
        np.testing.assert_allclose(variance.numpy(force=True).reshape(2, -1), expected_error, atol=2e-5)

    def test_flat_noiseless_estimate_recovers_complex_gain(self):
        cfg = SimulationConfig()
        tx = PUSCHTransmitter(_pusch_config(cfg), return_bits=True, precision=cfg.precision)
        estimator = DmrsLmmseEstimator(tx.resource_grid, 0, 0, precision=cfg.precision)
        gains = torch.tensor([1 + 0.3j, -0.25 + 0.5j], dtype=torch.complex64)
        x, _ = tx(1)
        y = x * gains[None, None, :, None, None]
        estimate, variance = estimator(y, torch.tensor(0.0))
        np.testing.assert_allclose(estimate, torch.broadcast_to(
            gains[None, None, :, None, None, None, None], estimate.shape
        ), atol=1e-6)
        np.testing.assert_allclose(variance, 0, atol=1e-6)

    def test_link_passes_slot_invariant_symbol_duration_to_lmmse(self):
        from pusch_baseline.link import PuschLink

        base = SimulationConfig(precision="double")
        cfg0 = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4, slot_number=0),
            channel=replace(base.channel, kind="tdl", profile="C", ue_speed_kmh=120.0, estimator="lmmse"),
        )
        cfg2 = replace(cfg0, carrier=replace(cfg0.carrier, slot_number=2))
        est0 = PuschLink(cfg0, external_channel=True)._receiver._channel_estimator
        est2 = PuschLink(cfg2, external_channel=True)._receiver._channel_estimator
        np.testing.assert_allclose(est0._grid_time.numpy(force=True), est2._grid_time.numpy(force=True), atol=1e-12)

    def test_multirank_estimate_and_error_match_dense_posterior(self):
        base = SimulationConfig(precision="double")
        delay_s, doppler_hz = 1.5e-6, 900.0
        cases = (
            ("rank2_fd_occ", 2, 1, 1, 2, (0, 1)),
            ("rank2_td_occ", 2, 1, 2, 1, (0, 4)),
            ("rank3_dual_cdm", 3, 1, 1, 2, (0, 1, 2)),
            ("rank4_dual_cdm", 4, 1, 1, 2, (0, 1, 2, 3)),
            ("rank4_type2_fd_td_occ", 4, 2, 2, 1, (0, 1, 6, 7)),
        )
        for name, rank, cfg_type, length, num_cdm, ports in cases:
            with self.subTest(case=name):
                dmrs = replace(base.pusch.dmrs, config_type=cfg_type, length=length,
                               num_cdm_groups_without_data=num_cdm, port_set=ports)
                cfg = replace(base, carrier=replace(base.carrier, n_size_grid=2),
                              pusch=replace(base.pusch, num_antenna_ports=4 if rank >= 3 else 2,
                                            rank=rank, precoding="codebook", tpmi=0, dmrs=dmrs))
                grid = PUSCHTransmitter(_pusch_config(cfg), output_domain="freq", precision="double").resource_grid
                estimator = DmrsLmmseEstimator(grid, delay_s, doppler_hz, precision="double")
                mask = grid.pilot_pattern.mask.numpy(force=True)[0].astype(bool)
                pilots = grid.pilot_pattern.pilots.numpy(force=True)[0]
                num_symbols, num_subcarriers = mask.shape[1:]
                all_re = np.argwhere(np.ones((num_symbols, num_subcarriers)))

                def covariance(left, right):
                    delta = left[:, None] - right[None, :]
                    return j0(2 * np.pi * doppler_hz * grid.ofdm_symbol_duration * delta[..., 0]) / (
                        1 + 2j * np.pi * delay_s * grid.subcarrier_spacing * delta[..., 1]
                    )

                rng = np.random.default_rng(19 + rank)
                y = np.zeros((1, 1, 2, num_symbols, num_subcarriers), dtype=np.complex128)
                occupied = np.zeros(mask.shape, dtype=pilots.dtype)
                groups = {}
                for stream in range(rank):
                    occupied[stream][mask[stream]] = pilots[stream]
                    re = np.argwhere(occupied[stream] != 0)
                    groups.setdefault(tuple(map(tuple, re.tolist())), []).append(stream)
                    prior = covariance(re, re)
                    color = np.linalg.cholesky(prior + 1e-13 * np.eye(len(re)))
                    sample = rng.standard_normal((2, len(re), 2)).view(np.complex128)[..., 0] @ color.T
                    y[0, 0, :, re[:, 0], re[:, 1]] += sample.T * occupied[stream, re[:, 0], re[:, 1]][:, None]

                noise = np.asarray([0.25, 0.7])
                estimate, variance = torch.compile(estimator, backend="eager", fullgraph=True)(torch.tensor(y), torch.tensor(noise[None, None]))
                self.assertEqual(estimate.shape, (1, 1, 2, 1, rank, num_symbols, num_subcarriers))
                self.assertEqual(variance.shape, (1, 1, 2, 1, rank, num_symbols, num_subcarriers))

                for key, members in groups.items():
                    re = np.asarray(key)
                    ref_p = occupied[members[0], re[:, 0], re[:, 1]]
                    z = y[0, 0, :, re[:, 0], re[:, 1]].T / ref_p[None, :]
                    prior_base = covariance(re, re)
                    cross_base = covariance(all_re, re)
                    prior_sum = sum(
                        np.outer(occupied[s, re[:, 0], re[:, 1]] / ref_p,
                                 (occupied[s, re[:, 0], re[:, 1]] / ref_p).conj()) * prior_base
                        for s in members
                    )
                    pilot_noise = noise / np.abs(ref_p[0]) ** 2
                    power = (
                        np.mean(np.einsum("ai,ij,aj->a", z.conj(), prior_sum, z).real
                                - np.trace(prior_sum).real * pilot_noise)
                        / np.sum(np.abs(prior_sum) ** 2)
                    )
                    for stream in members:
                        occ = occupied[stream, re[:, 0], re[:, 1]] / ref_p
                        cross = cross_base * occ.conj()[None, :]
                        for rx in range(2):
                            inv = np.linalg.inv(power * prior_sum + pilot_noise[rx] * np.eye(len(re)))
                            expected_mean = (power * cross @ inv @ z[rx]).reshape(num_symbols, num_subcarriers)
                            expected_var = (
                                power - power**2 * np.sum(((cross @ inv) * cross.conj()).real, axis=1)
                            ).reshape(num_symbols, num_subcarriers)
                            np.testing.assert_allclose(estimate.numpy(force=True)[0, 0, rx, 0, stream], expected_mean, atol=2e-5)
                            np.testing.assert_allclose(variance.numpy(force=True)[0, 0, rx, 0, stream], expected_var, atol=2e-5)

    def test_multirank_lmmse_decodes_rank_two_and_four_end_to_end(self):
        from pusch_baseline import simulate

        base = SimulationConfig()
        for rank in (2, 4):
            with self.subTest(rank=rank):
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=4),
                    pusch=replace(base.pusch, num_antenna_ports=rank, rank=rank,
                                  precoding="codebook", tpmi=0, mcs_index=5),
                    channel=replace(base.channel, kind="tdl", profile="A", num_rx_ant=4,
                                    delay_spread_ns=30.0, estimator="lmmse"),
                    sweep=replace(base.sweep, snr_db=(30.0,), num_tb_per_snr=2, batch_size=2, seed=144),
                )
                point, = simulate(cfg)["points"]
                self.assertEqual((point["num_tb"], point["tb_errors"]), (2, 0))
