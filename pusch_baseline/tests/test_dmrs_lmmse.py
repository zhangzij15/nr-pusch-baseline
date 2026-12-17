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

        estimate, variance = torch.compile(
            estimator, backend="eager", fullgraph=True, isolate_recompiles=True,
        )(torch.tensor(y), torch.tensor(noise[None, None]))
        np.testing.assert_allclose(estimate.numpy(force=True).reshape(2, -1), expected_mean, atol=2e-5)
        np.testing.assert_allclose(variance.numpy(force=True).reshape(2, -1), expected_error, atol=2e-5)

    def test_flat_noiseless_estimate_recovers_complex_gain(self):
        cfg = SimulationConfig()
        tx = PUSCHTransmitter(_pusch_config(cfg), return_bits=True, precision=cfg.precision)
        estimator = DmrsLmmseEstimator(tx.resource_grid, 0, 0, precision=cfg.precision)
        x, _ = tx(1)
        gains = torch.tensor([1 + 0.3j, -0.25 + 0.5j], dtype=torch.complex64, device=x.device)
        y = x * gains[None, None, :, None, None]
        estimate, variance = estimator(y, torch.tensor(0.0))
        np.testing.assert_allclose(estimate.cpu().numpy(), torch.broadcast_to(
            gains[None, None, :, None, None, None, None], estimate.shape
        ).cpu().numpy(), atol=1e-6)
        np.testing.assert_allclose(variance.cpu().numpy(), 0, atol=1e-6)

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
            ("rank2_non_cartesian_diag", 2, 1, 2, 1, (0, 5)),
            ("rank3_dual_cdm", 3, 1, 1, 2, (0, 1, 2)),
            ("rank3_non_cartesian_single_cdm", 3, 1, 2, 1, (0, 1, 4)),
            ("rank3_type2_non_cartesian", 3, 2, 2, 1, (0, 1, 6)),
            ("rank4_dual_cdm", 4, 1, 1, 2, (0, 1, 2, 3)),
            ("rank4_non_cartesian_mixed_cdm", 4, 1, 2, 2, (0, 1, 2, 4)),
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
                estimate, variance = torch.compile(
            estimator, backend="eager", fullgraph=True, isolate_recompiles=True,
        )(torch.tensor(y), torch.tensor(noise[None, None]))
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

    def test_non_cartesian_double_symbol_lmmse_decodes_end_to_end(self):
        from pusch_baseline import simulate

        base = SimulationConfig()
        cases = (
            ("rank2_ports_0_5", 2, 2, "non-codebook", (0, 5), 1),
            ("rank3_ports_0_1_4", 4, 3, "codebook", (0, 1, 4), 1),
            ("rank4_ports_0_1_2_4", 4, 4, "non-codebook", (0, 1, 2, 4), 2),
        )
        for name, ports, rank, precoding, port_set, num_cdm in cases:
            with self.subTest(case=name):
                dmrs = replace(
                    base.pusch.dmrs, config_type=1, length=2, additional_position=1,
                    num_cdm_groups_without_data=num_cdm, port_set=port_set,
                )
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=8),
                    pusch=replace(
                        base.pusch, num_antenna_ports=ports, rank=rank,
                        precoding=precoding, tpmi=0, mcs_index=14, dmrs=dmrs,
                    ),
                    channel=replace(
                        base.channel, kind="tdl", profile="C", num_rx_ant=4,
                        delay_spread_ns=100.0, ue_speed_kmh=3.0, estimator="lmmse",
                    ),
                    sweep=replace(base.sweep, snr_db=(30.0,), num_tb_per_snr=4, batch_size=4, seed=77),
                )
                point, = simulate(cfg)["points"]
                self.assertEqual((point["num_tb"], point["tb_errors"]), (4, 0))

    def test_faded_cdm_group_avoids_nan_llrs_in_multirank_detector(self):
        from pusch_baseline.link import PuschLink

        base = SimulationConfig()
        dmrs = replace(
            base.pusch.dmrs, config_type=1, length=1, additional_position=1,
            num_cdm_groups_without_data=2, port_set=(0, 2),
        )
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            pusch=replace(
                base.pusch, num_antenna_ports=2, rank=2, precoding="non-codebook",
                mcs_table=3, mcs_index=0, dmrs=dmrs,
            ),
            channel=replace(base.channel, kind="tdl", profile="C", num_rx_ant=2, estimator="lmmse"),
        )
        link = PuschLink(cfg, external_channel=True)
        # Port 0 is strong while port 1 (separate CDM group) is completely faded.
        h = torch.zeros(1, 1, 2, 1, 2, 14, 48, dtype=torch.complex64)
        h[:, :, :, :, 0] = 2.0
        no = link.noise_variance(0.0)
        rng = torch.Generator().manual_seed(0)
        bits = torch.randint(0, 2, (1, 1, link.tb_size_bits), dtype=torch.float32, generator=rng)
        noise = (torch.randn(1, 1, 2, 14, 48, generator=rng) + 1j * torch.randn(1, 1, 2, 14, 48, generator=rng)) * (0.5 ** 0.5)
        y = link._apply_ofdm(link._transmitter(bits), h) + no.sqrt() * noise.to(no.device)
        h_hat, err_var = link._receiver._channel_estimator(y, no)
        llr = link._receiver._mimo_detector(y, h_hat, err_var, no)
        self.assertFalse(torch.isnan(llr).any().item())
        self.assertFalse(torch.isinf(llr).any().item())
        estimated_bits, crc_ok = link._receiver(y, no)
        self.assertTrue(crc_ok.item())
        self.assertTrue(torch.equal(estimated_bits.cpu(), bits))

    def test_wide_prb_non_cartesian_init_is_fast(self):
        import time
        from pusch_baseline.dmrs_lmmse import _axis_covariance, _cdm_basis, _nonseparable_basis

        base = SimulationConfig()
        for prb, delay_ns, speed_kmh in ((52, 300.0, 30.0), (100, 100.0, 3.0)):
            with self.subTest(prb=prb, delay_ns=delay_ns):
                dmrs = replace(
                    base.pusch.dmrs, config_type=1, length=2, additional_position=1,
                    num_cdm_groups_without_data=1, port_set=(0, 1, 4),
                )
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=prb),
                    pusch=replace(base.pusch, num_antenna_ports=4, rank=3, precoding="codebook", tpmi=0, dmrs=dmrs),
                )
                grid = PUSCHTransmitter(_pusch_config(cfg), output_domain="freq", precision="single").resource_grid
                _axis_covariance.cache_clear()
                _cdm_basis.cache_clear()
                _nonseparable_basis.cache_clear()
                doppler_hz = speed_kmh / 3.6 * 3.5e9 / 299_792_458.0
                t0 = time.perf_counter()
                est = DmrsLmmseEstimator(grid, delay_ns * 1e-9, doppler_hz, precision="single")
                cold = time.perf_counter() - t0
                t1 = time.perf_counter()
                DmrsLmmseEstimator(grid, delay_ns * 1e-9, doppler_hz, precision="single")
                warm = time.perf_counter() - t1
                self.assertEqual(len(est._groups[0].projections), 3)
                self.assertLess(cold, 10.0)
                self.assertLess(warm, 3.0)

    def test_noise_tensor_shapes_match_across_separable_and_non_separable(self):
        base = SimulationConfig()
        rng = torch.Generator().manual_seed(11)
        y = torch.complex(
            torch.randn(2, 1, 4, 14, 48, generator=rng),
            torch.randn(2, 1, 4, 14, 48, generator=rng),
        )
        for name, rank, length, num_cdm, ports in (
            ("separable", 2, 1, 2, (0, 1)),
            ("non_separable", 3, 2, 1, (0, 1, 4)),
        ):
            with self.subTest(branch=name):
                dmrs = replace(
                    base.pusch.dmrs, config_type=1, length=length, additional_position=1,
                    num_cdm_groups_without_data=num_cdm, port_set=ports,
                )
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=4),
                    pusch=replace(base.pusch, num_antenna_ports=4, rank=rank, precoding="codebook", tpmi=0, dmrs=dmrs),
                )
                grid = PUSCHTransmitter(_pusch_config(cfg), output_domain="freq", precision="single").resource_grid
                estimator = DmrsLmmseEstimator(grid, 100e-9, 10.0, precision="single")
                h_ref, e_ref = estimator(y, torch.tensor(0.1))
                for no_shape in ((), (2,), (2, 1), (2, 1, 4), (2, 1, 4, 1), (2, 1, 4, 1, 1)):
                    no = torch.full(no_shape, 0.1) if no_shape else torch.tensor(0.1)
                    runner = (
                        torch.compile(estimator, backend="eager", fullgraph=True, isolate_recompiles=True)
                        if no_shape == (2, 1, 4, 1, 1) else estimator
                    )
                    h_hat, err_var = runner(y, no)
                    self.assertEqual(h_hat.shape, (2, 1, 4, 1, rank, 14, 48))
                    self.assertEqual(err_var.ndim, 7)
                    self.assertEqual(err_var.shape[:2], (2, 1))
                    self.assertEqual(err_var.shape[3:], (1, rank, 14, 48))
                    torch.testing.assert_close(h_hat, h_ref)
                    torch.testing.assert_close(err_var.broadcast_to(h_hat.shape), e_ref.broadcast_to(h_hat.shape))
                with self.assertRaises(ValueError):
                    estimator(y, torch.full((2, 1, 4, 14, 48), 0.1))

    def test_zero_pilot_faded_cdm_groups_and_noiseless_single_avoid_nan_llrs(self):
        from sionna.phy.mimo import StreamManagement
        from sionna.phy.ofdm import LinearDetector
        from pusch_baseline.link import PuschLink

        base = SimulationConfig()
        tones = np.arange(48)
        for precision, rdtype, cdtype in (
            ("single", torch.float32, torch.complex64),
            ("double", torch.float64, torch.complex128),
        ):
            no_zero = torch.tensor(0.0, dtype=rdtype)
            with self.subTest(case="clean_faded_rank2", precision=precision):
                dmrs2 = replace(
                    base.pusch.dmrs, config_type=1, length=1, additional_position=1,
                    num_cdm_groups_without_data=2, port_set=(0, 2),
                )
                cfg2 = replace(
                    base, precision=precision,
                    carrier=replace(base.carrier, n_size_grid=4),
                    pusch=replace(base.pusch, num_antenna_ports=2, rank=2, precoding="non-codebook",
                                  mcs_table=3, mcs_index=0, dmrs=dmrs2),
                    channel=replace(base.channel, kind="tdl", profile="C", num_rx_ant=2, estimator="lmmse"),
                )
                link2 = PuschLink(cfg2, external_channel=True)
                h2 = torch.zeros(2, 1, 2, 1, 2, 14, 48, dtype=cdtype)
                h2[0, :, :, :, 0] = 2.0
                bits2 = torch.randint(0, 2, (2, 1, link2.tb_size_bits), dtype=rdtype,
                                      generator=torch.Generator().manual_seed(3))
                y2 = link2._apply_ofdm(link2._transmitter(bits2), h2)
                for snr in (0.0, 30.0, 300.0, None):
                    no = no_zero if snr is None else link2.noise_variance(snr)
                    h_hat, err_var = link2._receiver._channel_estimator(y2, no)
                    llr = link2._receiver._mimo_detector(y2, h_hat, err_var, no)
                    self.assertFalse(torch.isnan(llr).any().item())
                    self.assertFalse(torch.isinf(llr).any().item())
                    est_bits, crc_ok = link2._receiver(y2, no)
                    self.assertTrue(crc_ok[0].item())
                    self.assertTrue(torch.equal(est_bits[0].cpu(), bits2[0]))

            with self.subTest(case="non_cartesian_rank3_mixed_and_noiseless", precision=precision):
                dmrs3 = replace(
                    base.pusch.dmrs, config_type=1, length=2, additional_position=1,
                    num_cdm_groups_without_data=1, port_set=(0, 1, 4),
                )
                cfg3 = replace(
                    base, precision=precision,
                    carrier=replace(base.carrier, n_size_grid=4),
                    pusch=replace(base.pusch, num_antenna_ports=4, rank=3, precoding="codebook", tpmi=0,
                                  mcs_table=1, mcs_index=5, dmrs=dmrs3),
                    channel=replace(base.channel, kind="tdl", profile="C", num_rx_ant=4, estimator="lmmse"),
                )
                link3 = PuschLink(cfg3, external_channel=True)
                rng = np.random.default_rng(17)
                taps = (
                    (rng.normal(size=(2, 1, 4, 1, 4, 1, 1)) + 1j * rng.normal(size=(2, 1, 4, 1, 4, 1, 1)))
                    + 0.3 * (rng.normal(size=(2, 1, 4, 1, 4, 1, 1)) + 1j * rng.normal(size=(2, 1, 4, 1, 4, 1, 1)))
                    * np.exp(-2j * np.pi * tones / 48)
                )
                h3 = torch.tensor(taps, dtype=cdtype).expand(2, 1, 4, 1, 4, 14, 48).clone()
                h3[1] = 0
                bits3 = torch.randint(0, 2, (2, 1, link3.tb_size_bits), dtype=rdtype,
                                      generator=torch.Generator().manual_seed(5))
                y3 = link3._apply_ofdm(link3._transmitter(bits3) * link3._tx_amplitude_scale, h3)
                compiled_est = torch.compile(
                    link3._receiver._channel_estimator, backend="eager", fullgraph=True, isolate_recompiles=True,
                )
                for snr in (30.0, 300.0, None):
                    no = no_zero if snr is None else link3.noise_variance(snr)
                    h_hat, err_var = compiled_est(y3, no)
                    llr = link3._receiver._mimo_detector(y3, h_hat, err_var, no)
                    self.assertFalse(torch.isnan(llr).any().item())
                    self.assertFalse(torch.isinf(llr).any().item())
                    est_bits, crc_ok = link3._receiver(y3, no)
                    self.assertTrue(crc_ok[0].item())
                    self.assertTrue(torch.equal(est_bits[0].cpu(), bits3[0]))

            with self.subTest(case="noiseless_rank1_detectors", precision=precision):
                cfg1 = replace(
                    base, precision=precision,
                    carrier=replace(base.carrier, n_size_grid=4),
                    channel=replace(base.channel, kind="tdl", profile="C", num_rx_ant=2, estimator="lmmse"),
                )
                link1 = PuschLink(cfg1, external_channel=True)
                rng = np.random.default_rng(29)
                taps = (
                    (rng.normal(size=(1, 1, 2, 1, 1, 1, 1)) + 1j * rng.normal(size=(1, 1, 2, 1, 1, 1, 1)))
                    + 0.3 * (rng.normal(size=(1, 1, 2, 1, 1, 1, 1)) + 1j * rng.normal(size=(1, 1, 2, 1, 1, 1, 1)))
                    * np.exp(-2j * np.pi * tones / 48)
                )
                h1 = torch.tensor(taps, dtype=cdtype).expand(1, 1, 2, 1, 1, 14, 48)
                bits1 = torch.randint(0, 2, (1, 1, link1.tb_size_bits), dtype=rdtype,
                                      generator=torch.Generator().manual_seed(9))
                y1 = link1._apply_ofdm(link1._transmitter(bits1), h1)
                h_hat1, err_var1 = link1._receiver._channel_estimator(y1, no_zero)
                llr_r1 = link1._receiver._mimo_detector(y1, h_hat1, err_var1, no_zero)
                self.assertFalse(torch.isnan(llr_r1).any().item())
                self.assertFalse(torch.isinf(llr_r1).any().item())
                native_ld = LinearDetector(
                    "lmmse", "bit", "maxlog", link1.resource_grid,
                    StreamManagement(np.ones((1, 1), bool), 1), "qam", 2, precision=precision,
                )
                llr_ld = native_ld(y1, h_hat1, err_var1, no_zero)
                self.assertFalse(torch.isnan(llr_ld).any().item())
                self.assertFalse(torch.isinf(llr_ld).any().item())
                est_bits1, crc_ok1 = link1._receiver(y1, no_zero)
                self.assertTrue(crc_ok1.item())
                self.assertTrue(torch.equal(est_bits1.cpu(), bits1))

            with self.subTest(case="collinear_active_and_zero_pilot_faded_rank2", precision=precision):
                dmrs2 = replace(
                    base.pusch.dmrs, config_type=1, length=1, additional_position=1,
                    num_cdm_groups_without_data=2, port_set=(0, 2),
                )
                cfg2 = replace(
                    base, precision=precision,
                    carrier=replace(base.carrier, n_size_grid=4),
                    pusch=replace(base.pusch, num_antenna_ports=2, rank=2, precoding="non-codebook",
                                  mcs_table=3, mcs_index=0, dmrs=dmrs2),
                    channel=replace(base.channel, kind="tdl", profile="C", num_rx_ant=2, estimator="lmmse"),
                )
                link2 = PuschLink(cfg2, external_channel=True)
                bits2 = torch.randint(0, 2, (2, 1, link2.tb_size_bits), dtype=rdtype,
                                      generator=torch.Generator().manual_seed(13))
                x2 = link2._transmitter(bits2)
                # Active stream 0 occupies only rx=1 (exact antenna where fixed rx=k%A fallback
                # for stream 1 would land) and also test an arbitrary complex active vector.
                y_rx1 = torch.zeros((2, 1, 2, 14, 48), dtype=cdtype, device=x2.device)
                y_rx1[:, 0, 1] = x2[:, 0, 0]
                y_tilted = torch.zeros((2, 1, 2, 14, 48), dtype=cdtype, device=x2.device)
                y_tilted[:, 0, 0] = (1.0 + 2.0j) * x2[:, 0, 0]
                y_tilted[:, 0, 1] = (3.0 - 4.0j) * x2[:, 0, 0]
                compiled_est = torch.compile(
                    link2._receiver._channel_estimator, backend="eager", fullgraph=True, isolate_recompiles=True,
                )
                for y_case in (y_rx1, y_tilted):
                    for no in (no_zero, torch.tensor(1e-12, dtype=rdtype), link2.noise_variance(30.0)):
                        h_hat, err_var = compiled_est(y_case, no)
                        llr = link2._receiver._mimo_detector(y_case, h_hat, err_var, no)
                        self.assertFalse(torch.isnan(llr).any().item())
                        self.assertFalse(torch.isinf(llr).any().item())
                        est_bits, crc_ok = link2._receiver(y_case, no)
                        self.assertTrue(crc_ok.all().item())
                        self.assertTrue(torch.equal(est_bits.cpu(), bits2))

    def test_extreme_negative_snr_avoids_overflow_in_separable_and_non_separable(self):
        from pusch_baseline.link import PuschLink, make_adaptive_phy_graph_cache

        base = SimulationConfig()
        cases = (
            ("separable_rank1_single", "single", (-370.0, -385.0), 1, 1, 1, 2, (0,), 24),
            ("separable_rank2_single", "single", (-370.0, -385.0), 2, 2, 1, 2, (0, 1), 24),
            ("non_separable_rank3_single", "single", (-370.0, -385.0), 4, 3, 2, 1, (0, 1, 4), 24),
            ("separable_rank2_double", "double", (-3070.0, -3082.0), 2, 2, 1, 2, (0, 1), 24),
            ("non_separable_rank3_double", "double", (-3070.0, -3082.0), 4, 3, 2, 1, (0, 1, 4), 8),
        )
        for name, precision, snrs, num_ports, rank, length, num_cdm, ports, prb in cases:
            with self.subTest(case=name):
                rdtype = torch.float64 if precision == "double" else torch.float32
                cdtype = torch.complex128 if precision == "double" else torch.complex64
                num_rx = max(2, rank)
                dmrs = replace(
                    base.pusch.dmrs, config_type=1, length=length, additional_position=1,
                    num_cdm_groups_without_data=num_cdm, port_set=ports,
                )
                cfg = replace(
                    base,
                    precision=precision,
                    carrier=replace(base.carrier, n_size_grid=prb),
                    pusch=replace(
                        base.pusch, num_antenna_ports=num_ports, rank=rank,
                        precoding="codebook" if num_ports > rank else "non-codebook",
                        tpmi=0, mcs_index=5, dmrs=dmrs,
                    ),
                    channel=replace(base.channel, kind="tdl", num_rx_ant=num_rx, estimator="lmmse"),
                )
                link = PuschLink(cfg, external_channel=True, phy_graph_cache=make_adaptive_phy_graph_cache())
                nf = prb * 12
                h = torch.eye(num_rx, num_ports, dtype=cdtype).reshape(1, 1, num_rx, 1, num_ports, 1, 1)
                h = h.expand(1, 1, num_rx, 1, num_ports, 14, nf).clone()
                bits = torch.randint(
                    0, 2, (1, 1, link.tb_size_bits), dtype=rdtype,
                    generator=torch.Generator().manual_seed(61),
                )
                g = torch.Generator().manual_seed(67)
                std_noise = torch.complex(
                    torch.randn(1, 1, num_rx, 14, nf, dtype=rdtype, generator=g),
                    torch.randn(1, 1, num_rx, 14, nf, dtype=rdtype, generator=g),
                ) * (0.5 ** 0.5)
                signal = link.noiseless_signal(bits, h)
                compiled_est = torch.compile(
                    link._receiver._channel_estimator, backend="eager", fullgraph=True, isolate_recompiles=True,
                )

                for snr in snrs:
                    no = link.noise_variance(snr)
                    for y_case in (signal + no.sqrt() * std_noise.to(no.device), torch.zeros_like(signal)):
                        h_hat, err_var = compiled_est(y_case, no)
                        llr = link._receiver._mimo_detector(y_case, h_hat, err_var, no)
                        self.assertFalse(torch.isnan(h_hat).any().item())
                        self.assertFalse(torch.isinf(h_hat).any().item())
                        self.assertFalse(torch.isnan(err_var).any().item())
                        self.assertFalse(torch.isinf(err_var).any().item())
                        self.assertFalse(torch.isnan(llr).any().item())
                        self.assertFalse(torch.isinf(llr).any().item())
                    errs_first = link.count_block_errors(
                        1, no, channel_response=h, payload=bits, standard_noise=std_noise,
                    )
                    errs_graph = link.count_block_errors(
                        1, no, channel_response=h, payload=bits, standard_noise=std_noise,
                    )
                    self.assertEqual(errs_first, errs_graph)
