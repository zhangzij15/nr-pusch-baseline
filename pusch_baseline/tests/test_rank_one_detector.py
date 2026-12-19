"""Equivalence to Sionna's complete linear receiver for the single-stream case."""

from dataclasses import replace
import unittest

import numpy as np
import torch
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import LinearDetector

from pusch_baseline.config import SimulationConfig
from pusch_baseline.link import PuschLink
from pusch_baseline.rank_one_detector import RankOneDetector


class RankOneDetectorTests(unittest.TestCase):
    def test_variance_axes_preserve_antenna_weights_and_batch_size(self):
        base = SimulationConfig()
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=4))
        grid = PuschLink(cfg, external_channel=True).resource_grid
        detector = RankOneDetector(grid, 2, precision="single")
        y = torch.ones((1, 1, 2, 14, grid.fft_size), dtype=torch.complex64)
        y[:, :, 1] = -1
        h = torch.ones((1, 1, 2, 1, 1, 14, grid.fft_size), dtype=y.dtype)
        # Equal and opposite observations only cancel if the two variances are equal.
        error = torch.tensor([0.1, 1.0])[:, None, None].expand(2, 14, grid.fft_size)
        expected = detector(y, h, error[None, None, :, None, None], 0.25)
        self.assertTrue(torch.any(expected != 0))
        with self.subTest(layout="antenna, symbol, subcarrier"):
            torch.testing.assert_close(detector(y, h, error, 0.25), expected)
        with self.subTest(layout="full-grid noise"):
            torch.testing.assert_close(detector(y, h, 0.25, error[None, None]), expected)
        for name, var, noise in (
            ("extra layer", torch.ones(1, 1, 2, 1, 2, 14, grid.fft_size), 0.25),
            ("extra batch", torch.ones(2, 1, 1, 1, 1, 1, 1), 0.25),
            ("extra noise batch", 0.0, torch.ones(2)),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                detector(y, h, var, noise)

    def test_conjugate_view_with_shared_data_and_dmrs_symbols(self):
        base = SimulationConfig()
        cfg = replace(
            base, carrier=replace(base.carrier, n_size_grid=4),
            pusch=replace(base.pusch, dmrs=replace(base.pusch.dmrs, num_cdm_groups_without_data=1)),
        )
        grid = PuschLink(cfg, external_channel=True).resource_grid
        detector = RankOneDetector(grid, 2, precision="single")
        y = torch.full((1, 1, 1, 14, grid.fft_size), 1 + 2j, dtype=torch.complex64).conj()
        h = torch.ones((1, 1, 1, 1, 1, 14, grid.fft_size), dtype=y.dtype)
        expected = detector(y.resolve_conj(), h, 0.0, 0.5)
        torch.testing.assert_close(detector(y, h, 0.0, 0.5), expected)
        compiled = torch.compile(detector, backend="eager", fullgraph=True, isolate_recompiles=True)
        torch.testing.assert_close(compiled(y, h, 0.0, 0.5), expected)

    def test_llrs_match_native_receiver_with_broadcast_and_per_antenna_noise(self):
        base = SimulationConfig()
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=6))
        grid = PuschLink(cfg, external_channel=True).resource_grid
        fast = RankOneDetector(grid, 4, precision="single")
        native = LinearDetector(
            "lmmse", "bit", "maxlog", grid, StreamManagement(np.ones((1, 1), bool), 1), "qam", 4,
        )

        rng = np.random.default_rng(23)
        shape = (2, 1, 8, 14, grid.fft_size)
        h = torch.tensor(rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=torch.complex64)
        y = torch.tensor(rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=torch.complex64)
        h = h[:, :, :, None, None]
        err_var = torch.tensor(rng.uniform(0.1, 0.4, size=h.shape[1:]), dtype=torch.float32)
        branch_noise = torch.tensor(rng.uniform(0.2, 1.2, size=shape[:3]), dtype=torch.float32)

        for error, noise in ((torch.tensor(0.0), torch.tensor(0.6)), (err_var, branch_noise)):
            with self.subTest(noise_shape=noise.shape):
                expected = native(y, h, error, noise)
                got = fast(y, h, error, noise)
                np.testing.assert_allclose(got.cpu().numpy(), expected.cpu().numpy(), atol=2e-4, rtol=2e-4)

    def test_zero_effective_channel_has_erasure_llrs(self):
        base = SimulationConfig()
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=6))
        grid = PuschLink(cfg, external_channel=True).resource_grid
        detector = RankOneDetector(grid, 2, precision="single")
        y = torch.ones((1, 1, 8, 14, grid.fft_size), dtype=torch.complex64)
        h = torch.zeros((1, 1, 8, 1, 1, 14, grid.fft_size), dtype=torch.complex64)
        llrs = detector(y, h, torch.tensor(0.1), torch.tensor(0.5))
        np.testing.assert_array_equal(llrs.cpu().numpy(), 0)

    def test_err_var_rank_less_than_seven_aligns_cleanly(self):
        base = SimulationConfig()
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=4))
        grid = PuschLink(cfg, external_channel=True).resource_grid
        detector = RankOneDetector(grid, 4, precision="single")
        rng = np.random.default_rng(31)
        shape = (2, 1, 4, 14, grid.fft_size)
        h = torch.tensor(rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=torch.complex64)[:, :, :, None, None]
        y = torch.tensor(rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=torch.complex64)
        no = torch.tensor(0.25, dtype=torch.float32)

        ref = detector(y, h, torch.tensor(0.15, dtype=torch.float32), no)
        for ev_shape in ((2,), (2, 1, 4), (2, 1, 4, 14, grid.fft_size), (1, 4, 1, 1, 14, grid.fft_size), h.shape):
            with self.subTest(ev_shape=ev_shape):
                ev = torch.full(ev_shape, 0.15, dtype=torch.float32)
                runner = (
                    torch.compile(detector, backend="eager", fullgraph=True, isolate_recompiles=True)
                    if ev_shape == (2, 1, 4, 14, grid.fft_size) else detector
                )
                got = runner(y, h, ev, no)
                np.testing.assert_allclose(got.cpu().numpy(), ref.cpu().numpy(), atol=1e-5, rtol=1e-5)

        per_batch = torch.tensor([0.1, 0.4], dtype=torch.float32)
        got_batch = detector(y, h, per_batch, no)
        expected_batch = detector(y, h, per_batch.reshape(2, 1, 1, 1, 1, 1, 1), no)
        np.testing.assert_allclose(got_batch.cpu().numpy(), expected_batch.cpu().numpy(), atol=1e-6, rtol=1e-6)

    def test_extreme_snr_and_zero_variance_avoid_overflow_and_nan(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            channel=replace(base.channel, kind="custom", num_rx_ant=8, estimator="perfect"),
        )
        link = PuschLink(cfg, external_channel=True)
        h = torch.full((1, 1, 8, 1, 1, 14, link.resource_grid.fft_size), 8.0, dtype=torch.complex64)
        for no in (link.noise_variance(370.0), torch.tensor(0.0, dtype=torch.float32)):
            with self.subTest(no=float(no)):
                self.assertEqual(link.count_block_errors(1, no, channel_response=h), 0)

        for precision, rdtype, cdtype in (
            ("single", torch.float32, torch.complex64),
            ("double", torch.float64, torch.complex128),
        ):
            with self.subTest(precision=precision):
                det = RankOneDetector(link.resource_grid, 4, precision=precision)
                y = torch.ones((1, 1, 8, 14, link.resource_grid.fft_size), dtype=cdtype)
                h_active = torch.ones((1, 1, 8, 1, 1, 14, link.resource_grid.fft_size), dtype=cdtype)
                h_zero = torch.zeros_like(h_active)
                zero = torch.tensor(0.0, dtype=rdtype)
                llrs_active = det(y, h_active, zero, zero)
                self.assertFalse(torch.isnan(llrs_active).any().item())
                self.assertFalse(torch.isinf(llrs_active).any().item())
                llrs_zero = det(y, h_zero, zero, zero)
                np.testing.assert_array_equal(llrs_zero.cpu().numpy(), 0)
                mixed_no = torch.tensor([[[0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]], dtype=rdtype)
                llrs_mixed = det(y, h_active, zero, mixed_no)
                self.assertFalse(torch.isnan(llrs_mixed).any().item())
                self.assertFalse(torch.isinf(llrs_mixed).any().item())

    def test_lmmse_zero_channel_fallback_at_extreme_snr_matches_native_detector(self):
        from pusch_baseline.link import make_adaptive_phy_graph_cache

        base = SimulationConfig()
        for precision, snrs, rdtype, cdtype in (
            ("single", (290.0, 300.0), torch.float32, torch.complex64),
            ("double", (3000.0,), torch.float64, torch.complex128),
        ):
            cfg = replace(
                base,
                precision=precision,
                carrier=replace(base.carrier, n_size_grid=4),
                channel=replace(base.channel, kind="tdl", num_rx_ant=2, estimator="lmmse"),
            )
            eager_link = PuschLink(cfg, external_channel=True)
            graph_link = PuschLink(cfg, external_channel=True, phy_graph_cache=make_adaptive_phy_graph_cache())
            native = LinearDetector(
                "lmmse", "bit", "maxlog", eager_link.resource_grid,
                StreamManagement(np.ones((1, 1), bool), 1), "qam", 2, precision=precision,
            )
            h0 = torch.zeros(1, 1, 2, 1, 1, 14, 48, dtype=cdtype)
            zero_bits = torch.zeros(1, 1, eager_link.tb_size_bits, dtype=rdtype)
            nonzero_bits = torch.randint(
                0, 2, (1, 1, eager_link.tb_size_bits), dtype=rdtype,
                generator=torch.Generator().manual_seed(41),
            )
            std_noise = torch.complex(
                torch.randn(1, 1, 2, 14, 48, dtype=rdtype, generator=torch.Generator().manual_seed(43)),
                torch.randn(1, 1, 2, 14, 48, dtype=rdtype, generator=torch.Generator().manual_seed(47)),
            ) * (0.5 ** 0.5)
            y_zero = eager_link.noiseless_signal(zero_bits, h0)

            for snr in snrs:
                with self.subTest(precision=precision, snr=snr):
                    no = eager_link.noise_variance(snr)
                    h_hat, err_var = eager_link._receiver._channel_estimator(y_zero, no)
                    llr_r1 = eager_link._receiver._mimo_detector(y_zero, h_hat, err_var, no)
                    llr_lin = native(y_zero, h_hat, err_var, no)
                    self.assertFalse(torch.isnan(llr_r1).any().item())
                    self.assertFalse(torch.isinf(llr_r1).any().item())
                    np.testing.assert_array_equal(llr_r1.cpu().numpy(), 0)
                    np.testing.assert_array_equal(llr_r1.cpu().numpy(), llr_lin.cpu().numpy())

                    _, crc_ok = eager_link._receiver(y_zero, no)
                    if precision == "single":
                        self.assertFalse(crc_ok.item())
                    self.assertEqual(
                        eager_link.count_block_errors(
                            1, no, channel_response=h0, payload=nonzero_bits,
                            standard_noise=torch.zeros_like(y_zero),
                        ),
                        1,
                    )
                    for _ in range(2):
                        self.assertEqual(
                            graph_link.count_block_errors(
                                1, no, channel_response=h0, payload=nonzero_bits,
                                standard_noise=torch.zeros_like(y_zero),
                            ),
                            1,
                        )

                    # Noisy observation with zero true channel keeps fallback h_hat ~ 1e-5 * sqrt(no).
                    y_noisy = no.sqrt() * std_noise.to(no.device)
                    h_hat_n, err_var_n = eager_link._receiver._channel_estimator(y_noisy, no)
                    llr_r1_n = eager_link._receiver._mimo_detector(y_noisy, h_hat_n, err_var_n, no)
                    llr_lin_n = native(y_noisy, h_hat_n, err_var_n, no)
                    self.assertFalse(torch.isnan(llr_r1_n).any().item())
                    self.assertFalse(torch.isinf(llr_r1_n).any().item())
                    np.testing.assert_allclose(llr_r1_n.cpu().numpy(), llr_lin_n.cpu().numpy(), atol=2e-5, rtol=1e-3)

    def test_extreme_channel_scales_avoid_underflow_overflow_and_match_native(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            channel=replace(base.channel, kind="tdl", num_rx_ant=2, estimator="lmmse"),
        )
        grid = PuschLink(cfg, external_channel=True).resource_grid

        cases = (
            ("single", torch.float32, torch.complex64, (1e-30, 1e-20, 5e-20), (1e20, 1e30), 1e-15, 1e-30, 5e-4),
            ("double", torch.float64, torch.complex128, (1e-200, 1e-160), (1e160, 1e200), 1e-150, 1e-300, 1e-10),
        )
        for precision, rdtype, cdtype, weak_scales, huge_scales, paired_h, paired_no, tol in cases:
            with self.subTest(precision=precision):
                det = RankOneDetector(grid, 2, precision=precision)
                compiled = torch.compile(det, backend="eager", fullgraph=True, isolate_recompiles=True)
                native = LinearDetector(
                    "lmmse", "bit", "maxlog", grid,
                    StreamManagement(np.ones((1, 1), bool), 1), "qam", 2, precision=precision,
                )
                zero = torch.tensor(0.0, dtype=rdtype)
                one = torch.tensor(1.0, dtype=rdtype)
                y_one = torch.ones((1, 1, 2, 14, grid.fft_size), dtype=cdtype)
                h_one = torch.ones((1, 1, 2, 1, 1, 14, grid.fft_size), dtype=cdtype)
                ref_noiseless = det(y_one, h_one, zero, zero)

                for scale in weak_scales + huge_scales:
                    y_s = torch.full((1, 1, 2, 14, grid.fft_size), scale, dtype=cdtype)
                    h_s = torch.full((1, 1, 2, 1, 1, 14, grid.fft_size), scale, dtype=cdtype)
                    llr_matched = compiled(y_s, h_s, zero, one)
                    self.assertFalse(torch.isnan(llr_matched).any().item())
                    self.assertFalse(torch.isinf(llr_matched).any().item())
                    if scale in weak_scales and scale <= (1e-20 if precision == "single" else 1e-160):
                        np.testing.assert_array_equal(llr_matched.cpu().numpy(), 0)
                    elif scale in huge_scales:
                        self.assertGreater(float(llr_matched.abs().max()), 0.0)
                        np.testing.assert_array_equal(
                            torch.sign(llr_matched).cpu().numpy(), torch.sign(ref_noiseless).cpu().numpy(),
                        )

                    # Large observation over a weak channel must not overflow the max-log demapper.
                    llr_mismatch = compiled(y_one, h_s, zero, one)
                    self.assertFalse(torch.isnan(llr_mismatch).any().item())
                    self.assertFalse(torch.isinf(llr_mismatch).any().item())

                # Paired tiny channel and tiny noise must stay in parity with Sionna LinearDetector.
                rng = np.random.default_rng(53)
                shape = (2, 1, 2, 14, grid.fft_size)
                h_p = torch.tensor(
                    (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * paired_h, dtype=cdtype,
                )[:, :, :, None, None]
                x_p = torch.tensor(
                    (rng.normal(size=(2, 1, 1, 14, grid.fft_size)) + 1j * rng.normal(size=(2, 1, 1, 14, grid.fft_size))) * 0.7,
                    dtype=cdtype,
                )
                n_p = torch.tensor(
                    (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * (0.5 * paired_no) ** 0.5,
                    dtype=cdtype,
                )
                y_p = h_p[:, :, :, 0, 0] * x_p + n_p
                no_p = torch.tensor(rng.uniform(0.5, 2.0, size=(2, 1, 2)) * paired_no, dtype=rdtype)
                ev_p = torch.tensor(rng.uniform(0.1, 0.4, size=h_p.shape) * paired_no, dtype=rdtype)
                got_p = compiled(y_p, h_p, ev_p, no_p)
                exp_p = native(y_p, h_p, ev_p, no_p)
                np.testing.assert_allclose(got_p.cpu().numpy(), exp_p.cpu().numpy(), atol=tol, rtol=tol)

                # Inactive antenna with tiny noise must not suppress an active antenna with larger noise.
                h_dead = torch.zeros((1, 1, 2, 1, 1, 14, grid.fft_size), dtype=cdtype)
                h_dead[:, :, 1] = 1.0 + 0.5j
                y_dead = torch.full((1, 1, 2, 14, grid.fft_size), 1.0 - 0.5j, dtype=cdtype)
                no_dead = torch.tensor([[[paired_no, 1.0]]], dtype=rdtype)
                np.testing.assert_allclose(
                    compiled(y_dead, h_dead, zero, no_dead).cpu().numpy(),
                    native(y_dead, h_dead, zero, no_dead).cpu().numpy(),
                    atol=tol,
                    rtol=tol,
                )

