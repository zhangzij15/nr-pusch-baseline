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
                np.testing.assert_allclose(got, expected, atol=2e-4, rtol=2e-4)

    def test_zero_effective_channel_has_erasure_llrs(self):
        base = SimulationConfig()
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=6))
        grid = PuschLink(cfg, external_channel=True).resource_grid
        detector = RankOneDetector(grid, 2, precision="single")
        y = torch.ones((1, 1, 8, 14, grid.fft_size), dtype=torch.complex64)
        h = torch.zeros((1, 1, 8, 1, 1, 14, grid.fft_size), dtype=torch.complex64)
        llrs = detector(y, h, torch.tensor(0.1), torch.tensor(0.5))
        np.testing.assert_array_equal(llrs, 0)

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
                np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)

        per_batch = torch.tensor([0.1, 0.4], dtype=torch.float32)
        got_batch = detector(y, h, per_batch, no)
        expected_batch = detector(y, h, per_batch.reshape(2, 1, 1, 1, 1, 1, 1), no)
        np.testing.assert_allclose(got_batch, expected_batch, atol=1e-6, rtol=1e-6)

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
                np.testing.assert_array_equal(llrs_zero, 0)
                mixed_no = torch.tensor([[[0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]], dtype=rdtype)
                llrs_mixed = det(y, h_active, zero, mixed_no)
                self.assertFalse(torch.isnan(llrs_mixed).any().item())
                self.assertFalse(torch.isinf(llrs_mixed).any().item())

