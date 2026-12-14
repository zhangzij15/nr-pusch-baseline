"""Regression tests for channel, SRS, adaptation, and adaptive-simulation audit fixes."""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch
from sionna.phy.channel.tr38901 import CDL, TDL, PanelArray

from pusch_baseline.adaptation import (
    _effective_sinr_metrics,
    _prb_channel_modes,
    _score_rank2_precoders,
    _wideband_shrunk_prb_grams,
    select_grant,
    select_grants,
)
from pusch_baseline.adaptive_simulation import simulate_adaptive
from pusch_baseline.config import (
    AdaptationSettings,
    CarrierSettings,
    ChannelSettings,
    PuschSettings,
    SimulationConfig,
    SweepSettings,
)
from pusch_baseline.continuous_channel import ContinuousCir, sample_slot_cir
from pusch_baseline.link import PairedCir, _OrientationSampledCdl
from pusch_baseline.srs import SrsEstimator


class AuditChannelFixesTests(unittest.TestCase):
    def test_prb_channel_modes_suppresses_upstream_matmul_cancellation(self):
        rng = np.random.default_rng(123)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
        a = rng.standard_normal((12, 4)) + 1j * rng.standard_normal((12, 4))
        h_rank1 = a[:, :, None] * q[:, 0].conj()[None, None, :]

        # Pure Rank-1 channel with orthogonal Rank-2 precoder: Rank 1 must win tie-break.
        candidates = {
            (1, 0, 5): (q[:, :1], 500),
            (2, 0, 5): (q[:, :2], 1000),
        }
        for noise in (1e-35, 1e-40):
            with self.subTest(noise=noise):
                dec = select_grants(
                    h_rank1, noise, candidates, None, 0.0,
                    {"both": list(candidates), "rank2": [(2, 0, 5)]},
                )
                self.assertEqual(dec["both"][0], (1, 0, 5))
                self.assertLessEqual(dec["rank2"][1], 150.0 + 1e-9)

        # Pure Rank-2 channel with orthogonal Rank-3 precoder.
        a2 = rng.standard_normal((12, 4)) + 1j * rng.standard_normal((12, 4))
        h_rank2 = h_rank1 + a2[:, :, None] * q[:, 1].conj()[None, None, :]
        _, sinr_r3 = select_grant(h_rank2, 1e-36, {(3, 0, 5): (q[:, :3], 1500)}, {5: 0.0}, 0.0)
        self.assertLessEqual(sinr_r3, 200.0 + 1e-9)

        # Rank-1 Wiener shrink_filter with precoder aligned to surviving and null eigenvectors.
        h_srs = h_rank1 * 3.0 + (rng.standard_normal((12, 4, 4)) + 1j * rng.standard_normal((12, 4, 4))) * 0.05
        _, _, _, sch, sf = _wideband_shrunk_prb_grams(h_srs, 0.1, 1e-36)
        _, evecs = np.linalg.eigh(sf)
        w_aligned = np.column_stack([evecs[:, -1], evecs[:, 0]])
        vals, _ = _prb_channel_modes(sch, 0, w_aligned, sf)
        self.assertEqual(vals[1], 0.0)
        _, sinr_shr = select_grant(h_srs, 1e-36, {(2, 0, 5): (w_aligned, 1000)}, {5: 0.0}, 0.0, srs_error_variance=0.1)
        self.assertLessEqual(sinr_shr, 150.0 + 1e-9)

    def test_null_precoders_and_near_boundary_gram_modes(self):
        # Completely null Rank-1, Rank-2, and Rank-3 precoders on a Rank-1 channel.
        for seed in range(5):
            rng = np.random.default_rng(seed)
            q, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
            a = rng.standard_normal((12, 8)) + 1j * rng.standard_normal((12, 8))
            h_rank1 = a[:, :, None] * q[:, 0].conj()[None, None, :]
            for rank, cols in ((1, q[:, 1:2]), (2, q[:, 1:3]), (3, q[:, 1:4])):
                _, sinr = select_grant(h_rank1, 1e-20, {(rank, 0, 5): (cols, 500 * rank)}, {5: 0.0}, 0.0)
                self.assertAlmostEqual(sinr, -300.0, places=9)

        # Nearly collinear Rank-2 precoder whose weak mode is just above eps*rows*lam1.
        rng = np.random.default_rng(123)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
        _ = rng.standard_normal((12, 4)) + 1j * rng.standard_normal((12, 4))
        _ = rng.standard_normal((12, 4, 4)) + 1j * rng.standard_normal((12, 4, 4))
        h_t = rng.standard_normal((1, 4, 4)) + 1j * rng.standard_normal((1, 4, 4))
        w_col = np.column_stack([q[:, 0], q[:, 0] + 1e-7 * q[:, 1]])
        no = 1e-18
        tx_gram, tc, sno, sch, sf = _wideband_shrunk_prb_grams(h_t, 0.1, no)
        tx_trace = np.maximum(np.trace(tx_gram, axis1=-2, axis2=-1).real, 0.0)
        s2, _ = _score_rank2_precoders(tx_gram, tc, sno, [w_col], sch, sf, tx_gram_trace=tx_trace)
        g = w_col.conj().T @ tx_gram @ w_col
        es, _ = _effective_sinr_metrics(
            g, sno, tc, scaled_channel=sch, precoder=w_col, shrink_filter=sf, tx_gram_trace=tx_trace,
        )
        vals, vh = _prb_channel_modes(sch, 0, w_col, sf)
        e_modes = 1.0 / (1.0 + vals / sno)
        layer_err = np.sum(np.abs(vh.conj().T)**2 * e_modes[None, :], axis=-1)
        exact_sinr = 10.0 * math.log10(max(math.expm1(-np.log(np.clip(layer_err, 1e-30, 1.0)).mean()), 1e-30))
        self.assertAlmostEqual(s2[0], exact_sinr, places=6)
        self.assertAlmostEqual(es, exact_sinr, places=6)

        # Normal SNR stays on the fast Gram path without calling _prb_channel_modes.
        h_norm = (rng.standard_normal((48, 8, 4)) + 1j * rng.standard_normal((48, 8, 4))) / math.sqrt(2.0)
        cands = {(1, 0, 5): (q[:, :1], 500), (2, 0, 5): (q[:, :2], 1000), (4, 0, 5): (q, 2000)}
        with patch("pusch_baseline.adaptation._prb_channel_modes", side_effect=AssertionError("unexpected SVD")):
            select_grants(h_norm, 1e-4, cands, {5: 0.0}, 0.0, {"all": list(cands)})

    def test_subnormal_channel_scales_without_warnings_or_crash(self):
        rng = np.random.default_rng(7)
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
        cands = {
            (1, 0, 5): (q[:, :1], 500),
            (2, 0, 5): (q[:, :2], 1000),
            (3, 0, 5): (q[:, :3], 1500),
            (4, 0, 5): (q[:, :4], 2000),
        }
        h_sub = np.full((12, 4, 4), 1e-320 + 0j, dtype=np.complex128)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for srs_err in (None, 1.0, 1e-308):
                res = select_grants(h_sub, 1.0, cands, {5: 0.0}, 0.0, {"all": list(cands)}, srs_error_variance=srs_err)
                _, sinr = res["all"]
                self.assertTrue(math.isfinite(sinr))
                self.assertAlmostEqual(sinr, -300.0)
        self.assertEqual(caught, [])

    def test_continuous_cir_cache_invalidates_on_cdl_and_tdl_mutations(self):
        ut = PanelArray(1, 1, "single", "V", "omni", 3.5e9, precision="double")
        bs = PanelArray(1, 2, "single", "V", "38.901", 3.5e9, precision="double")
        cdl = CDL("D", 100e-9, 3.5e9, ut, bs, direction="uplink", min_speed=10.0, max_speed=10.0,
                  spec_version="16.1", precision="double")
        cir_c = ContinuousCir(cdl, seed=42)
        cir_c.sample([0, 1], 1000.0)
        phases, topo, _, rays = cir_c._state

        # Replace velocities.
        topo.velocities = topo.velocities * 2.0
        got, _ = cir_c.sample([0, 1], 1000.0)
        ref, _ = ContinuousCir._sample_cdl_state(cdl, cir_c._state, np.array([0.0, 1.0]) / 1000.0)
        torch.testing.assert_close(got, ref)

        # In-place velocities mutation.
        topo.velocities.mul_(0.5)
        got, _ = cir_c.sample([0, 1], 1000.0)
        ref, _ = ContinuousCir._sample_cdl_state(cdl, cir_c._state, np.array([0.0, 1.0]) / 1000.0)
        torch.testing.assert_close(got, ref)

        # Add blockage_loss_db.
        rays.blockage_loss_db = torch.full_like(rays.powers, 10.0)
        got, _ = cir_c.sample([0, 1], 1000.0)
        ref, _ = ContinuousCir._sample_cdl_state(cdl, cir_c._state, np.array([0.0, 1.0]) / 1000.0)
        torch.testing.assert_close(got, ref)

        # In-place phase mutation.
        phases.zero_()
        got, _ = cir_c.sample([0, 1], 1000.0)
        ref, _ = ContinuousCir._sample_cdl_state(cdl, cir_c._state, np.array([0.0, 1.0]) / 1000.0)
        torch.testing.assert_close(got, ref)

        # TDL spatial correlation and in-place phi mutation.
        tdl = TDL("C", 100e-9, 3.5e9, min_speed=10.0, max_speed=10.0, num_rx_ant=2, num_tx_ant=2,
                  spec_version="16.1", precision="double")
        cir_t = ContinuousCir(tdl, seed=42)
        cir_t.sample([0, 1], 1000.0)
        tdl._rx_corr_mat_sqrt = torch.tensor(
            [[1.0, 0.0], [0.8, 0.6]], dtype=torch.complex128,
        ).reshape(1, 1, 1, 1, 1, 2, 2)
        got, _ = cir_t.sample([0, 1], 1000.0)
        ref, _ = ContinuousCir._sample_tdl_state(tdl, cir_t._state, np.array([0.0, 1.0]) / 1000.0)
        torch.testing.assert_close(got, ref)

        cir_t._state[2].zero_()
        got, _ = cir_t.sample([0, 1], 1000.0)
        ref, _ = ContinuousCir._sample_tdl_state(tdl, cir_t._state, np.array([0.0, 1.0]) / 1000.0)
        torch.testing.assert_close(got, ref)

        # TDL with spatial_corr_mat (where Sionna omits _rx_corr_mat_sqrt / _tx_corr_mat_sqrt).
        spatial_mat = torch.eye(4, dtype=torch.complex128)
        tdl_sp = TDL("C", 100e-9, 3.5e9, min_speed=10.0, max_speed=10.0, num_rx_ant=2, num_tx_ant=2,
                     spatial_corr_mat=spatial_mat, spec_version="16.1", precision="double")
        cir_sp = ContinuousCir(tdl_sp, seed=42)
        cir_sp.sample([0, 1], 1000.0)
        tdl_sp._spatial_corr_mat_sqrt = (2.0 * torch.eye(4, dtype=torch.complex128)).reshape(1, 1, 1, 1, 1, 4, 4)
        got, _ = cir_sp.sample([0, 1], 1000.0)
        ref, _ = ContinuousCir._sample_tdl_state(tdl_sp, cir_sp._state, np.array([0.0, 1.0]) / 1000.0)
        torch.testing.assert_close(got, ref)

    def test_sample_slot_cir_orientation_batch_order_and_validation(self):
        ut = PanelArray(1, 2, "single", "V", "omni", 3.5e9, precision="double")
        bs = PanelArray(2, 2, "single", "V", "38.901", 3.5e9, precision="double")
        models = tuple(
            CDL("C", 100e-9, 3.5e9, ut, bs, direction="uplink",
                ut_orientation=[math.radians(y), 0.0, 0.0],
                min_speed=10.0, max_speed=10.0, spec_version="16.1", precision="double")
            for y in (0.0, 90.0, 180.0, 270.0)
        )
        osc = _OrientationSampledCdl(models, seed=1234)
        paired = PairedCir(osc, seed=1234)
        fs = 14 / 0.0005
        g_call, d_call = paired(4, 14, fs)
        paired.rewind()
        times = np.arange(14) / fs
        g_samp, d_samp = paired.sample(4, times, fs, precision="double")
        torch.testing.assert_close(g_samp, g_call, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(d_samp, d_call, atol=0.0, rtol=0.0)

        for bad_batch in (0, -1, True, False, 1.5):
            with self.subTest(bad_batch=bad_batch), self.assertRaises(ValueError):
                sample_slot_cir(osc, bad_batch, times, fs)

        # Precision mismatch rejected for built-in CDL/TDL/OrientationSampledCdl.
        tdl = TDL("C", 100e-9, 3.5e9, min_speed=10.0, max_speed=10.0, num_rx_ant=2, num_tx_ant=2,
                  spec_version="16.1", precision="double")
        for model in (models[0], osc, tdl):
            with self.assertRaises(ValueError):
                ContinuousCir(model, seed=1, precision="single")
            with self.assertRaises(ValueError):
                sample_slot_cir(model, 1, [0.0, 1e-4], 1000.0, precision="single")

        # Subclustering raises explicit NotImplementedError rather than crashing on None.
        cdl_sub = models[0]
        cdl_sub._cir_gen._subclustering = True
        try:
            cir_sub = ContinuousCir(cdl_sub, seed=1)
            with self.assertRaises(NotImplementedError):
                cir_sub.sample([0, 1], 1000.0)
        finally:
            cdl_sub._cir_gen._subclustering = False

    def test_adaptive_simulation_progress_and_api_guards(self):
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=1, rank=1, precoding="non-codebook", tpmi=0, mcs_index=14),
            channel=ChannelSettings(kind="awgn", num_rx_ant=1, estimator="perfect"),
            sweep=SweepSettings(snr_db=(-20.0, 20.0), num_tb_per_snr=10, min_tb_per_snr=3,
                                target_block_errors=2, seed=1),
            adaptation=AdaptationSettings(srs_period_slots=2, mcs_thresholds_db=((14, 0.0),), srs_estimator="perfect"),
        )
        cfg.validate()
        events = []
        simulate_adaptive(cfg, {"num_rx_ant": 1}, None, None, on_progress=lambda p, d, t: events.append((p, d, t)))
        done_values = [d for _, d, _ in events]
        self.assertEqual(done_values, list(range(1, 11)))

        # All SNRs stopping early still emits final completion (tb_limit) once without spam.
        cfg_all_early = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=1, rank=1, precoding="non-codebook", tpmi=0, mcs_index=14),
            channel=ChannelSettings(kind="awgn", num_rx_ant=1, estimator="perfect"),
            sweep=SweepSettings(snr_db=(-20.0, -18.0), num_tb_per_snr=10, min_tb_per_snr=3,
                                target_block_errors=2, seed=1),
            adaptation=AdaptationSettings(srs_period_slots=2, mcs_thresholds_db=((14, 0.0),), srs_estimator="perfect"),
        )
        cfg_all_early.validate()
        early_events = []
        simulate_adaptive(cfg_all_early, {"num_rx_ant": 1}, None, None,
                          on_progress=lambda p, d, t: early_events.append((p, d, t)))
        self.assertEqual([d for _, d, _ in early_events], [1, 2, 10])

        # Direct API guards for multi-variant + target_block_errors and mutually exclusive args.
        cfg_cb = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0, mcs_index=5),
            channel=ChannelSettings(kind="tdl", num_rx_ant=4, estimator="perfect"),
            sweep=SweepSettings(snr_db=(0.0,), num_tb_per_snr=4, min_tb_per_snr=2, target_block_errors=1, seed=1),
            adaptation=AdaptationSettings(srs_period_slots=2, rank_tpmi_candidates=((1, 0), (1, 1)),
                                          mcs_thresholds_db=((5, 0.0),)),
        )
        cfg_cb.validate()
        with self.assertRaises(ValueError):
            simulate_adaptive(cfg_cb, {"num_rx_ant": 4}, None, None, codebooks={"a": (0,), "b": (1,)})
        with self.assertRaises(ValueError):
            simulate_adaptive(cfg_cb, {"num_rx_ant": 4}, None, None, receiver_variants={"a": ("perfect", "perfect")})
        cfg_fixed = SimulationConfig(
            carrier=cfg_cb.carrier, pusch=cfg_cb.pusch, channel=cfg_cb.channel,
            sweep=SweepSettings(snr_db=(0.0,), num_tb_per_snr=2, seed=1),
            adaptation=cfg_cb.adaptation,
        )
        with self.assertRaises(ValueError):
            simulate_adaptive(cfg_fixed, {"num_rx_ant": 4}, None, None,
                              codebooks={"a": (0,)}, receiver_variants={"a": ("perfect", "perfect")})

    def test_srs_estimate_from_observation_validates_shape_and_preserves_dtype(self):
        est = SrsEstimator(4, 12, 0)
        h = np.ones((2, 4, 14, 144), dtype=np.complex64)
        obs64, noise64 = est.prepare_pilots(est.sample_pilots(h), np.random.default_rng(1))

        # Complex128 noise does not upcast complex64 observation output.
        got = est.estimate_from_observation(obs64, 0.1, noise64.astype(np.complex128))
        self.assertEqual(got.dtype, np.complex64)
        expected = est.estimate_from_observation(obs64, 0.1, noise64)
        np.testing.assert_allclose(got, expected, atol=1e-6)

        # Invalid observation shapes / non-complex dtypes / mismatched noise shapes raise ValueError.
        with self.assertRaises(ValueError):
            est.estimate_from_observation(obs64.real, 0.0)
        with self.assertRaises(ValueError):
            est.estimate_from_observation(obs64[0], 0.0)
        with self.assertRaises(ValueError):
            est.estimate_from_observation(obs64[:, :2, :], 0.0)
        with self.assertRaises(ValueError):
            est.estimate_from_observation(obs64, 0.1, noise64[:1])
        with self.assertRaises(ValueError):
            est.estimate_from_observation(obs64, 0.1, noise64.real)


if __name__ == "__main__":
    unittest.main()
