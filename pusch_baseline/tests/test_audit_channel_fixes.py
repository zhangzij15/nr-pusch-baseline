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
    select_mcs_for_precoder,
)
from pusch_baseline.adaptive_simulation import SoundingChannel, simulate_adaptive, sounding_epochs
from pusch_baseline.config import (
    AdaptationSettings,
    CarrierSettings,
    ChannelSettings,
    OllaSettings,
    PuschSettings,
    SimulationConfig,
    SweepSettings,
)
from pusch_baseline.continuous_channel import ContinuousCir, _normal_cp_symbol_starts, sample_slot_cir
from pusch_baseline.link import PairedCir, _OrientationSampledCdl
from pusch_baseline.mcs_stability import assess_mcs_stability
from pusch_baseline.olla import McsIndexController, OllaController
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

    def test_mcs_stability_rejects_nonfinite_bool_and_invalid_failed_flags(self):
        valid = [(10, i == 0) for _ in range(3) for i in range(10)]
        # Non-finite or bool MCS values raise ValueError (even with fewer than 3*window_tb samples).
        for bad_mcs in (float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "10"):
            with self.subTest(bad_mcs=bad_mcs):
                with self.assertRaises(ValueError):
                    assess_mcs_stability(
                        [(bad_mcs, False)] + valid[1:],
                        window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=1.0,
                    )
                with self.assertRaises(ValueError):
                    assess_mcs_stability(
                        [(bad_mcs, False)],
                        window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=1.0,
                    )
        # Non-boolean failed flags raise ValueError; np.bool_ is accepted.
        for bad_failed in (0, 1, 2, "false", None, float("nan")):
            with self.subTest(bad_failed=bad_failed), self.assertRaises(ValueError):
                assess_mcs_stability(
                    [(10, bad_failed)] + valid[1:],
                    window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=1.0,
                )
        np_samples = [(np.int64(10), np.bool_(i == 0)) for _ in range(3) for i in range(10)]
        res = assess_mcs_stability(
            np_samples, window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=1.0,
        )
        self.assertTrue(res["stable"])
        # Huge constant finite MCS avoids overflow in mean_mcs; opposing extremes reject overflowing spread.
        huge = assess_mcs_stability(
            [(1e308, i == 0) for _ in range(3) for i in range(10)],
            window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=1.0,
        )
        self.assertTrue(huge["stable"])
        self.assertEqual(huge["mcs_spread"], 0.0)
        with self.assertRaises(ValueError):
            assess_mcs_stability(
                [(-1e308, False)] * 10 + [(1e308, False)] * 20,
                window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=1.0,
            )

    def test_olla_controllers_validate_control_mode_and_bool_flags(self):
        with self.assertRaises(ValueError):
            McsIndexController(OllaSettings(control="sinr_margin"), 5, (5, 10))
        olla_ctrl = OllaController(OllaSettings(control="sinr_margin", step_db=1.0, max_offset_db=5.0))
        mcs_ctrl = McsIndexController(OllaSettings(control="mcs_index", step_mcs=1.0), 10, (5, 10, 15))
        for ctrl in (olla_ctrl, mcs_ctrl):
            for bad_flag in (0, 1, 2, -1, 1.0, "true", None):
                with self.subTest(ctrl=type(ctrl).__name__, bad_flag=bad_flag):
                    with self.assertRaises(ValueError):
                        ctrl.observe(bad_flag, lowest_mcs=False, highest_mcs=False)
                    with self.assertRaises(ValueError):
                        ctrl.observe(False, lowest_mcs=bad_flag, highest_mcs=False)
                    with self.assertRaises(ValueError):
                        ctrl.observe(False, lowest_mcs=False, highest_mcs=bad_flag)
            self.assertEqual(ctrl.summary()["calibration_total_tb"], 0)
            ctrl.observe(np.bool_(True), lowest_mcs=np.bool_(False), highest_mcs=np.bool_(False))
            self.assertEqual(ctrl.summary()["calibration_total_tb"], 1)

    def test_srs_delay_slope_extreme_scales_and_bool_validation(self):
        for bad_power in (True, False, np.bool_(True), "1.0", 1e-324):
            with self.subTest(bad_power=bad_power), self.assertRaises(ValueError):
                SrsEstimator(4, 12, 0, power_per_active_re=bad_power)
        est = SrsEstimator(4, 24, 0)
        for bad_nv in (True, False, np.bool_(True), "0.1", -1.0, float("nan"), float("inf")):
            with self.subTest(bad_nv=bad_nv), self.assertRaises(ValueError):
                est.error_variance(bad_nv)

        # Extreme amplitudes in complex64 (1e25, 1e-25) and complex128 (1e200, 1e-200)
        # must recover phase-sloped channels without overflow/underflow or warnings.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for dtype, amp in (
                (np.complex64, 1e25), (np.complex64, 1e-25),
                (np.complex128, 1e200), (np.complex128, 1e-200),
            ):
                with self.subTest(dtype=dtype, amp=amp):
                    ramp = np.exp(-2j * np.pi * 0.033 * np.arange(288))
                    expected = (amp * np.ones((2, 4))[None] * ramp[:, None, None]).astype(dtype)
                    ch = np.zeros((2, 4, 14, 288), dtype=dtype)
                    ch[:, :, est.symbol_indices, :] = np.moveaxis(expected, 0, -1)[:, :, None, :]
                    got = est.estimate(ch, 0.0, np.random.default_rng(0))
                    self.assertTrue(np.isfinite(got).all())
                    rel = np.linalg.norm((got / amp - expected / amp).astype(np.complex128)) / np.linalg.norm(
                        (expected / amp).astype(np.complex128)
                    )
                    self.assertLess(rel, 1e-5)
            got_huge_nv = est.estimate(np.zeros((2, 4, 14, 288), dtype=np.complex128), 1.5e308, np.random.default_rng(1))
            self.assertTrue(np.isfinite(got_huge_nv).all())
        self.assertEqual(caught, [])

    def test_continuous_channel_validation_for_seed_total_symbols_rate_and_times(self):
        tdl = TDL("C", 100e-9, 3.5e9, min_speed=10.0, max_speed=10.0, num_rx_ant=2, num_tx_ant=1,
                  spec_version="16.1", precision="single")
        with self.assertRaises(TypeError):
            ContinuousCir(object(), seed=1)
        for bad_seed in (True, False, 1.5):
            with self.assertRaises(ValueError):
                ContinuousCir(tdl, seed=bad_seed)
        for bad_total in (-1, True, False, 10.5):
            with self.assertRaises(ValueError):
                ContinuousCir(tdl, seed=1, total_symbols=bad_total)
        for bad_scs in (0, 20, True, False, 30.0):
            with self.assertRaises(ValueError):
                _normal_cp_symbol_starts([0, 1], bad_scs)

        cir = ContinuousCir(tdl, seed=1)
        for bad_fs in (0.0, -1000.0, float("nan"), float("inf"), True, False):
            with self.subTest(bad_fs=bad_fs):
                with self.assertRaises(ValueError):
                    cir.sample([0, 1], bad_fs)
                with self.assertRaises(ValueError):
                    sample_slot_cir(tdl, 1, [0.0, 1e-4], bad_fs)
        for bad_times in (
            [0.0, float("nan")], [0.0, float("inf")], [True, False], [0.0, True], [[0.0, 1e-4]],
            torch.tensor([True, False]), torch.tensor([0.0, float("nan")]),
        ):
            with self.subTest(bad_times=bad_times):
                with self.assertRaises(ValueError):
                    cir.sample([0, 1], 28_000.0, sample_times=bad_times)
                with self.assertRaises(ValueError):
                    sample_slot_cir(tdl, 1, bad_times, 28_000.0)
        for bad_idx in ([0, float("nan")], [True, False], [0, True]):
            with self.assertRaises(ValueError):
                cir.sample(bad_idx, 28_000.0)

        custom_cir = ContinuousCir(
            lambda b, n, _fs: (torch.ones((b, 1, 1, 1, 1, 1, n), dtype=torch.complex64), torch.zeros((b, 1, 1, 1))),
            seed=1, precision="single",
        )
        for bad_idx in ([0.5], [True], [0, True]):
            with self.assertRaises(ValueError):
                custom_cir.sample(bad_idx, 28_000.0)

    def test_adaptation_rejects_bool_scalars_and_invalid_precoders(self):
        ch = np.ones((12, 2, 4), dtype=np.complex128)
        valid_cands = {(1, 0, 5): (np.eye(4, 1), 128)}
        for kwargs in (
            dict(noise_variance=True),
            dict(noise_variance=np.bool_(True)),
            dict(margin_db=True),
            dict(margin_db=False),
            dict(srs_error_variance=True),
            dict(srs_error_variance=np.ones(12, dtype=bool)),
            dict(mcs_thresholds_db={5: True}),
            dict(margin_offsets_db={"a": True}),
        ):
            params = dict(
                channel=ch, noise_variance=1.0, candidates=valid_cands,
                mcs_thresholds_db={5: 0.0}, margin_db=0.0, codebook_keys={"a": list(valid_cands)},
            )
            params.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_grants(**params)
        with self.assertRaises(ValueError):
            select_grants(np.ones((12, 2, 4), dtype=bool), 1.0, valid_cands, {5: 0.0}, 0.0, {"a": list(valid_cands)})
        with self.assertRaises(ValueError):
            select_mcs_for_precoder((1, 0), True, valid_cands, {5: 0.0}, 0.0)
        with self.assertRaises(ValueError):
            select_mcs_for_precoder((1, 0), 5.0, valid_cands, {5: 0.0}, False)
        with self.assertRaises(ValueError):
            select_mcs_for_precoder((1, 0), 5.0, valid_cands, {5: False}, 0.0)

        # Malformed or non-finite precoders across all ranks raise ValueError.
        bad_precoders = (
            ((1, 0, 5), np.ones((4,))),
            ((1, 0, 5), np.ones((4, 0))),
            ((1, 0, 5), np.ones((3, 1))),
            ((1, 0, 5), np.ones((4, 1), dtype=bool)),
            ((1, 0, 5), np.array([[float("nan")], [0.0], [0.0], [0.0]])),
            ((2, 0, 5), np.array([[1.0, float("inf")], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])),
            ((3, 0, 5), np.full((4, 3), float("nan"))),
        )
        for key, bad_w in bad_precoders:
            with self.subTest(key=key, shape=bad_w.shape):
                with self.assertRaises(ValueError):
                    select_grants(ch, 1.0, {key: (bad_w, 128)}, {5: 0.0}, 0.0, {"a": [key]})

    def test_sounding_channel_extreme_rms_delay_dtype_mismatch_and_start_slot(self):
        for prec, cdtype, amps in (
            ("single", torch.complex64, (1e25, 1e-25, 1e-40, 1e38)),
            ("double", torch.complex128, (1e200, 1e-200)),
        ):
            for amp in amps:
                with self.subTest(prec=prec, amp=amp):
                    cfg_s = SimulationConfig(
                        precision=prec,
                        carrier=CarrierSettings(n_size_grid=4),
                        pusch=PuschSettings(num_antenna_ports=1, rank=1),
                        channel=ChannelSettings(kind="custom", num_rx_ant=1, normalize=True),
                        adaptation=AdaptationSettings(srs_period_slots=2, channel_evolution="continuous"),
                    )

                    def factory(_c, _g, a=amp, dt=cdtype):
                        return lambda _b, steps, _fs: (
                            torch.full((1, 1, 1, 1, 1, 1, steps), a, dtype=dt),
                            torch.zeros((1, 1, 1, 1), dtype=torch.float32),
                        )

                    sc = SoundingChannel(cfg_s, factory, SrsEstimator(1, 4, 0), full_sounding_grid=True, total_slots=6)
                    s0, d0 = list(sc.slots((0, 1), start_slot=0))
                    s2, d2 = list(sc.slots((0, 1), start_slot=2))
                    for arr in (s0, d0.cpu().numpy(), s2, d2.cpu().numpy()):
                        self.assertTrue(np.isfinite(arr).all())
                        np.testing.assert_allclose(np.abs(arr), 1.0, rtol=1e-5, atol=1e-5)

        # Custom CIR changing delay tensor dtype across epochs must not crash in torch.equal.
        cfg_d = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            channel=ChannelSettings(kind="custom", num_rx_ant=1, normalize=False),
            adaptation=AdaptationSettings(srs_period_slots=2, channel_evolution="continuous"),
        )
        sc_d = SoundingChannel(
            cfg_d,
            lambda _c, _g: (lambda _b, n, _fs: (torch.ones((1, 1, 1, 1, 1, 1, n), dtype=torch.complex64), torch.zeros((1, 1, 1, 1), dtype=torch.float32))),
            SrsEstimator(1, 4, 0), full_sounding_grid=True, total_slots=6,
        )
        list(sc_d.slots((0, 1), start_slot=0))
        orig_sample = sc_d._model.sample
        sc_d._model.sample = lambda *a, **kw: (orig_sample(*a, **kw)[0], orig_sample(*a, **kw)[1].to(torch.float64))
        s1, d1 = list(sc_d.slots((0, 1), start_slot=2))
        self.assertTrue(np.isfinite(s1).all() and torch.isfinite(d1).all().item())

        for bad_start in (-1, True, False, 1.5):
            with self.assertRaises(ValueError):
                next(sounding_epochs(AdaptationSettings(), 1, start_slot=bad_start), None)
            with self.assertRaises(ValueError):
                next(sc_d.slots((0, 1), start_slot=bad_start))

        cfg_ok = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            channel=ChannelSettings(kind="awgn", num_rx_ant=1, estimator="perfect"),
            sweep=SweepSettings(snr_db=(0.0,), num_tb_per_snr=2, seed=1),
            adaptation=AdaptationSettings(srs_period_slots=2, mcs_thresholds_db=((5, 0.0),)),
        )
        with self.assertRaises(ValueError):
            simulate_adaptive(cfg_ok, {"num_rx_ant": 1}, None, None, codebooks={})
        with self.assertRaises(ValueError):
            simulate_adaptive(cfg_ok, {"num_rx_ant": 1}, None, None, receiver_variants={})
        with self.assertRaises(ValueError):
            simulate_adaptive(cfg_ok, {"num_rx_ant": 1}, None, None, receiver_variants={"a": "ab"})

    def test_srs_complex64_high_amplitude_extreme_power_and_dtype_guards(self):
        est = SrsEstimator(4, 24, 0)
        ramp = np.exp(-2j * np.pi * 0.033 * np.arange(288))
        expected = (3e38 * np.ones((2, 4))[None] * ramp[:, None, None]).astype(np.complex64)
        ch_hi = np.zeros((2, 4, 14, 288), dtype=np.complex64)
        ch_hi[:, :, est.symbol_indices, :] = np.moveaxis(expected, 0, -1)[:, :, None, :]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got_hi = est.estimate(ch_hi, 0.0, np.random.default_rng(0))
            self.assertEqual(got_hi.dtype, np.complex64)
            self.assertTrue(np.isfinite(got_hi).all())
            rel_hi = np.linalg.norm((got_hi.astype(np.complex128) - expected.astype(np.complex128)) / 3e38) / np.linalg.norm(
                expected.astype(np.complex128) / 3e38
            )
            self.assertLess(rel_hi, 1e-5)

            obs_hi = np.full((2, 4, 144), 2e38 + 0j, dtype=np.complex64)
            got_obs = est.estimate_from_observation(obs_hi, 0.0)
            self.assertEqual(got_obs.dtype, np.complex64)
            self.assertTrue(np.isfinite(got_obs).all())

            got_max_nv = est.estimate(np.zeros((2, 4, 14, 288), dtype=np.complex64), 3e38, np.random.default_rng(1))
            self.assertEqual(got_max_nv.dtype, np.complex64)
            self.assertTrue(np.isfinite(got_max_nv).all())

            # Extreme power_per_active_re outside float32 normal range must not warn or produce NaN on complex64.
            unit_exp = (np.ones((2, 4))[None] * ramp[:, None, None]).astype(np.complex64)
            unit_ch = np.zeros((2, 4, 14, 288), dtype=np.complex64)
            unit_ch[:, :, est.symbol_indices, :] = np.moveaxis(unit_exp, 0, -1)[:, :, None, :]
            for pwr in (1e-80, 1e80):
                est_p = SrsEstimator(4, 24, 0, power_per_active_re=pwr)
                got_p = est_p.estimate(unit_ch, 0.0, np.random.default_rng(0))
                self.assertEqual(got_p.dtype, np.complex64)
                self.assertTrue(np.isfinite(got_p).all())
                rel_p = np.linalg.norm(got_p.astype(np.complex128) - unit_exp.astype(np.complex128)) / np.linalg.norm(
                    unit_exp.astype(np.complex128)
                )
                self.assertLess(rel_p, 1e-5)
        self.assertEqual(caught, [])

        # Out-of-range float32 noise variance and non-numeric channel dtypes raise ValueError.
        with self.assertRaises(ValueError):
            est.estimate(np.zeros((2, 4, 14, 288), dtype=np.complex64), 1e80, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            est.estimate_from_observation(
                np.zeros((2, 4, 144), dtype=np.complex64), 1e80, np.zeros((2, 4, 144), dtype=np.complex64),
            )
        with self.assertRaises(ValueError):
            est.sample_pilots(np.ones((2, 4, 14, 288), dtype=bool))
        with self.assertRaises(ValueError):
            est.prepare_pilots(np.ones((2, 4, 4, 144), dtype=bool), np.random.default_rng(0))
        with self.assertRaises(ValueError):
            est.estimate_from_pilots(np.ones((2, 4, 4, 144), dtype=bool), 0.0, np.random.default_rng(0))

    def test_adaptation_olla_orientation_and_adaptive_codebook_guards(self):
        ch = np.ones((12, 2, 4), dtype=np.complex128)
        w1 = np.eye(4, 1)
        # Rank mismatch between key[0] and precoder columns, inconsistent spatial precoders, and invalid TB sizes.
        with self.assertRaises(ValueError):
            select_grants(ch, 1.0, {(2, 0, 5): (w1, 128)}, {5: 0.0}, 0.0, {"a": [(2, 0, 5)]})
        with self.assertRaises(ValueError):
            select_grants(
                ch, 1.0,
                {(1, 0, 5): (w1, 128), (1, 0, 9): (w1 * 2.0, 256)},
                {5: 0.0, 9: 5.0}, 0.0, {"a": [(1, 0, 5), (1, 0, 9)]},
            )
        for bad_key in ((True, 0, 5), (1, 0), "105"):
            with self.subTest(bad_key=bad_key), self.assertRaises(ValueError):
                select_grants(ch, 1.0, {bad_key: (w1, 128)}, {5: 0.0}, 0.0, {"a": [bad_key]})
        for bad_tbs in (-1, True, False, float("nan"), float("inf")):
            with self.subTest(bad_tbs=bad_tbs):
                with self.assertRaises(ValueError):
                    select_grants(ch, 1.0, {(1, 0, 5): (w1, bad_tbs)}, {5: 0.0}, 0.0, {"a": [(1, 0, 5)]})
                with self.assertRaises(ValueError):
                    select_mcs_for_precoder((1, 0), 5.0, {(1, 0, 5): (w1, bad_tbs)}, {5: 0.0}, 0.0)

        # Negative MCS index rejected in McsIndexController.
        with self.assertRaises(ValueError):
            McsIndexController(OllaSettings(control="mcs_index"), 0, (-1, 5))

        # Mixed-precision sub-models inside _OrientationSampledCdl rejected on second model too.
        tdl_single = TDL("C", 100e-9, 3.5e9, min_speed=1.0, max_speed=1.0, num_rx_ant=2, num_tx_ant=1,
                         spec_version="16.1", precision="single")
        tdl_double = TDL("C", 100e-9, 3.5e9, min_speed=1.0, max_speed=1.0, num_rx_ant=2, num_tx_ant=1,
                         spec_version="16.1", precision="double")
        mixed_osc = _OrientationSampledCdl((tdl_single, tdl_double), seed=7)
        with self.assertRaises(ValueError):
            ContinuousCir(mixed_osc, seed=7, precision="single")
        with self.assertRaises(ValueError):
            sample_slot_cir(mixed_osc, 1, [0.0, 1e-4], 1000.0, precision="single")

        # simulate_adaptive validates codebook subsets and normalizes -0.0 SNR.
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0, mcs_index=5),
            channel=ChannelSettings(kind="tdl", num_rx_ant=4, estimator="perfect"),
            sweep=SweepSettings(snr_db=(-0.0,), num_tb_per_snr=1, seed=1),
            adaptation=AdaptationSettings(srs_period_slots=2, rank_tpmi_candidates=((1, 0),), mcs_thresholds_db=((5, 0.0),)),
        )
        for bad_cb in ({"a": ()}, {"a": [True]}, {"": (0,)}, {"a": "0"}, {"a": (99,)}):
            with self.subTest(bad_cb=bad_cb), self.assertRaises(ValueError):
                simulate_adaptive(cfg, {"num_rx_ant": 4}, None, None, codebooks=bad_cb)
        res = simulate_adaptive(cfg, {"num_rx_ant": 4}, None, None)
        self.assertEqual(math.copysign(1.0, res["points"][0]["snr_db"]), 1.0)

    def test_srs_prepare_pilots_despread_overflow_custom_cir_inplace_and_adaptation_contracts(self):
        est = SrsEstimator(4, 24, 0)
        ramp = np.exp(-2j * np.pi * 0.033 * np.arange(288))
        expected = (3e38 * np.ones((2, 4))[None] * ramp[:, None, None]).astype(np.complex64)
        ch_hi = np.zeros((2, 4, 14, 288), dtype=np.complex64)
        ch_hi[:, :, est.symbol_indices, :] = np.moveaxis(expected, 0, -1)[:, :, None, :]
        unit_exp = (np.ones((2, 4))[None] * ramp[:, None, None]).astype(np.complex64)
        unit_ch = np.zeros((2, 4, 14, 288), dtype=np.complex64)
        unit_ch[:, :, est.symbol_indices, :] = np.moveaxis(unit_exp, 0, -1)[:, :, None, :]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Two-stage prepare_pilots + estimate_from_observation preserves complex64 accuracy at 3e38.
            obs_hi, sn_hi = est.prepare_pilots(est.sample_pilots(ch_hi), np.random.default_rng(0))
            got_hi = est.estimate_from_observation(obs_hi, 0.0, sn_hi)
            self.assertIs(type(got_hi), np.ndarray)
            self.assertEqual(got_hi.dtype, np.complex64)
            rel_hi = np.linalg.norm((got_hi.astype(np.complex128) - expected.astype(np.complex128)) / 3e38) / np.linalg.norm(
                expected.astype(np.complex128) / 3e38
            )
            self.assertLess(rel_hi, 1e-5)

            # Extreme power_per_active_re via prepare_pilots + estimate_from_observation neither underflows nor saturates.
            for pwr in (1e-100, 1e-80, 1e80, 1e100):
                est_p = SrsEstimator(4, 24, 0, power_per_active_re=pwr)
                obs_p, sn_p = est_p.prepare_pilots(est_p.sample_pilots(unit_ch), np.random.default_rng(0))
                got_p = est_p.estimate_from_observation(obs_p, 0.0, sn_p)
                self.assertIs(type(got_p), np.ndarray)
                self.assertEqual(got_p.dtype, np.complex64)
                rel_p = np.linalg.norm(got_p.astype(np.complex128) - unit_exp.astype(np.complex128)) / np.linalg.norm(
                    unit_exp.astype(np.complex128)
                )
                self.assertLess(rel_p, 1e-5)

            # Small power_per_active_re inside float32 range with moderate noise must not overflow despreading to NaN.
            est_small = SrsEstimator(4, 24, 0, power_per_active_re=1e-70)
            obs_one = np.ones((2, 4, 144), dtype=np.complex64)
            sn_one = np.ones((2, 4, 144), dtype=np.complex64)
            got_small = est_small.estimate_from_observation(obs_one, 1e10, sn_one)
            self.assertEqual(got_small.dtype, np.complex64)
            self.assertTrue(np.isfinite(got_small).all())
        self.assertEqual(caught, [])

        # Empty RX dimension in estimate_from_pilots raises shape ValueError, not NumPy empty reduction error.
        with self.assertRaisesRegex(ValueError, "shape"):
            est.estimate_from_pilots(np.zeros((0, 4, 4, 144), dtype=np.complex64), 0.0, np.random.default_rng(0))

        # Custom continuous CIR reflects in-place mutations on NumPy float64 / cross-dtype delay & gain buffers.
        cfg_c = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            channel=ChannelSettings(kind="custom", num_rx_ant=1, normalize=False),
            adaptation=AdaptationSettings(channel_evolution="continuous"),
        )
        delay_np = np.zeros((1, 1, 1, 1), dtype=np.float64)
        gains_np = np.ones((1, 1, 1, 1, 1, 1, 84), dtype=np.complex128)
        sc = SoundingChannel(
            cfg_c, lambda _c, _g: (lambda _b, _s, _r: (gains_np, delay_np)),
            SrsEstimator(1, 4, 0), total_slots=6,
        )
        _, first = sc.slots((0, 1))
        torch.testing.assert_close(first, torch.ones_like(first))
        delay_np.fill(1e-6)
        gains_np.fill(2.0 + 0.0j)
        _, second = sc.slots((0, 1), start_slot=4)
        expected_cfr = 2.0 * torch.exp(-2j * torch.pi * sc._frequencies * 1e-6)
        torch.testing.assert_close(second, expected_cfr.expand_as(second))

        # select_mcs_for_precoder, select_grants, and simulate_adaptive strict key contracts.
        w1 = np.ones((1, 1), dtype=np.complex128)
        with self.assertRaises(KeyError):
            select_mcs_for_precoder((1, 0), -10.0, {(1, 0, 9): (w1, 100)}, {5: 0.0, 9: 5.0}, 0.0)
        for bad_thresh in ({True: 0.0}, {-1: 0.0}, {1.5: 0.0}):
            with self.subTest(bad_thresh=bad_thresh), self.assertRaises(ValueError):
                select_mcs_for_precoder((1, 0), 5.0, {(1, 0, 1): (w1, 100)}, bad_thresh, 0.0)
        for bad_spatial in ((0, 0), (1, -1), (True, 0), (1, 0, 5)):
            with self.subTest(bad_spatial=bad_spatial), self.assertRaises(ValueError):
                select_mcs_for_precoder(bad_spatial, 5.0, {(1, 0, 5): (w1, 100)}, {5: 0.0}, 0.0)
        ch1 = np.ones((12, 1, 1), dtype=np.complex128)
        for bad_gkey in ((1, -1, 5), (1, 0, -1), (0, 0, 5)):
            with self.subTest(bad_gkey=bad_gkey), self.assertRaises(ValueError):
                select_grants(ch1, 1.0, {bad_gkey: (w1, 100)}, {5: 0.0}, 0.0, {"a": [bad_gkey]})

        cfg_rv = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            sweep=SweepSettings(snr_db=(0.0,), num_tb_per_snr=1, seed=1),
            adaptation=AdaptationSettings(srs_period_slots=2, mcs_thresholds_db=((5, 0.0),)),
        )
        for bad_rv_name in (None, "", 123):
            with self.subTest(bad_rv_name=bad_rv_name), self.assertRaises(ValueError):
                simulate_adaptive(
                    cfg_rv, {"num_rx_ant": 1}, None, lambda _n, _p: None,
                    receiver_variants={bad_rv_name: ("real", "ls")},
                )

    def test_null_layer_roundoff_never_elevates_higher_rank_and_preserves_distinct_tiny_rates(self):
        rng = np.random.default_rng(7)
        for true_rank in (1, 2):
            for n_rx in (4, 64):
                u = rng.standard_normal((24, n_rx, true_rank)) + 1j * rng.standard_normal((24, n_rx, true_rank))
                q, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
                channel = u @ q[:, :true_rank].conj().T
                candidates = {(r, 0, 0): (q[:, :r], 1000 * r) for r in (1, 2, 3, 4)}
                for snr_db in (-20.0, 0.0, 20.0, 30.0):
                    noise = 10.0 ** (-snr_db / 10.0)
                    with self.subTest(true_rank=true_rank, n_rx=n_rx, snr_db=snr_db):
                        chosen, _ = select_grants(channel, noise, candidates, None, 0.0, {None: candidates})[None]
                        self.assertEqual(chosen[0], true_rank)

        # Distinct tiny sum-rates (2e-16 vs 1e-16) still select the genuinely higher-rate Rank 2.
        tiny_ch = np.broadcast_to((1e-8 * np.eye(2, dtype=np.complex128))[None], (12, 2, 2))
        tiny_cands = {
            (1, 0, 0): (np.array([[1.0], [0.0]], dtype=np.complex128), 100),
            (2, 0, 0): (np.eye(2, dtype=np.complex128), 200),
        }
        chosen, _ = select_grants(tiny_ch, 1.0, tiny_cands, None, 0.0, {None: tiny_cands})[None]
        self.assertEqual(chosen[0], 2)

    def test_extreme_finite_precoders_stay_finite_and_warning_free(self):
        channel = np.ones((12, 4, 4), dtype=np.complex128)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for rank in (1, 2, 3, 4):
                for scale in (1e200, 1e-200, 1e300, 1e-300):
                    precoder = np.eye(4, rank, dtype=np.complex128) * scale
                    with self.subTest(rank=rank, scale=scale):
                        key, sinr_db = select_grant(channel, 1.0, {(rank, 0, 5): (precoder, 100)}, {5: 0.0}, 0.0)
                        self.assertEqual(key, (rank, 0, 5))
                        self.assertTrue(math.isfinite(sinr_db))
            # Opposite-scale channel (1e-200) and precoder (1e200) cancel to exact O(1) SINR.
            key, sinr_db = select_grant(
                channel * 1e-200, 1.0, {(1, 0, 5): (np.eye(4, 1, dtype=np.complex128) * 1e200, 100)},
                {5: 0.0}, 0.0,
            )
            self.assertEqual(key, (1, 0, 5))
            self.assertAlmostEqual(sinr_db, 10.0 * math.log10(4.0), places=9)
            # Mixed-scale precoder batches in Rank 1 and Rank 2 stay finite.
            mixed = {
                (1, 0, 5): (np.array([[1e-200], [0.0], [0.0], [0.0]], dtype=np.complex128), 100),
                (1, 1, 5): (np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.complex128), 100),
                (1, 2, 5): (np.array([[1e200], [0.0], [0.0], [0.0]], dtype=np.complex128), 100),
                (2, 0, 5): (np.eye(4, 2, dtype=np.complex128) * 1e-200, 200),
                (2, 1, 5): (np.eye(4, 2, dtype=np.complex128) * 1e200, 200),
            }
            _, mixed_sinr = select_grant(channel, 1.0, mixed, {5: 0.0}, 0.0)
            self.assertTrue(math.isfinite(mixed_sinr))
        self.assertEqual(caught, [])

    def test_simulate_adaptive_codebooks_validate_strictly_and_emit_valid_configs(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from pusch_baseline.config import load_config

        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0, mcs_index=5),
            channel=ChannelSettings(kind="tdl", num_rx_ant=4, estimator="perfect"),
            sweep=SweepSettings(snr_db=(0.0,), num_tb_per_snr=1, seed=1),
            adaptation=AdaptationSettings(
                srs_period_slots=2,
                rank_tpmi_candidates=((1, 0), (2, 0), (2, 1)),
                mcs_thresholds_db=((5, 0.0),),
            ),
        )
        for bad_cb in ({"a": (0, 99)}, {"a": (0, 0)}, {"a": (1, 1)}):
            with self.subTest(bad_cb=bad_cb), self.assertRaises(ValueError):
                simulate_adaptive(cfg, {"num_rx_ant": 4}, None, None, codebooks=bad_cb)

        runs = simulate_adaptive(cfg, {"num_rx_ant": 4}, None, None, codebooks={"multi": (0, 1), "r2only": (1,)})
        self.assertEqual(runs["multi"]["config"]["adaptation"]["rank_tpmi_candidates"], ((1, 0), (2, 0), (2, 1)))
        self.assertNotIn("fixed_rank", runs["multi"]["metadata"])
        self.assertEqual(runs["multi"]["metadata"]["codebook_tpmi"], [0, 1])
        self.assertEqual(runs["r2only"]["config"]["adaptation"]["rank_tpmi_candidates"], ((2, 1),))
        self.assertEqual(runs["r2only"]["metadata"]["fixed_rank"], 2)
        self.assertEqual(runs["r2only"]["metadata"]["codebook_tpmi"], [1])
        with TemporaryDirectory() as temp:
            for name, run in runs.items():
                path = Path(temp) / f"{name}.json"
                path.write_text(json.dumps(run["config"]), encoding="utf-8")
                loaded = load_config(path)
                self.assertEqual(
                    loaded.adaptation.rank_tpmi_candidates,
                    run["config"]["adaptation"]["rank_tpmi_candidates"],
                )

    def test_waterfall_bank_validates_physics_yaw_and_srs_power(self):
        from dataclasses import replace
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from pusch_baseline.config import load_config
        from pusch_baseline.mcs_waterfall_channel import WaterfallWeights, write_channel_bank

        base = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            channel=replace(base.channel, kind="tdl", num_rx_ant=2, estimator="perfect", profile="C", ue_speed_kmh=3.0),
        )
        with TemporaryDirectory() as temp:
            meta = write_channel_bank(cfg, [-10.0], 2, Path(temp), defer_weights=True)
            self.assertIn("channel_physics_sha256", meta)
            # Estimator-only change remains permitted on the same physical bank.
            with WaterfallWeights(replace(cfg, channel=replace(cfg.channel, estimator="ls")), temp, meta) as w:
                self.assertEqual(w[0].shape, (2, 4))
            for label, alt in (
                ("profile", replace(cfg, channel=replace(cfg.channel, profile="A"))),
                ("speed", replace(cfg, channel=replace(cfg.channel, ue_speed_kmh=30.0))),
                ("delay", replace(cfg, channel=replace(cfg.channel, delay_spread_ns=300.0))),
                ("evolution", replace(cfg, adaptation=replace(cfg.adaptation, channel_evolution="continuous"))),
                ("period", replace(cfg, adaptation=replace(cfg.adaptation, srs_period_slots=10))),
                ("tdd", replace(cfg, adaptation=replace(cfg.adaptation, tdd_pattern="DDDSU"))),
            ):
                with self.subTest(mismatch=label), self.assertRaisesRegex(ValueError, "physical channel"):
                    WaterfallWeights(alt, temp, meta)
            # Legacy bank without channel_physics_sha256 still validates ue_yaw_offsets_deg.
            legacy = {k: v for k, v in meta.items() if k != "channel_physics_sha256"}
            with self.assertRaisesRegex(ValueError, "ue_yaw_offsets_deg"):
                WaterfallWeights(cfg, temp, {**legacy, "ue_yaw_offsets_deg": [0, 90]})
            for bad_yaw in ("bad", [True], [float("nan")]):
                with self.subTest(bad_yaw=bad_yaw), self.assertRaisesRegex(ValueError, "ue_yaw_offsets_deg"):
                    WaterfallWeights(cfg, temp, {**legacy, "ue_yaw_offsets_deg": bad_yaw})
            # srs_power_per_active_re rejects invalid values and forwards valid custom power to _srs_precoders.
            for bad_pwr in (0.0, -1.0, True, "bad", float("nan")):
                with self.subTest(bad_pwr=bad_pwr), self.assertRaisesRegex(ValueError, "srs_power_per_active_re"):
                    WaterfallWeights(cfg, temp, {**meta, "srs_power_per_active_re": bad_pwr})
            (Path(temp) / "weights_0.npy").unlink()
            with WaterfallWeights(cfg, temp, {**meta, "srs_power_per_active_re": 2.5}) as w_custom:
                _ = w_custom[0]
                self.assertAlmostEqual(w_custom._scoring[0].power_per_active_re, 2.5)

    def test_continuous_cdl_cache_invalidates_on_rays_xpr_mutation(self):
        ue = PanelArray(
            1, 2, polarization="dual", polarization_type="cross",
            antenna_pattern="omni", carrier_frequency=3.5e9, precision="double",
        )
        bs = PanelArray(
            1, 2, polarization="dual", polarization_type="cross",
            antenna_pattern="omni", carrier_frequency=3.5e9, precision="double",
        )
        cdl = CDL("C", 100e-9, 3.5e9, ue, bs, "uplink", min_speed=3.0, max_speed=3.0, precision="double")
        cir = ContinuousCir(cdl, seed=7, precision="double")
        first, _ = cir.sample([0, 1], 1.0)
        _, _, _, rays = cir._state
        rays.xpr = rays.xpr * 100.0
        rebound, _ = cir.sample([0, 1], 1.0)
        self.assertFalse(torch.allclose(first, rebound))
        rays.xpr = rays.xpr.clone()
        before_inplace, _ = cir.sample([0, 1], 1.0)
        rays.xpr.mul_(100.0)
        after_inplace, _ = cir.sample([0, 1], 1.0)
        self.assertFalse(torch.allclose(before_inplace, after_inplace))

    def test_sounding_channel_sparse_subnormal_float32_normalizes_accurately(self):
        for amp in (1e-18, 1e-15):
            cfg = SimulationConfig(
                carrier=CarrierSettings(n_size_grid=48),
                channel=ChannelSettings(kind="custom", num_rx_ant=256, normalize=True),
                adaptation=AdaptationSettings(channel_evolution="continuous"),
                precision="single",
            )

            def factory(_c, _g, _amp=amp):
                def fn(_b, n_sym, _r):
                    gains = torch.zeros((1, 1, 256, 1, 1, 1, n_sym), dtype=torch.complex64)
                    gains[0, 0, 0, 0, 0, 0, 0] = _amp + 0j
                    gains[0, 0, 0, 0, 0, 0, 14] = _amp + 0j
                    return gains, torch.zeros((1, 1, 1, 1), dtype=torch.float32)

                return fn

            with self.subTest(amp=amp):
                sc = SoundingChannel(cfg, factory, SrsEstimator(1, 48, 0), total_slots=2)
                _, cfr = sc.slots((0, 1))
                expected_rms = amp / math.sqrt(256 * 14)
                actual_rms = float(sc._drop_rms.real.item()) if sc._drop_rms is not None else sc._drop_rms_f64
                self.assertAlmostEqual(actual_rms / expected_rms, 1.0, places=5)
                cfr_rms = float(torch.sqrt(cfr.abs().square().mean()).item())
                self.assertAlmostEqual(cfr_rms, 1.0, places=4)

    def test_fourth_order_gram_band_multiscale_underflow_wiener_and_tiebreak(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # 4th-order Gram product inside [1e-100, 1e100] previously overflowed (1e85, 1e80) or underflowed (1e-90*1e-72).
            ch_85 = np.full((12, 4, 4), 1e85 + 0j, dtype=np.complex128)
            for rank in (1, 2, 3, 4):
                w_85 = np.eye(4, rank, dtype=np.complex128) * 1e85
                key, sinr = select_grant(ch_85, 1.0, {(rank, 0, 5): (w_85, 100 * rank)}, {5: 0.0}, 0.0)
                self.assertEqual(key, (rank, 0, 5))
                self.assertTrue(math.isfinite(sinr))
            cands_mix = {
                (2, 0, 5): (np.eye(4, 2, dtype=np.complex128) * 1e85, 200),
                (1, 0, 5): (np.eye(4, 1, dtype=np.complex128), 100),
            }
            dec_mix = select_grants(ch_85, 1.0, cands_mix, None, 0.0, {"a": list(cands_mix)})
            self.assertIn(dec_mix["a"][0], cands_mix)
            self.assertTrue(math.isfinite(dec_mix["a"][1]))

            ch_80 = np.broadcast_to((1e80 * np.eye(4, dtype=np.complex128))[None], (12, 4, 4))
            ch_tiny = np.broadcast_to((1e-90 * np.eye(4, dtype=np.complex128))[None], (12, 4, 4))
            for rank in (1, 2, 3):
                _, sinr_hi = select_grant(
                    ch_80, 1e308, {(rank, 0, 5): (np.eye(4, rank, dtype=np.complex128) * 1e80, 100 * rank)},
                    {5: 0.0}, 0.0,
                )
                self.assertAlmostEqual(sinr_hi, 120.0, places=6)
                _, sinr_lo = select_grant(
                    ch_tiny, 1e-308, {(rank, 0, 5): (np.eye(4, rank, dtype=np.complex128) * 1e-72, 100 * rank)},
                    {5: 0.0}, 0.0,
                )
                self.assertAlmostEqual(sinr_lo, -160.0, places=6)

            # Multi-scale channel where scaled_noise and squared singular values underflow float64
            # (both 1e162 and 1e200..1e300) must still distinguish weak ports across Ranks 1-3 and
            # apply 256R Wiener shrinkage rather than zeroing surviving modes or skipping debiasing.
            for big_amp in (1e162, 1e200, 1e300):
                ch_ms = np.zeros((12, 256, 3), dtype=np.complex128)
                ch_ms[:, 0, 0] = big_amp
                ch_ms[:, 1, 1] = 15.0
                ch_ms[:, 2, 2] = 1500.0
                cands_ms = {
                    (1, 1, 5): (np.array([[0.0], [1.0], [0.0]], dtype=np.complex128), 100),
                    (1, 2, 5): (np.array([[0.0], [0.0], [1.0]], dtype=np.complex128), 100),
                }
                with self.subTest(big_amp=big_amp):
                    best_key, best_sinr = select_grants(ch_ms, 0.01, cands_ms, None, 0.0, {"a": list(cands_ms)})["a"]
                    self.assertEqual(best_key, (1, 2, 5))
                    self.assertAlmostEqual(best_sinr, 10.0 * math.log10(1500.0**2 / 0.01), places=6)

                    _, shrunk_weak = select_grant(
                        ch_ms, 0.01, {(1, 1, 5): cands_ms[(1, 1, 5)]}, {5: 0.0}, 0.0, srs_error_variance=2.0,
                    )
                    self.assertAlmostEqual(shrunk_weak, -300.0, places=6)

                    _, shrunk_strong = select_grant(
                        ch_ms, 0.01, {(1, 2, 5): cands_ms[(1, 2, 5)]}, {5: 0.0}, 0.0, srs_error_variance=2.0,
                    )
                    self.assertAlmostEqual(
                        shrunk_strong, 10.0 * math.log10((1500.0**2 - 256.0 * 2.0) / 0.01), places=6,
                    )

                    # Rank-2 and Rank-3 precoders spanning weak ports (15.0 and 1500.0) also recover exact log-SNR.
                    w_r2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
                    _, sinr_r2 = select_grant(ch_ms, 0.01, {(2, 0, 5): (w_r2, 200)}, {5: 0.0}, 0.0)
                    expected_r2_rate = 0.5 * (math.log1p(15.0**2 / 0.01) + math.log1p(1500.0**2 / 0.01))
                    self.assertAlmostEqual(sinr_r2, 10.0 * math.log10(math.expm1(expected_r2_rate)), places=6)

                    w_r3 = np.eye(3, dtype=np.complex128)
                    _, sinr_r3 = select_grant(
                        ch_ms, 0.01, {(3, 0, 5): (w_r3, 300)}, {5: 0.0}, 0.0, srs_error_variance=2.0,
                    )
                    expected_r3_rate = (
                        -math.log(1e-30) + 0.0 + math.log1p((1500.0**2 - 512.0) / 0.01)
                    ) / 3.0
                    self.assertAlmostEqual(sinr_r3, 10.0 * math.log10(math.expm1(expected_r3_rate)), places=6)

            # Multi-PRB channel where PRB 0 has zero energy on the 1e200 port (tx_trace[0] == 0 in scaled units).
            ch_2prb = np.zeros((24, 4, 2), dtype=np.complex128)
            ch_2prb[12:, 0, 0] = 1e200
            ch_2prb[:, 1, 1] = 10.0
            _, sinr_2prb = select_grant(
                ch_2prb, 1.0, {(1, 1, 5): (np.array([[0.0], [1.0]], dtype=np.complex128), 100)}, {5: 0.0}, 0.0,
            )
            self.assertAlmostEqual(sinr_2prb, 20.0, places=6)

            # Per-tone srs_error_variance near float64.max must not overflow np.mean reduction.
            ch_154 = np.broadcast_to((1e154 * np.eye(4, dtype=np.complex128))[None], (12, 4, 4))
            w_one = np.eye(4, 1, dtype=np.complex128)
            _, sinr_scalar = select_grant(
                ch_154, 1e307, {(1, 0, 5): (w_one, 100)}, {5: 0.0}, 0.0, srs_error_variance=2e307,
            )
            _, sinr_vec = select_grant(
                ch_154, 1e307, {(1, 0, 5): (w_one, 100)}, {5: 0.0}, 0.0,
                srs_error_variance=np.full(12, 2e307, dtype=np.float64),
            )
            self.assertAlmostEqual(sinr_vec, sinr_scalar, places=9)
            self.assertAlmostEqual(sinr_vec, 10.0 * math.log10(2.0), places=6)
        self.assertEqual(caught, [])

        # Thresholdless tie-breaking resolves multiple MCS entries for the same (rank, tpmi) deterministically.
        ch_one = np.ones((12, 2, 4), dtype=np.complex128)
        w1 = np.eye(4, 1, dtype=np.complex128)
        d_ab = select_grants(
            ch_one, 1.0, {(1, 0, 28): (w1, 900), (1, 0, 5): (w1, 100)}, None, 0.0,
            {"x": [(1, 0, 28), (1, 0, 5)]},
        )
        d_ba = select_grants(
            ch_one, 1.0, {(1, 0, 5): (w1, 100), (1, 0, 28): (w1, 900)}, None, 0.0,
            {"x": [(1, 0, 5), (1, 0, 28)]},
        )
        self.assertEqual(d_ab["x"][0], (1, 0, 5))
        self.assertEqual(d_ba["x"][0], (1, 0, 5))

    def test_sounding_channel_high_float32_normalization_cir_shapes_and_codebook_mode(self):
        from sionna.phy import config as sionna_config

        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        prev_device = sionna_config.device
        self.addCleanup(setattr, sionna_config, "device", prev_device)
        for dev in devices:
            sionna_config.device = dev
            for amp in (5e17, 1e18):
                with self.subTest(device=dev, amp=amp):
                    cfg = SimulationConfig(
                        precision="single",
                        carrier=CarrierSettings(n_size_grid=16),
                        pusch=PuschSettings(num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0),
                        channel=ChannelSettings(kind="custom", num_rx_ant=16, normalize=True),
                        adaptation=AdaptationSettings(srs_period_slots=2, channel_evolution="continuous"),
                    )
                    sc = SoundingChannel(
                        cfg,
                        lambda _c, _g, a=amp, d=dev: (
                            lambda _b, steps, _fs: (
                                torch.full((1, 1, 16, 1, 4, 1, steps), a, dtype=torch.complex64, device=d),
                                torch.zeros((1, 1, 1, 1), dtype=torch.float32, device=d),
                            )
                        ),
                        SrsEstimator(4, 16, 0),
                        full_sounding_grid=True,
                        total_slots=4,
                    )
                    s0, d0 = list(sc.slots((0, 1), start_slot=0))
                    s2, d2 = list(sc.slots((0, 1), start_slot=2))
                    for arr in (s0, s2):
                        self.assertTrue(np.isfinite(arr).all())
                        self.assertAlmostEqual(
                            float(np.sqrt(np.mean(np.abs(arr.astype(np.complex128)) ** 2))), 1.0, places=5,
                        )
                    for t in (d0, d2):
                        self.assertTrue(bool(torch.isfinite(t).all().item()))
                        rms_t = float(t.abs().to(torch.float64).square().mean().sqrt().item())
                        self.assertAlmostEqual(rms_t, 1.0, places=5)
        sionna_config.device = prev_device

        # Custom CIR shape mismatches (e.g. B > 1 or malformed delays) raise ValueError immediately.
        cfg_shape = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=1, rank=1),
            channel=ChannelSettings(kind="custom", num_rx_ant=2, normalize=True),
            adaptation=AdaptationSettings(srs_period_slots=2),
        )
        for bad_gains_shape, bad_delays_shape in (
            ((2, 1, 2, 1, 1, 1), (2, 1, 1, 1)),
            ((1, 1, 4, 1, 1, 1), (1, 1, 1, 1)),
            ((1, 1, 2, 1, 1, 2), (1, 1, 1, 1)),
            ((1, 1, 2, 1, 1, 1), (1, 1, 1)),
        ):
            with self.subTest(gains=bad_gains_shape, delays=bad_delays_shape):
                sc_bad = SoundingChannel(
                    cfg_shape,
                    lambda _c, _g, gs=bad_gains_shape, ds=bad_delays_shape: (
                        lambda _b, steps, _fs: (
                            torch.ones((*gs, steps), dtype=torch.complex64),
                            torch.zeros(ds, dtype=torch.float32),
                        )
                    ),
                    SrsEstimator(1, 4, 0),
                )
                with self.assertRaises(ValueError):
                    list(sc_bad.slots((0, 1)))

        # simulate_adaptive rejects codebooks subset evaluation on non-codebook precoding.
        cfg_nc = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=2, rank=2, precoding="non-codebook", tpmi=0, mcs_index=5),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="perfect"),
            sweep=SweepSettings(snr_db=(0.0,), num_tb_per_snr=1, seed=1),
            adaptation=AdaptationSettings(srs_period_slots=2, mcs_thresholds_db=((5, 0.0),)),
        )
        with self.assertRaisesRegex(ValueError, "codebook"):
            simulate_adaptive(cfg_nc, {"num_rx_ant": 2}, None, None, codebooks={"a": (0,)})

    def test_srs_complex128_near_float64_max_and_extreme_power_error_variance(self):
        est = SrsEstimator(4, 24, 0)
        ramp = np.exp(-2j * np.pi * 0.033 * np.arange(288))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for amp in (5e307, 1e308, 1.5e308):
                with self.subTest(amp=amp):
                    expected = (amp * np.ones((2, 4))[None] * ramp[:, None, None]).astype(np.complex128)
                    ch = np.zeros((2, 4, 14, 288), dtype=np.complex128)
                    ch[:, :, est.symbol_indices, :] = np.moveaxis(expected, 0, -1)[:, :, None, :]
                    got = est.estimate(ch, 0.0, np.random.default_rng(0))
                    self.assertEqual(got.dtype, np.complex128)
                    self.assertTrue(np.isfinite(got).all())
                    rel = np.linalg.norm((got - expected) / amp) / np.linalg.norm(expected / amp)
                    self.assertLess(rel, 1e-10)

                    obs, sn = est.prepare_pilots(est.sample_pilots(ch), np.random.default_rng(0))
                    got2 = est.estimate_from_observation(obs, 0.0, sn)
                    self.assertEqual(got2.dtype, np.complex128)
                    self.assertTrue(np.isfinite(got2).all())
                    rel2 = np.linalg.norm((got2 - expected) / amp) / np.linalg.norm(expected / amp)
                    self.assertLess(rel2, 1e-10)

            raw_obs = np.full((2, 4, 144), 1.5e308 + 0j, dtype=np.complex128)
            got_raw = est.estimate_from_observation(raw_obs, 0.0)
            self.assertTrue(np.isfinite(got_raw).all())

            est_huge_p = SrsEstimator(4, 24, 0, power_per_active_re=1e308)
            np.testing.assert_allclose(est_huge_p.error_variance(1e308), 0.25 * est_huge_p._interp_variance_scale)
            exp160 = (1e160 * np.ones((2, 4))[None] * ramp[:, None, None]).astype(np.complex128)
            ch160 = np.zeros((2, 4, 14, 288), dtype=np.complex128)
            ch160[:, :, est_huge_p.symbol_indices, :] = np.moveaxis(exp160, 0, -1)[:, :, None, :]
            got160 = est_huge_p.estimate(ch160, 0.0, np.random.default_rng(0))
            self.assertTrue(np.isfinite(got160).all())
            self.assertLess(np.linalg.norm((got160 - exp160) / 1e160) / np.linalg.norm(exp160 / 1e160), 1e-10)
        self.assertEqual(caught, [])

    def test_continuous_cir_sample_validates_indices_length_match_and_total_symbols_cap(self):
        tdl = TDL(
            "C", 100e-9, 3.5e9, min_speed=3.0, max_speed=3.0,
            num_rx_ant=2, num_tx_ant=1, spec_version="16.1", precision="single",
        )
        cir_tdl = ContinuousCir(tdl, seed=1, precision="single")
        cir_custom = ContinuousCir(
            lambda b, n, _fs: (torch.ones((b, 1, 2, 1, 1, 1, n), dtype=torch.complex64), torch.zeros((b, 1, 1, 1))),
            seed=1, precision="single", total_symbols=5,
        )
        for cir in (cir_tdl, cir_custom):
            for bad_idx in ([True, False], [0, float("nan")], "invalid"):
                with self.subTest(kind=cir._kind, bad_idx=bad_idx), self.assertRaises(ValueError):
                    cir.sample(bad_idx, 28_000.0, sample_times=[0.0, 1e-4])
            with self.assertRaisesRegex(ValueError, "sample_times length"):
                cir.sample([0, 1, 2, 3], 28_000.0, sample_times=[0.0])

        # Explicit total_symbols cap is enforced on the very first custom CIR draw as well.
        with self.assertRaisesRegex(ValueError, "holds 5 OFDM symbols"):
            cir_custom.sample([5], 28_000.0)
        self.assertIsNone(cir_custom._cached_custom)

    def test_waterfall_weights_srs_power_range_and_mcs_stability_huge_int_guards(self):
        from dataclasses import replace
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from pusch_baseline.config import load_config
        from pusch_baseline.mcs_waterfall_channel import WaterfallWeights, write_channel_bank

        base = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            channel=replace(base.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
        )
        with TemporaryDirectory() as tmp_e, TemporaryDirectory() as tmp_d:
            meta_e = write_channel_bank(cfg, [-10.0], 2, Path(tmp_e), defer_weights=False)
            meta_d = write_channel_bank(cfg, [-10.0], 2, Path(tmp_d), defer_weights=True)
            for bad_pwr in (5e-324, 1e-323, 10**400):
                for mode, d, m in (("eager", tmp_e, meta_e), ("deferred", tmp_d, meta_d)):
                    with self.subTest(bad_pwr=bad_pwr, mode=mode), self.assertRaisesRegex(ValueError, "srs_power"):
                        WaterfallWeights(cfg, d, {**m, "srs_power_per_active_re": bad_pwr})
            with self.assertRaisesRegex(ValueError, "ue_yaw_offsets_deg"):
                WaterfallWeights(cfg, tmp_e, {**meta_e, "ue_yaw_offsets_deg": [10**400]})
            with self.assertRaisesRegex(ValueError, "SNR"):
                WaterfallWeights(cfg, tmp_e, {**meta_e, "snrs": [10**400]})

        for kw in (
            dict(samples=[(10**400, False)], window_tb=1, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=1.0),
            dict(samples=[(5, False)] * 3, window_tb=1, target_bler=10**400, bler_tolerance=0.05, max_mcs_spread=1.0),
            dict(samples=[(5, False)] * 3, window_tb=1, target_bler=0.1, bler_tolerance=10**400, max_mcs_spread=1.0),
            dict(samples=[(5, False)] * 3, window_tb=1, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=10**400),
        ):
            with self.assertRaises(ValueError):
                assess_mcs_stability(**kw)

    def test_paired_sounding_matches_solo_real_srs_bit_exact_on_48prb_64r(self):
        from dataclasses import replace
        from pathlib import Path
        from unittest.mock import patch

        from sionna.phy import config as sionna_config

        from pusch_baseline import adaptive_simulation as adapt_sim
        from pusch_baseline.config import OllaSettings, load_config
        from pusch_baseline.simulation import simulate, simulate_receiver_comparison
        from pusch_baseline.throughput_statistics import validate_pairing_sources

        base = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks_long.json")
        est = SrsEstimator(
            4, base.carrier.n_size_grid, base.adaptation.srs_sequence_id,
            start_symbol=base.adaptation.srs_start_symbol,
        )
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        prev_device = sionna_config.device
        self.addCleanup(setattr, sionna_config, "device", prev_device)
        orig_ofdm = adapt_sim._ofdm_frequency_response

        for dev in devices:
            sionna_config.device = dev
            for norm, evo in ((False, "per_period"), (True, "continuous")):
                with self.subTest(device=dev, normalize=norm, evolution=evo):
                    cfg = replace(
                        base,
                        channel=replace(base.channel, normalize=norm),
                        adaptation=replace(base.adaptation, channel_evolution=evo),
                    )
                    sc_paired = SoundingChannel(cfg, None, est, full_sounding_grid=True, total_slots=20)
                    sc_real = SoundingChannel(cfg, None, est, full_sounding_grid=False, total_slots=20)
                    sc_ideal = SoundingChannel(cfg, None, est, full_sounding_grid=True, total_slots=20)
                    for ep_idx, start_slot in enumerate((1, 6)):
                        paired_widths: list[int] = []

                        def spy_ofdm(freqs, gains, delays, *, tap_response=None):
                            paired_widths.append(int(freqs.shape[-1]))
                            return orig_ofdm(freqs, gains, delays, tap_response=tap_response)

                        with patch.object(adapt_sim, "_ofdm_frequency_response", side_effect=spy_ofdm):
                            sp = next(sc_paired.slots((0, 1), start_slot=start_slot, paired_sounding=True))
                        sr = next(sc_real.slots((0, 1), start_slot=start_slot, paired_sounding=False))
                        si = next(sc_ideal.slots((0, 1), start_slot=start_slot, paired_sounding=False))
                        self.assertTrue(
                            np.array_equal(sp["real"], sr),
                            f"Paired vs solo real SRS diverged on {dev} norm={norm} evo={evo} ep={ep_idx}",
                        )
                        self.assertTrue(
                            np.array_equal(sp["perfect"], si),
                            f"Paired vs solo ideal SRS diverged on {dev} norm={norm} evo={evo} ep={ep_idx}",
                        )
                        if not (norm and ep_idx == 0):
                            self.assertEqual(
                                paired_widths,
                                [12 * base.carrier.n_size_grid, len(est.subcarrier_indices)],
                            )

        sionna_config.device = prev_device
        # End-to-end paired vs solo fingerprint & point parity on active device (4T64R 48-PRB).
        cfg_e2e = replace(
            base,
            sweep=replace(base.sweep, snr_db=(-12.0,), num_tb_per_snr=3, seed=2026),
            adaptation=replace(
                base.adaptation,
                olla=OllaSettings(control="mcs_index", mcs_axis="ladder", warmup_tb=3, window_tb=1, max_mcs_spread=2.0),
            ),
        )
        paired = simulate_receiver_comparison(cfg_e2e, {"ice_ice": ("perfect", "perfect"), "rce_rce": ("real", "lmmse")})
        solo_rce = simulate(
            replace(
                cfg_e2e,
                channel=replace(cfg_e2e.channel, estimator="lmmse"),
                adaptation=replace(cfg_e2e.adaptation, srs_estimator="real"),
            )
        )
        solo_ice = simulate(
            replace(
                cfg_e2e,
                channel=replace(cfg_e2e.channel, estimator="perfect"),
                adaptation=replace(cfg_e2e.adaptation, srs_estimator="perfect"),
            )
        )
        self.assertEqual(
            paired["rce_rce"]["metadata"]["channel_fingerprints_sha256"],
            solo_rce["metadata"]["channel_fingerprints_sha256"],
        )
        self.assertEqual(paired["rce_rce"]["points"], solo_rce["points"])
        self.assertEqual(
            paired["ice_ice"]["metadata"]["channel_fingerprints_sha256"],
            solo_ice["metadata"]["channel_fingerprints_sha256"],
        )
        self.assertEqual(paired["ice_ice"]["points"], solo_ice["points"])
        validate_pairing_sources({"paired_rce": paired["rce_rce"], "solo_rce": solo_rce})


if __name__ == "__main__":
    unittest.main()
