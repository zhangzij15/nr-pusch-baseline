"""Unit tests for the SRS-driven uplink grant policy."""

import math
import unittest

import numpy as np

from pusch_baseline.adaptation import (
    _wideband_shrunk_prb_grams, select_grant, select_grants, select_mcs_for_precoder,
)


class LinkAdaptationTests(unittest.TestCase):
    def test_unsigned_grant_indices_preserve_lowest_mcs_and_tpmi_ties(self):
        channel = np.zeros((12, 1, 1))
        candidates = {
            tuple(map(np.uint8, key)): (np.ones((1, 1)), 128)
            for key in ((1, 1, 4), (1, 0, 4), (1, 1, 0), (1, 0, 0))
        }
        for threshold in (0.0, -310.0):
            with self.subTest(threshold=threshold), np.errstate(over="raise"):
                key, _ = select_grant(channel, 1.0, candidates, {0: threshold, 4: threshold}, 0.0)
                self.assertEqual(key, (1, 0, 0))
        with np.errstate(over="raise"):
            key, _ = select_grants(channel, 1.0, candidates, None, 0.0, {None: candidates})[None]
            self.assertEqual(key[:2], (1, 0))

    def test_siso_predicts_frequency_selective_sinr_and_applies_margin(self):
        channel = np.repeat(np.array([[[1.0]], [[2.0j]]]), 12, axis=0)
        weaker = (1, 0, 3)
        stronger = (1, 0, 8)
        precoder = np.ones((1, 1))
        candidates = {weaker: (precoder, 128), stronger: (precoder, 256)}
        thresholds = {3: -2.0, 8: 3.0}

        key, sinr_db = select_grant(channel, 1.0, candidates, thresholds, 0.0)
        self.assertEqual(key, stronger)
        self.assertAlmostEqual(sinr_db, 10 * math.log10(math.sqrt(10.0) - 1.0))
        key, _ = select_grant(channel, 1.0, candidates, thresholds, 1.0)
        self.assertEqual(key, weaker)

    def test_rank_and_tpmi_respond_to_spatial_structure(self):
        first = (1, 0, 5)
        second = (1, 1, 5)
        two_layers = (2, 0, 5)
        candidates = {
            first: (np.array([[1.0], [0.0]]), 128),
            second: (np.array([[0.0], [1.0]]), 128),
            two_layers: (np.eye(2) / math.sqrt(2.0), 256),
        }
        # Two orthogonal streams at 10 dB before splitting TX power.
        channel = np.array([math.sqrt(10.0) * np.eye(2)])
        key, sinr_db = select_grant(channel, 1.0, candidates, {5: 6.0}, 0.0)
        self.assertEqual(key, two_layers)
        self.assertAlmostEqual(sinr_db, 10 * math.log10(5.0))
        # The other TX port fades out. Rank 1 on the second port now wins.
        channel = np.array([np.diag([0.0, math.sqrt(10.0)])])
        key, sinr_db = select_grant(channel, 1.0, candidates, {5: 6.0}, 0.0)
        self.assertEqual(key, second)
        self.assertAlmostEqual(sinr_db, 10.0)

    def test_nonorthogonal_layers_include_inter_stream_interference(self):
        channel = np.array([[[1.0, 1.0], [0.0, 0.0]]])
        choice = (2, 0, 2)
        key, sinr_db = select_grant(
            channel, 1.0, {choice: (np.eye(2) / math.sqrt(2.0), 256)}, {2: -9.0}, 0.0
        )
        self.assertEqual(key, choice)
        self.assertAlmostEqual(sinr_db, 10 * math.log10(1.0 / 3.0))

    def test_fallback_prefers_lowest_mcs_and_breaks_ties_consistently(self):
        channel = np.zeros((3, 1, 2), dtype=complex)
        precoder = np.array([[1.0], [0.0]])
        chosen = (1, 1, 2)
        candidates = {
            (1, 3, 2): (precoder, 128),
            (1, 0, 5): (precoder, 256),
            chosen: (precoder, 128),
        }
        key, sinr_db = select_grant(channel, 1.0, candidates, {2: 0.0, 5: 5.0}, 0.0)
        self.assertEqual(key, chosen)
        self.assertLess(sinr_db, -200.0)
        self.assertTrue(math.isfinite(sinr_db))

    def test_srs_error_debiases_noise_only_massive_mimo(self):
        # This deterministic observation has one unit of error energy per RX.
        channel = np.ones((12, 64, 1), dtype=complex)
        robust = (1, 0, 3)
        aggressive = (1, 0, 14)
        precoder = np.ones((1, 1))
        candidates = {robust: (precoder, 128), aggressive: (precoder, 512)}
        thresholds = {3: -2.0, 14: 10.0}

        key, sinr_db = select_grant(channel, 1.0, candidates, thresholds, 0.0)
        self.assertEqual(key, aggressive)
        self.assertAlmostEqual(sinr_db, 10.0 * math.log10(64.0))
        key, sinr_db = select_grant(
            channel, 1.0, candidates, thresholds, 0.0, srs_error_variance=1.0
        )
        self.assertEqual(key, robust)
        self.assertLess(sinr_db, -200.0)

    def test_srs_gram_averages_per_prb_with_partial_prb_weights(self):
        # First PRB (12 tones) has mean raw power 3.375; final 1-tone partial PRB has 11.0.
        # Wideband shrinkage scales both PRBs by (wb_raw - wb_noise) / wb_raw = 32 / 51.5,
        # preserving exact wideband signal power while weighting PRB rates by 12/13 and 1/13.
        error_variances = np.arange(13) / 4.0
        power = np.array([1.0, 3.0] * 6 + [8.0])
        choice = (1, 0, 3)
        ideal_channel = np.sqrt(power).reshape((13, 1, 1))
        _, ideal_sinr_db = select_grant(
            ideal_channel, 1.0, {choice: (np.ones((1, 1)), 128)}, {3: 0.0}, 0.0,
        )
        ideal_predicted = (3.0 ** (12.0 / 13.0)) * (9.0 ** (1.0 / 13.0)) - 1.0
        self.assertAlmostEqual(ideal_sinr_db, 10.0 * math.log10(ideal_predicted))

        noisy_channel = np.sqrt(power + error_variances).reshape((13, 1, 1))
        _, sinr_db = select_grant(
            noisy_channel, 1.0, {choice: (np.ones((1, 1)), 128)}, {3: 0.0}, 0.0,
            srs_error_variance=error_variances,
        )
        scale = 32.0 / 51.5
        predicted = ((1.0 + 3.375 * scale) ** (12.0 / 13.0)) * ((1.0 + 11.0 * scale) ** (1.0 / 13.0)) - 1.0
        self.assertAlmostEqual(sinr_db, 10.0 * math.log10(predicted))

    def test_perfect_and_zero_error_srs_select_the_same_precoder(self):
        # The first port has greater PRB-average power but six deep fades.
        # Mixing per-tone and per-PRB MI scoring would reverse the decision.
        channel = np.zeros((12, 1, 2), dtype=complex)
        channel[:6, 0, 0] = math.sqrt(6)
        channel[:, 0, 1] = math.sqrt(2)
        candidates = {(1, i, 5): (np.eye(2)[:, i:i+1], 128) for i in range(2)}
        ideal = select_grants(channel, 1., candidates, None, 0., {"full": candidates})
        real = select_grants(channel, 1., candidates, None, 0., {"full": candidates},
                             srs_error_variance=np.zeros(12))
        self.assertEqual(ideal, real)
        key, score = ideal["full"]
        self.assertEqual(key, (1, 0, 5))
        self.assertAlmostEqual(score, 10 * math.log10(3))

    def test_shared_scores_match_independent_codebook_decisions(self):
        channel = np.tile([[[1.0, 2.0]]], (12, 1, 1))
        port0 = np.array([[1.0], [0.0]])
        port1 = np.array([[0.0], [1.0]])
        candidates = {
            (1, 0, 5): (port0, 128),
            (1, 0, 14): (port0, 256),
            (1, 1, 5): (port1, 128),
            (1, 1, 14): (port1, 256),
        }
        subsets = {"full": tuple(candidates), "restricted": ((1, 0, 5), (1, 0, 14))}
        thresholds = {5: 2.0, 14: 8.0}

        decisions = select_grants(
            channel, 0.25, candidates, thresholds, 1.0, subsets, srs_error_variance=0.125,
        )
        self.assertEqual(decisions["full"][0], (1, 1, 14))
        self.assertEqual(decisions["restricted"][0], (1, 0, 5))
        for name, keys in subsets.items():
            independent = select_grant(
                channel, 0.25, {key: candidates[key] for key in keys}, thresholds, 1.0,
                srs_error_variance=0.125,
            )
            self.assertEqual(decisions[name], independent)

    def test_thresholdless_selection_uses_sum_rate_across_ranks(self):
        first = (1, 0, 10)
        second = (1, 1, 10)
        two_layers = (2, 0, 10)
        candidates = {
            first: (np.array([[1.0], [0.0]]), 2000),
            second: (np.array([[0.0], [1.0]]), 2000),
            two_layers: (np.eye(2) / math.sqrt(2.0), 4000),
        }
        # High-SNR orthogonal 2x2 channel: Rank 2 delivers nearly 2x sum capacity.
        channel = np.broadcast_to(np.eye(2, dtype=complex)[None], (12, 2, 2))
        choice, sinr_db = select_grants(channel, 0.01, candidates, None, 0.0, {None: list(candidates)})[None]
        self.assertEqual(choice, two_layers)
        self.assertAlmostEqual(sinr_db, 10.0 * math.log10(50.0))

        # When one port fades out, Rank 1 on the surviving port maximizes sum capacity.
        faded = np.broadcast_to(np.diag([0.0, 1.0]).astype(complex)[None], (12, 2, 2))
        choice, sinr_db = select_grants(faded, 0.01, candidates, None, 0.0, {None: list(candidates)})[None]
        self.assertEqual(choice, second)
        self.assertAlmostEqual(sinr_db, 20.0)

    def test_high_snr_rank_deficient_channel_selects_the_surviving_port(self):
        rank1, rank2 = (1, 0, 0), (2, 0, 0)
        noise = 1e-17
        for strong_port in (0, 1):
            with self.subTest(strong_port=strong_port):
                port = np.eye(2)[:, [strong_port]]
                channel = np.repeat((port @ port.T)[None], 12, axis=0)
                candidates = {rank1: (port, 128), rank2: (np.eye(2) / math.sqrt(2), 256)}
                scores = select_grants(channel, noise, candidates, None, 0.0,
                                       {"both": candidates, "two_layers": [rank2]})
                self.assertEqual(scores["both"][0], rank1)
                self.assertAlmostEqual(scores["both"][1], 170.0)
                expected = math.expm1(0.5 * math.log1p(0.5 / noise))
                self.assertAlmostEqual(scores["two_layers"][1], 10 * math.log10(expected))

    def test_high_snr_weakly_coupled_layers_match_channel_svd(self):
        channel = np.array([[1.0, 1j * 2.0**-27], [0.0, 2.0**-30]])
        tones = np.repeat(channel[None], 12, axis=0)
        noise = 1e-20
        key = (2, 0, 0)
        for precoder in (np.eye(2), np.fliplr(np.eye(2))):
            with self.subTest(precoder=precoder):
                candidates = {key: (precoder, 256)}
                _, sinr = select_grants(tones, noise, candidates, None, 0.0, {None: [key]})[None]
                _, singular_values, vh = np.linalg.svd(channel @ precoder)
                mode_error = noise / (noise + singular_values**2)
                layer_error = mode_error @ (abs(vh)**2)
                expected = math.expm1(-np.log(layer_error).mean())
                self.assertAlmostEqual(sinr, 10 * math.log10(expected))

    def test_collinear_complex_layers_remain_interference_limited_at_high_snr(self):
        # Equal layer powers sharing a single channel direction give 0 dB
        # per-layer SINR in the interference-limited regime. Include a 1-tone PRB.
        channel = np.repeat(np.array([[[1.0, np.exp(0.3j)]]]), 13, axis=0)
        key = (2, 0, 0)
        candidates = {key: (np.eye(2), 256)}
        for noise, srs_error in ((1e-17, None), (1e-17, 0.2), (1e-100, None)):
            with self.subTest(noise=noise, srs_error=srs_error):
                _, sinr = select_grants(
                    channel, noise, candidates, None, 0.0, {None: candidates},
                    srs_error_variance=srs_error,
                )[None]
                self.assertAlmostEqual(sinr, 0.0)

    def test_rank_three_and_four_collinear_layers_do_not_promote_mcs_at_high_snr(self):
        for rank in (3, 4):
            precoder = np.eye(4, rank) / math.sqrt(rank)
            candidates = {(rank, 0, 5): (precoder, 128), (rank, 0, 9): (precoder, 256)}
            # Each layer sees rank - 1 interferers with exactly the same power.
            # Include a partial PRB with fewer rows than layers in the SVD.
            for tones, rx, noise, srs_error in ((48, 4, 1e-17, None), (13, 1, 1e-100, 0.2)):
                channel = np.zeros((tones, rx, 4), dtype=complex)
                channel[:, 0, :] = np.exp(0.3j * np.arange(4))
                with self.subTest(rank=rank, tones=tones):
                    key, sinr = select_grant(
                        channel, noise, candidates, {5: -10.0, 9: 0.0}, 0.0,
                        srs_error_variance=srs_error,
                    )
                    self.assertAlmostEqual(sinr, -10 * math.log10(rank - 1))
                    self.assertEqual(key, (rank, 0, 5))

    def test_rank_three_and_four_preserve_a_weak_independent_layer(self):
        for rank in (3, 4):
            channel = np.zeros((12, rank, rank), dtype=complex)
            channel[:, 0, :-1] = np.exp(0.3j * np.arange(rank - 1))
            channel[:, 1, -1] = 1e-18
            key = (rank, 0, 5)
            with self.subTest(rank=rank):
                _, sinr = select_grant(channel, 1e-36, {key: (np.eye(rank), 256)}, {5: 0.0}, 0.0)
                # The independent layer has 0 dB SINR, even below the Gram roundoff floor.
                rate = ((rank - 1) * math.log1p(1 / (rank - 2)) + math.log(2)) / rank
                self.assertAlmostEqual(sinr, 10 * math.log10(math.expm1(rate)))

    def test_wideband_wiener_shrinkage_avoids_low_snr_rank_collapse_and_is_psd(self):
        # Verify PSD per-PRB Gram and exact wideband mean identity.
        rng = np.random.default_rng(7)
        channel = rng.standard_normal((50, 8, 4)) + 1j * rng.standard_normal((50, 8, 4))
        err_var = np.linspace(0.4, 1.2, 50)
        prb_est, tone_counts, *_ = _wideband_shrunk_prb_grams(channel, err_var, 1.0)
        for gram in prb_est:
            self.assertGreaterEqual(float(np.linalg.eigvalsh(gram).min()), -1e-12)
        wb_raw = (channel.conj().swapaxes(-1, -2) @ channel).mean(axis=0)
        wb_noise = channel.shape[1] * float(np.mean(err_var))
        lam, vecs = np.linalg.eigh(wb_raw)
        expected_wb = (vecs * np.maximum(lam - wb_noise, 0.0)[None, :]) @ vecs.conj().T
        np.testing.assert_allclose(np.average(prb_est, axis=0, weights=tone_counts), expected_wb, atol=1e-11)

        # Pure AWGN (H=0) with 64 RX and 48 PRBs previously collapsed to Rank 4 100% of the time.
        candidates = {
            (1, 0, 0): (np.array([[1.0], [0.0], [0.0], [0.0]]), 1000),
            (1, 1, 0): (np.array([[0.0], [1.0], [0.0], [0.0]]), 1000),
            (1, 2, 0): (np.array([[0.0], [0.0], [1.0], [0.0]]), 1000),
            (1, 3, 0): (np.array([[0.0], [0.0], [0.0], [1.0]]), 1000),
            (2, 0, 0): (np.eye(4)[:, :2] / math.sqrt(2.0), 2000),
            (4, 0, 0): (np.eye(4) / 2.0, 4000),
        }
        noise_var = 10.0 ** 2.4
        srs_var = noise_var / 4.0
        for trial in range(20):
            awgn = (
                rng.standard_normal((48 * 12, 64, 4)) + 1j * rng.standard_normal((48 * 12, 64, 4))
            ) * math.sqrt(srs_var / 2.0)
            chosen, _ = select_grants(
                awgn, noise_var, candidates, None, 0.0, {None: tuple(candidates)},
                srs_error_variance=srs_var,
            )[None]
            self.assertEqual(chosen[0], 1, f"trial {trial} picked rank {chosen[0]} on H=0 AWGN")

    def test_select_grants_and_mcs_validate_shapes_finiteness_and_thresholds(self):
        candidates = {(1, 0, 5): (np.ones((1, 1)), 128)}
        for bad_channel in (
            np.ones((12, 1)),
            np.zeros((0, 1, 1)),
            np.zeros((12, 0, 1)),
            np.full((12, 1, 1), np.nan),
            np.full((12, 1, 1), np.inf),
        ):
            with self.subTest(shape=bad_channel.shape):
                with self.assertRaises(ValueError):
                    select_grant(bad_channel, 1.0, candidates, {5: 0.0}, 0.0)

        # Extreme finite channels (huge or tiny) stay finite without warnings or NaN.
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for val in (1e160, 1e308 + 1e308j):
                key, sinr_db = select_grant(np.full((12, 1, 1), val), 1.0, candidates, {5: 0.0}, 0.0)
                self.assertEqual(key, (1, 0, 5))
                self.assertTrue(math.isfinite(sinr_db))
                self.assertGreater(sinr_db, 200.0)
            tiny_candidates = {(1, 0, 0): (np.array([[1.0], [0.0]]), 100)}
            for srs_err in (None, 1.0):
                key, sinr_db = select_grant(
                    np.full((12, 4, 2), 1e-160, dtype=np.complex128), 1.0,
                    tiny_candidates, {0: -5.0}, 0.0, srs_error_variance=srs_err,
                )
                self.assertEqual(key, (1, 0, 0))
                self.assertTrue(math.isfinite(sinr_db))
                self.assertLess(sinr_db, -200.0)
        self.assertEqual(caught, [])

        with self.assertRaises(ValueError):
            select_grant(np.ones((12, 1, 1)), 1.0, candidates, {}, 0.0)
        with self.assertRaises(ValueError):
            select_grant(np.ones((12, 1, 1)), 1.0, candidates, {5: float("nan")}, 0.0)
        with self.assertRaises(ValueError):
            select_grant(np.ones((12, 1, 1)), 1.0, candidates, {5: 0.0}, float("nan"))
        with self.assertRaises(ValueError):
            select_grants(
                np.ones((12, 1, 1)), 1.0, candidates, {5: 0.0}, 0.0, {"a": tuple(candidates)},
                margin_offsets_db={"a": float("inf")},
            )
        with self.assertRaises(ValueError):
            select_mcs_for_precoder((1, 0), 5.0, candidates, {}, 0.0)
        with self.assertRaises(ValueError):
            select_mcs_for_precoder((1, 0), float("nan"), candidates, {5: 0.0}, 0.0)
        with self.assertRaises(ValueError):
            select_mcs_for_precoder((1, 0), 5.0, candidates, {5: 0.0}, float("inf"))


if __name__ == "__main__":
    unittest.main()
