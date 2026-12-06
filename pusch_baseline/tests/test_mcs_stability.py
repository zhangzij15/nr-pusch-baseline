"""Convergence checks for long OLLA simulations."""

import json
import unittest

from pusch_baseline.mcs_stability import assess_mcs_stability


class McsStabilityTests(unittest.TestCase):
    def assess(self, samples):
        return assess_mcs_stability(
            samples, window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=0.5,
        )

    def test_uses_last_three_disjoint_windows_and_accepts_a_spread_on_the_boundary(self):
        calibration = self.assess(
            [(4, True)] * 15
            + [(10, True)] + [(10, False)] * 9
            + [(10, False)] * 5 + [(11, False)] * 5
            + [(10, True)] * 2 + [(10, False)] * 8
        )

        self.assertTrue(calibration["stable"])
        self.assertEqual(calibration["status"], "stable")
        self.assertEqual(calibration["mcs_spread"], 0.5)
        self.assertEqual(calibration["pooled_bler"], 0.1)
        self.assertEqual(calibration["windows"], [
            {"mean_mcs": 10.0, "bler": 0.1},
            {"mean_mcs": 10.5, "bler": 0.0},
            {"mean_mcs": 10.0, "bler": 0.2},
        ])
        json.dumps(calibration, allow_nan=False)

    def test_nominal_bler_can_coexist_with_mcs_drift(self):
        calibration = self.assess([
            (mcs, k == 0)
            for mcs in (9, 10, 11)
            for k in range(10)
        ])

        self.assertFalse(calibration["stable"])
        self.assertEqual(calibration["status"], "mcs_drift")
        self.assertEqual(calibration["pooled_bler"], 0.1)
        self.assertEqual(calibration["mcs_spread"], 2.0)

    def test_constant_mcs_with_out_of_target_bler_is_rejected(self):
        calibration = self.assess([(24, False)] * 30)

        self.assertFalse(calibration["stable"])
        self.assertEqual(calibration["status"], "bler_outside_window")
        self.assertEqual(calibration["mcs_spread"], 0.0)
        self.assertEqual(calibration["pooled_bler"], 0.0)

    def test_disabling_mcs_drift_gate_retains_spread_telemetry_and_checks_bler(self):
        calibration = assess_mcs_stability(
            [(mcs, k == 0) for mcs in (9, 10, 12) for k in range(10)],
            window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=None,
        )
        self.assertTrue(calibration["stable"])
        self.assertEqual(calibration["status"], "stable")
        self.assertEqual(calibration["mcs_spread"], 3.0)
        self.assertEqual(calibration["pooled_bler"], 0.1)

    def test_requires_all_three_windows(self):
        calibration = self.assess([(9, False)] * 29)

        self.assertFalse(calibration["stable"])
        self.assertEqual(calibration["status"], "insufficient_samples")
        self.assertIsNone(calibration["pooled_bler"])
        self.assertIsNone(calibration["mcs_spread"])
        self.assertEqual(calibration["windows"], [])

    def test_rejects_invalid_window_and_threshold_parameters(self):
        samples = [(10, False)] * 30
        for bad_window in (0, -1, True, False, 10.0):
            with self.subTest(window_tb=bad_window), self.assertRaises(ValueError):
                assess_mcs_stability(
                    samples, window_tb=bad_window, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=1.0,
                )
        for bad_target in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), float("-inf"), True, False):
            with self.subTest(target_bler=bad_target), self.assertRaises(ValueError):
                assess_mcs_stability(
                    samples, window_tb=10, target_bler=bad_target, bler_tolerance=0.05, max_mcs_spread=1.0,
                )
        for bad_tol in (-0.01, float("nan"), float("inf"), float("-inf"), True, False):
            with self.subTest(bler_tolerance=bad_tol), self.assertRaises(ValueError):
                assess_mcs_stability(
                    samples, window_tb=10, target_bler=0.1, bler_tolerance=bad_tol, max_mcs_spread=1.0,
                )
        for bad_spread in (-0.1, float("nan"), float("inf"), float("-inf"), True, False):
            with self.subTest(max_mcs_spread=bad_spread), self.assertRaises(ValueError):
                assess_mcs_stability(
                    samples, window_tb=10, target_bler=0.1, bler_tolerance=0.05, max_mcs_spread=bad_spread,
                )
        zero_tol = assess_mcs_stability(
            [(10, i == 0) for _ in range(3) for i in range(10)],
            window_tb=10, target_bler=0.1, bler_tolerance=0.0, max_mcs_spread=0.0,
        )
        self.assertTrue(zero_tol["stable"])
        self.assertEqual(zero_tol["status"], "stable")


if __name__ == "__main__":
    unittest.main()
