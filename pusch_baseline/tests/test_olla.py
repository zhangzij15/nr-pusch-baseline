"""Tests for target-BLER calibration and its configuration."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pusch_baseline.config import AdaptationSettings, OllaSettings, SimulationConfig, load_config
from pusch_baseline.olla import McsIndexController, OllaController


class OllaControllerTests(unittest.TestCase):
    def test_failure_raises_margin_and_success_lowers_it_with_clipping(self):
        controller = OllaController(OllaSettings(step_db=2.0, max_offset_db=2.0))

        controller.observe(True, lowest_mcs=False, highest_mcs=False)
        self.assertAlmostEqual(controller.margin_offset_db, 1.8)
        controller.observe(False, lowest_mcs=False, highest_mcs=False)
        self.assertAlmostEqual(controller.margin_offset_db, 1.6)
        controller.observe(True, lowest_mcs=False, highest_mcs=False)
        self.assertEqual(controller.margin_offset_db, 2.0)

        for _ in range(30):
            controller.observe(False, lowest_mcs=True, highest_mcs=False)
        self.assertEqual(controller.margin_offset_db, -2.0)

    def test_summary_checks_the_recent_window_after_warmup(self):
        controller = OllaController(OllaSettings(warmup_tb=20, window_tb=10))
        self.assertEqual(controller.summary()["calibration_status"], "insufficient_samples")
        self.assertIsNone(controller.summary()["calibration_bler"])

        for _ in range(10):
            controller.observe(True, lowest_mcs=True, highest_mcs=False)
        self.assertEqual(controller.summary()["calibration_status"], "insufficient_samples")

        for failed in [True] + [False] * 9:
            controller.observe(failed, lowest_mcs=False, highest_mcs=False)
        summary = controller.summary()

        self.assertEqual(summary["calibration_status"], "converged")
        self.assertEqual(summary["calibration_bler"], 0.1)
        self.assertEqual(summary["calibration_num_tb"], 10)
        self.assertEqual(summary["calibration_total_tb"], 20)
        self.assertEqual(summary["margin_offset_db"], controller.margin_offset_db)

    def test_reports_ceiling_and_out_of_target_windows(self):
        settings = OllaSettings(warmup_tb=10, window_tb=10)

        for errors, lowest, highest, expected in [
            (0, False, True, "at_mcs_ceiling"),
            (0, False, False, "below_target"),
            (3, True, False, "above_target"),
        ]:
            with self.subTest(errors=errors, highest=highest):
                controller = OllaController(settings)
                for tb in range(10):
                    controller.observe(tb < errors, lowest_mcs=lowest, highest_mcs=highest)

                summary = controller.summary()
                self.assertEqual(summary["calibration_status"], expected)
                self.assertEqual(summary["calibration_all_lowest_mcs"], lowest)
                self.assertEqual(summary["calibration_all_highest_mcs"], highest)

    def test_mcs_index_controller_validates_indices_and_initial_mcs(self):
        for axis in ("index", "ladder"):
            settings = OllaSettings(control="mcs_index", mcs_axis=axis)
            for bad_indices in ((), [5, 5, 10], [False, 5], [True, 5], [5.0, 10], ["5", 10]):
                with self.subTest(axis=axis, bad_indices=bad_indices), self.assertRaises(ValueError):
                    McsIndexController(settings, 5, bad_indices)
            for bad_initial in (True, False, 5.0, "5"):
                with self.subTest(axis=axis, bad_initial=bad_initial), self.assertRaises(ValueError):
                    McsIndexController(settings, bad_initial, (5, 10))
            ctrl = McsIndexController(settings, 5, (10, 5))
            self.assertEqual(ctrl.mcs_index, 5)


class OllaSettingsTests(unittest.TestCase):
    def test_loads_optional_nested_settings_and_keeps_existing_configs(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "target.json"
            for raw, expected in [
                ({}, None),
                ({"adaptation": {"olla": None}}, None),
                ({"adaptation": {"olla": {"warmup_tb": 30, "window_tb": 10}}},
                 OllaSettings(warmup_tb=30, window_tb=10, control="sinr_margin")),
            ]:
                with self.subTest(raw=raw):
                    path.write_text(json.dumps(raw), encoding="utf-8")
                    cfg = load_config(path)
                    self.assertEqual(cfg.adaptation.olla if cfg.adaptation else None, expected)

    def test_rejects_invalid_targets_bounds_and_windows(self):
        settings = OllaSettings()
        for invalid in [
            replace(settings, target_bler=0.0),
            replace(settings, target_bler=1.0),
            replace(settings, warmup_tb=0),
            replace(settings, window_tb=settings.warmup_tb + 1),
            replace(settings, tolerance=-0.01),
            replace(settings, step_db=0.0),
            replace(settings, max_offset_db=float("inf")),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                invalid.validate()

    def test_rejects_early_stop_when_olla_is_enabled(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            sweep=replace(base.sweep, target_block_errors=1),
            adaptation=AdaptationSettings(olla=OllaSettings()),
        )

        with self.assertRaisesRegex(ValueError, "target_block_errors"):
            cfg.validate()

    def test_fit_budget_shrinks_windows_for_short_overrides(self):
        gated = OllaSettings(warmup_tb=500, window_tb=120, max_mcs_spread=1.5)
        # Only the evaluation budget changes: three windows must still fit into 60 TBs.
        self.assertEqual(gated.fit_budget(60), replace(gated, window_tb=20))
        # Overriding warmup reserves the first half for initial MCS ramp-up.
        self.assertEqual(gated.fit_budget(300, warmup_tb=240), replace(gated, warmup_tb=240, window_tb=40))
        gated.fit_budget(60).validate()
        gated.fit_budget(300, warmup_tb=240).validate()
        plain = OllaSettings(warmup_tb=100, window_tb=40)
        self.assertEqual(plain.fit_budget(10, warmup_tb=30), replace(plain, warmup_tb=30, window_tb=30))
        self.assertEqual(plain.fit_budget(10), plain)


if __name__ == "__main__":
    unittest.main()
