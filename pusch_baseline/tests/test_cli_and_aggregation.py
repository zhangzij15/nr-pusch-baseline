"""Regression tests for seed aggregation, CLI pre-validation, and waterfall plotting."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import aggregate_seeds
from pusch_baseline.mcs_waterfall_plot import write_mcs_waterfall_figure
from pusch_baseline.seed_aggregation import (
    aggregate_directories, aggregate_seed_runs, load_runs, write_seed_aggregate,
)
import run_ice_rce
import run_uplink


def _make_run(seed: int, snrs=(-10.0, 0.0), thp: float = 5.0, *, extra_cfg: dict | None = None):
    cfg = {"sweep": {"seed": seed, "snr_db": list(snrs)}, **(extra_cfg or {})}
    meta = {"backend": "pytorch", "sionna_version": "2.2.0", "torch_version": "2.15.0", "device": "cpu"}
    points = [
        {"snr_db": float(snr), "thp_wall_clock_mbps": thp, "bler": 0.1, "tb_errors": 1, "num_tb": 10}
        for snr in snrs
    ]
    return {"config": cfg, "metadata": meta, "points": points}


class SeedAggregationValidationTests(unittest.TestCase):
    def test_load_runs_rejects_waterfall_aggregate_and_scalar_json(self):
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            bad_payloads = {
                "scalar.json": "123",
                "list.json": "[]",
                "waterfall.json": json.dumps({"metadata": {}, "points": [{"mcs_index": 0, "snr_db": -10.0}]}),
                "aggregate.json": json.dumps({"seeds": [1, 2], "points": [{"variant": "a", "snr_db": -10.0}]}),
                "empty_runs.json": json.dumps({"runs": {}}),
                "invalid_run_entry.json": json.dumps({"runs": {"a": {"points": []}}}),
            }
            for filename, text in bad_payloads.items():
                path = temp_path / filename
                path.write_text(text, encoding="utf-8")
                with self.subTest(filename=filename), self.assertRaises(ValueError):
                    load_runs(path)

    def test_aggregate_seeds_cli_handles_scalar_and_waterfall_json_cleanly(self):
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            for name, content in (
                ("scalar", "123"),
                ("waterfall", json.dumps({"metadata": {}, "points": [{"mcs_index": 0, "snr_db": -10.0}]})),
            ):
                src = temp_path / name
                src.mkdir()
                (src / "summary.json").write_text(content, encoding="utf-8")
                err = StringIO()
                with redirect_stderr(err):
                    code = aggregate_seeds.main([str(src), "--output-dir", str(temp_path / f"out_{name}")])
                self.assertEqual(code, 2)
                self.assertIn("Seed aggregation failed", err.getvalue())

    def test_aggregate_directories_rejects_empty_and_swapped_configs_and_accepts_int_vs_float(self):
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            with self.assertRaisesRegex(ValueError, "At least one seeded run"):
                aggregate_directories([], temp_path / "empty_out")

            # Swapped variant configs between seeds must be rejected.
            d1, d2 = temp_path / "swap1", temp_path / "swap2"
            d1.mkdir()
            d2.mkdir()
            (d1 / "summary.json").write_text(json.dumps({
                "runs": {
                    "full": _make_run(1, extra_cfg={"tag": "A"}),
                    "noncoherent": _make_run(1, extra_cfg={"tag": "B"}),
                },
            }), encoding="utf-8")
            (d2 / "summary.json").write_text(json.dumps({
                "runs": {
                    "full": _make_run(2, extra_cfg={"tag": "B"}),
                    "noncoherent": _make_run(2, extra_cfg={"tag": "A"}),
                },
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "more than the channel seed"):
                aggregate_directories([d1, d2], temp_path / "swap_out")

            # Int vs float SNR arrays represent the same config and must aggregate.
            i1, i2 = temp_path / "int_seed", temp_path / "float_seed"
            i1.mkdir()
            i2.mkdir()
            (i1 / "summary.json").write_text(json.dumps(_make_run(1, snrs=(-10, 0), thp=4.0)), encoding="utf-8")
            (i2 / "summary.json").write_text(json.dumps(_make_run(2, snrs=(-10.0, 0.0), thp=6.0)), encoding="utf-8")
            out = aggregate_directories([i1, i2], temp_path / "int_float_out")
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["seeds"], [1, 2])
            self.assertAlmostEqual(summary["points"][0]["throughput_mean_mbps"], 5.0)

            # Bool vs int must remain distinct.
            b1, b2 = temp_path / "bool_seed", temp_path / "num_seed"
            b1.mkdir()
            b2.mkdir()
            (b1 / "summary.json").write_text(
                json.dumps(_make_run(1, extra_cfg={"channel": {"normalize": True}})), encoding="utf-8",
            )
            (b2 / "summary.json").write_text(
                json.dumps(_make_run(2, extra_cfg={"channel": {"normalize": 1}})), encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "more than the channel seed"):
                aggregate_directories([b1, b2], temp_path / "bool_out")

    def test_aggregate_seed_runs_validates_points_duplicates_order_and_variant_snrs(self):
        r1 = _make_run(1, snrs=(-10.0,))
        r2 = _make_run(2, snrs=(-10.0,), thp=7.0)

        with self.assertRaisesRegex(ValueError, "at least one variant"):
            aggregate_seed_runs({1: {}})

        # Seed 1 empty, seed 2 non-empty must raise ValueError (not KeyError).
        with self.assertRaisesRegex(ValueError, "no completed SNR points"):
            aggregate_seed_runs({1: {"single": {**r1, "points": []}}, 2: {"single": r2}})

        # All empty must be rejected before writing outputs.
        with TemporaryDirectory() as temp, self.assertRaisesRegex(ValueError, "no completed SNR points"):
            write_seed_aggregate(Path(temp) / "empty", {1: {"single": {**r1, "points": []}}})

        # Duplicate SNR within one run must be rejected.
        dup = {**r1, "points": [r1["points"][0], r1["points"][0]]}
        with self.assertRaisesRegex(ValueError, "duplicate SNR"):
            aggregate_seed_runs({1: {"single": dup}})

        # Variants with different SNR grids must raise ValueError (not KeyError).
        with self.assertRaisesRegex(ValueError, "different SNR points"):
            aggregate_seed_runs({1: {"a": _make_run(1, snrs=(-10.0,)), "b": _make_run(1, snrs=(-5.0,))}})

        # Reordered variant keys across seeds are accepted and preserve seed-0 order.
        reordered = aggregate_seed_runs({
            1: {"a": r1, "b": _make_run(1, snrs=(-10.0,), thp=3.0)},
            2: {"b": _make_run(2, snrs=(-10.0,), thp=5.0), "a": r2},
        })
        self.assertEqual([row["variant"] for row in reordered["points"]], ["a", "b"])
        self.assertEqual(reordered["paired_differences"][0]["variant_a"], "a")
        self.assertAlmostEqual(reordered["paired_differences"][0]["difference_mean_mbps"], 2.0)


class McsWaterfallPlotTests(unittest.TestCase):
    def test_waterfall_figure_handles_edge_cases_without_findfont_warnings(self):
        cases = [
            ("partial_single_zero", 1, [{"mcs_index": 0, "snr_db": 0.0, "num_tb": 8, "tb_errors": 0}]),
            ("no_zero_errors", 1, [
                {"mcs_index": 0, "snr_db": -26.0, "num_tb": 16, "tb_errors": 16},
                {"mcs_index": 0, "snr_db": -24.0, "num_tb": 16, "tb_errors": 4},
            ]),
            ("table2_256qam", 2, [
                {"mcs_index": 27, "snr_db": 8.0, "num_tb": 16, "tb_errors": 4},
                {"mcs_index": 27, "snr_db": 12.0, "num_tb": 16, "tb_errors": 0},
            ]),
        ]
        logger = logging.getLogger("matplotlib.font_manager")
        with TemporaryDirectory() as temp:
            for name, table, rows in cases:
                with self.subTest(name=name), self.assertNoLogs(logger, level="WARNING"):
                    out = write_mcs_waterfall_figure(rows, Path(temp) / f"{name}.png", mcs_table=table)
                    self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


class CliPreValidationAndErrorLimitedTests(unittest.TestCase):
    def test_run_uplink_prevalidates_before_spawning_workers_and_clamps_thread_workers(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            # Non-adaptive config without --single must fail before ProcessPoolExecutor is created.
            with patch.object(run_uplink, "ProcessPoolExecutor",
                              side_effect=AssertionError("Pool must not spawn on invalid config")):
                err = StringIO()
                with redirect_stderr(err):
                    code = run_uplink.main([
                        "--config", str(configs / "awgn_siso.json"),
                        "--workers", "2", "--output-dir", str(temp_path / "awgn_cmp"),
                    ])
                self.assertEqual(code, 2)
                self.assertIn("adaptive four-port codebook", err.getvalue())

            # Config with target_block_errors without --single must fail before pool spawn.
            tbe_cfg = json.loads((configs / "cdl_c_4t64r_dsudd.json").read_text(encoding="utf-8"))
            tbe_cfg["sweep"]["target_block_errors"] = 2
            tbe_cfg["sweep"]["min_tb_per_snr"] = 2
            tbe_path = temp_path / "tbe.json"
            tbe_path.write_text(json.dumps(tbe_cfg), encoding="utf-8")
            with patch.object(run_uplink, "ProcessPoolExecutor",
                              side_effect=AssertionError("Pool must not spawn on target_block_errors")):
                err = StringIO()
                with redirect_stderr(err):
                    code = run_uplink.main([
                        "--config", str(tbe_path), "--workers", "2", "--output-dir", str(temp_path / "tbe_cmp"),
                    ])
                self.assertEqual(code, 2)
                self.assertIn("fixed TB count", err.getvalue())

            # Custom channel must fail upfront.
            custom_cfg = json.loads((configs / "awgn_siso.json").read_text(encoding="utf-8"))
            custom_cfg["channel"]["kind"] = "custom"
            custom_path = temp_path / "custom.json"
            custom_path.write_text(json.dumps(custom_cfg), encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                code = run_uplink.main([
                    "--single", "--config", str(custom_path), "--output-dir", str(temp_path / "custom_out"),
                ])
            self.assertEqual(code, 2)
            self.assertIn("Python simulate API", err.getvalue())

            # Effective worker count passed to configure_worker_env is clamped to len(snr_db).
            seen_workers = []

            def record_env(workers, **kwargs):
                seen_workers.append(workers)

            with (patch.object(run_uplink, "configure_worker_env", side_effect=record_env),
                  patch.object(run_uplink, "simulate_codebook_comparison", side_effect=RuntimeError("stop"))):
                err = StringIO()
                with redirect_stderr(err), redirect_stdout(StringIO()):
                    run_uplink.main([
                        "--config", str(configs / "cdl_c_4t64r_codebooks.json"),
                        "--snr=-8", "--workers", "4", "--output-dir", str(temp_path / "one_snr"),
                    ])
            self.assertEqual(seen_workers, [1])

    def test_run_ice_rce_rejects_custom_channel_upfront_and_completes_target_block_errors(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            custom_cfg = json.loads((configs / "cdl_c_4t64r_dsudd.json").read_text(encoding="utf-8"))
            custom_cfg["channel"] = {"kind": "custom", "num_rx_ant": 4, "estimator": "ls", "normalize": False}
            custom_path = temp_path / "custom_ice.json"
            custom_path.write_text(json.dumps(custom_cfg), encoding="utf-8")
            with patch.object(run_ice_rce, "ProcessPoolExecutor",
                              side_effect=AssertionError("Pool must not spawn on custom channel")):
                err = StringIO()
                with redirect_stderr(err):
                    code = run_ice_rce.main([
                        "--config", str(custom_path), "--snr=-10,0", "--workers", "2",
                        "--output-dir", str(temp_path / "custom_out"),
                    ])
                self.assertEqual(code, 2)
                self.assertIn("Python simulate API", err.getvalue())

            # Fast 4-PRB TDL config with target_block_errors where ICE and RCE stop at different TBs.
            tdl_tbe = {
                "carrier": {"subcarrier_spacing_khz": 30, "n_size_grid": 4},
                "pusch": {"num_antenna_ports": 4, "rank": 1, "precoding": "codebook", "tpmi": 0, "mcs_index": 5},
                "channel": {
                    "kind": "tdl", "profile": "C", "delay_spread_ns": 100,
                    "carrier_frequency_ghz": 3.5, "ue_speed_kmh": 3, "num_rx_ant": 2, "estimator": "ls",
                },
                "sweep": {
                    "snr_db": [-2.0, 2.0], "num_tb_per_snr": 6, "batch_size": 1,
                    "seed": 144, "target_block_errors": 1, "min_tb_per_snr": 1,
                },
                "adaptation": {
                    "tdd_pattern": "DSUDD", "srs_period_slots": 5, "srs_start_symbol": 10,
                    "rank_tpmi_candidates": [[1, 0], [1, 3]],
                    "mcs_thresholds_db": [[5, 0.0]], "sinr_margin_db": 0.0,
                },
            }
            tdl_path = temp_path / "tdl_tbe.json"
            tdl_path.write_text(json.dumps(tdl_tbe), encoding="utf-8")
            out_dir = temp_path / "ice_rce_tbe_out"
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                code = run_ice_rce.main([
                    "--config", str(tdl_path), "--snr=-2,2", "--workers", "1", "--output-dir", str(out_dir),
                ])
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "results.csv").is_file())
            self.assertFalse((out_dir / "paired_differences.csv").exists())
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertNotIn("paired_throughput_differences", summary)


if __name__ == "__main__":
    unittest.main()
