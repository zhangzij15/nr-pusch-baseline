"""Regression tests for seed aggregation, CLI pre-validation, and waterfall plotting."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir, redirect_stderr, redirect_stdout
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
import run_mcs_waterfall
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
    def test_bad_counts_and_metrics_are_rejected_before_pooling(self):
        for changes in (
            {"num_tb": 0, "tb_errors": 0}, {"num_tb": -1}, {"num_tb": 10.0},
            {"tb_errors": True}, {"tb_errors": -1}, {"tb_errors": 12, "bler": 1.2},
            {"bler": 0.2}, {"bler": float("nan")}, {"bler": True},
            {"thp_wall_clock_mbps": -0.1}, {"thp_wall_clock_mbps": float("inf")},
        ):
            bad = _make_run(8)
            bad["points"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "Seed 8.*single"):
                aggregate_seed_runs({7: {"single": _make_run(7)}, 8: {"single": bad}})

    def test_identical_missing_points_do_not_pass_the_configured_grid_check(self):
        runs = {seed: {"single": _make_run(seed)} for seed in (7, 8)}
        for variants in runs.values():
            variants["single"]["points"].pop()
        with self.assertRaisesRegex(ValueError, "configured SNR"):
            aggregate_seed_runs(runs)

    def test_direct_aggregation_requires_independent_seeds_and_matching_configs(self):
        run7 = _make_run(7, extra_cfg={"channel": {"kind": "awgn"}})
        run8 = _make_run(8, extra_cfg={"channel": {"kind": "tdl"}})
        with self.assertRaisesRegex(ValueError, "key 8 does not match recorded simulation seed 7"):
            aggregate_seed_runs({7: {"single": run7}, 8: {"single": run7}})
        with self.assertRaisesRegex(ValueError, "more than the channel seed"):
            aggregate_seed_runs({7: {"single": run7}, 8: {"single": run8}})
        with self.assertRaisesRegex(ValueError, "same seed"):
            aggregate_seed_runs({7: {"a": run7, "b": run8}})
        budget = 2**53
        with self.assertRaisesRegex(ValueError, "more than the channel seed"):
            aggregate_seed_runs({
                7: {"single": _make_run(7, extra_cfg={"sweep": {"seed": 7, "num_tb_per_snr": budget}})},
                8: {"single": _make_run(8, extra_cfg={"sweep": {"seed": 8, "num_tb_per_snr": budget + 1}})},
            })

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

    def test_malformed_metadata_rejected_while_omitted_metadata_succeeds(self):
        base = _make_run(1, snrs=(-10.0, 0.0), thp=4.0)
        omitted_1 = {k: v for k, v in base.items() if k != "metadata"}
        omitted_2 = {k: v for k, v in _make_run(2, snrs=(-10.0, 0.0), thp=6.0).items() if k != "metadata"}

        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            for label, bad_meta in (("none", None), ("list", []), ("int", 42), ("str", "cpu")):
                bad_single = {**base, "metadata": bad_meta}
                single_path = temp_path / f"single_{label}.json"
                single_path.write_text(json.dumps(bad_single), encoding="utf-8")
                with self.subTest(single_load=label), self.assertRaises(ValueError):
                    load_runs(single_path)

                multi_path = temp_path / f"multi_{label}.json"
                multi_path.write_text(json.dumps({"runs": {"a": base, "b": bad_single}}), encoding="utf-8")
                with self.subTest(multi_load=label), self.assertRaises(ValueError):
                    load_runs(multi_path)

                with self.subTest(direct_aggregate=label), self.assertRaisesRegex(ValueError, "metadata"):
                    aggregate_seed_runs({1: {"single": bad_single}})

            # Omitted metadata remains valid across load_runs, aggregate_seed_runs, and aggregate_directories.
            d1, d2 = temp_path / "omit1", temp_path / "omit2"
            d1.mkdir()
            d2.mkdir()
            (d1 / "summary.json").write_text(json.dumps(omitted_1), encoding="utf-8")
            (d2 / "summary.json").write_text(json.dumps(omitted_2), encoding="utf-8")
            self.assertEqual(load_runs(d1 / "summary.json"), {"single": omitted_1})
            out = aggregate_directories([d1, d2], temp_path / "omit_out")
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["seeds"], [1, 2])
            self.assertAlmostEqual(summary["points"][0]["throughput_mean_mbps"], 5.0)

            # Direct aggregate_seed_runs rejects non-dict runs/points cleanly with ValueError.
            with self.assertRaises(ValueError):
                aggregate_seed_runs({1: ["single"]})
            with self.assertRaises(ValueError):
                aggregate_seed_runs({1: {"single": None}})
            with self.assertRaises(ValueError):
                aggregate_seed_runs({1: {"single": {**omitted_1, "points": {"bad": 1}}}})
            with self.assertRaises(ValueError):
                aggregate_seed_runs({1: {"single": {**omitted_1, "points": [None]}}})

            # Non-dict sweep and boolean seed in a variant are rejected cleanly.
            bad_sweep = temp_path / "bad_sweep"
            bad_sweep.mkdir()
            (bad_sweep / "summary.json").write_text(
                json.dumps({"config": {"sweep": None}, "points": base["points"]}), encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "sweep"):
                aggregate_directories([bad_sweep], temp_path / "bad_sweep_out")

            bool_seed = temp_path / "bool_seed"
            bool_seed.mkdir()
            (bool_seed / "summary.json").write_text(json.dumps({
                "runs": {"a": _make_run(1), "b": _make_run(True)},
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer"):
                aggregate_directories([bool_seed], temp_path / "bool_seed_out")

    def test_aggregate_seeds_cli_rejects_malformed_metadata_and_accepts_omitted_metadata(self):
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            base_run = {
                "config": {"sweep": {"seed": 1}},
                "points": [{"snr_db": 0.0, "thp_scheduled_mbps": 1.0, "bler": 0.0, "tb_errors": 0, "num_tb": 1}],
            }
            for label, bad_meta in (("none", None), ("list", []), ("int", 42)):
                for variant_form, payload in (
                    ("single", {**base_run, "metadata": bad_meta}),
                    ("runs", {"runs": {"a": base_run, "b": {**base_run, "metadata": bad_meta}}}),
                ):
                    src = temp_path / f"{variant_form}_{label}"
                    src.mkdir()
                    (src / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
                    out_dir = temp_path / f"out_{variant_form}_{label}"
                    err = StringIO()
                    with self.subTest(form=variant_form, metadata=label), redirect_stderr(err):
                        code = aggregate_seeds.main([str(src), "--output-dir", str(out_dir)])
                    self.assertEqual(code, 2)
                    self.assertIn("Seed aggregation failed", err.getvalue())
                    self.assertFalse(out_dir.exists())

            # Omitted metadata must still succeed through the CLI.
            ok_src = temp_path / "omitted_meta"
            ok_src.mkdir()
            (ok_src / "summary.json").write_text(json.dumps(base_run), encoding="utf-8")
            ok_out = temp_path / "out_omitted_meta"
            out_buf = StringIO()
            err_buf = StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                code = aggregate_seeds.main([str(ok_src), "--output-dir", str(ok_out)])
            self.assertEqual(code, 0)
            self.assertEqual(err_buf.getvalue(), "")
            self.assertTrue((ok_out / "summary.json").is_file())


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

    def test_default_output_dirs_use_top_level_results_without_package_results(self):
        from pusch_baseline import __main__ as pkg_cli
        import pusch_baseline.mcs_waterfall_channel as wf_chan

        configs = Path(__file__).resolve().parents[1] / "configs"
        single_point = {
            "snr_db": 0.0,
            "num_tb": 2,
            "tb_errors": 0,
            "bler": 0.0,
            "bler_ci95": [0.0, 0.84],
            "zero_error_bler_upper95": 0.776,
            "tb_size_bits": 2856,
            "attempted_payload_bits": 5712,
            "delivered_payload_bits": 5712,
            "slot_seconds": 0.0005,
            "thp_scheduled_mbps": 5.712,
        }
        single_run = {
            "config": {"sweep": {"seed": 7, "snr_db": [0.0]}},
            "metadata": {"backend": "pytorch", "device": "cpu"},
            "points": [single_point],
        }
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            fake_project = temp_path / "repo"
            fake_package = fake_project / "pusch_baseline"
            fake_package.mkdir(parents=True)
            external_cwd = temp_path / "external_cwd"
            external_cwd.mkdir()

            with chdir(external_cwd):
                # 1. run_uplink.py without --output-dir resolves <PROJECT_DIR>/results/uplink_<UTC>
                with (
                    patch.object(run_uplink, "PROJECT_DIR", fake_project),
                    patch.object(run_uplink, "PACKAGE_DIR", fake_package),
                    patch.object(run_uplink, "simulate", return_value=single_run),
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()),
                ):
                    code = run_uplink.main([
                        "--single", "--config", str(configs / "awgn_siso.json"), "--snr=0", "--num-tb", "2",
                    ])
                self.assertEqual(code, 0)
                uplink_dirs = list((fake_project / "results").glob("uplink_*"))
                self.assertEqual(len(uplink_dirs), 1)
                self.assertTrue((uplink_dirs[0] / "summary.json").is_file())

                # 2. run_ice_rce.py without --output-dir resolves <PROJECT_DIR>/results/ice_rce_<UTC>
                fake_ice = (
                    (0.0,),
                    {key: _make_run(7, (0.0,)) for key, *_ in run_ice_rce.VARIANTS},
                )
                with (
                    patch.object(run_ice_rce, "PROJECT_DIR", fake_project),
                    patch.object(run_ice_rce, "PACKAGE_DIR", fake_package),
                    patch.object(run_ice_rce, "_run_paired_shard", return_value=fake_ice),
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()),
                ):
                    code = run_ice_rce.main([
                        "--config", str(configs / "cdl_c_4t64r_codebooks.json"), "--snr=0", "--workers", "1",
                    ])
                self.assertEqual(code, 0)
                ice_dirs = list((fake_project / "results").glob("ice_rce_*"))
                self.assertEqual(len(ice_dirs), 1)
                self.assertTrue((ice_dirs[0] / "summary.json").is_file())

                # 3. run_mcs_waterfall.py without --output-dir resolves <PROJECT>/results/mcs_waterfall_<UTC>
                def fake_bank(cfg, snrs, num_tb, directory, **kwargs):
                    bank = {
                        "snrs": [float(s) for s in snrs],
                        "num_tb": num_tb,
                        "tx_power_mode": "full_power",
                        "srs_estimator": "real",
                        "srs_power_per_active_re": 1.0,
                        "ue_yaw_offsets_deg": [],
                        "slots_sha256": "0" * 64,
                    }
                    (Path(directory) / "bank.json").write_text(json.dumps(bank), encoding="utf-8")

                wf_point = [{
                    "mcs_index": 5, "snr_db": -10.0, "tb_size_bits": 5120,
                    "num_tb": 2, "tb_errors": 0, "bler": 0.0,
                }]
                with (
                    patch.object(run_mcs_waterfall, "PROJECT", fake_project),
                    patch.object(run_mcs_waterfall, "PACKAGE", fake_package),
                    patch.object(wf_chan, "write_channel_bank", side_effect=fake_bank),
                    patch.object(run_mcs_waterfall, "_run_curve", return_value=wf_point),
                    patch.object(run_mcs_waterfall, "ProcessPoolExecutor",
                                 side_effect=lambda **kw: ThreadPoolExecutor(1)),
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()),
                ):
                    run_mcs_waterfall.main([
                        "--config", str(configs / "cdl_c_4t64r_codebooks.json"),
                        "--mcs", "5", "--snr-db=-10", "--num-tb", "2", "--workers", "1",
                    ])
                wf_dirs = list((fake_project / "results").glob("mcs_waterfall_*"))
                self.assertEqual(len(wf_dirs), 1)
                self.assertTrue((wf_dirs[0] / "summary.json").is_file())
                self.assertTrue((wf_dirs[0] / "settings.json").is_file())

                # None of the three root CLIs created package-internal pusch_baseline/results/ or CWD results/
                self.assertFalse((fake_package / "results").exists())
                self.assertFalse((external_cwd / "results").exists())

                # 4. python -m pusch_baseline without --output-dir resolves CWD-relative ./results/pusch_<UTC>
                with (
                    patch.object(pkg_cli, "simulate", return_value=single_run),
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()),
                ):
                    code = pkg_cli.main([
                        "--config", str(configs / "awgn_siso.json"), "--snr=0", "--num-tb", "2",
                    ])
                self.assertEqual(code, 0)
                pusch_dirs = list((external_cwd / "results").glob("pusch_*"))
                self.assertEqual(len(pusch_dirs), 1)
                self.assertTrue((pusch_dirs[0] / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
