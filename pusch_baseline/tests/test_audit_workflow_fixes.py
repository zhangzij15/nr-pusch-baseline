"""Regression tests for workflow, waterfall, statistics, CLI, and test-runner audit fixes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pusch_baseline import load_config
from pusch_baseline.mcs_waterfall import simulate_mcs_curve
from pusch_baseline.mcs_waterfall_channel import WaterfallWeights, _variance_by_snr, write_channel_bank
from pusch_baseline.outputs import summarize_point
from pusch_baseline.seed_aggregation import aggregate_seed_runs
from pusch_baseline.simulation import default_intra_threads
from pusch_baseline.tests import run_parallel
from pusch_baseline.throughput_statistics import index_snr_points, paired_throughput_differences
import run_ice_rce
import run_mcs_waterfall
import run_uplink


def _tiny_waterfall_cfg():
    base = load_config(Path(__file__).resolve().parents[1] / "configs" / "cdl_c_4t64r_codebooks.json")
    return replace(
        base,
        carrier=replace(base.carrier, n_size_grid=4),
        channel=replace(base.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
        pusch=replace(base.pusch, mcs_index=5),
        adaptation=replace(base.adaptation, mcs_indices=(5,)),
    )


class _CancelTrackingPool(ThreadPoolExecutor):
    def __init__(self, *args, record=None, **kwargs):
        self._record = record
        super().__init__(*args, **kwargs)

    def shutdown(self, wait=True, *, cancel_futures=False):
        if self._record is not None:
            self._record.append((wait, cancel_futures))
        return super().shutdown(wait=wait, cancel_futures=cancel_futures)


class WaterfallAuditFixesTests(unittest.TestCase):
    def test_simulate_mcs_curve_validates_estimator_precision_and_bank_dtype(self):
        cfg = _tiny_waterfall_cfg()
        with TemporaryDirectory() as temp:
            bank = write_channel_bank(cfg, [-10.0], 2, Path(temp), defer_weights=True)
            for bad_est in ("mmse", "ideal", ""):
                bad_cfg = replace(cfg, channel=replace(cfg.channel, estimator=bad_est))
                with self.subTest(estimator=bad_est), self.assertRaisesRegex(ValueError, "channel.estimator"):
                    simulate_mcs_curve(bad_cfg, temp, 5, 2, snr_points=[-10.0])

            bad_prec = replace(cfg, precision="float64")
            with self.assertRaisesRegex(ValueError, "precision"):
                simulate_mcs_curve(bad_prec, temp, 5, 2, snr_points=[-10.0])
            with self.assertRaisesRegex(ValueError, "precision"):
                WaterfallWeights(bad_prec, temp, bank)

            double_cfg = replace(cfg, precision="double")
            with self.assertRaisesRegex(ValueError, "precision"):
                WaterfallWeights(double_cfg, temp, bank)
            with self.assertRaisesRegex(ValueError, "precision"):
                simulate_mcs_curve(double_cfg, temp, 5, 2, snr_points=[-10.0])

    def test_waterfall_noise_variance_matches_checked_noise_variance_at_float32_edges(self):
        edge_snrs = (-385.318394223393682, 379.297794666046116)
        for snr in edge_snrs:
            with self.subTest(snr=snr):
                with self.assertRaisesRegex(ValueError, "numeric range"):
                    _variance_by_snr([snr], np.complex64)
                with TemporaryDirectory() as temp:
                    out_dir = Path(temp) / "out"
                    err = StringIO()
                    with (
                        patch("pusch_baseline.simulation.configure_runtime",
                              side_effect=AssertionError("configure_runtime must not run")),
                        redirect_stderr(err),
                        self.assertRaises(SystemExit) as ctx,
                    ):
                        run_mcs_waterfall.main([
                            "--mcs", "0", "--num-tb", "2", f"--snr-db={snr!r}", "--output-dir", str(out_dir),
                        ])
                    self.assertEqual(ctx.exception.code, 2)
                    self.assertIn("numeric range", err.getvalue())
                    self.assertFalse(out_dir.exists())

    def test_simulate_mcs_curve_and_cli_resume_ignore_stray_cached_snr_points(self):
        cfg = _tiny_waterfall_cfg()
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            bank_dir = temp_path / "bank"
            snrs = [float(s) for s in range(-36, 13)]
            write_channel_bank(cfg, snrs, 2, bank_dir, defer_weights=True)
            baseline = simulate_mcs_curve(cfg, bank_dir, 5, 2, min_snr_step=1.0)
            baseline_snrs = [p["snr_db"] for p in baseline]
            unvisited = next(s for s in snrs if s not in baseline_snrs)
            stray, = simulate_mcs_curve(cfg, bank_dir, 5, 2, snr_points=[unvisited])

            # Direct Python API must not leak stray completed_points into the adaptive curve.
            resumed = simulate_mcs_curve(cfg, bank_dir, 5, 2, completed_points=[stray], min_snr_step=1.0)
            self.assertEqual([p["snr_db"] for p in resumed], baseline_snrs)
            self.assertNotIn(unvisited, [p["snr_db"] for p in resumed])

            # CLI interrupted resume with an extra valid point file must write a reloadable row.
            cfg_dict = json.loads(run_mcs_waterfall.DEFAULT_CONFIG.read_text(encoding="utf-8"))
            cfg_dict["carrier"]["n_size_grid"] = 4
            cfg_dict["channel"].update(kind="tdl", num_rx_ant=2, estimator="perfect")
            cfg_dict["pusch"]["mcs_index"] = 5
            cfg_dict["adaptation"]["mcs_indices"] = [5]
            cfg_path = temp_path / "tiny.json"
            cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
            out = temp_path / "wf"
            argv = ["--config", str(cfg_path), "--output-dir", str(out), "--mcs", "5", "--num-tb", "2", "--workers", "1"]
            with (
                patch("pusch_baseline.simulation.configure_worker_env"),
                patch("pusch_baseline.simulation.configure_runtime", return_value={"backend": "pytorch", "device": "cpu"}),
                patch.object(run_mcs_waterfall, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
                patch.object(run_mcs_waterfall, "_write_summary"),
                redirect_stdout(StringIO()),
            ):
                run_mcs_waterfall.main(argv)
                row_file = out / "mcs_checkpoints" / "05.json"
                pts = json.loads(row_file.read_text(encoding="utf-8"))
                row_file.unlink()
                (out / "mcs_checkpoints" / "05" / f"{pts[-1]['snr_db']}.json").unlink()
                (out / "mcs_checkpoints" / "05" / f"{unvisited}.json").write_text(json.dumps(stray), encoding="utf-8")

                # Resume 1 writes clean 05.json without unvisited SNR; Resume 2 reloads cleanly.
                run_mcs_waterfall.main(argv)
                rebuilt = json.loads(row_file.read_text(encoding="utf-8"))
                self.assertEqual(rebuilt, pts)
                with patch("pusch_baseline.mcs_waterfall_channel.write_channel_bank",
                           side_effect=AssertionError("valid row should not rebuild bank")):
                    run_mcs_waterfall.main(argv)

    def test_waterfall_weights_normalizes_negative_indices_and_cleans_up_failed_bank(self):
        cfg = _tiny_waterfall_cfg()
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            eager_dir = temp_path / "eager"
            deferred_dir = temp_path / "deferred"
            write_channel_bank(cfg, [-12.0, -6.0, 0.0], 2, eager_dir, defer_weights=False)
            bank = write_channel_bank(cfg, [-12.0, -6.0, 0.0], 2, deferred_dir, defer_weights=True)
            expected = np.load(eager_dir / "weights.npy")

            with WaterfallWeights(cfg, deferred_dir, bank) as weights:
                np.testing.assert_array_equal(weights[-1], expected[-1])
                np.testing.assert_array_equal(weights[-3], expected[0])
                with self.assertRaises(TypeError):
                    _ = weights[True]
                with self.assertRaises(IndexError):
                    _ = weights[3]
                with self.assertRaises(IndexError):
                    _ = weights[-4]
            self.assertEqual(
                sorted(p.name for p in deferred_dir.glob("weights_*.npy")),
                ["weights_0.npy", "weights_2.npy"],
            )

            # Mid-write failure must unlink partial bank files so retry in same directory succeeds.
            retry_dir = temp_path / "retry"
            with self.assertRaisesRegex(RuntimeError, "boom"):
                write_channel_bank(
                    cfg, [-10.0], 2, retry_dir, defer_weights=True,
                    on_progress=lambda _d, _t: (_ for _ in ()).throw(RuntimeError("boom")),
                )
            self.assertEqual(list(retry_dir.iterdir()), [])
            meta = write_channel_bank(cfg, [-10.0], 2, retry_dir, defer_weights=True)
            self.assertEqual(meta["num_tb"], 2)

    def test_run_mcs_waterfall_respects_env_thread_caps_and_clamps_worker_budget(self):
        script = """
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
import pusch_baseline.mcs_waterfall_channel as mwc
import run_mcs_waterfall as cli

mode = sys.argv[1]
seen = {}
orig_wcb = mwc.write_channel_bank
def spy_wcb(*a, **kw):
    seen['bank_threads'] = torch.get_num_threads()
    return orig_wcb(*a, **kw)

orig_pool = cli.ProcessPoolExecutor
def spy_pool(**kw):
    seen['pool_workers'] = kw.get('max_workers')
    seen['pool_env_intra'] = os.environ.get('PUSCH_INTRA_THREADS')
    seen['pool_env_omp'] = os.environ.get('OMP_NUM_THREADS')
    return ThreadPoolExecutor(1)

cfg = json.loads(cli.DEFAULT_CONFIG.read_text(encoding='utf-8'))
cfg['carrier']['n_size_grid'] = 4
cfg['channel'].update(kind='tdl', num_rx_ant=2, estimator='perfect')
cfg['pusch']['mcs_index'] = 5
cfg['adaptation']['mcs_indices'] = [5]

with TemporaryDirectory() as tmp:
    cfg_path = Path(tmp) / 'tiny.json'
    cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
    out = Path(tmp) / 'out'
    with patch.object(mwc, 'write_channel_bank', side_effect=spy_wcb), \
         patch.object(cli, 'ProcessPoolExecutor', side_effect=spy_pool), \
         patch.object(cli, '_write_summary'):
        if mode == 'resume_tail':
            cli.main(['--config', str(cfg_path), '--output-dir', str(out), '--mcs', '5', '--num-tb', '2', '--workers', '1'])
            seen.clear()
            cli.main(['--config', str(cfg_path), '--output-dir', str(out), '--mcs', '5,6', '--num-tb', '2', '--workers', '4'])
        else:
            cli.main(['--config', str(cfg_path), '--output-dir', str(out), '--mcs', '5', '--num-tb', '2', '--snr-db=-10', '--workers', '4'])
print(json.dumps(seen))
"""
        clean_env = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("PUSCH_", "TF_NUM_", "OMP_", "OPENBLAS_", "MKL_"))
        }

        # Case A: explicit PUSCH_INTRA_THREADS=2 is respected during bank build and worker spawn.
        env_a = {**clean_env, "PUSCH_INTRA_THREADS": "2"}
        r_a = subprocess.run(
            [sys.executable, "-B", "-c", script, "env_cap"],
            env=env_a, capture_output=True, text=True, check=True,
        )
        got_a = json.loads(r_a.stdout.strip().splitlines()[-1])
        self.assertEqual(got_a["bank_threads"], 2)
        self.assertEqual(got_a["pool_env_intra"], "2")

        # Case B: clean env with --workers 4 --mcs 5 clamps initial budget to 1 worker.
        r_b = subprocess.run(
            [sys.executable, "-B", "-c", script, "single_mcs"],
            env=clean_env, capture_output=True, text=True, check=True,
        )
        got_b = json.loads(r_b.stdout.strip().splitlines()[-1])
        self.assertEqual(got_b["pool_workers"], 1)
        self.assertEqual(got_b["pool_env_intra"], str(default_intra_threads(1)))
        self.assertIsNone(got_b["pool_env_omp"])

        # Case C: clean env resuming with 1 pending row out of 2 re-budgets workers to 1.
        r_c = subprocess.run(
            [sys.executable, "-B", "-c", script, "resume_tail"],
            env=clean_env, capture_output=True, text=True, check=True,
        )
        got_c = json.loads(r_c.stdout.strip().splitlines()[-1])
        self.assertEqual(got_c["pool_workers"], 1)
        self.assertEqual(got_c["pool_env_intra"], str(default_intra_threads(1)))
        self.assertIsNone(got_c["pool_env_omp"])

    def test_load_fixed_grid_and_summarize_point_reject_bool_and_non_int(self):
        with TemporaryDirectory() as temp:
            for label, pt in (
                ("bool_mcs", {"mcs_index": True, "snr_db": -5.0}),
                ("float_mcs", {"mcs_index": 2.9, "snr_db": -5.0}),
                ("bool_snr", {"mcs_index": 2, "snr_db": False}),
                ("missing_snr", {"mcs_index": 2}),
            ):
                p = Path(temp) / f"{label}.json"
                p.write_text(json.dumps({"points": [pt]}), encoding="utf-8")
                with self.subTest(grid=label), self.assertRaises(ValueError):
                    run_mcs_waterfall._load_fixed_grid(p, required=(1, 2))

        for kwargs in (
            dict(snr_db=True, num_tb=4, tb_errors=1, tb_size_bits=100, slot_seconds=0.0005, ul_duty_cycle=1.0),
            dict(snr_db=0.0, num_tb=True, tb_errors=0, tb_size_bits=100, slot_seconds=0.0005, ul_duty_cycle=1.0),
            dict(snr_db=0.0, num_tb=4, tb_errors=False, tb_size_bits=100, slot_seconds=0.0005, ul_duty_cycle=1.0),
            dict(snr_db=0.0, num_tb=4, tb_errors=0, tb_size_bits=True, slot_seconds=0.0005, ul_duty_cycle=1.0),
            dict(snr_db=0.0, num_tb=4, tb_errors=0, tb_size_bits=100, slot_seconds=True, ul_duty_cycle=1.0),
            dict(snr_db=0.0, num_tb=4, tb_errors=0, tb_size_bits=100, slot_seconds=0.0005, ul_duty_cycle=True),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                summarize_point(**kwargs, stop_reason="max_tb")

        # NumPy scalar inputs remain accepted.
        ok = summarize_point(np.float64(0.0), np.int64(4), np.int64(1), np.int64(100), np.float64(0.0005), 1.0, "max_tb")
        self.assertEqual(ok["num_tb"], 4)


class StatisticsAndCliAuditFixesTests(unittest.TestCase):
    def _paired_run(self, *, backend="pytorch", device="cpu", block_length=1):
        return {
            "config": {"sweep": {"seed": 7, "snr_db": [-5.0]}, "channel": {"profile": "C", "estimator": "ls"}},
            "metadata": {"backend": backend, "sionna_version": "2.2.0", "device": device},
            "points": [{
                "snr_db": -5.0, "slot_seconds": 0.0005, "ul_duty_cycle": 1.0,
                "thp_wall_clock_mbps": 2.0, "bler": 0.1, "tb_errors": 1, "num_tb": 10,
                "throughput_ci95_block_length": block_length,
                "throughput_srs_clusters": [
                    {"srs_slot_index": 1, "num_slots": 5, "delivered_payload_bits": 5000},
                    {"srs_slot_index": 6, "num_slots": 5, "delivered_payload_bits": 5000},
                ],
            }],
        }

    def test_throughput_statistics_runtime_pairing_null_guards_and_block_length(self):
        cpu = self._paired_run(backend="pytorch", device="cpu")
        cuda = self._paired_run(backend="pytorch", device="cuda")
        tf = self._paired_run(backend="tensorflow", device="cpu")
        for label, other in (("device", cuda), ("backend", tf)):
            with self.subTest(mismatch=label), self.assertRaisesRegex(ValueError, "Cannot pair.*runtime"):
                paired_throughput_differences({"a": cpu, "b": other}, "thp_wall_clock_mbps")

        pt = cpu["points"][0]
        for label, bad_run in (
            ("config_none", {"config": None, "points": [pt]}),
            ("sweep_none", {"config": {"sweep": None}, "points": [pt]}),
            ("run_list", []),
        ):
            with self.subTest(index=label), self.assertRaises(ValueError):
                index_snr_points(bad_run, "test")

        for label, bad_run in (
            ("metadata_none", {"config": {}, "metadata": None, "points": [pt]}),
            ("channel_none", {"config": {"channel": None}, "points": [pt]}),
            ("pusch_none", {"config": {"pusch": None}, "points": [pt]}),
            ("bad_adaptation", {"config": {"adaptation": []}, "points": [pt]}),
            ("bad_olla", {"config": {"adaptation": {"olla": 42}}, "points": [pt]}),
            ("bad_runtime_type", {"config": {}, "metadata": {"device": ["cpu"]}, "points": [pt]}),
        ):
            with self.subTest(pair=label), self.assertRaises(ValueError):
                paired_throughput_differences({"a": bad_run, "b": deepcopy(bad_run)}, "thp_wall_clock_mbps")

        # block_length=None defaults cleanly to 1; oversized block_length is clamped to len(clusters).
        none_bl = self._paired_run(block_length=None)
        huge_bl = self._paired_run(block_length=99)
        row_none, = paired_throughput_differences({"a": none_bl, "b": self._paired_run(block_length=1)}, "thp_wall_clock_mbps")
        self.assertEqual(row_none["block_length"], 1)
        row_clamped, = paired_throughput_differences({"a": huge_bl, "b": self._paired_run(block_length=1)}, "thp_wall_clock_mbps")
        self.assertEqual(row_clamped["block_length"], 2)

        for bad_bl in (0, -1, True, "2"):
            with self.subTest(bad_bl=bad_bl), self.assertRaisesRegex(ValueError, "block_length"):
                paired_throughput_differences(
                    {"a": self._paired_run(block_length=bad_bl), "b": self._paired_run(block_length=1)},
                    "thp_wall_clock_mbps",
                )

        # Unhashable runtime metadata in seed_aggregation raises ValueError (not TypeError).
        unhash_run = self._paired_run()
        unhash_run["metadata"]["device"] = ["cpu"]
        with self.assertRaisesRegex(ValueError, "metadata.device"):
            aggregate_seed_runs({7: {"single": unhash_run}})

    def test_multi_seed_clis_validate_before_writing_and_cancel_futures_on_error(self):
        fake_pt = {
            "snr_db": -10.0, "bler": 0.1, "num_tb": 10, "tb_errors": 1,
            "thp_wall_clock_mbps": 2.0, "slot_seconds": 0.0005, "ul_duty_cycle": 1.0,
        }

        # 1. run_ice_rce: merge failure on seed 22 must not leave seed_11 on disk.
        with TemporaryDirectory() as temp:
            out = Path(temp) / "ice_fail"

            def fake_ice_task(cfg, group, *, compile_phy=False):
                runs = {}
                for key, *_ in run_ice_rce.VARIANTS:
                    meta = {"backend": "pytorch", "sionna_version": "2.2.0", "torch_version": "2.15.0", "device": "cpu"}
                    if cfg.sweep.seed == 22 and group[0] == 0.0 and key == "srs_rce_dmrs_rce":
                        meta["channel_fingerprints_sha256"] = {"measurement": "mismatch"}
                    runs[key] = {
                        "config": cfg.to_dict(), "metadata": meta,
                        "points": [{**fake_pt, "snr_db": s} for s in group],
                    }
                return group, runs

            with (
                patch.object(run_ice_rce, "_run_paired_shard", side_effect=fake_ice_task),
                patch.object(run_ice_rce, "ProcessPoolExecutor", side_effect=lambda max_workers: ThreadPoolExecutor(max_workers)),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                rc = run_ice_rce.main([
                    "--config", str(run_ice_rce.DEFAULT_CONFIG),
                    "--snr=-10,0", "--seeds", "11,22", "--workers", "4", "--output-dir", str(out),
                ])
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())

        # 2. run_uplink: aggregation failure must not leave seed_11 on disk.
        with TemporaryDirectory() as temp:
            out = Path(temp) / "uplink_fail"

            def fake_single(cfg, *, compile_phy=False):
                return {
                    "config": cfg.to_dict(),
                    "metadata": {"backend": "pytorch", "device": "cpu" if cfg.sweep.seed == 11 else "cuda"},
                    "points": [{**fake_pt, "snr_db": s, "thp_scheduled_mbps": 2.0, "thp_peak_mbps": 4.0}
                               for s in cfg.sweep.snr_db],
                }

            with (
                patch.object(run_uplink, "_single_shard", side_effect=fake_single),
                patch.object(run_uplink, "ProcessPoolExecutor", side_effect=lambda max_workers: ThreadPoolExecutor(max_workers)),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                rc = run_uplink.main([
                    "--single", "--config", str(Path(__file__).resolve().parents[1] / "configs" / "awgn_siso.json"),
                    "--snr=-10,0", "--seeds", "11,22", "--workers", "2", "--output-dir", str(out),
                ])
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())

        # 3. Verify cancel_futures=True is called on early worker failure in run_uplink and run_ice_rce.
        cfg = load_config(run_uplink.DEFAULT_CONFIG)
        cfg = replace(cfg, sweep=replace(cfg.sweep, snr_db=(-10.0, 0.0)))

        for label, invoke in (
            ("uplink_cmp", lambda: run_uplink._parallel_comparison(cfg, 2)),
            ("uplink_multi_single", lambda: run_uplink._parallel_multi_seed(cfg, (11, 22), 2, single=True)),
            ("uplink_multi_cmp", lambda: run_uplink._parallel_multi_seed(cfg, (11, 22), 2, single=False)),
        ):
            record = []
            with (
                self.subTest(pool=label),
                patch.object(run_uplink, "_comparison_shard", side_effect=RuntimeError("boom")),
                patch.object(run_uplink, "_single_shard", side_effect=RuntimeError("boom")),
                patch.object(run_uplink, "ProcessPoolExecutor",
                             side_effect=lambda max_workers: _CancelTrackingPool(max_workers=max_workers, record=record)),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                invoke()
            self.assertIn((True, True), record)

        ice_record = []
        with TemporaryDirectory() as temp:
            with (
                patch.object(run_ice_rce, "_run_paired_shard", side_effect=RuntimeError("ice_boom")),
                patch.object(run_ice_rce, "ProcessPoolExecutor",
                             side_effect=lambda max_workers: _CancelTrackingPool(max_workers=max_workers, record=ice_record)),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                rc = run_ice_rce.main([
                    "--config", str(run_ice_rce.DEFAULT_CONFIG),
                    "--snr=-10,0", "--workers", "2", "--output-dir", str(Path(temp) / "ice_cancel"),
                ])
        self.assertEqual(rc, 2)
        self.assertIn((True, True), ice_record)


class RunParallelAuditFixesTests(unittest.TestCase):
    def test_run_parallel_respects_env_threads_handles_syntax_errors_and_empty_suite(self):
        # 1. Explicit PUSCH_INTRA_THREADS / PUSCH_INTER_THREADS must not be overwritten.
        script = """
import json, os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pusch_baseline.tests import run_parallel
with patch.object(run_parallel, 'ProcessPoolExecutor', side_effect=lambda max_workers: ThreadPoolExecutor(1)), \
     patch.object(run_parallel, '_run_module', return_value=('m', 1, True, 0.01, '')):
    rc = run_parallel.main(['--workers', '2'])
print(json.dumps({
    'rc': rc,
    'intra': os.environ.get('PUSCH_INTRA_THREADS'),
    'inter': os.environ.get('PUSCH_INTER_THREADS'),
}))
"""
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PUSCH_", "TF_NUM_"))}
        env["PUSCH_INTRA_THREADS"] = "1"
        env["PUSCH_INTER_THREADS"] = "2"
        proc = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True, check=True)
        got = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(got, {"rc": 0, "intra": "1", "inter": "2"})

        # 2. Module SyntaxError is caught and returned as a failure record instead of aborting the runner.
        with TemporaryDirectory() as temp:
            pkg = Path(temp) / "broken_pkg_audit"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "test_syn.py").write_text("def broken(:\n", encoding="utf-8")
            sys.path.insert(0, temp)
            try:
                mod, count, ok, _elapsed, output = run_parallel._run_module("broken_pkg_audit.test_syn", 1)
            finally:
                sys.path.remove(temp)
        self.assertEqual((mod, count, ok), ("broken_pkg_audit.test_syn", 0, False))
        self.assertIn("SyntaxError", output)

        # 3. Empty discovered module list returns exit code 1 cleanly without crashing.
        err = StringIO()
        with (
            patch.object(Path, "glob", return_value=[]),
            redirect_stderr(err),
        ):
            rc = run_parallel.main(["--workers", "2"])
        self.assertEqual(rc, 1)
        self.assertIn("No test modules", err.getvalue())


if __name__ == "__main__":
    unittest.main()
