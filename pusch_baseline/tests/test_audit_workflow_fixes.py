"""Regression tests for workflow, waterfall, statistics, CLI, and test-runner audit fixes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import csv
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
        repo_root = Path(__file__).resolve().parents[2]
        clean_env = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("PUSCH_", "TF_NUM_", "OMP_", "OPENBLAS_", "MKL_"))
        }

        # Case A: explicit PUSCH_INTRA_THREADS=2 is respected during bank build and worker spawn.
        env_a = {**clean_env, "PUSCH_INTRA_THREADS": "2"}
        r_a = subprocess.run(
            [sys.executable, "-B", "-c", script, "env_cap"],
            cwd=repo_root, env=env_a, capture_output=True, text=True, check=True,
        )
        got_a = json.loads(r_a.stdout.strip().splitlines()[-1])
        self.assertEqual(got_a["bank_threads"], 2)
        self.assertEqual(got_a["pool_env_intra"], "2")

        # Case B: clean env with --workers 4 --mcs 5 clamps initial budget to 1 worker.
        r_b = subprocess.run(
            [sys.executable, "-B", "-c", script, "single_mcs"],
            cwd=repo_root, env=clean_env, capture_output=True, text=True, check=True,
        )
        got_b = json.loads(r_b.stdout.strip().splitlines()[-1])
        self.assertEqual(got_b["pool_workers"], 1)
        self.assertEqual(got_b["pool_env_intra"], str(default_intra_threads(1)))
        self.assertIsNone(got_b["pool_env_omp"])

        # Case C: clean env resuming with 1 pending row out of 2 re-budgets workers to 1.
        r_c = subprocess.run(
            [sys.executable, "-B", "-c", script, "resume_tail"],
            cwd=repo_root, env=clean_env, capture_output=True, text=True, check=True,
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

    def test_serial_multi_seed_validates_all_seeds_before_writing(self):
        def simulate(cfg, **kwargs):
            return {
                "config": cfg.to_dict(),
                "metadata": {"device": "cpu" if cfg.sweep.seed == 11 else "cuda"},
                "points": [summarize_point(0, 2, 1, 256, 0.0005, 1, "max_tb")],
            }

        with TemporaryDirectory() as temp, patch.object(run_uplink, "simulate", side_effect=simulate):
            out = Path(temp) / "serial"
            with redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()):
                rc = run_uplink.main([
                    "--single", "--config", str(run_uplink.PACKAGE_DIR / "configs" / "awgn_siso.json"),
                    "--snr=0", "--num-tb", "2", "--seeds", "11,22", "--workers", "1", "--output-dir", str(out),
                ])
            self.assertEqual(rc, 2)
            self.assertIn("device", err.getvalue())
            self.assertFalse(out.exists())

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
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=Path(__file__).resolve().parents[2], env=env, capture_output=True, text=True, check=True,
        )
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


class SecurityAndIntegrityAuditFixesTests(unittest.TestCase):
    def test_strict_json_rejects_out_of_range_numbers_without_rounding_integers(self):
        from pusch_baseline.__main__ import main
        from pusch_baseline.config import SweepSettings, checked_noise_variance, loads_strict_json

        exact = 2**64 + 1
        self.assertEqual(loads_strict_json(str(exact)), exact)
        loads_strict_json("[" * 128 + "0" + "]" * 128)
        with self.assertRaisesRegex(ValueError, "nesting"):
            loads_strict_json("[" * 129 + "0" + "]" * 129)
        for token in ("1e400", "-1e400", str(10**400)):
            with self.subTest(token=token), self.assertRaises(ValueError):
                loads_strict_json('{"data": [' + token + ']}')
        with self.assertRaises(ValueError):
            SweepSettings(snr_db=(10**400,)).validate()
        with self.assertRaises(ValueError):
            checked_noise_variance(10**400, "single")
        with TemporaryDirectory() as temp, redirect_stderr(StringIO()) as err:
            config = Path(temp) / "config.json"
            config.write_text(json.dumps({"sweep": {"snr_db": [10**400]}}), encoding="utf-8")
            self.assertEqual(main(["--config", str(config), "--check"]), 2)
            self.assertIn("finite", err.getvalue())

    def test_csv_escapes_formula_like_labels_but_preserves_numeric_measurements(self):
        from pusch_baseline.outputs import write_csv

        labels = ["=1+2", "  +label", "-name", "@variant", "＝label", "\ttext", '\n"label",x']
        rows = [{"@header": label, "snr_db": -3.25, "diff": -2, "normal": "ICE"} for label in labels]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            write_csv(path, rows)
            with path.open(encoding="utf-8", newline="") as stream:
                header, *values = csv.reader(stream)
            self.assertEqual(header, ["'@header", "snr_db", "diff", "normal"])
            self.assertEqual(values, [["'" + label, "-3.25", "-2", "ICE"] for label in labels])
            self.assertEqual([row["@header"] for row in rows], labels)

    def test_atomic_open_keeps_another_writers_file_on_name_collision(self):
        from pusch_baseline.outputs import atomic_open

        with TemporaryDirectory() as temp, patch("pusch_baseline.outputs.secrets.token_hex", return_value="fixed"):
            target = Path(temp) / "summary.json"
            staged = target.with_name(f".{target.name}.{os.getpid()}.fixed.tmp")
            staged.write_bytes(b"owned by another writer")
            with self.assertRaises(FileExistsError), atomic_open(target):
                self.fail("exclusive create should fail")
            self.assertEqual(staged.read_bytes(), b"owned by another writer")
            self.assertFalse(target.exists())

    def test_channel_bank_never_removes_or_replaces_files_created_by_other_writers(self):
        cfg = _tiny_waterfall_cfg()
        for abort in (True, False):
            with self.subTest(abort=abort), TemporaryDirectory() as temp:
                directory = Path(temp)
                other = directory / "slots.npy"

                def concurrent_write(done, total):
                    if done == total:
                        other.write_bytes(b"other writer")
                        if abort:
                            raise RuntimeError("interrupted")

                with self.assertRaises(RuntimeError if abort else FileExistsError):
                    write_channel_bank(cfg, [-10.0], 1, directory, on_progress=concurrent_write)
                self.assertEqual(other.read_bytes(), b"other writer")
                self.assertEqual(list(directory.iterdir()), [other])

    def test_strict_json_and_bool_confusion_rejected_across_waterfall_and_aggregation(self):
        from math import copysign

        from pusch_baseline.__main__ import _parse_snr
        from pusch_baseline.mcs_waterfall import _digest, validated_checkpoints
        from pusch_baseline.seed_aggregation import load_runs

        # _digest rejects NaN/Inf.
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(digest_bad=bad), self.assertRaises(ValueError):
                _digest([bad])

        # validated_checkpoints rejects zero/negative/bool count without ZeroDivisionError.
        for bad_count in (0, -1, True, False):
            with self.subTest(bad_count=bad_count), self.assertRaises(ValueError):
                validated_checkpoints([], "src", 0, {-5.0}, bad_count)

        # -0.0 normalization in _parse_snr and _load_fixed_grid.
        parsed_zero, = _parse_snr("-0.0")
        self.assertEqual(copysign(1.0, parsed_zero), 1.0)

        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            # Strict JSON loading in seed_aggregation and run_mcs_waterfall._load_fixed_grid.
            for const in ("NaN", "Infinity", "-Infinity"):
                bad_summary = temp_path / f"bad_seed_{const}.json"
                bad_summary.write_text(
                    '{"config": {"sweep": {"seed": 1}}, "points": [{"snr_db": ' + const + '}]}',
                    encoding="utf-8",
                )
                with self.subTest(seed_const=const), self.assertRaises(ValueError):
                    load_runs(bad_summary)

                bad_grid = temp_path / f"bad_grid_{const}.json"
                bad_grid.write_text(
                    '{"points": [{"mcs_index": 0, "snr_db": ' + const + '}]}',
                    encoding="utf-8",
                )
                with self.subTest(grid_const=const), self.assertRaises(ValueError):
                    run_mcs_waterfall._load_fixed_grid(bad_grid, required=(0,))

            neg_zero_grid = temp_path / "neg_zero_grid.json"
            neg_zero_grid.write_text('{"points": [{"mcs_index": 0, "snr_db": -0.0}]}', encoding="utf-8")
            grid = run_mcs_waterfall._load_fixed_grid(neg_zero_grid, required=(0,))
            self.assertEqual(copysign(1.0, grid[0][0]), 1.0)

            # _write_checkpoint stages uniquely, rejects NaN, and cleans up temp files on failure.
            ckpt = temp_path / "05.json"
            ckpt.write_text('{"keep": 1}', encoding="utf-8")
            with self.assertRaises(ValueError):
                run_mcs_waterfall._write_checkpoint(ckpt, {"bad": float("nan")})
            self.assertEqual(ckpt.read_text(encoding="utf-8"), '{"keep": 1}')
            with patch("run_mcs_waterfall.os.replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    run_mcs_waterfall._write_checkpoint(ckpt, {"ok": 2})
            self.assertEqual(ckpt.read_text(encoding="utf-8"), '{"keep": 1}')
            self.assertEqual(list(temp_path.glob("*.tmp")), [])

            # _write_summary guards empty rows and invalid bank metadata before touching disk.
            sum_dir = temp_path / "empty_summary"
            sum_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "At least one measured"):
                run_mcs_waterfall._write_summary(sum_dir, {"num_tb_per_point": 1, "config": {}}, {}, [])
            self.assertEqual(list(sum_dir.iterdir()), [])

            # CLI rejects NaN or bool-as-int in existing settings.json and channel_bank.json.
            cfg_dict = json.loads(run_mcs_waterfall.DEFAULT_CONFIG.read_text(encoding="utf-8"))
            cfg_dict["carrier"]["n_size_grid"] = 4
            cfg_dict["channel"].update(kind="tdl", num_rx_ant=2, estimator="perfect")
            cfg_dict["pusch"]["mcs_index"] = 5
            cfg_dict["adaptation"]["mcs_indices"] = [5]
            cfg_path = temp_path / "tiny.json"
            cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")

            out_dir = temp_path / "bool_check"
            argv = [
                "--config", str(cfg_path), "--output-dir", str(out_dir),
                "--mcs", "5", "--num-tb", "1", "--batch-size", "1", "--snr-db=-0.0", "--workers", "1",
            ]
            with (
                patch("pusch_baseline.simulation.configure_worker_env"),
                patch("pusch_baseline.simulation.configure_runtime", return_value={"backend": "pytorch", "device": "cpu"}),
                patch.object(run_mcs_waterfall, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
                patch.object(run_mcs_waterfall, "_write_summary"),
                redirect_stdout(StringIO()),
            ):
                run_mcs_waterfall.main(argv)
                # Verify -0.0 normalized to 0.0 in settings and checkpoint filename.
                self.assertTrue((out_dir / "mcs_checkpoints" / "05" / "0.0.json").is_file())
                manifest_text = (out_dir / "settings.json").read_text(encoding="utf-8")
                manifest_obj = json.loads(manifest_text)
                self.assertEqual(copysign(1.0, manifest_obj["snr_grid_db"][0]), 1.0)

                # Bool num_tb_per_point: True must NOT match --num-tb 1.
                (out_dir / "settings.json").write_text(
                    json.dumps({**manifest_obj, "num_tb_per_point": True}), encoding="utf-8",
                )
                err = StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    run_mcs_waterfall.main(argv)
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("different parameters", err.getvalue())

                # NaN in settings.json must fail cleanly with exit 2.
                (out_dir / "settings.json").write_text(
                    manifest_text.replace('"num_tb_per_point": 1', '"num_tb_per_point": NaN'),
                    encoding="utf-8",
                )
                err = StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    run_mcs_waterfall.main(argv)
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("invalid existing waterfall manifest", err.getvalue())

                # Restore settings; corrupt channel_bank.json with bool num_tb: True and with NaN.
                (out_dir / "settings.json").write_text(manifest_text, encoding="utf-8")
                bank_obj = json.loads((out_dir / "channel_bank.json").read_text(encoding="utf-8"))
                (out_dir / "channel_bank.json").write_text(
                    json.dumps({**bank_obj, "num_tb": True}), encoding="utf-8",
                )
                err = StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    run_mcs_waterfall.main(argv)
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("invalid existing waterfall channel bank", err.getvalue())

                (out_dir / "channel_bank.json").write_text(
                    json.dumps(bank_obj).replace('"num_tb": 1', '"num_tb": NaN'), encoding="utf-8",
                )
                err = StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    run_mcs_waterfall.main(argv)
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("invalid existing waterfall channel bank", err.getvalue())

    def test_channel_bank_and_weights_reject_bool_snrs_corrupt_arrays_and_bad_points(self):
        from pusch_baseline.paired_inputs import write_paired_noise_memmap

        cfg = _tiny_waterfall_cfg()
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            # Bool SNRs rejected in _variance_by_snr and write_channel_bank.
            for bad_snrs in ([True], [False], [np.bool_(True)]):
                with self.subTest(bad_snrs=bad_snrs):
                    with self.assertRaises(ValueError):
                        _variance_by_snr(bad_snrs, np.complex64)
                    with self.assertRaises(ValueError):
                        write_channel_bank(cfg, bad_snrs, 2, temp_path / "bool_bank", defer_weights=True)

            # Eager bank: weights[True] rejected; bad weights.npy shape rejected; bool metadata rejected.
            eager_dir = temp_path / "eager"
            eager_bank = write_channel_bank(cfg, [-10.0, 0.0], 2, eager_dir, defer_weights=False)
            with WaterfallWeights(cfg, eager_dir, eager_bank) as w:
                with self.assertRaises(TypeError):
                    _ = w[True]
            for label, mutated in (
                ("bool_srs_seq", {**eager_bank, "srs_sequence_id": False}),
                ("bool_tpmi", {**eager_bank, "tpmi_candidates": [False, True]}),
            ):
                with self.subTest(meta=label), self.assertRaises(ValueError):
                    WaterfallWeights(cfg, eager_dir, mutated)

            # simulate_mcs_curve rejects bool snr_points and absent snr_points with ValueError (not KeyError).
            with self.assertRaises(ValueError):
                simulate_mcs_curve(cfg, eager_dir, 5, 2, snr_points=[True])
            with self.assertRaisesRegex(ValueError, "not present in the channel bank"):
                simulate_mcs_curve(cfg, eager_dir, 5, 2, snr_points=[99.0])

            # Corrupt weights.npy shape rejected.
            bad_w_dir = temp_path / "bad_weights"
            bad_w_bank = write_channel_bank(cfg, [-10.0], 2, bad_w_dir, defer_weights=False)
            np.save(bad_w_dir / "weights.npy", np.zeros((1, 1, 1), dtype=np.complex64))
            with self.assertRaisesRegex(ValueError, "weights.npy"):
                WaterfallWeights(cfg, bad_w_dir, bad_w_bank)

            # Corrupt deferred bank files (epoch_stops, srs, cached weights_0, channel, slots, abs_slots, bank.json NaN).
            def_dir = temp_path / "deferred"
            def_bank = write_channel_bank(cfg, [-10.0], 2, def_dir, defer_weights=True)
            np.save(def_dir / "weights_0.npy", np.zeros((1, 1), dtype=np.complex64))
            with WaterfallWeights(cfg, def_dir, def_bank) as w:
                with self.assertRaisesRegex(ValueError, "Cached waterfall weights"):
                    _ = w[0]
            (def_dir / "weights_0.npy").unlink()

            orig_stops = np.load(def_dir / "epoch_stops.npy")
            np.save(def_dir / "epoch_stops.npy", np.array([], dtype=np.intp))
            with self.assertRaisesRegex(ValueError, "epoch_stops.npy"):
                WaterfallWeights(cfg, def_dir, def_bank)
            np.save(def_dir / "epoch_stops.npy", np.array([1], dtype=np.intp))
            with self.assertRaisesRegex(ValueError, "epoch_stops.npy"):
                WaterfallWeights(cfg, def_dir, def_bank)
            np.save(def_dir / "epoch_stops.npy", np.array([-1, 2], dtype=np.intp))
            with self.assertRaisesRegex(ValueError, "epoch_stops.npy"):
                WaterfallWeights(cfg, def_dir, def_bank)
            np.save(def_dir / "epoch_stops.npy", np.array([2, 1, 2], dtype=np.uint64))
            with self.assertRaisesRegex(ValueError, "epoch_stops.npy"):
                WaterfallWeights(cfg, def_dir, def_bank)
            np.save(def_dir / "epoch_stops.npy", orig_stops)

            # Back-to-back S slots (e.g. tdd_pattern="SSU", srs_period_slots=1) produce valid non-decreasing epoch_stops.
            ssu_cfg = replace(cfg, adaptation=replace(cfg.adaptation, tdd_pattern="SSU", srs_period_slots=1))
            ssu_eager = temp_path / "ssu_eager"
            ssu_def = temp_path / "ssu_def"
            write_channel_bank(ssu_cfg, [-10.0], 3, ssu_eager, defer_weights=False)
            ssu_bank = write_channel_bank(ssu_cfg, [-10.0], 3, ssu_def, defer_weights=True)
            self.assertEqual(np.load(ssu_def / "epoch_stops.npy").tolist(), [0, 1, 1, 2, 2, 3])
            with WaterfallWeights(ssu_cfg, ssu_def, ssu_bank) as ssu_w:
                np.testing.assert_array_equal(ssu_w[0], np.load(ssu_eager / "weights.npy")[0])

            orig_srs = np.load(def_dir / "srs.npy")
            np.save(def_dir / "srs.npy", np.zeros((1, 1), dtype=np.complex64))
            with self.assertRaisesRegex(ValueError, "srs.npy"):
                WaterfallWeights(cfg, def_dir, def_bank)
            np.save(def_dir / "srs.npy", orig_srs)

            orig_slots = np.load(def_dir / "slots.npy")
            for bad_slots in (
                np.array([], dtype=np.int32),
                np.array([-1, 0], dtype=np.int32),
                np.array([0, 10 * cfg.carrier.subcarrier_spacing_khz // 15], dtype=np.int32),
            ):
                np.save(def_dir / "slots.npy", bad_slots)
                with self.subTest(bad_slots=bad_slots.tolist()), self.assertRaisesRegex(ValueError, "slots.npy"):
                    simulate_mcs_curve(cfg, def_dir, 5, 2, snr_points=[-10.0])
            np.save(def_dir / "slots.npy", orig_slots)

            orig_abs = np.load(def_dir / "abs_slots.npy")
            np.save(def_dir / "abs_slots.npy", np.array([-1, 0], dtype=np.int64))
            with self.assertRaisesRegex(ValueError, "abs_slots.npy"):
                simulate_mcs_curve(cfg, def_dir, 5, 2, snr_points=[-10.0])
            np.save(def_dir / "abs_slots.npy", orig_abs)

            orig_ch = np.load(def_dir / "channel.npy")
            np.save(def_dir / "channel.npy", np.zeros((1, 1, 1, 1, 1), dtype=np.complex64))
            with self.assertRaisesRegex(ValueError, "channel.npy"):
                simulate_mcs_curve(cfg, def_dir, 5, 2, snr_points=[-10.0])
            np.save(def_dir / "channel.npy", orig_ch)

            # bank.json with NaN is rejected by strict JSON loading.
            (def_dir / "bank.json").write_text(
                (def_dir / "bank.json").read_text(encoding="utf-8").replace('"num_tb": 2', '"num_tb": NaN'),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                simulate_mcs_curve(cfg, def_dir, 5, 2, snr_points=[-10.0])

            # write_paired_noise_memmap preserves an existing file and leaves no temp files on failure.
            noise_target = temp_path / "existing_noise.npy"
            noise_target.write_bytes(b"sentinel")
            with patch("pusch_baseline.paired_inputs.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    write_paired_noise_memmap(7, [0, 1], (1, 1, 2, 4), np.complex64, noise_target)
            self.assertEqual(noise_target.read_bytes(), b"sentinel")
            self.assertEqual(list(temp_path.glob("*.tmp")), [])

    def test_outputs_csv_plotting_and_comparison_edge_cases(self):
        from pusch_baseline.comparison_outputs import _comparison_figure, write_comparison
        from pusch_baseline.outputs import _render_plots, write_csv

        with TemporaryDirectory() as temp:
            csv_path = Path(temp) / "out.csv"
            for label, rows in (
                ("scalar_nan", [{"a": float("nan")}]),
                ("scalar_inf", [{"a": float("inf")}]),
                ("numpy_nan", [{"a": np.float64("nan")}]),
                ("tuple_nan", [{"a": (float("nan"),)}]),
                ("second_row_nan", [{"a": 1.0}, {"a": float("nan")}]),
            ):
                with self.subTest(csv=label), self.assertRaises(ValueError):
                    write_csv(csv_path, rows)
                self.assertFalse(csv_path.exists())
                self.assertEqual(list(Path(temp).glob("*.tmp")), [])

        # Heterogeneous points (points[0] missing optional fields, points[1] has them or vice versa) must not crash.
        hetero_points = [
            {"snr_db": -5.0, "bler": 0.2, "tb_errors": 2, "num_tb": 10,
             "thp_scheduled_mbps": 2.0, "thp_peak_mbps": 4.0, "thp_wall_clock_mbps": 1.0, "ul_duty_cycle": 1.0},
            {"snr_db": 0.0, "bler": 0.0, "tb_errors": 0, "num_tb": 10,
             "thp_scheduled_mbps": 4.0, "thp_peak_mbps": 4.0, "ul_duty_cycle": 1.0,
             "throughput_ci95_mbps": [3.5, 4.0],
             "throughput_srs_clusters": [{"srs_slot_index": 0, "num_slots": 5, "delivered_payload_bits": 1000}]},
        ]
        plots = _render_plots(hetero_points, "both")
        self.assertEqual(plots["THP_vs_SNR.png"][:8], b"\x89PNG\r\n\x1a\n")

        # comparison_outputs handles metadata=None and rejects non-Mapping runs.
        runs = {
            name: {
                "config": {"pusch": {"rank": 1}},
                "metadata": None,
                "points": [{"snr_db": 0.0, "bler": 0.1, "thp_wall_clock_mbps": 2.0}],
            }
            for name in ("full", "partial_noncoherent", "noncoherent")
        }
        fig = _comparison_figure(runs, "thp", "thp_wall_clock_mbps")
        self.assertNotIn("equal transmit power", fig.axes[0].get_title())
        with TemporaryDirectory() as temp, self.assertRaises(ValueError):
            write_comparison(Path(temp) / "bad", ["not", "a", "mapping"])

    def test_atomic_outputs_keep_umask_permissions_and_clean_up(self):
        from pusch_baseline.comparison_outputs import write_comparison
        from pusch_baseline.mcs_waterfall_plot import write_mcs_waterfall_figure
        from pusch_baseline.outputs import atomic_open, write_csv, write_results
        from pusch_baseline.paired_inputs import write_paired_noise_memmap
        from pusch_baseline.seed_aggregation import write_seed_aggregate

        cfg = _tiny_waterfall_cfg()
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            target = temp_path / "summary.json"
            target.write_text("old", encoding="utf-8")
            with self.assertRaises(RuntimeError), atomic_open(target, "w", encoding="utf-8") as stream:
                stream.write("partial")
                raise RuntimeError("interrupted")
            self.assertEqual(target.read_text(encoding="utf-8"), "old")
            self.assertEqual(list(temp_path.glob("*.tmp")), [])
            with self.assertRaises(ValueError):
                atomic_open(target, "a").__enter__()

            bank_dir = temp_path / "bank"
            bank_meta = write_channel_bank(cfg, [-10.0], 2, bank_dir, defer_weights=True)
            with WaterfallWeights(cfg, bank_dir, bank_meta) as weights:
                _ = weights[0]
            wf_rows = [{"mcs_index": 0, "snr_db": -10.0, "num_tb": 10, "tb_errors": 2}]
            pt = {
                "snr_db": 0.0, "num_tb": 10, "tb_errors": 1, "bler": 0.1,
                "slot_seconds": 0.0005, "ul_duty_cycle": 1.0,
                "thp_scheduled_mbps": 2.0, "thp_peak_mbps": 2.2, "thp_wall_clock_mbps": 1.5,
            }
            single_dir = write_results(temp_path / "single", {"sweep": {"seed": 7, "snr_db": [0.0]}}, {"backend": "pytorch"}, [pt])
            cmp_runs = {
                name: {"config": {"sweep": {"seed": 7, "snr_db": [0.0]}}, "metadata": {"backend": "pytorch"}, "points": [pt]}
                for name in ("full", "partial_noncoherent", "noncoherent")
            }
            cmp_dir = write_comparison(temp_path / "cmp", cmp_runs)
            ice_runs = {
                key: {"config": {"sweep": {"seed": 7, "snr_db": [0.0]}}, "metadata": {"backend": "pytorch"}, "points": [pt]}
                for key, *_ in run_ice_rce.VARIANTS
            }
            ice_dir = run_ice_rce.write_ice_rce_comparison(temp_path / "ice", ice_runs)
            agg_dir = write_seed_aggregate(temp_path / "agg", {7: cmp_runs})

            outputs = {
                "csv": temp_path / "results.csv",
                "checkpoint": temp_path / "05.json",
                "noise": temp_path / "standalone_noise.npy",
                "bank_noise": bank_dir / "noise.npy",
                "bank_weight": bank_dir / "weights_0.npy",
                "wf_png": temp_path / "wf.png",
                "wf_pdf": temp_path / "wf.pdf",
                "single_summary": single_dir / "summary.json",
                "cmp_summary": cmp_dir / "summary.json",
                "ice_summary": ice_dir / "summary.json",
                "agg_summary": agg_dir / "summary.json",
                "reference": temp_path / "reference.txt",
            }
            write_csv(outputs["csv"], [{"a": 1}])
            run_mcs_waterfall._write_checkpoint(outputs["checkpoint"], {"a": 1})
            write_paired_noise_memmap(7, [0, 1], (1, 1, 2, 4), np.complex64, outputs["noise"])
            write_mcs_waterfall_figure(wf_rows, outputs["wf_png"])
            write_mcs_waterfall_figure(wf_rows, outputs["wf_pdf"])
            outputs["reference"].write_text("plain", encoding="utf-8")
            if os.name == "posix":
                # mkstemp would create 0600 files; published results must follow the umask like open().
                expected = outputs["reference"].stat().st_mode & 0o777
                for name, path in outputs.items():
                    if name == "reference":
                        continue
                    with self.subTest(output=name):
                        self.assertEqual(path.stat().st_mode & 0o777, expected)
            self.assertEqual(list(temp_path.rglob("*.tmp")), [])

    def test_statistics_plotting_config_simulation_and_cli_validation_loopholes(self):
        from pusch_baseline.config import OllaSettings, checked_noise_variance
        from pusch_baseline.mcs_waterfall_plot import _group_rows
        from pusch_baseline.simulation import simulate_receiver_comparison
        from pusch_baseline.throughput_statistics import _mbps_per_bit, _ratio_ci95, add_throughput_statistics

        # 1. throughput_statistics: bool/int pairing bypass, empty-clusters coherence/slot_seconds, float truncation.
        base_run = {
            "config": {"sweep": {"seed": 7, "snr_db": [-5.0]}, "channel": {"normalize": True}},
            "metadata": {"backend": "pytorch", "device": "cpu"},
            "points": [{
                "snr_db": -5.0, "slot_seconds": 0.0005, "ul_duty_cycle": 1.0, "thp_wall_clock_mbps": 2.0,
                "throughput_srs_clusters": [
                    {"srs_slot_index": 1, "num_slots": 5, "delivered_payload_bits": 5000},
                    {"srs_slot_index": 6, "num_slots": 5, "delivered_payload_bits": 5000},
                ],
            }],
        }
        int_norm = deepcopy(base_run)
        int_norm["config"]["channel"]["normalize"] = 1
        with self.assertRaisesRegex(ValueError, "Cannot pair.*channel"):
            paired_throughput_differences({"a": base_run, "b": int_norm}, "thp_wall_clock_mbps")

        for bad_coh in (-1.0, float("nan"), True):
            with self.subTest(empty_coherence=bad_coh), self.assertRaises(ValueError):
                add_throughput_statistics({"slot_seconds": 0.0005, "thp_wall_clock_mbps": 0.0}, [], coherence_s=bad_coh)
        for bad_pt, field in (
            ({"slot_seconds": 0.0}, "thp_wall_clock_mbps"),
            ({"slot_seconds": -0.001}, "thp_wall_clock_mbps"),
            ({"slot_seconds": float("nan")}, "thp_wall_clock_mbps"),
            ({"slot_seconds": True}, "thp_wall_clock_mbps"),
            ({"slot_seconds": 0.0005, "ul_duty_cycle": 1.5}, "thp_duty_cycle_mbps"),
            ({"slot_seconds": 0.0005, "ul_duty_cycle": True}, "thp_duty_cycle_mbps"),
        ):
            with self.subTest(bad_pt=bad_pt), self.assertRaises(ValueError):
                _mbps_per_bit(bad_pt, field)
        for bad_bits, bad_slots in (
            ([1.5, 2.5], [5, 5]),
            ([100, 200], [5.5, 5.5]),
            ([True, False], [5, 5]),
            (["100", "200"], [5, 5]),
        ):
            with self.subTest(bad_ratio=(bad_bits, bad_slots)), self.assertRaises(ValueError):
                _ratio_ci95(bad_bits, bad_slots, 1.0)

        # 2. mcs_waterfall_plot: reject bools, float truncation, negative MCS; accept CSV strings.
        good_csv_rows = [{"mcs_index": "5", "snr_db": "-10.0", "num_tb": "10", "tb_errors": "1", "qam_bits_per_symbol": "2"}]
        self.assertEqual(len(_group_rows(good_csv_rows, 1)), 1)
        for bad_row in (
            {"mcs_index": True, "snr_db": 0.0, "num_tb": 10, "tb_errors": 1},
            {"mcs_index": 2.5, "snr_db": 0.0, "num_tb": 10, "tb_errors": 1},
            {"mcs_index": -1, "snr_db": 0.0, "num_tb": 10, "tb_errors": 1, "qam_bits_per_symbol": 2},
            {"mcs_index": 5, "snr_db": False, "num_tb": 10, "tb_errors": 1},
            {"mcs_index": 5, "snr_db": 0.0, "num_tb": True, "tb_errors": 0},
            {"mcs_index": 5, "snr_db": 0.0, "num_tb": 10.9, "tb_errors": 1},
            {"mcs_index": 5, "snr_db": 0.0, "num_tb": 10, "tb_errors": 1.9},
            {"mcs_index": 5, "snr_db": 0.0, "num_tb": 10, "tb_errors": 1, "qam_bits_per_symbol": True},
        ):
            with self.subTest(bad_plot_row=bad_row), self.assertRaises(ValueError):
                _group_rows([bad_row], 1)
        with self.assertRaises(ValueError):
            _group_rows(good_csv_rows, True)

        # 3. config.py: checked_noise_variance, in_target_window, fit_budget.
        with self.assertRaises(ValueError):
            checked_noise_variance(True, "single")
        with self.assertRaises(ValueError):
            checked_noise_variance(0.0, "bogus")
        olla = OllaSettings(warmup_tb=60, window_tb=20, max_mcs_spread=1.5)
        with self.assertRaises(ValueError):
            olla.in_target_window(True)
        with self.assertRaises(ValueError):
            olla.in_target_window(float("nan"))
        for bad_args in ((0, None), (-5, None), (True, None), (10, 0), (10, -1), (10, True)):
            with self.subTest(fit_budget=bad_args), self.assertRaises(ValueError):
                olla.fit_budget(*bad_args)

        # 4. simulation.py: simulate_receiver_comparison rejects non-Mapping & 2-char strings.
        cfg = _tiny_waterfall_cfg()
        for bad_variants in (
            [("real", "ls")],
            "ab",
            {"a": "ab"},
            {"a": ("real",)},
            {"": ("real", "ls")},
        ):
            with self.subTest(bad_variants=bad_variants), self.assertRaises(ValueError):
                simulate_receiver_comparison(cfg, bad_variants)

        # 5. run_ice_rce.py & run_uplink.py: invalid rank & budget overrides exit 2 cleanly; merge does not mutate.
        bad_rank_cfg = replace(cfg, pusch=replace(cfg.pusch, rank=5), adaptation=replace(cfg.adaptation, rank_tpmi_candidates=None))
        with patch.object(run_ice_rce, "load_config", return_value=bad_rank_cfg), redirect_stderr(StringIO()):
            self.assertEqual(run_ice_rce.main(["--snr=0"]), 2)
        for bad_cli in (["--num-tb", "0"], ["--warmup-tb", "-1"]):
            with self.subTest(cli=bad_cli), redirect_stderr(StringIO()):
                self.assertEqual(run_ice_rce.main(bad_cli), 2)
                self.assertEqual(run_uplink.main(bad_cli), 2)

        # _merge_comparison_shards must not mutate input shards and must write list snr_db.
        shard_a = {
            "full": {"config": {"sweep": {"snr_db": [-10.0]}}, "metadata": {"m": 1}, "points": [{"snr_db": -10.0}]},
            "partial_noncoherent": {"config": {"sweep": {"snr_db": [-10.0]}}, "metadata": {"m": 1}, "points": [{"snr_db": -10.0}]},
        }
        shard_b = {
            "full": {"config": {"sweep": {"snr_db": [0.0]}}, "metadata": {"m": 1}, "points": [{"snr_db": 0.0}]},
            "partial_noncoherent": {"config": {"sweep": {"snr_db": [0.0]}}, "metadata": {"m": 1}, "points": [{"snr_db": 0.0}]},
        }
        snap_a = deepcopy(shard_a)
        merged = run_uplink._merge_comparison_shards({-10.0: (shard_a, 0), 0.0: (shard_b, 0)}, (-10.0, 0.0))
        self.assertEqual(shard_a, snap_a)
        self.assertIs(type(merged["full"]["config"]["sweep"]["snr_db"]), list)
        self.assertEqual(merged["full"]["config"]["sweep"]["snr_db"], [-10.0, 0.0])

    def test_duplicate_json_keys_waterfall_complete_stray_resume_env_and_pairing_guards(self):
        from math import copysign

        from pusch_baseline.config import loads_strict_json
        from pusch_baseline.outputs import write_results
        from pusch_baseline.seed_aggregation import load_runs

        # 1. Duplicate JSON object keys rejected everywhere loads_strict_json is used.
        for dup_json in ('{"a": 1, "a": 2}', '{"sweep": {"seed": 1, "seed": 2}}'):
            with self.subTest(dup_json=dup_json), self.assertRaisesRegex(ValueError, "Duplicate JSON"):
                loads_strict_json(dup_json)

        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            dup_cfg = temp_path / "dup_cfg.json"
            dup_cfg.write_text('{"sweep": {"num_tb_per_snr": 10, "num_tb_per_snr": 20}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
                load_config(dup_cfg)

            dup_sum = temp_path / "dup_summary.json"
            dup_sum.write_text('{"config": {"sweep": {"seed": 1, "seed": 2}}, "points": []}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
                load_runs(dup_sum)

            # 2. -0.0 in JSON config snr_db and summarize_point normalized to +0.0.
            neg_zero_cfg_path = temp_path / "neg_zero_cfg.json"
            neg_zero_cfg_path.write_text('{"sweep": {"snr_db": [-0.0]}}', encoding="utf-8")
            loaded_nz = load_config(neg_zero_cfg_path)
            self.assertEqual(copysign(1.0, loaded_nz.sweep.snr_db[0]), 1.0)
            pt_nz = summarize_point(-0.0, 4, 1, 100, 0.0005, 1.0, "max_tb")
            self.assertEqual(copysign(1.0, pt_nz["snr_db"]), 1.0)

            # 3. Waterfall resume when point cache has ALL curve points PLUS a stray valid point
            #    (both when 05.json is absent and when 05.json is damaged with extra points).
            cfg = _tiny_waterfall_cfg()
            bank_dir = temp_path / "bank"
            snrs = [float(s) for s in range(-36, 13)]
            write_channel_bank(cfg, snrs, 2, bank_dir, defer_weights=True)
            baseline = simulate_mcs_curve(cfg, bank_dir, 5, 2, min_snr_step=1.0)
            unvisited = next(s for s in snrs if s not in {p["snr_db"] for p in baseline})
            stray, = simulate_mcs_curve(cfg, bank_dir, 5, 2, snr_points=[unvisited])

            cfg_dict = json.loads(run_mcs_waterfall.DEFAULT_CONFIG.read_text(encoding="utf-8"))
            cfg_dict["carrier"]["n_size_grid"] = 4
            cfg_dict["channel"].update(kind="tdl", num_rx_ant=2, estimator="perfect")
            cfg_dict["pusch"]["mcs_index"] = 5
            cfg_dict["adaptation"]["mcs_indices"] = [5]
            cfg_path = temp_path / "tiny_wf.json"
            cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
            out_dir = temp_path / "wf_stray_complete"
            argv = ["--config", str(cfg_path), "--output-dir", str(out_dir), "--mcs", "5", "--num-tb", "2", "--workers", "1"]
            with (
                patch("pusch_baseline.simulation.configure_worker_env"),
                patch("pusch_baseline.simulation.configure_runtime", return_value={"backend": "pytorch", "device": "cpu"}),
                patch.object(run_mcs_waterfall, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
                patch.object(run_mcs_waterfall, "_write_summary"),
                redirect_stdout(StringIO()),
            ):
                run_mcs_waterfall.main(argv)
                row_file = out_dir / "mcs_checkpoints" / "05.json"
                expected_pts = json.loads(row_file.read_text(encoding="utf-8"))
                (out_dir / "mcs_checkpoints" / "05" / f"{unvisited}.json").write_text(
                    json.dumps(stray), encoding="utf-8",
                )
                with patch("pusch_baseline.mcs_waterfall_channel.write_channel_bank",
                           side_effect=AssertionError("complete point cache must not rebuild channel bank")):
                    # Absent 05.json with complete point cache + stray point file.
                    row_file.unlink()
                    run_mcs_waterfall.main(argv)
                    self.assertEqual(json.loads(row_file.read_text(encoding="utf-8")), expected_pts)
                    # Damaged 05.json containing extra stray point + complete point cache with stray point.
                    row_file.write_text(json.dumps([*expected_pts, stray]), encoding="utf-8")
                    run_mcs_waterfall.main(argv)
                    self.assertEqual(json.loads(row_file.read_text(encoding="utf-8")), expected_pts)

            # 4. Invalid runtime configuration in run_mcs_waterfall exits cleanly with code 2.
            err = StringIO()
            with (
                patch("pusch_baseline.simulation.configure_runtime", side_effect=ValueError("Invalid device: bogus")),
                redirect_stderr(err),
                self.assertRaises(SystemExit) as ctx,
            ):
                run_mcs_waterfall.main([
                    "--config", str(cfg_path), "--output-dir", str(temp_path / "bad_dev"),
                    "--mcs", "5", "--num-tb", "2", "--snr-db=-10", "--workers", "1",
                ])
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("Invalid device", err.getvalue())

            # 5. write_results and write_ice_rce_comparison validate mapping/list structures up front.
            for bad_args in (
                ([], {}, [{"snr_db": 0.0}]),
                ({}, [], [{"snr_db": 0.0}]),
                ({}, {}, []),
                ({}, {}, ["not_a_dict"]),
            ):
                with self.subTest(write_results_bad=bad_args), self.assertRaises(ValueError):
                    write_results(temp_path / "bad_wr", *bad_args)
            self.assertFalse((temp_path / "bad_wr").exists())
            for bad_ice in (
                ["not", "a", "mapping"],
                {key: None for key, *_ in run_ice_rce.VARIANTS},
                {key: {"points": "not_a_list"} for key, *_ in run_ice_rce.VARIANTS},
                {key: {"points": ["not_a_dict"]} for key, *_ in run_ice_rce.VARIANTS},
            ):
                with self.subTest(write_ice_bad=type(bad_ice).__name__), self.assertRaises(ValueError):
                    run_ice_rce.write_ice_rce_comparison(temp_path / "bad_ice", bad_ice)
            self.assertFalse((temp_path / "bad_ice").exists())

        # 6. paired_throughput_differences & _timelines_match reject asymmetric/non-list/negative clusters.
        base_run = {
            "config": {"sweep": {"seed": 7, "snr_db": [-5.0]}},
            "metadata": {"backend": "pytorch", "device": "cpu"},
            "points": [{
                "snr_db": -5.0, "slot_seconds": 0.0005, "ul_duty_cycle": 1.0, "thp_wall_clock_mbps": 2.0,
                "throughput_srs_clusters": [
                    {"srs_slot_index": 1, "num_slots": 5, "delivered_payload_bits": 5000},
                ],
            }],
        }
        empty_clusters = deepcopy(base_run)
        empty_clusters["points"][0]["throughput_srs_clusters"] = []
        with self.assertRaisesRegex(ValueError, "timelines differ"):
            paired_throughput_differences({"a": base_run, "b": empty_clusters}, "thp_wall_clock_mbps")
        self.assertFalse(run_ice_rce._timelines_match({"a": base_run, "b": empty_clusters}))

        bool_clusters = deepcopy(base_run)
        bool_clusters["points"][0]["throughput_srs_clusters"] = False
        with self.assertRaisesRegex(ValueError, "throughput_srs_clusters"):
            paired_throughput_differences({"a": bool_clusters, "b": deepcopy(bool_clusters)}, "thp_wall_clock_mbps")
        self.assertFalse(run_ice_rce._timelines_match({"a": bool_clusters}))

        for bad_cluster in (
            {"srs_slot_index": -1, "num_slots": 5, "delivered_payload_bits": 5000},
            {"srs_slot_index": 1, "num_slots": 5, "delivered_payload_bits": -10},
        ):
            neg_run = deepcopy(base_run)
            neg_run["points"][0]["throughput_srs_clusters"] = [bad_cluster]
            with self.subTest(bad_cluster=bad_cluster), self.assertRaisesRegex(ValueError, "invalid integer"):
                paired_throughput_differences({"a": neg_run, "b": deepcopy(neg_run)}, "thp_wall_clock_mbps")

    def test_sweep_neg_zero_api_fixed_grid_stray_resume_cuda_shorthand_and_timeline_snr_guard(self):
        from math import copysign

        import torch
        from sionna.phy import config as sionna_config

        from pusch_baseline.config import SimulationConfig, SweepSettings
        from pusch_baseline.mcs_waterfall import _digest, checkpoint_source
        from pusch_baseline.simulation import configure_runtime

        # 1. Python API SweepSettings(snr_db=(-0.0,)) normalizes -0.0 in dataclass and to_dict() JSON.
        api_cfg = SimulationConfig(sweep=SweepSettings(snr_db=(-0.0,)))
        self.assertEqual(copysign(1.0, api_cfg.sweep.snr_db[0]), 1.0)
        self.assertEqual(json.dumps(api_cfg.to_dict()["sweep"]["snr_db"]), "[0.0]")

        # 2. _restore_curve with fixed_snrs ignores valid stray bank SNR points while still rejecting corrupted points.
        cfg_wf = _tiny_waterfall_cfg()
        bank_meta = {"snrs": [-10.0, -5.0, -3.0], "num_tb": 2}
        src = checkpoint_source(cfg_wf, bank_meta)
        with TemporaryDirectory() as temp:
            ckpt_dir = Path(temp)
            pt_dir = ckpt_dir / "05"
            pt_dir.mkdir()
            for snr in (-10.0, -5.0, -3.0):
                pt = {"mcs_index": 5, "snr_db": snr, "num_tb": 2, "tb_errors": 1, "bler": 0.5}
                pt["checkpoint_sha256"] = _digest([src, pt])
                (pt_dir / f"{snr}.json").write_text(json.dumps(pt), encoding="utf-8")
            restored, partial = run_mcs_waterfall._restore_curve(
                cfg_wf, bank_meta, 5, (-5.0, -3.0), ckpt_dir, 1.0,
            )
            self.assertEqual([p["snr_db"] for p in restored], [-5.0, -3.0])
            self.assertEqual(partial, [])

            # Corrupted stray point file must still raise ValueError.
            (ckpt_dir / "05.json").unlink()
            bad_stray = json.loads((pt_dir / "-10.0.json").read_text(encoding="utf-8"))
            bad_stray["tb_errors"] = 0
            (pt_dir / "-10.0.json").write_text(json.dumps(bad_stray), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "damaged"):
                run_mcs_waterfall._restore_curve(cfg_wf, bank_meta, 5, (-5.0, -3.0), ckpt_dir, 1.0)

        # 3. configure_runtime canonicalizes PUSCH_DEVICE=cuda when CUDA is available, and rejects it when unavailable.
        prev_device = sionna_config.device
        try:
            with (
                patch.dict(os.environ, {"PUSCH_DEVICE": "cuda"}),
                patch.object(torch.cuda, "is_available", return_value=False),
                self.assertRaises(ValueError),
            ):
                configure_runtime()
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                with patch.dict(os.environ, {"PUSCH_DEVICE": "cuda"}):
                    rt = configure_runtime()
                self.assertTrue(rt["device"].startswith("cuda:"))
        finally:
            sionna_config.device = prev_device

        # 4. _timelines_match returns False cleanly without KeyError on missing/bool/NaN snr_db.
        for bad_snr_point in ({}, {"snr_db": True}, {"snr_db": float("nan")}, {"snr_db": "bad"}):
            self.assertFalse(run_ice_rce._timelines_match({"a": {"points": [bad_snr_point]}}))

    def test_audit_cli_security_outputs_stats_and_config_fixes(self):
        import subprocess
        import warnings

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        import pusch_baseline.__main__ as cli_main
        from pusch_baseline.comparison_outputs import write_comparison
        from pusch_baseline.config import (
            CarrierSettings, ChannelSettings, OllaSettings, PanelSettings, PuschSettings, SimulationConfig,
            SweepSettings,
        )
        from pusch_baseline.outputs import (
            _plot_log_bler, ensure_new_output_dir, summarize_point, write_csv, write_results,
        )
        from pusch_baseline.seed_aggregation import aggregate_seed_runs, write_seed_aggregate
        from pusch_baseline.throughput_statistics import (
            _ratio_ci95, add_throughput_statistics, paired_throughput_differences,
        )

        def make_dir_link(link_path: Path, target: Path) -> bool:
            if os.name == "nt":
                res = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(link_path), str(target)],
                    capture_output=True, text=True, check=False,
                )
                return res.returncode == 0
            os.symlink(target, link_path, target_is_directory=True)
            return True

        def remove_dir_link(link_path: Path) -> None:
            if os.name == "nt" and link_path.is_junction():
                link_path.rmdir()
            elif os.path.lexists(link_path):
                link_path.unlink()

        with TemporaryDirectory() as temp:
            temp_path = Path(temp)

            # 1. run_mcs_waterfall rejects symlink/junction --output-dir (existing & broken) and ancestor links.
            outside_out = temp_path / "outside_out"
            outside_out.mkdir()
            link_out = temp_path / "link_out"
            deleted_target = temp_path / "deleted_target"
            deleted_target.mkdir()
            broken_link = temp_path / "broken_link"
            outside_bank = temp_path / "outside_bank"
            outside_bank.mkdir()
            link_bank = temp_path / "link_bank"

            made_links = (
                make_dir_link(link_out, outside_out)
                and make_dir_link(broken_link, deleted_target)
                and make_dir_link(link_bank, outside_bank)
            )
            deleted_target.rmdir()
            try:
                if made_links:
                    with patch(
                        "pusch_baseline.simulation.configure_runtime",
                        side_effect=AssertionError("linked output/bank dir must fail before runtime init"),
                    ):
                        for label, extra in (
                            ("existing_link_out", ["--output-dir", str(link_out)]),
                            ("broken_link_out", ["--output-dir", str(broken_link)]),
                            ("ancestor_link_out", ["--output-dir", str(link_out / "sub")]),
                            ("ancestor_link_bank", ["--output-dir", str(temp_path / "ok_out"),
                                                    "--bank-dir", str(link_bank / "sub")]),
                        ):
                            err = StringIO()
                            with self.subTest(wf_link=label), redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                                run_mcs_waterfall.main(["--mcs", "0", "--num-tb", "2", "--snr-db=-10", *extra])
                            self.assertEqual(ctx.exception.code, 2)
                            self.assertIn("unlinked", err.getvalue())
                    self.assertEqual(list(outside_out.iterdir()), [])
                    self.assertFalse(deleted_target.exists())
                    self.assertFalse((outside_bank / "sub").exists())

                # Also exercise mocked Path.is_symlink / is_junction for ancestor detection cross-platform.
                ancestor = temp_path / "mock_anc"
                ancestor.mkdir()
                for kind in ("is_symlink", "is_junction"):
                    with self.subTest(mock_anc=kind), patch.object(Path, kind, lambda p: p == ancestor):
                        with self.assertRaisesRegex(ValueError, "unlinked"):
                            run_mcs_waterfall._check_unlinked_directory_tree(ancestor / "child", "output directory")

                # Non-directory ancestor is rejected before creating anything.
                blocking_file = temp_path / "blocking_file.txt"
                blocking_file.write_text("x", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "not a directory"):
                    run_mcs_waterfall._check_unlinked_directory_tree(blocking_file / "sub", "output directory")

                # 2. write_comparison & write_ice_rce_comparison succeed on thp_scheduled_mbps runs without clusters.
                pt_sched = summarize_point(0.0, 10, 1, 1000, 0.0005, 1.0, "max_tb")
                base_cfg = {"pusch": {"num_antenna_ports": 4}, "channel": {"kind": "tdl", "num_rx_ant": 4},
                            "sweep": {"seed": 1, "snr_db": [0.0]}}
                comp_runs = {
                    name: {"config": base_cfg, "metadata": {"antenna_config": "4T4R"}, "points": [pt_sched.copy()]}
                    for name in ("full", "partial_noncoherent", "noncoherent")
                }
                comp_dir = write_comparison(temp_path / "comp_sched", comp_runs)
                self.assertTrue((comp_dir / "summary.json").is_file())
                self.assertEqual(
                    json.loads((comp_dir / "summary.json").read_text(encoding="utf-8"))["throughput_field"],
                    "thp_scheduled_mbps",
                )
                ice_runs = {
                    key: {"config": base_cfg, "metadata": {"antenna_config": "4T4R"}, "points": [pt_sched.copy()]}
                    for key, *_ in run_ice_rce.VARIANTS
                }
                ice_dir = run_ice_rce.write_ice_rce_comparison(temp_path / "ice_sched", ice_runs)
                self.assertTrue((ice_dir / "summary.json").is_file())
                self.assertEqual(
                    json.loads((ice_dir / "summary.json").read_text(encoding="utf-8"))["throughput_field"],
                    "thp_scheduled_mbps",
                )

                # 3. CLIs fail fast BEFORE simulation on broken links or file ancestors in --output-dir.
                with self.assertRaises(NotADirectoryError):
                    ensure_new_output_dir(blocking_file / "sub")
                if made_links:
                    with self.assertRaises(FileExistsError):
                        ensure_new_output_dir(broken_link)
                    with self.assertRaises(FileNotFoundError):
                        ensure_new_output_dir(broken_link / "sub")

                bad_outputs = [blocking_file / "sub"] + ([broken_link] if made_links else [])
                for bad_out in bad_outputs:
                    with (
                        self.subTest(cli="main", out=bad_out.name),
                        patch.object(cli_main, "simulate", side_effect=AssertionError("must fail before simulate")),
                        redirect_stderr(StringIO()),
                    ):
                        self.assertEqual(cli_main.main(["--snr=0", "--num-tb", "2", "--output-dir", str(bad_out)]), 2)
                    with (
                        self.subTest(cli="run_uplink", out=bad_out.name),
                        patch.object(run_uplink, "simulate", side_effect=AssertionError("must fail before simulate")),
                        redirect_stderr(StringIO()),
                    ):
                        self.assertEqual(
                            run_uplink.main(["--single", "--snr=0", "--num-tb", "2", "--output-dir", str(bad_out)]), 2,
                        )
                    with (
                        self.subTest(cli="run_ice_rce", out=bad_out.name),
                        patch.object(
                            run_ice_rce, "simulate_receiver_comparison",
                            side_effect=AssertionError("must fail before simulate"),
                        ),
                        redirect_stderr(StringIO()),
                    ):
                        self.assertEqual(
                            run_ice_rce.main(["--snr=0", "--num-tb", "2", "--warmup-tb", "2",
                                              "--output-dir", str(bad_out)]), 2,
                        )

                # 6. _plot_log_bler plots zero-error points when bler_zero_error_upper95 is explicitly None.
                pt_zero_none = {**pt_sched, "tb_errors": 0, "bler": 0.0, "bler_zero_error_upper95": None}
                fig = Figure()
                FigureCanvasAgg(fig)
                ax = fig.add_subplot()
                _plot_log_bler(ax, [0.0], [pt_zero_none])
                self.assertEqual(len(ax.lines), 1)
                self.assertEqual(ax.get_yscale(), "log")
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    write_results(temp_path / "zero_none_res", base_cfg, {}, [pt_zero_none])
                self.assertEqual([w for w in caught if "No artists with labels" in str(w.message)], [])

                # 8. write_csv rejects non-finite complex values; summarize_point rejects np.bool_.
                for bad_complex in (complex(float("nan"), 0.0), complex(0.0, float("inf")), np.complex64(complex(float("nan"), 0.0))):
                    with self.subTest(bad_complex=bad_complex), self.assertRaises(ValueError):
                        write_csv(temp_path / "bad_complex.csv", [{"a": bad_complex}])
                self.assertFalse((temp_path / "bad_complex.csv").exists())
                for bad_args in (
                    (np.bool_(True), 10, 0, 100, 0.0005, 1.0, "max_tb"),
                    (0.0, 10, 0, 100, np.bool_(True), 1.0, "max_tb"),
                    (0.0, 10, 0, 100, 0.0005, np.bool_(True), "max_tb"),
                    (0.0, np.bool_(True), 0, 100, 0.0005, 1.0, "max_tb"),
                ):
                    with self.subTest(summarize_np_bool=bad_args), self.assertRaises(ValueError):
                        summarize_point(*bad_args)
            finally:
                for lp in (link_out, broken_link, link_bank):
                    remove_dir_link(lp)

        # 4. throughput_statistics: no int64 wraparound in _ratio_ci95 or add_throughput_statistics; reject negative/inf diffs.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ci_bits = _ratio_ci95([5_000_000_000_000_000_000, 5_000_000_000_000_000_000], [1, 1], 1.0, 1)
            q = 1 << 62
            ci_slots = _ratio_ci95([100, 100, 100, 100], [q, q, q, q], 1.0, 1)
        self.assertEqual(caught, [])
        np.testing.assert_allclose(ci_bits, [5e18, 5e18], rtol=1e-12)
        np.testing.assert_allclose(ci_slots, [100.0 / q, 100.0 / q], rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "overflowed"):
            _ratio_ci95([10**18, 10**18], [1, 1], 1e300, 1)
        pt_large_slots = {"slot_seconds": 0.0005, "thp_wall_clock_mbps": 1.0}
        add_throughput_statistics(
            pt_large_slots,
            [{"srs_slot_index": 0, "num_slots": 5_000_000_000_000_000_000, "delivered_payload_bits": 100},
             {"srs_slot_index": 1, "num_slots": 5_000_000_000_000_000_000, "delivered_payload_bits": 100}],
            coherence_s=100.0,
        )
        self.assertGreater(pt_large_slots["throughput_ci95_mbps"][0], 0.0)
        neg_pt_a = {
            "snr_db": 0.0, "slot_seconds": 0.0005, "ul_duty_cycle": 1.0, "thp_wall_clock_mbps": 1e308,
            "throughput_srs_clusters": [{"srs_slot_index": 0, "num_slots": 5, "delivered_payload_bits": 100},
                                        {"srs_slot_index": 5, "num_slots": 5, "delivered_payload_bits": 100}],
        }
        neg_pt_b = {**neg_pt_a, "thp_wall_clock_mbps": -1e308}
        with self.assertRaisesRegex(ValueError, "Invalid thp_wall_clock_mbps"):
            paired_throughput_differences(
                {"a": {"config": {"sweep": {"seed": 1, "snr_db": [0.0]}}, "metadata": {}, "points": [neg_pt_a]},
                 "b": {"config": {"sweep": {"seed": 1, "snr_db": [0.0]}}, "metadata": {}, "points": [neg_pt_b]}},
                "thp_wall_clock_mbps",
            )

        # 5. seed_aggregation rejects mean / Student-t CI overflow cleanly without warnings or inf/nan.
        for vals in ((1e308, 1e308), (0.0, 1e308)):
            r1 = {"single": {"config": {"sweep": {"seed": 1, "snr_db": [0.0], "num_tb_per_snr": 10}}, "metadata": {},
                             "points": [{"snr_db": 0.0, "num_tb": 10, "tb_errors": 0, "bler": 0.0, "thp_scheduled_mbps": vals[0]}]}}
            r2 = {"single": {"config": {"sweep": {"seed": 2, "snr_db": [0.0], "num_tb_per_snr": 10}}, "metadata": {},
                             "points": [{"snr_db": 0.0, "num_tb": 10, "tb_errors": 0, "bler": 0.0, "thp_scheduled_mbps": vals[1]}]}}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with self.subTest(agg_overflow=vals), self.assertRaisesRegex(ValueError, "overflowed"):
                    aggregate_seed_runs({1: r1, 2: r2})
                with TemporaryDirectory() as td_ovf, self.assertRaisesRegex(ValueError, "overflowed"):
                    write_seed_aggregate(Path(td_ovf) / "agg", {1: r1, 2: r2})
            self.assertEqual(caught, [])

        # 7. config.py rejects extreme finite panel/channel floats and huge-int in_target_window without OverflowError.
        cdl_base = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0),
            channel=ChannelSettings(
                kind="cdl", estimator="lmmse",
                ue_panel=PanelSettings(rows=2, cols=2), bs_panel=PanelSettings(rows=2, cols=2),
            ),
            sweep=SweepSettings(snr_db=(0.0,), num_tb_per_snr=1, batch_size=1),
        )
        for label, bad_ch in (
            ("huge_h_spacing", replace(cdl_base.channel, bs_panel=PanelSettings(rows=2, cols=2, horizontal_spacing_lambda=1e39))),
            ("huge_v_spacing", replace(cdl_base.channel, bs_panel=PanelSettings(rows=2, cols=2, vertical_spacing_lambda=1e39))),
            ("tiny_spacing", replace(cdl_base.channel, bs_panel=PanelSettings(rows=2, cols=2, horizontal_spacing_lambda=1e-12))),
            ("huge_orient", replace(cdl_base.channel, bs_panel=PanelSettings(rows=2, cols=2, orientation_deg=(1e39, 0.0, 0.0)))),
            ("huge_yaw", replace(cdl_base.channel, ue_yaw_offsets_deg=(1e39,))),
            ("huge_speed", replace(cdl_base.channel, ue_speed_kmh=1e300)),
            ("huge_fc", replace(cdl_base.channel, carrier_frequency_ghz=1e300)),
            ("tiny_fc", replace(cdl_base.channel, carrier_frequency_ghz=1e-300)),
            ("huge_ds", replace(cdl_base.channel, delay_spread_ns=1e39)),
            ("tiny_ds", replace(cdl_base.channel, delay_spread_ns=1e-300)),
        ):
            with self.subTest(bad_cfg=label), self.assertRaises(ValueError):
                replace(cdl_base, channel=bad_ch).validate()
        with self.assertRaises(ValueError):
            OllaSettings().in_target_window(10**400)

    def test_round2_path_collapse_overflow_coderate_comparison_and_tf_zero_threads(self):
        import errno
        import math
        import subprocess
        import warnings

        import aggregate_seeds
        import pusch_baseline.__main__ as cli_main
        from pusch_baseline.comparison_outputs import write_comparison
        from pusch_baseline.config import (
            ChannelSettings, PanelSettings, PuschSettings, effective_ldpc_coderate, validate_grant_coderate,
        )
        from pusch_baseline.mcs_waterfall_plot import write_mcs_waterfall_figure
        from pusch_baseline.outputs import (
            _strip_verbatim_drive, check_unlinked_directory_tree, ensure_new_output_dir, summarize_point,
            write_results,
        )
        from pusch_baseline.simulation import configure_runtime, configure_worker_env, default_intra_threads

        def make_dir_link(link_path: Path, target: Path) -> bool:
            if os.name == "nt":
                res = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(link_path), str(target)],
                    capture_output=True, text=True, check=False,
                )
                return res.returncode == 0
            os.symlink(target, link_path, target_is_directory=True)
            return True

        def remove_dir_link(link_path: Path) -> None:
            if os.name == "nt" and link_path.is_junction():
                link_path.rmdir()
            elif os.path.lexists(link_path):
                link_path.unlink()

        # 1, 2 & 4. Ancestor link rejection, nonexistent/.. collapse, default results/ check, and syntax OSErrors.
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            outside = temp_path / "outside"
            outside.mkdir()
            work = temp_path / "work"
            work.mkdir()
            existing_dir = work / "already_exists"
            existing_dir.mkdir()
            blocking_file = work / "blocker.txt"
            blocking_file.write_text("x", encoding="utf-8")
            dead_target = temp_path / "dead_target"
            dead_target.mkdir()

            live_link = work / "junc"
            broken_link = work / "broken_junc"
            fake_proj = temp_path / "fake_proj"
            fake_proj.mkdir()
            linked_results = fake_proj / "results"

            made_links = (
                make_dir_link(live_link, outside)
                and make_dir_link(broken_link, dead_target)
                and make_dir_link(linked_results, outside)
            )
            dead_target.rmdir()
            try:
                # Cross-platform mocked ancestor symlink/junction check on ensure_new_output_dir.
                mock_anc = work / "mock_anc"
                mock_anc.mkdir()
                for kind in ("is_symlink", "is_junction"):
                    with self.subTest(ensure_mock_anc=kind), patch.object(Path, kind, lambda p: p == mock_anc):
                        with self.assertRaisesRegex(ValueError, "unlinked"):
                            ensure_new_output_dir(mock_anc / "sub")

                # Cross-platform nonexistent/.. collapse in ensure_new_output_dir.
                with self.assertRaises(FileExistsError):
                    ensure_new_output_dir(work / "nonexistent" / ".." / "already_exists")
                with self.assertRaises(NotADirectoryError):
                    ensure_new_output_dir(work / "nonexistent" / ".." / "blocker.txt" / "sub")
                with self.assertRaises(NotADirectoryError):
                    ensure_new_output_dir(work / "nonexistent" / ".." / "blocker.txt" / ".." / "escaped")
                with self.assertRaisesRegex(ValueError, "not a directory"):
                    check_unlinked_directory_tree(
                        work / "nonexistent" / ".." / "blocker.txt" / ".." / "escaped", "output directory",
                    )
                self.assertEqual(_strip_verbatim_drive("\\\\?\\unc\\srv\\share\\dir"), "\\\\srv\\share\\dir")
                self.assertEqual(_strip_verbatim_drive("\\\\?\\UNC\\srv\\share\\dir"), "\\\\srv\\share\\dir")

                if made_links:
                    with self.assertRaises(FileNotFoundError):
                        ensure_new_output_dir(work / "nonexistent" / ".." / "broken_junc" / "sub")
                    with self.assertRaises(FileNotFoundError):
                        ensure_new_output_dir(work / "nonexistent" / ".." / "broken_junc" / ".." / "escaped")
                    for escaped_path in (
                        live_link / "sub",
                        work / "junc" / ".." / "outside_sib",
                        work / "nonexistent" / ".." / "junc" / "sub",
                        work / "nonexistent" / ".." / "junc" / ".." / "escaped",
                    ):
                        with self.subTest(ensure_escaped=str(escaped_path)):
                            with self.assertRaisesRegex(ValueError, "unlinked"):
                                ensure_new_output_dir(escaped_path)
                            with self.assertRaisesRegex(ValueError, "unlinked"):
                                check_unlinked_directory_tree(escaped_path, "output directory")

                    # Windows extended-length \\?\...\nonexistent\.. bypasses rejected across both validators & CLI.
                    if os.name == "nt":
                        v_prefix = "\\\\?\\" + str(work) + "\\nonexistent\\..\\"
                        with self.assertRaises(FileExistsError):
                            ensure_new_output_dir(Path(v_prefix + "already_exists"))
                        with self.assertRaises(NotADirectoryError):
                            ensure_new_output_dir(Path(v_prefix + "blocker.txt\\sub"))
                        with self.assertRaises(NotADirectoryError):
                            ensure_new_output_dir(Path(v_prefix + "blocker.txt\\..\\escaped"))
                        with self.assertRaises(FileNotFoundError):
                            ensure_new_output_dir(Path(v_prefix + "broken_junc\\sub"))
                        with self.assertRaises(FileNotFoundError):
                            ensure_new_output_dir(Path(v_prefix + "broken_junc\\..\\escaped"))
                        with self.assertRaisesRegex(ValueError, "unlinked"):
                            ensure_new_output_dir(Path(v_prefix + "junc\\sub"))
                        with self.assertRaisesRegex(ValueError, "unlinked"):
                            ensure_new_output_dir(Path(v_prefix + "junc\\..\\escaped"))
                        with self.assertRaisesRegex(ValueError, "unlinked"):
                            check_unlinked_directory_tree(Path(v_prefix + "junc\\sub"), "output directory")
                        with self.assertRaisesRegex(ValueError, "unlinked"):
                            check_unlinked_directory_tree(Path(v_prefix + "junc\\..\\escaped"), "output directory")

                        with patch(
                            "pusch_baseline.simulation.configure_runtime",
                            side_effect=AssertionError("verbatim link bypass must fail before runtime init"),
                        ):
                            for wf_args in (
                                ["--output-dir", v_prefix + "junc\\wf_out"],
                                ["--output-dir", v_prefix + "junc\\..\\wf_escaped"],
                                ["--output-dir", str(temp_path / "clean_wf"), "--bank-dir", v_prefix + "junc\\wf_bank"],
                                ["--output-dir", str(temp_path / "clean_wf"),
                                 "--bank-dir", v_prefix + "junc\\..\\wf_bank_escaped"],
                            ):
                                err = StringIO()
                                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                                    run_mcs_waterfall.main(["--mcs", "0", "--num-tb", "2", "--snr-db=-10", *wf_args])
                                self.assertEqual(ctx.exception.code, 2)
                                self.assertIn("unlinked", err.getvalue())
                        self.assertFalse((temp_path / "clean_wf").exists())

                    # All non-waterfall CLIs reject live ancestor symlinks/junctions before running simulations.
                    valid_seed_dir = temp_path / "seed_src"
                    valid_seed_dir.mkdir()
                    (valid_seed_dir / "summary.json").write_text(
                        json.dumps({
                            "config": {"sweep": {"seed": 1, "snr_db": [0.0]}},
                            "metadata": {"backend": "pytorch"},
                            "points": [{"snr_db": 0.0, "num_tb": 2, "tb_errors": 0, "bler": 0.0,
                                        "thp_scheduled_mbps": 1.0}],
                        }),
                        encoding="utf-8",
                    )
                    with (
                        patch.object(cli_main, "simulate", side_effect=AssertionError("must fail before simulate")),
                        redirect_stderr(StringIO()),
                    ):
                        self.assertEqual(
                            cli_main.main(["--snr=0", "--num-tb", "2", "--output-dir", str(live_link / "m_out")]), 2,
                        )
                    with (
                        patch.object(run_uplink, "simulate", side_effect=AssertionError("must fail before simulate")),
                        redirect_stderr(StringIO()),
                    ):
                        self.assertEqual(
                            run_uplink.main(
                                ["--single", "--snr=0", "--num-tb", "2", "--output-dir", str(live_link / "u_out")],
                            ),
                            2,
                        )
                    with (
                        patch.object(
                            run_ice_rce, "simulate_receiver_comparison",
                            side_effect=AssertionError("must fail before simulate"),
                        ),
                        redirect_stderr(StringIO()),
                    ):
                        self.assertEqual(
                            run_ice_rce.main(
                                ["--snr=0", "--num-tb", "2", "--warmup-tb", "2",
                                 "--output-dir", str(live_link / "i_out")],
                            ),
                            2,
                        )
                    with redirect_stderr(StringIO()):
                        self.assertEqual(
                            aggregate_seeds.main([str(valid_seed_dir), "--output-dir", str(live_link / "a_out")]), 2,
                        )

                    # Omitted --output-dir in run_mcs_waterfall also checks default PROJECT / "results".
                    err = StringIO()
                    with (
                        patch.object(run_mcs_waterfall, "PROJECT", fake_proj),
                        patch(
                            "pusch_baseline.simulation.configure_runtime",
                            side_effect=AssertionError("linked PROJECT/results must fail before runtime init"),
                        ),
                        redirect_stderr(err),
                        self.assertRaises(SystemExit) as ctx,
                    ):
                        run_mcs_waterfall.main(["--mcs", "0", "--num-tb", "2", "--snr-db=-10"])
                    self.assertEqual(ctx.exception.code, 2)
                    self.assertIn("unlinked", err.getvalue())
                    self.assertEqual(list(outside.iterdir()), [])

                # Invalid path syntax OSErrors fail cleanly with exit 2 before configure_runtime or output creation.
                if os.name == "nt":
                    with patch(
                        "pusch_baseline.simulation.configure_runtime",
                        side_effect=AssertionError("syntax error path must fail before runtime init"),
                    ):
                        for wf_bad in (
                            ["--output-dir", str(temp_path / "bad?out")],
                            ["--output-dir", str(temp_path / "unpolluted_out"),
                             "--bank-dir", str(temp_path / "bad?bank")],
                        ):
                            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
                                run_mcs_waterfall.main(["--mcs", "0", "--num-tb", "2", "--snr-db=-10", *wf_bad])
                            self.assertEqual(ctx.exception.code, 2)
                    self.assertFalse((temp_path / "unpolluted_out").exists())

                orig_lstat = os.lstat

                def fake_einval_lstat(p, *a, **kw):
                    if "syntax_bad_token" in str(p):
                        raise OSError(errno.EINVAL, "Invalid argument", str(p))
                    return orig_lstat(p, *a, **kw)

                with (
                    patch("pusch_baseline.outputs.os.lstat", side_effect=fake_einval_lstat),
                    patch(
                        "pusch_baseline.simulation.configure_runtime",
                        side_effect=AssertionError("lstat EINVAL must fail before runtime init"),
                    ),
                ):
                    for wf_bad in (
                        ["--output-dir", str(temp_path / "syntax_bad_token_out")],
                        ["--output-dir", str(temp_path / "clean_before_bank"),
                         "--bank-dir", str(temp_path / "syntax_bad_token_bank")],
                    ):
                        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
                            run_mcs_waterfall.main(["--mcs", "0", "--num-tb", "2", "--snr-db=-10", *wf_bad])
                        self.assertEqual(ctx.exception.code, 2)
                self.assertFalse((temp_path / "clean_before_bank").exists())
            finally:
                for lp in (live_link, broken_link, linked_results):
                    remove_dir_link(lp)

        # 3. summarize_point & mcs_waterfall_plot overflow / NaN / singular-ylim guards.
        for bad_summary_args in (
            (0.0, 10, 10, 100_000_000, sys.float_info.min, 0.0, "max_tb"),
            (0.0, 10, 0, 100_000_000, sys.float_info.min, 0.0, "max_tb"),
            (0.0, 10, 0, 10**310, 0.0005, 1.0, "max_tb"),
            (0.0, 10**310, 1, 100, 0.0005, 1.0, "max_tb"),
        ):
            with self.subTest(bad_summary=bad_summary_args), self.assertRaises(ValueError):
                summarize_point(*bad_summary_args)

        near_max_pt = summarize_point(0.0, 1000, 500, 10**300, 1.0, 0.5, "max_tb")
        self.assertTrue(math.isfinite(near_max_pt["thp_scheduled_mbps"]))
        self.assertTrue(math.isfinite(near_max_pt["thp_duty_cycle_mbps"]))

        underflow_peak_pt = summarize_point(0.0, 10, 10, 1, sys.float_info.max, 1.0, "max_tb")
        self.assertEqual(underflow_peak_pt["thp_peak_mbps"], 0.0)
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                write_results(temp_path / "zero_peak_out", {}, {}, [underflow_peak_pt])
            self.assertEqual([w for w in caught if "singular" in str(w.message)], [])

            with self.assertRaises(ValueError):
                write_mcs_waterfall_figure(
                    [{"mcs_index": 0, "snr_db": 0.0, "num_tb": 10**400, "tb_errors": 0}],
                    temp_path / "huge_wf.png",
                )
            self.assertFalse((temp_path / "huge_wf.png").exists())

        # 5. effective_ldpc_coderate / validate_grant_coderate & max RX antenna bounds.
        ps = PuschSettings()
        for bad_args, bad_kw in (
            ((24, ps), {"mcs_index": -1}),
            ((24, ps), {"mcs_index": 29}),
            ((24, ps), {"mcs_index": True}),
            ((24, ps), {"rank": 0}),
            ((24, ps), {"rank": -1}),
            ((24, ps), {"rank": 5}),
            ((24, ps), {"rank": True}),
            ((0, ps), {}),
            ((-10, ps), {}),
            ((276, ps), {}),
            ((True, ps), {}),
            ((24, None), {}),
        ):
            with self.subTest(coderate=(bad_args, bad_kw)):
                with self.assertRaises(ValueError):
                    effective_ldpc_coderate(*bad_args, **bad_kw)
                with self.assertRaises(ValueError):
                    validate_grant_coderate(*bad_args, **bad_kw)

        with self.assertRaisesRegex(ValueError, "must not exceed 65536"):
            PanelSettings(rows=257, cols=256).validate("channel.bs_panel")
        with self.assertRaisesRegex(ValueError, "must not exceed 65536"):
            ChannelSettings(kind="awgn", num_rx_ant=65537).validate(ps)
        with redirect_stderr(StringIO()):
            self.assertEqual(cli_main.main(["--rx-ant", "1000000000000", "--check"]), 2)
            self.assertEqual(
                cli_main.main([
                    "--config", str(Path(__file__).resolve().parents[1] / "configs" / "cdl_c_4t64r.json"),
                    "--bs-panel", "600000x600000", "--check",
                ]),
                2,
            )

        # 6. write_comparison rejects non-Mapping points with ValueError before creating output_dir.
        with TemporaryDirectory() as temp:
            bad_cmp_dir = Path(temp) / "bad_cmp"
            for bad_pt in ("not_a_dict", None, 123):
                with self.subTest(bad_cmp_pt=bad_pt), self.assertRaises(ValueError):
                    write_comparison(
                        bad_cmp_dir,
                        {k: {"config": {}, "metadata": {}, "points": [bad_pt]}
                         for k in ("full", "partial_noncoherent", "noncoherent")},
                    )
            self.assertFalse(bad_cmp_dir.exists())

        # 7. TF_NUM_INTRAOP_THREADS=0 / TF_NUM_INTEROP_THREADS=0 treated as auto, while PUSCH_*_THREADS=0 raises.
        clean_thread_env = {
            k: v for k, v in os.environ.items()
            if k not in ("PUSCH_INTRA_THREADS", "PUSCH_INTER_THREADS",
                         "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS")
        }
        with patch.dict(
            os.environ,
            {**clean_thread_env, "TF_NUM_INTRAOP_THREADS": "0", "TF_NUM_INTEROP_THREADS": " 0 "},
            clear=True,
        ):
            configure_worker_env(2)
            self.assertEqual(os.environ["PUSCH_INTRA_THREADS"], str(default_intra_threads(2)))
            self.assertEqual(os.environ["PUSCH_INTER_THREADS"], "1")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rt = configure_runtime()
            self.assertEqual(rt["backend"], "pytorch")

        with patch.dict(os.environ, {**clean_thread_env, "PUSCH_INTRA_THREADS": "0"}, clear=True):
            with self.assertRaisesRegex(ValueError, "PUSCH_INTRA_THREADS must be positive"):
                configure_runtime()

    def test_windows_rooted_driveless_paths_collapse_to_drive_root(self):
        from pusch_baseline.outputs import _incremental_collapsed_prefixes, ensure_new_output_dir

        with self.assertRaises(FileExistsError):
            ensure_new_output_dir(Path("/"))

        if os.name == "nt":
            drive_root = Path(Path.cwd().anchor)
            probe_name = "__pusch_r3_nonexistent_root_probe__"
            expected = drive_root / probe_name
            self.assertFalse(expected.exists())
            for raw in (f"/../{probe_name}", rf"\..\{probe_name}", rf"\a\..\..\{probe_name}"):
                with self.subTest(raw=raw):
                    prefixes, collapsed = _incremental_collapsed_prefixes(Path(raw))
                    self.assertEqual(collapsed, expected)
                    self.assertEqual(str(collapsed), os.path.abspath(raw))
                    self.assertNotIn(Path.cwd(), prefixes)
                    self.assertEqual(ensure_new_output_dir(Path(raw)), expected)
            with self.assertRaises(FileExistsError):
                ensure_new_output_dir(Path("\\"))
            existing_root_child = next((p for p in drive_root.iterdir() if not p.is_symlink() and not p.is_junction()), None)
            if existing_root_child is not None:
                with self.assertRaises(FileExistsError):
                    ensure_new_output_dir(Path(f"/../{existing_root_child.name}"))

    def test_ice_rce_paired_differences_use_variant_labels_and_preserve_codebook_default(self):
        from pusch_baseline.comparison_outputs import write_comparison

        base_clusters = [
            {"srs_slot_index": 1, "num_slots": 5, "delivered_payload_bits": 5000},
            {"srs_slot_index": 6, "num_slots": 5, "delivered_payload_bits": 6000},
        ]

        def make_run(scale: int):
            return {
                "config": {"pusch": {"rank": 1}, "sweep": {"seed": 7, "snr_db": [-10.0]}},
                "metadata": {"backend": "pytorch", "device": "cpu", "antenna_config": "4T64R"},
                "points": [{
                    "snr_db": -10.0,
                    "bler": 0.1,
                    "num_tb": 10,
                    "tb_errors": 1,
                    "slot_seconds": 0.0005,
                    "ul_duty_cycle": 1.0,
                    "thp_wall_clock_mbps": float(scale),
                    "throughput_srs_clusters": [
                        {**c, "delivered_payload_bits": c["delivered_payload_bits"] * scale}
                        for c in base_clusters
                    ],
                }],
            }

        # Default paired_throughput_differences keeps codebook_a/codebook_b; label_prefix='variant' uses variant_a/variant_b.
        default_row, = paired_throughput_differences({"a": make_run(2), "b": make_run(1)}, "thp_wall_clock_mbps")
        self.assertEqual((default_row["codebook_a"], default_row["codebook_b"]), ("a", "b"))
        variant_row, = paired_throughput_differences(
            {"a": make_run(2), "b": make_run(1)}, "thp_wall_clock_mbps", label_prefix="variant",
        )
        self.assertEqual((variant_row["variant_a"], variant_row["variant_b"]), ("a", "b"))
        self.assertNotIn("codebook_a", variant_row)
        for bad_prefix in ("", None, 123):
            with self.subTest(bad_prefix=bad_prefix), self.assertRaises(ValueError):
                paired_throughput_differences(
                    {"a": make_run(2), "b": make_run(1)}, "thp_wall_clock_mbps", label_prefix=bad_prefix,
                )

        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            # write_ice_rce_comparison writes variant_a/variant_b in CSV & JSON.
            ice_runs = {key: make_run(idx + 1) for idx, (key, *_) in enumerate(run_ice_rce.VARIANTS)}
            ice_dir = run_ice_rce.write_ice_rce_comparison(temp_path / "ice_labels", ice_runs)
            with (ice_dir / "paired_differences.csv").open(encoding="utf-8", newline="") as stream:
                ice_header = next(csv.reader(stream))
            self.assertEqual(ice_header[:2], ["variant_a", "variant_b"])
            ice_summary = json.loads((ice_dir / "summary.json").read_text(encoding="utf-8"))
            first_ice = ice_summary["paired_throughput_differences"][0]
            self.assertEqual((first_ice["variant_a"], first_ice["variant_b"]), ("srs_ice_dmrs_ice", "srs_rce_dmrs_ice"))
            self.assertNotIn("codebook_a", first_ice)

            # write_comparison still writes codebook_a/codebook_b in throughput_differences.csv.
            cmp_runs = {
                name: make_run(idx + 1)
                for idx, name in enumerate(("full", "partial_noncoherent", "noncoherent"))
            }
            cmp_dir = write_comparison(temp_path / "cmp_labels", cmp_runs)
            with (cmp_dir / "throughput_differences.csv").open(encoding="utf-8", newline="") as stream:
                cmp_header = next(csv.reader(stream))
            self.assertEqual(cmp_header[:2], ["codebook_a", "codebook_b"])


if __name__ == "__main__":
    unittest.main()
