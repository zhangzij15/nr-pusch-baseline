"""Block bootstrap intervals and between-seed aggregation."""

from dataclasses import replace
import json
from math import inf, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.constants import speed_of_light
from scipy.stats import t as student_t

from pusch_baseline import load_config
from pusch_baseline.adaptive_simulation import _channel_coherence_s
from pusch_baseline.throughput_statistics import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, COHERENCE_TIME_FACTOR, _ratio_ci95,
    add_throughput_statistics, bootstrap_block_length, coherence_time_s, paired_throughput_differences,
)


class BlockBootstrapTests(unittest.TestCase):
    def test_block_length_covers_outer_loop_and_channel_memory(self):
        self.assertEqual(bootstrap_block_length(300), 7)
        self.assertEqual(bootstrap_block_length(300, 9.2), 10)
        self.assertEqual(bootstrap_block_length(600, 0.0), 8)
        # A static channel saturates at half the record instead of a single block.
        self.assertEqual(bootstrap_block_length(40, inf), 20)
        self.assertEqual(bootstrap_block_length(3, inf), 1)
        self.assertEqual(bootstrap_block_length(1), 1)
        self.assertEqual(bootstrap_block_length(300, np.float64(9.2)), 10)
        for bad in (float("nan"), float("-inf"), -1.0, True, False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bootstrap_block_length(10, bad)
        for bad_n in (-1, True):
            with self.subTest(bad_n=bad_n), self.assertRaises(ValueError):
                bootstrap_block_length(bad_n, 1.0)

    def test_coherence_time_validates_doppler_and_handles_edge_cases(self):
        for zero in (0, 0.0, np.int64(0), np.float64(0.0)):
            with self.subTest(zero=zero):
                value = coherence_time_s(zero)
                self.assertEqual(value, inf)
                self.assertIs(type(value), float)
        for pos in (10, 10.0, np.int64(10), np.float32(10.0), np.float64(10.0)):
            with self.subTest(pos=pos):
                value = coherence_time_s(pos)
                self.assertAlmostEqual(value, COHERENCE_TIME_FACTOR / 10.0)
                self.assertIs(type(value), float)
        for infinite in (inf, np.float64(inf)):
            with self.subTest(infinite=infinite):
                value = coherence_time_s(infinite)
                self.assertEqual(value, 0.0)
                self.assertIs(type(value), float)
        for bad in (
            -10.0, -0.001, -1, float("-inf"), float("nan"), np.float64("nan"),
            True, False, np.bool_(True), np.bool_(False), None, "10", 1 + 0j,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                coherence_time_s(bad)

    def test_ratio_ci95_rejects_nonpositive_slot_counts(self):
        for bits, slots in (([0, 0], [0, 0]), ([100, 0], [5, 0]), ([100, 100], [5, -1]), ([0], [0])):
            with self.subTest(bits=bits, slots=slots), self.assertRaises(ValueError):
                _ratio_ci95(bits, slots, 1.0)
        self.assertIsNone(_ratio_ci95([], [], 1.0))
        self.assertIsNone(_ratio_ci95([100], [5], 1.0))

    def test_unit_blocks_reproduce_the_independent_period_bootstrap(self):
        rng = np.random.default_rng(1)
        bits = rng.integers(0, 10_000, 50)
        slots = rng.integers(4, 7, 50)
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(50, size=(BOOTSTRAP_REPLICATES, 50))
        rates = bits[draws].sum(axis=1) / slots[draws].sum(axis=1)
        expected = np.quantile(rates, (0.025, 0.975)).tolist()
        np.testing.assert_allclose(_ratio_ci95(bits, slots, 1.0, 1), expected)

    def test_blocks_widen_the_interval_for_correlated_periods(self):
        # A slowly fading channel: payload follows a long-memory AR(1) process.
        rng = np.random.default_rng(4)
        state = np.zeros(300)
        for index in range(1, 300):
            state[index] = 0.95 * state[index - 1] + rng.standard_normal()
        bits = np.round(5_000 + 800 * state).astype(np.int64)
        slots = np.full(300, 5)
        iid_low, iid_high = _ratio_ci95(bits, slots, 1.0, 1)
        low, high = _ratio_ci95(bits, slots, 1.0, 20)
        self.assertGreater((high - low) / (iid_high - iid_low), 2.0)

    def test_point_records_the_block_length_from_coherence_time(self):
        clusters = [{"srs_slot_index": 5 * index, "num_slots": 5, "delivered_payload_bits": 1000 * (index % 3)}
                    for index in range(64)]
        point = {"slot_seconds": 0.0005, "thp_wall_clock_mbps": 1.0}
        # Each period lasts 2.5 ms. A 25 ms coherence time spans 10 periods.
        add_throughput_statistics(point, clusters, coherence_s=0.025)
        self.assertEqual(point["throughput_ci95_block_length"], 10)
        add_throughput_statistics(point, clusters)
        self.assertEqual(point["throughput_ci95_block_length"], 4)

    def test_channel_coherence_applies_only_to_continuous_builtin_fading(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "cdl_c_4t64r_codebooks.json")
        continuous = replace(cfg, adaptation=replace(cfg.adaptation, channel_evolution="continuous"))
        expected = COHERENCE_TIME_FACTOR / (
            cfg.channel.ue_speed_kmh / 3.6 * cfg.channel.carrier_frequency_ghz * 1e9 / speed_of_light
        )
        self.assertAlmostEqual(_channel_coherence_s(continuous), expected)
        self.assertAlmostEqual(
            _channel_coherence_s(replace(continuous, channel=replace(continuous.channel, kind="tdl"))), expected,
        )
        self.assertEqual(_channel_coherence_s(cfg), 0.0)
        self.assertEqual(
            _channel_coherence_s(replace(continuous, channel=replace(continuous.channel, kind="awgn"))), 0.0,
        )
        self.assertEqual(
            _channel_coherence_s(replace(continuous, channel=replace(continuous.channel, kind="custom"))), 0.0,
        )

    def test_matching_relative_slots_do_not_prove_the_same_channel_draw(self):
        from copy import deepcopy

        run = {
            "config": {"sweep": {"seed": 7}, "channel": {"profile": "C", "estimator": "ls"}},
            "metadata": {"adaptation": {"measurement_start_slot": 15, "srs_estimator": "real"},
                         "channel_fingerprints_sha256": {"warmup": "aaa", "measurement": "bbb"}},
            "points": [{"snr_db": -5., "slot_seconds": .0005, "thp_wall_clock_mbps": 1.,
                        "throughput_srs_clusters": [
                            {"srs_slot_index": i, "num_slots": 5, "delivered_payload_bits": 2500}
                            for i in (1, 6, 11, 16)
                        ]}],
        }
        field = "thp_wall_clock_mbps"
        for section, subkey, key, value in (
            ("config", "sweep", "seed", 8), ("config", "channel", "profile", "D"),
            ("metadata", "adaptation", "measurement_start_slot", 20),
            ("metadata", "channel_fingerprints_sha256", "measurement", "ccc"),
        ):
            other = deepcopy(run)
            other[section][subkey][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Cannot pair"):
                paired_throughput_differences({"a": run, "b": other}, field)

        # Ideal and noisy SRS hash different observations of the same physical channel.
        other = deepcopy(run)
        other["config"]["channel"]["estimator"] = "perfect"
        other["metadata"]["adaptation"]["srs_estimator"] = "perfect"
        other["metadata"]["channel_fingerprints_sha256"]["measurement"] = "ccc"
        row, = paired_throughput_differences({"a": run, "b": other}, field)
        self.assertEqual(row["difference_ci95_mbps"], [0., 0.])

    def test_paired_differences_reject_duplicate_and_unmatched_snr_points(self):
        p = {"snr_db": -5.}
        for points in ([p, p], [p, {"snr_db": -3.}]):
            with self.subTest(points=points), self.assertRaisesRegex(ValueError, "SNR"):
                paired_throughput_differences({"a": {"points": [p]}, "b": {"points": points}},
                                              "thp_wall_clock_mbps")

    def test_paired_throughput_differences_validates_throughput_field(self):
        def make_run(bits_per_cluster):
            clusters = [
                {"srs_slot_index": 5 * i, "num_slots": 5, "delivered_payload_bits": bits_per_cluster}
                for i in range(4)
            ]
            # 4 clusters * 5 slots = 20 total slots; 4 scheduled PUSCH slots; slot_seconds = 0.0005.
            wall = (4 * bits_per_cluster) / (20 * 0.0005 * 1e6)
            sched = (4 * bits_per_cluster) / (4 * 0.0005 * 1e6)
            duty = wall * 0.5
            return {
                "points": [{
                    "snr_db": 0.0,
                    "slot_seconds": 0.0005,
                    "ul_duty_cycle": 0.5,
                    "thp_wall_clock_mbps": wall,
                    "thp_including_srs_mbps": wall,
                    "thp_duty_cycle_mbps": duty,
                    "thp_scheduled_mbps": sched,
                    "throughput_srs_clusters": clusters,
                    "throughput_ci95_block_length": 1,
                }]
            }

        runs = {"a": make_run(10_000), "b": make_run(5_000)}
        for field, expected in (
            ("thp_wall_clock_mbps", 2.0),
            ("thp_including_srs_mbps", 2.0),
            ("thp_duty_cycle_mbps", 1.0),
        ):
            with self.subTest(field=field):
                row, = paired_throughput_differences(runs, field)
                self.assertAlmostEqual(row["difference_mbps"], expected)
                np.testing.assert_allclose(row["difference_ci95_mbps"], [expected, expected])

        for bad_field in ("thp_scheduled_mbps", "thp_peak_mbps", "bler", "", None):
            with self.subTest(bad_field=bad_field), self.assertRaises(ValueError):
                paired_throughput_differences(runs, bad_field)


class SeedAggregationTests(unittest.TestCase):
    def _runs(self, seed, offset):
        def run(name, scale):
            return {
                "config": {"sweep": {"seed": seed, "snr_db": [-10.0, 0.0]}, "variant": name},
                "metadata": {},
                "points": [{"snr_db": snr, "thp_wall_clock_mbps": scale * (base + offset),
                            "bler": 0.1, "tb_errors": 2, "num_tb": 20}
                           for snr, base in ((-10.0, 2.0), (0.0, 8.0))],
            }
        return {"a": run("a", 1.0), "b": run("b", 0.5)}

    def test_seed_aggregate_rejects_mixed_simulator_backends(self):
        from pusch_baseline.seed_aggregation import aggregate_seed_runs

        runs = {seed: self._runs(seed, 0.0) for seed in (1, 2)}
        for run in runs[1].values():
            run["metadata"] = {"tensorflow_version": "2.19.0", "sionna_version": "1.2.2"}
        for run in runs[2].values():
            run["metadata"] = {"backend": "pytorch", "sionna_version": "2.2.0"}
        with self.assertRaisesRegex(ValueError, "backend"):
            aggregate_seed_runs(runs)

    def test_seed_pairs_require_matching_physical_draws_within_each_seed(self):
        from pusch_baseline.seed_aggregation import aggregate_seed_runs

        runs = {seed: self._runs(seed, 0.0) for seed in (1, 2)}
        for seed, variants in runs.items():
            for run in variants.values():
                run["metadata"]["channel_fingerprints_sha256"] = {"measurement": f"draw-{seed}"}
        self.assertEqual(len(aggregate_seed_runs(runs)["paired_differences"]), 2)
        runs[2]["b"]["metadata"]["channel_fingerprints_sha256"]["measurement"] = "other"
        with self.assertRaisesRegex(ValueError, "fingerprints differ"):
            aggregate_seed_runs(runs)
        # Perfect and noisy SRS observations legitimately have different digests.
        for variants in runs.values():
            variants["b"]["config"]["adaptation"] = {"srs_estimator": "perfect"}
        self.assertEqual(len(aggregate_seed_runs(runs)["paired_differences"]), 2)
        runs[2]["b"]["metadata"]["adaptation"] = {"measurement_start_slot": 5}
        with self.assertRaisesRegex(ValueError, "measurement_start_slot"):
            aggregate_seed_runs(runs)

    def test_aggregation_checks_tb_budget_and_early_stop_conditions(self):
        from pusch_baseline.seed_aggregation import aggregate_seed_runs

        run = self._runs(7, 0.0)["a"]
        sweep = run["config"]["sweep"]
        sweep["num_tb_per_snr"] = 40
        with self.assertRaisesRegex(ValueError, "num_tb"):
            aggregate_seed_runs({7: {"single": run}})
        sweep.update(target_block_errors=2, min_tb_per_snr=20)
        self.assertEqual(aggregate_seed_runs({7: {"single": run}})["points"][0]["pooled_num_tb"], 20)
        for change in ({"target_block_errors": 3}, {"min_tb_per_snr": 21}, {"num_tb_per_snr": 19}):
            original = sweep.copy()
            sweep.update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "num_tb"):
                aggregate_seed_runs({7: {"single": run}})
            sweep.update(original)

    def test_archived_aligned_measurements_use_the_recorded_window(self):
        from pusch_baseline.seed_aggregation import aggregate_seed_runs

        runs = {seed: self._runs(seed, 0.0) for seed in (1, 2)}
        for variants in runs.values():
            for run in variants.values():
                run["config"]["sweep"]["num_tb_per_snr"] = 40
                run["metadata"]["aligned_reanalysis"] = {"warmup_tb": 30, "measurement_tb": 20}
        self.assertEqual(aggregate_seed_runs(runs)["points"][0]["pooled_num_tb"], 40)
        for window in ({"warmup_tb": 31, "measurement_tb": 20}, {"warmup_tb": 30, "measurement_tb": 10}, {}):
            runs[2]["a"]["metadata"]["aligned_reanalysis"] = window
            with self.subTest(window=window), self.assertRaisesRegex(ValueError, "window"):
                aggregate_seed_runs(runs)
        runs[2]["a"]["metadata"]["aligned_reanalysis"] = {"warmup_tb": 30, "measurement_tb": 20}
        runs[2]["a"]["metadata"]["source_channel_fingerprints_sha256"] = {"measurement": "other"}
        with self.assertRaisesRegex(ValueError, "fingerprints differ"):
            aggregate_seed_runs(runs)

    def test_mean_interval_and_paired_differences_over_seeds(self):
        from pusch_baseline.seed_aggregation import aggregate_seed_runs

        summary = aggregate_seed_runs({seed: self._runs(seed, offset)
                                       for seed, offset in ((1, 0.0), (2, 1.0), (3, -1.0))})
        self.assertEqual(summary["seeds"], [1, 2, 3])
        row = next(r for r in summary["points"] if r["variant"] == "a" and r["snr_db"] == -10.0)
        half = student_t.ppf(0.975, 2) * 1.0 / sqrt(3)
        self.assertAlmostEqual(row["throughput_mean_mbps"], 2.0)
        np.testing.assert_allclose(row["throughput_ci95_mbps"], [2.0 - half, 2.0 + half])
        self.assertEqual((row["pooled_bler"], row["pooled_num_tb"]), (0.1, 60))
        diff = next(d for d in summary["paired_differences"] if d["snr_db"] == 0.0)
        self.assertEqual((diff["variant_a"], diff["variant_b"]), ("a", "b"))
        self.assertAlmostEqual(diff["difference_mean_mbps"], 4.0)
        np.testing.assert_allclose(diff["per_seed_difference_mbps"], [4.0, 4.5, 3.5])

    def test_directories_aggregate_and_reject_other_differences(self):
        from pusch_baseline.seed_aggregation import aggregate_directories

        with TemporaryDirectory() as temp:
            dirs = []
            for seed, offset in ((7, 0.0), (8, 2.0)):
                directory = Path(temp) / f"seed_{seed}"
                directory.mkdir()
                (directory / "summary.json").write_text(json.dumps({"runs": self._runs(seed, offset)}))
                dirs.append(directory)
            out = aggregate_directories(dirs, Path(temp) / "aggregate")
            self.assertEqual({p.name for p in out.iterdir()},
                             {"summary.json", "results.csv", "paired_differences.csv", "THP_vs_SNR_seed_mean.png"})
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["seeds"], [7, 8])

            changed = self._runs(9, 0.0)
            changed["a"]["config"]["variant"] = "other"
            bad = Path(temp) / "seed_9"
            bad.mkdir()
            (bad / "summary.json").write_text(json.dumps({"runs": changed}))
            with self.assertRaisesRegex(ValueError, "more than the channel seed"):
                aggregate_directories([dirs[0], bad], Path(temp) / "bad_aggregate")

    def test_runner_writes_each_seed_and_the_aggregate(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from run_uplink import main

        config = Path(__file__).resolve().parents[1] / "configs" / "awgn_siso.json"
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            out = Path(temp) / "run"
            code = main(["--single", "--config", str(config), "--snr=0,8", "--num-tb", "4",
                         "--seeds", "3,5", "--output-dir", str(out)])
            self.assertEqual(code, 0)
            self.assertEqual({p.name for p in out.iterdir()}, {"seed_3", "seed_5", "aggregate"})
            summary = json.loads((out / "aggregate" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["seeds"], [3, 5])
            self.assertEqual(len(summary["points"]), 2)


if __name__ == "__main__":
    unittest.main()
