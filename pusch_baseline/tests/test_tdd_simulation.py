"""End-to-end checks for SRS and PUSCH on a TDD slot timeline."""

from dataclasses import replace
from math import isfinite
import unittest
from unittest.mock import patch

from pusch_baseline import SimulationConfig, simulate
from pusch_baseline.adaptive_simulation import sounding_epochs
from pusch_baseline.config import AdaptationSettings, OllaSettings


class TddSimulationTests(unittest.TestCase):
    def setUp(self):
        base = SimulationConfig()
        self.config = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=8),
            pusch=replace(base.pusch, num_antenna_ports=4, precoding="codebook"),
            channel=replace(base.channel, kind="custom", normalize=False, estimator="perfect"),
            adaptation=AdaptationSettings(
                tdd_pattern="DSUDD",
                srs_start_symbol=10,
                srs_period_slots=5,
                rank_tpmi_candidates=((1, 0), (1, 3)),
                mcs_thresholds_db=((5, 2.0),),
            ),
            sweep=replace(base.sweep, snr_db=(30.0,), num_tb_per_snr=5, seed=144),
        )

    def test_streaming_epochs_handle_empty_and_invalid_tb_budgets(self):
        for pattern in ("DSUDD", None):
            settings = replace(self.config.adaptation, tdd_pattern=pattern)
            self.assertIsNone(next(sounding_epochs(settings, 0), None))
            for budget in (-1, 1.5, True):
                with self.subTest(pattern=pattern, budget=budget), self.assertRaisesRegex(ValueError, "tb_limit"):
                    next(sounding_epochs(settings, budget), None)

    def test_streaming_epochs_reject_invalid_schedules_before_scanning_slots(self):
        for pattern in ("DDUDD", "DSDDD", "DSXUU", "", 42):
            settings = replace(self.config.adaptation, tdd_pattern=pattern)
            # Bound the search in case the missing-S regression returns.
            with self.subTest(pattern=pattern), patch(
                "pusch_baseline.adaptive_simulation.count", return_value=range(20),
            ), self.assertRaisesRegex(ValueError, "tdd_pattern"):
                next(sounding_epochs(settings, 1), None)
        for pattern, period in (("DSUDD", 0), ("SU", -1), ("SU", True), ("SU", 1.5),
                                (None, 1), (None, 3)):
            settings = replace(self.config.adaptation, tdd_pattern=pattern, srs_period_slots=period)
            with self.subTest(pattern=pattern, period=period), self.assertRaisesRegex(ValueError, "srs_period_slots"):
                next(sounding_epochs(settings, 1), None)

    def test_tdd_counts_elapsed_slots_and_indicates_codeword_after_each_srs(self):
        import torch

        cir_lengths = []

        def factory(_config, grid):
            self.assertEqual(grid.num_ofdm_symbols, 14)

            def cir(batch_size, num_time_steps, sampling_frequency):
                self.assertEqual(batch_size, 1)
                self.assertEqual(sampling_frequency, 14 / _config.slot_duration_s)
                # Native four-port rank-one TPMI 0 and 3 select ports 0 and 3.
                active_port = 0 if len(cir_lengths) % 2 == 0 else 3
                cir_lengths.append(num_time_steps)
                port = torch.eye(4, dtype=torch.complex64)[active_port]
                slot = torch.arange(num_time_steps) // 14
                # During sounding all four ports share the four-symbol SRS resource (10..13).
                symbol = torch.arange(num_time_steps) % 14
                sounding = (slot == 0) & (symbol >= 10)
                gain = (sounding | (slot == 1) | (slot == 6)).to(torch.complex64)
                gains = torch.reshape(port[:, None] * gain, (1, 1, 1, 1, 4, 1, num_time_steps))
                return gains, torch.zeros((1, 1, 1, 1))

            return cir

        result = simulate(self.config, channel_model_factory=factory)
        point, = result["points"]

        # srs_period_slots=5 sounds every S slot of DSUDD, once per 5-slot period.
        indicated = point["srs_grants"]
        self.assertEqual([grant["slot_index"] for grant in indicated], [1, 6, 11, 16, 21])
        self.assertEqual([grant["tpmi"] for grant in indicated], [0, 3, 0, 3, 0])
        self.assertTrue(all(isfinite(grant["effective_sinr_db"]) for grant in indicated))
        self.assertEqual((point["num_tb"], point["num_srs_slots"], point["num_slots"]),
                         (5, 5, 25))
        self.assertEqual(point["num_idle_slots"], 15)
        self.assertEqual(point["tb_errors"], 0)
        self.assertEqual({grant["tpmi"]: grant["num_tb"] for grant in point["grant_counts"]},
                         {0: 3, 3: 2})
        self.assertAlmostEqual(point["thp_including_srs_mbps"],
                               point["thp_scheduled_mbps"] * 5 / 25)
        self.assertEqual(point["thp_wall_clock_mbps"], point["thp_including_srs_mbps"])
        clusters = point["throughput_srs_clusters"]
        self.assertEqual([cluster["srs_slot_index"] for cluster in clusters], [1, 6, 11, 16, 21])
        self.assertEqual([cluster["num_slots"] for cluster in clusters], [5, 5, 5, 5, 5])
        self.assertEqual(sum(cluster["delivered_payload_bits"] for cluster in clusters),
                         point["delivered_payload_bits"])
        self.assertEqual(point["throughput_ci95_num_clusters"], 5)
        low, high = point["throughput_ci95_mbps"]
        self.assertAlmostEqual(low, point["thp_wall_clock_mbps"])
        self.assertAlmostEqual(high, point["thp_wall_clock_mbps"])
        self.assertEqual(cir_lengths, [28] * 5)
        self.assertEqual(result["metadata"]["adaptation"]["srs_sounded_prbs"], 8)
        self.assertEqual(result["metadata"]["adaptation"]["srs_symbols"], (10, 11, 12, 13))
        self.assertEqual(result["metadata"]["adaptation"]["srs_cyclic_shifts"], (0, 2, 4, 6))
        self.assertEqual(result["metadata"]["adaptation"]["srs_power_per_active_re"], 1.0)
        self.assertEqual(result["metadata"]["adaptation"]["srs_power_per_port_active_re"], 0.25)
        self.assertEqual(result["metadata"]["adaptation"]["srs_estimator"], "real")

    def test_ideal_srs_estimator_uses_noiseless_full_band_sounding(self):
        import torch

        ideal_cfg = replace(
            self.config,
            adaptation=replace(self.config.adaptation, srs_estimator="perfect"),
            sweep=replace(self.config.sweep, snr_db=(-30.0,), num_tb_per_snr=2),
        )

        def factory(_config, _grid):
            def cir(batch_size, num_time_steps, _sampling_frequency):
                port = torch.eye(4, dtype=torch.complex64)[3]
                gains = torch.broadcast_to(
                    torch.reshape(port, (1, 1, 1, 1, 4, 1, 1)),
                    (batch_size, 1, 1, 1, 4, 1, num_time_steps),
                )
                return gains, torch.zeros((batch_size, 1, 1, 1))

            return cir

        result = simulate(ideal_cfg, channel_model_factory=factory)
        point, = result["points"]
        self.assertEqual(result["metadata"]["adaptation"]["srs_estimator"], "perfect")
        # Two TBs on DSUDD with a 5-slot period use two SRS epochs.
        self.assertEqual([grant["tpmi"] for grant in point["srs_grants"]], [3, 3])

    def test_measurement_follows_physical_tdd_phase_after_warmup(self):
        import torch

        for pattern, period, expected_srs, expected_data, expected_slots, expected_clusters in (
            ("DSUDDDSUUD", 5, [6, 11, 16], [7, 8, 12, 17, 18], 15, [5, 5, 5]),
            ("DSUUDDDSUU", 4, [7, 11, 17], [8, 9, 12, 13, 18], 13, [4, 6, 3]),
        ):
            with self.subTest(pattern=pattern):
                cfg = replace(self.config, adaptation=replace(
                    self.config.adaptation, tdd_pattern=pattern, srs_period_slots=period,
                    channel_evolution="continuous", srs_estimator="perfect", mcs_indices=(5,),
                    olla=OllaSettings(warmup_tb=1, window_tb=1),
                ))

                def factory(_cfg, _grid):
                    def cir(_batch, steps, _rate):
                        # A PUSCH sent on D sees a complete outage.
                        slot = torch.arange(steps) // 14 % len(pattern)
                        gain = torch.tensor([float(kind != "D") for kind in pattern])[slot]
                        gains = torch.reshape(gain.to(torch.complex64), (1, 1, 1, 1, 1, 1, steps))
                        return torch.tile(gains, (1, 1, 1, 1, 4, 1, 1)), torch.zeros((1, 1, 1, 1))

                    return cir

                result = simulate(cfg, channel_model_factory=factory)
                point, = result["points"]
                start = result["metadata"]["adaptation"]["measurement_start_slot"]
                self.assertEqual([start + g["slot_index"] for g in point["srs_grants"]], expected_srs)
                self.assertEqual([start + t["slot_index"] for t in point["mcs_trace"]], expected_data)
                self.assertEqual(point["tb_errors"], 0)
                self.assertEqual(point["num_slots"], expected_slots)
                self.assertEqual([c["num_slots"] for c in point["throughput_srs_clusters"]], expected_clusters)
                self.assertEqual(sum(c["num_slots"] for c in point["throughput_srs_clusters"]), point["num_slots"])

    def test_warmup_handoff_skips_unscheduled_warmup_u_slots(self):
        import torch

        cases = (
            ("DDDSUUSUU", 3, (1, 2), 4, 6, [6, 12], [7, 8, 13, 14], 9, [6, 3]),
            ("UUDS", 4, (3, 4), 4, 10, [11, 15], [12, 13, 16, 17], 8, [4, 4]),
            ("DSUDD", 10, (1, 2), 4, 10, [11, 21], [12, 17, 22, 27], 20, [10, 10]),
        )
        for pattern, period, warmup_tbs, num_tb, exp_start, exp_srs, exp_data, exp_slots, exp_clusters in cases:
            throughputs = []
            for warmup_tb in warmup_tbs:
                with self.subTest(pattern=pattern, period=period, warmup_tb=warmup_tb):
                    cfg = replace(
                        self.config,
                        sweep=replace(self.config.sweep, num_tb_per_snr=num_tb),
                        adaptation=replace(
                            self.config.adaptation,
                            tdd_pattern=pattern,
                            srs_period_slots=period,
                            channel_evolution="continuous",
                            srs_estimator="perfect",
                            mcs_indices=(5,),
                            olla=OllaSettings(control="mcs_index", warmup_tb=warmup_tb, window_tb=1),
                        ),
                    )

                    def factory(_cfg, _grid, pat=pattern):
                        def cir(_batch, steps, _rate):
                            slot = torch.arange(steps) // 14 % len(pat)
                            gain = torch.tensor([float(kind != "D") for kind in pat])[slot]
                            gains = torch.reshape(gain.to(torch.complex64), (1, 1, 1, 1, 1, 1, steps))
                            return torch.tile(gains, (1, 1, 1, 1, 4, 1, 1)), torch.zeros((1, 1, 1, 1))

                        return cir

                    result = simulate(cfg, channel_model_factory=factory)
                    point, = result["points"]
                    start = result["metadata"]["adaptation"]["measurement_start_slot"]
                    self.assertEqual(start, exp_start)
                    self.assertEqual([start + g["slot_index"] for g in point["srs_grants"]], exp_srs)
                    self.assertEqual([start + t["slot_index"] for t in point["mcs_trace"]], exp_data)
                    self.assertTrue(all(pattern[slot % len(pattern)] != "U" for slot in range(start, exp_srs[0])))
                    self.assertEqual(point["tb_errors"], 0)
                    self.assertEqual(point["num_slots"], exp_slots)
                    self.assertEqual([c["num_slots"] for c in point["throughput_srs_clusters"]], exp_clusters)
                    self.assertEqual(sum(c["num_slots"] for c in point["throughput_srs_clusters"]), point["num_slots"])
                    throughputs.append(point["thp_wall_clock_mbps"])
            self.assertAlmostEqual(throughputs[0], throughputs[1])

    def test_tdd_validation_rejects_missing_slots_partial_band_or_double_duty(self):
        config = self.config
        config.validate()
        invalid = {
            "missing S": replace(config, adaptation=replace(config.adaptation, tdd_pattern="DDUDD")),
            "missing U": replace(config, adaptation=replace(config.adaptation, tdd_pattern="DSDDD")),
            "partial band": replace(config, carrier=replace(config.carrier, n_size_grid=51)),
            "double duty": replace(config, sweep=replace(config.sweep, ul_duty_cycle=0.5)),
            "two ports": replace(config, pusch=replace(config.pusch, num_antenna_ports=2)),
            "SRS overlaps slot end": replace(config, adaptation=replace(config.adaptation, srs_start_symbol=11)),
        }
        for case, candidate in invalid.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                candidate.validate()
