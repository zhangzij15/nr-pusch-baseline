"""Check physical replay and normalized SRS-selected precoders in a tiny bank."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pusch_baseline import load_config
from pusch_baseline.mcs_waterfall_channel import write_channel_bank


class McsWaterfallChannelTests(unittest.TestCase):
    def test_deferred_weights_match_eager_weights_and_are_shared_on_demand(self):
        from pusch_baseline.mcs_waterfall_channel import WaterfallWeights

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
            adaptation=replace(cfg.adaptation, srs_period_slots=10, channel_evolution="continuous"),
        )
        snrs = [-12.0, -3.0, -20.0]
        for srs_estimator in ("real", "perfect"):
            with self.subTest(srs_estimator=srs_estimator), TemporaryDirectory() as temp:
                scenario = replace(cfg, adaptation=replace(cfg.adaptation, srs_estimator=srs_estimator))
                eager_dir = Path(temp) / "eager"
                deferred_dir = Path(temp) / "deferred"
                eager = write_channel_bank(scenario, snrs, 3, eager_dir)
                deferred = write_channel_bank(scenario, snrs, 3, deferred_dir, defer_weights=True)
                self.assertEqual(eager, deferred)
                self.assertFalse((deferred_dir / "weights.npy").exists())
                np.testing.assert_array_equal(np.load(eager_dir / "channel.npy"), np.load(deferred_dir / "channel.npy"))
                np.testing.assert_array_equal(np.load(eager_dir / "slots.npy"), np.load(deferred_dir / "slots.npy"))

                weights = WaterfallWeights(scenario, deferred_dir, deferred)
                expected = np.load(eager_dir / "weights.npy")
                np.testing.assert_array_equal(weights[2], expected[2])
                np.testing.assert_array_equal(weights[0], expected[0])
                del weights
                self.assertEqual({p.name for p in deferred_dir.glob("weights_*.npy")},
                                 {"weights_0.npy", "weights_2.npy"})

                with patch("pusch_baseline.mcs_waterfall_channel.select_grants",
                           side_effect=AssertionError("Cached weights should not be rescored")):
                    weights = WaterfallWeights(scenario, deferred_dir, deferred)
                    np.testing.assert_array_equal(weights[2], expected[2])
                    np.testing.assert_array_equal(weights[0], expected[0])
                    del weights

    def test_short_grants_decode_from_a_full_slot_channel_bank(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
        )
        with TemporaryDirectory() as temp:
            bank = write_channel_bank(cfg, [30.0], 2, Path(temp))
            self.assertEqual(bank["shape"][-2], 14)
            for length in (7, 10):
                with self.subTest(length=length):
                    short = replace(cfg, pusch=replace(cfg.pusch, symbol_allocation=(0, length)))
                    point, = simulate_mcs_curve(short, temp, 5, 2, snr_points=[30.0])
                    self.assertEqual((point["num_tb"], point["tb_errors"]), (2, 0))

    def test_reordering_snr_preserves_channels_and_reorders_srs_weights(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks_long.json"
        cfg = load_config(config_path)
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, bs_panel=replace(cfg.channel.bs_panel, rows=2, cols=2)),
        )
        with TemporaryDirectory() as temp:
            first = Path(temp) / "first"
            second = Path(temp) / "second"
            write_channel_bank(cfg, [-12, -6], 4, first)
            write_channel_bank(cfg, [-6, -12], 4, second)
            meta = json.loads((first / "bank.json").read_text(encoding="utf-8"))
            other_meta = json.loads((second / "bank.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["snrs"], [-12, -6])
            self.assertEqual(meta["num_tb"], 4)
            self.assertEqual(meta["physical_sha256"], other_meta["physical_sha256"])
            channel = np.load(first / "channel.npy")
            self.assertEqual(channel.shape, (4, 4, 4, 14, 48))
            np.testing.assert_array_equal(channel, np.load(second / "channel.npy"))
            np.testing.assert_array_equal(np.load(first / "slots.npy"), [2, 7, 12, 17])
            weights = np.load(first / "weights.npy")
            self.assertEqual(weights.shape, (2, 4, 4))
            np.testing.assert_array_equal(weights, np.load(second / "weights.npy")[::-1])
            np.testing.assert_allclose(np.sum(np.abs(weights)**2, axis=-1), 1.0, atol=1e-7)

    def test_precoder_is_held_for_every_pusch_slot_of_one_srs_epoch(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks_long.json"
        cfg = load_config(config_path)
        # A 10-slot period on DSUDD serves two U slots (2 and 7) per SRS.
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, bs_panel=replace(cfg.channel.bs_panel, rows=2, cols=2)),
            adaptation=replace(cfg.adaptation, srs_period_slots=10),
        )
        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, [-12, -6], 4, Path(temp))
            np.testing.assert_array_equal(np.load(Path(temp) / "slots.npy"), [2, 7, 12, 17])
            weights = np.load(Path(temp) / "weights.npy")
            np.testing.assert_array_equal(weights[:, :1], weights[:, 1:2])
            np.testing.assert_array_equal(weights[:, 2:3], weights[:, 3:4])

    def test_power_mode_uses_paired_channel_with_the_same_sampled_yaws(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks_long.json"
        cfg = load_config(config_path)
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, ue_yaw_offsets_deg=(0, 90, 180, 270),
                            bs_panel=replace(cfg.channel.bs_panel, rows=2, cols=2)),
        )
        with TemporaryDirectory() as temp:
            full_dir = Path(temp) / "full"
            capped_dir = Path(temp) / "capped"
            full = write_channel_bank(cfg, [-12], 4, full_dir)
            capped_cfg = replace(cfg, adaptation=replace(cfg.adaptation, tx_power_mode="per_port"))
            capped = write_channel_bank(capped_cfg, [-12], 4, capped_dir, defer_weights=True)
            self.assertEqual(capped["srs_power_per_active_re"], 1.0)
            self.assertEqual(full["physical_sha256"], capped["physical_sha256"])
            power_by_port = np.abs(np.load(capped_dir / "weights.npy"))**2
            np.testing.assert_allclose(np.max(power_by_port, axis=-1), 0.25, atol=1e-7)
            self.assertAlmostEqual(capped["mean_data_re_tx_power"], np.sum(power_by_port, axis=-1).mean())

    def test_ideal_srs_bank_selects_noise_free_precoders_on_the_same_channels(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks_long.json"
        cfg = load_config(config_path)
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, bs_panel=replace(cfg.channel.bs_panel, rows=2, cols=2)),
        )
        with TemporaryDirectory() as temp:
            real_dir = Path(temp) / "real"
            ideal_dir = Path(temp) / "ideal"
            real = write_channel_bank(cfg, [-30, 10], 4, real_dir)
            ideal_cfg = replace(cfg, adaptation=replace(cfg.adaptation, srs_estimator="perfect"))
            ideal = write_channel_bank(ideal_cfg, [-30, 10], 4, ideal_dir)
            self.assertEqual((real["srs_estimator"], ideal["srs_estimator"]), ("real", "perfect"))
            np.testing.assert_array_equal(np.load(real_dir / "channel.npy"), np.load(ideal_dir / "channel.npy"))
            # Noise-free sounding picks the same precoder at every SNR.
            weights = np.load(ideal_dir / "weights.npy")
            np.testing.assert_array_equal(weights[0], weights[1])

    def test_configured_rank_one_tpmi_subset_restricts_selected_precoders(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks_long.json"
        cfg = load_config(config_path)
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, bs_panel=replace(cfg.channel.bs_panel, rows=2, cols=2)),
            adaptation=replace(cfg.adaptation, rank_tpmi_candidates=((1, 0), (1, 1), (1, 2), (1, 3))),
        )
        with TemporaryDirectory() as temp:
            meta = write_channel_bank(cfg, [-12, 0], 4, Path(temp) / "noncoherent")
            self.assertEqual(meta["num_tpmi_candidates"], 4)
            self.assertEqual(meta["tpmi_candidates"], [0, 1, 2, 3])
            weights = np.load(Path(temp) / "noncoherent" / "weights.npy")
            # Non-coherent Rank-1 TPMIs 0..3 activate exactly one TX port per slot.
            active_ports = np.count_nonzero(np.abs(weights) > 0, axis=-1)
            np.testing.assert_array_equal(active_ports, 1)

            rank2_cfg = replace(
                cfg,
                channel=replace(cfg.channel, estimator="ls"),
                adaptation=replace(cfg.adaptation, rank_tpmi_candidates=((1, 0), (2, 0))),
            )
            with self.assertRaises(ValueError):
                write_channel_bank(rank2_cfg, [-12], 2, Path(temp) / "rank2")

    def test_waterfall_pairs_noise_and_payload_across_mcs_and_batch_size(self):
        from pusch_baseline.link import PuschLink
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
            sweep=replace(cfg.sweep, seed=77),
        )
        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, [-6.0], 5, Path(temp))
            p_b1, = simulate_mcs_curve(cfg, temp, 5, 1, snr_points=[-6.0])
            p_b4, = simulate_mcs_curve(cfg, temp, 5, 4, snr_points=[-6.0])
            self.assertEqual(p_b1, p_b4)

            captured = {}
            from pusch_baseline import paired_inputs

            orig = paired_inputs.paired_pusch_inputs

            def spy(seed, tb_indices, tb_size_bits, noise_tail_shape, real_dtype, device):
                payload, noise = orig(seed, tb_indices, tb_size_bits, noise_tail_shape, real_dtype, device)
                captured.setdefault(tb_size_bits, []).append((payload.cpu().numpy().copy(), noise.cpu().numpy().copy()))
                return payload, noise

            with patch.object(paired_inputs, "paired_pusch_inputs", spy):
                simulate_mcs_curve(cfg, temp, 0, 5, snr_points=[-6.0])
                simulate_mcs_curve(cfg, temp, 14, 5, snr_points=[-6.0])
            sizes = sorted(captured)
            self.assertEqual(len(sizes), 2)
            small_batches, large_batches = captured[sizes[0]], captured[sizes[1]]
            self.assertEqual(len(small_batches), len(large_batches))
            for (bits_s, noise_s), (bits_l, noise_l) in zip(small_batches, large_batches, strict=True):
                np.testing.assert_array_equal(noise_s, noise_l)
                np.testing.assert_array_equal(bits_s, bits_l[..., :bits_s.shape[-1]])

    def test_waterfall_snr_grid_rejects_invalid_steps(self):
        from pusch_baseline.mcs_waterfall import WATERFALL_SNRS, waterfall_snr_grid

        self.assertEqual(waterfall_snr_grid(1), WATERFALL_SNRS)
        self.assertEqual(len(waterfall_snr_grid(0.5)), 97)
        self.assertEqual(len(waterfall_snr_grid(2**-6)), 48 * 64 + 1)
        for bad in (2.0, float("inf"), float("-inf"), float("nan"), 1e10, True, False, 0.0, -0.5, 0.3, 2**-7):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                waterfall_snr_grid(bad)

    def test_adaptive_curve_handles_non_overlapping_and_sparse_banks_and_validates_inputs(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
        )
        for bank_snrs, mcs in (
            ((-20, -19, -18, -17, -16), 27),
            ((0, 1, 2, 3, 4), 0),
            ((-20.5, -15.5, -10.5), 14),
            ((5.0,), 5),
        ):
            with self.subTest(bank_snrs=bank_snrs, mcs=mcs), TemporaryDirectory() as temp:
                write_channel_bank(cfg, bank_snrs, 2, Path(temp), defer_weights=True)
                points = simulate_mcs_curve(cfg, temp, mcs, 2)
                self.assertTrue(points)
                self.assertTrue({p["snr_db"] for p in points}.issubset(set(bank_snrs)))

        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, [-10.0, 0.0], 2, Path(temp), defer_weights=True)
            for bad_batch in (0, -1, True):
                with self.subTest(bad_batch=bad_batch), self.assertRaises(ValueError):
                    simulate_mcs_curve(cfg, temp, 5, bad_batch, snr_points=[-10.0])
            for bad_step in (0.0, -1.0, float("nan"), float("inf"), True):
                with self.subTest(bad_step=bad_step), self.assertRaises(ValueError):
                    simulate_mcs_curve(cfg, temp, 5, 2, min_snr_step=bad_step)

    def test_checkpoint_validation_and_memmap_cleanup_on_errors(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve
        from pusch_baseline.mcs_waterfall_channel import WaterfallWeights

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
        )
        # Failing mid-write must close memmaps so TemporaryDirectory cleanup does not mask the error.
        with self.assertRaisesRegex(RuntimeError, "injected progress failure"):
            with TemporaryDirectory() as temp:
                def fail_progress(_done, _total):
                    raise RuntimeError("injected progress failure")

                write_channel_bank(cfg, [-20.0, 0.0], 2, Path(temp), defer_weights=True, on_progress=fail_progress)

        with TemporaryDirectory() as temp:
            bank = write_channel_bank(cfg, [-20.0, 0.0], 2, Path(temp), defer_weights=True)
            with WaterfallWeights(cfg, temp, bank) as weights:
                self.assertEqual(weights[0].shape, (2, 4))
            valid, = simulate_mcs_curve(cfg, temp, 0, 2, snr_points=[-20.0])
            resumed, = simulate_mcs_curve(cfg, temp, 0, 2, snr_points=[-20.0], completed_points=[valid])
            self.assertEqual(resumed, valid)

            bad_checkpoints = [
                [valid, valid],  # duplicate SNR
                [{**valid, "mcs_index": False}],  # bool-as-int
                [{**valid, "tb_errors": -1, "bler": -0.5}],  # negative errors
                [{**valid, "tb_errors": 3, "bler": 1.5}],  # errors > num_tb
                [{**valid, "tb_errors": False, "bler": 0.0}],  # bool tb_errors
                [{**valid, "qam_bits_per_symbol": 6}],  # wrong modulation
                [{**valid, "target_coderate": 0.5}],  # wrong code rate
                [{**valid, "snr_db": True}],  # bool snr_db
            ]
            for bad in bad_checkpoints:
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Measured checkpoint"):
                    simulate_mcs_curve(cfg, temp, 0, 2, snr_points=[-20.0], completed_points=bad)

        # Uncaught checkpoint ValueError propagating out of TemporaryDirectory must not become PermissionError.
        with self.assertRaisesRegex(ValueError, "Measured checkpoint"):
            with TemporaryDirectory() as temp:
                write_channel_bank(cfg, [-20.0, 0.0], 2, Path(temp), defer_weights=True)
                simulate_mcs_curve(
                    cfg, temp, 0, 2, snr_points=[-20.0],
                    completed_points=[{"snr_db": -20.0, "mcs_index": 99, "num_tb": 2,
                                       "tb_size_bits": 1, "tb_errors": 0, "bler": 0.0}],
                )
