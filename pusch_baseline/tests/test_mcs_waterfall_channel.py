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
    def test_weight_readers_reject_another_srs_configuration_before_cache_use(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve
        from pusch_baseline.mcs_waterfall_channel import WaterfallWeights

        base = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=4),
                      channel=replace(base.channel, kind="tdl", num_rx_ant=2),
                      adaptation=replace(base.adaptation, rank_tpmi_candidates=((1, 0),)))
        wrong_tpmi = replace(cfg, adaptation=replace(cfg.adaptation, rank_tpmi_candidates=((1, 3),)))
        for deferred in (True, False):
            with self.subTest(deferred=deferred), TemporaryDirectory() as temp:
                directory = Path(temp)
                bank = write_channel_bank(cfg, [-2.0, 0.0], 1, directory, defer_weights=deferred)
                with self.assertRaisesRegex(ValueError, "TPMI"):
                    simulate_mcs_curve(wrong_tpmi, directory, 5, 1, snr_points=[-2.0])
                self.assertFalse((directory / "weights_0.npy").exists())
                with WaterfallWeights(cfg, directory, bank) as weights:
                    np.testing.assert_array_equal(weights[0], [[1, 0, 0, 0]])
                for change in ({"srs_sequence_id": 2}, {"srs_start_symbol": 9},
                               {"srs_estimator": "perfect"}, {"tx_power_mode": "per_port"}):
                    other = replace(cfg, adaptation=replace(cfg.adaptation, **change))
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, next(iter(change))):
                        WaterfallWeights(other, directory, bank)

                if deferred:
                    # A legacy bank may contain wrong weights from a former reader.
                    legacy = {k: v for k, v in bank.items() if k not in ("srs_sequence_id", "srs_start_symbol")}
                    np.save(directory / "weights_0.npy", np.array([[0, 0, 0, 1]], dtype=np.complex64))
                    with WaterfallWeights(cfg, directory, legacy) as weights:
                        np.testing.assert_array_equal(weights[0], [[1, 0, 0, 0]])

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
                np.testing.assert_array_equal(np.load(eager_dir / "abs_slots.npy"), np.load(deferred_dir / "abs_slots.npy"))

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
            np.testing.assert_array_equal(np.load(first / "abs_slots.npy"), [2, 7, 12, 17])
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
            orig_count = PuschLink.count_block_errors

            def spy(self_link, batch_size, no, *, channel_response=None, payload=None,
                    standard_noise=None, noiseless_signal=None, tx_grid=None):
                captured.setdefault(self_link.tb_size_bits, []).append(
                    (payload.cpu().numpy().copy(), standard_noise.cpu().numpy().copy())
                )
                return orig_count(
                    self_link, batch_size, no, channel_response=channel_response,
                    payload=payload, standard_noise=standard_noise, noiseless_signal=noiseless_signal,
                    tx_grid=tx_grid,
                )

            with patch.object(PuschLink, "count_block_errors", spy):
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

    def test_checkpoints_require_matching_receiver_seed_bank_and_measurement(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(cfg, carrier=replace(cfg.carrier, n_size_grid=4),
                      channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"))
        alternate = replace(cfg, sweep=replace(cfg.sweep, seed=cfg.sweep.seed + 1))
        ls = replace(cfg, channel=replace(cfg.channel, estimator="ls"))
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            write_channel_bank(cfg, [-5.0], 2, first)
            write_channel_bank(alternate, [-5.0], 2, second)
            point, = simulate_mcs_curve(cfg, first, 5, 2, snr_points=[-5.0])
            changed = (point["tb_errors"] + 1) % 3
            for label, config, bank, checkpoint in (
                ("receiver", ls, first, point),
                ("seed", alternate, first, point),
                ("bank", cfg, second, point),
                ("unsigned", cfg, first, {k: v for k, v in point.items() if k != "checkpoint_sha256"}),
                ("altered", cfg, first, {**point, "tb_errors": changed, "bler": changed / 2}),
            ):
                with self.subTest(label=label), self.assertRaisesRegex(ValueError, "Measured checkpoint"):
                    simulate_mcs_curve(config, bank, 5, 2, snr_points=[-5.0], completed_points=[checkpoint])
            # Same bank metadata and physical CFR, different DM-RS slot sequence.
            slots = Path(first) / "slots.npy"
            np.save(slots, np.load(slots) + 1)
            with self.assertRaisesRegex(ValueError, "Measured checkpoint"):
                simulate_mcs_curve(cfg, first, 5, 2, snr_points=[-5.0], completed_points=[point])

    def test_slot_fingerprint_is_verified_even_without_completed_points(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(cfg, carrier=replace(cfg.carrier, n_size_grid=4),
                      channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"))
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            write_channel_bank(cfg, [-5.0], 2, directory, defer_weights=True)
            for name in ("slots.npy", "abs_slots.npy"):
                path = directory / name
                values = np.load(path)
                np.save(path, values[::-1])
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "slot_sha256"):
                    simulate_mcs_curve(cfg, directory, 5, 2, snr_points=[-5.0])
                np.save(path, values)
            (directory / "abs_slots.npy").unlink()
            with self.assertRaisesRegex(ValueError, "abs_slots.npy"):
                simulate_mcs_curve(cfg, directory, 5, 2, snr_points=[-5.0])
            self.assertFalse((directory / "weights_0.npy").exists())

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

    def test_write_channel_bank_rejects_existing_abs_slots_file(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
        )
        with TemporaryDirectory() as temp:
            np.save(Path(temp) / "abs_slots.npy", np.asarray([2], dtype=np.int64))
            with self.assertRaises(FileExistsError):
                write_channel_bank(cfg, [-10.0], 1, Path(temp), defer_weights=True)

    def test_waterfall_matches_fixed_mcs_adaptive_simulation_tb_for_tb(self):
        from pusch_baseline import simulate
        from pusch_baseline.config import (
            AdaptationSettings, CarrierSettings, ChannelSettings, PuschSettings, SimulationConfig, SweepSettings,
        )
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cases = (
            ("tdd_per_period_full_real_lmmse_mcs5", dict(
                tdd="DSUDD", srs_period=5, evo="per_period", pwr="full_power", srs="real",
                est="lmmse", mcs=5, snrs=(-8.0, -2.0),
            )),
            ("tdd_continuous_per_port_perfect_perfect_mcs0", dict(
                tdd="DSUDD", srs_period=5, evo="continuous", pwr="per_port", srs="perfect",
                est="perfect", mcs=0, snrs=(-17.0, -14.0),
            )),
            ("notdd_per_period_full_real_ls_mcs14", dict(
                tdd=None, srs_period=4, evo="per_period", pwr="full_power", srs="real",
                est="ls", mcs=14, snrs=(0.0, 6.0),
            )),
        )
        for name, params in cases:
            with self.subTest(case=name), TemporaryDirectory() as temp:
                cfg = SimulationConfig(
                    carrier=CarrierSettings(n_size_grid=4, slot_number=0),
                    pusch=PuschSettings(
                        num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0,
                        mcs_table=1, mcs_index=params["mcs"],
                    ),
                    channel=ChannelSettings(
                        kind="tdl", profile="C", num_rx_ant=4, estimator=params["est"],
                        delay_spread_ns=100.0, ue_speed_kmh=3.0,
                    ),
                    sweep=SweepSettings(snr_db=params["snrs"], num_tb_per_snr=6, batch_size=1, seed=123),
                    adaptation=AdaptationSettings(
                        tdd_pattern=params["tdd"],
                        srs_period_slots=params["srs_period"],
                        srs_start_symbol=10,
                        srs_sequence_id=1,
                        rank_tpmi_candidates=tuple((1, tpmi) for tpmi in range(28)),
                        mcs_thresholds_db=((params["mcs"], -100.0),),
                        sinr_margin_db=0.0,
                        olla=None,
                        tx_power_mode=params["pwr"],
                        srs_estimator=params["srs"],
                        channel_evolution=params["evo"],
                    ),
                )
                adaptive_points = simulate(cfg)["points"]
                write_channel_bank(cfg, params["snrs"], 6, Path(temp), defer_weights=True)
                waterfall_points = simulate_mcs_curve(cfg, temp, params["mcs"], 4, snr_points=params["snrs"])
                self.assertEqual(
                    [(p["tb_errors"], p["tb_size_bits"]) for p in waterfall_points],
                    [(p["tb_errors"], p["grant_counts"][0]["tb_size_bits"]) for p in adaptive_points],
                )
                # Legacy banks predate both the slot fingerprint and abs_slots.npy.
                metadata = Path(temp) / "bank.json"
                legacy = json.loads(metadata.read_text(encoding="utf-8"))
                del legacy["slot_sha256"]
                metadata.write_text(json.dumps(legacy), encoding="utf-8")
                (Path(temp) / "abs_slots.npy").unlink()
                legacy_points = simulate_mcs_curve(cfg, temp, params["mcs"], 4, snr_points=params["snrs"][:1])
                self.assertEqual(len(legacy_points), 1)
                self.assertEqual(legacy_points[0]["num_tb"], 6)

    def test_adaptive_refinement_terminates_on_fine_spaced_bank_and_refines_non_dyadic_brackets(self):
        from pusch_baseline.mcs_waterfall import sample_curve, simulate_mcs_curve

        def fake_error_counter(errors_by_snr):
            remaining = dict(errors_by_snr)

            def _count(batch, no, **_kw):
                snr = round(-10.0 * float(np.log10(float(no))), 6)
                take = min(batch, remaining[snr])
                remaining[snr] -= take
                return take

            return _count

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, subcarrier_spacing_khz=15, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
        )
        # Fine-spaced bank (<= 1e-6 dB) with tiny min_snr_step must terminate immediately.
        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, [-10.0, -9.999999], 4, Path(temp), defer_weights=True)
            completed = simulate_mcs_curve(cfg, temp, 5, 4, snr_points=[-10.0, -9.999999])
            points = simulate_mcs_curve(cfg, temp, 5, 4, completed_points=completed, min_snr_step=1e-7)
            self.assertEqual([p["snr_db"] for p in points], [-10.0, -9.999999])

        # Odd-step 1.5 dB bracket on a 0.5 dB bank must refine interior points (-7.5, -7.0) instead of skipping.
        odd_snrs = [-10.0, -9.5, -9.0, -8.5, -8.0, -7.5, -7.0, -6.5]
        bler_by_snr = {-10.0: 4, -9.5: 4, -9.0: 4, -8.5: 3, -8.0: 3, -7.5: 2, -7.0: 1, -6.5: 0}
        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, odd_snrs, 4, Path(temp), defer_weights=True)
            with patch(
                "pusch_baseline.link.PuschLink.count_block_errors",
                side_effect=fake_error_counter(bler_by_snr),
            ):
                completed = simulate_mcs_curve(cfg, temp, 5, 4, snr_points=(-10.0, -9.0, -8.5, -8.0, -6.5))
                points = simulate_mcs_curve(cfg, temp, 5, 4, completed_points=completed, min_snr_step=0.5)
            measured = {p["snr_db"]: p["tb_errors"] for p in points}
            self.assertEqual((measured[-7.5], measured[-7.0]), (2, 1))

        # Shifted 0.25 dB bank refines steep transitions without skipping off-midpoint brackets.
        shifted_snrs = [round(-11.5 + 0.25 * i, 6) for i in range(10)]  # -11.5 .. -9.25
        shifted_errors = {snr: (4 if snr <= -10.5 else 2 if snr <= -10.0 else 0) for snr in shifted_snrs}
        shifted_bank = {"snrs": shifted_snrs, "num_tb": 4}
        shifted_seed = {
            snr: {"snr_db": snr, "tb_errors": shifted_errors[snr], "bler": shifted_errors[snr] / 4}
            for snr in (-11.5, -10.75, -9.25)
        }
        points = sample_curve(
            cfg,
            shifted_bank,
            5,
            None,
            0.25,
            lambda snr: {"snr_db": snr, "tb_errors": shifted_errors[snr], "bler": shifted_errors[snr] / 4},
            points=shifted_seed,
        )
        measured = {p["snr_db"] for p in points}
        self.assertTrue({-10.25, -10.0, -9.75}.issubset(measured))

        # Standard dyadic grid selects the exact arithmetic midpoint on refinement.
        dyadic_snrs = [-10.0 + 0.5 * i for i in range(9)]  # -10.0 .. -6.0
        dyadic_errors = {snr: (4 if snr < -8.0 else 2 if snr == -8.0 else 0) for snr in dyadic_snrs}
        order = []
        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, dyadic_snrs, 4, Path(temp), defer_weights=True)
            with patch(
                "pusch_baseline.link.PuschLink.count_block_errors",
                side_effect=fake_error_counter(dyadic_errors),
            ):
                completed = simulate_mcs_curve(cfg, temp, 5, 4, snr_points=(-10.0, -8.0, -6.0))
                simulate_mcs_curve(
                    cfg, temp, 5, 4, on_point=lambda p: order.append(p["snr_db"]),
                    completed_points=completed, min_snr_step=0.5,
                )
            self.assertEqual(order[:2], [-9.0, -7.0])

    def test_waterfall_rejects_unsupported_effective_ldpc_coderate(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        short_cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            pusch=replace(cfg.pusch, mapping_type="B", symbol_allocation=(0, 2), mcs_index=5),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
            adaptation=replace(cfg.adaptation, mcs_indices=(5,), olla=replace(cfg.adaptation.olla, control="mcs_index")),
        )
        with TemporaryDirectory() as temp:
            write_channel_bank(short_cfg, [0.0], 2, Path(temp), defer_weights=True)
            with self.assertRaisesRegex(ValueError, "effective LDPC code rate"):
                simulate_mcs_curve(short_cfg, temp, 28, 2, snr_points=[0.0])

    def test_channel_bank_ignores_unused_high_rate_pusch_mcs_index(self):
        from pusch_baseline.config import (
            AdaptationSettings, CarrierSettings, ChannelSettings, DmrsSettings,
            PuschSettings, SimulationConfig, SweepSettings, effective_ldpc_coderate,
        )
        from pusch_baseline.link import _pusch_config, precoder_amplitude_scale
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve
        from pusch_baseline.mcs_waterfall_channel import WaterfallWeights, _srs_precoders

        # Adaptive configs whose unused cfg.pusch.mcs_index exceeds the 0.95 LDPC rate limit
        # across MCS tables 1, 2, and 3 (including a 1-symbol mini-slot where even mcs_index=0 > 0.95).
        cases = (
            ("table1_mcs28", 1, 28, "A", (0, 4), DmrsSettings(config_type=1, length=1, additional_position=0, num_cdm_groups_without_data=2), 5),
            ("table2_mcs27", 2, 27, "B", (0, 2), DmrsSettings(config_type=1, length=1, additional_position=0, num_cdm_groups_without_data=2), 5),
            ("table3_minislot_mcs0", 3, 0, "B", (0, 1), DmrsSettings(config_type=2, length=1, additional_position=0, num_cdm_groups_without_data=2), 15),
        )
        for name, table, unused_mcs, mapping, alloc, dmrs, valid_mcs in cases:
            with self.subTest(case=name):
                cfg = SimulationConfig(
                    carrier=CarrierSettings(n_size_grid=4),
                    pusch=PuschSettings(
                        num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0,
                        mcs_table=table, mcs_index=unused_mcs, mapping_type=mapping,
                        symbol_allocation=alloc, dmrs=dmrs,
                    ),
                    channel=ChannelSettings(kind="tdl", num_rx_ant=4, estimator="perfect"),
                    sweep=SweepSettings(snr_db=(20.0,), num_tb_per_snr=2, batch_size=1),
                    adaptation=AdaptationSettings(
                        tdd_pattern="DSUDD", srs_period_slots=5, mcs_thresholds_db=((valid_mcs, 2.0),),
                    ),
                )
                cfg.validate()
                self.assertGreater(effective_ldpc_coderate(4, cfg.pusch, mcs_index=unused_mcs), 0.95)
                _, candidates = _srs_precoders(cfg)
                self.assertEqual(len(candidates), 28)
                for tpmi in (0, 4, 12, 27):
                    ref_cfg = replace(cfg, pusch=replace(cfg.pusch, tpmi=tpmi, mcs_index=valid_mcs))
                    ref = _pusch_config(ref_cfg).precoding_matrix
                    scale = precoder_amplitude_scale(ref, 4, cfg.adaptation.tx_power_mode)
                    np.testing.assert_array_equal(candidates[(1, tpmi, unused_mcs)][0], ref * scale)

                with TemporaryDirectory() as temp:
                    eager_dir = Path(temp) / "eager"
                    deferred_dir = Path(temp) / "deferred"
                    eager = write_channel_bank(cfg, [20.0], 2, eager_dir, defer_weights=False)
                    deferred = write_channel_bank(cfg, [20.0], 2, deferred_dir, defer_weights=True)
                    self.assertEqual(eager, deferred)
                    with WaterfallWeights(cfg, deferred_dir, deferred) as weights:
                        np.testing.assert_array_equal(weights[0], np.load(eager_dir / "weights.npy")[0])
                    points = simulate_mcs_curve(cfg, deferred_dir, valid_mcs, 2, snr_points=[20.0])
                    self.assertEqual(len(points), 1)
                    self.assertEqual(points[0]["num_tb"], 2)

    def test_simulate_mcs_curve_materializes_single_use_snr_points_iterator(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
        )
        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, [-10.0, 10.0], 2, Path(temp), defer_weights=True)
            seen = []
            returned = simulate_mcs_curve(
                cfg, temp, 5, 2, on_point=seen.append, snr_points=(snr for snr in (-10.0, 10.0)),
            )
            self.assertEqual(len(seen), 2)
            self.assertEqual(returned, seen)
            self.assertEqual([point["snr_db"] for point in returned], [-10.0, 10.0])
            self.assertEqual(simulate_mcs_curve(cfg, temp, 5, 2, snr_points=(snr for snr in ())), [])

    def test_duplicate_fixed_snrs_fail_before_publishing_points(self):
        from pusch_baseline.mcs_waterfall import simulate_mcs_curve

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(cfg, carrier=replace(cfg.carrier, n_size_grid=4),
                      channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="perfect"))
        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, [-10.0, 0.0], 2, temp, defer_weights=True)
            for snrs in ((-10.0, 0, -10), (-0.0, 0.0)):
                seen = []
                with self.subTest(snrs=snrs), self.assertRaisesRegex(ValueError, "distinct"):
                    simulate_mcs_curve(cfg, temp, 5, 2, on_point=seen.append, snr_points=iter(snrs))
                self.assertEqual(seen, [])
