"""Tests for continuous cross-SRS-period CIR evolution (CDL, TDL, and custom)."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.constants import speed_of_light
from sionna.phy import config as sionna_config
from sionna.phy.channel.tr38901 import CDL, TDL, PanelArray

from pusch_baseline import SimulationConfig, load_config, simulate
from pusch_baseline.adaptive_simulation import SoundingChannel
from pusch_baseline.config import AdaptationSettings, OllaSettings
from pusch_baseline.continuous_channel import ContinuousCir, _normal_cp_symbol_starts
from pusch_baseline.link import build_cir_model
from pusch_baseline.simulation import simulate_codebook_comparison
from pusch_baseline.srs import SrsEstimator


class ContinuousChannelTests(unittest.TestCase):
    def test_builtin_tap_matrix_is_built_once_per_drop(self):
        from pusch_baseline.adaptive_simulation import _build_tap_response

        base = SimulationConfig()
        for kind in ("cdl", "tdl"):
            for mode, expected in (("continuous", 1), ("per_period", 3)):
                with self.subTest(kind=kind, mode=mode):
                    cfg = replace(base,
                        carrier=replace(base.carrier, n_size_grid=4),
                        channel=replace(base.channel, kind=kind),
                        adaptation=AdaptationSettings(channel_evolution=mode),
                    )
                    stream = SoundingChannel(cfg, None, SrsEstimator(1, 4, 0))
                    with patch("pusch_baseline.adaptive_simulation._build_tap_response",
                               wraps=_build_tap_response) as build:
                        for start in (0, 4, 8):
                            list(stream.slots((0, 1), start_slot=start))
                    self.assertEqual(build.call_count, expected)

    def test_custom_tap_matrix_follows_in_place_delay_changes(self):
        base = SimulationConfig()
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=4),
                      channel=replace(base.channel, kind="custom", normalize=False),
                      adaptation=AdaptationSettings(channel_evolution="continuous"))
        delay = torch.zeros(1, 1, 1, 1)

        def factory(_cfg, _grid):
            def cir(batch, steps, _rate):
                return torch.ones((batch, 1, 1, 1, 1, 1, steps), dtype=torch.complex64), delay
            return cir

        stream = SoundingChannel(cfg, factory, SrsEstimator(1, 4, 0), total_slots=6)
        _, first = stream.slots((0, 1))
        delay.fill_(1e-6)
        _, second = stream.slots((0, 1), start_slot=4)
        torch.testing.assert_close(first, torch.ones_like(first))
        expected = torch.exp(-2j * torch.pi * stream._frequencies * 1e-6)
        torch.testing.assert_close(second, expected.expand_as(second))

    def test_normalized_channel_bank_replays_at_different_cpu_thread_counts(self):
        from pusch_baseline.mcs_waterfall_channel import write_channel_bank

        base = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(base, sweep=replace(base.sweep, seed=8),
                      channel=replace(base.channel, normalize=True),
                      adaptation=replace(base.adaptation, channel_evolution="continuous"))
        prev_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prev_threads)
        fingerprints = []
        with TemporaryDirectory() as temp:
            for threads in (1, 16):
                torch.set_num_threads(threads)
                bank = write_channel_bank(cfg, [0.0], 1, Path(temp) / str(threads), defer_weights=True)
                fingerprints.append(bank["physical_sha256"])
        self.assertEqual(fingerprints[0], fingerprints[1])

    def test_channel_fingerprints_cover_data_symbols_after_the_first(self):
        base = SimulationConfig()
        cfg = replace(base,
            carrier=replace(base.carrier, n_size_grid=4),
            channel=replace(base.channel, kind="custom", estimator="perfect", normalize=False),
            sweep=replace(base.sweep, snr_db=(22.0,), num_tb_per_snr=6),
            adaptation=AdaptationSettings(
                channel_evolution="continuous", srs_period_slots=2, srs_estimator="perfect", mcs_indices=(9,),
                olla=OllaSettings(warmup_tb=6, window_tb=1, max_mcs_spread=1.0),
            ),
        )

        def run(fade_data):
            def factory(_cfg, _grid):
                def cir(batch, steps, _rate):
                    symbol = torch.arange(steps)
                    gains = torch.ones((batch, 1, 1, 1, 1, 1, steps), dtype=torch.complex64)
                    if fade_data:
                        gains[..., ((symbol // 14) % 2 == 1) & (symbol % 14 != 0)] = 0
                    return gains, torch.zeros((batch, 1, 1, 1))
                return cir
            return simulate(cfg, channel_model_factory=factory)

        healthy, faded = run(False), run(True)
        self.assertEqual(healthy["points"][0]["tb_errors"], 0)
        self.assertEqual(faded["points"][0]["tb_errors"], 6)
        for stage in ("warmup", "measurement"):
            self.assertNotEqual(healthy["metadata"]["channel_fingerprints_sha256"][stage],
                                faded["metadata"]["channel_fingerprints_sha256"][stage])

    def test_normal_cp_timestamps_keep_half_subframes_aligned(self):
        for spacing in (15, 30, 60, 120):
            slots_per_ms = spacing // 15
            indices = np.arange(28 * slots_per_ms + 1)
            durations = np.full(indices.size - 1, (2048 + 144) / slots_per_ms)
            durations[::7 * slots_per_ms] += 16
            expected = np.r_[0, durations.cumsum()] / 30_720_000
            np.testing.assert_allclose(_normal_cp_symbol_starts(indices, spacing), expected, rtol=0, atol=1e-17)
            self.assertEqual(_normal_cp_symbol_starts(14 * slots_per_ms * 1000, spacing), 1.0)

    def test_sounding_uses_the_same_physical_clock_for_different_bandwidths(self):
        base = SimulationConfig()
        for mode in ("per_period", "continuous"):
            for prbs in (4, 48):
                with self.subTest(mode=mode, prbs=prbs):
                    cfg = replace(base,
                        carrier=replace(base.carrier, n_size_grid=prbs, subcarrier_spacing_khz=60, slot_number=1),
                        channel=replace(base.channel, kind="tdl", normalize=False),
                        adaptation=AdaptationSettings(channel_evolution=mode),
                    )
                    stream = SoundingChannel(cfg, None, SrsEstimator(1, prbs, 0))
                    with patch.object(stream._model, "sample", wraps=stream._model.sample) as sampled:
                        list(stream.slots((0, 1), start_slot=3))
                    (indices, rate), kwargs = sampled.call_args
                    self.assertEqual(rate, 56_000)
                    # Carrier slot 1 + sounding slot 3 starts a new subframe.
                    # At 60 kHz only its first symbol has an extra 16 ticks here.
                    ticks = np.r_[13, np.arange(14, 28)] * 548 + 16
                    relative = ticks / 30_720_000
                    # Continuous time is relative to the beginning of carrier slot 1.
                    origin = (30_720 - (14 * 548 + 16)) / 30_720_000 if mode == "continuous" else 0.0
                    np.testing.assert_allclose(kwargs["sample_times"], origin + relative, rtol=0, atol=1e-17)
                    np.testing.assert_array_equal(indices, np.r_[13, np.arange(14, 28)] +
                                                  (42 if mode == "continuous" else 0))

    def test_continuous_cdl_matches_single_long_sionna_trajectory(self):
        ut = PanelArray(num_rows_per_panel=2, num_cols_per_panel=2, polarization="single",
                        polarization_type="V", antenna_pattern="omni", carrier_frequency=6.7e9,
                        element_vertical_spacing=0.5, element_horizontal_spacing=0.5, precision="single")
        bs = PanelArray(num_rows_per_panel=2, num_cols_per_panel=2, polarization="single",
                        polarization_type="V", antenna_pattern="38.901", carrier_frequency=6.7e9,
                        element_vertical_spacing=1.5, element_horizontal_spacing=0.5, precision="single")
        fs = 28_000.0
        for profile in ("C", "D"):
            with self.subTest(profile=profile):
                cdl = CDL(profile, 100e-9, 6.7e9, ut, bs, "uplink",
                          min_speed=30 / 3.6, max_speed=30 / 3.6, precision="single")
                seed = 20261112
                # Reference: run Sionna CDL once with the same isolated channel seed.
                rng = sionna_config.torch_rng()
                caller = rng.get_state()
                rng.manual_seed(seed ^ 0x9E3779B9)
                try:
                    a_ref, tau_ref = cdl(1, 210, fs)
                finally:
                    rng.set_state(caller)

                stream = ContinuousCir(cdl, seed)
                for chunk in (range(0, 14), range(70, 84), range(180, 210)):
                    a_chunk, tau_chunk = stream.sample(list(chunk), fs)
                    np.testing.assert_allclose(a_chunk.numpy(force=True), a_ref[..., chunk.start:chunk.stop].numpy(force=True),
                                               atol=1e-6, rtol=1e-6)
                    np.testing.assert_allclose(tau_chunk.numpy(force=True), tau_ref.numpy(force=True), atol=1e-7)

    def test_moving_uplink_transmitter_uses_departure_direction_for_doppler(self):
        frequency, speed = 3.5e9, 10.0
        antenna = PanelArray(1, 1, "single", "V", "omni", frequency, precision="double")
        model = CDL("C", 100e-9, frequency, antenna, antenna, "uplink",
                    ut_velocity=[speed, 0.0, 0.0], precision="double")
        stream = ContinuousCir(model, 731)
        _, _, _, rays = stream._state
        # All rays leave along the moving UE's +x axis and arrive along +y.
        # Only their departure direction projects onto the velocity vector.
        rays.aod = torch.zeros_like(rays.aod)
        rays.zod = torch.full_like(rays.zod, np.pi / 2)
        rays.aoa = torch.full_like(rays.aoa, np.pi / 2)
        rays.zoa = torch.full_like(rays.zoa, np.pi / 2)
        quarter_period = speed_of_light / (4 * frequency * speed)
        gains, _ = stream.sample([0, 1], 1 / quarter_period)
        self.assertGreater(gains[..., 0].abs().max().item(), 0.1)
        torch.testing.assert_close(gains[..., 1], 1j * gains[..., 0], rtol=1e-9, atol=1e-9)

    def test_continuous_tdl_matches_single_long_sionna_trajectory(self):
        fs = 28_000.0
        for profile in ("C", "D"):
            with self.subTest(profile=profile):
                tdl = TDL(profile, 100e-9, 3.5e9, min_speed=30 / 3.6, max_speed=30 / 3.6,
                          num_rx_ant=2, num_tx_ant=2, precision="single")
                seed = 12345
                rng = sionna_config.torch_rng()
                caller = rng.get_state()
                rng.manual_seed(seed ^ 0x9E3779B9)
                try:
                    a_ref, tau_ref = tdl(1, 180, fs)
                finally:
                    rng.set_state(caller)

                stream = ContinuousCir(tdl, seed)
                for chunk in (range(0, 14), range(98, 112), range(150, 180)):
                    a_chunk, tau_chunk = stream.sample(list(chunk), fs)
                    np.testing.assert_allclose(a_chunk.numpy(force=True), a_ref[..., chunk.start:chunk.stop].numpy(force=True),
                                               atol=1e-6, rtol=1e-6)
                    np.testing.assert_allclose(tau_chunk.numpy(force=True), tau_ref.numpy(force=True), atol=1e-7)

    def test_tdl_los_retains_the_baseline_specular_doppler(self):
        base = SimulationConfig(precision="double")
        cfg = replace(base, channel=replace(base.channel, kind="tdl", profile="D", ue_speed_kmh=36))
        model = build_cir_model(cfg, None, None)
        model._mean_powers = torch.zeros_like(model._mean_powers)  # Isolate the direct path.
        stream = ContinuousCir(model, 87)
        frequency = cfg.channel.carrier_frequency_ghz * 1e9
        doppler = frequency * 10 * np.cos(np.pi / 4) / speed_of_light
        gains, _ = stream.sample([0, 1], 4 * doppler)
        direct_path = gains[..., 0, :]
        self.assertGreater(direct_path[..., 0].abs().min().item(), 0.1)
        torch.testing.assert_close(direct_path[..., 1], 1j * direct_path[..., 0], rtol=1e-9, atol=1e-9)

    def test_continuous_sounding_is_temporally_correlated_across_srs_periods(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4, subcarrier_spacing_khz=30),
            pusch=replace(base.pusch, num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0),
            channel=replace(
                base.channel, kind="cdl", profile="C", carrier_frequency_ghz=6.7, ue_speed_kmh=3.0,
                normalize=False,
                ue_panel=replace(base.channel.ue_panel, rows=2, cols=2),
                bs_panel=replace(base.channel.bs_panel, rows=2, cols=2),
            ),
            adaptation=AdaptationSettings(
                tdd_pattern="DSUDD", srs_period_slots=5, srs_start_symbol=10,
                channel_evolution="continuous",
            ),
        )
        est = SrsEstimator(4, 4, 0, start_symbol=10)
        continuous = SoundingChannel(cfg, None, est)
        h_slot1 = np.asarray(next(continuous.slots((0, 1, 6), start_slot=1)))
        h_slot11 = np.asarray(next(continuous.slots((0, 1, 6), start_slot=11)))
        # 10 slots = 5 ms at 3 km/h, 6.7 GHz (f_D ~ 18.6 Hz -> J0(2*pi*f_D*5ms) ~ 0.92).
        corr_cont = abs(np.vdot(h_slot1, h_slot11)) / (np.linalg.norm(h_slot1) * np.linalg.norm(h_slot11))
        self.assertGreater(corr_cont, 0.75)

        per_period = SoundingChannel(
            replace(cfg, adaptation=replace(cfg.adaptation, channel_evolution="per_period")),
            None, est,
        )
        p1 = np.asarray(next(per_period.slots((0, 1, 6), start_slot=1)))
        p2 = np.asarray(next(per_period.slots((0, 1, 6), start_slot=11)))
        corr_indep = abs(np.vdot(p1, p2)) / (np.linalg.norm(p1) * np.linalg.norm(p2))
        self.assertLess(corr_indep, corr_cont)

    def test_continuous_tdd_simulation_spans_warmup_and_measurement_without_reset(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            pusch=replace(base.pusch, num_antenna_ports=4, rank=1, precoding="codebook", mcs_index=14),
            channel=replace(base.channel, kind="custom", num_rx_ant=1, normalize=False, estimator="perfect"),
            adaptation=AdaptationSettings(
                tdd_pattern="DSUDD", srs_period_slots=5, srs_start_symbol=10,
                channel_evolution="continuous",
                mcs_indices=(5, 14),
                olla=OllaSettings(control="mcs_index", warmup_tb=2, window_tb=2),
            ),
            sweep=replace(base.sweep, snr_db=(25.0,), num_tb_per_snr=4, seed=42),
        )
        seen_calls = []

        def factory(_cfg, _grid):
            def cir(batch_size, num_time_steps, _fs):
                seen_calls.append((batch_size, num_time_steps))
                # Slot 0..9 (warmup) + slot 10..27 (measurement) = 28 slots -> 392 symbols.
                # Make port 0 active in warmup + first meas epoch (slots < 20), port 3 after (slots >= 20).
                slot = torch.arange(num_time_steps) // 14
                p0 = (slot < 20).to(torch.complex64)
                p3 = (slot >= 20).to(torch.complex64)
                zeros = torch.zeros_like(p0)
                gains = torch.stack([p0, zeros, zeros, p3], axis=0)
                return torch.reshape(gains, (1, 1, 1, 1, 4, 1, num_time_steps)), torch.zeros((1, 1, 1, 1))

            return cir

        runs = simulate_codebook_comparison(cfg, channel_model_factory=factory)
        # Single continuous CIR draw across both warmup and measurement.
        self.assertEqual(len(seen_calls), 1)
        self.assertEqual(runs["full"]["metadata"]["adaptation"]["channel_evolution"], "continuous")
        full_point, = runs["full"]["points"]
        # Warmup sounds at slots 1 and 6, so measurement starts at physical slot 11 and sounds
        # every 5 slots: 11, 16 (< 20 -> port 0, TPMI 0) and 21, 26 (>= 20 -> port 3, TPMI 3).
        self.assertEqual([g["tpmi"] for g in full_point["srs_grants"]], [0, 0, 3, 3])
        self.assertEqual(full_point["tb_errors"], 0)

    def test_custom_continuous_cir_reports_an_uncovered_timeline(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=8),
            pusch=replace(base.pusch, num_antenna_ports=4, precoding="codebook"),
            channel=replace(base.channel, kind="custom", normalize=False, estimator="perfect"),
            adaptation=AdaptationSettings(
                tdd_pattern="DSUDD", srs_period_slots=5, srs_start_symbol=10, channel_evolution="continuous",
            ),
        )

        def factory(_cfg, _grid):
            def cir(batch_size, num_time_steps, _fs):
                return torch.ones((batch_size, 1, 1, 1, 4, 1, num_time_steps), dtype=torch.complex64), torch.zeros((1, 1, 1, 1))

            return cir

        est = SrsEstimator(4, 8, 0, start_symbol=10)
        covered = SoundingChannel(cfg, factory, est, total_slots=12)
        for start in (1, 6):
            self.assertEqual(len(list(covered.slots((0, 1), start_slot=start))), 2)
        uncovered = SoundingChannel(cfg, factory, est)
        list(uncovered.slots((0, 1), start_slot=1))
        with self.assertRaisesRegex(ValueError, "total_slots"):
            list(uncovered.slots((0, 1), start_slot=6))

    def test_continuous_normalize_holds_single_drop_rms_across_periods(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            pusch=replace(base.pusch, num_antenna_ports=1, rank=1),
            channel=replace(base.channel, kind="custom", num_rx_ant=1, normalize=True),
            adaptation=AdaptationSettings(srs_period_slots=4, channel_evolution="continuous"),
        )

        def factory(_cfg, _grid):
            def cir(_batch, num_steps, _fs):
                # Slot 0 has amplitude 2.0 (RMS = 2.0); slot 4 has amplitude 4.0 -> normalized should be 2.0, not 1.0!
                slot = torch.arange(num_steps) // 14
                amp = torch.where(slot < 4, 2.0, 4.0)
                gains = amp.reshape(1, 1, 1, 1, 1, 1, num_steps).to(torch.complex64)
                return gains, torch.zeros((1, 1, 1, 1))

            return cir

        est = SrsEstimator(1, 4, 0)
        stream = SoundingChannel(cfg, factory, est, total_slots=8)
        s0 = np.asarray(next(stream.slots((0, 1), start_slot=0)))
        s4 = np.asarray(next(stream.slots((0, 1), start_slot=4)))
        np.testing.assert_allclose(np.abs(s0), 1.0, atol=1e-6)
        np.testing.assert_allclose(np.abs(s4), 2.0, atol=1e-6)

    def test_config_round_trips_channel_evolution_and_omits_default(self):
        base = SimulationConfig(adaptation=AdaptationSettings())
        self.assertNotIn("channel_evolution", base.to_dict()["adaptation"])
        cont = SimulationConfig(adaptation=AdaptationSettings(channel_evolution="continuous"))
        self.assertEqual(cont.to_dict()["adaptation"]["channel_evolution"], "continuous")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "cfg.json"
            path.write_text(json.dumps(cont.to_dict()), encoding="utf-8")
            self.assertEqual(load_config(path), cont)

    def test_fixed_grant_uses_bandwidth_invariant_normal_cp_clock(self):
        from pusch_baseline.link import PairedCir

        base = SimulationConfig()
        recorded = []
        orig_sample = PairedCir.sample

        def spy(self_cir, batch_size, sample_times, sampling_frequency, **kwargs):
            recorded.append((np.asarray(sample_times).copy(), sampling_frequency))
            return orig_sample(self_cir, batch_size, sample_times, sampling_frequency, **kwargs)

        for prbs in (4, 48):
            cfg = replace(
                base,
                carrier=replace(base.carrier, n_size_grid=prbs, subcarrier_spacing_khz=60, slot_number=0),
                channel=replace(base.channel, kind="tdl", num_rx_ant=1, estimator="perfect"),
                sweep=replace(base.sweep, snr_db=(30.0,), num_tb_per_snr=1, batch_size=1, seed=7),
            )
            with patch.object(PairedCir, "sample", spy):
                result = simulate(cfg)
            self.assertIn("normal-CP", result["metadata"]["cir_symbol_clock"])
        self.assertEqual(len(recorded), 2)
        expected = _normal_cp_symbol_starts(np.arange(14), 60)
        for times, fs in recorded:
            np.testing.assert_allclose(times, expected, rtol=0, atol=1e-17)
            self.assertEqual(fs, 56_000.0)
        np.testing.assert_array_equal(recorded[0][0], recorded[1][0])

    def test_continuous_cir_survives_sionna_seed_reset_and_torch_device_models(self):
        prev_seed = sionna_config.seed
        self.addCleanup(setattr, sionna_config, "seed", prev_seed)

        tdl = TDL("C", 100e-9, 3.5e9, min_speed=3.0, max_speed=3.0, num_rx_ant=2, num_tx_ant=1, precision="single")
        stream = ContinuousCir(tdl, seed=42)
        a_before, _ = stream.sample(np.arange(14), 28_000.0)

        sionna_config.seed = 12345
        caller_before = sionna_config.torch_rng("cpu").get_state().tolist()
        stream.rewind()
        a_after, _ = stream.sample(np.arange(14), 28_000.0)
        self.assertEqual(sionna_config.torch_rng("cpu").get_state().tolist(), caller_before)
        self.assertTrue(torch.equal(a_before, a_after))

        class TorchDeviceModel:
            device = torch.device("cpu")

            def __call__(self, batch_size, num_steps, _fs):
                g = sionna_config.torch_rng("cpu")
                gains = torch.rand((batch_size, 1, 1, 1, 1, 1, num_steps), generator=g).to(torch.complex64)
                return gains, torch.zeros((batch_size, 1, 1, 1), dtype=torch.float32)

        custom = ContinuousCir(TorchDeviceModel(), seed=77, total_symbols=14, precision="single")
        c1, _ = custom.sample(np.arange(14), 28_000.0)
        sionna_config.seed = 54321
        custom.rewind()
        c2, _ = custom.sample(np.arange(14), 28_000.0)
        self.assertTrue(torch.equal(c1, c2))

    def test_continuous_cir_and_sample_slot_cir_coerce_custom_precision(self):
        from pusch_baseline.continuous_channel import sample_slot_cir

        for precision, np_cdtype, np_rdtype, want_c, want_r in (
            ("single", np.complex128, np.float64, torch.complex64, torch.float32),
            ("single", np.complex64, np.float64, torch.complex64, torch.float32),
            ("double", np.complex64, np.float32, torch.complex128, torch.float64),
        ):
            with self.subTest(precision=precision, np_cdtype=np_cdtype, np_rdtype=np_rdtype):
                def model(batch_size, num_steps, _fs):
                    a = np.ones((batch_size, 1, 2, 1, 1, 1, num_steps), dtype=np_cdtype)
                    tau = np.zeros((batch_size, 1, 1, 1), dtype=np_rdtype)
                    return a, tau

                cc = ContinuousCir(model, seed=5, total_symbols=14, precision=precision)
                a_cc, tau_cc = cc.sample(np.arange(14), 28_000.0)
                self.assertEqual((a_cc.dtype, tau_cc.dtype), (want_c, want_r))

                a_slot, tau_slot = sample_slot_cir(model, 2, np.arange(14) / 28_000.0, 28_000.0, precision=precision)
                self.assertEqual((a_slot.dtype, tau_slot.dtype), (want_c, want_r))

    def test_sample_slot_cir_draws_independent_ue_yaw_per_batch_sample(self):
        from pusch_baseline.config import PanelSettings
        from pusch_baseline.continuous_channel import sample_slot_cir

        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4, subcarrier_spacing_khz=30),
            pusch=replace(base.pusch, num_antenna_ports=1, rank=1),
            channel=replace(
                base.channel, kind="cdl", profile="D", delay_spread_ns=100.0,
                carrier_frequency_ghz=3.5, ue_speed_kmh=3.0, normalize=False,
                ue_panel=PanelSettings(rows=1, cols=1, polarization="single", polarization_type="V", pattern="38.901"),
                bs_panel=PanelSettings(rows=1, cols=1, polarization="single", polarization_type="V", pattern="38.901"),
                ue_yaw_offsets_deg=(0.0, 90.0, 180.0, 270.0),
            ),
            sweep=replace(base.sweep, seed=101),
        )
        osc = build_cir_model(cfg, None, None)
        times = _normal_cp_symbol_starts(np.arange(14), 30)

        # batch_size == 1 preserves single-draw RNG behavior.
        osc.rewind()
        expected_single = int(osc._rng.integers(len(osc._models)))
        osc.rewind()
        seen_single = []
        orig_init = ContinuousCir._init_cdl

        def spy_init(cdl, batch_size):
            seen_single.append((osc._models.index(cdl), batch_size))
            return orig_init(cdl, batch_size)

        with patch.object(ContinuousCir, "_init_cdl", staticmethod(spy_init)):
            a1, tau1 = sample_slot_cir(osc, 1, times, 28_000.0)
        self.assertEqual(seen_single, [(expected_single, 1)])
        self.assertEqual((a1.shape[0], tau1.shape[0]), (1, 1))

        # batch_size > 1 draws an independent yaw index per sample and groups by unique model.
        osc.rewind()
        expected_batch = osc._rng.integers(len(osc._models), size=16)
        osc.rewind()
        seen_batch = []

        def spy_batch(cdl, batch_size):
            seen_batch.append((osc._models.index(cdl), batch_size))
            return orig_init(cdl, batch_size)

        with patch.object(ContinuousCir, "_init_cdl", staticmethod(spy_batch)):
            a16, tau16 = sample_slot_cir(osc, 16, times, 28_000.0)
        self.assertEqual((a16.shape[0], tau16.shape[0]), (16, 16))
        unique_ids, counts = np.unique(expected_batch, return_counts=True)
        self.assertGreater(unique_ids.size, 1)
        self.assertEqual(seen_batch, list(zip(unique_ids.tolist(), counts.tolist())))

    def test_long_continuous_single_precision_trajectory_preserves_doppler_phase(self):
        from sionna.phy.channel.tr38901.channel_coefficients import Topology
        from sionna.phy.channel.tr38901.rays import Rays

        for fc_ghz, speed_kmh in ((3.5, 120.0), (28.0, 300.0)):
            fc, speed = fc_ghz * 1e9, speed_kmh / 3.6
            for profile in ("C", "D"):
                with self.subTest(fc_ghz=fc_ghz, speed_kmh=speed_kmh, profile=profile):
                    tdl_s = TDL(profile, 100e-9, fc, min_speed=speed, max_speed=speed,
                                num_rx_ant=2, num_tx_ant=2, precision="single")
                    tdl_d = TDL(profile, 100e-9, fc, min_speed=speed, max_speed=speed,
                                num_rx_ant=2, num_tx_ant=2, precision="double")
                    if tdl_s.los:
                        tdl_d._los_angle_of_arrival = tdl_s._los_angle_of_arrival.to(torch.float64)
                    cc_tdl = ContinuousCir(tdl_s, seed=42)
                    dop, alpha, phi, phi0, delays = cc_tdl._state
                    tdl_state64 = (
                        dop.to(torch.float64), alpha.to(torch.float64), phi.to(torch.float64),
                        None if phi0 is None else phi0.to(torch.float64), delays.to(torch.float64),
                    )

                    ut_s = PanelArray(1, 2, "single", "V", "omni", fc, precision="single")
                    bs_s = PanelArray(1, 2, "single", "V", "38.901", fc, precision="single")
                    ut_d = PanelArray(1, 2, "single", "V", "omni", fc, precision="double")
                    bs_d = PanelArray(1, 2, "single", "V", "38.901", fc, precision="double")
                    cdl_s = CDL(profile, 100e-9, fc, ut_s, bs_s, "uplink",
                                min_speed=speed, max_speed=speed, precision="single")
                    cdl_d = CDL(profile, 100e-9, fc, ut_d, bs_d, "uplink",
                                min_speed=speed, max_speed=speed, precision="double")
                    cdl_d._cir_gen._lambda_0 = cdl_s._cir_gen._lambda_0.to(torch.float64)
                    cc_cdl = ContinuousCir(cdl_s, seed=42)
                    ph, topo, kf, rays = cc_cdl._state
                    cdl_state64 = (
                        ph.to(torch.float64),
                        Topology(
                            topo.velocities.to(torch.float64), topo.moving_end,
                            topo.los_aoa.to(torch.float64), topo.los_aod.to(torch.float64),
                            topo.los_zoa.to(torch.float64), topo.los_zod.to(torch.float64),
                            topo.los, topo.distance_3d.to(torch.float64),
                            topo.tx_orientations.to(torch.float64), topo.rx_orientations.to(torch.float64),
                        ),
                        kf.to(torch.float64),
                        Rays(
                            rays.delays.to(torch.float64), rays.powers.to(torch.float64),
                            rays.aoa.to(torch.float64), rays.aod.to(torch.float64),
                            rays.zoa.to(torch.float64), rays.zod.to(torch.float64), rays.xpr.to(torch.float64),
                        ),
                    )

                    for slot in (50_000, 100_000):
                        syms = slot * 14 + np.arange(14)
                        times = _normal_cp_symbol_starts(syms, 30)
                        t64 = torch.as_tensor(times, dtype=torch.float64)
                        ht_s, _ = cc_tdl.sample(syms, 28_000.0, sample_times=times)
                        ht_d, _ = ContinuousCir._sample_tdl_state(tdl_d, tdl_state64, t64)
                        hc_s, _ = cc_cdl.sample(syms, 28_000.0, sample_times=times)
                        hc_d, _ = ContinuousCir._sample_cdl_state(cdl_d, cdl_state64, t64)
                        for h_s, h_d in ((ht_s, ht_d), (hc_s, hc_d)):
                            h64 = h_s.to(torch.complex128)
                            rel_h = float((h64 - h_d).norm() / h_d.norm())
                            dh_s, dh_d = h64[..., 1:] - h64[..., :-1], h_d[..., 1:] - h_d[..., :-1]
                            rel_dh = float((dh_s - dh_d).norm() / dh_d.norm())
                            self.assertLess(rel_h, 1e-5)
                            self.assertLess(rel_dh, 2e-5)

                    # Wide non-contiguous timestamp span in one call also stays accurate.
                    wide_syms = np.array([0, 1_400_000])
                    wide_times = _normal_cp_symbol_starts(wide_syms, 30)
                    hw_s, _ = cc_cdl.sample(wide_syms, 28_000.0, sample_times=wide_times)
                    hw_d, _ = ContinuousCir._sample_cdl_state(
                        cdl_d, cdl_state64, torch.as_tensor(wide_times, dtype=torch.float64),
                    )
                    self.assertLess(float((hw_s.to(torch.complex128) - hw_d).norm() / hw_d.norm()), 1e-5)

    def test_custom_continuous_cir_validates_indices_and_handles_empty_slice(self):
        calls = []

        def model(batch_size, num_steps, _fs):
            calls.append(num_steps)
            gains = torch.arange(num_steps, dtype=torch.float32).reshape(1, 1, 1, 1, 1, 1, num_steps).to(torch.complex64)
            return gains.expand(batch_size, -1, 2, -1, 1, -1, -1).clone(), torch.zeros((batch_size, 1, 1, 1))

        cc = ContinuousCir(model, seed=9, precision="single")
        with self.assertRaises(ValueError):
            cc.sample([-1], 28_000.0)
        with self.assertRaises(ValueError):
            cc.sample([0, -2], 28_000.0)
        self.assertIsNone(cc._cached_custom)
        self.assertEqual(calls, [])

        a_empty, tau_empty = cc.sample([], 28_000.0)
        self.assertEqual(a_empty.shape, (1, 1, 2, 1, 1, 1, 0))
        self.assertEqual(tau_empty.shape, (1, 1, 1, 1))
        self.assertIsNone(cc._cached_custom)

        # Cache remains clean and usable for valid indices afterwards.
        a_valid, _ = cc.sample([0, 2], 28_000.0)
        self.assertEqual(a_valid.shape, (1, 1, 2, 1, 1, 1, 2))
        np.testing.assert_allclose(a_valid[0, 0, 0, 0, 0, 0].cpu().numpy(), [0.0, 2.0])
        a_empty_after, _ = cc.sample([], 28_000.0)
        self.assertEqual(a_empty_after.shape, (1, 1, 2, 1, 1, 1, 0))


if __name__ == "__main__":
    unittest.main()
