"""Paired channel trajectories for the fixed-grant SNR sweep."""

from dataclasses import replace
import unittest

import torch

from pusch_baseline import SimulationConfig, simulate


class ChannelReplayTests(unittest.TestCase):
    def test_cir_rewinds_without_advancing_the_callers_random_stream(self):
        from sionna.phy import config
        from pusch_baseline.link import PairedCir

        rng = config.torch_rng()
        caller_state = rng.get_state()
        self.addCleanup(rng.set_state, caller_state)

        def model(batch_size, num_symbols, _sample_rate):
            return torch.rand((batch_size, num_symbols), generator=rng, device=rng.device).tolist()

        replay = PairedCir(model, 144)
        first = replay(1, 4, 30000.0)
        second = replay(1, 4, 30000.0)
        self.assertNotEqual(first, second)
        self.assertEqual(rng.get_state().tolist(), caller_state.tolist())

        torch.rand((9,), generator=rng, device=rng.device)
        advanced_state = rng.get_state().tolist()
        replay.rewind()
        self.assertEqual(replay(1, 4, 30000.0), first)
        self.assertEqual(replay(1, 4, 30000.0), second)
        self.assertEqual(rng.get_state().tolist(), advanced_state)

    def test_fixed_grant_replays_same_cir_batches_at_each_snr(self):
        from sionna.phy import config

        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=8),
            channel=replace(base.channel, kind="custom", normalize=False),
            sweep=replace(base.sweep, snr_db=(25.0, 30.0), num_tb_per_snr=2, batch_size=1),
        )
        samples = []

        def factory(_cfg, _grid):
            def model(batch_size, num_symbols, _sample_rate):
                gain = torch.rand((batch_size,), generator=config.torch_rng(), device=config.device) * 0.4 + 0.8
                samples.append(gain.tolist())
                gains = gain.reshape(-1, 1, 1, 1, 1, 1, 1).to(torch.complex64)
                paths = torch.broadcast_to(gains, (batch_size, 1, 1, 1, 1, 1, num_symbols))
                return paths, torch.zeros((batch_size, 1, 1, 1))

            return model

        result = simulate(cfg, channel_model_factory=factory)
        self.assertNotEqual(samples[0], samples[1])
        self.assertEqual(samples[:2], samples[2:])
        self.assertEqual([point["num_tb"] for point in result["points"]], [2, 2])

    def test_cdl_yaw_changes_between_trajectories_and_replays_with_the_cir(self):
        import numpy as np

        from pusch_baseline.link import PairedCir, build_cir_model

        base = SimulationConfig()
        fixed_channel = replace(
            base.channel, kind="cdl", ue_panel=replace(base.channel.ue_panel, pattern="38.901"),
        )
        cfg = replace(base, channel=replace(fixed_channel, ue_yaw_offsets_deg=(0, 90, 180, 270)))
        replay = PairedCir(build_cir_model(cfg, None, None), cfg.sweep.seed)
        fixed = PairedCir(build_cir_model(replace(cfg, channel=fixed_channel), None, None), cfg.sweep.seed)
        moving_samples = [replay(1, 3, 30e3)[0].numpy(force=True) for _ in range(8)]
        fixed_samples = [fixed(1, 3, 30e3)[0].numpy(force=True) for _ in range(8)]
        matching = [np.array_equal(moving, stationary) for moving, stationary in zip(moving_samples, fixed_samples)]
        self.assertIn(False, matching)
        self.assertIn(True, matching)
        replay.rewind()
        for sample in moving_samples:
            np.testing.assert_array_equal(replay(1, 3, 30e3)[0].numpy(force=True), sample)

    def test_paired_cir_survives_sionna_seed_reset_and_torch_device_models(self):
        from sionna.phy import config as sionna_config
        from sionna.phy.channel.tr38901 import TDL
        from pusch_baseline.link import PairedCir

        prev_seed = sionna_config.seed
        self.addCleanup(setattr, sionna_config, "seed", prev_seed)

        tdl = TDL(model="C", delay_spread=100e-9, carrier_frequency=3.5e9, min_speed=3.0, max_speed=3.0,
                  num_rx_ant=2, num_tx_ant=1, spec_version="16.1", precision="single")
        replay = PairedCir(tdl, seed=42)
        h_before, _ = replay(1, 14, 28_000.0)

        sionna_config.seed = 12345
        caller_before = sionna_config.torch_rng("cpu").get_state().tolist()
        replay.rewind()
        h_after, _ = replay(1, 14, 28_000.0)
        self.assertEqual(sionna_config.torch_rng("cpu").get_state().tolist(), caller_before)
        self.assertTrue(torch.equal(h_before, h_after))

        class TorchDeviceModel:
            device = torch.device("cpu")

            def __call__(self, batch_size, num_steps, _fs):
                g = sionna_config.torch_rng("cpu")
                return torch.rand((batch_size, num_steps), generator=g), torch.zeros((batch_size, 1, 1, 1))

        custom_replay = PairedCir(TorchDeviceModel(), seed=99)
        a1, _ = custom_replay(1, 4, 28_000.0)
        sionna_config.seed = 54321
        custom_replay.rewind()
        a2, _ = custom_replay(1, 4, 28_000.0)
        self.assertTrue(torch.equal(a1, a2))

    def test_fixed_grant_custom_cir_coerces_dtype_to_configured_precision(self):
        import numpy as np
        from pusch_baseline.link import PuschLink

        base = SimulationConfig()
        for precision, np_cdtype, np_rdtype, expected_cdtype in (
            ("single", np.complex128, np.float64, torch.complex64),
            ("double", np.complex64, np.float32, torch.complex128),
        ):
            with self.subTest(precision=precision):
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=4),
                    channel=replace(base.channel, kind="custom", num_rx_ant=2, estimator="perfect"),
                    precision=precision,
                )

                def factory(c, _grid):
                    def model(batch_size, num_steps, _fs):
                        a = np.ones((batch_size, 1, c.num_rx_ant, 1, 1, 1, num_steps), dtype=np_cdtype)
                        tau = np.zeros((batch_size, 1, 1, 1), dtype=np_rdtype)
                        return a, tau

                    return model

                link = PuschLink(cfg, channel_model_factory=factory)
                bits = link._binary_source([1, 1, link.tb_size_bits])
                y, h = link._channel(link._transmitter(bits), link.noise_variance(15.0))
                self.assertEqual(h.dtype, expected_cdtype)
                self.assertEqual(y.dtype, expected_cdtype)
                self.assertEqual(link.count_block_errors(1, link.noise_variance(15.0)), 0)

    def test_orientation_sampled_cdl_draws_independent_yaws_per_batch_item(self):
        import numpy as np
        from pusch_baseline.link import PairedCir, _OrientationSampledCdl, build_cir_model

        calls = []

        def make_stub(model_id):
            def stub(batch_size, num_steps, _fs):
                calls.append((model_id, batch_size))
                a = torch.full((batch_size, 1, 1, 1, 1, 1, num_steps), float(model_id), dtype=torch.complex64)
                tau = torch.full((batch_size, 1, 1, 1), float(model_id), dtype=torch.float32)
                return a, tau

            return stub

        models = tuple(make_stub(i) for i in range(4))
        sampler = _OrientationSampledCdl(models, seed=42)
        expected_batch = np.random.default_rng(42 ^ 0x594157).integers(4, size=8).tolist()
        a_batch, tau_batch = sampler(8, 3, 30e3)
        self.assertEqual([int(x) for x in a_batch[:, 0, 0, 0, 0, 0, 0].real.tolist()], expected_batch)
        self.assertEqual([int(x) for x in tau_batch[:, 0, 0, 0].tolist()], expected_batch)
        # Each unique yaw model in the batch is invoked once with its grouped count.
        self.assertEqual(len(calls), len(set(expected_batch)))
        self.assertEqual(sum(count for _, count in calls), 8)

        # batch_size=1 preserves identical single-draw RNG sequence.
        sampler.rewind()
        expected_single = [int(np.random.default_rng(42 ^ 0x594157).integers(4))]
        a_single, _ = sampler(1, 3, 30e3)
        self.assertEqual([int(a_single[0, 0, 0, 0, 0, 0, 0].real.item())], expected_single)

        # Real directional CDL batch_size>1 samples multiple orientations and replays on rewind.
        base = SimulationConfig()
        cfg = replace(
            base,
            channel=replace(
                base.channel, kind="cdl", normalize=False,
                ue_panel=replace(base.channel.ue_panel, pattern="38.901"),
                ue_yaw_offsets_deg=(0, 90, 180, 270),
            ),
        )
        replay = PairedCir(build_cir_model(cfg, None, None), cfg.sweep.seed)
        first_a, first_tau = replay(8, 3, 30e3)
        self.assertEqual(first_a.shape[0], 8)
        replay.rewind()
        second_a, second_tau = replay(8, 3, 30e3)
        self.assertTrue(torch.equal(first_a, second_a))
        self.assertTrue(torch.equal(first_tau, second_tau))

    def test_paired_pusch_inputs_validation_and_scalar_noise_shape(self):
        from pusch_baseline.paired_inputs import paired_pusch_inputs

        for real_dtype, complex_dtype in ((torch.float32, torch.complex64), (torch.float64, torch.complex128)):
            bits, noise = paired_pusch_inputs(42, (0, 5, 9), 16, (), real_dtype, "cpu")
            self.assertEqual(bits.shape, (3, 1, 16))
            self.assertEqual(bits.dtype, real_dtype)
            self.assertEqual(noise.shape, (3,))
            self.assertEqual(noise.dtype, complex_dtype)
            bits_again, noise_again = paired_pusch_inputs(42, [0, 5, 9], 16, (), real_dtype, "cpu")
            self.assertTrue(torch.equal(bits, bits_again))
            self.assertTrue(torch.equal(noise, noise_again))

        empty_bits, empty_noise = paired_pusch_inputs(42, (), 16, (), torch.float32, "cpu")
        self.assertEqual(empty_bits.shape, (0, 1, 16))
        self.assertEqual(empty_noise.shape, (0,))

        for bad_args in (
            (42, (0,), 16, (1,), torch.float16, "cpu"),
            (42, (0,), 16, (1,), torch.int32, "cpu"),
            (-1, (0,), 16, (1,), torch.float32, "cpu"),
            (True, (0,), 16, (1,), torch.float32, "cpu"),
            (42, (-1,), 16, (1,), torch.float32, "cpu"),
            (42, (False,), 16, (1,), torch.float32, "cpu"),
            (42, (0,), -4, (1,), torch.float32, "cpu"),
            (42, (0,), 16, (-1,), torch.float32, "cpu"),
        ):
            with self.subTest(bad_args=bad_args), self.assertRaises(ValueError):
                paired_pusch_inputs(*bad_args)
