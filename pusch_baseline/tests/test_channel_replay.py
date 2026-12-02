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
