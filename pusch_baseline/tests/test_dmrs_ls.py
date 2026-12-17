"""PUSCH DM-RS least-squares channel estimation regressions."""

import unittest

import torch
from sionna.phy.nr import PUSCHLSChannelEstimator

from pusch_baseline.config import CarrierSettings, ChannelSettings, DmrsSettings, PuschSettings, SimulationConfig
from pusch_baseline.link import PuschLink


class DmrsLsTests(unittest.TestCase):
    def test_exact_pilot_cancellation_preserves_the_despread_channel(self):
        # Over an identity channel, TPMI 1 cancels one of every two occupied
        # tones per RX antenna, yet both effective channel columns are nonzero.
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=2, rank=2, precoding="codebook", tpmi=1, mcs_index=15),
            channel=ChannelSettings(kind="custom", num_rx_ant=2, estimator="ls"),
        )
        cfg.validate()
        link = PuschLink(cfg, external_channel=True)
        h = torch.eye(2, dtype=torch.complex64).reshape(1, 1, 2, 1, 2, 1, 1).expand(1, 1, 2, 1, 2, 14, 48)
        bits = torch.randint(2, (1, 1, link.tb_size_bits), generator=torch.Generator().manual_seed(10))
        y = link.noiseless_signal(bits, h)
        no = link.noise_variance(35)
        h_hat, _ = link._receiver._channel_estimator(y, no)
        expected = torch.tensor([[0.5, 0.5], [0.5, -0.5]], dtype=y.dtype, device=h_hat.device).reshape(
            1, 1, 2, 1, 2, 1, 1,
        )
        torch.testing.assert_close(h_hat, expected.expand_as(h_hat))
        errors = link.count_block_errors(1, no, channel_response=h, payload=bits, standard_noise=torch.zeros_like(y))
        self.assertEqual(errors, 0)

    def test_noisy_estimates_and_variances_match_native_ls(self):
        cfg = SimulationConfig(
            precision="double", carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=2, rank=2, dmrs=DmrsSettings(
                config_type=2, length=2, num_cdm_groups_without_data=3, port_set=(4, 10),
            )),
            channel=ChannelSettings(kind="custom", num_rx_ant=2, estimator="ls"),
        )
        cfg.validate()
        link = PuschLink(cfg, external_channel=True)
        native = PUSCHLSChannelEstimator(
            link.resource_grid, dmrs_length=2, dmrs_additional_position=1,
            num_cdm_groups_without_data=3, interpolation_type="lin", precision="double",
        )
        y = torch.randn((2, 1, 2, 14, 48), dtype=torch.complex128, generator=torch.Generator().manual_seed(13))
        no = torch.tensor([[[0.2, 0.6]], [[0.3, 0.5]]], dtype=torch.float64)
        estimator = torch.compile(
            link._receiver._channel_estimator, backend="eager", fullgraph=True, isolate_recompiles=True,
        )
        # A scalar variance stays broadcastable across the batch and RX antennas.
        for variance in (no, no[0, 0, 0]):
            with self.subTest(noise_shape=variance.shape):
                torch.testing.assert_close(estimator(y, variance), native(y, variance))
