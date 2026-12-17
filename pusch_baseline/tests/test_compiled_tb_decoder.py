"""Verify the decoder can be reused across slots and spatial grants."""

from dataclasses import replace
import unittest

import numpy as np
import torch

from pusch_baseline.config import SimulationConfig
from pusch_baseline.link import PuschLink


class CompiledTbDecoderTests(unittest.TestCase):
    def test_shared_decoder_matches_native_crc_and_successful_payload(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=6, cell_id=41),
            pusch=replace(base.pusch, mcs_index=9, num_antenna_ports=4, precoding="codebook"),
        )
        cache = {}
        native = PuschLink(cfg, external_channel=True)
        first = PuschLink(cfg, external_channel=True, tb_decoder_cache=cache)
        shifted = replace(cfg, carrier=replace(cfg.carrier, slot_number=3),
                          pusch=replace(cfg.pusch, tpmi=12))
        other_slot = PuschLink(shifted, external_channel=True, tb_decoder_cache=cache)
        eager = native._receiver._tb_decoder
        shared = first._receiver._tb_decoder
        self.assertIs(shared, other_slot._receiver._tb_decoder)
        self.assertEqual(len(cache), 1)

        payload = torch.randint(2, (1, 1, native.tb_size_bits), generator=torch.Generator().manual_seed(612))
        encoded = native._transmitter._tb_encoder(payload.float())
        good_llrs = 16 * (2 * encoded - 1)
        noisy_llrs = torch.randn(encoded.shape, generator=torch.Generator().manual_seed(32)).to(good_llrs.device)
        data = torch.cat((good_llrs, noisy_llrs), dim=0)
        expected_bits, expected_crc = eager(data)
        bits, crc = shared(data)
        np.testing.assert_array_equal(crc.cpu().numpy(), expected_crc.cpu().numpy())
        np.testing.assert_array_equal(crc[:, 0].cpu().numpy(), [True, False])
        np.testing.assert_array_equal(bits[0].cpu().numpy(), expected_bits[0].cpu().numpy())
        np.testing.assert_array_equal(bits[0].cpu().numpy(), payload[0].cpu().numpy())

        other_id = replace(cfg, pusch=replace(cfg.pusch, data_scrambling_id=492))
        changed = PuschLink(other_id, external_channel=True, tb_decoder_cache=cache)
        self.assertIsNot(changed._receiver._tb_decoder, shared)
        self.assertEqual(len(cache), 2)
