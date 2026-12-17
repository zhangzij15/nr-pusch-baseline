"""Check graph execution against eager PUSCH and adaptive slot results."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sionna.phy.nr import PUSCHReceiver, PUSCHTransmitter

from pusch_baseline import SimulationConfig, simulate
from pusch_baseline.config import AdaptationSettings, OllaSettings
from pusch_baseline.link import PuschLink, _pusch_config
from pusch_baseline.low_rate_tb import low_rate_plan


class AdaptivePhyGraphTests(unittest.TestCase):
    def test_explicit_inputs_match_eager_native_and_rv0_links(self):
        from pusch_baseline.link import make_adaptive_phy_graph_cache

        base = SimulationConfig()
        cache = make_adaptive_phy_graph_cache()
        decoder_cache = {}
        antenna_channels = torch.tensor(
            [1 + .2j, -.8 + .5j, .3 - .4j, .6 + .2j, .4 + .3j, .9 - .3j, -.7 + .3j, .9 + .8j],
            dtype=torch.complex64,
        )
        response = antenna_channels.reshape(1, 1, 2, 1, 4, 1, 1).expand(1, 1, 2, 1, 4, 14, 48)
        noise_shape = (1, 1, 2, 14, 48)
        noise = torch.complex(
            torch.randn(noise_shape, generator=torch.Generator().manual_seed(17047)),
            torch.randn(noise_shape, generator=torch.Generator().manual_seed(31090)),
        ) / torch.tensor(2**0.5, dtype=torch.complex64)

        cases = (
            (0, "lmmse", 1, "single", 3, 12),
            (14, "perfect", 1, "single", 3, 12),
            (14, "perfect", 1, "single", 7, 0),
            (14, "ls", 2, "double", 3, 0),
        )
        for mcs, estimator, rank, precision, slot, tpmi in cases:
            with self.subTest(mcs=mcs, estimator=estimator, rank=rank, slot=slot, tpmi=tpmi):
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=4, slot_number=slot),
                    pusch=replace(base.pusch, mcs_index=mcs, rank=rank,
                                  num_antenna_ports=4, precoding="codebook", tpmi=tpmi),
                    channel=replace(base.channel, kind="custom", num_rx_ant=2, estimator=estimator),
                    precision=precision,
                )
                self.assertEqual(low_rate_plan(_pusch_config(cfg)) is not None, mcs == 0)
                eager = PuschLink(cfg, external_channel=True, tb_decoder_cache=decoder_cache)
                graph = PuschLink(cfg, external_channel=True, tb_decoder_cache=decoder_cache, phy_graph_cache=cache)
                rdtype = torch.float64 if precision == "double" else torch.float32
                cdtype = torch.complex128 if precision == "double" else torch.complex64
                channel_response = response.to(cdtype)
                standard_noise = noise.to(cdtype)
                payload = torch.randint(2, (1, 1, eager.tb_size_bits), dtype=rdtype,
                                        generator=torch.Generator().manual_seed(11040))
                eager_signal = eager.noiseless_signal(payload, channel_response)
                shared_signal = graph.noiseless_signal(payload, channel_response)
                np.testing.assert_allclose(shared_signal.cpu().numpy(), eager_signal.cpu().numpy(), rtol=1e-6, atol=1e-7)

                for snr, expected in ((35.0, 0), (-40.0, 1)):
                    no = graph.noise_variance(snr)
                    inputs = dict(channel_response=channel_response, payload=payload, standard_noise=standard_noise)
                    self.assertEqual(eager.count_block_errors(1, no, **inputs), expected)
                    self.assertEqual(graph.count_block_errors(1, no, **inputs), expected)
                    self.assertEqual(graph.count_block_errors(1, no, noiseless_signal=shared_signal, **inputs), expected)

    def test_adaptive_sweep_uses_graph_and_preserves_slot_decisions(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4, subcarrier_spacing_khz=15),
            pusch=replace(base.pusch, num_antenna_ports=4, precoding="codebook", mcs_index=5),
            channel=replace(base.channel, kind="tdl", estimator="perfect"),
            sweep=replace(base.sweep, snr_db=(-40.0, 35.0), num_tb_per_snr=3),
            adaptation=AdaptationSettings(
                tdd_pattern="DSUDDDDDDD", srs_period_slots=10, channel_evolution="continuous",
                mcs_indices=(5, 14), olla=OllaSettings(warmup_tb=3, window_tb=1, max_mcs_spread=1.0),
            ),
        )
        expected = simulate(cfg)
        self.assertEqual([point["tb_errors"] for point in expected["points"]], [3, 0])
        inside_graph = set()

        def record_execution(component, call):
            def execute(block, *args, **kwargs):
                if torch.compiler.is_compiling():
                    inside_graph.add(component)
                return call(block, *args, **kwargs)

            return execute

        with (
            patch.object(PUSCHTransmitter, "call", record_execution("tx", PUSCHTransmitter.call)),
            patch.object(PUSCHReceiver, "call", record_execution("rx", PUSCHReceiver.call)),
        ):
            actual = simulate(cfg, compile_phy=True)

        self.assertEqual(inside_graph, {"tx", "rx"})
        self.assertEqual(actual["points"], expected["points"])
        self.assertEqual(actual["metadata"]["channel_fingerprints_sha256"],
                         expected["metadata"]["channel_fingerprints_sha256"])

    def test_precoder_folding_matches_unfolded_codebook_links_and_reuses_link(self):
        from pusch_baseline.link import precoder_amplitude_scale

        base = SimulationConfig()
        for rank, tpmi, estimator in ((1, 12, "lmmse"), (1, 4, "perfect"), (2, 5, "lmmse"), (4, 1, "ls")):
            with self.subTest(rank=rank, tpmi=tpmi, estimator=estimator):
                cfg_cb = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=4, slot_number=2),
                    pusch=replace(base.pusch, num_antenna_ports=4, rank=rank,
                                  precoding="codebook", tpmi=tpmi, mcs_index=5),
                    channel=replace(base.channel, kind="custom", num_rx_ant=4, estimator=estimator),
                )
                cfg_nc = replace(
                    cfg_cb,
                    pusch=replace(cfg_cb.pusch, num_antenna_ports=rank, precoding="non-codebook", tpmi=0),
                )
                pc = _pusch_config(cfg_cb)
                scale = precoder_amplitude_scale(pc.precoding_matrix, 4, "full_power")
                precoder = torch.tensor(pc.precoding_matrix * scale, dtype=torch.complex64)
                rng = np.random.default_rng(11 + rank + tpmi)
                h_raw = torch.tensor(
                    (rng.standard_normal((1, 1, 4, 1, 4, 14, 48))
                     + 1j * rng.standard_normal((1, 1, 4, 1, 4, 14, 48))).astype(np.complex64)
                )
                h_eff = torch.einsum("abcdefg,er->abcdrfg", h_raw, precoder)
                link_cb = PuschLink(cfg_cb, external_channel=True)
                link_nc = PuschLink(cfg_nc, external_channel=True, precoder_folded=True)
                payload = torch.randint(2, (1, 1, link_cb.tb_size_bits), dtype=torch.float32,
                                        generator=torch.Generator().manual_seed(713))
                y_cb = link_cb.noiseless_signal(payload, h_raw)
                y_nc = link_nc.noiseless_signal(payload, h_eff)
                np.testing.assert_allclose(y_nc.cpu().numpy(), y_cb.cpu().numpy(), rtol=1e-5, atol=1e-5)

        # Adaptive sweep across multiple TPMIs on one slot builds only one PuschLink per (rank, mcs, slot).
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            pusch=replace(base.pusch, num_antenna_ports=4, rank=1, precoding="codebook", mcs_index=5),
            channel=replace(base.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
            sweep=replace(base.sweep, snr_db=(20.0,), num_tb_per_snr=4, seed=9),
            adaptation=AdaptationSettings(
                tdd_pattern="DSUDD", srs_period_slots=5,
                rank_tpmi_candidates=tuple((1, t) for t in range(12)),
                mcs_thresholds_db=((5, -10.0),),
            ),
        )
        orig_init = PuschLink.__init__
        built = []

        def count_init(self_link, link_cfg, *args, **kwargs):
            built.append((link_cfg.pusch.rank, link_cfg.pusch.tpmi, link_cfg.carrier.slot_number))
            return orig_init(self_link, link_cfg, *args, **kwargs)

        with patch.object(PuschLink, "__init__", count_init):
            simulate(cfg)
        # 1 reference link (slot 0) + 4 U-slots (2, 7, 12, 17); all TPMIs fold to tpmi=0.
        self.assertTrue(all(tpmi == 0 for _, tpmi, _ in built))
        self.assertLessEqual(len(built), 5)

    def test_phy_graph_cache_handles_many_distinct_batch_sizes(self):
        from pusch_baseline.link import make_adaptive_phy_graph_cache

        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            channel=replace(base.channel, kind="custom", num_rx_ant=2, estimator="lmmse"),
        )
        cache = make_adaptive_phy_graph_cache()
        link = PuschLink(cfg, external_channel=True, phy_graph_cache=cache)
        no = link.noise_variance(30.0)
        for bs in range(1, 11):
            h = torch.ones((bs, 1, 2, 1, 1, 14, 48), dtype=torch.complex64)
            payload = torch.randint(0, 2, (bs, 1, link.tb_size_bits), dtype=torch.float32,
                                    generator=torch.Generator().manual_seed(100 + bs))
            noise = torch.zeros((bs, 1, 2, 14, 48), dtype=torch.complex64)
            for _ in range(2):
                self.assertEqual(
                    link.count_block_errors(bs, no, channel_response=h, payload=payload, standard_noise=noise),
                    0,
                )
        cache.cache_clear()

    def test_precoder_folded_grant_metadata_omits_synthetic_power(self):
        base = SimulationConfig()
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            pusch=replace(base.pusch, num_antenna_ports=2, rank=2, precoding="non-codebook", tpmi=0),
            channel=replace(base.channel, kind="custom", num_rx_ant=2, estimator="lmmse"),
        )
        folded = PuschLink(cfg, external_channel=True, precoder_folded=True)
        self.assertTrue(folded.grant_metadata.get("precoder_folded"))
        self.assertIsNone(folded.grant_metadata["expected_tx_data_re_power"])
        self.assertIsNone(folded.grant_metadata["effective_tx_data_re_power"])

        unfolded = PuschLink(cfg, external_channel=True, precoder_folded=False)
        self.assertNotIn("precoder_folded", unfolded.grant_metadata)
        self.assertAlmostEqual(unfolded.grant_metadata["expected_tx_data_re_power"], 2.0)
        self.assertAlmostEqual(unfolded.grant_metadata["effective_tx_data_re_power"], 1.0)

        with self.assertRaises(ValueError):
            PuschLink(cfg, external_channel=False, precoder_folded=True)
