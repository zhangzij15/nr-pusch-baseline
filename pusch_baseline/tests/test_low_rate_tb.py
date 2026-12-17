from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import unittest

import torch
from sionna.phy import config as sionna_config

from pusch_baseline import SimulationConfig, load_config
from pusch_baseline.link import PuschLink, _pusch_config, make_adaptive_phy_graph_cache
from pusch_baseline.low_rate_tb import low_rate_plan, low_rate_tb


CONFIG = Path(__file__).parents[1] / "configs" / "cdl_c_4t64r_codebooks_long.json"


class LowRateTbTests(unittest.TestCase):
    def test_shared_codec_accepts_separately_compiled_slot_links(self):
        config = load_config(CONFIG)
        config = replace(config, adaptation=None, channel=replace(config.channel, kind="custom", num_rx_ant=1))
        h = torch.ones((2, 1, 1, 1, 4, 14, 576), dtype=torch.complex64)
        self.addCleanup(setattr, sionna_config, "seed", sionna_config.seed)
        sionna_config.seed = 42
        for mcs in (0, 4):
            cache = {}
            graphs = make_adaptive_phy_graph_cache()
            for slot in (2, 7):
                with self.subTest(mcs=mcs, slot=slot):
                    link = PuschLink(
                        replace(config, carrier=replace(config.carrier, slot_number=slot),
                                pusch=replace(config.pusch, mcs_index=mcs)),
                        external_channel=True, tb_decoder_cache=cache, phy_graph_cache=graphs,
                    )
                    rng = torch.Generator().manual_seed(42 + slot)
                    inputs = dict(
                        channel_response=h,
                        payload=torch.randint(2, (2, 1, link.tb_size_bits), generator=rng),
                        standard_noise=torch.randn(2, 1, 1, 14, 576, dtype=torch.complex64, generator=rng),
                    )
                    for _ in range(2):
                        self.assertEqual(link.count_block_errors(2, link.noise_variance(30), **inputs), 0)

    def test_table_one_low_rates_decode_on_the_native_pusch_grid(self):
        config = load_config(CONFIG)
        config = replace(config, adaptation=None, channel=replace(config.channel, kind="custom", num_rx_ant=1))
        h = torch.ones((1, 1, 1, 1, 4, 14, 576), dtype=torch.complex64)
        self.addCleanup(setattr, sionna_config, "seed", sionna_config.seed)
        sionna_config.seed = 42
        cache = {}
        for mcs in (0, 1, 2, 3, 4, 5):
            with self.subTest(mcs=mcs):
                link = PuschLink(
                    replace(config, pusch=replace(config.pusch, mcs_index=mcs)),
                    external_channel=True, tb_decoder_cache=cache, allow_low_rate=True,
                )
                self.assertEqual(link.grant_metadata["coded_bits"], 13824)
                self.assertEqual(link.count_block_errors(1, link.noise_variance(30), channel_response=h), 0)

    def test_rate_matched_bits_match_matlab_ulsch(self):
        # MATLAB R2024b nrULSCH with QPSK, one layer, E=13824 and RV=0.
        hashes = {
            0: "a26e0f641b51d7be01488f720060d5666b3bcca0c997ab469833ea4e17a46ce9",
            1: "a61736a5a6effc864a319635479d935907e046de79bafbf5cda081ffeb45634e",
            2: "489dd981ac9688f62ddf91b20098f24cc58a13a5a9e4dca1b0bdb4dd80936f31",
            4: "8afb66e0c8181fc05c462f9dca02e87e580c2bed6d6b6990399255dea9b604b8",
        }
        config = load_config(CONFIG)
        for mcs, expected in hashes.items():
            with self.subTest(mcs=mcs):
                pc = _pusch_config(replace(config, pusch=replace(config.pusch, mcs_index=mcs)))
                plan = low_rate_plan(pc)
                codec, _ = low_rate_tb(pc, plan, config.precision, None)
                index = torch.arange(plan.tb_size)
                payload = ((7 * index + index % 11) % 17 < 8).float()[None, None]
                # Remove the PUSCH-specific scrambling, which nrULSCH leaves to nrPUSCH.
                coded = codec._scrambler(codec.encode(payload)).cpu().numpy().astype("uint8")
                self.assertEqual(sha256(coded.tobytes()).hexdigest(), expected)

    def test_grant_size_and_codeword_match_matlab_at_bg_and_tbs_boundaries(self):
        from sionna.phy.fec.scrambling import TB5GScrambler

        # nrTBS and nrULSCH, RV0, 144 data RE per PRB and the payload below.
        cases = (
            (2, 9, 384, "2f87f04b3eea69fabd36c0eaed8016708f7b070c20b90e33b13f7f26e8113d91"),
            (20, 9, 3824, "2b1b5d6cc11ae9ca6cfa75a36b8d523b6ac811e6c26d4fe4bbd41f56f207ef53"),
            (38, 9, 7296, "f99fe5cf3440e9147be6325affd08763860f026c72c5d88eafb681dca1187b6a"),
            (57, 28, 46104, "33332ee7175283f616b12e08b809d5d6edbef29df7593d9a0b9c05dd84e56637"),
        )
        base = SimulationConfig()
        scrambler = TB5GScrambler(n_rnti=base.pusch.rnti, n_id=base.carrier.cell_id,
                                  channel_type="PUSCH", binary=True)
        for prb, mcs, tbs, digest in cases:
            with self.subTest(prb=prb, mcs=mcs):
                cfg = replace(base, carrier=replace(base.carrier, n_size_grid=prb),
                              pusch=replace(base.pusch, mcs_index=mcs))
                link = PuschLink(cfg)
                self.assertEqual(link.tb_size_bits, tbs)
                self.assertEqual(link.grant_metadata["tb_size_bits"], tbs)
                index = torch.arange(tbs)
                payload = ((7 * index + index % 11) % 17 < 8).float()[None, None]
                coded = scrambler(link._transmitter._tb_encoder(payload)).cpu().numpy().astype("uint8")
                self.assertEqual(sha256(coded.tobytes()).hexdigest(), digest)
                self.assertEqual(link.count_block_errors(1, link.noise_variance(30)), 0)

    def test_tbs_rounds_exact_half_up_for_short_grant(self):
        base = SimulationConfig()
        cfg = replace(base, carrier=replace(base.carrier, n_size_grid=32),
                      pusch=replace(base.pusch, mcs_index=12, symbol_allocation=(0, 10)))
        # nrTBS('16QAM',1,32,96,434/1024). (N_info - 24) / 128 = 40.5.
        self.assertEqual(_pusch_config(cfg).tb_size, 5248)

    def test_fixed_grant_simulate_supports_low_rate_mcs_across_all_tables(self):
        from pusch_baseline import SimulationConfig, simulate

        base = SimulationConfig()
        base = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=12),
            sweep=replace(base.sweep, snr_db=(25.0,), num_tb_per_snr=2, batch_size=2, seed=7),
        )
        for mcs_table in (1, 2, 3):
            with self.subTest(mcs_table=mcs_table):
                cfg = replace(base, pusch=replace(base.pusch, mcs_table=mcs_table, mcs_index=0))
                run = simulate(cfg)
                point, = run["points"]
                self.assertEqual((point["num_tb"], point["tb_errors"]), (2, 0))

    def test_low_rate_extension_supports_16qam_on_large_nr_bandwidths(self):
        from pusch_baseline import SimulationConfig, simulate
        from pusch_baseline.config import AdaptationSettings, OllaSettings

        base = SimulationConfig()
        # 100 PRB Table 1 MCS 10 and 162 PRB Table 3 MCS 15 both use 16-QAM with
        # BG1 effective rate slightly below 1/3 (~0.330), triggering RV0 low-rate coding.
        for prb, mcs_table, mcs_index in ((100, 1, 10), (162, 3, 15)):
            with self.subTest(prb=prb, mcs_table=mcs_table, mcs_index=mcs_index):
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=prb),
                    pusch=replace(base.pusch, mcs_table=mcs_table, mcs_index=mcs_index),
                    sweep=replace(base.sweep, snr_db=(25.0,), num_tb_per_snr=2, batch_size=2, seed=11),
                )
                point, = simulate(cfg)["points"]
                self.assertEqual((point["num_tb"], point["tb_errors"]), (2, 0))

        adaptive_cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=100),
            pusch=replace(base.pusch, mcs_table=1, mcs_index=10),
            adaptation=AdaptationSettings(
                mcs_indices=(10,),
                olla=OllaSettings(warmup_tb=2, window_tb=2),
            ),
            sweep=replace(base.sweep, snr_db=(25.0,), num_tb_per_snr=2, seed=11),
        )
        point, = simulate(adaptive_cfg)["points"]
        self.assertEqual((point["num_tb"], point["tb_errors"]), (2, 0))

    def test_rejects_grants_exceeding_max_ldpc_coderate(self):
        base = SimulationConfig()
        unsupported = (
            # The single RV0 BG-mismatch grant with effective rate > 0.95 (k=304, n=312).
            ("rv0_bg_mismatch", 1, "A", (0, 5), 2, 2, 1, 28),
            # Short Mapping Type B grants whose TS 38.214 TBS + CRC exceeds 0.95 * E.
            ("map_b_prb1_t1_mcs0", 1, "B", (0, 2), 1, 2, 1, 0),
            ("map_b_prb1_t3_mcs0", 1, "B", (0, 2), 1, 2, 3, 0),
            ("map_b_prb4_t1_mcs28", 4, "B", (0, 2), 1, 2, 1, 28),
            ("map_b_prb4_t2_mcs27", 4, "B", (0, 2), 1, 2, 2, 27),
        )
        for name, prb, mapping, alloc, cfg_type, num_cdm, table, mcs in unsupported:
            with self.subTest(case=name):
                dmrs = replace(base.pusch.dmrs, config_type=cfg_type, num_cdm_groups_without_data=num_cdm)
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=prb),
                    pusch=replace(base.pusch, mapping_type=mapping, symbol_allocation=alloc,
                                  mcs_table=table, mcs_index=mcs, dmrs=dmrs),
                )
                with self.assertRaises(ValueError):
                    _pusch_config(cfg)
                with self.assertRaises(ValueError):
                    PuschLink(cfg, external_channel=True)

        # Direct low_rate_plan check when a valid PUSCHConfig is mutated to r > 0.95.
        dmrs_t2 = replace(base.pusch.dmrs, config_type=2, num_cdm_groups_without_data=2)
        valid_cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=1),
            pusch=replace(base.pusch, mapping_type="A", symbol_allocation=(0, 5),
                          mcs_table=1, mcs_index=5, dmrs=dmrs_t2),
        )
        pc = _pusch_config(valid_cfg)
        pc.tb.mcs_index = 28
        with self.assertRaises(ValueError):
            low_rate_plan(pc)
