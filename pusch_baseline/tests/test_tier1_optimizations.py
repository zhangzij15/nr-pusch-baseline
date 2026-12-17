"""Parity, edge-case, and sharing tests for Tier-1 lossless performance optimizations."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import Demapper
from sionna.phy.mimo import StreamManagement
from sionna.phy.nr import PUSCHConfig, TBDecoder, TBEncoder
from sionna.phy.ofdm import LinearDetector, ResourceGrid

from pusch_baseline import SimulationConfig, load_config, simulate
from pusch_baseline.config import AdaptationSettings
from pusch_baseline.dmrs_lmmse import DmrsLmmseEstimator
from pusch_baseline.fast_ldpc import FastLDPC5GDecoder, FastTBDecoder, _phi_exact
from pusch_baseline.link import PuschLink, _pusch_config
from pusch_baseline.mcs_waterfall import simulate_mcs_curve
from pusch_baseline.mcs_waterfall_channel import write_channel_bank
from pusch_baseline.paired_inputs import (
    paired_payload_bits, paired_pusch_inputs, write_paired_noise_memmap,
)
from pusch_baseline.rank_one_detector import RankOneDetector
from pusch_baseline.simulation import default_intra_threads


class Tier1OptimizationTests(unittest.TestCase):
    def test_fast_ldpc_phi_ceiling_symmetry_and_exact_parity_with_sionna(self):
        # Exact zero at float32 ceiling 16.635532 preserves zero-LLR symmetry.
        ceil_f32 = torch.tensor([16.635532, 20.0, 100.0], dtype=torch.float32)
        np.testing.assert_array_equal(_phi_exact(ceil_f32, 8.5e-8, 16.635532).numpy(), 0.0)

        rng = torch.Generator().manual_seed(2026)
        cases = (
            ("single", torch.float32, "bg1", 1600, 3200, True),
            ("single", torch.float32, "bg2", 840, 4200, False),
            ("double", torch.float64, "bg1", 1600, 3200, True),
            ("double", torch.float64, "bg2", 840, 4200, False),
        )
        for precision, rdtype, bg, k, n, prune in cases:
            with self.subTest(precision=precision, bg=bg, prune=prune):
                enc = LDPC5GEncoder(k, n, bg=bg, precision=precision)
                bits = torch.randint(0, 2, (3, k), dtype=rdtype, generator=rng)
                cw = enc(bits)
                llr = (2.0 * cw - 1.0) * 1.4 + torch.randn(cw.shape, dtype=rdtype, generator=rng).to(cw.device) * 1.8

                ref_hard = LDPC5GDecoder(enc, hard_out=True, prune_pcm=prune, precision=precision)
                fast_hard = FastLDPC5GDecoder(enc, hard_out=True, prune_pcm=prune, precision=precision)
                compiled = torch.compile(fast_hard, backend="eager", fullgraph=True, isolate_recompiles=True)
                with torch.no_grad():
                    expected_h = ref_hard(llr)
                    got_h = fast_hard(llr)
                    comp_h = compiled(llr)
                self.assertTrue(torch.equal(got_h, expected_h))
                self.assertTrue(torch.equal(comp_h, expected_h))

                # Also check num_iter=0 and return_infobits=False soft outputs.
                ref_soft = LDPC5GDecoder(
                    enc, hard_out=False, return_infobits=False, prune_pcm=prune, precision=precision,
                )
                fast_soft = FastLDPC5GDecoder(
                    enc, hard_out=False, return_infobits=False, prune_pcm=prune, precision=precision,
                )
                with torch.no_grad():
                    expected_s = ref_soft(llr)
                    got_s = fast_soft(llr)
                    expected_0 = ref_hard(llr, num_iter=0)
                    got_0 = fast_hard(llr, num_iter=0)
                self.assertTrue(torch.equal(got_0, expected_0))
                tol = 5e-5 if precision == "single" else 1e-11
                np.testing.assert_allclose(got_s.cpu().numpy(), expected_s.cpu().numpy(), atol=tol, rtol=tol)

        # Verify FastTBDecoder matches Sionna TBDecoder on multi-CB transport block.
        tb_enc = TBEncoder(
            target_tb_size=9224, num_coded_bits=13824, target_coderate=679 / 1024,
            num_bits_per_symbol=2, n_rnti=1, n_id=1, precision="single",
        )
        ref_tb = TBDecoder(tb_enc, precision="single")
        fast_tb = FastTBDecoder(tb_enc, precision="single")
        payload = torch.randint(0, 2, (3, 1, 9224), dtype=torch.float32, generator=rng)
        coded = tb_enc(payload)
        llr_tb = (2.0 * coded - 1.0) * 2.5 + torch.randn(coded.shape, dtype=torch.float32, generator=rng).to(coded.device) * 2.0
        with torch.no_grad():
            rb, rc = ref_tb(llr_tb)
            fb, fc = fast_tb(llr_tb)
        self.assertTrue(torch.equal(fb, rb))
        self.assertTrue(torch.equal(fc, rc))

    def test_rank_one_detector_1d_pam_nonfull_mask_and_extreme_y_guard(self):
        base = SimulationConfig()
        # Test both full-symbol mask (num_cdm=2) and shared data/pilot symbol mask (num_cdm=1).
        for num_cdm in (2, 1):
            cfg = replace(
                base,
                carrier=replace(base.carrier, n_size_grid=4),
                pusch=replace(base.pusch, dmrs=replace(base.pusch.dmrs, num_cdm_groups_without_data=num_cdm)),
            )
            grid = PuschLink(cfg, external_channel=True).resource_grid
            for precision, rdtype, cdtype, tol in (
                ("single", torch.float32, torch.complex64, 5e-4),
                ("double", torch.float64, torch.complex128, 1e-10),
            ):
                for qam_bits in (2, 4, 6, 8):
                    with self.subTest(num_cdm=num_cdm, precision=precision, qam_bits=qam_bits):
                        det = RankOneDetector(grid, qam_bits, precision=precision)
                        self.assertEqual(det._all_symbols_full, num_cdm == 2)
                        native = LinearDetector(
                            "lmmse", "bit", "maxlog", grid,
                            StreamManagement(np.ones((1, 1), bool), 1),
                            "qam", qam_bits, precision=precision,
                        )
                        rng = np.random.default_rng(100 + qam_bits + num_cdm)
                        shape = (2, 1, 4, 14, grid.fft_size)
                        h = torch.tensor(
                            rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=cdtype,
                        )[:, :, :, None, None]
                        y = torch.tensor(
                            rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=cdtype,
                        )
                        ev = torch.tensor(0.08, dtype=rdtype)
                        no = torch.tensor(0.35, dtype=rdtype)
                        got = det(y, h, ev, no)
                        expected = native(y, h, ev, no)
                        np.testing.assert_allclose(got.cpu().numpy(), expected.cpu().numpy(), atol=tol, rtol=tol)

        # Extreme y >= 1e37 (f32) and 1e307 (f64) with 64 RX antennas must stay finite under fullgraph=True.
        grid = PuschLink(replace(base, carrier=replace(base.carrier, n_size_grid=2)), external_channel=True).resource_grid
        for precision, rdtype, cdtype, y_val in (
            ("single", torch.float32, torch.complex64, 1e37),
            ("single", torch.float32, torch.complex64, 1e-36),
            ("double", torch.float64, torch.complex128, 1e307),
        ):
            with self.subTest(precision=precision, y_val=y_val):
                det = RankOneDetector(grid, 6, precision=precision)
                compiled = torch.compile(det, backend="eager", fullgraph=True, isolate_recompiles=True)
                yt = torch.full((1, 1, 64, 14, grid.fft_size), y_val, dtype=cdtype)
                ht = torch.full((1, 1, 64, 1, 1, 14, grid.fft_size), y_val, dtype=cdtype)
                llr = compiled(yt, ht, torch.tensor(0.0, dtype=rdtype), torch.tensor(1.0, dtype=rdtype))
                self.assertTrue(torch.isfinite(llr).all().item())

        # Direct 1D PAM demapper parity vs Sionna Demapper on 64-QAM and 256-QAM including no=inf.
        det_ref = Demapper("maxlog", "qam", 8, precision="double")
        det_fast = RankOneDetector(grid, 8, precision="double")
        yr = torch.tensor([[[[0.0, 0.3, -1.1, 0.75]]]], dtype=torch.float64, device=det_fast.device)
        yi = torch.tensor([[[[0.0, -0.9, 0.4, -0.25]]]], dtype=torch.float64, device=det_fast.device)
        no_v = torch.tensor([[[[float("inf"), 0.2, 0.5, 0.05]]]], dtype=torch.float64, device=det_fast.device)
        np.testing.assert_allclose(
            det_fast._demap_1d(yr, yi, no_v).cpu().numpy(),
            det_ref(torch.complex(yr, yi), no_v).cpu().numpy(),
            atol=1e-12, rtol=1e-12,
        )

    def test_dmrs_lmmse_handles_nulled_guard_and_dc_subcarriers(self):
        rg = ResourceGrid(
            num_ofdm_symbols=14, fft_size=32, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1,
            num_guard_carriers=(3, 3), dc_null=True,
            pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[2, 11],
            precision="double",
        )
        est = DmrsLmmseEstimator(rg, 1e-7, 50.0, precision="double")
        self.assertTrue(est._has_null_subcarriers)
        y = torch.ones((1, 1, 2, 14, 32), dtype=torch.complex128)
        h_hat, err_var = est(y, torch.tensor(0.1, dtype=torch.float64))
        self.assertEqual(h_hat.shape[-1], rg.num_effective_subcarriers)
        self.assertTrue(torch.isfinite(h_hat).all().item())
        self.assertTrue(torch.isfinite(err_var).all().item())

    def test_explicit_dmrs_ids_select_and_share_the_correct_pilot_grid(self):
        base = SimulationConfig()
        component_cache = {}
        grids = []
        for n_id in (None, 37, (37, 37), (37, 81)):
            cfg = replace(base, carrier=replace(base.carrier, n_size_grid=4),
                          pusch=replace(base.pusch, dmrs=replace(base.pusch.dmrs, n_id=n_id, n_scid=1)))
            cfg.validate()
            link = PuschLink(cfg, external_channel=True, component_cache=component_cache)
            grids.append(link.resource_grid)
        self.assertIs(grids[1], grids[2])
        for other in (grids[0], grids[3]):
            self.assertIsNot(grids[1], other)
            self.assertFalse(torch.equal(grids[1].pilot_pattern.pilots, other.pilot_pattern.pilots))

    def test_pusch_link_component_sharing_and_vectorized_dmrs_grid(self):
        base = SimulationConfig()
        # Vectorized _NrPuschConfig.dmrs_grid must match stock PUSCHConfig.dmrs_grid bit-for-bit.
        for cfg_type, length, num_cdm, ports, rank in (
            (1, 1, 2, (0,), 1),
            (1, 2, 2, (0, 1, 2, 3), 4),
            (2, 1, 2, (0, 1), 2),
            (2, 2, 3, (0, 1, 6, 7), 4),
        ):
            with self.subTest(cfg_type=cfg_type, length=length, rank=rank):
                cfg = replace(
                    base,
                    carrier=replace(base.carrier, n_size_grid=8, slot_number=7),
                    pusch=replace(
                        base.pusch, num_antenna_ports=rank, rank=rank, precoding="non-codebook",
                        dmrs=replace(base.pusch.dmrs, config_type=cfg_type, length=length,
                                     num_cdm_groups_without_data=num_cdm, port_set=ports),
                    ),
                )
                pc = _pusch_config(cfg)
                expected = PUSCHConfig.dmrs_grid.fget(pc)
                np.testing.assert_array_equal(pc.dmrs_grid, expected)

        # Component sharing reuses grid/estimator across MCS, detector across slots, TBEncoder across slots.
        tb_cache = {}
        comp_cache = {}
        c5_s2 = replace(base, carrier=replace(base.carrier, n_size_grid=6, slot_number=2),
                        pusch=replace(base.pusch, mcs_index=5),
                        channel=replace(base.channel, kind="tdl", num_rx_ant=4, estimator="lmmse"))
        c5_s7 = replace(c5_s2, carrier=replace(c5_s2.carrier, slot_number=7))
        c9_s2 = replace(c5_s2, pusch=replace(c5_s2.pusch, mcs_index=9))

        l_5_2 = PuschLink(c5_s2, external_channel=True, tb_decoder_cache=tb_cache, component_cache=comp_cache)
        l_5_7 = PuschLink(c5_s7, external_channel=True, tb_decoder_cache=tb_cache, component_cache=comp_cache)
        l_9_2 = PuschLink(c9_s2, external_channel=True, tb_decoder_cache=tb_cache, component_cache=comp_cache)

        self.assertIs(l_5_2._transmitter._tb_encoder, l_5_7._transmitter._tb_encoder)
        self.assertIs(l_5_2._receiver._tb_decoder, l_5_7._receiver._tb_decoder)
        self.assertIs(l_5_2.resource_grid, l_9_2.resource_grid)
        self.assertIs(l_5_2._receiver._channel_estimator, l_9_2._receiver._channel_estimator)
        # Same QAM order (QPSK) -> RankOneDetector shared across both slots and MCS.
        self.assertIs(l_5_2._receiver._mimo_detector, l_5_7._receiver._mimo_detector)
        self.assertIs(l_5_2._receiver._mimo_detector, l_9_2._receiver._mimo_detector)
        # tb_decoder_cache stays strictly 1 key per TB codec (MCS 5 and MCS 9 -> 2 keys).
        self.assertEqual(len(tb_cache), 2)

        # Adaptive DSUDD builds reference_link on actual first U-slot (slot 2), not unused D-slot 0.
        cfg_tdd = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4, slot_number=0),
            pusch=replace(base.pusch, num_antenna_ports=4, rank=1, precoding="codebook", mcs_index=5),
            channel=replace(base.channel, kind="tdl", num_rx_ant=2, estimator="perfect"),
            sweep=replace(base.sweep, snr_db=(20.0,), num_tb_per_snr=4, seed=9),
            adaptation=AdaptationSettings(
                tdd_pattern="DSUDD", srs_period_slots=5,
                rank_tpmi_candidates=((1, 0), (1, 1)),
                mcs_thresholds_db=((5, -10.0),),
            ),
        )
        built_slots = []
        orig_init = PuschLink.__init__

        def record_init(self_link, link_cfg, *args, **kwargs):
            built_slots.append(link_cfg.carrier.slot_number)
            return orig_init(self_link, link_cfg, *args, **kwargs)

        with patch.object(PuschLink, "__init__", record_init):
            simulate(cfg_tdd)
        self.assertNotIn(0, built_slots)
        self.assertEqual(set(built_slots), {2, 7, 12, 17})

    def test_default_intra_threads_scales_cleanly_across_cpu_counts(self):
        self.assertEqual(default_intra_threads(1, cpu_count=32), 16)
        self.assertEqual(default_intra_threads(2, cpu_count=32), 8)
        self.assertEqual(default_intra_threads(4, cpu_count=32), 4)
        self.assertEqual(default_intra_threads(8, cpu_count=32), 2)
        self.assertEqual(default_intra_threads(16, cpu_count=32), 1)
        self.assertEqual(default_intra_threads(32, cpu_count=32), 1)
        self.assertEqual(default_intra_threads(1, cpu_count=8), 4)
        self.assertEqual(default_intra_threads(2, cpu_count=8), 2)
        self.assertEqual(default_intra_threads(1, cpu_count=2), 2)
        self.assertEqual(default_intra_threads(4, cpu_count=2), 1)
        self.assertEqual(default_intra_threads(1, cpu_count=1), 1)

    def test_waterfall_noise_memmap_is_bit_exact_and_falls_back_cleanly(self):
        for precision, rdtype, cdtype in (
            ("single", torch.float32, np.complex64),
            ("double", torch.float64, np.complex128),
        ):
            # Test both small (<16, serial) and >=16 (threaded) paths.
            for count, tail in ((4, (1, 2, 14, 24)), (20, (1, 4, 14, 96))):
                with self.subTest(precision=precision, count=count), TemporaryDirectory() as temp:
                    indices = np.arange(2, 2 + 5 * count, 5, dtype=np.int64)
                    noise_path = Path(temp) / "noise.npy"
                    write_paired_noise_memmap(123, indices, tail, cdtype, noise_path)
                    bits_arr = paired_payload_bits(123, indices, 384)
                    ref_bits, ref_noise = paired_pusch_inputs(123, indices, 384, tail, rdtype, "cpu")
                    got_noise = np.load(noise_path)
                    np.testing.assert_array_equal(bits_arr, ref_bits.numpy().astype(np.uint8))
                    np.testing.assert_array_equal(got_noise, ref_noise.numpy())

        # End-to-end simulate_mcs_curve matches identically with noise.npy, without noise.npy, and with seed override.
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            cfg,
            carrier=replace(cfg.carrier, n_size_grid=4),
            channel=replace(cfg.channel, kind="tdl", num_rx_ant=2, estimator="lmmse"),
            adaptation=replace(cfg.adaptation, channel_evolution="continuous"),
        )
        with TemporaryDirectory() as temp:
            bank_dir = Path(temp)
            write_channel_bank(cfg, [-12.0, -4.0], 8, bank_dir)
            self.assertTrue((bank_dir / "noise.npy").is_file())
            with_noise = simulate_mcs_curve(cfg, bank_dir, 5, 4, snr_points=[-12.0, -4.0])

            # Overriding seed bypasses noise.npy cleanly.
            alt_cfg = replace(cfg, sweep=replace(cfg.sweep, seed=cfg.sweep.seed + 1))
            with_alt_seed = simulate_mcs_curve(alt_cfg, bank_dir, 5, 4, snr_points=[-12.0, -4.0])

            # Deleting noise.npy falls back cleanly and matches bit-identically.
            (bank_dir / "noise.npy").unlink()
            without_noise = simulate_mcs_curve(cfg, bank_dir, 5, 4, snr_points=[-12.0, -4.0])
            without_noise_alt = simulate_mcs_curve(alt_cfg, bank_dir, 5, 4, snr_points=[-12.0, -4.0])

        self.assertEqual(with_noise, without_noise)
        self.assertEqual(with_alt_seed, without_noise_alt)


if __name__ == "__main__":
    unittest.main()
