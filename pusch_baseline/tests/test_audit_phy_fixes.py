"""Regression tests for PHY audit fixes across link, LDPC, LMMSE, detector, and paired inputs."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch
from sionna.phy.fec.ldpc import LDPC5GEncoder
from sionna.phy.fec.scrambling import TB5GScrambler
from sionna.phy.nr import PUSCHConfig, PUSCHLSChannelEstimator, PUSCHPilotPattern
from sionna.phy.ofdm import PilotPattern, ResourceGrid

from pusch_baseline.config import CarrierSettings, ChannelSettings, DmrsSettings, PuschSettings, SimulationConfig
from pusch_baseline.dmrs_lmmse import DmrsLmmseEstimator
from pusch_baseline.fast_ldpc import FastLDPC5GDecoder, FastTBDecoder
from pusch_baseline.link import (
    PairedCir,
    PuschLink,
    _DmrsLsEstimator,
    _NrPuschConfig,
    _OrientationSampledCdl,
    _fast_prng_seq,
    _graph_batch_key,
    _prime_tb_scrambler,
    _pusch_config,
    make_adaptive_phy_graph_cache,
    precoder_amplitude_scale,
)
from pusch_baseline.low_rate_tb import LowRatePlan, LowRateTb, low_rate_plan
from pusch_baseline.paired_inputs import paired_pusch_inputs, write_paired_noise_memmap
from pusch_baseline.rank_one_detector import RankOneDetector


class PhyAuditFixesTests(unittest.TestCase):
    def test_dmrs_lmmse_dc_null_uses_physical_subcarrier_covariance(self):
        rg_base = ResourceGrid(
            num_ofdm_symbols=14, fft_size=64, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, num_guard_carriers=(4, 4), dc_null=True,
            pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[2, 11], precision="double",
        )
        eff = rg_base.effective_subcarrier_ind
        mask = np.zeros((1, 1, 14, len(eff)), dtype=bool)
        mask[0, 0, 2, ::2] = True
        mask[0, 0, 11, ::2] = True
        pilots = np.ones((1, 1, int(mask.sum())), dtype=np.complex128)
        rg = ResourceGrid(
            num_ofdm_symbols=14, fft_size=64, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, num_guard_carriers=(4, 4), dc_null=True,
            pilot_pattern=PilotPattern(mask, pilots, precision="double"), precision="double",
        )
        delay_s = 1000e-9
        est = DmrsLmmseEstimator(rg, delay_s, 0.0, precision="double")
        h_true = np.exp(-2j * np.pi * (eff - 32) * 30e3 * delay_s)
        y = torch.zeros(1, 1, 1, 14, 64, dtype=torch.complex128)
        for sym in (2, 11):
            y[0, 0, 0, sym, eff[::2]] = torch.from_numpy(h_true[::2])
        h_hat, _ = est(y, 1e-2)

        # Match dense Wiener posterior built with exact physical FFT subcarrier indices.
        p_idx = np.arange(0, len(eff), 2)
        fscale = 2 * np.pi * delay_s * 30e3
        r_full = 1.0 / (1.0 + 1j * fscale * (eff[:, None] - eff[p_idx][None, :]))
        r_pp = r_full[p_idx]
        h_exact = r_full @ np.linalg.solve(r_pp + 0.5e-2 * np.eye(len(p_idx)), h_true[p_idx])
        err_ours = np.abs(h_hat[0, 0, 0, 0, 0, 2].cpu().numpy() - h_true).max()
        err_exact = np.abs(h_exact - h_true).max()
        self.assertLess(err_ours, 0.025)
        self.assertLess(abs(err_ours - err_exact), 0.015)

    def test_dmrs_lmmse_extreme_amplitudes_weak_noiseless_and_init_validation(self):
        pc1 = PUSCHConfig()
        pc1.carrier.n_size_grid = 4
        pp1 = PUSCHPilotPattern([pc1], precision="single")
        rg1 = ResourceGrid(
            num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, pilot_pattern=pp1, precision="single",
        )
        est1 = DmrsLmmseEstimator(rg1, 100e-9, 50.0, precision="single")
        compiled1 = torch.compile(est1, backend="eager", fullgraph=True, isolate_recompiles=True)
        pgrid1 = torch.zeros(14, 48, dtype=torch.complex64, device=pp1.pilots.device)
        pgrid1[pp1.mask[0, 0].bool()] = pp1.pilots[0, 0]

        # High amplitude (1e38) and subnormal amplitude (1e-40, no=0) must stay finite without NaN.
        for scale, no_val in ((1e38, 1.0), (1e-40, 0.0)):
            with self.subTest(scale=scale, no=no_val):
                y = torch.zeros(1, 1, 2, 14, 48, dtype=torch.complex64, device=pgrid1.device)
                y[0, 0, :] = pgrid1 * scale
                h_hat, err_var = compiled1(y, torch.tensor(no_val, dtype=torch.float32))
                self.assertTrue(torch.isfinite(h_hat).all().item())
                self.assertTrue(torch.isfinite(err_var).all().item())

        # Weak normal-float noiseless channels must keep physical h_hat instead of jumping to eps^2 fallback.
        for scale in (1e-15, 1e-18):
            with self.subTest(weak_scale=scale):
                y = torch.zeros(1, 1, 4, 14, 48, dtype=torch.complex64, device=pgrid1.device)
                y[0, 0, :] = pgrid1 * scale
                h_hat, err_var = compiled1(y, torch.tensor(0.0, dtype=torch.float32))
                self.assertTrue(torch.isfinite(h_hat).all().item())
                self.assertAlmostEqual(h_hat.abs().mean().item() / scale, 1.0, places=2)
                self.assertLess(err_var.max().item(), scale ** 2)

        # Rank-2 64R at extreme amplitude (5e36, 2e37) must not produce NaN.
        pc2 = PUSCHConfig()
        pc2.carrier.n_size_grid = 4
        pc2.num_antenna_ports = 2
        pc2.num_layers = 2
        pc2.dmrs.num_cdm_groups_without_data = 2
        pc2.dmrs.dmrs_port_set = [0, 2]
        pp2 = PUSCHPilotPattern([pc2], precision="single")
        rg2 = ResourceGrid(
            num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=2, pilot_pattern=pp2, precision="single",
        )
        est2 = DmrsLmmseEstimator(rg2, 100e-9, 50.0, precision="single")
        pgrid2 = torch.zeros(14, 48, dtype=torch.complex64, device=pp2.pilots.device)
        pgrid2[pp2.mask[0, 0].bool()] = pp2.pilots[0, 0]
        y2 = torch.zeros(1, 1, 64, 14, 48, dtype=torch.complex64, device=pgrid2.device)
        y2[0, 0, :] = pgrid2 * 2e37
        h2, e2 = est2(y2, torch.tensor(1.0, dtype=torch.float32))
        self.assertTrue(torch.isfinite(h2).all().item())
        self.assertTrue(torch.isfinite(e2).all().item())

        # Rank-4 64R at 1e38 (no=0) with active streams s0,s1 and missing s2,s3 must keep
        # fallback streams orthogonal to active streams in both eager and compiled modes.
        pc4 = PUSCHConfig()
        pc4.carrier.n_size_grid = 4
        pc4.num_antenna_ports = 4
        pc4.num_layers = 4
        pc4.dmrs.num_cdm_groups_without_data = 2
        pc4.dmrs.dmrs_port_set = [0, 1, 2, 3]
        pp4 = PUSCHPilotPattern([pc4], precision="single")
        rg4 = ResourceGrid(
            num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=4, pilot_pattern=pp4, precision="single",
        )
        est4 = DmrsLmmseEstimator(rg4, 100e-9, 50.0, precision="single")
        compiled4 = torch.compile(est4, backend="eager", fullgraph=True, isolate_recompiles=True)
        y4 = torch.zeros(1, 1, 64, 14, 48, dtype=torch.complex64, device=pp4.pilots.device)
        p0 = torch.zeros(14, 48, dtype=torch.complex64, device=pp4.pilots.device)
        p0[pp4.mask[0, 0].bool()] = pp4.pilots[0, 0]
        p1 = torch.zeros(14, 48, dtype=torch.complex64, device=pp4.pilots.device)
        p1[pp4.mask[0, 1].bool()] = pp4.pilots[0, 1]
        y4[0, 0, :8] = p0 * 1e38
        y4[0, 0, 8:16] = p1 * 1e38
        for runner in (est4, compiled4):
            h4, e4 = runner(y4, torch.tensor(0.0, dtype=torch.float32))
            self.assertTrue(torch.isfinite(h4).all().item())
            self.assertTrue(torch.isfinite(e4).all().item())
            # Normalize in float64 to measure cosine similarity without float32 norm overflow.
            cols = h4[0, 0, :, 0, :, 0, 0].to(torch.complex128)
            cols = cols / torch.linalg.vector_norm(cols, dim=0, keepdim=True)
            for active_s in (0, 1):
                for missing_s in (2, 3):
                    cos = (cols[:, active_s].conj() * cols[:, missing_s]).sum().abs().item()
                    self.assertLess(cos, 1e-4)
            cos_missing = (cols[:, 2].conj() * cols[:, 3]).sum().abs().item()
            self.assertLess(cos_missing, 1e-4)

        # Non-unit extreme pilot power (1e-25 and 1e25) must not overflow/underflow in float32 __init__.
        mask1_np = pp1.mask.cpu().numpy()
        pilots1_np = pp1.pilots.cpu().numpy()
        for p_amp in (1e-25, 1e25):
            with self.subTest(p_amp=p_amp), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pp_scaled = PilotPattern(mask1_np, pilots1_np * p_amp, precision="single")
                rg_s = ResourceGrid(
                    num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
                    num_tx=1, num_streams_per_tx=1, pilot_pattern=pp_scaled, precision="single",
                )
                est_s = DmrsLmmseEstimator(rg_s, 100e-9, 50.0, precision="single")
                self.assertEqual(len(caught), 0)
                self.assertTrue(torch.isfinite(est_s._groups[0].pilot_inv_amp).all().item())

        # num_tx > 1 must be rejected explicitly.
        mask2tx = np.concatenate([mask1_np, mask1_np], axis=0)
        pilots2tx = np.concatenate([pilots1_np, pilots1_np], axis=0)
        rg2tx = ResourceGrid(
            num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
            num_tx=2, num_streams_per_tx=1,
            pilot_pattern=PilotPattern(mask2tx, pilots2tx, precision="single"), precision="single",
        )
        with self.assertRaises(ValueError):
            DmrsLmmseEstimator(rg2tx, 100e-9, 50.0, precision="single")

    def test_rank_one_detector_isolates_batches_handles_empty_and_validates_rank(self):
        pc = PUSCHConfig()
        pc.carrier.n_size_grid = 4
        pp = PUSCHPilotPattern([pc], precision="single")
        rg = ResourceGrid(
            num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, pilot_pattern=pp, precision="single",
        )
        det4 = RankOneDetector(rg, 4, precision="single")
        compiled4 = torch.compile(det4, backend="eager", fullgraph=True, isolate_recompiles=True)

        gen = torch.Generator().manual_seed(7)
        y = torch.complex(torch.randn(4, 1, 4, 14, 48, generator=gen), torch.randn(4, 1, 4, 14, 48, generator=gen))
        h = torch.complex(
            torch.randn(4, 1, 4, 1, 1, 14, 48, generator=gen),
            torch.randn(4, 1, 4, 1, 1, 14, 48, generator=gen),
        )
        e = torch.full((4, 1, 1, 1, 1, 14, 48), 0.01, dtype=torch.float32)
        no = torch.tensor(0.1, dtype=torch.float32)
        llr_clean = compiled4(y, h, e, no)

        # Single NaN in batch[0] must not corrupt clean batches 1..3.
        y_nan = y.clone()
        y_nan[0, 0, 0, 0, 0] = complex(float("nan"), 0.0)
        llr_nan = compiled4(y_nan, h, e, no)
        self.assertTrue(torch.equal(llr_nan[1:], llr_clean[1:]))

        # B=1 fast path with one NaN RE must keep all other REs exact.
        y_b1_nan = y[:1].clone()
        y_b1_nan[0, 0, 0, 0, 0] = complex(float("nan"), 0.0)
        llr_b1_clean = compiled4(y[:1], h[:1], e[:1], no)
        llr_b1_nan = compiled4(y_b1_nan, h[:1], e[:1], no)
        self.assertTrue(torch.equal(llr_b1_nan[..., 4:], llr_b1_clean[..., 4:]))

        # inf in batch[0] must not disable overflow guard for batch[1]=1e38 (64R).
        det2 = RankOneDetector(rg, 2, precision="single")
        y_inf = torch.full((2, 1, 64, 14, 48), 1e38 + 0j, dtype=torch.complex64)
        y_inf[0, 0, 0, 0, 0] = complex(float("inf"), 0.0)
        h_inf = torch.full((2, 1, 64, 1, 1, 14, 48), 1e38 + 0j, dtype=torch.complex64)
        llr_inf = det2(y_inf, h_inf, torch.tensor(0.0), torch.tensor(1.0))
        llr_solo_38 = det2(y_inf[1:2], h_inf[1:2], torch.tensor(0.0), torch.tensor(1.0))
        self.assertTrue(torch.isfinite(llr_inf[1]).all().item())
        self.assertTrue(torch.equal(llr_inf[1], llr_solo_38[0]))

        # Mixed extreme scales (batch[0]=3e38, batch[1]=1e-44) must match solo bit-for-bit.
        y_mix = torch.full((2, 1, 64, 14, 48), 1e-44 + 0j, dtype=torch.complex64)
        y_mix[0] = 3e38 + 0j
        h_mix = torch.full((2, 1, 64, 1, 1, 14, 48), 1e-44 + 0j, dtype=torch.complex64)
        h_mix[0] = 3e38 + 0j
        llr_mix = det2(y_mix, h_mix, torch.tensor(0.0), torch.tensor(0.0))
        llr_solo_sub = det2(y_mix[1:2], h_mix[1:2], torch.tensor(0.0), torch.tensor(0.0))
        self.assertTrue(torch.equal(llr_mix[1], llr_solo_sub[0]))

        # Empty batch (B=0) returns empty tensor with exact trailing bit dimension.
        out_empty = det4(
            torch.empty(0, 1, 4, 14, 48, dtype=torch.complex64),
            torch.empty(0, 1, 4, 1, 1, 14, 48, dtype=torch.complex64),
            torch.empty(0, 1, 1, 1, 1, 14, 48, dtype=torch.float32),
            no,
        )
        self.assertEqual(tuple(out_empty.shape), (0, 1, 1, llr_clean.shape[-1]))

        # Multi-stream ResourceGrid and h_hat must raise ValueError.
        pc2 = PUSCHConfig()
        pc2.carrier.n_size_grid = 4
        pc2.num_antenna_ports = 2
        pc2.num_layers = 2
        rg2 = ResourceGrid(
            num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=2, pilot_pattern=PUSCHPilotPattern([pc2], precision="single"),
            precision="single",
        )
        with self.assertRaises(ValueError):
            RankOneDetector(rg2, 2, precision="single")
        with self.assertRaises(ValueError):
            det4(y[:1], torch.ones(1, 1, 4, 1, 2, 14, 48, dtype=torch.complex64), e[:1], no)

    def test_fast_ldpc_validates_call_num_iter_and_llr_max(self):
        enc = LDPC5GEncoder(100, 200)
        for bad_max in (-1.0, float("nan"), float("inf"), True, False):
            with self.subTest(llr_max=bad_max), self.assertRaises(ValueError):
                FastLDPC5GDecoder(enc, llr_max=bad_max)
        dec = FastLDPC5GDecoder(enc, num_iter=5, hard_out=False)
        x = torch.randn(2, 200)
        for bad_iter in (-1, -5, True, False, 1.5):
            with self.subTest(num_iter=bad_iter), self.assertRaises(ValueError):
                dec(x, num_iter=bad_iter)

    def test_prime_tb_scrambler_multistream_rank_and_axis_validation(self):
        scr = TB5GScrambler(n_rnti=[1, 2], n_id=[3, 4], binary=True)
        _prime_tb_scrambler(scr, 64)
        for shape in ((2, 64), (3, 2, 64), (2, 3, 2, 64)):
            ref = TB5GScrambler(n_rnti=[1, 2], n_id=[3, 4], binary=True)
            x = torch.randint(0, 2, shape, dtype=torch.float32, generator=torch.Generator().manual_seed(5))
            got = scr(x)
            exp = ref(x)
            self.assertEqual(got.shape, x.shape)
            self.assertTrue(torch.equal(got, exp))

        for bad_shape in ((64,), (4, 1, 64), (4, 3, 64)):
            with self.subTest(bad_shape=bad_shape), self.assertRaises(ValueError):
                scr(torch.zeros(bad_shape, dtype=torch.float32))

        scr1 = TB5GScrambler(n_rnti=[1], n_id=[3], binary=True)
        _prime_tb_scrambler(scr1, 64)
        with self.assertRaises(ValueError):
            scr1(torch.zeros((4, 2, 64), dtype=torch.float32))

    def test_nr_pusch_config_dmrs_grid_readonly_and_cache_invalidation(self):
        pc = _NrPuschConfig()
        pc.carrier.subcarrier_spacing = 60
        pc.carrier.n_size_grid = 8
        pc.symbol_allocation = [0, 12]
        g_norm = pc.dmrs_grid
        self.assertFalse(g_norm.flags.writeable)
        with self.assertRaises(ValueError):
            g_norm[0, 0, 2] = 999.0

        pc.carrier.cyclic_prefix = "extended"
        g_ext = pc.dmrs_grid
        pc_ext_fresh = _NrPuschConfig()
        pc_ext_fresh.carrier.subcarrier_spacing = 60
        pc_ext_fresh.carrier.n_size_grid = 8
        pc_ext_fresh.symbol_allocation = [0, 12]
        pc_ext_fresh.carrier.cyclic_prefix = "extended"
        np.testing.assert_array_equal(g_ext, pc_ext_fresh.dmrs_grid)

        pc.carrier.cyclic_prefix = "normal"
        pc.n_size_bwp = 4
        g_bwp = pc.dmrs_grid
        pc_bwp_fresh = _NrPuschConfig()
        pc_bwp_fresh.carrier.subcarrier_spacing = 60
        pc_bwp_fresh.carrier.n_size_grid = 8
        pc_bwp_fresh.symbol_allocation = [0, 12]
        pc_bwp_fresh.n_size_bwp = 4
        np.testing.assert_array_equal(g_bwp, pc_bwp_fresh.dmrs_grid)

        pc.carrier.cyclic_prefix = "extended"
        pc.carrier.subcarrier_spacing = 30
        with self.assertRaises(ValueError):
            _ = pc.dmrs_grid

    def test_pusch_link_validation_ls_precision_and_compile_batch_key(self):
        # precoder_folded=True with codebook precoding must raise ValueError.
        cfg_cb = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=4, rank=1, precoding="codebook", tpmi=0),
            channel=ChannelSettings(kind="tdl", num_rx_ant=4, estimator="lmmse"),
        )
        with self.assertRaises(ValueError):
            PuschLink(cfg_cb, external_channel=True, precoder_folded=True)

        # Unknown channel estimator must raise ValueError instead of silently running LS.
        cfg_bad_est = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="mmse"),
        )
        with self.assertRaises(ValueError):
            PuschLink(cfg_bad_est, external_channel=True)

        # Mismatched tx_grid shape must raise ValueError in count_block_errors.
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(mcs_index=10),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="lmmse"),
        )
        link = PuschLink(cfg, external_channel=True)
        payload4 = torch.randint(0, 2, (4, 1, link.tb_size_bits), dtype=torch.float32)
        grid1 = link.transmit_grid(payload4[:1])
        h4 = torch.ones(4, 1, 2, 1, 1, 14, 48, dtype=torch.complex64)
        n4 = torch.zeros(4, 1, 2, 14, 48, dtype=torch.complex64)
        with self.assertRaises(ValueError):
            link.count_block_errors(4, link.noise_variance(20.0), channel_response=h4, payload=payload4, standard_noise=n4, tx_grid=grid1)

        # _graph_batch_key recovers batch size when payload is None.
        self.assertEqual(_graph_batch_key((None, h4), {"tx_grid": grid1}), 4)
        self.assertEqual(_graph_batch_key((None,), {"tx_grid": grid1}), 1)
        cache = make_adaptive_phy_graph_cache()
        link_c = PuschLink(cfg, external_channel=True, phy_graph_cache=cache)
        for bs in range(1, 10):
            p = torch.randint(0, 2, (bs, 1, link_c.tb_size_bits), dtype=torch.float32)
            g = link_c.transmit_grid(p)
            h = torch.ones(bs, 1, 2, 1, 1, 14, 48, dtype=torch.complex64)
            sig = link_c.noiseless_signal(None, h, tx_grid=g)
            self.assertEqual(sig.shape[0], bs)
        cache.cache_clear()

        # _DmrsLsEstimator casts pilots to its own precision (double on single RG).
        pc_ls = _pusch_config(cfg)
        rg_single = link.resource_grid
        ours_d = _DmrsLsEstimator(rg_single, pc_ls, precision="double")
        native_d = PUSCHLSChannelEstimator(
            rg_single, dmrs_length=pc_ls.dmrs.length, dmrs_additional_position=pc_ls.dmrs.additional_position,
            num_cdm_groups_without_data=pc_ls.dmrs.num_cdm_groups_without_data,
            interpolation_type="lin", precision="double",
        )
        y_d = torch.randn(2, 1, 2, 14, 48, dtype=torch.complex128, generator=torch.Generator().manual_seed(3))
        h1, e1 = ours_d(y_d, torch.tensor(0.1, dtype=torch.float64))
        h2, e2 = native_d(y_d, torch.tensor(0.1, dtype=torch.float64))
        torch.testing.assert_close(h1, h2, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(e1, e2, atol=1e-12, rtol=1e-12)

    def test_low_rate_tb_selection_buffers_move_with_module(self):
        cfg = SimulationConfig(carrier=CarrierSettings(n_size_grid=4), pusch=PuschSettings(mcs_index=0))
        pc = _pusch_config(cfg)
        plan = low_rate_plan(pc)
        self.assertIsNotNone(plan)
        codec = LowRateTb(plan, int(pc.tb.num_bits_per_symbol), pc.n_rnti, pc.carrier.n_cell_id, "single")
        codec.to("meta")
        self.assertTrue(all(buf.device.type == "meta" for buf in codec._selection))

    def test_paired_inputs_bit_exact_and_cleans_up_on_write_failure(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "noise.npy"
            for rdtype, cdtype, utype in (
                (torch.float32, np.complex64, np.uint32),
                (torch.float64, np.complex128, np.uint64),
            ):
                write_paired_noise_memmap(17, range(4), (1, 2, 14, 24), cdtype, out)
                got = np.load(out)
                _, ref = paired_pusch_inputs(17, range(4), 16, (1, 2, 14, 24), rdtype, "cpu")
                np.testing.assert_array_equal(got.view(utype), ref.numpy().view(utype))
                out.unlink()

            # Empty indices and zero-dim tail shapes remain valid and clean.
            write_paired_noise_memmap(17, [], (1, 2, 14, 24), np.complex64, out)
            self.assertEqual(np.load(out).shape, (0, 1, 2, 14, 24))
            out.unlink()
            b_empty, n_empty = paired_pusch_inputs(17, [], 16, (1, 2, 14, 24), torch.float32, "cpu")
            self.assertEqual((tuple(b_empty.shape), tuple(n_empty.shape)), ((0, 1, 16), (0, 1, 2, 14, 24)))

            # Mid-write failure closes mmap cleanly and removes partial output file.
            out_fail = Path(temp) / "partial.npy"

            class _FailingGenerator:
                def standard_normal(self, *args, **kwargs):
                    raise RuntimeError("boom")

            with patch("pusch_baseline.paired_inputs.np.random.Generator", return_value=_FailingGenerator()):
                with self.assertRaises(RuntimeError):
                    write_paired_noise_memmap(17, [0, 1], (1, 2, 14, 24), np.complex64, out_fail)
            self.assertFalse(out_fail.exists())

    def test_fast_ldpc_tb_and_low_rate_tb_empty_middle_dims_and_validation(self):
        from sionna.phy.nr.tb_encoder import TBEncoder

        enc = LDPC5GEncoder(100, 200)
        for return_infobits, out_last in ((True, 100), (False, 200)):
            dec = FastLDPC5GDecoder(enc, num_iter=3, return_infobits=return_infobits)
            for shape in ((200,), (0, 200), (2, 0, 200), (2, 0, 3, 200)):
                with self.subTest(return_infobits=return_infobits, shape=shape):
                    out = dec(torch.empty(shape, dtype=torch.float32))
                    self.assertEqual(tuple(out.shape), (*shape[:-1], out_last))
            with self.assertRaises(ValueError):
                dec(torch.zeros((2, 199), dtype=torch.float32))

        tb_enc = TBEncoder(
            target_tb_size=100, num_coded_bits=400, target_coderate=0.5, num_bits_per_symbol=2, num_layers=1,
        )
        tb_dec = FastTBDecoder(tb_enc, num_bp_iter=3)
        for shape in ((0, 1, 400), (2, 0, 1, 400)):
            u_hat, crc_ok = tb_dec(torch.empty(shape, dtype=torch.float32))
            self.assertEqual(tuple(u_hat.shape), (*shape[:-1], 100))
            self.assertEqual(tuple(crc_ok.shape), shape[:-1])
        with self.assertRaises(ValueError):
            tb_dec(torch.zeros((1, 1, 399), dtype=torch.float32))

        cfg = SimulationConfig(carrier=CarrierSettings(n_size_grid=4), pusch=PuschSettings(mcs_index=0))
        pc = _pusch_config(cfg)
        plan = low_rate_plan(pc)
        self.assertIsNotNone(plan)
        codec = LowRateTb(plan, int(pc.tb.num_bits_per_symbol), pc.n_rnti, pc.carrier.n_cell_id, "single")
        for shape in ((codec.tb_size,), (0, 1, codec.tb_size), (2, 0, 1, codec.tb_size)):
            bits = torch.zeros(shape, dtype=torch.float32)
            coded = codec.encode(bits)
            decoded, crc = codec.decode(2.0 * coded - 1.0)
            self.assertEqual(tuple(decoded.shape), shape)
            self.assertEqual(tuple(crc.shape), shape[:-1])
        with self.assertRaises(ValueError):
            codec.encode(torch.zeros((1, 1, codec.tb_size - 1), dtype=torch.float32))
        with self.assertRaises(ValueError):
            codec.decode(torch.zeros((1, 1, 10), dtype=torch.float32))
        for bad_plan in (
            LowRatePlan(plan.tb_size, plan.cb_size, 8, 0, plan.cw_lengths, "bg2"),
            LowRatePlan(plan.tb_size, plan.cb_size, 16, 8, plan.cw_lengths, "bg2"),
            LowRatePlan(plan.tb_size, plan.cb_size, 16, 0, (), "bg2"),
            LowRatePlan(plan.tb_size, plan.cb_size, 16, 0, plan.cw_lengths, "bg9"),
        ):
            with self.subTest(bad_plan=bad_plan), self.assertRaises(ValueError):
                LowRateTb(bad_plan, 2, 1, 1, "single")

    def test_dmrs_lmmse_and_rank_one_detector_validation_empty_batch_and_compile(self):
        pc1 = PUSCHConfig()
        pc1.carrier.n_size_grid = 4
        pp1 = PUSCHPilotPattern([pc1], precision="single")
        rg1 = ResourceGrid(
            num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, pilot_pattern=pp1, precision="single",
        )
        # DmrsLmmseEstimator.__init__ rejects NaN, inf, negative, bool, and non-positive symbol_duration_s.
        for bad_val in (-1e-9, float("nan"), float("inf"), True, False, np.bool_(True)):
            with self.assertRaises(ValueError):
                DmrsLmmseEstimator(rg1, bad_val, 0.0, precision="single")
            with self.assertRaises(ValueError):
                DmrsLmmseEstimator(rg1, 0.0, bad_val, precision="single")
        for bad_sym in (0.0, -1e-5, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                DmrsLmmseEstimator(rg1, 0.0, 0.0, precision="single", symbol_duration_s=bad_sym)

        est1 = DmrsLmmseEstimator(rg1, 100e-9, 50.0, precision="single")
        est1_c = torch.compile(est1, backend="eager", fullgraph=True, isolate_recompiles=True)
        y1 = torch.ones((1, 1, 4, 14, 48), dtype=torch.complex64)
        for bad_no in (
            -0.1, float("nan"), float("inf"), True, False, np.bool_(True),
            torch.tensor(-0.1), torch.tensor(float("nan")), torch.tensor(float("inf")),
            torch.tensor(True), torch.tensor(1.0 + 0j),
        ):
            with self.subTest(lmmse_no=bad_no), self.assertRaises(ValueError):
                est1(y1, bad_no)
        # Compiled LMMSE stays graph-break-free and finite on adversarial tensor no.
        for adv_no in (-1.0, float("nan"), float("inf")):
            hc, ec = est1_c(y1, torch.tensor(adv_no, dtype=torch.float32))
            self.assertTrue(torch.isfinite(hc).all().item())
            self.assertTrue(torch.isfinite(ec).all().item())
        # Empty batches (B=0 and num_rx_ant=0) succeed in eager and compiled mode.
        for y_shape in ((0, 1, 4, 14, 48), (1, 1, 0, 14, 48)):
            for runner in (est1, est1_c):
                h_e, e_e = runner(torch.empty(y_shape, dtype=torch.complex64), torch.tensor(0.1))
                self.assertEqual(tuple(h_e.shape), (y_shape[0], y_shape[1], y_shape[2], 1, 1, 14, 48))
                self.assertEqual(tuple(e_e.shape), (y_shape[0], y_shape[1], 1, 1, 1, 14, 48))

        # RankOneDetector.__init__ rejects non-int / bool / odd / non-positive QAM order.
        for bad_bits in (0, -2, 3, 2.7, "2", True, False, np.bool_(True)):
            with self.subTest(bad_bits=bad_bits), self.assertRaises(ValueError):
                RankOneDetector(rg1, bad_bits, precision="single")

        det = RankOneDetector(rg1, 4, precision="single")
        det_c = torch.compile(det, backend="eager", fullgraph=True, isolate_recompiles=True)
        h1 = torch.ones((1, 1, 4, 1, 1, 14, 48), dtype=torch.complex64)
        for bad_val in (
            -0.1, float("nan"), float("-inf"), True, False,
            torch.tensor(-0.1), torch.tensor(float("nan")), torch.tensor(True), torch.tensor(1.0 + 0j),
        ):
            with self.subTest(r1d_bad=bad_val):
                with self.assertRaises(ValueError):
                    det(y1, h1, 0.0, bad_val)
                with self.assertRaises(ValueError):
                    det(y1, h1, bad_val, 0.1)
        # Positive infinity remains a valid erasure variance; negative/NaN tensors stay finite in compiled mode.
        np.testing.assert_array_equal(det(y1, h1, 0.0, float("inf")).cpu().numpy(), 0.0)
        for adv in (-1.0, float("nan"), float("inf")):
            out_u = det_c(y1, h1, torch.tensor(0.0), torch.tensor(adv, dtype=torch.float32))
            self.assertTrue(torch.isfinite(out_u).all().item())
            out_a = det_c(y1, h1, torch.tensor(0.0), torch.tensor([[[adv, 0.5, 0.5, 0.5]]], dtype=torch.float32))
            self.assertTrue(torch.isfinite(out_a).all().item())
        out_b0 = det_c(
            torch.empty((0, 1, 4, 14, 48), dtype=torch.complex64),
            torch.empty((0, 1, 4, 1, 1, 14, 48), dtype=torch.complex64),
            torch.empty((0, 1, 1, 1, 1, 14, 48), dtype=torch.float32),
            torch.tensor(0.1),
        )
        self.assertEqual(tuple(out_b0.shape), (0, 1, 1, det._num_data_symbols * 4))

    def test_link_metadata_immutability_prng_and_precoder_scale_validation(self):
        # _fast_prng_seq rejects invalid length/c_init and produces deterministic bits.
        for bad_len in (-1, True, False, 1.5):
            with self.assertRaises(ValueError):
                _fast_prng_seq(bad_len, 0)
        with self.assertRaises(ValueError):
            _fast_prng_seq(16, True)
        self.assertEqual(_fast_prng_seq(0, 0).size, 0)

        # Mutating grant_metadata['dmrs_ports'] must not mutate PUSCHConfig.dmrs.dmrs_port_set.
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(mcs_index=10),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="lmmse"),
        )
        link = PuschLink(cfg, external_channel=True)
        orig_ports = list(link._transmitter._pusch_configs[0].dmrs.dmrs_port_set)
        link.grant_metadata["dmrs_ports"].append(99)
        self.assertEqual(link._transmitter._pusch_configs[0].dmrs.dmrs_port_set, orig_ports)

        # precoder_amplitude_scale rejects unknown modes, zero/non-finite/bool matrices, and invalid port counts.
        with self.assertRaises(ValueError):
            precoder_amplitude_scale(np.eye(2), 2, "bogus")
        with self.assertRaises(ValueError):
            precoder_amplitude_scale(np.zeros((2, 1)), 2, "full_power")
        with self.assertRaises(ValueError):
            precoder_amplitude_scale(np.zeros((2, 1)), 2, "per_port")
        with self.assertRaises(ValueError):
            precoder_amplitude_scale(np.array([[float("nan")]]), 1, "full_power")
        with self.assertRaises(ValueError):
            precoder_amplitude_scale(np.ones((2, 1), dtype=bool), 2, "full_power")
        with self.assertRaises(ValueError):
            precoder_amplitude_scale(np.eye(2), True, "full_power")
        with self.assertRaises(ValueError):
            precoder_amplitude_scale(np.eye(2), 0, "full_power")

        # PuschLink noise_variance, count_block_errors, PairedCir, _OrientationSampledCdl reject bools/negatives.
        with self.assertRaises(ValueError):
            link.noise_variance(True)
        with self.assertRaises(ValueError):
            link.count_block_errors(True, link.noise_variance(10.0), channel_response=torch.ones(1, 1, 2, 1, 1, 14, 48, dtype=torch.complex64))
        with self.assertRaises(ValueError):
            link.count_block_errors(-1, link.noise_variance(10.0), channel_response=torch.ones(1, 1, 2, 1, 1, 14, 48, dtype=torch.complex64))
        with self.assertRaises(ValueError):
            PairedCir(lambda b, n, fs: (torch.ones(b, 1, 1, 1, 1, 1, n), torch.zeros(b, 1, 1, 1)), True)
        with self.assertRaises(ValueError):
            _OrientationSampledCdl((lambda *_: None,), False)
        with self.assertRaises(ValueError):
            _OrientationSampledCdl((), 1)
        with self.assertRaises(ValueError):
            _OrientationSampledCdl(("not_callable",), 1)

    def test_dmrs_ls_extreme_complex64_amplitudes_empty_batch_and_compile(self):
        for cdm in (1, 2):
            cfg = SimulationConfig(
                carrier=CarrierSettings(n_size_grid=4),
                pusch=PuschSettings(dmrs=DmrsSettings(num_cdm_groups_without_data=cdm)),
                channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="ls"),
            )
            link = PuschLink(cfg, external_channel=True)
            pc = _pusch_config(cfg)
            est = _DmrsLsEstimator(link.resource_grid, pc, precision="single")
            compiled = torch.compile(est, backend="eager", fullgraph=True, isolate_recompiles=True)

            # Alternating +/-3e38 tones exercise both pilot despreading sum and linear interpolation slopes.
            y_alt = torch.full((2, 1, 2, 14, 48), 3e38 + 0j, dtype=torch.complex64)
            y_alt[0, :, :, :, 2::4] = -3e38 + 0j
            gen = torch.Generator().manual_seed(19)
            y_clean = torch.complex(
                torch.randn(1, 1, 2, 14, 48, generator=gen),
                torch.randn(1, 1, 2, 14, 48, generator=gen),
            )
            y_alt[1] = y_clean[0]
            no = torch.tensor(1.0, dtype=torch.float32)
            h_solo, e_solo = est(y_clean, no)

            for runner in (est, compiled):
                with self.subTest(cdm=cdm, compiled=runner is compiled):
                    h_hat, err_var = runner(y_alt, no)
                    self.assertTrue(torch.isfinite(h_hat).all().item())
                    self.assertTrue(torch.isfinite(err_var).all().item())
                    torch.testing.assert_close(h_hat[1:2], h_solo, atol=0.0, rtol=0.0)
                    torch.testing.assert_close(err_var, e_solo, atol=0.0, rtol=0.0)

            h_empty, e_empty = est(torch.empty((0, 1, 2, 14, 48), dtype=torch.complex64), no)
            self.assertEqual(tuple(h_empty.shape), (0, 1, 2, 1, 1, 14, 48))
            self.assertEqual(tuple(e_empty.shape), (1, 1, 1, 1, 1, 14, 48))
            _, e_empty_batched = est(
                torch.empty((0, 1, 2, 14, 48), dtype=torch.complex64),
                torch.empty((0, 1, 2), dtype=torch.float32),
            )
            self.assertEqual(tuple(e_empty_batched.shape), (0, 1, 2, 1, 1, 14, 48))

    def test_pusch_link_external_channel_guards_and_dmrs_lmmse_5d_input_validation(self):
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(mcs_index=5),
            channel=ChannelSettings(kind="awgn", num_rx_ant=1, estimator="ls"),
        )
        internal_link = PuschLink(cfg, external_channel=False)
        h_ext = torch.ones((1, 1, 1, 1, 1, 14, 48), dtype=torch.complex64)
        payload = torch.zeros((1, 1, internal_link.tb_size_bits), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "external_channel=True"):
            internal_link.count_block_errors(1, internal_link.noise_variance(10.0), channel_response=h_ext)
        with self.assertRaisesRegex(ValueError, "external channel"):
            internal_link.noiseless_signal(payload, h_ext)

        ext_link = PuschLink(cfg, external_channel=True)
        # NumPy complex128 channel_response is coerced cleanly in noiseless_signal.
        sig = ext_link.noiseless_signal(payload, np.ones((1, 1, 1, 1, 1, 14, 48), dtype=np.complex128))
        self.assertEqual(tuple(sig.shape), (1, 1, 1, 14, 48))
        self.assertEqual(sig.dtype, torch.complex64)
        with self.assertRaises(ValueError):
            ext_link.noiseless_signal(torch.zeros((1, internal_link.tb_size_bits)), h_ext)
        with self.assertRaises(ValueError):
            ext_link.noiseless_signal(None, h_ext, tx_grid=torch.zeros((1, 1, 2, 14, 48), dtype=torch.complex64))
        with self.assertRaises(ValueError):
            ext_link.count_block_errors(
                2, ext_link.noise_variance(10.0), channel_response=h_ext.expand(2, -1, -1, -1, -1, -1, -1), payload=payload,
            )

        lmmse_cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="lmmse"),
        )
        lmmse_est = PuschLink(lmmse_cfg, external_channel=True)._receiver._channel_estimator
        for bad_y in (
            torch.ones((1, 2, 14, 48), dtype=torch.complex64),
            torch.ones((1, 1, 2, 1, 14, 48), dtype=torch.complex64),
            torch.ones((1, 1, 2, 14, 100), dtype=torch.complex64),
            torch.empty((0, 1, 2, 14, 100), dtype=torch.complex64),
            torch.ones((1, 1, 2, 12, 48), dtype=torch.complex64),
        ):
            with self.subTest(y_shape=tuple(bad_y.shape)), self.assertRaisesRegex(ValueError, "5D"):
                lmmse_est(bad_y, torch.tensor(0.1))

    def test_transmit_grid_detector_grid_shapes_and_dmrs_ls_unscaled_batch_isolation(self):
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(mcs_index=5),
            channel=ChannelSettings(kind="tdl", num_rx_ant=8, estimator="ls"),
        )
        link = PuschLink(cfg, external_channel=True)
        dev = torch.device(link._transmitter.device)
        for bad_payload in (
            torch.zeros((1, link.tb_size_bits), dtype=torch.float32, device=dev),
            torch.zeros((1, 2, link.tb_size_bits), dtype=torch.float32, device=dev),
            torch.zeros((1, 1, link.tb_size_bits - 1), dtype=torch.float32, device=dev),
        ):
            with self.subTest(payload_shape=tuple(bad_payload.shape)), self.assertRaisesRegex(ValueError, "Payload"):
                link.transmit_grid(bad_payload)

        det = link._receiver._mimo_detector
        valid_h = torch.ones((1, 1, 8, 1, 1, 14, 48), dtype=torch.complex64, device=dev)
        valid_y = torch.ones((1, 1, 8, 14, 48), dtype=torch.complex64, device=dev)
        for bad_y, bad_h in (
            (
                torch.empty((0, 8, 14, 48), dtype=torch.complex64, device=dev),
                torch.empty((0, 1, 8, 1, 1, 14, 48), dtype=torch.complex64, device=dev),
            ),
            (torch.ones((1, 1, 8, 14, 64), dtype=torch.complex64, device=dev), valid_h),
            (valid_y, torch.ones((2, 1, 8, 1, 1, 14, 48), dtype=torch.complex64, device=dev)),
            (valid_y, torch.ones((1, 1, 4, 1, 1, 14, 48), dtype=torch.complex64, device=dev)),
            (valid_y, torch.ones((1, 1, 8, 1, 1, 14, 64), dtype=torch.complex64, device=dev)),
        ):
            with self.subTest(y=tuple(bad_y.shape), h=tuple(bad_h.shape)), self.assertRaises(ValueError):
                det(bad_y, bad_h, 0.0, 0.1)

        # _DmrsLsEstimator leaves unscaled batch rows bit-identical (including subnormals and NaN isolation)
        # even when another batch row triggers float32 peak pre-scaling in eager or torch.compile(fullgraph=True).
        est = link._receiver._channel_estimator
        compiled_est = torch.compile(est, backend="eager", fullgraph=True, isolate_recompiles=True)
        no = torch.tensor(1.0, dtype=torch.float32, device=dev)
        dmrs_sym = link.grant_metadata["dmrs_slot_symbols"][0]

        y_sub = torch.full((2, 1, 8, 14, 48), 3e38 + 0j, dtype=torch.complex64, device=dev)
        y_sub[1] = complex(1e-43, 2e-43)
        h_solo_sub, _ = est(y_sub[1:2], no)
        self.assertGreater(float(h_solo_sub.abs().max().item()), 0.0)

        y_nan = torch.full((2, 1, 8, 14, 48), 3e38 + 0j, dtype=torch.complex64, device=dev)
        y_nan[1] = 1.25 - 0.5j
        y_nan[1, 0, 0, dmrs_sym, 0] = complex(float("nan"), 0.0)
        h_solo_nan, _ = est(y_nan[1:2], no)
        self.assertTrue(torch.isnan(h_solo_nan[0, 0, 0]).any().item())
        self.assertTrue(torch.isfinite(h_solo_nan[0, 0, 1]).all().item())

        for runner in (est, compiled_est):
            h_mix_sub, _ = runner(y_sub, no)
            self.assertTrue(torch.isfinite(h_mix_sub[0]).all().item())
            torch.testing.assert_close(h_mix_sub[1:2], h_solo_sub, atol=0.0, rtol=0.0)

            h_mix_nan, _ = runner(y_nan, no)
            self.assertTrue(torch.isfinite(h_mix_nan[0]).all().item())
            torch.testing.assert_close(h_mix_nan[1:2], h_solo_nan, atol=0.0, rtol=0.0, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
