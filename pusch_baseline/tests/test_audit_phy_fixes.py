"""Regression tests for PHY audit fixes across link, LDPC, LMMSE, detector, and paired inputs."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch
from sionna.phy.fec.ldpc import LDPC5GEncoder
from sionna.phy.fec.scrambling import TB5GScrambler
from sionna.phy.mimo import StreamManagement
from sionna.phy.nr import PUSCHConfig, PUSCHLSChannelEstimator, PUSCHPilotPattern
from sionna.phy.ofdm import LinearDetector, PilotPattern, ResourceGrid

from pusch_baseline.config import CarrierSettings, ChannelSettings, DmrsSettings, PuschSettings, SimulationConfig
from pusch_baseline.dmrs_lmmse import DmrsLmmseEstimator, _clamped_mul_real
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
from pusch_baseline.multi_rank_detector import MultiRankLmmseDetector, _hermitian_eigh, _hermitian_eigh_jacobi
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

    def test_multi_rank_detector_rank_deficient_high_snr_ula_los_parity(self):
        rng = torch.Generator().manual_seed(0)
        for num_rx in (64, 256):
            for rank in (2, 3, 4):
                rg = ResourceGrid(
                    num_ofdm_symbols=4, fft_size=12, subcarrier_spacing=30e3,
                    num_tx=1, num_streams_per_tx=rank, precision="single",
                )
                det32 = MultiRankLmmseDetector(rg, 4, precision="single")
                det64 = MultiRankLmmseDetector(rg, 4, precision="double")
                det32_c = torch.compile(det32, backend="eager", fullgraph=True, isolate_recompiles=True)

                ant = torch.arange(num_rx, dtype=torch.float64)
                a_rx = torch.exp(1j * math.pi * 0.5 * ant)
                a_tx = torch.exp(1j * math.pi * 0.3 * torch.arange(rank, dtype=torch.float64))
                h64 = (a_rx[:, None] * a_tx[None, :]).view(1, 1, num_rx, 1, rank, 1, 1).expand(
                    1, 1, num_rx, 1, rank, 4, 12,
                ).contiguous()
                h32 = h64.to(torch.complex64)
                x_re = torch.randint(0, 2, (1, 1, rank, 4, 12), generator=rng).to(torch.float64) * 2.0 - 1.0
                x_im = torch.randint(0, 2, (1, 1, rank, 4, 12), generator=rng).to(torch.float64) * 2.0 - 1.0
                x64 = torch.complex(x_re, x_im) / math.sqrt(2.0)
                y64 = torch.einsum("brmtsnf,btsnf->brmnf", h64, x64)
                y32 = y64.to(torch.complex64)

                for no in (1e-4, 1e-6, 1e-8, 0.0):
                    with self.subTest(num_rx=num_rx, rank=rank, no=no):
                        ref = det64(y64, h64, torch.tensor(0.0, dtype=torch.float64), torch.tensor(no, dtype=torch.float64))
                        out32 = det32(y32, h32, torch.tensor(0.0, dtype=torch.float32), torch.tensor(no, dtype=torch.float32))
                        out32_c = det32_c(y32, h32, torch.tensor(0.0, dtype=torch.float32), torch.tensor(no, dtype=torch.float32))
                        self.assertTrue(torch.isfinite(ref).all().item())
                        self.assertTrue(torch.isfinite(out32).all().item())
                        self.assertTrue(torch.isfinite(out32_c).all().item())
                        self.assertLess(float(ref.abs().max().item()), 10.0)
                        self.assertLess(float(out32.abs().max().item()), 10.0)
                        torch.testing.assert_close(out32, out32_c, atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(out32.to(torch.float64), ref, atol=2e-3, rtol=2e-3)

        # Pure-PyTorch Hermitian eigensolver (used on CUDA for L <= 4) stays ~1e-15 accurate
        # across random, singular, clustered, ill-conditioned, subnormal (1e-305), and huge (1e200) inputs.
        for l_dim in (1, 2, 3, 4):
            x_re = torch.randn((128, l_dim, l_dim), generator=rng, dtype=torch.float64)
            x_im = torch.randn((128, l_dim, l_dim), generator=rng, dtype=torch.float64)
            x_mat = torch.complex(x_re, x_im)
            a_mat = x_mat.mH @ x_mat
            a_mat[0] = 0.0
            a_mat[1] = a_mat[2] * 1e-305
            a_mat[3] = a_mat[4] * 1e200
            v1 = x_mat[5, :, 0]
            a_mat[5] = torch.outer(v1, v1.conj())
            vals, vecs = _hermitian_eigh_jacobi(a_mat)
            ortho_err = float((vecs.mH @ vecs - torch.eye(l_dim, dtype=torch.complex128)).abs().max().item())
            rec = vecs @ (vals.to(torch.complex128).unsqueeze(-1) * vecs.mH)
            a_norm = a_mat.abs().amax(dim=(-2, -1)).clamp_min(1e-310)
            rec_err = float(((rec - a_mat).abs().amax(dim=(-2, -1)) / a_norm).max().item())
            self.assertLess(ortho_err, 1e-13)
            self.assertLess(rec_err, 1e-13)

    def test_multi_rank_detector_mixed_zero_and_positive_antenna_noise(self):
        # Analytic 2x2 orthogonal channel with one noiseless antenna (v=[0.0, 0.1]).
        rg2 = ResourceGrid(
            num_ofdm_symbols=1, fft_size=2, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=2, precision="double",
        )
        dev2 = torch.device(rg2.device)
        det2 = MultiRankLmmseDetector(rg2, 2, precision="double")
        det2_c = torch.compile(det2, backend="eager", fullgraph=True, isolate_recompiles=True)
        h_mat = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.complex128, device=dev2)
        h = h_mat.view(1, 1, 2, 1, 2, 1, 1).expand(1, 1, 2, 1, 2, 1, 2).contiguous()
        a = 1.0 / math.sqrt(2.0)
        x_pair = torch.stack(
            (
                torch.tensor([complex(a, a), complex(a, a)], dtype=torch.complex128, device=dev2),
                torch.tensor([complex(a, a), complex(-a, -a)], dtype=torch.complex128, device=dev2),
            ),
            dim=-1,
        ).view(1, 1, 2, 1, 2)
        y = torch.einsum("brmtsnf,btsnf->brmnf", h, x_pair)
        no_mix = torch.tensor([0.0, 0.1], dtype=torch.float64, device=dev2).view(1, 1, 2)
        expected_2x2 = torch.tensor(
            [[[[-84.0, -84.0, -80.0, -80.0], [-84.0, -84.0, 80.0, 80.0]]]],
            dtype=torch.float64, device=dev2,
        )
        zero_no2 = torch.tensor(0.0, dtype=torch.float64, device=dev2)
        for runner in (det2, det2_c):
            torch.testing.assert_close(
                runner(y, h, zero_no2, no_mix),
                expected_2x2,
                atol=1e-10,
                rtol=1e-10,
            )

        # Ranks 3 & 4 with 1..L+1 noiseless antennas, including rank-deficient H_0 rows and K >= L.
        rng = torch.Generator().manual_seed(7)
        for rank, num_rx in ((3, 6), (4, 8)):
            rg_l = ResourceGrid(
                num_ofdm_symbols=1, fft_size=4, subcarrier_spacing=30e3,
                num_tx=1, num_streams_per_tx=rank, precision="double",
            )
            dev_l = torch.device(rg_l.device)
            sm_l = StreamManagement(np.ones((1, 1)), rank)
            det_l = MultiRankLmmseDetector(rg_l, 4, precision="double")
            det_lc = torch.compile(det_l, backend="eager", fullgraph=True, isolate_recompiles=True)
            ld_l = LinearDetector("lmmse", "bit", "maxlog", rg_l, sm_l, "qam", 4, precision="double")
            zero_no_l = torch.tensor(0.0, dtype=torch.float64, device=dev_l)
            eps_no_l = torch.tensor(1e-11, dtype=torch.float64, device=dev_l)
            for k_zero in range(1, rank + 2):
                with self.subTest(rank=rank, k_zero=k_zero):
                    h_re = torch.randn((1, 1, num_rx, 1, rank, 1, 4), generator=rng, dtype=torch.float64)
                    h_im = torch.randn((1, 1, num_rx, 1, rank, 1, 4), generator=rng, dtype=torch.float64)
                    h_rand = (torch.complex(h_re, h_im) / math.sqrt(2.0)).to(device=dev_l)
                    if k_zero >= 2:
                        h_rand[:, :, 1, :, :, :, 2] = h_rand[:, :, 0, :, :, :, 2] * (0.5 - 0.3j)
                    x_re = torch.randint(0, 2, (1, 1, rank, 1, 4), generator=rng).to(torch.float64) * 2.0 - 1.0
                    x_im = torch.randint(0, 2, (1, 1, rank, 1, 4), generator=rng).to(torch.float64) * 2.0 - 1.0
                    x_l = (torch.complex(x_re, x_im) / math.sqrt(2.0)).to(device=dev_l)
                    y_l = torch.einsum("brmtsnf,btsnf->brmnf", h_rand, x_l)
                    no_vec = torch.full((num_rx,), 0.25, dtype=torch.float64, device=dev_l)
                    no_vec[:k_zero] = 0.0
                    n_re = torch.randn(y_l.shape, generator=rng, dtype=torch.float64).to(device=dev_l)
                    n_im = torch.randn(y_l.shape, generator=rng, dtype=torch.float64).to(device=dev_l)
                    y_l = y_l + torch.complex(n_re, n_im) * torch.sqrt(no_vec.view(1, 1, num_rx, 1, 1) / 2.0)
                    no_t = no_vec.view(1, 1, num_rx)

                    out_e = det_l(y_l, h_rand, zero_no_l, no_t)
                    out_c = det_lc(y_l, h_rand, zero_no_l, no_t)
                    self.assertTrue(torch.isfinite(out_e).all().item())
                    self.assertTrue(torch.isfinite(out_c).all().item())
                    torch.testing.assert_close(out_e, out_c, atol=1e-8, rtol=1e-8)
                    if k_zero < rank:
                        no_eps = torch.where(no_t == 0.0, eps_no_l, no_t)
                        ref_l = ld_l(y_l, h_rand, zero_no_l, no_eps)
                        rel = float(((out_e - ref_l).abs() / (ref_l.abs() + 1.0)).max().item())
                        self.assertLess(rel, 1e-3)

    def test_rank_one_detector_sionna_broadcast_err_var_parity(self):
        rng = torch.Generator().manual_seed(11)
        rg = ResourceGrid(
            num_ofdm_symbols=4, fft_size=12, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, precision="double",
        )
        sm = StreamManagement(np.ones((1, 1)), 1)
        det = RankOneDetector(rg, 4, precision="double")
        ref_det = LinearDetector("lmmse", "bit", "maxlog", rg, sm, "qam", 4, precision="double")
        y = torch.complex(
            torch.randn((12, 1, 4, 4, 12), generator=rng, dtype=torch.float64),
            torch.randn((12, 1, 4, 4, 12), generator=rng, dtype=torch.float64),
        )
        h = torch.complex(
            torch.randn((12, 1, 4, 1, 1, 4, 12), generator=rng, dtype=torch.float64),
            torch.randn((12, 1, 4, 1, 1, 4, 12), generator=rng, dtype=torch.float64),
        )
        no = torch.tensor(0.2, dtype=torch.float64)

        # (N_sc,) when B == N_sc must broadcast along subcarriers, not batch.
        ev_sc = torch.linspace(0.05, 0.5, 12, dtype=torch.float64)
        torch.testing.assert_close(det(y, h, ev_sc, no), ref_det(y, h, ev_sc, no), atol=1e-10, rtol=1e-10)

        # (1, 1, N_sym, 1) when M == N_sym must broadcast along OFDM symbols, not antennas.
        ev_sym = torch.linspace(0.05, 0.4, 4, dtype=torch.float64).view(1, 1, 4, 1)
        torch.testing.assert_close(det(y[:2], h[:2], ev_sym, no), ref_det(y[:2], h[:2], ev_sym, no), atol=1e-10, rtol=1e-10)

    def test_dmrs_lmmse_extreme_scale_finiteness_and_no_shape_validation(self):
        for rank, num_ap, ports, dmrs_len in (
            (1, 1, (0,), 1),
            (2, 2, (0, 1), 1),
            (3, 4, (0, 1, 4), 2),
        ):
            pc = PUSCHConfig()
            pc.carrier.n_size_grid = 4
            pc.num_antenna_ports = num_ap
            pc.num_layers = rank
            if num_ap > 1:
                pc.precoding = "codebook"
            pc.dmrs.length = dmrs_len
            pc.dmrs.dmrs_port_set = list(ports)
            pp = PUSCHPilotPattern([pc], precision="single")
            rg = ResourceGrid(
                num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
                num_tx=1, num_streams_per_tx=rank, pilot_pattern=pp, precision="single",
            )
            est = DmrsLmmseEstimator(rg, 100e-9, 50.0, precision="single")
            est_c = torch.compile(est, backend="eager", fullgraph=True, isolate_recompiles=True)
            for batch in (1, 2):
                for scale, no_val in ((3e38, 0.0), (1e38, 1.0), (1e38, 1e38)):
                    with self.subTest(rank=rank, batch=batch, scale=scale, no_val=no_val):
                        y_ex = torch.full(
                            (batch, 1, 4, 14, 48),
                            complex(scale, scale if scale < 2e38 else 0.0),
                            dtype=torch.complex64,
                        )
                        no_t = torch.tensor(no_val, dtype=torch.float32)
                        for runner in (est, est_c):
                            h_hat, err_var = runner(y_ex, no_t)
                            self.assertTrue(torch.isfinite(h_hat).all().item())
                            self.assertTrue(torch.isfinite(err_var).all().item())

        # Incompatible no shapes against y.shape[:3] must raise ValueError eagerly.
        pc1 = PUSCHConfig()
        pc1.carrier.n_size_grid = 4
        pp1 = PUSCHPilotPattern([pc1], precision="single")
        rg1 = ResourceGrid(
            num_ofdm_symbols=14, fft_size=48, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, pilot_pattern=pp1, precision="single",
        )
        est1 = DmrsLmmseEstimator(rg1, 100e-9, 50.0, precision="single")
        y1 = torch.ones((1, 1, 4, 14, 48), dtype=torch.complex64)
        for bad_shape in ((2,), (1, 2, 4), (1, 1, 2)):
            with self.subTest(bad_no_shape=bad_shape), self.assertRaises(ValueError):
                est1(y1, torch.ones(bad_shape, dtype=torch.float32))

        # Float32 division-then-multiply ULP rounding must never push _clamped_mul_real to +/-inf.
        fmax32 = float(torch.finfo(torch.float32).max)
        z_max = torch.complex(
            torch.full((1,), fmax32, dtype=torch.float32),
            torch.full((1,), fmax32, dtype=torch.float32),
        )
        self.assertTrue(torch.isfinite(_clamped_mul_real(z_max, torch.tensor([1e38], dtype=torch.float32), fmax32)).all().item())
        rng_ulps = torch.Generator().manual_seed(23)
        scales = (10.0 ** torch.empty((10000,), dtype=torch.float32).uniform_(-30.0, 38.5, generator=rng_ulps)).clamp_max(fmax32)
        z_big = torch.complex(torch.full_like(scales, fmax32), torch.full_like(scales, -fmax32))
        self.assertTrue(torch.isfinite(_clamped_mul_real(z_big, scales, fmax32)).all().item())

    def test_low_rate_tb_decode_sanitizes_inf_and_nan_before_rate_combining(self):
        cfg = SimulationConfig(carrier=CarrierSettings(n_size_grid=4), pusch=PuschSettings(mcs_index=0))
        pc = _pusch_config(cfg)
        plan = low_rate_plan(pc)
        self.assertIsNotNone(plan)
        codec = LowRateTb(plan, int(pc.tb.num_bits_per_symbol), pc.n_rnti, pc.carrier.n_cell_id, "single")
        decode_c = torch.compile(codec.decode, backend="eager", fullgraph=True, isolate_recompiles=True)

        rng = torch.Generator().manual_seed(19)
        bits = torch.randint(0, 2, (2, plan.tb_size), generator=rng, dtype=torch.float32).to(
            device=codec._ldpc_encoder.device,
        )
        coded = codec.encode(bits)
        llr_clean = (2.0 * coded - 1.0) * 10.0

        # A single contradicting +/-inf LLR must not poison rate-matched circular-buffer combining.
        llr_inf = llr_clean.clone()
        llr_inf[0, 0] = -float("inf") if float(llr_clean[0, 0].item()) > 0.0 else float("inf")
        llr_nan = torch.full_like(llr_clean, float("nan"))

        for runner in (codec.decode, decode_c):
            b_hat, crc_ok = runner(llr_inf)
            self.assertTrue(crc_ok.all().item())
            torch.testing.assert_close(b_hat, bits, atol=0.0, rtol=0.0)

            _, crc_nan = runner(llr_nan)
            self.assertFalse(crc_nan.any().item())

    def test_pusch_link_compiled_graph_cache_validates_noise_variance(self):
        for estimator in ("lmmse", "perfect", "ls"):
            cfg = SimulationConfig(
                carrier=CarrierSettings(n_size_grid=4),
                channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator=estimator),
                pusch=PuschSettings(mcs_index=5),
            )
            link = PuschLink(cfg, external_channel=True, phy_graph_cache=make_adaptive_phy_graph_cache())
            dev = torch.device(link._transmitter.device)
            payload = torch.zeros((1, 1, link.tb_size_bits), dtype=torch.float32, device=dev)
            h_freq = torch.ones((1, 1, 2, 1, 1, 14, 48), dtype=torch.complex64, device=dev)
            std_noise = torch.zeros((1, 1, 2, 14, 48), dtype=torch.complex64, device=dev)

            # Prime and compile the cached graph before passing invalid noise variances.
            for _ in range(2):
                link.count_block_errors(
                    1,
                    torch.tensor(0.1, dtype=torch.float32, device=dev),
                    channel_response=h_freq,
                    payload=payload,
                    standard_noise=std_noise,
                )

            for bad_no in (
                -1.0,
                float("nan"),
                float("-inf"),
                10**400,
                -(10**400),
                True,
                False,
                torch.tensor(-1.0, device=dev),
                torch.tensor(float("nan"), device=dev),
                torch.tensor([0.1, float("nan")], device=dev),
                torch.tensor(True, device=dev),
                torch.tensor(1.0 + 0j, device=dev),
            ):
                with self.subTest(estimator=estimator, bad_no=bad_no), self.assertRaises(ValueError):
                    link.count_block_errors(
                        1, bad_no, channel_response=h_freq, payload=payload, standard_noise=std_noise,
                    )

            for inf_no in (float("inf"), torch.tensor(float("inf"), device=dev)):
                with self.subTest(estimator=estimator, inf_no=inf_no):
                    if estimator == "lmmse":
                        with self.assertRaises(ValueError):
                            link.count_block_errors(
                                1, inf_no, channel_response=h_freq, payload=payload, standard_noise=std_noise,
                            )
                    else:
                        errs = link.count_block_errors(
                            1, inf_no, channel_response=h_freq, payload=payload, standard_noise=std_noise,
                        )
                        self.assertIn(errs, (0, 1))

    def test_hermitian_eigh_jacobi_degenerate_unitarity_huge_scale_sorting_and_dtypes(self):
        rng = torch.Generator().manual_seed(42)
        # Degenerate / dual-pol spectra [1,1,2,2], [1,1,0,0] (L=4), [1,1,0] (L=3), and L=2 tiny off-diagonal.
        for l_dim, spectra in (
            (3, ([1.0, 1.0, 0.0], [2.0, 2.0, 2.0])),
            (4, ([1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0])),
        ):
            q_raw = torch.complex(
                torch.randn(512, l_dim, l_dim, generator=rng, dtype=torch.float64),
                torch.randn(512, l_dim, l_dim, generator=rng, dtype=torch.float64),
            )
            q, _ = torch.linalg.qr(q_raw)
            eye = torch.eye(l_dim, dtype=torch.complex128)
            for sp in spectra:
                d_sp = torch.tensor(sp, dtype=torch.complex128).view(1, l_dim)
                a_mat = q @ (d_sp.unsqueeze(-1) * q.mH)
                vals, vecs = _hermitian_eigh_jacobi(a_mat)
                ortho_err = float((vecs.mH @ vecs - eye).abs().max().item())
                rec = vecs @ (vals.to(torch.complex128).unsqueeze(-1) * vecs.mH)
                rec_err = float((rec - a_mat).abs().max().item())
                self.assertLess(ortho_err, 1e-13)
                self.assertLess(rec_err, 1e-13)
                self.assertTrue(bool((vals[:, 1:] >= vals[:, :-1] - 1e-14).all().item()))

        # L=2 degenerate diagonal with tiny off-diagonal (1e-200) must not underflow 2h*(h+|delta|) to 0 -> inf.
        a2_tiny = torch.tensor(
            [[[1.0, 1e-200 + 1e-200j], [1e-200 - 1e-200j, 1.0]]], dtype=torch.complex128,
        )
        w2, v2 = _hermitian_eigh_jacobi(a2_tiny)
        self.assertTrue(torch.isfinite(w2).all().item())
        self.assertTrue(torch.isfinite(v2).all().item())
        self.assertLess(float((v2.mH @ v2 - torch.eye(2, dtype=torch.complex128)).abs().max().item()), 1e-14)

        # Unsorted diagonal inputs sort ascending, matching torch.linalg.eigh.
        d_unsorted = torch.diag_embed(torch.tensor([[3.0, -1.0, 2.0, -5.0]], dtype=torch.complex128))
        w_u, v_u = _hermitian_eigh_jacobi(d_unsorted)
        torch.testing.assert_close(w_u, torch.tensor([[-5.0, -1.0, 2.0, 3.0]], dtype=torch.float64))
        rec_u = v_u @ (w_u.to(torch.complex128).unsqueeze(-1) * v_u.mH)
        torch.testing.assert_close(rec_u, d_unsorted, atol=1e-14, rtol=1e-14)

        # Huge scales above finfo.max / 2 (9e307, 1.5e308) must not overflow 0.5*(a + a.mH) to inf/NaN.
        for l_dim in (1, 2, 3, 4):
            a_huge = torch.eye(l_dim, dtype=torch.complex128).unsqueeze(0) * 9e307
            w_h, v_h = _hermitian_eigh_jacobi(a_huge)
            self.assertTrue(torch.isfinite(w_h).all().item())
            self.assertTrue(torch.isfinite(v_h).all().item())
            torch.testing.assert_close(w_h, torch.full((1, l_dim), 9e307, dtype=torch.float64))

        # Dtype preservation for complex64 and complex128 across L=1..5.
        for cdtype, rdtype in ((torch.complex64, torch.float32), (torch.complex128, torch.float64)):
            for l_dim in (1, 2, 3, 4, 5):
                a_dt = torch.eye(l_dim, dtype=cdtype).unsqueeze(0)
                w_dt, v_dt = _hermitian_eigh(a_dt)
                self.assertEqual(w_dt.dtype, rdtype)
                self.assertEqual(v_dt.dtype, cdtype)
                if l_dim <= 4:
                    wj_dt, vj_dt = _hermitian_eigh_jacobi(a_dt)
                    self.assertEqual(wj_dt.dtype, rdtype)
                    self.assertEqual(vj_dt.dtype, cdtype)

    def test_mixed_zero_var_rank_deficient_q2_and_high_snr_alpha_underflow(self):
        s = 1.0 / math.sqrt(2.0)
        # Rank-3 with noiseless RX0 (H0=[1,1,1]) and rank-deficient positive-noise RX1,RX2 (H1=H2=[1,2,3])
        # leaves 1D unobservable nullspace [1,-2,1]; tiny positive noise (1e-20) must match 1e-8 without blowup.
        for prec, rdtype, cdtype in (
            ("single", torch.float32, torch.complex64),
            ("double", torch.float64, torch.complex128),
        ):
            rg3 = ResourceGrid(
                num_ofdm_symbols=1, fft_size=1, subcarrier_spacing=30e3,
                num_tx=1, num_streams_per_tx=3, precision=prec,
            )
            dev = torch.device(rg3.device)
            det3 = MultiRankLmmseDetector(rg3, 2, precision=prec)
            det3_c = torch.compile(det3, backend="eager", fullgraph=True, isolate_recompiles=True)
            h3 = torch.tensor(
                [[1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=cdtype, device=dev,
            ).view(1, 1, 3, 1, 3, 1, 1)
            x3 = torch.tensor([complex(s, s), complex(s, -s), complex(-s, s)], dtype=cdtype, device=dev).view(1, 1, 3, 1, 1)
            y3 = torch.einsum("brmtsnf,btsnf->brmnf", h3, x3)
            no_ref = torch.tensor([[[0.0, 1e-8, 1e-8]]], dtype=rdtype, device=dev)
            no_tiny = torch.tensor([[[0.0, 1e-20, 1e-20]]], dtype=rdtype, device=dev)
            ref_llr = det3(y3, h3, torch.tensor(0.0, dtype=rdtype, device=dev), no_ref)
            for runner in (det3, det3_c):
                got_llr = runner(y3, h3, torch.tensor(0.0, dtype=rdtype, device=dev), no_tiny)
                self.assertTrue(torch.isfinite(got_llr).all().item())
                self.assertLess(float(got_llr.abs().max().item()), 20.0)
                torch.testing.assert_close(got_llr, ref_llr, atol=1e-4, rtol=1e-4)

        # Ultra-high-SNR positive antenna where alpha_p underflows float64 to 0.0 must not erase stream 1.
        rg2 = ResourceGrid(
            num_ofdm_symbols=1, fft_size=1, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=2, precision="double",
        )
        dev2 = torch.device(rg2.device)
        det2 = MultiRankLmmseDetector(rg2, 2, precision="double")
        h2 = torch.tensor([[1.0, 0.0], [0.0, 1e100]], dtype=torch.complex128, device=dev2).view(1, 1, 2, 1, 2, 1, 1)
        x2 = torch.tensor([complex(s, s), complex(s, s)], dtype=torch.complex128, device=dev2).view(1, 1, 2, 1, 1)
        y2 = torch.einsum("brmtsnf,btsnf->brmnf", h2, x2)
        out2 = det2(
            y2, h2, torch.tensor(0.0, dtype=torch.float64, device=dev2),
            torch.tensor([[[0.0, 1e-200]]], dtype=torch.float64, device=dev2),
        )
        self.assertTrue(torch.isfinite(out2).all().item())
        self.assertLess(float(out2[0, 0, 1, 0].item()), -1e30)
        self.assertLess(float(out2[0, 0, 1, 1].item()), -1e30)

    def test_erased_infinite_noise_antenna_with_nonfinite_signal_does_not_poison_finite_antennas(self):
        # RankOneDetector: antenna 1 has no=inf and y=inf+inf*j; must match antenna 0 solo.
        rg1 = ResourceGrid(
            num_ofdm_symbols=1, fft_size=2, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, precision="single",
        )
        dev1 = torch.device(rg1.device)
        r1_2 = RankOneDetector(rg1, 2, precision="single")
        r1_c = torch.compile(r1_2, backend="eager", fullgraph=True, isolate_recompiles=True)
        y1 = torch.ones((1, 1, 2, 1, 2), dtype=torch.complex64, device=dev1)
        y1[:, :, 1] = complex(float("inf"), -float("inf"))
        h1 = torch.ones((1, 1, 2, 1, 1, 1, 2), dtype=torch.complex64, device=dev1)
        no1 = torch.tensor([[[0.1, float("inf")]]], dtype=torch.float32, device=dev1)
        expected1 = r1_2(y1[:, :, :1], h1[:, :, :1], 0.0, torch.tensor([[[0.1]]], dtype=torch.float32, device=dev1))
        for runner in (r1_2, r1_c):
            got1 = runner(y1, h1, 0.0, no1)
            self.assertTrue(torch.isfinite(got1).all().item())
            torch.testing.assert_close(got1, expected1, atol=1e-5, rtol=1e-5)

        # MultiRankLmmseDetector: both positive+inf ([0.1, inf, 0.2]) and mixed zero+inf+pos ([0.0, inf, 0.1, 0.2]).
        rg2 = ResourceGrid(
            num_ofdm_symbols=1, fft_size=2, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=2, precision="double",
        )
        dev2 = torch.device(rg2.device)
        mr = MultiRankLmmseDetector(rg2, 4, precision="double")
        mr_c = torch.compile(mr, backend="eager", fullgraph=True, isolate_recompiles=True)
        rng = torch.Generator().manual_seed(91)
        h4 = torch.complex(
            torch.randn(1, 1, 4, 1, 2, 1, 2, generator=rng, dtype=torch.float64),
            torch.randn(1, 1, 4, 1, 2, 1, 2, generator=rng, dtype=torch.float64),
        ).to(dev2)
        y4 = torch.complex(
            torch.randn(1, 1, 4, 1, 2, generator=rng, dtype=torch.float64),
            torch.randn(1, 1, 4, 1, 2, generator=rng, dtype=torch.float64),
        ).to(dev2)
        y4_inf = y4.clone()
        y4_inf[:, :, 1] = complex(float("inf"), float("inf"))
        for no_full, no_keep in (
            ([0.1, float("inf"), 0.2, 0.3], [0.1, 0.2, 0.3]),
            ([0.0, float("inf"), 0.1, 0.2], [0.0, 0.1, 0.2]),
        ):
            ref = mr(
                y4[:, :, [0, 2, 3]], h4[:, :, [0, 2, 3]], 0.0,
                torch.tensor([[no_keep]], dtype=torch.float64, device=dev2),
            )
            for runner in (mr, mr_c):
                got = runner(y4_inf, h4, 0.0, torch.tensor([[no_full]], dtype=torch.float64, device=dev2))
                self.assertTrue(torch.isfinite(got).all().item())
                torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-10)

    def test_rank_one_detector_supports_autograd_backward_eager_and_compiled(self):
        rg = ResourceGrid(
            num_ofdm_symbols=2, fft_size=4, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=1, precision="double",
        )
        dev = torch.device(rg.device)
        sm = StreamManagement(np.ones((1, 1)), 1)
        det = RankOneDetector(rg, 4, precision="double")
        det_c = torch.compile(det, backend="eager", fullgraph=True, isolate_recompiles=True)
        ref_det = LinearDetector("lmmse", "bit", "maxlog", rg, sm, "qam", 4, precision="double")
        rng = torch.Generator().manual_seed(33)
        for batch in (1, 2):
            y_base = torch.complex(
                torch.randn(batch, 1, 4, 2, 4, generator=rng, dtype=torch.float64),
                torch.randn(batch, 1, 4, 2, 4, generator=rng, dtype=torch.float64),
            ).to(dev)
            h_base = torch.complex(
                torch.randn(batch, 1, 4, 1, 1, 2, 4, generator=rng, dtype=torch.float64),
                torch.randn(batch, 1, 4, 1, 1, 2, 4, generator=rng, dtype=torch.float64),
            ).to(dev)
            y_ref = y_base.clone().requires_grad_(True)
            h_ref = h_base.clone().requires_grad_(True)
            ref_det(y_ref, h_ref, 0.02, 0.1).sum().backward()
            for runner in (det, det_c):
                y_g = y_base.clone().requires_grad_(True)
                h_g = h_base.clone().requires_grad_(True)
                runner(y_g, h_g, 0.02, 0.1).sum().backward()
                torch.testing.assert_close(y_g.grad, y_ref.grad, atol=1e-10, rtol=1e-10)
                torch.testing.assert_close(h_g.grad, h_ref.grad, atol=1e-10, rtol=1e-10)

    def test_pusch_link_noise_variance_dtype_overflow_and_shape_validation(self):
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(mcs_index=5),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="lmmse"),
            precision="single",
        )
        link_e = PuschLink(cfg, external_channel=True)
        link_c = PuschLink(cfg, external_channel=True, phy_graph_cache=make_adaptive_phy_graph_cache())
        dev = torch.device(link_e._transmitter.device)
        payload = torch.zeros((1, 1, link_e.tb_size_bits), dtype=torch.float32, device=dev)
        h_freq = torch.ones((1, 1, 2, 1, 1, 14, 48), dtype=torch.complex64, device=dev)
        std_noise = torch.zeros((1, 1, 2, 14, 48), dtype=torch.complex64, device=dev)

        for _ in range(2):
            link_c.count_block_errors(
                1, torch.tensor(0.1, dtype=torch.float32, device=dev),
                channel_response=h_freq, payload=payload, standard_noise=std_noise,
            )

        for bad_no in (
            1e100,
            np.float64(1e100),
            torch.tensor(1e100, dtype=torch.float64, device=dev),
            [0.1, 1e100],
            torch.empty((0,), dtype=torch.float32, device=dev),
            [],
            torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=dev),
            torch.ones((1, 1, 4), dtype=torch.float32, device=dev),
            torch.ones((1, 1, 2, 14, 48), dtype=torch.float32, device=dev),
        ):
            for runner in (link_e, link_c):
                with self.subTest(compiled=runner is link_c, bad_no=bad_no), self.assertRaises(ValueError):
                    runner.count_block_errors(
                        1, bad_no, channel_response=h_freq, payload=payload, standard_noise=std_noise,
                    )

        # Empty batch (batch_size=0) with empty noise variance shape=(0,) remains valid.
        errs0 = link_e.count_block_errors(
            0,
            torch.empty((0,), dtype=torch.float32, device=dev),
            channel_response=torch.empty((0, 1, 2, 1, 1, 14, 48), dtype=torch.complex64, device=dev),
            payload=torch.empty((0, 1, link_e.tb_size_bits), dtype=torch.float32, device=dev),
            standard_noise=torch.empty((0, 1, 2, 14, 48), dtype=torch.complex64, device=dev),
        )
        self.assertEqual(errs0, 0)

    def test_zero_data_re_all_pilot_grids_and_clamped_mul_real_inf_scale(self):
        for n_sym, n_sc in ((1, 1), (2, 4)):
            for rank, cls in ((1, RankOneDetector), (2, MultiRankLmmseDetector)):
                mask = np.ones((1, rank, n_sym, n_sc), dtype=bool)
                pilots = np.ones((1, rank, n_sym * n_sc), dtype=np.complex64)
                rg = ResourceGrid(
                    num_ofdm_symbols=n_sym, fft_size=n_sc, subcarrier_spacing=30e3,
                    num_tx=1, num_streams_per_tx=rank,
                    pilot_pattern=PilotPattern(mask, pilots, precision="single"),
                    precision="single",
                )
                det = cls(rg, 4, precision="single")
                dev = torch.device(rg.device)
                det_c = torch.compile(det, backend="eager", fullgraph=True, isolate_recompiles=True)
                for batch in (0, 1, 2):
                    y = torch.ones((batch, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev)
                    h = torch.ones((batch, 1, 2, 1, rank, n_sym, n_sc), dtype=torch.complex64, device=dev)
                    for no in (0.1, torch.tensor([[[0.1, 0.2]]], dtype=torch.float32, device=dev)):
                        for runner in (det, det_c):
                            out = runner(y, h, 0.0, no)
                            self.assertEqual(tuple(out.shape), (batch, 1, rank, 0))

        fmax32 = float(torch.finfo(torch.float32).max)
        z = torch.tensor([0.0 + 0.0j, 1.0 - 1.0j, complex(float("inf"), -float("inf"))], dtype=torch.complex64)
        s_inf = torch.tensor([float("inf"), float("inf"), 1e-40], dtype=torch.float32)
        out_clamp = _clamped_mul_real(z, s_inf, fmax32)
        self.assertTrue(torch.isfinite(out_clamp).all().item())
        self.assertEqual(out_clamp[0].item(), 0j)
        self.assertGreater(out_clamp[1].real.item(), 3e38)
        self.assertLess(out_clamp[1].imag.item(), -3e38)
        self.assertGreater(out_clamp[2].real.item(), 3e38)
        self.assertLess(out_clamp[2].imag.item(), -3e38)

    def test_pusch_link_batch_size_zero_internal_external_compiled_and_validation(self):
        # Internal AWGN, TDL, and CDL links (including compiled PHY graph cache) support batch_size=0.
        internal_cases = (
            ("awgn", SimulationConfig(carrier=CarrierSettings(n_size_grid=4), pusch=PuschSettings(mcs_index=5)), False),
            (
                "tdl_lmmse",
                SimulationConfig(
                    carrier=CarrierSettings(n_size_grid=4),
                    pusch=PuschSettings(num_antenna_ports=2, rank=2, mcs_index=5),
                    channel=ChannelSettings(kind="tdl", profile="A", num_rx_ant=2, estimator="lmmse"),
                ),
                True,
            ),
            (
                "cdl_ls",
                SimulationConfig(
                    carrier=CarrierSettings(n_size_grid=4),
                    pusch=PuschSettings(num_antenna_ports=2, rank=1, precoding="codebook", tpmi=0, mcs_index=5),
                    channel=ChannelSettings(kind="cdl", profile="C", num_rx_ant=2, estimator="ls"),
                ),
                False,
            ),
        )
        for name, cfg, compiled in internal_cases:
            with self.subTest(case=name, compiled=compiled):
                cache = make_adaptive_phy_graph_cache() if compiled else None
                link = PuschLink(cfg, phy_graph_cache=cache)
                dev = torch.device(link._transmitter.device)
                no = link.noise_variance(0.0)
                self.assertEqual(link.count_block_errors(0, no), 0)
                res_t = link.count_block_errors_tensor(0, no)
                self.assertEqual(res_t.shape, ())
                self.assertEqual(res_t.dtype, torch.int64)
                self.assertEqual(res_t.device, dev)
                self.assertEqual(int(res_t.item()), 0)

                payload0 = torch.empty((0, 1, link.tb_size_bits), dtype=torch.float32, device=dev)
                self.assertEqual(link.count_block_errors(0, no, payload=payload0), 0)

                # Invalid inputs must still raise ValueError at batch_size=0.
                n_sym = link.resource_grid.num_ofdm_symbols
                n_sc = link.resource_grid.fft_size
                n_rx = cfg.channel.num_rx_ant if cfg.channel.kind != "awgn" else 1
                bad_noise = torch.empty((0, 1, n_rx, n_sym, n_sc), dtype=torch.complex64, device=dev)
                with self.assertRaises(ValueError):
                    link.count_block_errors(0, no, standard_noise=bad_noise)
                with self.assertRaises(ValueError):
                    link.count_block_errors(
                        0, no, channel_response=torch.empty((0, 1, n_rx, 1, cfg.pusch.num_antenna_ports, n_sym, n_sc), dtype=torch.complex64, device=dev),
                    )
                with self.assertRaises(ValueError):
                    link.count_block_errors(0, no, payload=torch.empty((1, 1, link.tb_size_bits), dtype=torch.float32, device=dev))
                with self.assertRaises(ValueError):
                    link.count_block_errors(-1, no)
                with self.assertRaises(ValueError):
                    link.count_block_errors(False, no)

        # External channel (eager and compile_phy=True) with empty, broadcast, tx_grid, noiseless_signal, and noise.
        ext_cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=2, rank=2, mcs_index=5),
            channel=ChannelSettings(kind="tdl", profile="A", num_rx_ant=2, estimator="lmmse"),
        )
        for compiled in (False, True):
            cache = make_adaptive_phy_graph_cache() if compiled else None
            link = PuschLink(ext_cfg, external_channel=True, phy_graph_cache=cache)
            dev = torch.device(link._transmitter.device)
            n_sym = link.resource_grid.num_ofdm_symbols
            n_sc = link.resource_grid.fft_size
            n_ports = ext_cfg.pusch.num_antenna_ports
            n_rx = ext_cfg.channel.num_rx_ant
            no_scalar = torch.tensor(0.1, dtype=torch.float32, device=dev)
            no_empty = torch.empty((0,), dtype=torch.float32, device=dev)

            h_empty = torch.empty((0, 1, n_rx, 1, n_ports, n_sym, n_sc), dtype=torch.complex64, device=dev)
            h_bcast = torch.ones((1, 1, n_rx, 1, n_ports, 1, 1), dtype=torch.complex64, device=dev)
            h_bcast_rx = torch.ones((1, 1, 1, 1, 1, 1, 1), dtype=torch.complex64, device=dev)
            payload0 = torch.empty((0, 1, link.tb_size_bits), dtype=torch.float32, device=dev)
            tx_grid0 = torch.empty((0, 1, n_ports, n_sym, n_sc), dtype=torch.complex64, device=dev)
            rx_grid0 = torch.empty((0, 1, n_rx, n_sym, n_sc), dtype=torch.complex64, device=dev)
            rx_bcast_grid0 = torch.empty((0, 1, 1, n_sym, n_sc), dtype=torch.complex64, device=dev)

            with self.subTest(ext_compiled=compiled):
                self.assertEqual(link.count_block_errors(0, no_scalar, channel_response=h_empty), 0)
                self.assertEqual(link.count_block_errors(0, no_empty, channel_response=h_bcast, payload=payload0), 0)
                self.assertEqual(
                    link.count_block_errors(
                        0, no_scalar, channel_response=h_bcast, payload=payload0,
                        tx_grid=tx_grid0, standard_noise=rx_grid0,
                    ),
                    0,
                )
                self.assertEqual(
                    link.count_block_errors(
                        0, no_scalar, channel_response=h_bcast_rx, payload=payload0,
                        noiseless_signal=rx_bcast_grid0, standard_noise=rx_bcast_grid0,
                    ),
                    0,
                )
                res_t = link.count_block_errors_tensor(
                    0, no_scalar, channel_response=h_bcast, payload=payload0,
                    noiseless_signal=rx_grid0, standard_noise=rx_grid0,
                )
                self.assertEqual((res_t.shape, res_t.dtype, res_t.device, int(res_t.item())), ((), torch.int64, dev, 0))

                # Invalid external-channel shapes at batch_size=0 must raise ValueError.
                invalid_calls = [
                    {"channel_response": None},
                    {"channel_response": torch.ones((2, 1, n_rx, 1, n_ports, n_sym, n_sc), dtype=torch.complex64, device=dev)},
                    {"channel_response": torch.ones((0, 1, n_rx, 1, n_ports, n_sym), dtype=torch.complex64, device=dev)},
                    {"channel_response": h_bcast, "payload": torch.empty((0, 1, link.tb_size_bits + 1), dtype=torch.float32, device=dev)},
                    {"channel_response": h_bcast, "payload": payload0, "tx_grid": torch.empty((1, 1, n_ports, n_sym, n_sc), dtype=torch.complex64, device=dev)},
                    {
                        "channel_response": h_bcast, "payload": payload0,
                        "noiseless_signal": torch.empty((1, 1, n_rx, n_sym, n_sc), dtype=torch.complex64, device=dev),
                        "standard_noise": rx_grid0,
                    },
                    {
                        "channel_response": h_bcast, "payload": payload0,
                        "standard_noise": torch.empty((0, 1, n_rx + 1, n_sym, n_sc), dtype=torch.complex64, device=dev),
                    },
                ]
                for kwargs in invalid_calls:
                    with self.assertRaises(ValueError):
                        link.count_block_errors(0, no_scalar, **kwargs)
                    with self.assertRaises(ValueError):
                        link.count_block_errors_tensor(0, no_scalar, **kwargs)

    def test_pusch_link_external_perfect_csi_broadcast_channel_response(self):
        # Bug #3: external_channel=True with estimator="perfect" and broadcast channel_response
        # must expand cleanly to match noiseless_signal across bs=0,1,2 and eager/compiled paths.
        for num_rx in (4, 8):
            cfg = SimulationConfig(
                carrier=CarrierSettings(n_size_grid=4),
                pusch=PuschSettings(num_antenna_ports=2, rank=2, mcs_index=5),
                channel=ChannelSettings(kind="tdl", profile="A", num_rx_ant=num_rx, estimator="perfect"),
            )
            for compiled in (False, True):
                cache = make_adaptive_phy_graph_cache() if compiled else None
                link = PuschLink(cfg, external_channel=True, phy_graph_cache=cache)
                dev = torch.device(link._transmitter.device)
                n_sym = link.resource_grid.num_ofdm_symbols
                n_sc = link.resource_grid.fft_size
                no = torch.full((1,), 1e-4, dtype=torch.float32, device=dev)
                for h_shape in ((1, 1, 1, 1, 2, n_sym, n_sc), (1, 1, 1, 1, 2, 1, 1)):
                    h_bcast = torch.ones(h_shape, dtype=torch.complex64, device=dev)
                    for bs in (0, 1, 2):
                        with self.subTest(num_rx=num_rx, compiled=compiled, h_shape=h_shape, bs=bs):
                            payload = torch.zeros((bs, 1, link.tb_size_bits), dtype=torch.float32, device=dev)
                            tx_grid = link._transmitter(payload) * link._tx_amplitude_scale if bs > 0 else torch.empty(
                                (0, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev,
                            )
                            h_full = h_bcast.expand((bs, 1, num_rx, 1, 2, n_sym, n_sc)).contiguous()
                            y_sig = link.noiseless_signal(payload, h_full) if bs > 0 else torch.empty(
                                (0, 1, num_rx, n_sym, n_sc), dtype=torch.complex64, device=dev,
                            )
                            sn = torch.zeros((bs, 1, num_rx, n_sym, n_sc), dtype=torch.complex64, device=dev)
                            got = link.count_block_errors(
                                bs, no, channel_response=h_bcast, payload=payload,
                                standard_noise=sn, noiseless_signal=y_sig,
                            )
                            ref = link.count_block_errors(
                                bs, no, channel_response=h_full, payload=payload,
                                standard_noise=sn, noiseless_signal=y_sig,
                            )
                            self.assertEqual(got, ref)
                            self.assertEqual(got, 0)
                            got_t = link.count_block_errors_tensor(
                                bs, no, channel_response=h_bcast, payload=payload,
                                standard_noise=sn, noiseless_signal=y_sig,
                            )
                            self.assertEqual((got_t.shape, got_t.dtype, got_t.device, int(got_t.item())), ((), torch.int64, dev, 0))
                            if bs > 0:
                                h_grid_bcast = torch.ones((1, 1, num_rx, 1, 2, 1, 1), dtype=torch.complex64, device=dev)
                                got_grid = link.count_block_errors(
                                    bs, no, channel_response=h_grid_bcast, payload=payload,
                                    tx_grid=tx_grid, standard_noise=sn,
                                )
                                self.assertEqual(got_grid, 0)

    def test_pusch_link_compiled_graph_cache_validates_inputs_eagerly(self):
        # Bug #4: post-prime invalid inputs on compile_phy=True must raise ValueError eagerly,
        # not torch._dynamo.exc.Unsupported inside fullgraph compilation.
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=2, rank=2, mcs_index=5),
            channel=ChannelSettings(kind="tdl", profile="A", num_rx_ant=2, estimator="lmmse"),
        )
        link = PuschLink(cfg, external_channel=True, phy_graph_cache=make_adaptive_phy_graph_cache())
        dev = torch.device(link._transmitter.device)
        n_sym = link.resource_grid.num_ofdm_symbols
        n_sc = link.resource_grid.fft_size
        no = torch.tensor(0.1, dtype=torch.float32, device=dev)

        for bs in (1, 0):
            payload = torch.zeros((bs, 1, link.tb_size_bits), dtype=torch.float32, device=dev)
            h = torch.ones((bs, 1, 2, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev)
            tx_grid = torch.zeros((bs, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev)
            y_sig = torch.zeros((bs, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev)
            sn = torch.zeros((bs, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev)

            # Prime all 3 graph cache key paths (direct, tx_grid, noiseless_signal) twice each.
            for _ in range(2):
                link.count_block_errors(bs, no, channel_response=h, payload=payload, standard_noise=sn)
                link.count_block_errors(bs, no, channel_response=h, payload=payload, standard_noise=sn, tx_grid=tx_grid)
                link.count_block_errors(bs, no, channel_response=h, payload=payload, standard_noise=sn, noiseless_signal=y_sig)

            bad_cases = [
                dict(channel_response=h, payload=torch.zeros((bs, 1, link.tb_size_bits - 1), dtype=torch.float32, device=dev), standard_noise=sn),
                dict(channel_response=torch.ones((bs + 2, 1, 2, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev), payload=payload, standard_noise=sn),
                dict(channel_response=torch.ones((bs, 1, 2, 1, 2, n_sym), dtype=torch.complex64, device=dev), payload=payload, standard_noise=sn),
                dict(channel_response=h, payload=payload, standard_noise=sn, tx_grid=torch.zeros((bs, 1, 1, n_sym, n_sc), dtype=torch.complex64, device=dev)),
                dict(channel_response=h, payload=payload, standard_noise=sn, noiseless_signal=torch.zeros((bs, 1, 3, n_sym, n_sc), dtype=torch.complex64, device=dev)),
                dict(channel_response=h, payload=payload, standard_noise=torch.zeros((bs, 1, 3, n_sym, n_sc), dtype=torch.complex64, device=dev)),
                dict(channel_response=h, payload=payload, standard_noise=torch.zeros((bs, 1, 3, n_sym, n_sc), dtype=torch.complex64, device=dev), noiseless_signal=y_sig),
            ]
            for idx, kwargs in enumerate(bad_cases):
                with self.subTest(bs=bs, bad_idx=idx), self.assertRaises(ValueError):
                    link.count_block_errors(bs, no, **kwargs)

        # Also verify internal-channel compiled link rejects invalid inputs with ValueError post-prime.
        int_link = PuschLink(cfg, phy_graph_cache=make_adaptive_phy_graph_cache())
        int_dev = torch.device(int_link._transmitter.device)
        for bs in (1, 0):
            p = torch.zeros((bs, 1, int_link.tb_size_bits), dtype=torch.float32, device=int_dev)
            for _ in range(2):
                int_link.count_block_errors(bs, 0.1, payload=p)
            for kwargs in (
                dict(payload=torch.zeros((bs, 1, int_link.tb_size_bits - 1), dtype=torch.float32, device=int_dev)),
                dict(payload=p, standard_noise=torch.zeros((bs, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=int_dev)),
                dict(payload=p, channel_response=torch.ones((bs, 1, 2, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=int_dev)),
            ):
                with self.subTest(internal_bs=bs, keys=tuple(kwargs)), self.assertRaises(ValueError):
                    int_link.count_block_errors(bs, 0.1, **kwargs)

    def test_pusch_link_noise_variance_shape_matches_detector_capabilities(self):
        # Bug #5: Sionna LinearDetector (num_rx_ant < 8 with estimator in ('perfect', 'ls'))
        # only supports <=3D noise variance; reject 4D/5D no at both bs=0 and bs=1.
        for estimator in ("perfect", "ls"):
            cfg = SimulationConfig(
                carrier=CarrierSettings(n_size_grid=4),
                pusch=PuschSettings(mcs_index=5),
                channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator=estimator),
            )
            link = PuschLink(cfg)
            dev = torch.device(link._transmitter.device)
            n_sym = link.resource_grid.num_ofdm_symbols
            n_sc = link.resource_grid.fft_size
            no_3d = torch.full((1, 1, 2), 0.05, dtype=torch.float32, device=dev)
            for bs in (0, 1):
                with self.subTest(estimator=estimator, bs=bs):
                    errs = link.count_block_errors(bs, no_3d)
                    self.assertIn(errs, (0, 1) if bs == 1 else (0,))
                    for bad_shape in ((1, 1, 2, 1), (1, 1, 2, 1, 1), (1, 1, 2, n_sym, n_sc)):
                        bad_no = torch.full(bad_shape, 0.05, dtype=torch.float32, device=dev)
                        with self.assertRaises(ValueError):
                            link.count_block_errors(bs, bad_no)
                        with self.assertRaises(ValueError):
                            link.count_block_errors_tensor(bs, bad_no)

        # Custom detectors (num_rx_ant >= 8 or estimator == "lmmse") continue to accept 5D no.
        for num_rx, estimator in ((8, "perfect"), (8, "ls"), (2, "lmmse")):
            cfg = SimulationConfig(
                carrier=CarrierSettings(n_size_grid=4),
                pusch=PuschSettings(mcs_index=5),
                channel=ChannelSettings(kind="tdl", num_rx_ant=num_rx, estimator=estimator),
            )
            link = PuschLink(cfg)
            dev = torch.device(link._transmitter.device)
            no_5d = torch.full((1, 1, num_rx, 1, 1), 0.05, dtype=torch.float32, device=dev)
            for bs in (0, 1):
                with self.subTest(num_rx=num_rx, estimator=estimator, bs=bs):
                    errs = link.count_block_errors(bs, no_5d)
                    self.assertIn(errs, (0, 1) if bs == 1 else (0,))

    def test_noiseless_signal_validates_channel_shape_and_compiled_inputs_eagerly(self):
        # noiseless_signal must validate channel_response shape/TX-port count (preventing silent
        # ApplyOFDMChannel broadcasting across mismatched ports or 6D shapes), and both
        # transmit_grid and noiseless_signal must validate eagerly before compiled graph capture.
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(num_antenna_ports=1, rank=1, precoding="non-codebook", mcs_index=5),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="lmmse"),
        )
        for compiled in (False, True):
            cache = make_adaptive_phy_graph_cache() if compiled else None
            link = PuschLink(cfg, external_channel=True, phy_graph_cache=cache)
            dev = torch.device(link._transmitter.device)
            n_sym = link.resource_grid.num_ofdm_symbols
            n_sc = link.resource_grid.fft_size
            payload = torch.zeros((1, 1, link.tb_size_bits), dtype=torch.float32, device=dev)
            h_ok = torch.ones((1, 1, 2, 1, 1, n_sym, n_sc), dtype=torch.complex64, device=dev)
            # Prime and compile transmit_grid, noiseless_signal(payload, h), and noiseless_signal(None, h, tx_grid=...).
            for _ in range(2):
                g_ok = link.transmit_grid(payload)
                y_ok = link.noiseless_signal(payload, h_ok)
                y_grid = link.noiseless_signal(None, h_ok, tx_grid=g_ok)
                self.assertTrue(torch.allclose(y_ok, y_grid))

            # Broadcast channel and batch_size=0 continue to work in both eager and compiled modes.
            h_bcast = torch.ones((1, 1, 1, 1, 1, 1, 1), dtype=torch.complex64, device=dev)
            self.assertEqual(tuple(link.noiseless_signal(payload, h_bcast).shape), (1, 1, 1, n_sym, n_sc))
            p0 = torch.empty((0, 1, link.tb_size_bits), dtype=torch.float32, device=dev)
            g0 = link.transmit_grid(p0)
            self.assertEqual(tuple(g0.shape), (0, 1, 1, n_sym, n_sc))
            self.assertEqual(tuple(link.noiseless_signal(p0, h_bcast).shape), (0, 1, 1, n_sym, n_sc))
            self.assertEqual(tuple(link.noiseless_signal(None, h_bcast, tx_grid=g0).shape), (0, 1, 1, n_sym, n_sc))

            with self.subTest(compiled=compiled, op="transmit_grid"):
                for bad_payload in (
                    None,
                    torch.zeros((1, link.tb_size_bits), dtype=torch.float32, device=dev),
                    torch.zeros((1, 1, link.tb_size_bits - 1), dtype=torch.float32, device=dev),
                ):
                    with self.assertRaises(ValueError):
                        link.transmit_grid(bad_payload)

            bad_channels = (
                None,
                torch.ones((1, 1, 2, 1, 4, n_sym, n_sc), dtype=torch.complex64, device=dev),
                torch.ones((1, 1, 2, 1, n_sym, n_sc), dtype=torch.complex64, device=dev),
                torch.ones((1, 1, 2, 1, 1, n_sym, n_sc + 12), dtype=torch.complex64, device=dev),
                torch.ones((2, 1, 2, 1, 1, n_sym, n_sc), dtype=torch.complex64, device=dev),
                torch.ones((1, 1, 3, 1, 1, n_sym, n_sc), dtype=torch.complex64, device=dev),
            )
            for idx, bad_h in enumerate(bad_channels):
                with self.subTest(compiled=compiled, bad_h=idx):
                    with self.assertRaises(ValueError):
                        link.noiseless_signal(payload, bad_h)
                    with self.assertRaises(ValueError):
                        link.noiseless_signal(None, bad_h, tx_grid=g_ok)

            with self.subTest(compiled=compiled, op="noiseless_signal_payload_or_grid"):
                with self.assertRaises(ValueError):
                    link.noiseless_signal(None, h_ok)
                with self.assertRaises(ValueError):
                    link.noiseless_signal(torch.zeros((1, 1, link.tb_size_bits - 1), dtype=torch.float32, device=dev), h_ok)
                with self.assertRaises(ValueError):
                    link.noiseless_signal(None, h_ok, tx_grid=torch.zeros((1, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev))
                with self.assertRaises(ValueError):
                    link.noiseless_signal(torch.zeros((2, 1, link.tb_size_bits), dtype=torch.float32, device=dev), h_ok, tx_grid=g_ok)

        # Broadcast channel_response with tx_grid must key compiled graphs by tx_grid batch size,
        # not channel_response's broadcast batch=1 dimension.
        link_b = PuschLink(cfg, external_channel=True, phy_graph_cache=make_adaptive_phy_graph_cache())
        dev_b = torch.device(link_b._transmitter.device)
        n_sym = link_b.resource_grid.num_ofdm_symbols
        n_sc = link_b.resource_grid.fft_size
        h_b = torch.ones((1, 1, 2, 1, 1, 1, 1), dtype=torch.complex64, device=dev_b)
        g1 = link_b.transmit_grid(torch.zeros((1, 1, link_b.tb_size_bits), dtype=torch.float32, device=dev_b))
        g2 = link_b.transmit_grid(torch.zeros((2, 1, link_b.tb_size_bits), dtype=torch.float32, device=dev_b))
        compiled_graphs = 0
        compiled_calls = 0
        orig_compile = torch.compile

        def counting_compile(fn, **kwargs):
            def counting_backend(gm, example_inputs):
                nonlocal compiled_graphs
                compiled_graphs += 1

                def run_gm(*args):
                    nonlocal compiled_calls
                    compiled_calls += 1
                    return gm(*args)

                return run_gm

            return orig_compile(fn, **{**kwargs, "backend": counting_backend})

        with patch("pusch_baseline.link.torch.compile", side_effect=counting_compile):
            for _ in range(3):
                y1 = link_b.noiseless_signal(None, h_b, tx_grid=g1)
                y2 = link_b.noiseless_signal(None, h_b, tx_grid=g2)
                self.assertEqual(tuple(y1.shape), (1, 1, 2, n_sym, n_sc))
                self.assertEqual(tuple(y2.shape), (2, 1, 2, n_sym, n_sc))
        self.assertEqual(compiled_graphs, 2)
        self.assertEqual(compiled_calls, 4)

    def test_internal_double_precision_preserves_python_float_noise_variance(self):
        # Internal AWGN/TDL links in precision="double" must coerce scalar Python float no to
        # float64 before calling Sionna Block.__call__, avoiding float32 truncation/underflow.
        for kind, num_rx, estimator in (("awgn", 1, "perfect"), ("tdl", 2, "lmmse")):
            cfg = SimulationConfig(
                precision="double",
                carrier=CarrierSettings(n_size_grid=4),
                channel=ChannelSettings(kind=kind, num_rx_ant=num_rx, estimator=estimator),
            )
            link = PuschLink(cfg, external_channel=False)
            with self.subTest(kind=kind):
                self.assertEqual(link.count_block_errors(1, 1e-100), 0)
                if estimator == "lmmse":
                    seen = []
                    orig_call = link._receiver._channel_estimator.call

                    def record_no(y, no):
                        seen.append((no.dtype, float(no.item())))
                        return orig_call(y, no)

                    with patch.object(link._receiver._channel_estimator, "call", side_effect=record_no):
                        link.count_block_errors(1, 0.1)
                    self.assertEqual(seen, [(torch.float64, 0.1)])

    def test_compiled_count_block_errors_float_no_avoids_recompiles(self):
        # Coercing no to a tensor eagerly before entering phy_graph_cache prevents Dynamo from
        # guarding on scalar Python float values and hitting recompile_limit across SNR sweeps.
        cfg = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2, estimator="lmmse"),
        )
        link = PuschLink(cfg, external_channel=True, phy_graph_cache=make_adaptive_phy_graph_cache())
        dev = torch.device(link._transmitter.device)
        n_sym = link.resource_grid.num_ofdm_symbols
        n_sc = link.resource_grid.fft_size
        h = torch.ones((1, 1, 2, 1, 1, n_sym, n_sc), dtype=torch.complex64, device=dev)
        payload = torch.zeros((1, 1, link.tb_size_bits), dtype=torch.float32, device=dev)
        sn = torch.zeros((1, 1, 2, n_sym, n_sc), dtype=torch.complex64, device=dev)
        compiled_graphs = 0
        compiled_calls = 0
        orig_compile = torch.compile

        def counting_compile(fn, **kwargs):
            def counting_backend(gm, example_inputs):
                nonlocal compiled_graphs
                compiled_graphs += 1

                def run_gm(*args):
                    nonlocal compiled_calls
                    compiled_calls += 1
                    return gm(*args)

                return run_gm

            return orig_compile(fn, **{**kwargs, "backend": counting_backend})

        with patch("pusch_baseline.link.torch.compile", side_effect=counting_compile):
            for k in range(12):
                self.assertEqual(
                    link.count_block_errors(1, 0.01 * (k + 1), channel_response=h, payload=payload, standard_noise=sn),
                    0,
                )
            self.assertEqual(
                link.count_block_errors(
                    1, link.noise_variance(15.0), channel_response=h, payload=payload, standard_noise=sn,
                ),
                0,
            )
        self.assertEqual(compiled_graphs, 1)
        self.assertEqual(compiled_calls, 12)


if __name__ == "__main__":
    unittest.main()
