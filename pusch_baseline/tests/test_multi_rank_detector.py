"""Unit tests for MultiRankLmmseDetector, multi-RX config helpers, and 32R-256R PHY scaling."""

from __future__ import annotations

from dataclasses import replace
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pusch_baseline.config import (
    CANONICAL_BS_PANELS,
    SUPPORTED_RX_ANTENNAS,
    CarrierSettings,
    ChannelSettings,
    DmrsSettings,
    PanelSettings,
    PuschSettings,
    SimulationConfig,
    SweepSettings,
    canonical_bs_panel,
    load_config,
    parse_bs_panel_spec,
    rx_array_gain_shift_db,
    with_rx_antennas,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _make_pusch_grid(rank: int, *, precision: str, num_prbs: int = 4, num_cdm: int = 2,
                     port_set: tuple[int, ...] | None = None):
    from sionna.phy.nr import PUSCHConfig, PUSCHPilotPattern
    from sionna.phy.ofdm import ResourceGrid

    pc = PUSCHConfig()
    pc.carrier.n_size_grid = num_prbs
    pc.num_antenna_ports = 4 if rank > 1 else 1
    pc.num_layers = rank
    pc.precoding = "codebook" if rank > 1 else "non-codebook"
    pc.dmrs.config_type = 1
    pc.dmrs.length = 1
    pc.dmrs.additional_position = 1
    pc.dmrs.num_cdm_groups_without_data = num_cdm
    pc.dmrs.dmrs_port_set = list(range(rank)) if port_set is None else list(port_set)
    pp = PUSCHPilotPattern([pc], precision=precision)
    rg = ResourceGrid(
        num_ofdm_symbols=14,
        fft_size=12 * num_prbs,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=rank,
        pilot_pattern=pp,
        precision=precision,
    )
    return rg


class MultiRxConfigTests(unittest.TestCase):
    def test_canonical_tables_and_gain_shift(self):
        self.assertEqual(SUPPORTED_RX_ANTENNAS, (32, 64, 128, 256))
        for pol, table in CANONICAL_BS_PANELS.items():
            self.assertEqual(tuple(sorted(table)), SUPPORTED_RX_ANTENNAS)
            for n_rx, (rows, cols) in table.items():
                panel = canonical_bs_panel(n_rx, polarization=pol)
                self.assertEqual((panel.rows, panel.cols), (rows, cols))
                self.assertEqual(panel.polarization, pol)
                self.assertEqual(panel.num_antennas, n_rx)
                self.assertEqual(panel.polarization_type, "cross" if pol == "dual" else "V")

        self.assertEqual(rx_array_gain_shift_db(32), -3)
        self.assertEqual(rx_array_gain_shift_db(64), 0)
        self.assertEqual(rx_array_gain_shift_db(128), 3)
        self.assertEqual(rx_array_gain_shift_db(256), 6)
        self.assertEqual(rx_array_gain_shift_db(256, 32), 9)
        self.assertEqual(rx_array_gain_shift_db(32, 128), -6)

        for bad in (0, -32, True, 64.0, "64"):
            with self.assertRaises(ValueError):
                rx_array_gain_shift_db(bad)
            with self.assertRaises(ValueError):
                rx_array_gain_shift_db(64, bad)

    def test_canonical_bs_panel_preserves_base_and_rejects_unknown(self):
        base = load_config(CONFIGS / "cdl_c_4t64r_codebooks.json").channel.bs_panel
        p128 = canonical_bs_panel(128, base)
        self.assertEqual((p128.rows, p128.cols, p128.num_antennas), (8, 16, 128))
        self.assertEqual(p128.pattern, "38.901")
        self.assertEqual(p128.horizontal_spacing_lambda, 0.5)
        self.assertEqual(p128.vertical_spacing_lambda, 1.5)
        self.assertEqual(p128.orientation_deg, (0.0, 10.0, 0.0))
        self.assertEqual((p128.polarization, p128.polarization_type), ("single", "V"))

        p256_dual = canonical_bs_panel(256, base, polarization="dual")
        self.assertEqual((p256_dual.rows, p256_dual.cols, p256_dual.num_antennas), (8, 16, 256))
        self.assertEqual((p256_dual.polarization, p256_dual.polarization_type), ("dual", "cross"))
        self.assertEqual(p256_dual.vertical_spacing_lambda, 1.5)

        p64_vh = canonical_bs_panel(64, base, polarization="dual", polarization_type="VH")
        self.assertEqual((p64_vh.rows, p64_vh.cols, p64_vh.polarization_type), (4, 8, "VH"))

        with self.assertRaisesRegex(ValueError, "--bs-panel"):
            canonical_bs_panel(48, base)
        with self.assertRaises(ValueError):
            canonical_bs_panel(64, base, polarization="triple")

    def test_parse_bs_panel_spec(self):
        base = load_config(CONFIGS / "cdl_c_4t64r_codebooks.json").channel.bs_panel
        cases = (
            ("4x8", 4, 8, "single", "V", 32),
            ("8X16", 8, 16, "single", "V", 128),
            ("16\u00d716", 16, 16, "single", "V", 256),
            ("4x4xdual", 4, 4, "dual", "cross", 32),
            (" 8 x 16 x CROSS ", 8, 16, "dual", "cross", 256),
            ("4x8x2", 4, 8, "dual", "cross", 64),
            ("4x8xVH", 4, 8, "dual", "VH", 64),
            ("8x8x1", 8, 8, "single", "V", 64),
            ("8x8xsingle", 8, 8, "single", "V", 64),
            ("8x8xH", 8, 8, "single", "H", 64),
        )
        for spec, r, c, pol, pol_type, n_ant in cases:
            with self.subTest(spec=spec):
                panel = parse_bs_panel_spec(spec, base)
                self.assertEqual((panel.rows, panel.cols, panel.polarization, panel.polarization_type),
                                 (r, c, pol, pol_type))
                self.assertEqual(panel.num_antennas, n_ant)
                self.assertEqual(panel.pattern, "38.901")
                self.assertEqual(panel.vertical_spacing_lambda, 1.5)

        dual_base = PanelSettings(rows=4, cols=8, polarization="dual", polarization_type="VH", pattern="38.901")
        inherited = parse_bs_panel_spec("8x8", dual_base)
        self.assertEqual((inherited.polarization, inherited.polarization_type, inherited.num_antennas),
                         ("dual", "VH", 128))

        for bad in ("", "8", "0x8", "-4x8", "4x8x3", "4x8xbad", "4x8xsingle x2", "4.0x8", 64):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_bs_panel_spec(bad, base)

    def test_with_rx_antennas_and_dual_pol_json_default(self):
        cdl_cfg = load_config(CONFIGS / "cdl_c_4t64r_codebooks.json")
        self.assertIs(with_rx_antennas(cdl_cfg), cdl_cfg)

        c32 = with_rx_antennas(cdl_cfg, rx_ant=32, shift_snr=True)
        self.assertEqual(c32.num_rx_ant, 32)
        self.assertEqual((c32.channel.bs_panel.rows, c32.channel.bs_panel.cols), (4, 8))
        self.assertEqual(c32.sweep.snr_db, (-17.0, -13.0, -9.0, -5.0, -1.0, 3.0))

        c256 = with_rx_antennas(cdl_cfg, rx_ant=256, shift_snr=True)
        self.assertEqual(c256.num_rx_ant, 256)
        self.assertEqual((c256.channel.bs_panel.rows, c256.channel.bs_panel.cols), (16, 16))
        self.assertEqual(c256.sweep.snr_db, (-26.0, -22.0, -18.0, -14.0, -10.0, -6.0))

        c256_noshift = with_rx_antennas(cdl_cfg, rx_ant=256, shift_snr=False)
        self.assertEqual(c256_noshift.sweep.snr_db, cdl_cfg.sweep.snr_db)

        c64_same = with_rx_antennas(cdl_cfg, rx_ant=64, shift_snr=True)
        self.assertEqual(c64_same.sweep.snr_db, cdl_cfg.sweep.snr_db)

        custom_panel = parse_bs_panel_spec("8x16xdual", cdl_cfg.channel.bs_panel)
        c_custom = with_rx_antennas(cdl_cfg, bs_panel=custom_panel, shift_snr=True)
        self.assertEqual(c_custom.num_rx_ant, 256)
        self.assertEqual(c_custom.channel.bs_panel.polarization_type, "cross")

        with self.assertRaises(ValueError):
            with_rx_antennas(cdl_cfg, rx_ant=64, bs_panel=custom_panel)

        tdl_cfg = load_config(CONFIGS / "tdl_2x2.json")
        tdl_32 = with_rx_antennas(tdl_cfg, rx_ant=32, shift_snr=True)
        self.assertEqual(tdl_32.num_rx_ant, 32)
        self.assertEqual(tdl_32.sweep.snr_db, tdl_cfg.sweep.snr_db)
        with self.assertRaises(ValueError):
            with_rx_antennas(tdl_cfg, bs_panel=custom_panel)

        # Dual polarization in JSON defaults polarization_type to "cross" when omitted.
        raw = json.loads((CONFIGS / "cdl_c_4t64r.json").read_text(encoding="utf-8"))
        raw["channel"]["bs_panel"] = {"rows": 4, "cols": 8, "polarization": "dual", "pattern": "38.901"}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dual.json"
            p.write_text(json.dumps(raw), encoding="utf-8")
            loaded = load_config(p)
            self.assertEqual(loaded.num_rx_ant, 64)
            self.assertEqual(loaded.channel.bs_panel.polarization_type, "cross")

            raw["channel"]["bs_panel"]["polarization_type"] = "V"
            p.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(p)

    def test_config_module_stays_pure_python(self):
        code = (
            "import sys, pusch_baseline.config as c; "
            "assert not ({'numpy', 'torch', 'sionna'} & set(sys.modules)); "
            "assert c.rx_array_gain_shift_db(256) == 6; "
            "assert c.canonical_bs_panel(128).num_antennas == 128"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_waterfall_snr_grid_shifted_bounds_and_default_parity(self):
        from pusch_baseline.mcs_waterfall import WATERFALL_REVISION, WATERFALL_SNRS, sample_curve, waterfall_snr_grid

        self.assertEqual(WATERFALL_REVISION, 10)
        self.assertEqual(waterfall_snr_grid(1.0), WATERFALL_SNRS)
        self.assertEqual(len(waterfall_snr_grid(0.5)), 97)
        g025 = waterfall_snr_grid(0.25)
        self.assertEqual((g025[0], g025[-1], len(g025)), (-36.0, 12.0, 193))

        g256_1 = waterfall_snr_grid(1.0, min_snr_db=-42, max_snr_db=6)
        self.assertEqual((g256_1[0], g256_1[-1], len(g256_1)), (-42, 6, 49))
        g256_q = waterfall_snr_grid(0.25, min_snr_db=-42, max_snr_db=6)
        self.assertEqual((g256_q[0], g256_q[-1], len(g256_q)), (-42.0, 6.0, 193))
        g32_h = waterfall_snr_grid(0.5, min_snr_db=-33, max_snr_db=15)
        self.assertEqual((g32_h[0], g32_h[-1], len(g32_h)), (-33.0, 15.0, 97))

        for bad_min, bad_max in ((12, -36), (0, 0), (-36.0, 12), (False, 12)):
            with self.assertRaises(ValueError):
                waterfall_snr_grid(1.0, min_snr_db=bad_min, max_snr_db=bad_max)

        # Verify sample_curve shifts initial bracket center by -rx_array_gain_shift_db on CDL.
        cfg64 = load_config(CONFIGS / "cdl_c_4t64r_codebooks.json")
        cfg256 = with_rx_antennas(cfg64, rx_ant=256)
        measured_snrs: list[float] = []
        bank256 = {"snrs": list(g256_1), "num_tb": 64}

        def fake_point(snr: float) -> dict:
            measured_snrs.append(snr)
            bler = 1.0 if snr <= -36.0 else (0.5 if snr == -35.0 else (0.1 if snr == -34.0 else 0.0))
            return {"snr_db": snr, "bler": bler}

        sample_curve(cfg256, bank256, 0, None, 1.0, fake_point)
        # 256R LMMSE MCS 0 center = -26 - 5 - 6 = -37 -> initial low = -41 dB.
        self.assertEqual(measured_snrs[0], -41.0)


class MultiRankDetectorTests(unittest.TestCase):
    def test_parity_with_sionna_linear_detector_ranks_modulations_and_precisions(self):
        from sionna.phy.mimo import StreamManagement
        from sionna.phy.ofdm import LinearDetector
        from pusch_baseline.multi_rank_detector import MultiRankLmmseDetector

        gen = torch.Generator().manual_seed(1234)
        for precision, rdtype in (("single", torch.float32), ("double", torch.float64)):
            tol = 5e-5 if precision == "single" else 1e-11
            for rank in (2, 3, 4):
                rg = _make_pusch_grid(rank, precision=precision, num_prbs=4, num_cdm=2)
                sm = StreamManagement(np.ones([1, 1], bool), rank)
                y = torch.complex(
                    torch.randn(2, 1, 8, 14, 48, dtype=rdtype, generator=gen),
                    torch.randn(2, 1, 8, 14, 48, dtype=rdtype, generator=gen),
                )
                h = torch.complex(
                    torch.randn(2, 1, 8, 1, rank, 14, 48, dtype=rdtype, generator=gen),
                    torch.randn(2, 1, 8, 1, rank, 14, 48, dtype=rdtype, generator=gen),
                )
                no_scalar = torch.tensor(0.25, dtype=rdtype)
                no_per_ant = torch.rand(2, 1, 8, dtype=rdtype, generator=gen) * 0.4 + 0.05
                ev_cases = (
                    ("scalar", torch.tensor(0.05, dtype=rdtype), no_scalar),
                    ("per_stream", torch.rand(2, 1, 1, 1, rank, 14, 48, dtype=rdtype, generator=gen) * 0.15, no_scalar),
                    ("per_ant", torch.rand(2, 1, 8, 1, rank, 14, 48, dtype=rdtype, generator=gen) * 0.15, no_per_ant),
                    ("per_sym", torch.rand(1, 1, 1, 1, 1, 14, 1, dtype=rdtype, generator=gen) * 0.15, no_scalar),
                    ("per_sc", torch.rand(1, 1, 1, 1, 1, 1, 48, dtype=rdtype, generator=gen) * 0.15, no_scalar),
                    ("1d_sc", torch.rand(48, dtype=rdtype, generator=gen) * 0.15, no_scalar),
                )
                for qam in (2, 4, 6, 8):
                    fast = MultiRankLmmseDetector(rg, qam, precision=precision)
                    native = LinearDetector("lmmse", "bit", "maxlog", rg, sm, "qam", qam, precision=precision)
                    for label, ev, no in ev_cases:
                        with self.subTest(precision=precision, rank=rank, qam=qam, ev=label):
                            llr_f = fast(y, h, ev, no)
                            llr_n = native(y, h, ev, no)
                            self.assertEqual(llr_f.shape, llr_n.shape)
                            self.assertEqual(llr_f.dtype, rdtype)
                            rel = (llr_f - llr_n).abs().max().item() / max(1.0, llr_n.abs().max().item())
                            self.assertLess(rel, tol)

    def test_mixed_pilot_data_symbols_and_null_subcarriers_parity(self):
        from sionna.phy.mimo import StreamManagement
        from sionna.phy.ofdm import LinearDetector, ResourceGrid
        from pusch_baseline.multi_rank_detector import MultiRankLmmseDetector

        # Case 1: Mixed data + pilot OFDM symbol (num_cdm_groups_without_data=1, Rank 2).
        rg_mixed = _make_pusch_grid(2, precision="double", num_prbs=4, num_cdm=1, port_set=(0, 1))
        sm2 = StreamManagement(np.ones([1, 1], bool), 2)
        fast = MultiRankLmmseDetector(rg_mixed, 4, precision="double")
        self.assertFalse(fast._all_symbols_full)
        native = LinearDetector("lmmse", "bit", "maxlog", rg_mixed, sm2, "qam", 4, precision="double")
        gen = torch.Generator().manual_seed(77)
        y = torch.complex(
            torch.randn(1, 1, 6, 14, 48, dtype=torch.float64, generator=gen),
            torch.randn(1, 1, 6, 14, 48, dtype=torch.float64, generator=gen),
        )
        h = torch.complex(
            torch.randn(1, 1, 6, 1, 2, 14, 48, dtype=torch.float64, generator=gen),
            torch.randn(1, 1, 6, 1, 2, 14, 48, dtype=torch.float64, generator=gen),
        )
        ev = torch.rand(1, 1, 1, 1, 2, 14, 48, dtype=torch.float64, generator=gen) * 0.1
        no = torch.tensor(0.2, dtype=torch.float64)
        torch.testing.assert_close(fast(y, h, ev, no), native(y, h, ev, no), atol=1e-10, rtol=1e-10)

        # Case 2: ResourceGrid with guard & DC nulled subcarriers (64 - 9 - 1 = 54 eff_sc, divisible by 2).
        rg_null = ResourceGrid(
            num_ofdm_symbols=14, fft_size=64, subcarrier_spacing=30e3,
            num_tx=1, num_streams_per_tx=2, pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=[2, 11], num_guard_carriers=(4, 5), dc_null=True,
            precision="double",
        )
        fast_n = MultiRankLmmseDetector(rg_null, 4, precision="double")
        self.assertTrue(fast_n._has_null_subcarriers)
        native_n = LinearDetector("lmmse", "bit", "maxlog", rg_null, sm2, "qam", 4, precision="double")
        y_n = torch.complex(
            torch.randn(1, 1, 6, 14, 64, dtype=torch.float64, generator=gen),
            torch.randn(1, 1, 6, 14, 64, dtype=torch.float64, generator=gen),
        )
        eff_sc = rg_null.num_effective_subcarriers
        h_n = torch.complex(
            torch.randn(1, 1, 6, 1, 2, 14, eff_sc, dtype=torch.float64, generator=gen),
            torch.randn(1, 1, 6, 1, 2, 14, eff_sc, dtype=torch.float64, generator=gen),
        )
        torch.testing.assert_close(fast_n(y_n, h_n, 0.02, no), native_n(y_n, h_n, 0.02, no), atol=1e-10, rtol=1e-10)

    def test_extreme_zero_gain_collinear_and_compile_stability(self):
        from pusch_baseline.multi_rank_detector import MultiRankLmmseDetector

        for precision, rdtype, cdtype in (("single", torch.float32, torch.complex64),
                                          ("double", torch.float64, torch.complex128)):
            for rank in (2, 3):
                rg = _make_pusch_grid(rank, precision=precision, num_prbs=4, num_cdm=2)
                det = MultiRankLmmseDetector(rg, 4, precision=precision)
                compiled = torch.compile(det, backend="eager", fullgraph=True, dynamic=False, isolate_recompiles=True)

                # All-zero channel, collinear channel, noiseless, extreme scales.
                y_zero = torch.zeros(1, 1, 8, 14, 48, dtype=cdtype)
                h_zero = torch.zeros(1, 1, 8, 1, rank, 14, 48, dtype=cdtype)
                llr_z = det(y_zero, h_zero, 0.0, 0.1)
                self.assertTrue(torch.equal(llr_z, torch.zeros_like(llr_z)))

                # Collinear streams with zero noise must produce finite LLRs (no NaN/Inf).
                h_col = torch.ones(1, 1, 8, 1, rank, 14, 48, dtype=cdtype)
                y_col = torch.ones(1, 1, 8, 14, 48, dtype=cdtype)
                for no_val in (0.0, 1e-12, 1e20):
                    llr_c = det(y_col, h_col, 0.0, no_val)
                    self.assertTrue(torch.isfinite(llr_c).all().item())

                # Extreme amplitude scaling (overflow/underflow guard) + torch.compile parity.
                gen = torch.Generator().manual_seed(99)
                h_base = torch.complex(
                    torch.randn(1, 1, 8, 1, rank, 14, 48, dtype=rdtype, generator=gen),
                    torch.randn(1, 1, 8, 1, rank, 14, 48, dtype=rdtype, generator=gen),
                )
                y_base = torch.complex(
                    torch.randn(1, 1, 8, 14, 48, dtype=rdtype, generator=gen),
                    torch.randn(1, 1, 8, 14, 48, dtype=rdtype, generator=gen),
                )
                scales = (1e-25, 1e25) if precision == "single" else (1e-150, 1e150)
                for scale in scales:
                    llr_ext = det(y_base * scale, h_base * scale, 0.0, (0.2 * scale) * scale)
                    self.assertTrue(torch.isfinite(llr_ext).all().item())

                llr_eager = det(y_base, h_base, 0.05, 0.2)
                llr_comp = compiled(y_base, h_base, 0.05, 0.2)
                torch.testing.assert_close(llr_eager, llr_comp)

        # Empty batch & input validation checks.
        rg2 = _make_pusch_grid(2, precision="single", num_prbs=4, num_cdm=2)
        det2 = MultiRankLmmseDetector(rg2, 4, precision="single")
        empty = det2(
            torch.empty(0, 1, 8, 14, 48, dtype=torch.complex64),
            torch.empty(0, 1, 8, 1, 2, 14, 48, dtype=torch.complex64),
            0.0, 0.1,
        )
        self.assertEqual(empty.shape, (0, 1, 2, det2._num_data_symbols * 4))
        with self.assertRaises(ValueError):
            MultiRankLmmseDetector(rg2, 3, precision="single")
        with self.assertRaises(ValueError):
            det2(torch.zeros(1, 1, 8, 14, 64, dtype=torch.complex64),
                 torch.zeros(1, 1, 8, 1, 2, 14, 48, dtype=torch.complex64), 0.0, 0.1)


class MultiRxPhySmokeTests(unittest.TestCase):
    def test_detector_selection_and_end_to_end_32r_to_256r(self):
        from pusch_baseline.link import PuschLink
        from pusch_baseline.multi_rank_detector import MultiRankLmmseDetector
        from pusch_baseline.rank_one_detector import RankOneDetector

        base = load_config(CONFIGS / "cdl_c_4t64r.json")
        small_carrier = replace(base.carrier, n_size_grid=4)
        small_sweep = SweepSettings(snr_db=(10.0,), num_tb_per_snr=1, batch_size=1, seed=20261112)

        # Fixed-grant Rank-1 LS/LMMSE/Perfect across 32R, 64R, 128R, 256R (single-pol).
        for n_rx in SUPPORTED_RX_ANTENNAS:
            for estimator in ("ls", "lmmse", "perfect"):
                cfg = replace(
                    with_rx_antennas(base, rx_ant=n_rx),
                    carrier=small_carrier,
                    sweep=small_sweep,
                    channel=replace(with_rx_antennas(base, rx_ant=n_rx).channel, estimator=estimator),
                )
                with self.subTest(n_rx=n_rx, rank=1, estimator=estimator):
                    link = PuschLink(cfg, external_channel=False)
                    self.assertIsInstance(link._receiver._mimo_detector, RankOneDetector)
                    with torch.no_grad():
                        errs = link.count_block_errors(1, link.noise_variance(10.0))
                    self.assertIn(errs, (0, 1))

        # Fixed-grant Rank-2 LMMSE & LS across 32R, 64R, 128R, 256R (verifies zero N_rx x N_rx OOM!).
        rank2_pusch = replace(base.pusch, rank=2, tpmi=0, mcs_index=5)
        for n_rx in SUPPORTED_RX_ANTENNAS:
            for estimator in ("lmmse", "ls"):
                cfg_rx = with_rx_antennas(base, rx_ant=n_rx)
                cfg = replace(
                    cfg_rx,
                    carrier=small_carrier,
                    pusch=rank2_pusch,
                    sweep=small_sweep,
                    channel=replace(cfg_rx.channel, estimator=estimator),
                )
                with self.subTest(n_rx=n_rx, rank=2, estimator=estimator):
                    link = PuschLink(cfg, external_channel=False)
                    self.assertIsInstance(link._receiver._mimo_detector, MultiRankLmmseDetector)
                    with torch.no_grad():
                        errs = link.count_block_errors(1, link.noise_variance(10.0))
                    self.assertIn(errs, (0, 1))

        # Dual-pol BS panels at 32R (4x4x2) and 128R (8x8x2) with Rank 2.
        for n_rx in (32, 128):
            panel = canonical_bs_panel(n_rx, base.channel.bs_panel, polarization="dual")
            cfg = replace(
                base,
                carrier=small_carrier,
                pusch=rank2_pusch,
                sweep=small_sweep,
                channel=replace(base.channel, bs_panel=panel, estimator="lmmse"),
            )
            with self.subTest(dual_pol_n_rx=n_rx):
                link = PuschLink(cfg, external_channel=False)
                self.assertIsInstance(link._receiver._mimo_detector, MultiRankLmmseDetector)
                with torch.no_grad():
                    errs = link.count_block_errors(1, link.noise_variance(10.0))
                self.assertIn(errs, (0, 1))

    def test_continuous_cir_parity_at_256r_single_and_128r_dual(self):
        from sionna.phy import config as sionna_config
        from pusch_baseline.continuous_channel import ContinuousCir
        from pusch_baseline.link import build_cir_model

        base = load_config(CONFIGS / "cdl_c_4t64r_codebooks.json")
        cases = (
            ("single_256r", canonical_bs_panel(256, base.channel.bs_panel, polarization="single")),
            ("dual_128r", canonical_bs_panel(128, base.channel.bs_panel, polarization="dual")),
        )
        for label, panel in cases:
            with self.subTest(case=label):
                cfg = replace(base, carrier=replace(base.carrier, n_size_grid=4),
                              channel=replace(base.channel, bs_panel=panel))
                sionna_config.seed = 2026
                cdl = build_cir_model(cfg, None, None)
                cc = ContinuousCir(cdl, 2026, precision="single")
                a_cc, tau_cc = cc.sample(np.arange(14), 14 / cfg.slot_duration_s)
                rng = sionna_config.torch_rng(None)
                rng.set_state(cc._initial_state)
                a_nat, tau_nat = cdl(1, 14, 14 / cfg.slot_duration_s)
                self.assertEqual(a_cc.shape[2], panel.num_antennas)
                torch.testing.assert_close(a_cc, a_nat, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(tau_cc, tau_nat, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
