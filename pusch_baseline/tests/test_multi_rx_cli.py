"""Unit tests for 32R/64R/128R/256R configs, CLI antenna overrides, metadata, and plot titles."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pusch_baseline import SimulationConfig, load_config, simulate
from pusch_baseline import __main__ as pkg_cli
from pusch_baseline.comparison_outputs import _comparison_figure
from pusch_baseline.config import PanelSettings
from pusch_baseline.mcs_waterfall import WATERFALL_SNRS
from pusch_baseline.outputs import _render_plots, format_antenna_tag as outputs_format_antenna_tag, write_results
from pusch_baseline.seed_aggregation import _aggregate_figure, aggregate_seed_runs
from pusch_baseline.simulation import (
    add_antenna_arguments, apply_antenna_overrides, format_antenna_tag,
)
import run_ice_rce
import run_mcs_waterfall
import run_uplink


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _minimal_point(snr_db: float = 0.0) -> dict:
    return {
        "snr_db": snr_db,
        "num_tb": 4,
        "tb_errors": 0,
        "bler": 0.0,
        "slot_seconds": 0.0005,
        "ul_duty_cycle": 1.0,
        "thp_scheduled_mbps": 4.0,
        "thp_peak_mbps": 4.0,
        "thp_wall_clock_mbps": 2.0,
    }


class CanonicalConfigsTests(unittest.TestCase):
    def test_new_canonical_configs_load_validate_and_match_64r_baselines(self):
        fixed_64 = load_config(CONFIGS / "cdl_c_4t64r.json")
        cb_64 = load_config(CONFIGS / "cdl_c_4t64r_codebooks.json")

        for rx_ant, rows, cols, shift_db in (
            (32, 4, 8, -3),
            (128, 8, 16, 3),
            (256, 16, 16, 6),
        ):
            for suffix, ref_cfg in (("", fixed_64), ("_codebooks", cb_64)):
                name = f"cdl_c_4t{rx_ant}r{suffix}.json"
                path = CONFIGS / name
                with self.subTest(config=name):
                    self.assertTrue(path.is_file(), f"Missing preset {path}")
                    cfg = load_config(path)
                    cfg.validate()
                    json.dumps(cfg.to_dict(), allow_nan=False)
                    self.assertEqual(cfg.num_rx_ant, rx_ant)
                    self.assertEqual(cfg.pusch.num_antenna_ports, 4)
                    panel = cfg.channel.bs_panel
                    self.assertEqual((panel.rows, panel.cols), (rows, cols))
                    self.assertEqual((panel.polarization, panel.polarization_type), ("single", "V"))
                    self.assertEqual(panel.pattern, ref_cfg.channel.bs_panel.pattern)
                    self.assertEqual(panel.horizontal_spacing_lambda, ref_cfg.channel.bs_panel.horizontal_spacing_lambda)
                    self.assertEqual(panel.vertical_spacing_lambda, ref_cfg.channel.bs_panel.vertical_spacing_lambda)
                    self.assertEqual(panel.orientation_deg, ref_cfg.channel.bs_panel.orientation_deg)
                    expected_snrs = tuple(s - shift_db for s in ref_cfg.sweep.snr_db)
                    self.assertEqual(cfg.sweep.snr_db, expected_snrs)
                    self.assertEqual(cfg.carrier, ref_cfg.carrier)
                    self.assertEqual(cfg.pusch, ref_cfg.pusch)
                    self.assertEqual(cfg.adaptation, ref_cfg.adaptation)

        # Existing 64R defaults remain untouched across all three runners.
        self.assertEqual(run_uplink.DEFAULT_CONFIG.name, "cdl_c_4t64r_codebooks.json")
        self.assertEqual(run_ice_rce.DEFAULT_CONFIG.name, "cdl_c_4t64r_codebooks.json")
        self.assertEqual(run_mcs_waterfall.DEFAULT_CONFIG.name, "cdl_c_4t64r_codebooks.json")


class CliAntennaOverridesTests(unittest.TestCase):
    def test_main_cli_antenna_overrides_auto_shift_and_errors(self):
        cdl_64 = str(CONFIGS / "cdl_c_4t64r.json")
        base_snrs = load_config(cdl_64).sweep.snr_db

        # --rx-ant with --check across canonical CDL counts.
        for rx_ant, shift_db in ((32, -3), (64, 0), (128, 3), (256, 6)):
            with self.subTest(rx_ant=rx_ant):
                out = StringIO()
                err = StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    rc = pkg_cli.main(["--config", cdl_64, "--rx-ant", str(rx_ant), "--check"])
                self.assertEqual(rc, 0, err.getvalue())
                text = out.getvalue()
                self.assertIn(f"4T{rx_ant}R", text)
                if shift_db != 0:
                    self.assertIn("Auto-shifted reference SNR", text)
                else:
                    self.assertNotIn("Auto-shifted reference SNR", text)

        # Explicit --snr suppresses auto-shift and is passed verbatim.
        captured = []

        def fake_simulate(cfg, **kwargs):
            captured.append(cfg)
            return {
                "config": cfg.to_dict(),
                "metadata": {"antenna_config": f"{cfg.pusch.num_antenna_ports}T{cfg.num_rx_ant}R"},
                "points": [_minimal_point(snr) for snr in cfg.sweep.snr_db],
            }

        with TemporaryDirectory() as temp:
            out_dir_auto = Path(temp) / "auto"
            out_dir_explicit = Path(temp) / "explicit"
            with patch.object(pkg_cli, "simulate", side_effect=fake_simulate), redirect_stdout(StringIO()):
                self.assertEqual(
                    pkg_cli.main(["--config", cdl_64, "--rx-ant", "128", "--output-dir", str(out_dir_auto)]), 0,
                )
                self.assertEqual(
                    pkg_cli.main([
                        "--config", cdl_64, "--rx-ant", "128", "--snr=-25,-15",
                        "--output-dir", str(out_dir_explicit),
                    ]),
                    0,
                )
        self.assertEqual(captured[0].num_rx_ant, 128)
        self.assertEqual(captured[0].sweep.snr_db, tuple(s - 3 for s in base_snrs))
        self.assertEqual(captured[1].num_rx_ant, 128)
        self.assertEqual(captured[1].sweep.snr_db, (-25.0, -15.0))

        # --bs-panel single and dual polarization specs.
        for spec, expected_rx, expected_pol in (
            ("4x8", 32, "single/V"),
            ("8x16", 128, "single/V"),
            ("16x16", 256, "single/V"),
            ("4x4xdual", 32, "dual/cross"),
            ("8x16xcross", 256, "dual/cross"),
        ):
            with self.subTest(spec=spec):
                out = StringIO()
                err = StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    rc = pkg_cli.main(["--config", cdl_64, "--bs-panel", spec, "--check"])
                self.assertEqual(rc, 0, err.getvalue())
                self.assertIn(f"4T{expected_rx}R", out.getvalue())
                self.assertIn(expected_pol, out.getvalue())

        # Non-CDL default AWGN supports --rx-ant and rejects --bs-panel.
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(pkg_cli.main(["--rx-ant", "4", "--check"]), 0)
        self.assertIn("1T4R, awgn", out.getvalue())

        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(pkg_cli.main(["--bs-panel", "4x8", "--check"]), 2)
        self.assertIn("CDL", err.getvalue())

        # Invalid CDL --rx-ant count mentions --bs-panel; mutual exclusion and non-positive counts exit 2.
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(pkg_cli.main(["--config", cdl_64, "--rx-ant", "48", "--check"]), 2)
        self.assertIn("--bs-panel", err.getvalue())

        for bad_argv in (
            ["--config", cdl_64, "--rx-ant", "64", "--bs-panel", "8x8", "--check"],
            ["--config", cdl_64, "--rx-ant", "0", "--check"],
            ["--config", cdl_64, "--rx-ant", "-8", "--check"],
        ):
            with self.subTest(bad_argv=bad_argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
                pkg_cli.main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

        # Direct apply_antenna_overrides also guards against programmatic dual specification.
        parser = argparse.ArgumentParser()
        add_antenna_arguments(parser)
        with self.assertRaisesRegex(ValueError, "both"):
            apply_antenna_overrides(
                load_config(cdl_64), argparse.Namespace(rx_ant=64, bs_panel="8x8"),
            )

    def test_run_uplink_antenna_overrides_and_prevalidation(self):
        base_snrs = load_config(run_uplink.DEFAULT_CONFIG).sweep.snr_db
        seen_cfgs = []

        def fake_cmp(cfg, **kwargs):
            seen_cfgs.append(cfg)
            return {
                name: {
                    "config": cfg.to_dict(),
                    "metadata": {"antenna_config": f"{cfg.pusch.num_antenna_ports}T{cfg.num_rx_ant}R"},
                    "points": [_minimal_point(snr) for snr in cfg.sweep.snr_db],
                }
                for name in ("full", "partial_noncoherent", "noncoherent")
            }

        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            with patch.object(run_uplink, "simulate_codebook_comparison", side_effect=fake_cmp):
                for idx, (extra, exp_rx, exp_snrs, exp_pol) in enumerate((
                    (["--rx-ant", "32"], 32, tuple(s + 3 for s in base_snrs), ("single", "V")),
                    (["--rx-ant", "256"], 256, tuple(s - 6 for s in base_snrs), ("single", "V")),
                    (["--rx-ant", "256", "--snr=-28,-18"], 256, (-28.0, -18.0), ("single", "V")),
                    (["--bs-panel", "8x16xdual"], 256, tuple(s - 6 for s in base_snrs), ("dual", "cross")),
                )):
                    out_dir = temp_path / f"uplink_{idx}"
                    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                        rc = run_uplink.main([*extra, "--output-dir", str(out_dir)])
                    self.assertEqual(rc, 0)
                    cfg = seen_cfgs[-1]
                    self.assertEqual(cfg.num_rx_ant, exp_rx)
                    self.assertEqual(cfg.sweep.snr_db, exp_snrs)
                    self.assertEqual((cfg.channel.bs_panel.polarization, cfg.channel.bs_panel.polarization_type), exp_pol)

            # Invalid overrides fail upfront before spawning ProcessPoolExecutor or creating output_dir.
            bad_out = temp_path / "bad_uplink"
            with patch.object(
                run_uplink, "ProcessPoolExecutor",
                side_effect=AssertionError("Pool must not spawn on invalid antenna override"),
            ):
                err = StringIO()
                with redirect_stderr(err):
                    rc = run_uplink.main(["--rx-ant", "48", "--workers", "2", "--output-dir", str(bad_out)])
                self.assertEqual(rc, 2)
                self.assertIn("--bs-panel", err.getvalue())
                self.assertFalse(bad_out.exists())

    def test_run_ice_rce_default_snr_shifting_and_antenna_overrides(self):
        # Helper checks for 32R, 64R, 128R, 256R CDL and TDL fallback.
        for rx_ant, shift_db in ((32, -3), (64, 0), (128, 3), (256, 6)):
            cfg = load_config(CONFIGS / f"cdl_c_4t{rx_ant}r_codebooks.json")
            expected = run_ice_rce.DEFAULT_SNRS if shift_db == 0 else tuple(
                0.0 if (s - shift_db) == 0.0 else float(s - shift_db) for s in run_ice_rce.DEFAULT_SNRS
            )
            self.assertEqual(run_ice_rce._default_snrs_for_config(cfg), expected)

        tdl_cfg = load_config(CONFIGS / "tdl_2x2.json")
        self.assertEqual(run_ice_rce._default_snrs_for_config(tdl_cfg), tuple(tdl_cfg.sweep.snr_db))

        # CLI integration with mocked paired shard execution.
        recorded = []

        def fake_paired(cfg, snrs, *, compile_phy=False):
            recorded.append((cfg, tuple(snrs)))
            return tuple(snrs), {
                key: {
                    "config": cfg.to_dict(),
                    "metadata": {"antenna_config": f"{cfg.pusch.num_antenna_ports}T{cfg.num_rx_ant}R"},
                    "points": [_minimal_point(snr) for snr in snrs],
                }
                for key, *_ in run_ice_rce.VARIANTS
            }

        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            with patch.object(run_ice_rce, "_run_paired_shard", side_effect=fake_paired):
                cases = (
                    ([], 64, run_ice_rce.DEFAULT_SNRS, ("single", "V")),
                    (["--rx-ant", "128"], 128, tuple(s - 3.0 for s in run_ice_rce.DEFAULT_SNRS), ("single", "V")),
                    (
                        ["--config", str(CONFIGS / "cdl_c_4t256r_codebooks.json")],
                        256,
                        tuple(s - 6.0 for s in run_ice_rce.DEFAULT_SNRS),
                        ("single", "V"),
                    ),
                    (["--bs-panel", "4x4xdual", "--snr=-20,-10"], 32, (-20.0, -10.0), ("dual", "cross")),
                )
                for idx, (extra, exp_rx, exp_snrs, exp_pol) in enumerate(cases):
                    out_dir = temp_path / f"ice_{idx}"
                    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                        rc = run_ice_rce.main([*extra, "--workers", "1", "--output-dir", str(out_dir)])
                    self.assertEqual(rc, 0)
                    cfg, snrs = recorded[-1]
                    self.assertEqual(cfg.num_rx_ant, exp_rx)
                    self.assertEqual(snrs, exp_snrs)
                    self.assertEqual((cfg.channel.bs_panel.polarization, cfg.channel.bs_panel.polarization_type), exp_pol)

            bad_out = temp_path / "bad_ice"
            with patch.object(
                run_ice_rce, "ProcessPoolExecutor",
                side_effect=AssertionError("Pool must not spawn on invalid antenna override"),
            ):
                err = StringIO()
                with redirect_stderr(err):
                    rc = run_ice_rce.main(["--rx-ant", "48", "--workers", "2", "--output-dir", str(bad_out)])
                self.assertEqual(rc, 2)
                self.assertFalse(bad_out.exists())

    def test_run_mcs_waterfall_shifted_grid_overrides_and_bank_dir(self):
        # Default SNR grid helper: 64R parity and shifted 32R/128R/256R bounds.
        cfg_64 = load_config(CONFIGS / "cdl_c_4t64r_codebooks.json")
        self.assertEqual(run_mcs_waterfall._default_waterfall_snrs(cfg_64, 1.0), WATERFALL_SNRS)
        grid_64_sub = run_mcs_waterfall._default_waterfall_snrs(cfg_64, 0.25)
        self.assertEqual((grid_64_sub[0], grid_64_sub[-1], len(grid_64_sub)), (-36.0, 12.0, 193))

        for rx_ant, exp_min, exp_max in ((32, -33, 15), (128, -39, 9), (256, -42, 6)):
            cfg = load_config(CONFIGS / f"cdl_c_4t{rx_ant}r_codebooks.json")
            grid = run_mcs_waterfall._default_waterfall_snrs(cfg, 1.0)
            self.assertEqual((grid[0], grid[-1], len(grid)), (exp_min, exp_max, 49))

        tdl_cfg = replace(cfg_64, channel=replace(cfg_64.channel, kind="tdl", num_rx_ant=2))
        self.assertEqual(run_mcs_waterfall._default_waterfall_snrs(tdl_cfg, 1.0), WATERFALL_SNRS)

        # Projected memmap bytes: 256R @ 512 TB is ~39.4 GiB (42.3 GB); 64R @ 16 TB < 1 GiB.
        cfg_256 = load_config(CONFIGS / "cdl_c_4t256r_codebooks.json")
        self.assertEqual(
            run_mcs_waterfall._projected_bank_bytes(cfg_256, 512),
            512 * 256 * 5 * 14 * (12 * 48) * 8,
        )
        self.assertGreater(run_mcs_waterfall._projected_bank_bytes(cfg_256, 512), 39 * 1024**3)
        self.assertLess(run_mcs_waterfall._projected_bank_bytes(cfg_64, 16), 1 * 1024**3)

        # End-to-end mocked CLI test for --rx-ant, --bank-dir, subtitle tagging, and pre-validation.
        import pusch_baseline.mcs_waterfall_channel as wf_chan
        import pusch_baseline.mcs_waterfall_plot as wf_plot

        seen_bank = {}
        seen_subtitles = []

        def fake_bank(cfg, snrs, num_tb, directory, **kwargs):
            seen_bank["cfg"] = cfg
            seen_bank["snrs"] = tuple(snrs)
            seen_bank["dir"] = Path(directory)
            bank = {
                "snrs": [float(s) for s in snrs],
                "num_tb": num_tb,
                "tx_power_mode": "full_power",
                "srs_estimator": "real",
                "srs_power_per_active_re": 1.0,
                "ue_yaw_offsets_deg": [],
                "slots_sha256": "0" * 64,
            }
            (Path(directory) / "bank.json").write_text(json.dumps(bank), encoding="utf-8")

        def fake_plot(rows, output_path, *, mcs_table=1, subtitle=None):
            seen_subtitles.append(subtitle)
            return Path(output_path)

        wf_point = [{
            "mcs_index": 5, "snr_db": -20.0, "tb_size_bits": 5120,
            "num_tb": 2, "tb_errors": 0, "bler": 0.0,
        }]

        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            bank_root = temp_path / "custom_bank_root"
            out_dir = temp_path / "wf_128r"
            with (
                patch("pusch_baseline.simulation.configure_worker_env"),
                patch("pusch_baseline.simulation.configure_runtime", return_value={"backend": "pytorch", "device": "cpu"}),
                patch.object(wf_chan, "write_channel_bank", side_effect=fake_bank),
                patch.object(run_mcs_waterfall, "_run_curve", return_value=wf_point),
                patch.object(run_mcs_waterfall, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
                patch.object(wf_plot, "write_mcs_waterfall_figure", side_effect=fake_plot),
                redirect_stdout(StringIO()),
            ):
                run_mcs_waterfall.main([
                    "--rx-ant", "128", "--mcs", "5", "--num-tb", "2", "--workers", "1",
                    "--bank-dir", str(bank_root), "--output-dir", str(out_dir),
                ])

            self.assertEqual(seen_bank["cfg"].num_rx_ant, 128)
            self.assertEqual((seen_bank["snrs"][0], seen_bank["snrs"][-1]), (-39, 9))
            self.assertEqual(seen_bank["dir"].parent, bank_root.resolve())
            self.assertFalse(seen_bank["dir"].exists())  # TemporaryDirectory cleaned up
            self.assertTrue(seen_subtitles)
            self.assertTrue(all(s == "4T128R · 2 TBs per measured point" for s in seen_subtitles))

            # Projected size > 4 GiB logs the memmap disk-space notice.
            large_out = temp_path / "wf_256r_large"
            large_stdout = StringIO()
            with (
                patch("pusch_baseline.simulation.configure_worker_env"),
                patch("pusch_baseline.simulation.configure_runtime", return_value={"backend": "pytorch", "device": "cpu"}),
                patch.object(wf_chan, "write_channel_bank", side_effect=fake_bank),
                patch.object(run_mcs_waterfall, "_run_curve", return_value=[{**wf_point[0], "num_tb": 64}]),
                patch.object(run_mcs_waterfall, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
                patch.object(wf_plot, "write_mcs_waterfall_figure", side_effect=fake_plot),
                redirect_stdout(large_stdout),
            ):
                run_mcs_waterfall.main([
                    "--rx-ant", "256", "--mcs", "5", "--num-tb", "64", "--workers", "1",
                    "--output-dir", str(large_out),
                ])
            self.assertIn("shared channel bank memmaps require ~4.9 GiB", large_stdout.getvalue())
            self.assertIn("--bank-dir", large_stdout.getvalue())

            # Pre-validation rejects invalid --rx-ant and non-directory --bank-dir before configure_runtime.
            not_a_dir = temp_path / "file.txt"
            not_a_dir.write_text("x", encoding="utf-8")
            with patch("pusch_baseline.simulation.configure_runtime",
                       side_effect=AssertionError("configure_runtime must not run on invalid CLI inputs")):
                for argv in (
                    ["--rx-ant", "48", "--mcs", "5", "--output-dir", str(temp_path / "bad_rx")],
                    ["--bank-dir", str(not_a_dir), "--mcs", "5", "--output-dir", str(temp_path / "bad_bank")],
                ):
                    with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
                        run_mcs_waterfall.main(argv)
                    self.assertEqual(ctx.exception.code, 2)
            self.assertFalse((temp_path / "bad_rx").exists())
            self.assertFalse((temp_path / "bad_bank").exists())


class MetadataAndPlotTitlesTests(unittest.TestCase):
    def test_format_antenna_tag_handles_metadata_config_and_missing_inputs(self):
        self.assertIs(format_antenna_tag, outputs_format_antenna_tag)
        self.assertEqual(format_antenna_tag(metadata={"antenna_config": "4T128R"}), "4T128R")
        self.assertEqual(format_antenna_tag(metadata={"num_tx_ant": 4, "num_rx_ant": 256}), "4T256R")
        self.assertEqual(
            format_antenna_tag(config={
                "pusch": {"num_antenna_ports": 4},
                "channel": {"kind": "cdl", "bs_panel": {"rows": 8, "cols": 16}},
            }),
            "4T128R",
        )
        self.assertEqual(
            format_antenna_tag(config={
                "pusch": {"num_antenna_ports": 4},
                "channel": {"kind": "cdl", "bs_panel": {"rows": 4, "cols": 4, "polarization": "dual"}},
            }),
            "4T32R",
        )
        self.assertEqual(
            format_antenna_tag(config={
                "pusch": {"num_antenna_ports": 2},
                "channel": {"kind": "tdl", "num_rx_ant": 8},
            }),
            "2T8R",
        )
        # Historical summary: config has num_antenna_ports and metadata has num_rx_ant.
        self.assertEqual(
            format_antenna_tag(config={"pusch": {"num_antenna_ports": 4}}, metadata={"num_rx_ant": 64}),
            "4T64R",
        )
        # Missing, malformed, or bool entries return empty string safely.
        for cfg, meta in (
            (None, None),
            ({"pusch": {"rank": 1}}, None),
            ({"pusch": {"num_antenna_ports": True}}, {"num_rx_ant": 64}),
            ({"pusch": {"num_antenna_ports": 4}}, {"num_rx_ant": True}),
            ({"pusch": {"num_antenna_ports": 4}, "channel": {"kind": "cdl", "bs_panel": {"rows": 4}}}, None),
        ):
            self.assertEqual(format_antenna_tag(cfg, meta), "")

    def test_simulate_metadata_includes_antenna_config_and_bs_panel(self):
        # AWGN (no bs_panel in metadata).
        awgn_cfg = replace(
            load_config(CONFIGS / "awgn_siso.json"),
            sweep=replace(load_config(CONFIGS / "awgn_siso.json").sweep, snr_db=(20.0,), num_tb_per_snr=1, batch_size=1),
        )
        awgn_meta = simulate(awgn_cfg)["metadata"]
        self.assertEqual(awgn_meta["num_tx_ant"], 1)
        self.assertEqual(awgn_meta["num_rx_ant"], 1)
        self.assertEqual(awgn_meta["antenna_config"], "1T1R")
        self.assertNotIn("bs_panel", awgn_meta)

        # Tiny CDL (4T4R, 4 PRB, 1 TB) includes bs_panel in metadata.
        cdl_base = load_config(CONFIGS / "cdl_c_4t64r.json")
        cdl_small = replace(
            cdl_base,
            carrier=replace(cdl_base.carrier, n_size_grid=4),
            channel=replace(
                cdl_base.channel,
                estimator="perfect",
                bs_panel=replace(cdl_base.channel.bs_panel, rows=2, cols=2),
            ),
            sweep=replace(cdl_base.sweep, snr_db=(10.0,), num_tb_per_snr=1, batch_size=1),
        )
        cdl_meta = simulate(cdl_small)["metadata"]
        self.assertEqual(cdl_meta["num_tx_ant"], 4)
        self.assertEqual(cdl_meta["num_rx_ant"], 4)
        self.assertEqual(cdl_meta["antenna_config"], "4T4R")
        self.assertEqual(cdl_meta["bs_panel"]["rows"], 2)
        self.assertEqual(cdl_meta["bs_panel"]["cols"], 2)
        self.assertEqual(cdl_meta["bs_panel"]["polarization"], "single")

    def test_plot_titles_include_antenna_tag_and_stay_safe_without_metadata(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        # 1. outputs._render_plots & write_results.
        observed_axes = []

        def capture_ax(canvas, _stream):
            observed_axes.append(canvas.figure.axes[0])

        pts = [_minimal_point(-10.0), _minimal_point(0.0)]
        with patch.object(FigureCanvasAgg, "print_png", new=capture_ax):
            _render_plots(pts, "both")
        self.assertEqual([ax.get_title() for ax in observed_axes], ["", ""])

        observed_axes.clear()
        with TemporaryDirectory() as temp, patch.object(FigureCanvasAgg, "print_png", new=capture_ax):
            write_results(
                Path(temp) / "single",
                {"sweep": {"seed": 1, "snr_db": [-10.0, 0.0]}},
                {"antenna_config": "4T128R"},
                pts,
            )
        self.assertEqual([ax.get_title() for ax in observed_axes], ["PUSCH (4T128R)", "PUSCH (4T128R)"])

        # 2. comparison_outputs._comparison_figure.
        cmp_runs = {
            name: {
                "config": {"pusch": {"rank": 1, "num_antenna_ports": 4}},
                "metadata": {"antenna_config": "4T128R", "adaptation": {"pusch_total_data_re_power": 1.0}},
                "points": pts,
            }
            for name in ("full", "partial_noncoherent", "noncoherent")
        }
        self.assertIn("(4T128R)", _comparison_figure(cmp_runs, "bler", "bler").axes[0].get_title())
        thp_title = _comparison_figure(cmp_runs, "thp", "thp_wall_clock_mbps").axes[0].get_title()
        self.assertIn("equal transmit power", thp_title)
        self.assertIn("(4T128R)", thp_title)

        # metadata=None safety.
        no_meta_runs = {
            name: {"config": {"pusch": {"rank": 1}}, "metadata": None, "points": pts}
            for name in ("full", "partial_noncoherent", "noncoherent")
        }
        self.assertEqual(
            _comparison_figure(no_meta_runs, "thp", "thp_wall_clock_mbps").axes[0].get_title(),
            "MCS-adaptive uplink throughput",
        )

        # 3. run_ice_rce._render_ice_rce_figures.
        ice_runs = {
            key: {
                "config": {"pusch": {"rank": 1}},
                "metadata": {"antenna_config": "4T256R"},
                "points": pts,
            }
            for key, *_ in run_ice_rce.VARIANTS
        }
        observed_axes.clear()
        with patch.object(FigureCanvasAgg, "print_png", new=capture_ax):
            run_ice_rce._render_ice_rce_figures(ice_runs, "thp_wall_clock_mbps")
        self.assertTrue(observed_axes[0].get_title().startswith("4T256R | PUSCH Throughput vs SNR"))
        self.assertTrue(observed_axes[1].get_title().startswith("4T256R | PUSCH Observed BLER vs SNR"))

        # Without antenna tag, original title is preserved.
        for run in ice_runs.values():
            run["metadata"] = {}
        observed_axes.clear()
        with patch.object(FigureCanvasAgg, "print_png", new=capture_ax):
            run_ice_rce._render_ice_rce_figures(ice_runs, "thp_wall_clock_mbps")
        self.assertTrue(observed_axes[0].get_title().startswith("PUSCH Throughput vs SNR"))

        # 4. seed_aggregation.aggregate_seed_runs & _aggregate_figure.
        def seed_run(seed: int, *, include_ant: bool):
            return {
                "config": {"sweep": {"seed": seed, "snr_db": [-10.0, 0.0]}},
                "metadata": (
                    {"backend": "pytorch", "device": "cpu", "antenna_config": "4T32R"}
                    if include_ant else {"backend": "pytorch", "device": "cpu"}
                ),
                "points": pts,
            }

        summary_with = aggregate_seed_runs({1: {"single": seed_run(1, include_ant=True)},
                                            2: {"single": seed_run(2, include_ant=True)}})
        self.assertEqual(summary_with["antenna_config"], "4T32R")
        observed_axes.clear()
        with patch.object(FigureCanvasAgg, "print_png", new=capture_ax):
            _aggregate_figure(summary_with)
        self.assertIn("(4T32R)", observed_axes[0].get_title())

        summary_without = aggregate_seed_runs({1: {"single": seed_run(1, include_ant=False)},
                                               2: {"single": seed_run(2, include_ant=False)}})
        self.assertNotIn("antenna_config", summary_without)
        observed_axes.clear()
        with patch.object(FigureCanvasAgg, "print_png", new=capture_ax):
            _aggregate_figure(summary_without)
        self.assertNotIn("4T", observed_axes[0].get_title())


if __name__ == "__main__":
    unittest.main()
