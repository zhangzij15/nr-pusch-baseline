"""End-to-end regression checks for the native Sionna PUSCH link."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock

from pusch_baseline import SimulationConfig, load_config, simulate


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class SimulationTests(unittest.TestCase):
    def test_check_rejects_unrepresentable_noise_in_the_selected_precision(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from pusch_baseline.__main__ import main

        for snr in (500, -500):
            with self.subTest(snr=snr), redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
                self.assertEqual(main(["--check", f"--snr=0,{snr}"]), 2)
                self.assertIn("numeric range", err.getvalue())
        cfg = SimulationConfig(precision="double")
        replace(cfg, sweep=replace(cfg.sweep, snr_db=(-500, 500))).validate()
        for snr in (3100, -3100):
            with self.subTest(snr=snr), self.assertRaisesRegex(ValueError, "numeric range"):
                replace(cfg, sweep=replace(cfg.sweep, snr_db=(snr,))).validate()

    def test_awgn_curve_counts_batches_and_throughput(self):
        config = load_config(CONFIGS / "awgn_siso.json")
        config = replace(
            config,
            sweep=replace(
                config.sweep,
                snr_db=(-30.0, 30.0),
                num_tb_per_snr=7,
                batch_size=3,
                seed=144,
                target_block_errors=3,
                min_tb_per_snr=4,
                ul_duty_cycle=0.4,
            ),
        )
        observations = []
        result = simulate(config, on_point=observations.append)
        low, high = result["points"]
        self.assertEqual(observations, result["points"])
        self.assertEqual((low["snr_db"], high["snr_db"]), (-30.0, 30.0))
        self.assertEqual((low["num_tb"], low["tb_errors"]), (6, 6))
        self.assertEqual(low["stop_reason"], "target_block_errors")
        self.assertEqual(low["bler"], 1.0)
        self.assertEqual(low["thp_scheduled_mbps"], 0.0)
        self.assertEqual((high["num_tb"], high["tb_errors"]), (7, 0))
        self.assertEqual(high["stop_reason"], "max_tb")
        self.assertEqual(high["bler"], 0.0)
        self.assertGreater(high["bler_zero_error_upper95"], 0.0)
        self.assertEqual(high["slot_seconds"], 0.0005)
        peak = high["tb_size_bits"] / (0.0005 * 1e6)
        self.assertAlmostEqual(high["thp_scheduled_mbps"], peak)
        self.assertAlmostEqual(high["thp_duty_cycle_mbps"], 0.4 * peak)

    def test_rank_two_tdl_with_ls_and_short_symbol_grant(self):
        config = SimulationConfig()
        config = replace(
            config,
            carrier=replace(config.carrier, n_size_grid=12),
            pusch=replace(
                config.pusch,
                num_antenna_ports=2,
                rank=2,
                mcs_index=6,
                symbol_allocation=(0, 10),
            ),
            channel=replace(
                config.channel,
                kind="tdl",
                profile="A",
                num_rx_ant=4,
                estimator="ls",
                delay_spread_ns=30.0,
            ),
            sweep=replace(
                config.sweep, snr_db=(30.0,), num_tb_per_snr=3, batch_size=3, seed=144
            ),
        )
        result = simulate(config)
        point = result["points"][0]
        grant = result["metadata"]["pusch"]
        self.assertEqual(result["metadata"]["num_rx_ant"], 4)
        self.assertEqual(grant["allocated_prbs"], 12)
        self.assertEqual(grant["dmrs_ports"], [0, 1])
        self.assertEqual(grant["coded_bits"], 2 * 2 * 12 * 12 * 8)
        self.assertEqual((point["num_tb"], point["tb_errors"]), (3, 0))
        self.assertEqual(point["tb_size_bits"], grant["tb_size_bits"])
        self.assertAlmostEqual(
            point["thp_scheduled_mbps"], point["tb_size_bits"] / (0.0005 * 1e6)
        )

    def test_seed_replays_an_awgn_waterfall_point(self):
        config = load_config(CONFIGS / "awgn_siso.json")
        config = replace(
            config,
            sweep=replace(
                config.sweep, snr_db=(1.0,), num_tb_per_snr=6, batch_size=3, seed=142
            ),
        )
        first = simulate(config)
        second = simulate(config)
        self.assertEqual(first["points"], second["points"])

    def test_rank_two_replay_matches_tensorflow_reference_decisions(self):
        import numpy as np
        import torch
        from pusch_baseline.link import PuschLink

        cfg = load_config(CONFIGS / "tdl_2x2.json")
        cfg = replace(cfg, carrier=replace(cfg.carrier, n_size_grid=12),
                      channel=replace(cfg.channel, estimator="lmmse"))
        link = PuschLink(cfg, external_channel=True)
        # Explicit inputs reproduce the 42f48e6 reference without either
        # framework's random generator. Two taps give a frequency-selective CFR.
        rng = np.random.default_rng(3812)
        bits = torch.from_numpy(rng.integers(2, size=(3, 1, 2792)).astype(np.float32))

        def unit_noise(shape):
            return ((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)).astype(np.complex64)

        shape = (3, 1, 2, 1, 2, 1, 1)
        tones = np.arange(link.resource_grid.fft_size)
        taps = unit_noise(shape) + 0.3 * unit_noise(shape) * np.exp(-2j * np.pi * tones / 48)
        h = torch.from_numpy(taps.astype(np.complex64)).expand(-1, -1, -1, -1, -1, 14, -1)
        noise = torch.from_numpy(unit_noise((3, 1, 2, 14, len(tones))))
        clean = link.noiseless_signal(bits, h)
        for snr, expected in ((-10, [False] * 3), (2, [False, True, False]), (22, [True] * 3)):
            with self.subTest(snr=snr):
                no = link.noise_variance(snr)
                decoded, crc = link._receiver(clean + no.sqrt() * noise.to(no.device), no)
                self.assertEqual(crc.flatten().tolist(), expected)
                self.assertEqual((decoded.cpu() == bits).all(dim=-1).flatten().tolist(), expected)

    def test_external_channel_uses_configured_power_for_grid_and_perfect_csi(self):
        import numpy as np
        import torch

        from pusch_baseline.config import AdaptationSettings
        from pusch_baseline.link import PuschLink

        base = SimulationConfig()
        config = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=12),
            pusch=replace(base.pusch, num_antenna_ports=4, rank=1, mcs_index=5, precoding="codebook"),
            channel=replace(base.channel, kind="custom", num_rx_ant=4, estimator="perfect"),
        )
        cases = [(None, tpmi) for tpmi in range(28)]
        cases.extend((AdaptationSettings(tx_power_mode="per_port"), tpmi) for tpmi in (0, 4, 12))
        for adaptation, tpmi in cases:
            with self.subTest(adaptation=adaptation, tpmi=tpmi):
                cfg = replace(config, pusch=replace(config.pusch, tpmi=tpmi), adaptation=adaptation)
                link = PuschLink(cfg, external_channel=True)
                self.assertEqual(link.grant_metadata["qam_bits_per_symbol"], 2)
                grid = link.resource_grid
                h = torch.broadcast_to(
                    torch.reshape(torch.eye(4, dtype=torch.complex64, device=grid.device), (1, 1, 4, 1, 4, 1, 1)),
                    (1, 1, 4, 1, 4, grid.num_ofdm_symbols, grid.fft_size),
                )
                link._apply_ofdm = Mock(wraps=link._apply_ofdm)
                link._receiver = Mock(wraps=link._receiver)
                noise = link.noise_variance(45)
                self.assertEqual(link.count_block_errors(1, noise, channel_response=h), 0)
                x, applied_channel, applied_noise = link._apply_ofdm.call_args.args
                self.assertIs(applied_channel, h)
                self.assertIs(applied_noise, noise)
                data_mask = grid.pilot_pattern.mask.cpu().numpy()[0, 0] == 0
                per_port_power = (abs(x.cpu().numpy()[0, 0][:, data_mask]) ** 2).mean(axis=-1)
                active_ports = 1 if tpmi < 4 else 2 if tpmi < 12 else 4
                expected_per_port = 1 / active_ports if adaptation is None else 0.25
                amplitude_scale = (4 * expected_per_port)**0.5
                self.assertAlmostEqual(link.grant_metadata["expected_tx_data_re_power"], active_ports / 4)
                self.assertAlmostEqual(link.grant_metadata["effective_tx_data_re_power"],
                                       active_ports * expected_per_port)
                self.assertEqual(np.count_nonzero(per_port_power), active_ports)
                np.testing.assert_allclose(per_port_power[per_port_power > 0], expected_per_port, atol=1e-6)
                _, receiver_noise, receiver_channel = link._receiver.call_args.args
                self.assertIs(receiver_noise, noise)
                np.testing.assert_allclose(receiver_channel.cpu().numpy(), (h * amplitude_scale).cpu().numpy())

    def test_short_grant_double_dmrs_separates_time_cdm_ports(self):
        import torch

        config = SimulationConfig()
        config = replace(
            config,
            carrier=replace(config.carrier, n_size_grid=12),
            pusch=replace(
                config.pusch,
                num_antenna_ports=2,
                rank=2,
                mcs_index=6,
                symbol_allocation=(0, 8),
                dmrs=replace(
                    config.pusch.dmrs,
                    length=2,
                    additional_position=1,
                    num_cdm_groups_without_data=1,
                    port_set=(0, 4),
                ),
            ),
            channel=replace(config.channel, kind="custom", num_rx_ant=2, normalize=False),
            sweep=replace(
                config.sweep, snr_db=(35.0,), num_tb_per_snr=3, batch_size=3, seed=144
            ),
        )

        def static_mimo_cir(_config, _resource_grid):
            gains = torch.tensor([[1.0, 0.5], [0.4, 1.0]], dtype=torch.complex64)
            gains = torch.reshape(gains, (1, 1, 2, 1, 2, 1, 1))

            def cir(batch_size, num_time_steps, _sampling_frequency):
                a = torch.broadcast_to(gains, (batch_size, 1, 2, 1, 2, 1, num_time_steps))
                tau = torch.zeros((batch_size, 1, 1, 1), dtype=torch.float32)
                return a.numpy(), tau.numpy()

            return cir

        result = simulate(config, channel_model_factory=static_mimo_cir)
        self.assertEqual(result["metadata"]["pusch"]["dmrs_slot_symbols"], [2, 3])
        point, = result["points"]
        self.assertEqual((point["num_tb"], point["tb_errors"]), (3, 0))

    def test_cli_fit_budget_accepts_short_tb_and_warmup_overrides(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from pusch_baseline.__main__ import main as cli_main

        long_cfg = str(CONFIGS / "cdl_c_4t64r_codebooks_long.json")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli_main(["--config", long_cfg, "--num-tb", "20", "--check"]), 0)
            self.assertEqual(cli_main(["--config", long_cfg, "--warmup-tb", "15", "--num-tb", "15", "--check"]), 0)
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(cli_main(["--warmup-tb", "10", "--check"]), 2)
        self.assertIn("requires adaptation.olla", err.getvalue())

    def test_worker_thread_configuration_applies_to_fresh_pytorch_runtime(self):
        import json
        import os
        import subprocess
        import sys

        # Check both PyTorch pools in a fresh worker, before parallel work begins.
        env = {k: v for k, v in os.environ.items()
               if k not in ("PUSCH_INTRA_THREADS", "PUSCH_INTER_THREADS",
                            "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
                            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        code = (
            "import json, os\n"
            "from pusch_baseline.simulation import configure_runtime, configure_worker_env\n"
            "configure_worker_env(2)\n"
            "configure_runtime()\n"
            "import torch\n"
            "print(json.dumps({\n"
            "    'intra': torch.get_num_threads(),\n"
            "    'inter': torch.get_num_interop_threads(),\n"
            "    'omp': os.environ.get('OMP_NUM_THREADS'),\n"
            "}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        from pusch_baseline.simulation import default_intra_threads

        reported = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(reported["intra"], default_intra_threads(2))
        self.assertEqual(reported["inter"], 1)
        self.assertEqual(reported["omp"], "1")

    def test_explicit_worker_thread_flags_override_inherited_thread_limits(self):
        import argparse
        import os
        from unittest.mock import patch

        from pusch_baseline.simulation import add_worker_thread_arguments, configure_worker_env

        parser = argparse.ArgumentParser()
        add_worker_thread_arguments(parser)
        args = parser.parse_args(["--tf-intra-threads", "1", "--tf-inter-threads", "3"])
        with patch.dict(os.environ, {"PUSCH_INTRA_THREADS": "4", "PUSCH_INTER_THREADS": "2"}):
            configure_worker_env(16, intra_threads=2, inter_threads=1,
                                 override_intra_threads=args.intra_threads, override_inter_threads=args.inter_threads)
            self.assertEqual(os.environ["PUSCH_INTRA_THREADS"], "1")
            self.assertEqual(os.environ["PUSCH_INTER_THREADS"], "3")

        args = parser.parse_args(["--intra-threads", "3", "--inter-threads", "2"])
        with patch.dict(os.environ, {"PUSCH_INTRA_THREADS": "4", "PUSCH_INTER_THREADS": "1"}):
            configure_worker_env(4, override_intra_threads=args.intra_threads,
                                 override_inter_threads=args.inter_threads)
            self.assertEqual(os.environ["PUSCH_INTRA_THREADS"], "3")
            self.assertEqual(os.environ["PUSCH_INTER_THREADS"], "2")

        args = parser.parse_args([])
        with patch.dict(os.environ, {"PUSCH_INTRA_THREADS": "4", "PUSCH_INTER_THREADS": "2"}):
            configure_worker_env(8, intra_threads=2, inter_threads=1,
                                 override_intra_threads=args.intra_threads, override_inter_threads=args.inter_threads)
            self.assertEqual(os.environ["PUSCH_INTRA_THREADS"], "4")
            self.assertEqual(os.environ["PUSCH_INTER_THREADS"], "2")

        with patch.dict(os.environ, {"PUSCH_INTRA_THREADS": "", "TF_NUM_INTRAOP_THREADS": "",
                                     "PUSCH_INTER_THREADS": "", "TF_NUM_INTEROP_THREADS": ""}):
            configure_worker_env(2, intra_threads=2, inter_threads=1)
            self.assertEqual(os.environ["PUSCH_INTRA_THREADS"], "2")
            self.assertEqual(os.environ["PUSCH_INTER_THREADS"], "1")

        for kwargs in (
            {"workers": 0},
            {"workers": True},
            {"intra_threads": 0},
            {"inter_threads": False},
            {"override_intra_threads": -1},
            {"override_inter_threads": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                configure_worker_env(**kwargs)

    def test_all_builtin_configs_validate_and_serialize_cleanly(self):
        import json

        config_files = sorted(CONFIGS.glob("*.json"))
        self.assertGreaterEqual(len(config_files), 7)
        for path in config_files:
            with self.subTest(config=path.name):
                cfg = load_config(path)
                cfg.validate()
                json.dumps(cfg.to_dict(), allow_nan=False)

    def test_config_rejects_nonfinite_json_and_inactive_channel_corruption(self):
        from tempfile import TemporaryDirectory
        import json

        from pusch_baseline.config import PanelSettings

        with TemporaryDirectory() as temp:
            nan_path = Path(temp) / "nan.json"
            nan_path.write_text('{"channel": {"kind": "awgn", "delay_spread_ns": NaN}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(nan_path)

            inf_path = Path(temp) / "inf.json"
            inf_path.write_text('{"channel": {"kind": "awgn", "ue_speed_kmh": Infinity}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(inf_path)

            for snippet in (
                {"adaptation": {"olla": {"mcs_axis": "ladder", "warmup_tb": 20, "window_tb": 10}}},
                {"adaptation": {"olla": {"max_mcs_spread": 1.5, "warmup_tb": 30, "window_tb": 10}}},
            ):
                olla_path = Path(temp) / "olla.json"
                olla_path.write_text(json.dumps(snippet), encoding="utf-8")
                loaded = load_config(olla_path)
                self.assertEqual(loaded.adaptation.olla.control, "mcs_index")

        awgn = SimulationConfig()
        cdl = load_config(CONFIGS / "cdl_c_4t64r.json")
        for invalid in (
            replace(awgn, channel=replace(awgn.channel, delay_spread_ns=float("nan"))),
            replace(awgn, channel=replace(awgn.channel, carrier_frequency_ghz=float("inf"))),
            replace(awgn, channel=replace(awgn.channel, ue_speed_kmh=True)),
            replace(awgn, channel=replace(awgn.channel, profile="Z")),
            replace(awgn, channel=replace(awgn.channel, ue_panel=PanelSettings(horizontal_spacing_lambda=float("nan")))),
            replace(cdl, channel=replace(cdl.channel, num_rx_ant=False)),
            replace(cdl, channel=replace(cdl.channel, num_rx_ant=-1)),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                invalid.validate()

    def test_config_validates_effective_ldpc_coderate_in_pure_python(self):
        import io
        import json
        import random
        import subprocess
        import sys
        from contextlib import redirect_stderr
        from tempfile import TemporaryDirectory

        from sionna.phy.nr.utils import calculate_tb_size

        from pusch_baseline.__main__ import main as cli_main
        from pusch_baseline.config import (
            AdaptationSettings, CarrierSettings, ChannelSettings, DmrsSettings,
            OllaSettings, PuschSettings, effective_ldpc_coderate,
        )
        from pusch_baseline.link import _NrPuschConfig

        def sionna_effective_rate(cfg: SimulationConfig) -> float:
            pc = _NrPuschConfig()
            pc.carrier.cyclic_prefix = "normal"
            pc.carrier.subcarrier_spacing = cfg.carrier.subcarrier_spacing_khz
            pc.carrier.n_size_grid = cfg.carrier.n_size_grid
            pc.num_antenna_ports = cfg.pusch.num_antenna_ports
            pc.num_layers = cfg.pusch.rank
            pc.precoding = cfg.pusch.precoding
            pc.tpmi = cfg.pusch.tpmi
            pc.mapping_type = cfg.pusch.mapping_type
            pc.symbol_allocation = list(cfg.pusch.symbol_allocation)
            pc.transform_precoding = False
            pc.dmrs.config_type = cfg.pusch.dmrs.config_type
            pc.dmrs.length = cfg.pusch.dmrs.length
            pc.dmrs.additional_position = cfg.pusch.dmrs.additional_position
            pc.dmrs.num_cdm_groups_without_data = cfg.pusch.dmrs.num_cdm_groups_without_data
            pc.dmrs.dmrs_port_set = cfg.pusch.dmrs_ports
            pc.dmrs.type_a_position = cfg.pusch.dmrs.type_a_position
            pc.tb.mcs_table = cfg.pusch.mcs_table
            pc.tb.mcs_index = cfg.pusch.mcs_index
            _, cb_size, _, _, _, cw_lengths = calculate_tb_size(
                target_tb_size=pc.tb_size, num_coded_bits=pc.num_coded_bits,
                target_coderate=pc.tb.target_coderate,
                modulation_order=pc.tb.num_bits_per_symbol, num_layers=pc.num_layers,
            )
            return int(cb_size) / int(cw_lengths.max())

        # Importing pure-Python entry modules must stay free of heavy runtime deps.
        heavy = ["torch", "sionna", "tensorflow", "numpy", "matplotlib", "scipy"]
        for mod_name in (
            "pusch_baseline",
            "pusch_baseline.config",
            "pusch_baseline.outputs",
            "pusch_baseline.mcs_waterfall_plot",
        ):
            with self.subTest(module=mod_name):
                subprocess.run(
                    [
                        sys.executable, "-B", "-c",
                        f"import sys, {mod_name}; "
                        f"top = {{m.split('.')[0] for m in sys.modules}}; "
                        f"bad = top & set({heavy!r}); "
                        f"assert not bad, f'{mod_name} imported heavy deps: {{sorted(bad)}}'",
                    ],
                    cwd=Path(__file__).resolve().parents[2],
                    check=True,
                )

        # Representative grants whose effective LDPC rate exceeds 0.95 (including the RV0 BG-mismatch case).
        failing_fixed = [
            (1, "B", (0, 2), DmrsSettings(config_type=1, length=1, num_cdm_groups_without_data=2), 1, 0),
            (1, "B", (0, 2), DmrsSettings(config_type=1, length=1, num_cdm_groups_without_data=2), 2, 0),
            (1, "B", (0, 2), DmrsSettings(config_type=1, length=1, num_cdm_groups_without_data=2), 3, 0),
            (1, "B", (0, 2), DmrsSettings(config_type=1, length=1, num_cdm_groups_without_data=2), 1, 28),
            (4, "B", (0, 2), DmrsSettings(config_type=1, length=1, num_cdm_groups_without_data=2), 1, 28),
            (1, "B", (0, 2), DmrsSettings(config_type=1, length=1, num_cdm_groups_without_data=2), 2, 27),
            (4, "B", (0, 2), DmrsSettings(config_type=1, length=1, num_cdm_groups_without_data=2), 2, 27),
            (1, "A", (0, 5), DmrsSettings(config_type=2, length=1, num_cdm_groups_without_data=2), 1, 28),
            (1, "A", (0, 4), DmrsSettings(config_type=1, length=2, additional_position=0, num_cdm_groups_without_data=2), 1, 28),
        ]
        for prb, mapping, alloc, dmrs, table, mcs in failing_fixed:
            cfg = SimulationConfig(
                carrier=CarrierSettings(n_size_grid=prb),
                pusch=PuschSettings(
                    mapping_type=mapping, symbol_allocation=alloc, dmrs=dmrs,
                    mcs_table=table, mcs_index=mcs,
                ),
            )
            with self.subTest(prb=prb, mapping=mapping, alloc=alloc, table=table, mcs=mcs):
                with self.assertRaisesRegex(ValueError, "effective LDPC code rate"):
                    cfg.validate()
                sionna_rate = sionna_effective_rate(cfg)
                self.assertAlmostEqual(effective_ldpc_coderate(prb, cfg.pusch), sionna_rate, places=12)
                self.assertGreater(sionna_rate, 0.95)

        # CLI --check rejects invalid r > 0.95 config cleanly.
        with TemporaryDirectory() as temp:
            bad_cfg_path = Path(temp) / "bad_rate.json"
            bad_cfg_path.write_text(json.dumps({
                "carrier": {"n_size_grid": 1},
                "pusch": {"mapping_type": "B", "symbol_allocation": [0, 2], "mcs_table": 1, "mcs_index": 28},
            }), encoding="utf-8")
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(cli_main(["--config", str(bad_cfg_path), "--check"]), 2)
            self.assertIn("effective LDPC code rate", err.getvalue())

        # Adaptive configs validate every configured (rank, mcs) candidate.
        adaptive_base = SimulationConfig(
            carrier=CarrierSettings(n_size_grid=4),
            pusch=PuschSettings(
                num_antenna_ports=2, rank=1, precoding="codebook", tpmi=0,
                mapping_type="B", symbol_allocation=(0, 2), mcs_table=1, mcs_index=5,
            ),
            channel=ChannelSettings(kind="tdl", num_rx_ant=2),
        )
        valid_adaptive = replace(
            adaptive_base,
            adaptation=AdaptationSettings(
                rank_tpmi_candidates=((1, 0), (2, 0)),
                mcs_thresholds_db=((5, 2.0), (14, 10.0)),
            ),
        )
        valid_adaptive.validate()
        for bad_adaptation in (
            AdaptationSettings(rank_tpmi_candidates=((1, 0),), mcs_thresholds_db=((5, 2.0), (28, 20.0))),
            AdaptationSettings(rank_tpmi_candidates=((1, 0), (2, 0)), mcs_thresholds_db=((28, 20.0),)),
            AdaptationSettings(
                rank_tpmi_candidates=((1, 0),),
                mcs_indices=(5, 28),
                olla=OllaSettings(control="mcs_index", warmup_tb=10, window_tb=5),
            ),
        ):
            with self.subTest(bad_adaptation=bad_adaptation), self.assertRaisesRegex(ValueError, "effective LDPC code rate"):
                replace(adaptive_base, adaptation=bad_adaptation).validate()

        # Cross-verify pure-Python effective_ldpc_coderate vs Sionna across random valid grants.
        rng = random.Random(2026)
        for _ in range(60):
            mapping = rng.choice(("A", "B"))
            dmrs_len = rng.choice((1, 2))
            min_len = 4 if mapping == "A" else (2 if dmrs_len == 1 else 5)
            sym_len = rng.randint(min_len, 14)
            cfg_type = rng.choice((1, 2))
            add_pos = rng.randint(0, 3 if dmrs_len == 1 else 1)
            type_a_pos = 2 if (mapping == "A" and (sym_len == 4 or add_pos == 3)) else rng.choice((2, 3))
            rank = rng.choice((1, 2, 3, 4))
            min_cdm = 1 if rank <= 2 else 2
            num_cdm = rng.randint(min_cdm, cfg_type + 1)
            table = rng.choice((1, 2, 3))
            mcs = rng.randint(0, (28, 27, 28)[table - 1])
            prb = rng.randint(1, 275)
            num_ports = 4 if rank == 3 else rank
            precoding = "codebook" if rank == 3 else "non-codebook"
            dmrs = DmrsSettings(
                config_type=cfg_type, length=dmrs_len, additional_position=add_pos,
                num_cdm_groups_without_data=num_cdm, type_a_position=type_a_pos,
            )
            cfg = SimulationConfig(
                carrier=CarrierSettings(n_size_grid=prb),
                pusch=PuschSettings(
                    num_antenna_ports=num_ports, rank=rank, precoding=precoding, tpmi=0,
                    mapping_type=mapping, symbol_allocation=(0, sym_len), dmrs=dmrs,
                    mcs_table=table, mcs_index=mcs,
                ),
                channel=ChannelSettings(kind="tdl", num_rx_ant=rank),
            )
            sionna_rate = sionna_effective_rate(cfg)
            self.assertAlmostEqual(effective_ldpc_coderate(prb, cfg.pusch), sionna_rate, places=12)
            if sionna_rate > 0.95:
                with self.assertRaisesRegex(ValueError, "effective LDPC code rate"):
                    cfg.validate()
            else:
                cfg.validate()

    def test_mapping_type_a_four_symbol_and_type_b_one_symbol_validation(self):
        from pusch_baseline.config import (
            CarrierSettings, ChannelSettings, DmrsSettings, PuschSettings, SweepSettings,
        )
        from pusch_baseline.link import PuschLink

        # 3GPP TS 38.211: 4-symbol Mapping Type A with single-symbol DM-RS and type_a_position=3 is valid.
        for add_pos in (0, 1, 2):
            for estimator in ("ls", "lmmse", "perfect"):
                with self.subTest(case="type_a_4sym", add_pos=add_pos, estimator=estimator):
                    cfg = SimulationConfig(
                        carrier=CarrierSettings(n_size_grid=12),
                        pusch=PuschSettings(
                            mapping_type="A", symbol_allocation=(0, 4), mcs_index=5,
                            dmrs=DmrsSettings(length=1, additional_position=add_pos, type_a_position=3),
                        ),
                        channel=ChannelSettings(kind="awgn", num_rx_ant=1, estimator=estimator),
                        sweep=SweepSettings(snr_db=(20.0,), num_tb_per_snr=1, batch_size=1),
                    )
                    cfg.validate()
                    link = PuschLink(cfg)
                    self.assertEqual(link.grant_metadata["dmrs_slot_symbols"], [3])
                    self.assertEqual(link.count_block_errors(1, link.noise_variance(20.0)), 0)

        # Double-symbol DM-RS on 4-symbol Mapping A and additional_position=3 with type_a_position=3 stay rejected.
        for bad_type_a in (
            PuschSettings(
                mapping_type="A", symbol_allocation=(0, 4),
                dmrs=DmrsSettings(length=2, additional_position=0, type_a_position=3),
            ),
            PuschSettings(
                mapping_type="A", symbol_allocation=(0, 14),
                dmrs=DmrsSettings(length=1, additional_position=3, type_a_position=3),
            ),
        ):
            with self.subTest(bad_type_a=bad_type_a), self.assertRaises(ValueError):
                bad_type_a.validate()

        # 3GPP TS 38.214: 1-symbol Mapping Type B mini-slots with data REs on the DM-RS symbol are valid.
        for cfg_type, num_cdm in ((1, 1), (2, 1), (2, 2)):
            for estimator in ("ls", "lmmse", "perfect"):
                with self.subTest(case="type_b_1sym", cfg_type=cfg_type, num_cdm=num_cdm, estimator=estimator):
                    cfg = SimulationConfig(
                        carrier=CarrierSettings(n_size_grid=12),
                        pusch=PuschSettings(
                            mapping_type="B", symbol_allocation=(0, 1), mcs_index=5,
                            dmrs=DmrsSettings(
                                config_type=cfg_type, length=1, additional_position=0,
                                num_cdm_groups_without_data=num_cdm,
                            ),
                        ),
                        channel=ChannelSettings(kind="awgn", num_rx_ant=1, estimator=estimator),
                        sweep=SweepSettings(snr_db=(20.0,), num_tb_per_snr=1, batch_size=1),
                    )
                    cfg.validate()
                    link = PuschLink(cfg)
                    self.assertEqual(link.grant_metadata["dmrs_slot_symbols"], [0])
                    self.assertEqual(link.count_block_errors(1, link.noise_variance(20.0)), 0)

        # 1-symbol Mapping Type B grants with zero data REs fail cleanly inside PuschSettings.validate().
        for cfg_type, num_cdm in ((1, 2), (2, 3)):
            bad_zero_re = PuschSettings(
                mapping_type="B", symbol_allocation=(0, 1), mcs_index=5,
                dmrs=DmrsSettings(
                    config_type=cfg_type, length=1, additional_position=0,
                    num_cdm_groups_without_data=num_cdm,
                ),
            )
            with self.subTest(cfg_type=cfg_type, num_cdm=num_cdm), self.assertRaisesRegex(
                ValueError, "no data resource elements"
            ):
                bad_zero_re.validate()
            with self.subTest(cfg_type=cfg_type, num_cdm=num_cdm, level="config"), self.assertRaisesRegex(
                ValueError, "no data resource elements"
            ):
                SimulationConfig(pusch=bad_zero_re).validate()

        for bad_type_b in (
            PuschSettings(mapping_type="B", symbol_allocation=(0, 0), dmrs=DmrsSettings(length=1, num_cdm_groups_without_data=1)),
            PuschSettings(mapping_type="B", symbol_allocation=(0, 4), dmrs=DmrsSettings(length=2, additional_position=0)),
        ):
            with self.subTest(bad_type_b=bad_type_b), self.assertRaises(ValueError):
                bad_type_b.validate()


if __name__ == "__main__":
    unittest.main()
