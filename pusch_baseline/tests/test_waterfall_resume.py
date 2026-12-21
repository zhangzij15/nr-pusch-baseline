"""Read historical waterfall checkpoint metadata with equivalent defaults."""

from copy import deepcopy
import unittest

from run_mcs_waterfall import WATERFALL_REVISION, _restore_legacy_bank_defaults, _restore_legacy_manifest_defaults


class WaterfallResumeTests(unittest.TestCase):
    def test_resume_rejects_linked_or_non_directory_checkpoint_paths(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from run_mcs_waterfall import _restore_curve

        with TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoints = root / "mcs_checkpoints"
            checkpoints.mkdir()
            row_dir = checkpoints / "05"
            row_dir.touch()
            with self.assertRaisesRegex(ValueError, "checkpoint directory"):
                _restore_curve(None, None, 5, None, checkpoints, 1.0)
            row_dir.unlink()
            row_dir.mkdir()
            # Exercise both types of redirection without Windows symlink privileges.
            for kind, linked in (("is_symlink", row_dir), ("is_junction", checkpoints)):
                with self.subTest(kind=kind), patch.object(Path, kind, lambda path: path == linked):
                    with self.assertRaisesRegex(ValueError, "checkpoint directory"):
                        _restore_curve(None, None, 5, None, checkpoints, 1.0)

    def test_legacy_settings_match_an_explicitly_equivalent_configuration(self):
        legacy = {
            "config": {"channel": {"estimator": "ls"}, "adaptation": {"olla": {"control": "mcs_index"}}},
            "num_tb_per_point": 512,
        }
        current = {
            "config": {
                "channel": {"estimator": "ls", "ue_yaw_offsets_deg": []},
                "adaptation": {"tx_power_mode": "full_power", "olla": {"control": "mcs_index", "mcs_axis": "index"}},
            },
            "num_tb_per_point": 512,
        }
        restored = _restore_legacy_manifest_defaults(deepcopy(legacy))
        self.assertEqual(restored, current)
        current["config"]["channel"]["estimator"] = "lmmse"
        self.assertNotEqual(restored, current)

    def test_legacy_bank_matches_unchanged_scaling_and_fingerprint(self):
        legacy = {"physical_sha256": "original", "mean_data_re_tx_power": 1.0}
        current = {
            **legacy, "tx_power_mode": "full_power", "srs_estimator": "real",
            "ue_yaw_offsets_deg": [], "srs_power_per_active_re": 1.0,
        }
        self.assertEqual(_restore_legacy_bank_defaults(legacy), current)
        self.assertNotEqual(_restore_legacy_bank_defaults(legacy), {**current, "tx_power_mode": "per_port"})
        self.assertNotEqual(_restore_legacy_bank_defaults(legacy), {**current, "srs_estimator": "perfect"})
        self.assertNotEqual(_restore_legacy_bank_defaults(legacy), {**current, "physical_sha256": "different"})

    def test_waterfall_snr_grid_supports_power_of_two_sub_db_steps(self):
        from pusch_baseline.mcs_waterfall import WATERFALL_SNRS, waterfall_snr_grid

        self.assertEqual(waterfall_snr_grid(1.0), WATERFALL_SNRS)
        grid = waterfall_snr_grid(0.25)
        self.assertEqual((grid[0], grid[1], grid[-1], len(grid)), (-36.0, -35.75, 12.0, 193))
        with self.assertRaises(ValueError):
            waterfall_snr_grid(0.3)

    def test_fixed_grid_supports_partial_mcs_subsets_and_rejects_missing_rows(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from run_mcs_waterfall import _load_fixed_grid

        partial = {
            "points": [
                {"mcs_index": 9, "snr_db": -20.0},
                {"mcs_index": 9, "snr_db": -22.0},
                {"mcs_index": 10, "snr_db": -19.0},
            ],
        }
        with TemporaryDirectory() as temp:
            summary_path = Path(temp) / "summary.json"
            summary_path.write_text(json.dumps(partial), encoding="utf-8")
            self.assertEqual(
                _load_fixed_grid(summary_path, required=(9, 10)),
                {9: (-22.0, -20.0), 10: (-19.0,)},
            )
            with self.assertRaisesRegex(ValueError, "missing requested MCS"):
                _load_fixed_grid(summary_path, required=(9, 11))
            with self.assertRaisesRegex(ValueError, "all 29 MCS rows"):
                _load_fixed_grid(summary_path)

    def test_tpmi_policy_reflects_srs_estimator_and_candidate_subset(self):
        from run_mcs_waterfall import _tpmi_policy

        self.assertEqual(
            _tpmi_policy({"srs_estimator": "real", "num_tpmi_candidates": 28}),
            "noisy SRS selects from the full set of rank-one codebook precoders",
        )
        self.assertEqual(
            _tpmi_policy({"srs_estimator": "perfect", "num_tpmi_candidates": 28}),
            "ideal noise-free SRS selects from the full set of rank-one codebook precoders",
        )
        self.assertEqual(
            _tpmi_policy({"srs_estimator": "real", "num_tpmi_candidates": 4, "tpmi_candidates": [0, 1, 2, 3]}),
            "noisy SRS selects from 4 configured rank-one codebook precoder(s)",
        )

    def test_waterfall_cli_prevalidates_before_creating_output_dir(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import run_mcs_waterfall

        configs = Path(__file__).resolve().parents[1] / "configs"
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            existing_file = temp_path / "not_a_dir.txt"
            existing_file.write_text("x", encoding="utf-8")
            cases = [
                (["--config", str(configs / "cdl_c_4t64r_dsudd.json"), "--mcs", "0", "--num-tb", "2",
                  "--snr-db=-10", "--output-dir", str(temp_path / "dsudd")], "Rank 1"),
                (["--mcs", "0", "--num-tb", "2", "--snr-db=-500",
                  "--output-dir", str(temp_path / "oor_snr")], "numeric range"),
                (["--config", str(temp_path / "missing.json"), "--mcs", "0",
                  "--output-dir", str(temp_path / "missing_cfg")], ""),
                (["--mcs", "0", "--num-tb", "2", "--snr-db=-10",
                  "--output-dir", str(existing_file)], "not a directory"),
            ]
            with patch("pusch_baseline.simulation.configure_runtime",
                       side_effect=AssertionError("configure_runtime should not run on invalid CLI inputs")):
                for argv, expected_msg in cases:
                    with self.subTest(argv=argv):
                        err = StringIO()
                        with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                            run_mcs_waterfall.main(argv)
                        self.assertEqual(ctx.exception.code, 2)
                        if expected_msg:
                            self.assertIn(expected_msg, err.getvalue())
            for name in ("dsudd", "oor_snr", "missing_cfg"):
                self.assertFalse((temp_path / name).exists())

    def test_checkpoint_source_accepts_equivalent_integer_and_float_settings(self):
        from dataclasses import replace

        from pusch_baseline import load_config
        from pusch_baseline.mcs_waterfall import checkpoint_source
        from run_mcs_waterfall import DEFAULT_CONFIG

        cfg = load_config(DEFAULT_CONFIG)
        equivalent = replace(cfg, channel=replace(cfg.channel, ue_speed_kmh=3.0))
        self.assertEqual(checkpoint_source(cfg, {"snrs": [1, 2]}),
                         checkpoint_source(equivalent, {"snrs": [1.0, 2.0]}))

    def test_completed_rows_are_checked_and_recovered_from_intact_point_files(self):
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import run_mcs_waterfall as cli

        config = json.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        config["carrier"]["n_size_grid"] = 4
        config["channel"].update(kind="tdl", num_rx_ant=2, estimator="perfect")
        config["pusch"]["mcs_index"] = 5
        config["adaptation"]["mcs_indices"] = [5]
        with (
            TemporaryDirectory() as temp,
            patch("pusch_baseline.simulation.configure_worker_env"),
            patch("pusch_baseline.simulation.configure_runtime", return_value={}),
            patch.object(cli, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
            patch.object(cli, "_write_summary") as summary,
            redirect_stdout(StringIO()),
        ):
            config_file = Path(temp) / "tiny.json"
            config_file.write_text(json.dumps(config), encoding="utf-8")
            for mode, args in (("fixed", ["--snr-db=-5,-3"]), ("adaptive", ["--snr-step=0.5"])):
                output = Path(temp) / mode
                resolved_output = output.resolve()
                argv = ["--config", str(config_file), "--output-dir", str(output),
                        "--mcs", "5", "--num-tb", "2", "--workers", "1", *args]
                cli.main(argv)
                directory = resolved_output / "mcs_checkpoints"
                row_file = directory / "05.json"
                points = json.loads(row_file.read_text(encoding="utf-8"))
                self.assertGreater(len(points), 1)
                # An interrupted run decodes just the absent point and rewrites the complete row.
                row_file.unlink()
                missing = directory / "05" / f"{points[-1]['snr_db']}.json"
                missing.unlink()
                with patch.object(cli, "_write_checkpoint", wraps=cli._write_checkpoint) as save:
                    cli.main(argv)
                    self.assertEqual([call.args[0] for call in save.call_args_list], [missing, row_file])
                    self.assertEqual(summary.call_args.args[-1], points)
                with patch("pusch_baseline.mcs_waterfall_channel.write_channel_bank",
                           side_effect=AssertionError("an intact point set needs no new channel bank")):
                    settings = resolved_output / "settings.json"
                    current = json.loads(settings.read_text(encoding="utf-8"))
                    for stale_rev in (8, 9):
                        settings.write_text(json.dumps({**current, "simulation_revision": stale_rev}), encoding="utf-8")
                        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                            cli.main(argv)
                        self.assertEqual(exc.exception.code, 2)
                        self.assertEqual(json.loads(row_file.read_text(encoding="utf-8")), points)
                    settings.write_text(json.dumps(current), encoding="utf-8")
                    for label, row in (("intact", points), ("truncated", points[:-1]),
                                       ("duplicate", points + points[:1]),
                                       ("wrong BLER", [{**points[0], "bler": 2.0}, *points[1:]])):
                        with self.subTest(mode=mode, issue=label):
                            row_file.write_text(json.dumps(row), encoding="utf-8")
                            cli.main(argv)
                            self.assertEqual(summary.call_args.args[-1], points)
                            self.assertEqual(json.loads(row_file.read_text(encoding="utf-8")), points)
                    row_file.write_text("[]", encoding="utf-8")
                    broken = next((directory / "05").glob("*.json"))
                    broken.write_text("{", encoding="utf-8")
                    err = StringIO()
                    with redirect_stderr(err), self.assertRaises(SystemExit) as exc:
                        cli.main(argv)
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("checkpoint", err.getvalue())
                    self.assertEqual(row_file.read_text(encoding="utf-8"), "[]")
                    self.assertEqual(broken.read_text(encoding="utf-8"), "{")

    def test_waterfall_revision_is_bumped_and_cli_rejects_unsupported_coderate(self):
        from contextlib import redirect_stderr
        from io import StringIO
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import run_mcs_waterfall

        self.assertEqual(WATERFALL_REVISION, 10)
        cfg_data = json.loads(
            (Path(__file__).resolve().parents[1] / "configs" / "cdl_c_4t64r_codebooks.json").read_text(encoding="utf-8")
        )
        cfg_data["carrier"]["n_size_grid"] = 4
        cfg_data["pusch"]["mapping_type"] = "B"
        cfg_data["pusch"]["symbol_allocation"] = [0, 2]
        cfg_data["pusch"]["mcs_index"] = 5
        cfg_data["adaptation"]["mcs_indices"] = [5]
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            cfg_path = temp_path / "short_mapb.json"
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
            out_dir = temp_path / "out"
            err = StringIO()
            with patch("pusch_baseline.simulation.configure_runtime",
                       side_effect=AssertionError("configure_runtime should not run on invalid coderate")):
                with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    run_mcs_waterfall.main([
                        "--config", str(cfg_path), "--mcs", "28", "--num-tb", "2",
                        "--snr-db=0", "--output-dir", str(out_dir),
                    ])
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("effective LDPC code rate", err.getvalue())
            self.assertFalse(out_dir.exists())

    def test_legacy_manifest_and_bank_defaults_reject_malformed_objects(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from run_mcs_waterfall import _load_fixed_grid

        malformed_manifests = [
            ("none_manifest", None),
            ("list_manifest", []),
            ("scalar_manifest", 42),
            ("missing_config", {}),
            ("none_config", {"config": None}),
            ("list_config", {"config": []}),
            ("missing_channel", {"config": {"adaptation": {}}}),
            ("none_channel", {"config": {"channel": None, "adaptation": {}}}),
            ("list_channel", {"config": {"channel": [], "adaptation": {}}}),
            ("missing_adaptation", {"config": {"channel": {}}}),
            ("none_adaptation", {"config": {"channel": {}, "adaptation": None}}),
            ("list_adaptation", {"config": {"channel": {}, "adaptation": []}}),
            ("scalar_adaptation", {"config": {"channel": {}, "adaptation": "bad"}}),
            ("none_olla", {"config": {"channel": {}, "adaptation": {"olla": None}}}),
            ("list_olla", {"config": {"channel": {}, "adaptation": {"olla": []}}}),
            ("scalar_olla", {"config": {"channel": {}, "adaptation": {"olla": 42}}}),
        ]
        for label, payload in malformed_manifests:
            with self.subTest(manifest=label), self.assertRaises(ValueError):
                _restore_legacy_manifest_defaults(deepcopy(payload))

        # Omitted olla (non-OLLA adaptive config) remains valid.
        no_olla = _restore_legacy_manifest_defaults({"config": {"channel": {}, "adaptation": {}}})
        self.assertEqual(no_olla["config"]["channel"]["ue_yaw_offsets_deg"], [])
        self.assertEqual(no_olla["config"]["adaptation"]["tx_power_mode"], "full_power")
        self.assertNotIn("olla", no_olla["config"]["adaptation"])

        for bad_bank in (None, [], 42, "bank"):
            with self.subTest(bank=bad_bank), self.assertRaises(ValueError):
                _restore_legacy_bank_defaults(bad_bank)

        with TemporaryDirectory() as temp:
            for label, payload in (
                ("list_root", []),
                ("non_list_points", {"points": {}}),
                ("non_dict_point", {"points": [None]}),
            ):
                path = Path(temp) / f"{label}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(grid=label), self.assertRaises(ValueError):
                    _load_fixed_grid(path, required=(0,))

    def test_waterfall_cli_rejects_malformed_existing_settings_json_with_exit_2(self):
        from contextlib import redirect_stderr
        from io import StringIO
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import run_mcs_waterfall

        malformed_cases = [
            ("none_manifest", None),
            ("list_manifest", []),
            ("scalar_manifest", 123),
            ("none_config", {"config": None}),
            ("none_channel", {"config": {"channel": None, "adaptation": {}}}),
            ("none_adaptation", {"config": {"channel": {}, "adaptation": None}}),
            ("list_olla", {"config": {"channel": {}, "adaptation": {"olla": []}}}),
            ("none_olla", {"config": {"channel": {}, "adaptation": {"olla": None}}}),
        ]
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            with (
                patch("pusch_baseline.simulation.configure_worker_env"),
                patch("pusch_baseline.simulation.configure_runtime",
                      return_value={"backend": "pytorch", "device": "cpu"}),
                patch("pusch_baseline.mcs_waterfall_channel.write_channel_bank",
                      side_effect=AssertionError("write_channel_bank must not run on invalid manifest")),
            ):
                for label, payload in malformed_cases:
                    out_dir = temp_path / label
                    out_dir.mkdir()
                    (out_dir / "settings.json").write_text(json.dumps(payload), encoding="utf-8")
                    with self.subTest(case=label):
                        err = StringIO()
                        with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                            run_mcs_waterfall.main([
                                "--mcs", "0", "--num-tb", "2", "--snr-db=-10",
                                "--workers", "1", "--output-dir", str(out_dir),
                            ])
                        self.assertEqual(ctx.exception.code, 2)
                        self.assertIn("invalid existing waterfall manifest", err.getvalue())

    def test_unresolved_output_dir_checkpoint_recovery_uses_resolved_paths(self):
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import run_mcs_waterfall as cli

        config = json.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        config["carrier"]["n_size_grid"] = 4
        config["channel"].update(kind="tdl", num_rx_ant=2, estimator="perfect")
        config["pusch"]["mcs_index"] = 5
        config["adaptation"]["mcs_indices"] = [5]
        with (
            TemporaryDirectory() as temp,
            patch("pusch_baseline.simulation.configure_worker_env"),
            patch("pusch_baseline.simulation.configure_runtime", return_value={}),
            patch.object(cli, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
            patch.object(cli, "_write_summary"),
            redirect_stdout(StringIO()),
        ):
            config_file = Path(temp) / "tiny.json"
            config_file.write_text(json.dumps(config), encoding="utf-8")
            (Path(temp) / "sub").mkdir()
            # Force an unresolved path (like Windows 8.3 short paths) where output != output.resolve().
            output = Path(temp) / "sub" / ".." / "fixed"
            self.assertNotEqual(output, output.resolve())
            argv = ["--config", str(config_file), "--output-dir", str(output),
                    "--mcs", "5", "--num-tb", "2", "--workers", "1", "--snr-db=-5,-3"]
            cli.main(argv)
            directory = output.resolve() / "mcs_checkpoints"
            row_file = directory / "05.json"
            points = json.loads(row_file.read_text(encoding="utf-8"))
            row_file.unlink()
            missing = directory / "05" / f"{points[-1]['snr_db']}.json"
            missing.unlink()
            with patch.object(cli, "_write_checkpoint", wraps=cli._write_checkpoint) as save:
                cli.main(argv)
                self.assertEqual([call.args[0] for call in save.call_args_list], [missing, row_file])

    def test_revision_10_invalidates_revision_9_non_64r_cdl_checkpoints(self):
        from dataclasses import replace
        from pathlib import Path

        from pusch_baseline.config import load_config, normalize_config_value
        from pusch_baseline.mcs_waterfall import _digest, checkpoint_source, validated_checkpoints

        cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "cdl_c_4t32r_codebooks.json")
        cfg = replace(cfg, carrier=replace(cfg.carrier, n_size_grid=4))
        bank = {"snrs": [-20.0], "num_tb": 2, "slot_sha256": "0" * 64}
        rev9_source = _digest(normalize_config_value([9, cfg.to_dict(), bank]))
        rev10_source = checkpoint_source(cfg, bank)
        self.assertNotEqual(rev9_source, rev10_source)
        rev9_point = {"mcs_index": 5, "snr_db": -20.0, "num_tb": 2, "tb_errors": 0, "bler": 0.0}
        rev9_point["checkpoint_sha256"] = _digest([rev9_source, rev9_point])
        with self.assertRaisesRegex(ValueError, "Measured checkpoint"):
            validated_checkpoints([rev9_point], rev10_source, 5, {-20.0: 0}, 2)
