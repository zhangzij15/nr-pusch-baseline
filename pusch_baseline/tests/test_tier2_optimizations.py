"""Parity and regression tests for Tier-2 strictly-lossless optimizations."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch
from sionna.phy import config as sionna_config
from sionna.phy.channel.tr38901 import CDL, TDL, PanelArray
from sionna.phy.nr.utils import generate_prng_seq

import run_ice_rce
import run_mcs_waterfall
import run_uplink
from pusch_baseline import SimulationConfig, load_config
from pusch_baseline.adaptation import (
    _effective_sinr_metrics, _wideband_shrunk_prb_grams, select_grants,
)
from pusch_baseline.config import OllaSettings
from pusch_baseline.continuous_channel import ContinuousCir
from pusch_baseline.link import PuschLink, _fast_prng_seq
from pusch_baseline.mcs_waterfall import _fold_channel_batch, simulate_mcs_curve
from pusch_baseline.mcs_waterfall_channel import write_channel_bank
from pusch_baseline.simulation import simulate_codebook_comparison
from pusch_baseline.srs import SrsEstimator


class Tier2OptimizationTests(unittest.TestCase):
    def test_fast_prng_seq_matches_sionna_and_primes_tb_scrambler(self):
        self.assertEqual(_fast_prng_seq(0, 0).size, 0)
        for length in (1, 2, 27, 28, 29, 56, 1152, 39744):
            for c_init in (0, 1, 32769, 123456789, 2**31 - 1):
                got = _fast_prng_seq(length, c_init)
                expected = generate_prng_seq(length, c_init)
                np.testing.assert_array_equal(got, expected)

        # Verify pre-populated TB5GScrambler produces identical coded bits to Sionna's native build.
        cfg = replace(
            SimulationConfig(),
            carrier=replace(SimulationConfig().carrier, n_size_grid=8),
            pusch=replace(SimulationConfig().pusch, mcs_index=14),
        )
        link = PuschLink(cfg, external_channel=True, allow_low_rate=True)
        scrambler = link._transmitter._tb_encoder.scrambler
        self.assertTrue(scrambler._built)
        expected_seq = generate_prng_seq(int(link._transmitter._tb_encoder.cw_lengths_sum), int(scrambler._c_init[0]))
        np.testing.assert_array_equal(scrambler._sequence.cpu().numpy().astype(np.int32), expected_seq)

    def test_tx_grid_caching_is_bit_exact_in_waterfall_and_adaptive(self):
        base = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        cfg = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            channel=replace(base.channel, kind="tdl", num_rx_ant=2, estimator="lmmse"),
            sweep=replace(base.sweep, snr_db=(-10.0, -6.0, -2.0), num_tb_per_snr=4, seed=91),
            adaptation=replace(
                base.adaptation,
                olla=OllaSettings(control="mcs_index", warmup_tb=2, window_tb=2),
                mcs_indices=(5, 10, 14),
            ),
        )

        # Direct PuschLink parity and error guards for tx_grid.
        grant = replace(cfg.pusch, num_antenna_ports=1, rank=1, precoding="non-codebook", tpmi=0, mcs_index=10)
        ext_link = PuschLink(replace(cfg, pusch=grant), external_channel=True, allow_low_rate=True)
        rng = np.random.default_rng(17)
        payload = torch.as_tensor(rng.integers(0, 2, size=(2, 1, ext_link.tb_size_bits)), dtype=torch.float32)
        h = torch.as_tensor(
            (rng.standard_normal((2, 1, 2, 1, 1, 14, 48)) + 1j * rng.standard_normal((2, 1, 2, 1, 1, 14, 48))),
            dtype=torch.complex64,
        )
        noise = torch.as_tensor(
            (rng.standard_normal((2, 1, 2, 14, 48)) + 1j * rng.standard_normal((2, 1, 2, 14, 48))) / np.sqrt(2),
            dtype=torch.complex64,
        )
        no = ext_link.noise_variance(-4.0)
        tx_grid = ext_link.transmit_grid(payload)
        sig_ref = ext_link.noiseless_signal(payload, h)
        sig_cached = ext_link.noiseless_signal(payload, h, tx_grid=tx_grid)
        self.assertTrue(torch.equal(sig_ref, sig_cached))
        err_ref = ext_link.count_block_errors(2, no, channel_response=h, payload=payload, standard_noise=noise)
        err_cached = ext_link.count_block_errors(
            2, no, channel_response=h, payload=payload, standard_noise=noise, tx_grid=tx_grid,
        )
        self.assertEqual(err_ref, err_cached)
        with self.assertRaises(ValueError):
            ext_link.count_block_errors(2, no, channel_response=h, payload=None, tx_grid=tx_grid)

        # Waterfall: transmit_grid runs once per (slot, batch), reused across all 3 SNRs.
        with TemporaryDirectory() as temp:
            write_channel_bank(cfg, [-10.0, -6.0, -2.0], 4, Path(temp), defer_weights=True)
            tx_calls = 0
            orig_tx = PuschLink.transmit_grid

            def count_tx(self_link, bits):
                nonlocal tx_calls
                tx_calls += 1
                return orig_tx(self_link, bits)

            with patch.object(PuschLink, "transmit_grid", count_tx):
                pts_cached = simulate_mcs_curve(cfg, temp, 10, 4, snr_points=[-10.0, -6.0, -2.0])
            # 4 TBs in DSUDD land on 2 distinct frame slots, so 2 batches total across all 3 SNRs (not 6).
            frame_slots = np.load(Path(temp) / "slots.npy")
            expected_batches = len(set(frame_slots.tolist()))
            self.assertEqual(tx_calls, expected_batches)

            # Force cache disabled (by passing tiny count? Verify against direct uncached count_block_errors).
            orig_cbe = PuschLink.count_block_errors

            def uncached_cbe(self_link, bs, no_v, *, channel_response=None, payload=None,
                             standard_noise=None, noiseless_signal=None, tx_grid=None):
                return orig_cbe(
                    self_link, bs, no_v, channel_response=channel_response, payload=payload,
                    standard_noise=standard_noise, noiseless_signal=noiseless_signal, tx_grid=None,
                )

            with patch.object(PuschLink, "count_block_errors", uncached_cbe):
                pts_ref = simulate_mcs_curve(cfg, temp, 10, 4, snr_points=[-10.0, -6.0, -2.0])
            self.assertEqual(pts_cached, pts_ref)

        # Adaptive 3-codebook: cached tx_grid matches uncached run identically.
        single_snr_cfg = replace(cfg, sweep=replace(cfg.sweep, snr_db=(-6.0,)))
        res_cached = simulate_codebook_comparison(single_snr_cfg)
        with patch.object(PuschLink, "count_block_errors", uncached_cbe):
            res_ref = simulate_codebook_comparison(single_snr_cfg)
        self.assertEqual(res_cached, res_ref)

    def test_flattened_multi_seed_pools_in_run_uplink_and_run_ice_rce(self):
        self.assertEqual(run_uplink._shards_per_seed(1, 6, 4), 4)
        self.assertEqual(run_uplink._shards_per_seed(4, 6, 4), 1)
        self.assertEqual(run_uplink._shards_per_seed(2, 6, 4), 2)
        self.assertEqual(run_uplink._shards_per_seed(2, 6, 3), 3)
        self.assertEqual(run_uplink._shards_per_seed(2, 1, 4), 1)

        configs = Path(__file__).resolve().parents[1] / "configs"
        with TemporaryDirectory() as temp:
            temp_path = Path(temp)
            # --single with --workers > 1 and no multi-seed must still fail cleanly.
            err = StringIO()
            with redirect_stderr(err):
                code = run_uplink.main([
                    "--single", "--config", str(configs / "awgn_siso.json"),
                    "--snr=0", "--num-tb", "2", "--workers", "2",
                    "--output-dir", str(temp_path / "single_bad"),
                ])
            self.assertEqual(code, 2)

            # --single with multiple --seeds and --workers 2 spawns ONE ProcessPoolExecutor and matches --workers 1.
            out_w1 = temp_path / "single_w1"
            out_w2 = temp_path / "single_w2"
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                c1 = run_uplink.main([
                    "--single", "--config", str(configs / "awgn_siso.json"),
                    "--snr=0,4", "--num-tb", "4", "--seeds", "11,22", "--workers", "1",
                    "--output-dir", str(out_w1),
                ])
            pool_spawns = 0
            real_pool = run_uplink.ProcessPoolExecutor

            class CountingPool(real_pool):
                def __init__(self, *a, **kw):
                    nonlocal pool_spawns
                    pool_spawns += 1
                    super().__init__(*a, **kw)

            with patch.object(run_uplink, "ProcessPoolExecutor", CountingPool):
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    c2 = run_uplink.main([
                        "--single", "--config", str(configs / "awgn_siso.json"),
                        "--snr=0,4", "--num-tb", "4", "--seeds", "11,22", "--workers", "2",
                        "--output-dir", str(out_w2),
                    ])
            self.assertEqual((c1, c2, pool_spawns), (0, 0, 1))
            agg1 = json.loads((out_w1 / "aggregate" / "summary.json").read_text(encoding="utf-8"))
            agg2 = json.loads((out_w2 / "aggregate" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(agg1["points"], agg2["points"])
            self.assertEqual(agg1["paired_differences"], agg2["paired_differences"])

            # run_ice_rce with multiple --seeds and --workers 2 spawns ONE pool and matches --workers 1.
            tdl_cfg = {
                "carrier": {"subcarrier_spacing_khz": 30, "n_size_grid": 4},
                "pusch": {"num_antenna_ports": 4, "rank": 1, "precoding": "codebook", "tpmi": 0, "mcs_index": 5},
                "channel": {
                    "kind": "tdl", "profile": "C", "delay_spread_ns": 100,
                    "carrier_frequency_ghz": 3.5, "ue_speed_kmh": 3, "num_rx_ant": 2, "estimator": "ls",
                },
                "sweep": {"snr_db": [-2.0], "num_tb_per_snr": 2, "batch_size": 1, "seed": 1},
                "adaptation": {
                    "tdd_pattern": "DSUDD", "srs_period_slots": 5, "srs_start_symbol": 10,
                    "rank_tpmi_candidates": [[1, 0], [1, 3]], "mcs_thresholds_db": [[5, 0.0]], "sinr_margin_db": 0.0,
                },
            }
            tdl_path = temp_path / "tdl_ice.json"
            tdl_path.write_text(json.dumps(tdl_cfg), encoding="utf-8")
            ice_w1 = temp_path / "ice_w1"
            ice_w2 = temp_path / "ice_w2"
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                ic1 = run_ice_rce.main([
                    "--config", str(tdl_path), "--snr=-2", "--seeds", "11,22", "--workers", "1",
                    "--output-dir", str(ice_w1),
                ])
            ice_spawns = 0
            real_ice_pool = run_ice_rce.ProcessPoolExecutor

            class CountingIcePool(real_ice_pool):
                def __init__(self, *a, **kw):
                    nonlocal ice_spawns
                    ice_spawns += 1
                    super().__init__(*a, **kw)

            with patch.object(run_ice_rce, "ProcessPoolExecutor", CountingIcePool):
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    ic2 = run_ice_rce.main([
                        "--config", str(tdl_path), "--snr=-2", "--seeds", "11,22", "--workers", "2",
                        "--output-dir", str(ice_w2),
                    ])
            self.assertEqual((ic1, ic2, ice_spawns), (0, 0, 1))
            iagg1 = json.loads((ice_w1 / "aggregate" / "summary.json").read_text(encoding="utf-8"))
            iagg2 = json.loads((ice_w2 / "aggregate" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(iagg1["points"], iagg2["points"])
            self.assertEqual(iagg1["paired_differences"], iagg2["paired_differences"])

    def test_continuous_cir_cached_cdl_tdl_spatial_corr_and_fold_parity(self):
        # TDL with both separate rx/tx correlation and joint spatial correlation, NLOS (C) & LoS (D).
        rx_corr = torch.tensor([[1.0, 0.5 + 0.1j], [0.5 - 0.1j, 1.0]], dtype=torch.complex64)
        tx_corr = torch.tensor([[1.0, 0.3], [0.3, 1.0]], dtype=torch.complex64)
        spatial_corr = torch.kron(rx_corr, tx_corr)
        fs = 28_000.0
        for profile in ("C", "D"):
            for corr_kwargs in (
                {"rx_corr_mat": rx_corr, "tx_corr_mat": tx_corr},
                {"spatial_corr_mat": spatial_corr},
            ):
                with self.subTest(profile=profile, corr=tuple(corr_kwargs)):
                    tdl = TDL(profile, 100e-9, 3.5e9, min_speed=15.0, max_speed=15.0,
                              num_rx_ant=2, num_tx_ant=2, precision="single", **corr_kwargs)
                    seed = 2026
                    rng = sionna_config.torch_rng()
                    caller = rng.get_state()
                    rng.manual_seed(seed ^ 0x9E3779B9)
                    try:
                        a_ref, tau_ref = tdl(1, 56, fs)
                    finally:
                        rng.set_state(caller)

                    stream = ContinuousCir(tdl, seed)
                    a1, tau1 = stream.sample(list(range(0, 14)), fs)
                    a2, tau2 = stream.sample(list(range(28, 56)), fs)
                    # Cached delays tensor identity is preserved within a drop.
                    self.assertTrue(torch.equal(tau1, tau2))
                    np.testing.assert_allclose(a1.cpu().numpy(), a_ref[..., :14].cpu().numpy(), atol=1e-5, rtol=1e-5)
                    np.testing.assert_allclose(a2.cpu().numpy(), a_ref[..., 28:56].cpu().numpy(), atol=1e-5, rtol=1e-5)
                    np.testing.assert_allclose(tau1.cpu().numpy(), tau_ref.cpu().numpy(), atol=1e-7)

        # CDL cache invalidates cleanly if rays are mutated after first sample().
        ut = PanelArray(1, 1, "single", "V", "omni", 3.5e9, precision="double")
        cdl = CDL("C", 100e-9, 3.5e9, ut, ut, "uplink", ut_velocity=[10.0, 0.0, 0.0], precision="double")
        stream = ContinuousCir(cdl, 55)
        a_before, _ = stream.sample([0, 1], 1000.0)
        _, _, _, rays = stream._state
        rays.aod = torch.zeros_like(rays.aod)
        rays.zod = torch.full_like(rays.zod, np.pi / 2)
        a_after, _ = stream.sample([0, 1], 1000.0)
        self.assertFalse(torch.allclose(a_before, a_after))

        # _fold_channel_batch matches np.einsum bit-for-bit on read-only strided memmap with zero warnings.
        rng_np = np.random.default_rng(7)
        ch = (rng_np.standard_normal((12, 8, 4, 14, 48), dtype=np.float32) +
              1j * rng_np.standard_normal((12, 8, 4, 14, 48), dtype=np.float32))
        w = (rng_np.standard_normal((4, 4), dtype=np.float32) +
             1j * rng_np.standard_normal((4, 4), dtype=np.float32))
        with TemporaryDirectory() as temp:
            ch_path = Path(temp) / "ch.npy"
            np.save(ch_path, ch)
            mm = np.load(ch_path, mmap_mode="r")
            try:
                strided = mm[1:12:3]
                expected = np.einsum("brtsf,bt->brsf", strided, w, optimize=False)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    actual = _fold_channel_batch(strided, w, torch.device("cpu"))
                self.assertEqual(len(caught), 0)
                np.testing.assert_array_equal(actual.numpy()[:, 0, :, 0, 0], expected)
            finally:
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()

    def test_vectorized_rank1_and_rank2_grant_selection_matches_eigh_reference(self):
        rng = np.random.default_rng(123)
        precoders_r1 = [rng.standard_normal((4, 1)) + 1j * rng.standard_normal((4, 1)) for _ in range(28)]
        precoders_r2 = [rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2)) for _ in range(22)]
        precoders_r3 = [rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3)) for _ in range(3)]
        candidates = {}
        for idx, p in enumerate(precoders_r1):
            candidates[(1, idx, 5)] = (p / np.linalg.norm(p), 1000)
        for idx, p in enumerate(precoders_r2):
            candidates[(2, idx, 5)] = (p / np.linalg.norm(p), 2000)
        for idx, p in enumerate(precoders_r3):
            candidates[(3, idx, 5)] = (p / np.linalg.norm(p), 3000)
        # Include an exact degenerate rank-2 identity precoder to test zero-radius branch.
        candidates[(2, 22, 5)] = (np.eye(4, 2) / np.sqrt(2.0), 2000)

        for n_sc, scale, err_mode in (
            (48 * 12, 1.0, None),
            (50, 1.0, "vector"),
            (24, 1e-120, "scalar"),
            (24, 1e120, None),
        ):
            with self.subTest(n_sc=n_sc, scale=scale, err_mode=err_mode):
                ch = (rng.standard_normal((n_sc, 8, 4)) + 1j * rng.standard_normal((n_sc, 8, 4))) * scale
                noise_var = 0.25 * (scale ** 2)
                if err_mode == "vector":
                    srs_err = rng.uniform(0.05, 0.2, size=n_sc) * (scale ** 2)
                elif err_mode == "scalar":
                    srs_err = 0.1 * (scale ** 2)
                else:
                    srs_err = None

                tx_gram, tone_counts, scaled_noise, *_ = _wideband_shrunk_prb_grams(ch, srs_err, noise_var)
                ref_best = max(
                    candidates,
                    key=lambda k: (
                        _effective_sinr_metrics(candidates[k][0].conj().T @ tx_gram @ candidates[k][0],
                                                scaled_noise, tone_counts)[1],
                        _effective_sinr_metrics(candidates[k][0].conj().T @ tx_gram @ candidates[k][0],
                                                scaled_noise, tone_counts)[0],
                        -k[0], -k[1],
                    ),
                )
                ref_sinr, _ = _effective_sinr_metrics(
                    candidates[ref_best][0].conj().T @ tx_gram @ candidates[ref_best][0],
                    scaled_noise, tone_counts,
                )
                got_key, got_sinr = select_grants(
                    ch, noise_var, candidates, None, 0.0, {None: tuple(candidates)},
                    srs_error_variance=srs_err,
                )[None]
                self.assertEqual(got_key, ref_best)
                self.assertAlmostEqual(got_sinr, ref_sinr, places=10)

    def test_srs_fast_path_and_bank_in_ram_hash_and_lpt_order(self):
        # Verify SrsEstimator fast path matches explicit step-by-step reference in complex64 and complex128.
        rng = np.random.default_rng(404)
        for dtype, atol in ((np.complex64, 2e-5), (np.complex128, 1e-12)):
            for num_ports in (1, 2, 4):
                with self.subTest(dtype=dtype, num_ports=num_ports):
                    est = SrsEstimator(num_ports, 12, 7)
                    pilots = (
                        rng.standard_normal((4, num_ports, num_ports, est.subcarrier_indices.size))
                        + 1j * rng.standard_normal((4, num_ports, num_ports, est.subcarrier_indices.size))
                    ).astype(dtype)
                    # Add a delay ramp so slope compensation path is exercised.
                    ramp = np.exp(-2j * np.pi * 0.03 * est.subcarrier_indices).astype(dtype)
                    pilots = pilots * ramp[None, None, None, :]
                    obs, std_n = est.prepare_pilots(pilots, np.random.default_rng(9))
                    got = est.estimate_from_observation(obs, 0.05, std_n)

                    # Reference implementation (explicit un-folded formula).
                    noisy = obs + np.sqrt(0.05 / 2.0) * std_n
                    desp = (noisy.mean(axis=1) * est.reference_sequence.astype(dtype).conj()) / np.sqrt(
                        est.power_per_port_active_re
                    )
                    coarse = est._block_ls(desp)
                    slope = est._delay_slope(coarse, 0.05)
                    ls = coarse if slope == 0.0 else est._block_ls(
                        desp * np.exp(-1j * slope * np.arange(desp.shape[-1])).astype(dtype)
                    )
                    w = est._interp_weight.astype(obs.real.dtype)[:, None, None]
                    ref = (1 - w) * ls[est._interp_left] + w * ls[est._interp_right]
                    if slope != 0.0:
                        ref = ref * np.exp(0.5j * slope * np.arange(est._num_subcarriers)).astype(dtype)[:, None, None]
                    np.testing.assert_allclose(got, ref, atol=atol, rtol=atol)

        # Verify in-RAM bank SHA-256 matches on-disk channel.npy and LPT key covers all 29 MCS rows.
        ordered = sorted(range(29), key=run_mcs_waterfall._mcs_lpt_key)
        self.assertEqual(sorted(ordered), list(range(29)))
        self.assertIn(ordered[0], range(17, 25))

        base = load_config(Path(__file__).resolve().parents[1] / "configs/cdl_c_4t64r_codebooks.json")
        small = replace(
            base,
            carrier=replace(base.carrier, n_size_grid=4),
            channel=replace(base.channel, kind="tdl", num_rx_ant=2),
            adaptation=replace(base.adaptation, srs_estimator="perfect"),
        )
        with TemporaryDirectory() as temp:
            meta = write_channel_bank(small, [-10.0], 2, Path(temp), defer_weights=True)
            srs_data = np.load(Path(temp) / "srs.npy")
            ch_data = np.load(Path(temp) / "channel.npy")
            stops = np.load(Path(temp) / "epoch_stops.npy")
            digest = sha256()
            start = 0
            for ep_srs, stop in zip(srs_data, stops, strict=True):
                digest.update(np.ascontiguousarray(ep_srs).tobytes())
                for idx in range(start, int(stop)):
                    digest.update(np.ascontiguousarray(ch_data[idx]).tobytes())
                start = int(stop)
            self.assertEqual(meta["physical_sha256"], digest.hexdigest())


if __name__ == "__main__":
    unittest.main()
