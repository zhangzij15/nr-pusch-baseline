<div align="center">

# 5G NR PUSCH Link-Level Simulation Baseline

**Single-UE 5G NR CP-OFDM Uplink Link-Level Simulator Built on Sionna 2.2**

[简体中文](README.md) | **English**

[![CI](https://github.com/zhangzij15/nr-pusch-baseline/actions/workflows/ci.yml/badge.svg)](https://github.com/zhangzij15/nr-pusch-baseline/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.14%20%7C%203.15-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Sionna](https://img.shields.io/badge/Sionna-2.2-76B900)](requirements.txt)
[![3GPP NR](https://img.shields.io/badge/3GPP-NR%20Rel--15%2F16-00529B)](https://www.3gpp.org/dynareport/38211.htm)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

<p>
  <a href="#visual-showcase">Showcase</a> •
  <a href="#architecture-and-key-features">Architecture</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#channel-evolution-and-csi-prediction-api">CSI Prediction API</a> •
  <a href="#directory-structure">Directory</a> •
  <a href="docs/INDEX.md">Path Index</a> •
  <a href="#built-in-configs-and-conventions">Configs &amp; Conventions</a> •
  <a href="#faq">FAQ</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

A pure-Python **5G NR CP-OFDM uplink (PUSCH) link-level simulator** built on NVIDIA **Sionna 2.2** — ready to run out of the box with no MATLAB or GPU required.

Whether you are benchmarking **4T32R / 4T64R / 4T128R / 4T256R massive-MIMO uplink codebook precoding**, comparing **SRS / DM-RS channel estimators (ICE vs. RCE)**, evaluating **CSI prediction** over time-varying channels, or generating **full MCS 0–28 BLER waterfalls**, this repository provides a clean, reproducible baseline. Codebook and estimator comparisons share the physical CIR, standardized SRS and PUSCH receiver noise, and common payload prefixes on each physical slot, and automatically report **95% circular block-bootstrap throughput intervals** (accounting for temporal correlation) and paired differences, with built-in multi-seed (`--seeds` / `aggregate_seeds.py`) independent-drop aggregation.

---

## Visual Showcase

Both showcase examples use **4T64R CDL-C, 48 PRBs (30 kHz SCS), `DSUDD` TDD, 6.7 GHz, 3 km/h walking speed, Rank-1 full codebook (TPMI 0–27), and `full_power` mode**, generated directly on **Sionna 2.2 / PyTorch** (`sionna-no-rt 2.2.0` + `torch 2.15.0+cpu`, Python 3.14) with **`--channel-evolution continuous`**.

Sionna 2.2 uses PyTorch random streams: seeds replay identically within the same backend and environment, while cross-backend comparisons require shared channel samples, payloads, and noise. Built-in channel models explicitly select the TR 38.901 V16.1 tables, retain the π/4 TDL specular arrival angle, and adopt Sionna 2.2's physically corrected departure-direction uplink CDL Doppler. Waterfall revision 10 checks each measurement against its simulation configuration and channel bank. CPU thread counts may change on resume. Start a new output directory for unfinished runs from revision 9 or earlier. Existing summaries can supply the SNR grid through `--snr-from`. See [Migration validation and CPU measurements (Chinese)](docs/sionna2-validation.md).

### 1. Ideal (ICE) vs. Real (RCE) Channel Estimation Throughput

<p align="center">
  <img src="docs/figures/thp_vs_snr_ice_rce_continuous.png" alt="PUSCH Throughput vs SNR | SRS and DM-RS ICE vs RCE | Continuous CIR" width="94%">
</p>

> `ICE` assumes ideal channel knowledge, whereas `RCE` performs noisy pilot-based estimation. The four curves combine ideal and real estimation across **SRS (precoder selection)** and **DM-RS (data demodulation)** to highlight the impact of each stage.

- **Setup**: 4 TX ports share a single SRS resource (comb-2, 4 consecutive repeated symbols, orthogonal cyclic shifts `0/2/4/6`, with common-delay phase-slope compensation) transmitted every `S` slot (5-slot / 2.5 ms period); separable time-frequency DM-RS LMMSE; 10% target BLER; 240 warmup + 300 evaluation TBs (300 complete `DSUDD` periods = 1,500 slots, single drop `seed=20261112`). Vertical bars show 95% circular block-bootstrap CIs with block length 10 SRS periods (25 ms, spanning the ~22.7 ms coherence time at 6.7 GHz / 3 km/h).
- **Takeaway**: At −26 dB on this trajectory, `SRS ICE + DMRS ICE` (2.422 Mbps) leads `SRS RCE + DMRS RCE` (1.913 Mbps) by **0.509 Mbps**; switching only DM-RS to real LMMSE estimation reduces throughput by **0.317 Mbps**, while switching only SRS to real estimation reduces it by **0.200 Mbps**. As SNR increases, estimation loss diminishes and all four curves converge to the exact MCS 28 physical ceiling (**15.158 Mbps**, 37,896 bits / 2.5 ms, zero CI width at 0% BLER) from −4 dB onward.

| Reference SNR | SRS ICE + DMRS ICE | SRS RCE + DMRS ICE | SRS ICE + DMRS RCE | SRS RCE + DMRS RCE |
| :---: | :---: | :---: | :---: | :---: |
| **−26 dB** | 2.422 Mbps *(10.7%)* | 2.222 Mbps *(11.3%)* | 2.105 Mbps *(10.7%)* | 1.913 Mbps *(11.0%)* |
| **−20 dB** | 5.267 Mbps *(10.7%)* | 5.185 Mbps *(10.7%)* | 5.045 Mbps *(11.0%)* | 4.956 Mbps *(11.0%)* |
| **−12 dB** | 10.566 Mbps *(11.0%)* | 10.603 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* |
| **−4 / 0 dB** | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* |

> Italicized percentages in parentheses denote the measured evaluation BLER (10% target); throughput is wall-clock goodput over all TDD slots (`thp_wall_clock_mbps`).

<details>
<summary>Run the Figure 1 scenario</summary>

```bash
python run_ice_rce.py --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --warmup-tb 240 --num-tb 300 --channel-evolution continuous --workers 10
```

> Omitting `--snr` sweeps the built-in 10-point grid (−26 to 0 dB); adjust `--workers` up to your physical CPU core count (and SNR count) without affecting numerical results, or pass `--seeds 101,102,103` to sweep multiple independent trajectories and write between-seed Student-t 95% CIs. Each SNR group shares one physical channel and noiseless transmit grid across all four ICE/RCE combinations while maintaining independent receiver and OLLA states.

</details>

---

### 2. MCS Table 1 (MCS 0–28) BLER Waterfall

<p align="center">
  <img src="docs/figures/bler_waterfall_mcs_table1_continuous.png" alt="NR PUSCH BLER Waterfall | MCS Table 1 | Continuous CIR" width="98%">
</p>

- **Setup**: Fixed MCS 0–28 (QPSK / 16-QAM / 64-QAM) evaluated on a shared continuous channel bank of **512 continuous TBs** (~1.28 s, single drop), with per-TB-index paired standardized receiver noise and payload prefixes across both SNR and MCS, `--snr-step 0.25` adaptive bisection on steep drop-offs (446 measured points), noisy 4-port SRS TPMI selection (every 5 slots), and DM-RS LMMSE. Downward triangles mark the first zero-error point per MCS at the **nominal i.i.d. binomial** 95% upper bound (~0.58%, i.e., $3 / 512$ assuming independent TBs; temporal correlation along a `continuous` trajectory makes the true upper bound wider).
- **Takeaway**: All 29 curves span ~**22.2 dB** (−28.1 to −5.9 dB) with strictly monotonic 10% BLER knees and descend cleanly into the low-BLER tail (MCS 2–28 all reach exact zero errors with a last nonzero BLER of at most 1.2% and median 0.4%, while MCS 0–1 already reach 0.20% — `1/512` errors — at −25 dB, below the 0.8% adaptive tail stop threshold). With DM-RS LMMSE, the 10% BLER thresholds are −21.29 dB for QPSK MCS 9 and −21.06 dB for 16-QAM MCS 10 — a **0.23 dB** gap with smooth modulation-boundary transition and no curve inversion.

| Representative MCS | Modulation | TBS (bits) | 10% BLER Reference SNR |
| :---: | :---: | :---: | :---: |
| **MCS 0 / 5 / 9** | QPSK | 1,672 / 5,120 / 9,224 | −28.09 / −24.66 / −21.29 dB |
| **MCS 10 / 16** | 16-QAM | 9,224 / 17,928 | −21.06 / −16.18 dB |
| **MCS 17 / 24 / 28** | 64-QAM | 17,928 / 31,240 / 37,896 | −15.60 / −9.54 / −5.92 dB |

> [!NOTE]
> Both showcase plots come from a single continuous channel realization (`seed=20261112`). For multi-drop ensemble means and between-seed 95% CIs, pass `--seeds` to `run_uplink.py` / `run_ice_rce.py` or combine existing single-seed runs with `aggregate_seeds.py` (see [Scope and Standards](#scope-and-standards)).

<details>
<summary>Run the Figure 2 scenario (checkpoint-resumable; ~2.5–3 h on a 16-core CPU)</summary>

```bash
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16
```

</details>

---

## Architecture and Key Features

```mermaid
flowchart LR
  CIR["3GPP Channel Models<br/>AWGN / TDL / CDL / Custom<br/>per_period & continuous"] --> SRS["Multi-Port SRS Sounding<br/>comb-2 + cyclic-shift CDM<br/>RCE & ICE"]
  SRS --> LA["Link Adaptation<br/>Debiased PRB Gram + MI SINR<br/>TPMI / Rank Selection"]
  LA --> TX["Sionna NR PUSCH TX<br/>LDPC / Scrambling / QAM / Codebook<br/>NR TBS/BG + Low-Rate RV0"]
  TX --> CH["OFDM Freq-Domain Channel<br/>+ AWGN Noise"]
  CIR --> CH
  CH --> RX["Receiver<br/>DM-RS LMMSE / LS / Perfect CSI<br/>Unbiased Rank-1 Detection + LDPC"]
  RX -->|"ACK/NACK feedback"| MCS["Online MCS / OLLA<br/>Tracks target BLER"]
  MCS --> TX
  RX --> OUT["Metrics & Outputs<br/>BLER / Wall-Clock THP / 95% CI<br/>PNG / PDF / CSV / JSON"]
```

| Module | Key Capabilities and Design |
| :--- | :--- |
| **Standard NR PUSCH PHY** | Native Sionna 2.2 uplink chain (scrambling, QAM, layer mapping, Type-I codebook precoding, DM-RS, 20-iteration LDPC) augmented with exact TS 38.214 §5.1.3.2 TBS quantization, TS 38.212 §6.2.2 explicit LDPC BG1/BG2 selection, and low-rate RV0 rate matching (QPSK–256-QAM across MCS Tables 1/2/3; full-slot single-layer 48-PRB rows and TBS/BG boundary cases bit-verified against MATLAB 5G Toolbox `nrTBS` / `nrULSCH`). |
| **Single Multi-Port Cyclic-Shift SRS** | Models TS 38.211 §6.4.1.4 and TS 38.214 §6.1.1.1: 1/2/4 TX ports share one comb-2, `B_SRS = 0`, non-hopping resource across 1/2/4 consecutive repeated symbols via orthogonal cyclic shifts (`0` / `0,4` / `0,2,4,6`), splitting total power equally ($1 / N_{\mathrm{ap}}$ per port). Before block-OCC despreading, a common propagation-delay phase slope is estimated by pooling adjacent-block correlations across RX antennas and ports, de-rotated by a unit-modulus phasor, and restored after interpolation — suppressing inter-port cyclic-shift leakage under large delay spreads while leaving AWGN noise statistics and `error_variance` unchanged. Both ideal (`perfect`) and noisy (`real`) SRS score precoders on 12-tone PRB-averaged Gram matrices (with noise-energy debiasing for real SRS) so RCE matches ICE in the zero-noise limit. |
| **DM-RS LMMSE (Rank 1–4) & Detection** | Separable time-frequency LMMSE (exponential power-delay profile + Jakes Doppler prior) supports **Ranks 1–4** across Config Types 1/2 and Lengths 1/2, jointly separating FD-OCC / TD-OCC ports inside each CDM group in the summed-covariance eigenbasis without flat-channel leakage, while outputting both channel estimates and error variances alongside LS and perfect CSI. LS uses the transmitted DM-RS mask for despreading so that exact cancellation at the receiver preserves valid pilots. Detection uses unbiased `RankOneDetector` for Rank 1 and `MultiRankLmmseDetector` for Ranks 2–4 (pre-extracted data REs, diagonal-covariance whitening, and $L \times L$ Gram solve in $O(N_{\mathrm{rx}} L^2 + L^3)$, avoiding $O(N_{\mathrm{rx}}^3)$ `LinearDetector` memory explosion across 32R–256R arrays). |
| **Unified Normal-CP Clock & Continuous Evolution** | Both fixed-grant and adaptive modes evaluate built-in CDL/TDL analytically at exact TS 38.211 §5.3.1 normal-CP symbol start times (independent of PRB count), and sample custom CIRs uniformly at `14 / slot_duration_s`. Alongside independent `per_period` fading, `ContinuousCir` evolves one continuous mobile trajectory across warmup and measurement in $O(1)$ memory. |
| **Fair Pairing & Block-Bootstrap / Multi-Seed Statistics** | Adaptive comparisons share the physical CIR, standardized SRS noise, standardized PUSCH receiver noise, and common payload prefixes per physical slot across codebooks, estimators, and SNRs. Single-seed runs report **95% circular block-bootstrap** throughput CIs and paired differences (block length covering OLLA memory $n^{1/3}$ and continuous-channel coherence time $0.423 / f_D$), while `--seeds` and `aggregate_seeds.py` combine independent channel drops with between-seed means and Student-t 95% CIs. |

---

## Installation

The recommended Python 3.14 environment uses Sionna 2.2.0 without ray tracing. Python 3.15 uses the full Sionna distribution. Both profiles run PUSCH on PyTorch 2.15 and default to CPU.

```bash
git clone https://github.com/zhangzij15/nr-pusch-baseline.git
cd nr-pusch-baseline
conda create -n pusch_sionna2 -c conda-forge python=3.14.10 pip -y
conda activate pusch_sionna2
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For **Python 3.15.2 and Sionna 2.2.1**, run these commands in the repository. Conda supplies the Windows h5py binary. The NumPy wheel from PyPI bundles OpenBLAS and avoids conflicts between the Conda BLAS DLLs and PyTorch.

```bash
conda create -n pusch_sionna2_py315 -c conda-forge python=3.15.2 h5py=3.16.0 "libblas=*=*openblas" pip -y
conda activate pusch_sionna2_py315
python -m pip install --force-reinstall --no-deps --only-binary=:all: numpy==2.5.5
python -m pip install -e .
```

> [!TIP]
> **100% pure Python — no MATLAB or GPU required.** All runner scripts automatically configure PyTorch thread pools and BLAS thread limits according to `--workers` to prevent CPU oversubscription, and also accept `--intra-threads` / `--inter-threads` for explicit tuning.

Run summaries record the backend, device and library versions. The default is `PUSCH_DEVICE=cpu`. An environment with CUDA-enabled PyTorch can select `PUSCH_DEVICE=cuda` (or `PUSCH_DEVICE=cuda:0`). The migration tests and timings used CPU.

---

## Quick Start

Run all commands from the **repository root** (single-line commands work identically on Linux, macOS, Windows PowerShell, and CMD). Default UTC-timestamped directories under `./results/` (`results/pusch_<stamp>/`, `results/uplink_<stamp>/`, `results/ice_rce_<stamp>/`, `results/mcs_waterfall_<stamp>/`) never overwrite prior runs.

| Task | Entry Point | Outputs | Typical Runtime (Multi-Core CPU) |
| :--- | :--- | :--- | :---: |
| Smoke test / single-scenario run | `python -m pusch_baseline` | BLER/THP curves + CSV / JSON | ~5 s |
| 3-codebook comparison (Full / Partial / Non-coherent) | `python run_uplink.py` | 3-curve plots + paired differences (supports `--seeds`) | 1–10 min |
| 4-curve SRS/DM-RS ICE vs. RCE sweep | `python run_ice_rce.py` | 4-curve plots with low-SNR zoom (supports `--seeds`) | 2–10 min |
| Full MCS Table 1 (0–28) BLER waterfall | `python run_mcs_waterfall.py` | 29-curve waterfall (PNG + PDF, resumable) | 30 min–3 h |
| Aggregate existing seeded runs | `python aggregate_seeds.py` | Between-seed mean plot + Student-t 95% CI + CSV / JSON | <1 s |

> [!NOTE]
> Use `=` when passing SNR lists starting with a negative number (e.g., `--snr=-16,-8,0`) so the argument parser does not treat the leading minus sign as a flag.

```bash
# 1. Smoke test (~5 s)
python -m pusch_baseline --snr=-25,25 --num-tb 4 --batch-size 2

# 2. Codebook comparison (continuous CIR, single seed, multi-seed aggregate, or 32R/128R/256R arrays)
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seed 20261112 --workers 3
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seeds 101,102,103 --workers 3
python run_uplink.py --config pusch_baseline/configs/cdl_c_4t128r_codebooks.json --warmup-tb 30 --num-tb 20
python run_uplink.py --rx-ant 256 --warmup-tb 30 --num-tb 20
python run_uplink.py --bs-panel 8x16xdual --snr=-26,-18,-10 --warmup-tb 30 --num-tb 20

# 3. SRS / DM-RS ICE vs. RCE 4-curve comparison (default 10-point grid auto-shifts with RX count: -26..0 dB at 64R, -29..-3 at 128R, -32..-6 at 256R)
python run_ice_rce.py --snr=-26,-20,-12,-4 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4
python run_ice_rce.py --rx-ant 128 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4

# 4. Aggregate existing result directories that differ only in channel seed
python aggregate_seeds.py dir_seed1 dir_seed2 dir_seed3 --output-dir results/multi_seed_agg

# 5. Full MCS Table 1 BLER waterfall (resumable; default grid shifts by array gain; use --bank-dir for large 128R/256R banks)
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16
python run_mcs_waterfall.py --config pusch_baseline/configs/cdl_c_4t256r_codebooks.json --num-tb 128 --bank-dir D:/scratch --workers 8

# 6. Validate a config / CLI panel override or run a short single-scenario OLLA trial
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --rx-ant 128 --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --bs-panel 8x16xdual --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --snr=-12 --warmup-tb 30 --num-tb 30
```

**Match the TPMI candidates across entry points.** When `adaptation.rank_tpmi_candidates` is omitted, `simulate()` and `run_uplink.py --single` use only the configured rank and TPMI. `run_ice_rce.py` and `run_mcs_waterfall.py` expand the full set for the selected rank (28 candidates for four-port Rank 1). By default, `run_uplink.py` evaluates three codebook subsets.

<details>
<summary>CLI Options Quick Reference</summary>

JSON configurations, summaries and checkpoints can contain up to 128 nested objects or arrays. The reader rejects duplicate keys and numbers outside the finite double-precision range. It preserves integer values exactly within that range.

| Option | Scripts | Description |
| :--- | :--- | :--- |
| `--config PATH` | All simulation scripts | JSON scenario profile |
| `--rx-ant INT` | All simulation scripts (mutually exclusive with `--bs-panel`) | Override BS RX antenna count (`32/64/128/256` maps to canonical CDL panels; any positive int for non-CDL). Auto-shifts default reference SNR by `-round(10 log10(N_rx / N_ref))` when `--snr`/`--snr-db` is omitted; explicit `--snr` always wins verbatim |
| `--bs-panel SPEC` | All simulation scripts (mutually exclusive with `--rx-ant`) | Override CDL BS panel geometry as `ROWSxCOLS[xPOL]` (e.g., `4x8`, `8x16`, `16x16`, `4x4xdual`, `4x8xdual`, `8x8xdual`, `8x16xdual` / `xcross`) |
| `--output-dir PATH` | All scripts (incl. `aggregate_seeds`) | Output directory (must be new, except when resuming a waterfall) |
| `--bank-dir PATH` | `run_mcs_waterfall` | Parent directory for temporary shared channel+noise memmaps (default: system temp dir; recommended for 128R/256R high-TB waterfalls — e.g., ~42.3 GB / 39.4 GiB at 256R, 512 TB, 48 PRBs) |
| `--snr` / `--snr-db` | All simulation scripts | Override SNR list; use `=` for negative leading values (`--snr=-20,-12,-4`) |
| `--num-tb` / `--warmup-tb` | All simulation scripts (`--warmup-tb` on OLLA-capable scripts) | Override evaluation / warmup TB counts; auto-fits OLLA stability windows |
| `--channel-evolution` | All three `run_*.py` | `per_period` (independent per SRS period) or `continuous` (single trajectory) |
| `--tx-power-mode` | `run_uplink` / `run_ice_rce` | `full_power` (Rel-16 full power) or `per_port` (Rel-15 per-port power cap) |
| `--ue-yaw-offsets` | `run_uplink` / `run_ice_rce` | Comma-separated CDL UE yaw offsets in degrees |
| `--snr-step` / `--snr-from` | `run_mcs_waterfall` | Adaptive refinement step (`1/0.5/0.25/0.125` dB) or reuse an existing `summary.json` grid |
| `--single` | `run_uplink` | Run a single curve using the config's candidates instead of 3-codebook comparison |
| `--check` | `python -m pusch_baseline` | Validate the configuration and overrides, including the noise variance range for the selected precision |
| `--seed INT` | All simulation scripts | Override a single random seed |
| `--seeds LIST` | `run_uplink` / `run_ice_rce` | Comma-separated seeds (mutually exclusive with `--seed`); writes each `seed_<id>/` plus `aggregate/` with between-seed means and Student-t 95% CIs |
| `--workers INT` | All three `run_*.py` | Maximum worker processes (uplink & ICE/RCE shard by SNR group; waterfall shards by MCS row) |
| `--intra-threads INT` / `--inter-threads INT` | All three `run_*.py` | Explicitly override per-worker PyTorch intra-op / inter-op thread counts (takes precedence over environment variables) |
| `--compile-phy` | `run_uplink` / `run_ice_rce` / `python -m pusch_baseline` | Optional for adaptive runs: execute PUSCH TX, channel application, RX, and error counting in PyTorch graphs (numerically identical to eager mode) |

</details>

> [!TIP]
> **Lossless Acceleration & Parallel Tuning**:
> - **Built-in sharing & precoder folding**: `run_uplink.py` and `run_ice_rce.py` shard by SNR group to share CIR generation, prepared SRS pilot observations, and noiseless transmit grids across codebooks/ICE-RCE variants and grouped SNRs; adaptive Rank-1/2/4 codebook runs fold precoders into the effective channel so all TPMIs reuse one `PuschLink` and compiled graph per `(estimator, rank, MCS, slot)`; `run_mcs_waterfall.py` computes precoder weights lazily on first demand in full-power adaptive grids and shares them across MCS workers.
> - **Optional graph execution (`--compile-phy`)**. Each adaptive link initializes Sionna buffers on first use, then captures the full PHY with the eager backend of `torch.compile`. The Python API accepts `simulate(cfg, compile_phy=True)`. The default eager path avoids graph capture costs on short jobs.
> - **Thread control**: All three `run_*.py` scripts accept `--intra-threads` and `--inter-threads` to fine-tune CPU utilization on your hardware.

---

## Channel Evolution and CSI Prediction API

Switch between independent per-SRS-period fading (`per_period`, default) and a single continuous physical trajectory (`continuous`) via `adaptation.channel_evolution` or `--channel-evolution`:

| Mode | Channel Behavior | Memory | Best For |
| :--- | :--- | :---: | :--- |
| **`per_period`** *(default)* | Draws fresh small-scale fading per SRS period; time-continuous within each period | $O(1)$ | Fast multi-fading averaging across channel realizations |
| **`continuous`** | Advances a single mobile trajectory across warmup and measurement; built-in CDL/TDL evaluate at exact TS 38.211 normal-CP symbol start times | $O(1)$ for built-in CDL/TDL | **CSI prediction**, time-varying tracking, mobility studies |

### Streaming Continuous SRS Observations and True PUSCH Channels

To export continuous noisy SRS estimates alongside ground-truth PUSCH frequency responses for CSI prediction algorithms:

```python
from dataclasses import replace
import numpy as np
from pusch_baseline import load_config
from pusch_baseline.adaptive_simulation import SoundingChannel, sounding_epochs
from pusch_baseline.srs import SrsEstimator

cfg = load_config("pusch_baseline/configs/cdl_c_4t64r_codebooks.json")
cfg = replace(cfg, adaptation=replace(cfg.adaptation, channel_evolution="continuous"))
srs = SrsEstimator(4, cfg.carrier.n_size_grid, cfg.adaptation.srs_sequence_id, start_symbol=10)
epochs = list(sounding_epochs(cfg.adaptation, tb_limit=20))       # DSUDD: SRS every 5 slots
# total_slots is only required for custom CIR models; built-in CDL/TDL are analytical.
stream = SoundingChannel(cfg, None, srs, total_slots=epochs[-1][-1] + 1)
rng = np.random.default_rng(cfg.sweep.seed)
snr_db = -10.0
noise_var = 10.0 ** (-snr_db / 10.0)                              # per-RE noise variance at snr_db

for epoch in epochs:
    srs_slot = epoch[0]
    # Yields the SRS pilot CFR first, followed by full-slot PUSCH CFRs in this epoch.
    slots = stream.slots(tuple(s - srs_slot for s in epoch), start_slot=srs_slot)
    pilots = np.asarray(next(slots))                              # [RX, TX, 4, M_pilot]
    h_srs_hat = srs.estimate_from_pilots(pilots, noise_var, rng)  # [K, RX, TX] noisy SRS estimate
    h_pusch_true = [h.detach().cpu().numpy() for h in slots]      # each [1, 1, RX, 1, TX, 14, K]
```

### Python API and Custom Channel Models

```python
from dataclasses import replace
from pusch_baseline import load_config, simulate
from pusch_baseline.outputs import write_results

cfg = load_config("pusch_baseline/configs/cdl_c_4t64r_codebooks.json")
cfg = replace(
    cfg,
    sweep=replace(cfg.sweep, snr_db=(-16.0, -8.0), num_tb_per_snr=40),
    adaptation=replace(cfg.adaptation, channel_evolution="continuous"),
)
run = simulate(cfg)
write_results("results/custom_run", **run, metric="both")
```

Custom external CIR models (e.g., ray-tracing or measured datasets) can be plugged in by setting `channel.kind = "custom"` and passing `channel_model_factory(cfg, resource_grid)` to `simulate()`. The returned callable takes `(batch_size, num_time_steps, sampling_frequency)` and returns complex path gains `a[B, 1, R, 1, T, P, S]` and delays `tau[B, 1, 1, P]` (or per-antenna-pair delays) in seconds. The adaptive link samples custom CIRs uniformly at `14 / slot_duration_s` and caches the custom trajectory in continuous mode.

---

## Directory Structure

> For the master repository path index — including task-to-file routing, the 7-layer module map, all 13 config matrices, all 33 test files grouped across 5 domains (330 tests), CLI default output paths, and local results layout — see **[docs/INDEX.md](docs/INDEX.md)** (Chinese; local experiment archive index at `results/INDEX.md`).

```text
.
├── run_uplink.py                 # Entry 1: 3-codebook comparison (--single / --seeds / --workers / --compile-phy / --channel-evolution)
├── run_ice_rce.py                # Entry 2: 4-curve SRS/DM-RS ICE vs. RCE sweep (shared-CIR SNR groups + --seeds / --compile-phy)
├── run_mcs_waterfall.py          # Entry 3: MCS Table 1 BLER waterfall (resumable, sub-dB refinement & lazy weight cache)
├── aggregate_seeds.py            # Utility CLI: aggregate existing result directories differing only in seed (Student-t 95% CIs)
├── README.md / README_EN.md      # Chinese / English documentation
├── LICENSE                       # MIT License
├── CITATION.cff                  # GitHub citation metadata
├── requirements.txt              # Pinned runtime dependencies
├── pyproject.toml                # Package metadata & CLI entry point
├── .gitignore / .gitattributes   # Git ignore rules (incl. top-level results/) & LF line-ending policy
├── .github/workflows/ci.yml      # GitHub Actions CI workflow
├── results/                      # Local simulation outputs & 4-category experiment archive (gitignored, with results/INDEX.md)
├── docs/
│   ├── INDEX.md                  # Master repository path index (task router, module/config/test maps; Chinese)
│   ├── sionna2-validation.md     # Sionna 2.2 / PyTorch migration validation, Doppler ablation & CPU timings (Chinese)
│   └── figures/                  # Showcase figures embedded in README
└── pusch_baseline/
    ├── __init__.py               # Public API: SimulationConfig, load_config, simulate, simulate_codebook_comparison
    ├── __main__.py               # Single-scenario CLI (python -m pusch_baseline / pusch-baseline)
    ├── config.py                 # Typed config dataclasses & strict schema validation
    ├── link.py                   # Single-UE PUSCH link wrapper (exact TS 38.214 TBS, slot/MCS component sharing & optional PHY graph cache)
    ├── fast_ldpc.py              # Exact edge-space boxplus-phi 5G NR LDPC & transport-block decoders
    ├── paired_inputs.py          # TB-index-keyed reproducible Philox payloads, unit-variance AWGN & shared noise.npy memmap
    ├── simulation.py             # Fixed-grant sweep, codebook/receiver comparisons & thread / graph CLI helpers
    ├── adaptive_simulation.py    # Physical TDD timeline, SRS periodicity, shared noiseless signals & closed-loop engine
    ├── continuous_channel.py     # Cross-period continuous CIR sampler & TS 38.211 normal-CP symbol clock
    ├── srs.py                    # TS 38.211 cyclic-shift multi-port SRS generation, cross-SNR reuse & delay-slope-compensated CDM estimation
    ├── adaptation.py             # Debiased 12-tone PRB Gram & MI-based TPMI/Rank selection
    ├── dmrs_lmmse.py             # Rank 1–4 separable time-frequency DM-RS LMMSE estimator (joint FD/TD-OCC separation)
    ├── rank_one_detector.py      # Unbiased Rank-1 LMMSE detector & soft demapper (avoids N_rx x N_rx covariance)
    ├── multi_rank_detector.py    # Unbiased Rank 2-4 diagonal-covariance LMMSE detector & soft demapper (32R-256R)
    ├── low_rate_tb.py            # Explicit BG1/BG2 selection & low-rate RV0 rate-matching (QPSK–256-QAM)
    ├── olla.py                   # Online MCS-state & SINR-margin OLLA controllers
    ├── mcs_stability.py          # Three-window MCS drift & BLER stability check
    ├── throughput_statistics.py  # Circular block-bootstrap 95% throughput CIs & paired differences
    ├── seed_aggregation.py       # Multi-seed independent-drop aggregation (mean, std, Student-t 95% CI, pooled BLER & paired diffs)
    ├── outputs.py                # Single-run JSON / CSV / PNG writers & antenna tag formatting
    ├── comparison_outputs.py     # 3-codebook comparison outputs & plotting
    ├── mcs_waterfall_channel.py  # Shared memmap physical channel bank & on-demand precoder weight cache (SHA-256 fingerprint)
    ├── mcs_waterfall.py          # Adaptive sub-dB MCS waterfall sampler
    ├── mcs_waterfall_plot.py     # Waterfall PNG / PDF plotter
    ├── configs/                  # 13 built-in JSON scenario profiles (1T1R/2T2R and 4T32R/64R/128R/256R)
    └── tests/                    # 33 pure-Python unit test files (330 tests) + parallel runner run_parallel.py
```

---

## Built-in Configs and Conventions

### Built-in Profiles (13 Configs)

| Config File | BS Panel (`bs_panel`) / Gain vs. 64R | Default SNR Range & Scenario |
| :--- | :---: | :--- |
| [awgn_siso.json](pusch_baseline/configs/awgn_siso.json) | 1T1R | `−6..6 dB`; AWGN, 24 PRBs, fixed MCS 5 (default smoke profile) |
| [tdl_2x2.json](pusch_baseline/configs/tdl_2x2.json) | 2T2R | `−8..16 dB`; TDL-C, Rank-2 codebook precoding, 30 km/h |
| [cdl_c_4t32r.json](pusch_baseline/configs/cdl_c_4t32r.json) | 4T32R (`4×8` single-pol `"V"` / `−3 dB`) | `−21..3 dB`; CDL-C, 51 PRBs, 6.7 GHz, fixed Rank-1 grant |
| [cdl_c_4t64r.json](pusch_baseline/configs/cdl_c_4t64r.json) | 4T64R (`8×8` single-pol `"V"` / `0 dB`) | `−24..0 dB`; CDL-C, 51 PRBs, 6.7 GHz, fixed Rank-1 grant |
| [cdl_c_4t128r.json](pusch_baseline/configs/cdl_c_4t128r.json) | 4T128R (`8×16` single-pol `"V"` / `+3 dB`) | `−27..−3 dB`; CDL-C, 51 PRBs, 6.7 GHz, fixed Rank-1 grant |
| [cdl_c_4t256r.json](pusch_baseline/configs/cdl_c_4t256r.json) | 4T256R (`16×16` single-pol `"V"` / `+6 dB`) | `−30..−6 dB`; CDL-C, 51 PRBs, 6.7 GHz, fixed Rank-1 grant |
| [cdl_c_4t64r_adaptive.json](pusch_baseline/configs/cdl_c_4t64r_adaptive.json) | 4T64R (`8×8` single-pol `"V"` / `0 dB`) | `−24..0 dB`; periodic SRS + threshold Rank/TPMI/MCS adaptation |
| [cdl_c_4t64r_dsudd.json](pusch_baseline/configs/cdl_c_4t64r_dsudd.json) | 4T64R (`8×8` single-pol `"V"` / `0 dB`) | `−24..0 dB`; 48 PRBs, `DSUDD` TDD + threshold adaptation |
| [cdl_c_4t32r_codebooks.json](pusch_baseline/configs/cdl_c_4t32r_codebooks.json) | 4T32R (`4×8` single-pol `"V"` / `−3 dB`) | `−17..3 dB`; **32R comparison profile**: `DSUDD`, DM-RS LMMSE, online MCS control (100 warmup + 100 eval TBs) |
| [cdl_c_4t64r_codebooks.json](pusch_baseline/configs/cdl_c_4t64r_codebooks.json) | 4T64R (`8×8` single-pol `"V"` / `0 dB`) | `−20..0 dB`; **Default 64R comparison profile**: `DSUDD`, DM-RS LMMSE, online MCS control (100 warmup + 100 eval TBs) |
| [cdl_c_4t128r_codebooks.json](pusch_baseline/configs/cdl_c_4t128r_codebooks.json) | 4T128R (`8×16` single-pol `"V"` / `+3 dB`) | `−23..−3 dB`; **128R comparison profile**: `DSUDD`, DM-RS LMMSE, online MCS control (100 warmup + 100 eval TBs) |
| [cdl_c_4t256r_codebooks.json](pusch_baseline/configs/cdl_c_4t256r_codebooks.json) | 4T256R (`16×16` single-pol `"V"` / `+6 dB`) | `−26..−6 dB`; **256R comparison profile**: `DSUDD`, DM-RS LMMSE, online MCS control (100 warmup + 100 eval TBs) |
| [cdl_c_4t64r_codebooks_long.json](pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json) | 4T64R (`8×8` single-pol `"V"` / `0 dB`) | `−20..0 dB`; **Long high-precision sweep**: 500 warmup + 600 eval TBs, 3-window MCS stability & channel fingerprints |

> All built-in CDL profiles use TR 38.901 element patterns (`38.901`), `0.5λ` horizontal spacing, `1.5λ` vertical spacing, 10° downtilt, and single-pol `"V"`. Dual-polarized `±45°` cross-pol panels (e.g., `4x4xdual`, `4x8xdual`, `8x8xdual`, `8x16xdual`) can be selected directly via `--bs-panel` or JSON `channel.bs_panel`.

### Physical Conventions and Outputs

- **Reference SNR**: Per-RX-antenna complex RE noise variance is fixed at $\sigma_n^2 = 10^{-\mathrm{SNR}_{\mathrm{dB}}/10}$.
  - **Adaptive / codebook-comparison / waterfall modes**: Unit reference corresponds to the UE total data-RE power budget before precoding and channel.
  - **Fixed-grant mode (`adaptation=None`)**: Preserves Sionna's native convention (unit per-layer QAM energy times the TS 38.211 precoder $W$, with actual data-RE power $\lVert W \rVert_F^2$ recorded in `metadata.pusch.effective_tx_data_re_power`, which equals 1.0 for built-in `awgn_siso`, `tdl_2x2`, and `cdl_c_4t64r`).
  - Because reference SNR excludes BS receive array combining gain and 38.901 element gain, massive-MIMO operating points lie at negative reference SNRs while post-combining SINR remains positive: single-pol UPA combining gain scales by +3 dB per doubling (**~15 dB at 32R, ~18 dB at 64R, ~21 dB at 128R, ~24 dB at 256R**). At deep negative reference SNRs (128R/256R), per-antenna pilot SNR is correspondingly lower, making SRS/DM-RS estimation loss (RCE vs. ICE) more pronounced in the low-SNR regime.
- **Power modes (adaptive)**:
  - `full_power` *(default)*: Normalizes PUSCH by $1 / \lVert W \rVert_F$ so total data-RE TX power is always 1 (Rel-16 `fullpower` UE without per-port derating, distinct from Mode 1 subset extensions or Mode 2 multi-SRS).
  - `per_port`: Caps each TX port at $1 / N_{\mathrm{TX}}$ (Rel-15 per-port PA split; total Rank-1 4-port power is 0.25 / 0.5 / 1.0 for non-coherent / partial-coherent / full-coherent TPMIs).
  - In both modes, SRS transmits simultaneously across all $N_{\mathrm{TX}}$ ports at $1 / N_{\mathrm{TX}}$ per active RE (total active-RE power = 1; comb-2 gives half the per-symbol energy of PUSCH, ~3 dB conservative vs. equal-symbol-power TS 38.213).
- **TDD SRS timing & phase**: The simulator sounds in the first `S` slot, then in the first `S` slot at least `srs_period_slots` slots after the previous sounding; the TDD pattern determines the actual interval (for example, `DSUDD` with `srs_period_slots=3` sounds every 5 slots, whereas 3GPP TS 38.211 §6.4.1.4.4 periodic SRS uses configured periodicity and slot offset). Each TDD sounding occupies 4 symbols starting at `srs_start_symbol` (10–13 by default), and sounding results take effect before the next `U` slot (scheduling/processing delay $K_2 / N_2$ is not modeled). After warmup, measurement continues on the exact physical TDD phase; add `metadata.adaptation.measurement_start_slot` to each measurement `slot_index` to recover the physical slot counted from the start of the simulation.
- **TBS, base graph & low-rate coding**: Transport block size follows TS 38.214 §5.1.3.2 (retaining fractional $N_{\mathrm{info}}$ with round-half-up quantization), and LDPC base-graph selection follows TS 38.212 §6.2.2 using `(TBS, target_coderate)`, correcting Sionna 2.2 boundary discrepancies and extending RV0 rate matching below native LDPC limits.
- **BLER & throughput**: Any CRC failure or decoded bit mismatch counts as a block error. TDD wall-clock goodput (`thp_wall_clock_mbps`) divides correctly received payload bits by total elapsed physical time across complete TDD cycles (including leading/trailing idle `D` slots, without HARQ combining), ensuring zero-error throughput matches the exact physical cycle ceiling with uniform period cluster lengths.
- **Outputs** include high-DPI plots (`THP_vs_SNR*.png`, `BLER_vs_SNR*.png`, waterfall `.pdf`), CSV tables (`results.csv`, `paired_differences.csv` / `throughput_differences.csv`), and `summary.json` with slot traces. With MCS stability checks enabled, adaptive runs also record separate warmup and measurement SHA-256 fingerprints. Each covers the estimator's noiseless SRS observations and every antenna, OFDM symbol and subcarrier of each PUSCH slot response. Check `channel_fingerprint_definition` when comparing releases. Earlier versions sampled only the first subcarrier of the first OFDM symbol in each PUSCH slot.
- Seed aggregation checks the SNR grid, TB counts, error counts, BLER and throughput. Fixed-budget runs must complete all configured TBs. Early stops must meet both the minimum TB count and the error target. Archived reanalyses with an explicit measurement window can only be combined with runs using that same window.
- Within each seed, paired variants must share the measurement start slot, runtime environment and physical channel settings. Runs with the same SRS estimator must also agree on any recorded channel fingerprints. Both serial and parallel `--seeds` runs validate the aggregate before writing per-seed results.
- CSV exports prefix formula-like text labels with an apostrophe. Negative measurements remain numeric. Read `summary.json` for the original labels.

### Running Unit Tests

```bash
# Multi-process parallel runner (recommended; works from any working directory)
python -B -m pusch_baseline.tests.run_parallel --workers 4

# Serial runner matching GitHub Actions CI (run from repository root)
python -B -m unittest discover -s pusch_baseline/tests -v
```

The pure-Python unit test suite covers multi-port cyclic-shift SRS orthogonality, common-delay slope compensation (suppressing high-delay-spread inter-port leakage), and cross-SNR observation reuse, unified TS 38.211 normal-CP symbol timing across fixed-grant and adaptive modes plus `ContinuousCir`, Rank 1–4 DM-RS LMMSE dense-posterior parity, NR TBS / BG1-BG2 / low-rate RV0 bit-level MATLAB parity, cross-stage TDD phase continuity and complete-period wall-clock accounting, slot-keyed PUSCH noise and payload pairing, codebook precoder folding and `--compile-phy` PyTorch graph parity, online OLLA and 3-window stability (including continuous-mode drift-gate adaptation and warmup ramp-up headroom), circular block-bootstrap CIs (with coherence-time block sizing) and multi-seed aggregation (`--seeds` / `aggregate_seeds.py`), sub-dB waterfall cross-MCS noise pairing / batch-size invariance / short-grant slicing / lazy weight sharing, explicit PyTorch thread overrides, and shared-CIR ICE/RCE outputs — verified automatically on every push via GitHub Actions CI.

---

## FAQ

<details>
<summary><b>Q1: Do I need MATLAB or a CUDA GPU?</b></summary>

No. All simulation runners and unit tests are 100% pure Python with no MATLAB dependencies and run cleanly on standard multi-core CPUs. Pass `--workers N` to scale across cores without thread contention. If dependency installation fails, verify you are using **Python 3.14 or 3.15**.

</details>

<details>
<summary><b>Q2: Why are reference SNRs negative (e.g., −26 to −4 dB at 4T64R) across 32R / 64R / 128R / 256R figures?</b></summary>

Reference SNR is defined prior to the BS receive array and 38.901 element gain. Single-pol UPA combining gain increases by ~3 dB per doubling (**~15 dB at 32R, ~18 dB at 64R, ~21 dB at 128R, ~24 dB at 256R**), so post-equalization SINR stays in the standard 0–25 dB range. At 128R/256R, the lower per-antenna operating SNR makes pilot noise relatively stronger, widening the low-SNR gap between real channel estimation (RCE) and ideal CSI (ICE).

</details>

<details>
<summary><b>Q3: Can an interrupted waterfall sweep resume without starting over?</b></summary>

Yes. `run_mcs_waterfall.py` saves each completed `(MCS, SNR)` point atomically under `mcs_checkpoints/`. For revision 10 runs, repeat the command with the same `--output-dir` and simulation parameters. Worker and thread counts may change. The script replays the sampling decisions to check each curve. It can rebuild a damaged row from intact point files. If verification fails, it stops and preserves the original records.

The Python API `simulate_mcs_curve()` accepts unchanged `completed_points` from the same configuration and channel bank, including `checkpoint_sha256`. Fixed `snr_points` must be distinct. For banks with a recorded `slot_sha256`, both new and resumed measurements verify the order of frame and absolute slot indices. The checkpoint directory and its per-MCS subdirectories must be ordinary directories without symlinks or Windows junctions.

Remeasure the points when changing receivers, seeds or banks. Older summaries remain readable. Use `--snr-from` to reuse their SNR grid in a new directory.

</details>

<details>
<summary><b>Q4: How do I evaluate my own CSI prediction or channel model?</b></summary>

- **CSI prediction**: Enable `adaptation.channel_evolution = "continuous"` and use `SoundingChannel` (see [CSI Prediction API](#channel-evolution-and-csi-prediction-api)) to stream noisy SRS estimates and future ground-truth PUSCH channels at exact OFDM symbol timestamps.
- **Custom channel model**: Set `channel.kind = "custom"` and pass `channel_model_factory` to `simulate()`, supported in both `per_period` and `continuous` modes.

</details>

---

## Scope and Standards

- **Covered**: Single UE, contiguous PRB allocation, normal CP, Mapping Type A/B starting at symbol 0, CP-OFDM, one TB per scheduled slot, first-transmission goodput.
- **Out of scope**: DFT-s-OFDM, frequency hopping, HARQ soft combining, UCI multiplexing, MU-MIMO scheduling, large-scale pathloss/shadowing, RF impairments.
- **Statistical notes**:
  - In `continuous` mode, each run evaluates one continuous mobile trajectory fixed by `sweep.seed`. For multi-drop ensemble means and cross-seed confidence intervals, pass `--seeds` (e.g., `--seeds 101,102,103`) to `run_uplink.py` / `run_ice_rce.py`, or run `aggregate_seeds.py` across existing result directories differing only in seed (reporting between-seed mean, std, Student-t 95% CI, pooled BLER, and paired differences).
  - Within-seed 95% throughput CIs use a **circular block bootstrap** over SRS periods with block length $\max(\mathrm{round}(n^{1/3}), \lceil T_c / T_{\mathrm{SRS}} \rceil)$ capped at $\lfloor n / 2 \rfloor$ (where $T_c = 0.423 / f_D$ for continuous built-in fading, capturing both OLLA memory and channel coherence time). They reflect temporal variability within the measurement stage of one seed, excluding warmup resampling and cross-seed variation.
  - Downward triangles in fixed-MCS waterfall plots mark the **nominal i.i.d. binomial** 95% upper bound ($1 - 0.05^{1/N}$, ~0.58% at $N = 512$); under temporally correlated `continuous` trajectories, the true zero-error upper bound is wider.
- **Standards & references**: [3GPP TS 38.211](https://www.3gpp.org/dynareport/38211.htm) · [TS 38.212](https://www.3gpp.org/dynareport/38212.htm) · [TS 38.213](https://www.3gpp.org/dynareport/38213.htm) · [TS 38.214](https://www.3gpp.org/dynareport/38214.htm) · [TR 38.901](https://www.3gpp.org/dynareport/38901.htm) · [Sionna 2.2 release notes](https://github.com/NVlabs/sionna/releases/tag/v2.2.0).

---

## Citation

If you find this simulator useful in your research, please cite it via GitHub's **Cite this repository** button ([CITATION.cff](CITATION.cff)) or the BibTeX entry below. Released under the [MIT License](LICENSE).

```bibtex
@software{zhang2026nr_pusch_baseline,
  author  = {Zijian Zhang},
  title   = {5G NR PUSCH Link-Level Simulation Baseline},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/zhangzij15/nr-pusch-baseline}
}
```
