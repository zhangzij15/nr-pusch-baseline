<div align="center">

# 5G NR PUSCH Link-Level Simulation Baseline

**Pure-Python, single-UE 5G NR CP-OFDM uplink (PUSCH) link-level simulator on NVIDIA Sionna 2.2 and PyTorch 2.15 — ready out of the box with no MATLAB or GPU required.**

[简体中文](README.md) · **English** · [Repository Index](docs/INDEX.md) · [Sionna 2.2 Validation](docs/sionna2-validation.md)

[![CI](https://github.com/zhangzij15/nr-pusch-baseline/actions/workflows/ci.yml/badge.svg)](https://github.com/zhangzij15/nr-pusch-baseline/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.14%20%7C%203.15-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Sionna](https://img.shields.io/badge/Sionna-2.2-76B900)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![3GPP NR](https://img.shields.io/badge/3GPP-NR%20Rel--15%2F16-00529B)](https://www.3gpp.org/dynareport/38211.htm)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

<p>
  <a href="#key-highlights">Highlights</a> •
  <a href="#visual-showcase">Showcase</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#channel-evolution-and-csi-prediction-api">CSI Prediction API</a> •
  <a href="#built-in-configs-and-conventions">Configs &amp; Conventions</a> •
  <a href="#directory-structure">Directory</a> •
  <a href="#running-unit-tests">Tests</a> •
  <a href="#faq">FAQ</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Key Highlights

- **Massive-MIMO Codebook Benchmarking (4T32R–4T256R)**: Evaluate Rel-15/16 full-, partial-, and non-coherent Type-I uplink codebooks across 32R / 64R / 128R / 256R single- and dual-polarized UPA panels (`--rx-ant` / `--bs-panel`).
- **Realistic Pilot-Based Channel Estimation (ICE vs. RCE)**: Compare ideal channel knowledge against noisy single-resource multi-port cyclic-shift comb-2 **SRS** (with delay-slope phase compensation) and Rank 1–4 separable time-frequency **DM-RS LMMSE**, plus LS and perfect CSI.
- **Continuous Mobility & CSI Prediction API**: Toggle between independent `per_period` fading and $O(1)$-memory `continuous` physical trajectories at exact TS 38.211 normal-CP symbol timestamps, or stream paired noisy SRS observations and true PUSCH channels via `SoundingChannel`.
- **Full MCS 0–28 BLER Waterfalls & Online OLLA**: Generate checkpoint-resumable, sub-dB adaptive waterfalls (revision 10) and run closed-loop MCS/OLLA controllers tracking target BLER.
- **Fair Pairing & Statistical Rigor**: Codebook and estimator sweeps share physical CIRs, standardized SRS/PUSCH receiver noise, and common payload prefixes on every physical slot — reporting **95% circular block-bootstrap** throughput intervals (covering OLLA memory and coherence time), paired differences, and multi-seed Student-t aggregates (`--seeds` / `aggregate_seeds.py`).
- **Self-Contained & CI-Verified**: **24** core modules, **13** built-in JSON profiles, and **33** pure-Python unit test files (**346** tests) validated on Python 3.14 and 3.15 in GitHub Actions CI.

---

## Visual Showcase

Both showcase figures evaluate **4T64R CDL-C, 48 PRBs (30 kHz SCS), `DSUDD` TDD, 6.7 GHz, 3 km/h walking speed, Rank-1 full codebook (TPMI 0–27), and `full_power` mode**, generated directly on **Sionna 2.2 / PyTorch** (`sionna-no-rt 2.2.0` + `torch 2.15.0+cpu`, Python 3.14) with **`--channel-evolution continuous`**.

<details>
<summary><b>Sionna 2.2 / PyTorch reproducibility, channel physics, and Waterfall revision 10 notes</b></summary>

- **Random streams**: Sionna 2.2 uses PyTorch random streams — seeds replay identically within the same backend and environment, while cross-backend comparisons require shared channel samples, payloads, and noise.
- **Channel physics**: Built-in channel models explicitly select TR 38.901 V16.1 tables, retain the $\pi / 4$ TDL specular arrival angle, and adopt Sionna 2.2's physically corrected departure-direction uplink CDL Doppler.
- **Waterfall revision 10**: Validates every measurement against its simulation configuration and channel bank. CPU thread counts may change on resume; start a new output directory for unfinished runs from revision 9 or earlier (reuse an existing SNR grid via `--snr-from`).
- **Validation report**: See [Migration validation and CPU measurements (Chinese)](docs/sionna2-validation.md).

</details>

### 1. Ideal (ICE) vs. Real (RCE) Channel Estimation Throughput

<p align="center">
  <img src="docs/figures/thp_vs_snr_ice_rce_continuous.png" alt="PUSCH Throughput vs SNR | SRS and DM-RS ICE vs RCE | Continuous CIR" width="94%">
</p>

<p align="center">
  <em>4T64R CDL-C · 48 PRBs (30 kHz) · DSUDD (5-slot / 2.5 ms SRS) · 6.7 GHz · 3 km/h · continuous CIR · 240 warmup + 300 eval TBs (1,500 slots) · seed=20261112</em>
</p>

> `ICE` assumes ideal channel knowledge, whereas `RCE` performs noisy pilot-based estimation. Combining ideal and real estimation across **SRS (precoder selection)** and **DM-RS (data demodulation)** isolates the throughput cost of each stage.

- **Pilot & CI configuration**: 4 TX ports share one comb-2 SRS resource (4 consecutive repeated symbols, orthogonal cyclic shifts `0/2/4/6`, common-delay phase-slope compensation) sent every `S` slot; separable time-frequency DM-RS LMMSE; 10% target BLER; 95% circular block-bootstrap CIs with 10-SRS-period blocks (25 ms, spanning the ~22.7 ms coherence time).
- **Key takeaway**: At −26 dB, `SRS ICE + DMRS ICE` (2.422 Mbps) leads `SRS RCE + DMRS RCE` (1.913 Mbps) by **0.509 Mbps** — switching only DM-RS to real LMMSE loses **0.317 Mbps**, while switching only SRS loses **0.200 Mbps**. Estimation loss vanishes as SNR rises, with all four curves converging to the exact MCS 28 physical ceiling (**15.158 Mbps**, 37,896 bits / 2.5 ms, zero CI width at 0% BLER) from −4 dB onward.

| Reference SNR | SRS ICE + DMRS ICE | SRS RCE + DMRS ICE | SRS ICE + DMRS RCE | SRS RCE + DMRS RCE |
| :---: | :---: | :---: | :---: | :---: |
| **−26 dB** | 2.422 Mbps *(10.7%)* | 2.222 Mbps *(11.3%)* | 2.105 Mbps *(10.7%)* | 1.913 Mbps *(11.0%)* |
| **−20 dB** | 5.267 Mbps *(10.7%)* | 5.185 Mbps *(10.7%)* | 5.045 Mbps *(11.0%)* | 4.956 Mbps *(11.0%)* |
| **−12 dB** | 10.566 Mbps *(11.0%)* | 10.603 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* |
| **−4 / 0 dB** | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* |

*Italicized percentages denote measured evaluation BLER (10% target); throughput is wall-clock goodput over all TDD slots (`thp_wall_clock_mbps`).*

<details>
<summary><b>Reproduce Figure 1</b></summary>

```bash
python run_ice_rce.py --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --warmup-tb 240 --num-tb 300 --channel-evolution continuous --workers 10
```

Omitting `--snr` sweeps the built-in 10-point grid (−26 to 0 dB). Adjust `--workers` up to your physical CPU core count (and SNR count) without changing numerical results, or pass `--seeds 101,102,103` for multi-drop Student-t 95% CIs. Each SNR group shares one physical channel and noiseless transmit grid across all four ICE/RCE variants while keeping independent receiver and OLLA states.

</details>

### 2. MCS Table 1 (MCS 0–28) BLER Waterfall

<p align="center">
  <img src="docs/figures/bler_waterfall_mcs_table1_continuous.png" alt="NR PUSCH BLER Waterfall | MCS Table 1 | Continuous CIR" width="98%">
</p>

<p align="center">
  <em>4T64R CDL-C · 48 PRBs (30 kHz) · Fixed MCS 0–28 (QPSK / 16-QAM / 64-QAM) · 512 continuous TBs (~1.28 s) · --snr-step 0.25 (446 measured points) · seed=20261112</em>
</p>

- **Estimation & pairing**: Shared continuous channel bank with per-TB-index paired standardized receiver noise and payload prefixes across SNR and MCS, noisy 4-port SRS TPMI selection (every 5 slots), and DM-RS LMMSE. Downward triangles mark the first zero-error point per MCS at the **nominal i.i.d. binomial** 95% upper bound (~0.58%, i.e., $3 / 512$; temporal correlation along a `continuous` trajectory makes the true bound wider).
- **Key takeaway**: All 29 curves span **~22.2 dB** (−28.1 to −5.9 dB) with strictly monotonic 10% BLER knees — MCS 2–28 all reach exact zero errors (max last nonzero BLER 1.2%, median 0.4%), while MCS 0–1 already reach 0.20% (`1/512` errors) at −25 dB (below the 0.8% adaptive tail stop threshold). QPSK MCS 9 (−21.29 dB) and 16-QAM MCS 10 (−21.06 dB) sit **0.23 dB** apart with a smooth modulation transition and no curve inversion.

| Representative MCS | Modulation | TBS (bits) | 10% BLER Reference SNR |
| :---: | :---: | :---: | :---: |
| **MCS 0 / 5 / 9** | QPSK | 1,672 / 5,120 / 9,224 | −28.09 / −24.66 / −21.29 dB |
| **MCS 10 / 16** | 16-QAM | 9,224 / 17,928 | −21.06 / −16.18 dB |
| **MCS 17 / 24 / 28** | 64-QAM | 17,928 / 31,240 / 37,896 | −15.60 / −9.54 / −5.92 dB |

> [!NOTE]
> Both showcase plots come from a single continuous channel realization (`seed=20261112`). For multi-drop ensemble means and between-seed 95% CIs, pass `--seeds` to `run_uplink.py` / `run_ice_rce.py` or combine existing single-seed runs with `aggregate_seeds.py` (see [Scope and Standards](#scope-and-standards)).

<details>
<summary><b>Reproduce Figure 2</b> (checkpoint-resumable; ~2.5–3 h on a 16-core CPU)</summary>

```bash
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16
```

</details>

---

## Installation

Requires **Python 3.14 or 3.15** (`>=3.14,<3.16`). Both supported environments run PUSCH on **Sionna 2.2** and **PyTorch 2.15** and default to CPU (`PUSCH_DEVICE=cpu`).

### Recommended: Python 3.14 + `sionna-no-rt 2.2.0`

```bash
git clone https://github.com/zhangzij15/nr-pusch-baseline.git
cd nr-pusch-baseline
conda create -n pusch_sionna2 -c conda-forge python=3.14.10 pip -y
conda activate pusch_sionna2
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

<details>
<summary><b>Alternative: Python 3.15.2 + full Sionna 2.2.1</b></summary>

Run these commands inside the repository root. Conda supplies the Windows `h5py` binary, while reinstalling NumPy from PyPI bundles OpenBLAS and avoids conflicts between Conda's BLAS DLLs and PyTorch:

```bash
conda create -n pusch_sionna2_py315 -c conda-forge python=3.15.2 h5py=3.16.0 "libblas=*=*openblas" pip -y
conda activate pusch_sionna2_py315
python -m pip install --force-reinstall --no-deps --only-binary=:all: numpy==2.5.5
python -m pip install -e .
```

</details>

> [!TIP]
> **Pure Python — no MATLAB or GPU required.** Every runner automatically configures PyTorch thread pools and BLAS limits from `--workers` to prevent CPU oversubscription, and accepts `--intra-threads` / `--inter-threads` for manual tuning. Run summaries record the backend, device, and library versions; default is `PUSCH_DEVICE=cpu`, while CUDA-enabled PyTorch environments can set `PUSCH_DEVICE=cuda` (or `PUSCH_DEVICE=cuda:0`). Migration tests and CPU timings ran on CPU.

---

## Quick Start

Run all commands from the **repository root** (single-line commands work identically on Linux, macOS, Windows PowerShell, and CMD). Outputs default to fresh UTC-timestamped directories under `./results/` (`results/pusch_<stamp>/`, `results/uplink_<stamp>/`, `results/ice_rce_<stamp>/`, `results/mcs_waterfall_<stamp>/`) and never overwrite prior runs.

| Experiment Goal (Jump) | Entry Point | Outputs | Typical CPU Runtime |
| :--- | :--- | :--- | :---: |
| [Smoke test & config validation](#1-five-second-smoke-test-and-config-check) | `python -m pusch_baseline` *(or `pusch-baseline`)* | BLER/THP curves + CSV / JSON | ~5 s |
| [3-codebook comparison (Full / Partial / Non-coherent)](#2-three-codebook-comparison-and-seed-aggregation) | `python run_uplink.py` | 3-curve plots + paired diffs (supports `--seeds`) | 1–10 min |
| [4-curve SRS / DM-RS ICE vs. RCE sweep](#3-srs-and-dm-rs-ice-vs-rce-sweep) | `python run_ice_rce.py` | 4-curve plots with low-SNR zoom (supports `--seeds`) | 2–10 min |
| [Full MCS Table 1 (0–28) BLER waterfall](#4-mcs-table-1-bler-waterfall) | `python run_mcs_waterfall.py` | 29-curve waterfall (PNG + PDF, resumable) | 30 min–3 h |
| [Aggregate existing seeded runs](#2-three-codebook-comparison-and-seed-aggregation) | `python aggregate_seeds.py` | Between-seed mean plot + Student-t 95% CI + CSV / JSON | <1 s |

> [!NOTE]
> Use `=` whenever `--snr` or `--snr-db` starts with a negative number (e.g., `--snr=-16,-8,0`) so the argument parser does not treat the leading minus sign as a flag.

### 1. Five-Second Smoke Test and Config Check

```bash
# 5-second smoke test (also available as `pusch-baseline` after `pip install -e . --no-deps`)
python -m pusch_baseline --snr=-25,25 --num-tb 4 --batch-size 2

# Validate configs and CLI panel overrides without running a simulation
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --rx-ant 128 --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --bs-panel 8x16xdual --check

# Short single-scenario OLLA trial (auto-fits stability windows)
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --snr=-12 --warmup-tb 30 --num-tb 30
```

Expected output from the 5-second smoke test:

```text
SNR    -25 dB | BLER 1 (4/4) | THP 0.000 Mbps
SNR     25 dB | BLER 0 (0/4) | THP 5.072 Mbps
Saved <repo>/results/pusch_<UTC>
# Writes: BLER_vs_SNR.png, THP_vs_SNR.png, results.csv, summary.json
```

### 2. Three-Codebook Comparison and Seed Aggregation

Using `run_uplink.py` (defaults to [cdl_c_4t64r_codebooks.json](pusch_baseline/configs/cdl_c_4t64r_codebooks.json): 4T64R CDL-C, 48 PRBs, `DSUDD`, Rank 1, 10% target BLER) compares **Full-coherent (TPMI 0–27)**, **Partial + Non-coherent (TPMI 0–11)**, and **Non-coherent (TPMI 0–3)** on identical paired channels:

```bash
# Continuous CIR: single seed vs. multi-seed independent-drop aggregation
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seed 20261112 --workers 3
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seeds 101,102,103 --workers 3

# Switch to 32R / 128R / 256R arrays (default SNR auto-shifts by array gain when --snr is omitted)
python run_uplink.py --config pusch_baseline/configs/cdl_c_4t128r_codebooks.json --warmup-tb 30 --num-tb 20
python run_uplink.py --rx-ant 256 --warmup-tb 30 --num-tb 20
python run_uplink.py --bs-panel 8x16xdual --snr=-26,-18,-10 --warmup-tb 30 --num-tb 20

# Random UE yaw offsets + Rel-15 per-port PA cap
python run_uplink.py --snr=-16,-8,0 --warmup-tb 200 --num-tb 240 --ue-yaw-offsets=0,30,60,90,120,150,180,210,240,270,300,330 --tx-power-mode per_port --workers 3

# Aggregate existing result directories that differ only in channel seed
python aggregate_seeds.py dir_seed1 dir_seed2 dir_seed3 --output-dir results/multi_seed_agg
```

### 3. SRS and DM-RS ICE vs. RCE Sweep

With `run_ice_rce.py`, omitting `--snr` auto-shifts the built-in 10-point grid by RX antenna count (**32R**: −23..+3 dB, **64R**: −26..0 dB, **128R**: −29..−3 dB, **256R**: −32..−6 dB); explicit `--snr` always overrides verbatim:

```bash
# Quick 4-point continuous comparison (~2 min)
python run_ice_rce.py --snr=-26,-20,-12,-4 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4

# 128R array sweep (uses auto-shifted 10-point grid)
python run_ice_rce.py --rx-ant 128 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4
```

### 4. MCS Table 1 BLER Waterfall

- **Adaptive & resumable (`run_mcs_waterfall.py`)**: Saves each completed `(MCS, SNR)` point atomically with adaptive bisection (`--snr-step` in `1 / 0.5 / 0.25 / 0.125` dB). Default CDL grids auto-shift by array gain (**32R**: −33..15 dB, **64R**: −36..12 dB, **128R**: −39..9 dB, **256R**: −42..6 dB).
- **128R / 256R disk-space note (`--bank-dir`)**: Shared channel+noise memmaps grow substantially on large arrays (**~21.1 GB** at 128R and **~42.3 GB / 39.4 GiB** at 256R for 512 TBs / 48 PRBs; the runner prompts whenever estimated usage exceeds 4 GiB) — pass `--bank-dir` to place temporary banks on a spacious drive.

```bash
# Full 29-MCS continuous waterfall (0.25 dB adaptive bisection; Figure 2 command)
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16

# 256R waterfall with dedicated temporary channel-bank directory
python run_mcs_waterfall.py --config pusch_baseline/configs/cdl_c_4t256r_codebooks.json --num-tb 128 --bank-dir D:/scratch --workers 8

# Targeted MCS subset & estimator check (ls / lmmse / perfect)
python run_mcs_waterfall.py --mcs 9,10 --estimator lmmse --snr-db=-25,-23,-21,-19,-17,-15 --num-tb 128 --workers 2 --output-dir results/dmrs_lmmse_check
```

**Match TPMI candidates across entry points:** When `adaptation.rank_tpmi_candidates` is omitted, `simulate()` and `run_uplink.py --single` use only the configured rank and TPMI, whereas `run_ice_rce.py` and `run_mcs_waterfall.py` expand the full set for the selected rank (28 candidates for 4-port Rank 1), and `run_uplink.py` evaluates three codebook subsets by default.

<details>
<summary><b>Full CLI Options Reference &amp; Strict JSON Rules</b></summary>

JSON configs, summaries, and checkpoints support up to 128 nested objects or arrays. The strict reader rejects duplicate keys and numbers outside the finite double-precision range while preserving integer values exactly within that range.

| Option | Scripts | Description |
| :--- | :--- | :--- |
| `--config PATH` | All simulation scripts | JSON scenario profile |
| `--rx-ant INT` | All simulation scripts *(mutually exclusive with `--bs-panel`)* | Override BS RX antenna count (`32/64/128/256` maps to canonical CDL panels; `1–65536` for non-CDL). Auto-shifts default SNR by `-round(10 log10(N_rx / N_ref))` when `--snr`/`--snr-db` is omitted; explicit `--snr` always wins verbatim |
| `--bs-panel SPEC` | All simulation scripts *(mutually exclusive with `--rx-ant`)* | Override CDL BS panel geometry as `ROWSxCOLS[xPOL]` (e.g., `4x8`, `8x16`, `16x16`, `4x4xdual`, `4x8xdual`, `8x8xdual`, `8x16xdual` / `xcross`) |
| `--output-dir PATH` | All scripts *(incl. `aggregate_seeds`)* | Output directory (must be new, except when resuming a waterfall) |
| `--bank-dir PATH` | `run_mcs_waterfall` | Parent directory for temporary shared channel+noise memmaps (default: system temp dir; recommended for 128R/256R high-TB waterfalls — e.g., ~42.3 GB / 39.4 GiB at 256R, 512 TBs, 48 PRBs) |
| `--snr` / `--snr-db` | All simulation scripts | Override SNR list; use `=` for negative leading values (`--snr=-20,-12,-4`) |
| `--num-tb` / `--warmup-tb` | All simulation scripts *(`--warmup-tb` on OLLA-capable scripts)* | Override evaluation / warmup TB counts; auto-fits OLLA stability windows |
| `--channel-evolution` | All three `run_*.py` | `per_period` (independent per SRS period) or `continuous` (single trajectory) |
| `--tx-power-mode` | `run_uplink` / `run_ice_rce` | `full_power` (Rel-16 full power) or `per_port` (Rel-15 per-port power cap) |
| `--ue-yaw-offsets` | `run_uplink` / `run_ice_rce` | Comma-separated CDL UE yaw offsets in degrees |
| `--snr-step` / `--snr-from` | `run_mcs_waterfall` | Adaptive refinement step (`1/0.5/0.25/0.125` dB) or reuse an existing `summary.json` grid |
| `--single` | `run_uplink` | Run a single curve using the config's candidates instead of 3-codebook comparison |
| `--check` | `python -m pusch_baseline` | Validate configuration and overrides, including noise variance range for the selected precision |
| `--seed INT` | All simulation scripts | Override a single random seed |
| `--seeds LIST` | `run_uplink` / `run_ice_rce` | Comma-separated seeds *(mutually exclusive with `--seed`)*; writes each `seed_<id>/` plus `aggregate/` with between-seed means and Student-t 95% CIs |
| `--workers INT` | All three `run_*.py` | Maximum worker processes (uplink & ICE/RCE shard by SNR group; waterfall shards by MCS row) |
| `--intra-threads INT` / `--inter-threads INT` | All three `run_*.py` | Explicitly override per-worker PyTorch intra-op / inter-op thread counts (takes precedence over environment variables) |
| `--compile-phy` | `run_uplink` / `run_ice_rce` / `python -m pusch_baseline` | Optional for adaptive runs: execute PUSCH TX, channel application, RX, and error counting in PyTorch graphs (numerically identical to eager mode) |

</details>

> [!TIP]
> **Lossless Acceleration & Parallel Tuning**:
> - **Built-in sharing & precoder folding**: `run_uplink.py` and `run_ice_rce.py` shard by SNR group to reuse CIRs, prepared SRS observations, and noiseless transmit grids across variants; adaptive Rank-1/2/4 codebook runs fold precoders into the effective channel so all TPMIs share one `PuschLink` and graph per `(estimator, rank, MCS, slot)`; `run_mcs_waterfall.py` computes precoder weights lazily on first demand in full-power grids and shares them across MCS workers.
> - **Optional graph execution (`--compile-phy`)**: Each adaptive link initializes Sionna buffers on first use, then captures the full PHY with the eager backend of `torch.compile` (also available via `simulate(cfg, compile_phy=True)`). Default eager execution avoids capture overhead on short jobs.
> - **Explicit thread control**: All three `run_*.py` runners accept `--intra-threads` and `--inter-threads` to tune CPU utilization for your hardware.

---

## Architecture

```mermaid
flowchart LR
  CIR["3GPP Channel Models<br/>AWGN / TDL / CDL / Custom<br/>per_period & continuous"] --> SRS["Multi-Port SRS Sounding<br/>comb-2 + cyclic-shift CDM<br/>RCE & ICE"]
  SRS --> LA["Link Adaptation<br/>Debiased PRB Gram + MI SINR<br/>TPMI / Rank Selection"]
  LA --> TX["Sionna NR PUSCH TX<br/>LDPC / Scrambling / QAM / Codebook<br/>NR TBS/BG + Low-Rate RV0"]
  TX --> CH["OFDM Freq-Domain Channel<br/>+ AWGN Noise"]
  CIR --> CH
  CH --> RX["Receiver<br/>DM-RS LMMSE / LS / Perfect CSI<br/>Rank 1-4 Detection + LDPC"]
  RX -->|"ACK/NACK feedback"| MCS["Online MCS / OLLA<br/>Tracks Target BLER"]
  MCS --> TX
  RX --> OUT["Metrics & Outputs<br/>BLER / Wall-Clock THP / 95% CI<br/>PNG / PDF / CSV / JSON"]
```

| Subsystem | Core Capability |
| :--- | :--- |
| **Standard NR PUSCH PHY** | Native Sionna 2.2 uplink chain augmented with exact TS 38.214 TBS quantization, TS 38.212 BG1/BG2 selection, and low-rate RV0 rate matching (QPSK–256-QAM, MCS Tables 1–3; MATLAB-verified). |
| **Single Multi-Port Cyclic-Shift SRS** | 1/2/4 TX ports share one comb-2 non-hopping resource via orthogonal cyclic shifts with common-delay phase-slope compensation and debiased 12-tone PRB Gram scoring. |
| **DM-RS LMMSE (Rank 1–4) & Detection** | Separable time-frequency LMMSE with joint CDM-group FD/TD-OCC separation, plus unbiased $O(N_{\mathrm{rx}} L^2 + L^3)$ Rank 1–4 LMMSE detection scaling smoothly from 32R to 256R. |
| **Unified Normal-CP Clock & Continuous CIR** | Exact TS 38.211 §5.3.1 normal-CP symbol timing for built-in CDL/TDL, uniform `14 / slot_duration_s` sampling for custom CIRs, and $O(1)$-memory `ContinuousCir` mobility. |
| **Fair Pairing & Statistical Evaluation** | Shared CIR, standardized SRS/PUSCH noise, and payload prefixes per physical slot; circular block-bootstrap 95% CIs and multi-seed Student-t aggregation. |

<details>
<summary><b>Deep-Dive: PHY, SRS, DM-RS LMMSE, Channel Timing &amp; Statistical Design</b></summary>

- **Standard NR PUSCH PHY**: Builds on Sionna 2.2's native uplink chain (scrambling, QAM, layer mapping, Type-I codebook precoding, DM-RS, 20-iteration LDPC), augmented with exact TS 38.214 §5.1.3.2 TBS quantization, TS 38.212 §6.2.2 explicit LDPC BG1/BG2 selection, and low-rate RV0 rate matching across QPSK–256-QAM and MCS Tables 1/2/3. Full-slot single-layer 48-PRB rows and TBS/BG boundary cases are bit-verified against MATLAB 5G Toolbox `nrTBS` / `nrULSCH`.
- **Single Multi-Port Cyclic-Shift SRS**: Models TS 38.211 §6.4.1.4 and TS 38.214 §6.1.1.1 — 1/2/4 TX ports share one comb-2, `B_SRS = 0`, non-hopping resource across 1/2/4 consecutive repeated symbols via orthogonal cyclic shifts (`0` / `0,4` / `0,2,4,6`), splitting total power equally ($1 / N_{\mathrm{ap}}$ per port). Before block-OCC despreading, a common propagation-delay phase slope is estimated by pooling adjacent-block correlations across RX antennas and ports, de-rotated by a unit-modulus phasor, and restored after interpolation — suppressing inter-port cyclic-shift leakage under large delay spreads while leaving AWGN noise statistics and `error_variance` unchanged. Both ideal (`perfect`) and noisy (`real`) SRS score precoders on 12-tone PRB-averaged Gram matrices (with noise-energy debiasing for real SRS) so RCE converges to ICE in the zero-noise limit.
- **DM-RS LMMSE (Rank 1–4) & Scalable Detection**: Separable time-frequency LMMSE (exponential power-delay profile + Jakes Doppler prior) supports **Ranks 1–4** across Config Types 1/2 and Lengths 1/2, jointly separating FD-OCC / TD-OCC ports inside each CDM group in the summed-covariance eigenbasis without flat-channel leakage, while outputting both channel estimates and error variances alongside LS and perfect CSI. LS despreads using the transmitted DM-RS mask so exact cancellation at the receiver preserves valid pilots. Detection uses unbiased `RankOneDetector` for Rank 1 and `MultiRankLmmseDetector` for Ranks 2–4 (pre-extracted data REs, diagonal-covariance whitening, and $L \times L$ Gram solve in $O(N_{\mathrm{rx}} L^2 + L^3)$, avoiding the $O(N_{\mathrm{rx}}^3)$ memory blowup of `LinearDetector` across 32R–256R arrays).
- **Unified Normal-CP Clock & Continuous Evolution**: Both fixed-grant and adaptive modes evaluate built-in CDL/TDL analytically at exact TS 38.211 §5.3.1 normal-CP symbol start times (independent of PRB count), and sample custom CIRs uniformly at `14 / slot_duration_s`. Alongside independent `per_period` fading, `ContinuousCir` advances one continuous mobile trajectory across warmup and measurement in $O(1)$ memory.
- **Fair Pairing & Confidence Intervals**: Adaptive comparisons share the physical CIR, standardized SRS noise, standardized PUSCH receiver noise, and common payload prefixes per physical slot across codebooks, estimators, and SNRs. Single-seed runs report **95% circular block-bootstrap** throughput CIs and paired differences (block length covering OLLA memory $n^{1/3}$ and continuous-channel coherence time $0.423 / f_D$), while `--seeds` and `aggregate_seeds.py` combine independent channel drops with between-seed means and Student-t 95% CIs.

</details>

---

## Channel Evolution and CSI Prediction API

| Research Extension Goal | Public API / Hook | Module |
| :--- | :--- | :--- |
| **AI / Classical CSI Prediction** | `SoundingChannel`, `sounding_epochs` + `SrsEstimator.estimate_from_pilots` | [adaptive_simulation.py](pusch_baseline/adaptive_simulation.py), [srs.py](pusch_baseline/srs.py) |
| **Custom External CIR (Ray Tracing / DeepMIMO / Measured)** | `channel.kind = "custom"` + `simulate(..., channel_model_factory=...)` | [simulation.py](pusch_baseline/simulation.py), [link.py](pusch_baseline/link.py) |
| **Programmatic Sweeps & Result Export** | `load_config` + `simulate` + `write_results` | [__init__.py](pusch_baseline/__init__.py), [outputs.py](pusch_baseline/outputs.py) |

Switch between independent per-SRS-period fading (`per_period`, default) and a single continuous physical trajectory (`continuous`) via `adaptation.channel_evolution` or `--channel-evolution`:

| Mode | Channel Behavior | Memory | Best For |
| :--- | :--- | :---: | :--- |
| **`per_period`** *(default)* | Draws fresh small-scale fading per SRS period; time-continuous within each period | $O(1)$ | Fast multi-fading averaging across channel realizations |
| **`continuous`** | Advances a single mobile trajectory across warmup and measurement at exact TS 38.211 normal-CP timestamps | $O(1)$ for built-in CDL/TDL | **CSI prediction**, time-varying tracking, mobility studies |

### Streaming Continuous SRS Observations and True PUSCH Channels

Export continuous noisy SRS estimates alongside ground-truth PUSCH frequency responses for CSI prediction research:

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

To plug in external CIR models (e.g., ray tracing or measured datasets), set `channel.kind = "custom"` and pass `channel_model_factory(cfg, resource_grid)` to `simulate()`. The returned callable takes `(batch_size, num_time_steps, sampling_frequency)` and returns complex path gains `a[B, 1, R, 1, T, P, S]` and delays `tau[B, 1, 1, P]` (or per-antenna-pair delays) in seconds. Adaptive links sample custom CIRs uniformly at `14 / slot_duration_s` and cache the trajectory in `continuous` mode.

---

## Built-in Configs and Conventions

### Built-in Profiles (13 Configs)

The package ships with **13** validated JSON profiles under `pusch_baseline/configs/` covering SISO/2×2 smoke baselines (`awgn_siso.json`, `tdl_2x2.json`), fixed-grant 4T32R–4T256R CDL-C references, threshold-adaptive baselines, and the main 4T32R/64R/128R/256R codebook comparison profiles (default: `cdl_c_4t64r_codebooks.json`). All built-in CDL profiles use TR 38.901 element patterns (`38.901`), `0.5λ` horizontal spacing, `1.5λ` vertical spacing, 10° downtilt, and single-pol `"V"`; dual-polarized `±45°` cross-pol panels (`4x4xdual`, `4x8xdual`, `8x8xdual`, `8x16xdual`) can be selected via `--bs-panel` or JSON `channel.bs_panel`.

<details>
<summary><b>All 13 Built-in Scenario Profiles (1T1R / 2T2R and 4T32R / 64R / 128R / 256R)</b></summary>

| Config File | BS Panel (`bs_panel`) / Gain vs. 64R | Default SNR Range & Scenario |
| :--- | :---: | :--- |
| [awgn_siso.json](pusch_baseline/configs/awgn_siso.json) | 1T1R | `−6..6 dB`; AWGN, 24 PRBs, fixed MCS 5 *(default smoke profile)* |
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

</details>

<details>
<summary><b>JSON Config Schema Reference</b> (strict validation; unknown keys are rejected)</summary>

| Section | Key Fields (full schema in [config.py](pusch_baseline/config.py)) |
| :--- | :--- |
| `carrier` | `subcarrier_spacing_khz` (15/30/60/120), `n_size_grid` (contiguous PRBs, 1–275), `cell_id`, `slot_number` |
| `pusch` | `num_antenna_ports` (1/2/4), `rank` (1–4), `precoding` (`codebook`/`non-codebook`), `tpmi`, `mcs_table` (1/2/3), `mcs_index`, `mapping_type` (A/B), `symbol_allocation`, `dmrs` |
| `channel` | `kind` (`awgn`/`tdl`/`cdl`/`custom`), `profile` (A–E), `delay_spread_ns`, `carrier_frequency_ghz`, `ue_speed_kmh`, `estimator` (`lmmse`/`ls`/`perfect`), `normalize`, `ue_panel`, `bs_panel`, `ue_yaw_offsets_deg` |
| `sweep` | `snr_db`, `num_tb_per_snr`, `batch_size` (fixed grant), `seed`, `target_block_errors`, `min_tb_per_snr`, `ul_duty_cycle` |
| `adaptation` | `tdd_pattern` (e.g., `DSUDD`), `srs_period_slots` (minimum gap between TDD soundings in slots), `srs_start_symbol`, `srs_sequence_id`, `srs_estimator` (`real`/`perfect`), `channel_evolution` (`per_period`/`continuous`), `tx_power_mode` (`full_power`/`per_port`), `rank_tpmi_candidates`, `mcs_indices`, `mcs_thresholds_db`, `sinr_margin_db`, `olla` |
| `adaptation.olla` | `control` (`mcs_index`/`sinr_margin`), `mcs_axis` (`ladder`/`index`), `target_bler`, `tolerance`, `warmup_tb`, `window_tb`, `step_mcs`, `max_mcs_spread` |

</details>

### Physical Conventions and Output Integrity

- **Reference SNR excludes BS receive array gain**: Per-RX-antenna noise variance is fixed at $\sigma_n^2 = 10^{-\mathrm{SNR}_{\mathrm{dB}}/10}$, so 32R–256R operating points sit at negative reference SNRs while post-combining SINR stays positive (+3 dB array gain per doubling: ~15 dB at 32R, ~18 dB at 64R, ~21 dB at 128R, ~24 dB at 256R).
- **Power modes**: `full_power` *(default)* normalizes PUSCH precoders to unit total power (Rel-16); `per_port` caps each port at $1 / N_{\mathrm{TX}}$ (Rel-15). SRS always transmits across all $N_{\mathrm{TX}}$ ports at $1 / N_{\mathrm{TX}}$ per active RE.
- **Outputs & verification**: Each run exports high-DPI PNG/PDF plots, CSV tables, and `summary.json` (with slot traces, SHA-256 channel fingerprints when stability checks are enabled, strict multi-seed compatibility checks, and CSV formula-injection escaping).

<details>
<summary><b>Detailed Physical Conventions, Fingerprints &amp; Aggregation Validation</b></summary>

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
- **Outputs & channel fingerprints**: High-DPI plots (`THP_vs_SNR*.png`, `BLER_vs_SNR*.png`, waterfall `.pdf`), CSV tables (`results.csv`, `paired_differences.csv` / `throughput_differences.csv`), and `summary.json` with slot traces. With MCS stability checks enabled, adaptive runs also record separate warmup and measurement SHA-256 fingerprints covering the estimator's noiseless SRS observations and every antenna, OFDM symbol, and subcarrier of each PUSCH slot response. Check `channel_fingerprint_definition` when comparing releases (earlier versions sampled only the first subcarrier of the first OFDM symbol in each PUSCH slot).
- **Seed-aggregation & pairing checks**: Seed aggregation checks the SNR grid, TB counts, error counts, BLER, and throughput. Fixed-budget runs must complete all configured TBs; early stops must meet both the minimum TB count and the error target; archived reanalyses with an explicit measurement window can only be combined with runs using that same window. Within each seed, paired variants must share the measurement start slot, runtime environment, and physical channel settings, and runs using the same SRS estimator must agree on any recorded channel fingerprints. Both serial and parallel `--seeds` runs validate the aggregate before writing per-seed results.
- **CSV safety**: CSV exports prefix formula-like text labels with an apostrophe while keeping negative measurements numeric. Read `summary.json` for original labels.

</details>

---

## Directory Structure

For task-to-file routing, the 7-layer module map, all 13 config matrices, all 33 test files grouped across 5 domains (346 tests), default CLI output paths, and the local results layout, see **[docs/INDEX.md](docs/INDEX.md)** (Chinese; local experiment archive index at `results/INDEX.md`).

<details>
<summary><b>Full Repository Directory Tree</b> (5 CLI entry points, 24 core modules, 13 configs, 33 test files)</summary>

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
    └── tests/                    # 33 pure-Python unit test files (346 tests) + parallel runner run_parallel.py
```

</details>

---

## Running Unit Tests

All **33 pure-Python unit test files (346 tests)** run without MATLAB or a GPU and execute automatically on every push via GitHub Actions CI:

```bash
# Multi-process parallel runner (recommended; works from any working directory)
python -B -m pusch_baseline.tests.run_parallel --workers 4

# Serial runner matching GitHub Actions CI (run from repository root)
python -B -m unittest discover -s pusch_baseline/tests -v
```

<details>
<summary><b>Unit Test Suite Coverage (33 files, 346 tests)</b></summary>

- **SRS & Channel Timing**: Multi-port cyclic-shift SRS orthogonality, common-delay slope compensation (suppressing high-delay-spread inter-port leakage), cross-SNR observation reuse, unified TS 38.211 normal-CP symbol timing across fixed-grant and adaptive modes, and `ContinuousCir` trajectories.
- **Estimation, Coding & Detection**: Rank 1–4 DM-RS LMMSE dense-posterior parity, Rank 1–4 LMMSE detection (32R–256R), NR TBS / BG1-BG2 / low-rate RV0 bit-level MATLAB parity, codebook precoder folding, and `--compile-phy` PyTorch graph parity.
- **TDD Scheduling, OLLA & Statistics**: Cross-stage TDD phase continuity and complete-period wall-clock accounting, slot-keyed PUSCH noise and payload pairing, online OLLA and 3-window stability (including continuous-mode drift-gate adaptation and warmup ramp-up headroom), circular block-bootstrap CIs (with coherence-time block sizing), and multi-seed aggregation (`--seeds` / `aggregate_seeds.py`).
- **Waterfalls, CLI & Runtime**: Sub-dB waterfall cross-MCS noise pairing, batch-size invariance, short-grant slicing, lazy weight sharing, revision-10 checkpoint validation/resume, explicit PyTorch thread overrides, and shared-CIR ICE/RCE outputs.

</details>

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

Yes. `run_mcs_waterfall.py` saves each completed `(MCS, SNR)` point atomically under `mcs_checkpoints/`. For revision 10 runs, repeat the command with the same `--output-dir` and simulation parameters (worker and thread counts may change). The script replays the sampling decisions to verify each curve, can rebuild a damaged row from intact point files, and stops while preserving original records if verification fails.

The Python API `simulate_mcs_curve()` accepts unchanged `completed_points` from the same configuration and channel bank, including `checkpoint_sha256`. Fixed `snr_points` must be distinct. For banks with a recorded `slot_sha256`, both new and resumed measurements verify the order of frame and absolute slot indices. The checkpoint directory and its per-MCS subdirectories must be ordinary directories without symlinks or Windows junctions.

Remeasure points when changing receivers, seeds, or banks. Older summaries remain readable — pass `--snr-from` to reuse their SNR grid in a new directory.

</details>

<details>
<summary><b>Q4: How do I evaluate my own CSI prediction or channel model?</b></summary>

- **CSI prediction**: Enable `adaptation.channel_evolution = "continuous"` and use `SoundingChannel` (see [Channel Evolution and CSI Prediction API](#channel-evolution-and-csi-prediction-api)) to stream noisy SRS estimates and future ground-truth PUSCH channels at exact OFDM symbol timestamps.
- **Custom channel model**: Set `channel.kind = "custom"` and pass `channel_model_factory` to `simulate()`, supported in both `per_period` and `continuous` modes.

</details>

---

## Scope and Standards

| PHY Stage | 3GPP Spec & Clause | Implemented | Out of Scope / Notes |
| :--- | :--- | :--- | :--- |
| **Waveform, CP Clock & Pilots** | [TS 38.211](https://www.3gpp.org/dynareport/38211.htm) (§5.3.1, §6.4.1.1, §6.4.1.4) | CP-OFDM, exact normal-CP symbol timestamps, Mapping Type A/B (from symbol 0), DM-RS (Config Types 1/2, Lengths 1/2, Ranks 1–4), single-resource multi-port comb-2 cyclic-shift SRS (`B_SRS = 0`, 1/2/4 repeated symbols) | No DFT-s-OFDM, extended CP, frequency hopping, or §6.4.1.4.4 SRS slot-offset periodicity |
| **Channel Coding & Rate Matching** | [TS 38.212](https://www.3gpp.org/dynareport/38212.htm) (§5.4.2.1, §6.2.2) | Explicit `(TBS, target_coderate)` LDPC BG1/BG2 selection, 20-iteration exact boxplus-phi LDPC decoding, extended low-rate RV0 rate matching (MATLAB `nrULSCH`-verified) | First-transmission RV0 goodput only; no HARQ soft combining or UCI multiplexing |
| **Power Scaling & Link Control** | [TS 38.213](https://www.3gpp.org/dynareport/38213.htm) | Unit total active-RE SRS across all $N_{\mathrm{TX}}$ ports ($1 / N_{\mathrm{TX}}$ per port; comb-2 ~3 dB conservative vs. equal-symbol-power convention); closed-loop MCS/OLLA tracking target BLER | No closed-loop TPC commands or scheduling/processing delay ($K_2 / N_2$) |
| **TBS, MCS Tables & Precoding** | [TS 38.214](https://www.3gpp.org/dynareport/38214.htm) (§5.1.3.2, §6.1.1.1) | Exact fractional-$N_{\mathrm{info}}$ round-half-up TBS quantization (MATLAB `nrTBS`-verified), MCS Tables 1/2/3 (QPSK–256-QAM), Rel-15/16 Type-I codebooks (`full_power` / `per_port`) | Single-UE contiguous PRB allocation (1 TB per scheduled slot); no Rel-16 Mode 1/2 extensions or MU-MIMO |
| **Channel & Antenna Models** | [TR 38.901](https://www.3gpp.org/dynareport/38901.htm) (V16.1) | Explicit V16.1 CDL-A–E and TDL-A–E tables, `38.901` element patterns, single- and dual-pol UPA panels (32R–256R), Sionna 2.2 departure-direction uplink CDL Doppler, $\pi / 4$ TDL specular angle | Small-scale fading only; no large-scale pathloss/shadowing or RF impairments |

- **Statistical notes**:
  - **Multi-seed drops**: In `continuous` mode, each run evaluates one mobile trajectory fixed by `sweep.seed`. For multi-drop ensemble means and cross-seed CIs, pass `--seeds` (e.g., `--seeds 101,102,103`) to `run_uplink.py` / `run_ice_rce.py`, or run `aggregate_seeds.py` across result directories differing only in seed (reporting between-seed mean, std, Student-t 95% CI, pooled BLER, and paired differences).
  - **Within-seed block bootstrap**: 95% throughput CIs use a **circular block bootstrap** over SRS periods with block length $\max(\mathrm{round}(n^{1/3}), \lceil T_c / T_{\mathrm{SRS}} \rceil)$ capped at $\lfloor n / 2 \rfloor$ (where $T_c = 0.423 / f_D$ for continuous built-in fading, capturing both OLLA memory and channel coherence time). They reflect temporal variability within the measurement stage of one seed, excluding warmup resampling and cross-seed variation.
  - **Waterfall zero-error markers**: Downward triangles mark the **nominal i.i.d. binomial** 95% upper bound ($1 - 0.05^{1/N}$, ~0.58% at $N = 512$); under temporally correlated `continuous` trajectories, the true zero-error upper bound is wider.
- **Reference platform**: [Sionna 2.2 release notes](https://github.com/NVlabs/sionna/releases/tag/v2.2.0).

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
