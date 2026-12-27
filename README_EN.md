<div align="center">

# 5G NR PUSCH Link-Level Simulation Baseline

**A 3GPP 5G NR uplink PUSCH link-level baseline built on NVIDIA Sionna 2.2 / PyTorch, supporting 32R–256R arrays, TDD closed-loop adaptation, and reproducible paired comparisons.**

[简体中文](README.md) · **English** · [Usage & Configs](docs/usage.md) · [Architecture & Details](docs/architecture.md) · [Repository Index](docs/INDEX.md)

[![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Sionna](https://img.shields.io/badge/Sionna-2.2-76B900)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![3GPP NR](https://img.shields.io/badge/3GPP-NR%20Rel--15%2F16-00529B)](https://www.3gpp.org/dynareport/38211.htm)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

</div>

---

## Visual Showcase

Generated directly on **Sionna 2.2 / PyTorch (CPU)** under `4T64R CDL-C · 48 PRBs (30 kHz) · DSUDD TDD · 6.7 GHz / 3 km/h · continuous CIR (seed=20261112)` ([reproduction commands & parameters (Chinese) →](docs/usage.md#全部-cli-入口与进阶示例)):

<p align="center">
  <img src="docs/figures/thp_vs_snr_ice_rce_continuous.png" alt="PUSCH Throughput vs SNR | SRS and DM-RS ICE vs RCE | Continuous CIR" width="92%">
</p>

*Figure 1: SRS × DM-RS Ideal (ICE) vs. Real (RCE) throughput sweep (240 warmup + 300 eval TBs, 10% target BLER, 95% circular block-bootstrap CIs; full ICE leads full RCE by 0.509 Mbps at −26 dB, and all four curves reach the 15.158 Mbps MCS 28 ceiling from −4 dB).*

<p align="center">
  <img src="docs/figures/bler_waterfall_mcs_table1_continuous.png" alt="NR PUSCH BLER Waterfall | MCS Table 1 | Continuous CIR" width="94%">
</p>

*Figure 2: MCS Table 1 (0–28; QPSK / 16-QAM / 64-QAM) continuous-CIR BLER waterfall (512 TBs/point, 0.25 dB adaptive bisection, noisy SRS + DM-RS LMMSE; 10% BLER knees span −28.09 dB to −5.92 dB monotonically).*

---

## Installation

Pure Python on CPU — no MATLAB or GPU required (**Python >=3.14**, i.e., `3.14` / `3.15`, default `PUSCH_DEVICE=cpu`):

```bash
conda create -n pusch_sionna2 -c conda-forge python=3.14.10 pip -y
conda activate pusch_sionna2
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pusch_baseline --snr=-25,25 --num-tb 4 --batch-size 2  # 5s smoke test (BLER 1 -> 0, THP 0 -> 5.072 Mbps)
```

> For Python 3.15 + full Sionna 2.2.1, CUDA (`PUSCH_DEVICE=cuda`), and threading environment variables, see [docs/usage.md](docs/usage.md#环境与安装细节) *(Chinese)*.

---

## Quick Usage

Run commands from the repository root. Outputs default to timestamped directories under `results/` (PNG/PDF plots, CSV, `summary.json`; use `=` when `--snr` starts with a negative value, e.g. `--snr=-16,-8,0`):

| Workflow | Command | Default Output (`results/`) |
| :--- | :--- | :--- |
| **3-Codebook Comparison** (Full / Partial / Non-coherent) | `python run_uplink.py` | `results/uplink_<UTC>/` |
| **ICE vs. RCE** (4-curve SRS × DM-RS ablation) | `python run_ice_rce.py` | `results/ice_rce_<UTC>/` |
| **MCS Waterfall** (Table 1, MCS 0–28, resumable) | `python run_mcs_waterfall.py` | `results/mcs_waterfall_<UTC>/` |
| **Fixed-Grant / Multi-Seed Aggregation** | `python -m pusch_baseline` · `python aggregate_seeds.py` | `results/pusch_<UTC>/` · `--output-dir` |

```bash
# 1. Paired 3-codebook sweep across independent seeds (auto-computes Student-t 95% CIs)
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seeds 101,102,103 --workers 3
# 2. Switch to 256R canonical single-pol or 8x16 dual-polarized UPA (omitting --snr auto-shifts by array gain)
python run_uplink.py --rx-ant 256 --warmup-tb 30 --num-tb 20
python run_uplink.py --bs-panel 8x16xdual --snr=-26,-18,-10 --warmup-tb 30 --num-tb 20
# 3. Continuous-CIR ICE vs. RCE 4-curve sweep & resumable MCS Table 1 waterfall (use --bank-dir on 128R/256R)
python run_ice_rce.py --snr=-26,-20,-12,-4 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4
python run_mcs_waterfall.py --num-tb 128 --snr-step 0.25 --channel-evolution continuous --workers 8
```

Programmatic Python API (see [docs/usage.md](docs/usage.md) for all 13 configs, 18 CLI flags, and FAQ, and [docs/architecture.md](docs/architecture.md#信道演化csi-预测与外部-cir-接口) for streaming CSI prediction & custom external CIR injection — *guides in Chinese*):

```python
from dataclasses import replace
from pusch_baseline import load_config, simulate
from pusch_baseline.outputs import write_results

cfg = load_config("pusch_baseline/configs/cdl_c_4t64r_codebooks.json")
cfg = replace(cfg, sweep=replace(cfg.sweep, snr_db=(-16.0, -8.0), num_tb_per_snr=40))
write_results("results/custom_run", **simulate(cfg), metric="both")
```

---

## Project Structure

Organized into top-level CLI runners, a flat 24-module `pusch_baseline/` package (7 layers), and focused `docs/` guides — see [docs/INDEX.md](docs/INDEX.md) *(Chinese)* for the complete module, config, and test map:

```text
.
├── run_uplink.py / run_ice_rce.py / run_mcs_waterfall.py  # Main comparison & waterfall CLIs
├── aggregate_seeds.py                                     # Offline multi-seed Student-t 95% CI tool
├── pusch_baseline/                                        # Core package (24 flat .py modules)
│   ├── __main__.py, config.py                             # Single-run CLI, strict JSON & 32R–256R panels
│   ├── continuous_channel.py, srs.py, dmrs_lmmse.py       # Analytic CDL/TDL clock, SRS & DM-RS LMMSE
│   ├── link.py, fast_ldpc.py, low_rate_tb.py              # NR PUSCH PHY, exact TBS/LDPC & low-rate RV0
│   ├── rank_one_detector.py, multi_rank_detector.py       # Rank 1–4 32R–256R LMMSE detection & demapper
│   ├── adaptation.py, olla.py, adaptive_simulation.py     # PRB Gram selection, OLLA & TDD loop engine
│   ├── simulation.py, paired_inputs.py, mcs_waterfall*.py # Pairing, stats, waterfall engine & exports
│   ├── configs/                                           # 13 validated JSON profiles (1T1R–4T256R)
│   └── tests/                                             # 33 unit test files (352 tests) + run_parallel.py
├── docs/                                                  # Usage guide, architecture, index, validation & figures
└── results/                                               # Local simulation outputs (default target, gitignored)
```

---

## Implementation Overview

```mermaid
flowchart LR
  CIR["3GPP Channel<br/>AWGN / TDL / CDL / Custom<br/>per_period & continuous"] --> SRS["Multi-Port SRS<br/>comb-2 + cyclic-shift CDM<br/>RCE & ICE"]
  SRS --> LA["Link Adaptation<br/>Debiased PRB Gram + MI SINR<br/>Rank / TPMI Selection"]
  LA --> TX["Sionna NR PUSCH TX<br/>LDPC / QAM / Codebook<br/>TS 38.214 TBS + Low-Rate RV0"]
  TX --> CH["OFDM Freq-Domain Channel<br/>+ AWGN"]
  CIR --> CH
  CH --> RX["Receiver<br/>DM-RS LMMSE / LS / Perfect<br/>Rank 1-4 Detection + LDPC"]
  RX -->|"ACK/NACK feedback"| MCS["Closed-Loop OLLA<br/>Tracks Target BLER"]
  MCS --> TX
  RX --> OUT["Metrics & Outputs<br/>BLER / Wall-Clock THP / 95% CI<br/>PNG / PDF / CSV / JSON"]
```

- **Continuous Channel & TDD Clock**: `ContinuousCir` analytically evaluates TR 38.901 V16.1 CDL/TDL trajectories in $O(1)$ memory at exact TS 38.211 §5.3.1 normal-CP symbol timestamps across fixed-grant and `DSUDD` TDD slots, with `SoundingChannel` and `channel_model_factory` hooks for CSI prediction and external CIRs.
- **Uplink Sounding & Estimation**: `SrsEstimator` models single-resource 1/2/4-port comb-2 cyclic-shift SRS with common-delay phase-slope compensation before CDM despreading; `DmrsLmmseEstimator` performs Rank 1–4 separable 2D Wiener LMMSE (joint CDM-group FD/TD-OCC separation) alongside LS and perfect CSI.
- **32R–256R Detection & Decoding**: `RankOneDetector` and `MultiRankLmmseDetector` apply diagonal-covariance whitening with an $L \times L$ Gram solve and vectorized Hermitian Jacobi eigensolver in $O(N_{\mathrm{rx}} L^2 + L^3)$ — avoiding $N_{\mathrm{rx}} \times N_{\mathrm{rx}}$ OOM — paired with exact edge-space `FastLDPC5GDecoder` and TS 38.214/38.212 `LowRateTb` RV0 rate matching.
- **Link Adaptation & OLLA**: `adaptation.py` scores candidate precoders on noise-debiased 12-tone PRB Gram matrices with Rank/TPMI selection (precoder folding + optional `--compile-phy` graph mode), while `McsIndexController` tracks target BLER online from ACK/NACK feedback.
- **Paired Comparisons & Statistics**: `paired_inputs.py` replays shared physical CIRs, standardized SRS/PUSCH noise, and payload prefixes per slot; exports circular block-bootstrap / multi-seed Student-t 95% CIs and revision-10 SHA-256-verified resumable waterfall checkpoints.

> For algorithm derivations, physical SNR/power conventions, and the 3GPP standards compliance matrix, see [docs/architecture.md](docs/architecture.md) *(Chinese)*.

---

## Documentation, Tests & Citation

Detailed reference guides under `docs/` are written in Chinese:

| Document | Contents |
| :--- | :--- |
| [docs/usage.md](docs/usage.md) | Python 3.14/3.15 & CUDA/thread setup, all CLI workflows, 18 flags, 13 configs, JSON schema & FAQ |
| [docs/architecture.md](docs/architecture.md) | PHY/SRS/LMMSE/detector algorithms, CSI prediction & external CIR API, SNR/power conventions & 3GPP matrix |
| [docs/INDEX.md](docs/INDEX.md) | Repository path index (task router, 3GPP clause lookup, 7-layer / 24-module map, 13 configs & 33 test files) |
| [docs/sionna2-validation.md](docs/sionna2-validation.md) | Sionna 2.2 / PyTorch migration validation, uplink CDL Doppler ablation & CPU timing benchmarks |

**Unit tests** (33 files / 352 pure-Python tests): `python -B -m pusch_baseline.tests.run_parallel --workers 4`

Released under the [MIT License](LICENSE). Cite via [CITATION.cff](CITATION.cff) or BibTeX:

```bibtex
@software{zhang2026nr_pusch_baseline,
  author  = {Zijian Zhang},
  title   = {5G NR PUSCH Link-Level Simulation Baseline},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/zhangzij15/nr-pusch-baseline}
}
```
