<div align="center">

# 5G NR PUSCH Link-Level Simulation Baseline

**基于 NVIDIA Sionna 2.2 / PyTorch 的 3GPP 5G NR 上行 PUSCH 链路级基线仿真器，支持 32R–256R 多天线阵列、TDD 闭环自适应与可复现对比实验。**

**简体中文** · [English](README_EN.md) · [使用与配置指南](docs/usage.md) · [架构与实现细节](docs/architecture.md) · [仓库路径总索引](docs/INDEX.md)

[![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Sionna](https://img.shields.io/badge/Sionna-2.2-76B900)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![3GPP NR](https://img.shields.io/badge/3GPP-NR%20Rel--15%2F16-00529B)](https://www.3gpp.org/dynareport/38211.htm)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

</div>

---

## 效果示例

以下示例均基于 **Sionna 2.2 / PyTorch（CPU）** 在 `4T64R CDL-C · 48 PRB (30 kHz) · DSUDD TDD · 6.7 GHz / 3 km/h · continuous CIR (seed=20261112)` 下直接生成（[复现命令与参数口径 →](docs/usage.md#全部-cli-入口与进阶示例)）：

<p align="center">
  <img src="docs/figures/thp_vs_snr_ice_rce_continuous.png" alt="PUSCH Throughput vs SNR | SRS and DM-RS ICE vs RCE | Continuous CIR" width="92%">
</p>

*图 1：SRS × DM-RS 理想估计（ICE）与实际估计（RCE）四曲线吞吐量对比（240 预热 + 300 评估块，目标 BLER 10%，含 95% 循环块 Bootstrap 置信区间；−26 dB 处全理想领先全实际 0.509 Mbps，−4 dB 起共同达到 MCS 28 上限 15.158 Mbps）。*

<p align="center">
  <img src="docs/figures/bler_waterfall_mcs_table1_continuous.png" alt="NR PUSCH BLER Waterfall | MCS Table 1 | Continuous CIR" width="94%">
</p>

*图 2：MCS 表 1 全 29 档（QPSK / 16-QAM / 64-QAM）连续信道 BLER 瀑布图（512 TB/点、陡降区 0.25 dB 自适应加密、含噪 SRS + DM-RS LMMSE；10% BLER 拐点从 −28.09 dB 单调分布至 −5.92 dB）。*

---

## 环境安装

纯 Python 运行，无需 MATLAB 或 GPU（要求 **Python 3.14 / 3.15**，即 `>=3.14,<3.16`，默认 `PUSCH_DEVICE=cpu`）：

```bash
conda create -n pusch_sionna2 -c conda-forge python=3.14.10 pip -y
conda activate pusch_sionna2
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pusch_baseline --snr=-25,25 --num-tb 4 --batch-size 2  # 5 秒冒烟（BLER 1 -> 0，THP 0 -> 5.072 Mbps）
```

> Python 3.15 完整版装配、GPU CUDA 切换（`PUSCH_DEVICE=cuda`）及多进程线程环境变量详见 [docs/usage.md](docs/usage.md#环境与安装细节)。

---

## 快速用法

以下入口均在仓库根目录运行，默认写入 `results/<prefix>_<UTC>/`（含 PNG/PDF 图表、CSV 与 `summary.json`；负数 `--snr` 须用等号连接，如 `--snr=-16,-8,0`）：

| 核心工作流 | 命令入口 | 默认输出目录 |
| :--- | :--- | :--- |
| **三码本对比**（Full / Partial / Non-coherent） | `python run_uplink.py` | `results/uplink_<UTC>/` |
| **ICE vs RCE**（SRS × DM-RS 四曲线） | `python run_ice_rce.py` | `results/ice_rce_<UTC>/` |
| **MCS 瀑布图**（表 1 全 29 档，可续跑） | `python run_mcs_waterfall.py` | `results/mcs_waterfall_<UTC>/` |
| **固定授权 / 多种子汇总** | `python -m pusch_baseline` · `python aggregate_seeds.py` | `results/pusch_<UTC>/` · `--output-dir` |

```bash
# 1. 4T64R 连续信道多随机种子三码本对比（自动汇总 Student-t 95% CI）
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seeds 101,102,103 --workers 3
# 2. 切换 256R 单极化或 8x16 双极化阵面（省略 --snr 时按阵列增益自动平移）
python run_uplink.py --rx-ant 256 --warmup-tb 30 --num-tb 20
python run_uplink.py --bs-panel 8x16xdual --snr=-26,-18,-10 --warmup-tb 30 --num-tb 20
# 3. 连续信道 ICE vs RCE 四曲线对比 & MCS 表 1 瀑布图（支持断点续跑与 --bank-dir）
python run_ice_rce.py --snr=-26,-20,-12,-4 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4
python run_mcs_waterfall.py --num-tb 128 --snr-step 0.25 --channel-evolution continuous --workers 8
```

Python 脚本编排示例（全部 13 套配置、18 项 CLI 参数与 FAQ 见 [docs/usage.md](docs/usage.md)；CSI 预测流式导出与自定义外部 CIR 注入见 [docs/architecture.md](docs/architecture.md#信道演化csi-预测与外部-cir-接口)）：

```python
from dataclasses import replace
from pusch_baseline import load_config, simulate
from pusch_baseline.outputs import write_results

cfg = load_config("pusch_baseline/configs/cdl_c_4t64r_codebooks.json")
cfg = replace(cfg, sweep=replace(cfg.sweep, snr_db=(-16.0, -8.0), num_tb_per_snr=40))
write_results("results/custom_run", **simulate(cfg), metric="both")
```

---

## 项目结构

仓库按「顶层实验脚本 + `pusch_baseline/` 24 模块核心包（7 层职责） + 二级文档」组织，完整 24 模块、配置与测试映射见 [docs/INDEX.md](docs/INDEX.md)：

```text
.
├── run_uplink.py / run_ice_rce.py / run_mcs_waterfall.py  # 三大对比与瀑布图 CLI 入口
├── aggregate_seeds.py                                     # 离线多种子汇总（Student-t 95% CI）
├── pusch_baseline/                                        # 核心包（共 24 个 .py 模块，扁平导入契约）
│   ├── __main__.py, config.py                             # 单场景 CLI、严格 JSON 校验与 32R–256R 阵面配置
│   ├── continuous_channel.py, srs.py, dmrs_lmmse.py       # 连续 CDL/TDL 时钟、多端口 SRS 与 DM-RS LMMSE
│   ├── link.py, fast_ldpc.py, low_rate_tb.py              # NR PUSCH 收发链路、精确 TBS/LDPC 与低码率 RV0
│   ├── rank_one_detector.py, multi_rank_detector.py       # Rank 1–4 大阵列无偏 LMMSE 检测与软解调
│   ├── adaptation.py, olla.py, adaptive_simulation.py     # PRB Gram 预编码选择、OLLA 闭环与 TDD 调度引擎
│   ├── simulation.py, paired_inputs.py, mcs_waterfall*.py # 配对对比、统计校验、瀑布图引擎与结果写出
│   ├── configs/                                           # 13 套内置 JSON 场景配置（1T1R–4T256R）
│   └── tests/                                             # 33 个单元测试文件（352 项测试）+ run_parallel.py
├── docs/                                                  # 使用指南、架构细节、路径总索引、迁移报告与示例图
└── results/                                               # 本地仿真输出区（默认写入，已列入 .gitignore）
```

---

## 核心实现方法

```mermaid
flowchart LR
  CIR["3GPP 信道模型<br/>AWGN / TDL / CDL / Custom<br/>每周期独立 & 跨周期连续"] --> SRS["多端口 SRS 探测<br/>comb-2 + 循环移位<br/>实际 RCE / 理想 ICE"]
  SRS --> LA["链路自适应<br/>PRB Gram 去噪偏 + MI SINR<br/>TPMI / Rank 选择"]
  LA --> TX["Sionna NR PUSCH 发射机<br/>LDPC / 扰码 / QAM / 预编码<br/>标准 TBS/BG + 低码率 RV0"]
  TX --> CH["OFDM 频域信道<br/>叠加 AWGN 噪声"]
  CIR --> CH
  CH --> RX["接收机<br/>DM-RS LMMSE / LS / 理想 CSI<br/>Rank 1–4 检测 + LDPC 译码"]
  RX -->|"ACK/NACK 反馈"| MCS["在线外环控速<br/>动态调 MCS / 稳住目标 BLER"]
  MCS --> TX
  RX --> OUT["结果与图表<br/>BLER / 真实吞吐 / 95% 置信区间<br/>PNG / PDF / CSV / JSON"]
```

- **连续信道与 TDD 时序**：`ContinuousCir` 按 38.211 §5.3.1 常规 CP 符号起点解析求值连续 CDL/TDL（$O(1)$ 内存跨周期演化），统一固定授权与 TDD `DSUDD` 时隙相位，并开放 `SoundingChannel` / `channel_model_factory` 扩展接口。
- **上行探测与信道估计**：`SrsEstimator` 实现 1/2/4 端口单资源 comb-2 循环移位 SRS 及公共时延相位斜率补偿 CDM 解扩；`DmrsLmmseEstimator` 实现 Rank 1–4 时频可分离 2D Wiener LMMSE（CDM 组 FD/TD-OCC 联合分离），并支持 LS 与理想 CSI。
- **32R–256R 无偏检测与译码**：单流使用 `RankOneDetector`，Rank 2–4 使用 `MultiRankLmmseDetector`（对角协方差白化 + $L \times L$ Gram / 向量化 Jacobi，复杂度 $O(N_{\mathrm{rx}} L^2 + L^3)$，避免 $N_{\mathrm{rx}} \times N_{\mathrm{rx}}$ 显存爆炸），后端衔接 `FastLDPC5GDecoder` 与按 38.214/38.212 精确修正的 `LowRateTb`。
- **链路自适应与闭环控速**：`adaptation.py` 在 12 子载波 PRB 粒度执行宽带去噪偏 Gram 评分与 Rank/TPMI 选择（预编码折叠复用，可选 `--compile-phy` 图执行）；`McsIndexController` 根据 ACK/NACK 执行在线 OLLA 闭环控速。
- **配对实验与统计校验**：`paired_inputs.py` 按物理时隙共享 CIR、标准化噪声与净荷前缀，自动输出循环块 Bootstrap / 多种子 Student-t 95% 置信区间；MCS 瀑布图支持修订版 10 逐点 SHA-256 校验与亚 dB 断点续跑。

> 算法推导、参考 SNR / 功率物理口径与 3GPP 标准对照矩阵详见 [docs/architecture.md](docs/architecture.md)。

---

## 文档导航与引用

| 文档 | 内容覆盖 |
| :--- | :--- |
| [docs/usage.md](docs/usage.md) | Python 3.14/3.15 与 CUDA/线程安装细节、全部 CLI 示例、18 项参数速查、13 套配置、JSON Schema 与 FAQ |
| [docs/architecture.md](docs/architecture.md) | 物理层算法实现、CSI 预测流与外部 CIR 接口、SNR/功率/统计物理口径、3GPP 标准对照矩阵与测试说明 |
| [docs/INDEX.md](docs/INDEX.md) | 仓库路径总索引（按任务找文件、3GPP 条款速查、24 模块 7 层地图、13 配置与 33 测试文件映射） |
| [docs/sionna2-validation.md](docs/sionna2-validation.md) | Sionna 2.2 / PyTorch 迁移验证报告、上行 CDL 多普勒消融与 CPU 基准计时 |

**单元测试**（33 文件 / 352 项测试，纯 Python）：`python -B -m pusch_baseline.tests.run_parallel --workers 4`

本项目基于 [MIT License](LICENSE) 开源；引用请见 [CITATION.cff](CITATION.cff) 或下方 BibTeX：

```bibtex
@software{zhang2026nr_pusch_baseline,
  author  = {Zijian Zhang},
  title   = {5G NR PUSCH Link-Level Simulation Baseline},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/zhangzij15/nr-pusch-baseline}
}
```
