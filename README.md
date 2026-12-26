<div align="center">

# 5G NR PUSCH Link-Level Simulation Baseline

**基于 NVIDIA Sionna 2.2 与 PyTorch 2.15 的纯 Python 5G NR CP-OFDM 上行（PUSCH）链路级仿真基线——开箱即用，无需 MATLAB 或 GPU**

**简体中文** · [English](README_EN.md) · [仓库路径总索引](docs/INDEX.md) · [Sionna 2.2 迁移报告](docs/sionna2-validation.md)

[![CI](https://github.com/zhangzij15/nr-pusch-baseline/actions/workflows/ci.yml/badge.svg)](https://github.com/zhangzij15/nr-pusch-baseline/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.14%20%7C%203.15-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Sionna](https://img.shields.io/badge/Sionna-2.2-76B900)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![3GPP NR](https://img.shields.io/badge/3GPP-NR%20Rel--15%2F16-00529B)](https://www.3gpp.org/dynareport/38211.htm)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

<p>
  <a href="#核心亮点">核心亮点</a> •
  <a href="#仿真效果示例">仿真效果示例</a> •
  <a href="#环境安装">环境安装</a> •
  <a href="#快速上手">快速上手</a> •
  <a href="#系统架构">系统架构</a> •
  <a href="#信道演化与预测接口">信道预测接口</a> •
  <a href="#内置配置与物理口径">配置与口径</a> •
  <a href="#目录结构">目录结构</a> •
  <a href="#单元测试">单元测试</a> •
  <a href="#常见问题">常见问题</a> •
  <a href="#引用">引用</a>
</p>

</div>

---

## 核心亮点

- **大规模阵面上行码本基准（4T32R–4T256R）**：覆盖 Rel-15/16 全相干、部分相干与非相干 Type-I 上行码本，原生支持 32R / 64R / 128R / 256R 单/双极化 UPA 阵面（`--rx-ant` / `--bs-panel` 一键切换，默认 SNR 按阵列增益自动平移）。
- **导频实际估计 vs 理想信道（ICE vs RCE）**：在同一物理信道上对比理想 CSI 与含噪单资源多端口循环移位 comb-2 **SRS**（含公共时延相位斜率补偿）以及 Rank 1–4 时频可分离 **DM-RS LMMSE**、LS 估计器。
- **连续移动信道与 CSI 预测接口**：支持每周期独立（`per_period`）与 $O(1)$ 内存跨周期连续轨迹（`continuous`，按 TS 38.211 常规 CP 符号时钟解析采样），提供 `SoundingChannel` 流式导出含噪 SRS 观测与真实 PUSCH 信道，并支持接入自定义外部 CIR。
- **全表 MCS 0–28 BLER 瀑布图与在线 OLLA**：内置可断点续跑、支持亚 dB 自适应二分加密的 MCS 瀑布图（修订版 10）与追踪目标 BLER 的闭环外环控速（OLLA）。
- **公平同槽配对与严谨统计评估**：码本与估计器对比按物理时隙共享 CIR、标准化 SRS/PUSCH 接收噪声及净荷比特前缀，自动输出兼顾 OLLA 记忆与相干时间的 **95% 循环块 Bootstrap** 吞吐量置信区间、配对差值，并支持 `--seeds` / `aggregate_seeds.py` 多随机种子 Student-t 95% CI 聚合。
- **纯 Python 工程化交付与 CI 验证**：包含 **24 个核心模块**、**13 套内置 JSON 配置**与 **33 个纯 Python 单元测试文件（346 项测试）**，在 Python 3.14 / 3.15（Python >= 3.14）与 GitHub Actions CI 上持续回归验证。

---

## 仿真效果示例

以下两组示例均基于 **Sionna 2.2 / PyTorch**（`sionna-no-rt 2.2.0` + `torch 2.15.0+cpu`，Python 3.14）直接生成，开启跨周期连续移动信道（`--channel-evolution continuous`，单条轨迹 `seed=20261112`，详见[Sionna 2.2 迁移报告](docs/sionna2-validation.md)）。

<details>
<summary><b>展开：Sionna 2.2 / PyTorch 复现性、物理信道口径与瀑布图修订版 10 说明</b></summary>

- **随机数流与跨后端对照**：Sionna 2.2 使用 PyTorch 随机数流，相同种子可在同一后端与环境中精确重放；跨后端对照需共享实际信道、发送比特和接收噪声。
- **3GPP 物理信道口径**：内置信道显式选用 TR 38.901 V16.1 参数表并保留 TDL 直达径的 $\pi/4$ 入射角，同时沿用 Sionna 2.2 按移动发射端离开方向计算上行 CDL 多普勒的物理修正。
- **瀑布图修订版 10**：逐点校验仿真配置、信道库与测量值，支持更换 CPU 线程数后续跑。修订版 9 及更早的未完成任务请使用新输出目录，可通过 `--snr-from` 复用原有采样网格。

</details>

### 1. 理想信道估计（ICE）vs 实际信道估计（RCE）吞吐量对比

<p align="center">
  <img src="docs/figures/thp_vs_snr_ice_rce_continuous.png" alt="PUSCH Throughput vs SNR | SRS and DM-RS ICE vs RCE | Continuous CIR" width="94%">
</p>

**仿真参数**：`4T64R CDL-C` · `48 PRB (30 kHz)` · `DSUDD TDD` · `6.7 GHz / 3 km/h` · `Rank-1 TPMI 0–27 (full_power)` · `continuous CIR (seed=20261112)`

> `ICE` 表示理想信道已知，`RCE` 表示基于导频的实际信道估计。四条曲线组合 **SRS（预编码选择）** 与 **DM-RS（数据解调）** 的理想/实际估计方式，定量拆解两阶段的导频估计开销。

- **链路配置**：4 端口共用 1 个 comb-2 SRS 资源（4 连续重复符号、正交循环移位 `0/2/4/6`，含公共时延相位斜率补偿），每 `S` 时隙发送一次（周期 5 时隙 = 2.5 ms）；接收端采用时频可分离 DM-RS LMMSE，外环控速目标 BLER 为 10%。整条轨迹含 240 预热 + 300 评估块（完整计入 300 个 `DSUDD` 周期共 1,500 时隙），误差棒为块长 10 个 SRS 周期（25 ms，覆盖 6.7 GHz / 3 km/h 下约 22.7 ms 相干时间）的 95% 循环块 Bootstrap 置信区间。
- **主要现象**：在 −26 dB 处，全理想估计（2.422 Mbps）领先全实际估计（1.913 Mbps）**0.509 Mbps**；仅将 DM-RS 切换为实际 LMMSE 下降 **0.317 Mbps**，仅将 SRS 切换为实际估计下降 **0.200 Mbps**。随信噪比升高估计误差逐步收敛，自 −4 dB 起四条曲线共同达到 MCS 28 理论物理上限（**15.158 Mbps**，37,896 bit / 2.5 ms，零错块区间宽为 0）。

| 参考 SNR | SRS ICE + DMRS ICE | SRS RCE + DMRS ICE | SRS ICE + DMRS RCE | SRS RCE + DMRS RCE |
| :---: | :---: | :---: | :---: | :---: |
| **−26 dB** | 2.422 Mbps *(10.7%)* | 2.222 Mbps *(11.3%)* | 2.105 Mbps *(10.7%)* | 1.913 Mbps *(11.0%)* |
| **−20 dB** | 5.267 Mbps *(10.7%)* | 5.185 Mbps *(10.7%)* | 5.045 Mbps *(11.0%)* | 4.956 Mbps *(11.0%)* |
| **−12 dB** | 10.566 Mbps *(11.0%)* | 10.603 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* |
| **−4 / 0 dB** | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* |

*括号内斜体百分比为实测评估 BLER（外环目标 10%）；吞吐量为计入全部 TDD 时隙的真实吞吐量（`thp_wall_clock_mbps`）。*

<details>
<summary><b>展开：复现示例图 1 的完整命令</b></summary>

```bash
python run_ice_rce.py --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --warmup-tb 240 --num-tb 300 --channel-evolution continuous --workers 10
```

省略 `--snr` 时默认扫描内置 10 个信噪比点（−26 至 0 dB）；可按本机物理 CPU 核数调整 `--workers`（不超过 SNR 点数，不影响最终数值），或传入 `--seeds 101,102,103` 自动运行多条独立移动轨迹并输出跨场景 Student-t 95% 置信区间汇总。四种 ICE/RCE 组合按 SNR 分组在同一进程内共享物理信道与无噪发射信号，并各自维护独立的接收机与 OLLA 状态。

</details>

### 2. MCS 表 1 全档位（MCS 0–28）BLER 瀑布图

<p align="center">
  <img src="docs/figures/bler_waterfall_mcs_table1_continuous.png" alt="NR PUSCH BLER Waterfall | MCS Table 1 | Continuous CIR" width="98%">
</p>

**仿真参数**：`4T64R CDL-C` · `48 PRB (30 kHz)` · `DSUDD TDD` · `6.7 GHz / 3 km/h` · `512 TBs (~1.28 s)` · `--snr-step 0.25` · `continuous CIR (seed=20261112)`

- **链路配置**：固定 MCS 0–28（QPSK / 16-QAM / 64-QAM），在共享连续信道库上每点评估 **512 个连续传输块**，跨 SNR 与跨 MCS 按物理传输块索引配对标准化接收噪声与净荷前缀，陡降区间自动二分加密至 `0.25 dB` 步长（**共实测 446 点**）。预编码由含噪 4 端口 SRS（每 5 时隙一次）选出，解调采用 DM-RS LMMSE。倒三角标注各曲线首次「零错块」位置（独立同分布二项假设下的名义 95% 置信上界约 0.58%，即 $3 / 512$；连续轨迹存在时间相关性，真实统计上界更宽）。
- **主要现象**：29 条曲线从 −28.1 dB 平滑排布至 −5.9 dB，总跨度约 **22.2 dB**，10% BLER 拐点随 MCS 严格单调递增。MCS 2–28 全部收敛至零错块（零错块前最后非零误块率最高 1.2%、中位数 0.4%），MCS 0 与 MCS 1 在 −25 dB 已降至 0.20%（`1/512` 错块，低于 0.8% 自适应尾端停机阈值）。QPSK 顶档（MCS 9，−21.29 dB）与 16-QAM 起步档（MCS 10，−21.06 dB）仅相隔 **0.23 dB**，调制边界过渡平滑、无曲线倒挂。

| 代表档位 | 调制方式 | 传输块大小 (bits) | 10% BLER 对应参考 SNR |
| :---: | :---: | :---: | :---: |
| **MCS 0 / 5 / 9** | QPSK | 1,672 / 5,120 / 9,224 | −28.09 / −24.66 / −21.29 dB |
| **MCS 10 / 16** | 16-QAM | 9,224 / 17,928 | −21.06 / −16.18 dB |
| **MCS 17 / 24 / 28** | 64-QAM | 17,928 / 31,240 / 37,896 | −15.60 / −9.54 / −5.92 dB |

> [!NOTE]
> 以上两张示例图均基于 `seed=20261112` 的单条连续移动信道轨迹。如需多场景统计均值与跨场景置信区间，可在 `run_uplink.py` / `run_ice_rce.py` 中传入 `--seeds`，或使用 `aggregate_seeds.py` 汇总已有的不同种子目录（详见[建模范围与参考标准](#建模范围与参考标准)）。

<details>
<summary><b>展开：复现示例图 2 的完整命令</b>（支持断点续跑，16 核 CPU 约 2.5–3 小时）</summary>

```bash
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16
```

</details>

---

## 环境安装

需要 **Python 3.14 或 3.15**（`>=3.14,<3.16`）。两种支持的环境均以 **Sionna 2.2 + PyTorch 2.15** 运行 PUSCH，默认使用 CPU（`PUSCH_DEVICE=cpu`）。

### 推荐：Python 3.14 + 免射线追踪版 `sionna-no-rt 2.2.0`

```bash
git clone https://github.com/zhangzij15/nr-pusch-baseline.git
cd nr-pusch-baseline
conda create -n pusch_sionna2 -c conda-forge python=3.14.10 pip -y
conda activate pusch_sionna2
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

<details>
<summary><b>备选：Python 3.15.2 + 完整版 Sionna 2.2.1</b>（含 Windows OpenBLAS 兼容说明）</summary>

在仓库根目录执行以下命令。Windows 的 `h5py` 由 conda-forge 提供，同时使用 PyPI 的 NumPy wheel（自带 OpenBLAS），避免 Conda 的 BLAS DLL 与 PyTorch 冲突：

```bash
conda create -n pusch_sionna2_py315 -c conda-forge python=3.15.2 h5py=3.16.0 "libblas=*=*openblas" pip -y
conda activate pusch_sionna2_py315
python -m pip install --force-reinstall --no-deps --only-binary=:all: numpy==2.5.5
python -m pip install -e .
```

</details>

> [!TIP]
> **100% 纯 Python 运行，无需 MATLAB 或 GPU。** 所有入口脚本会根据 `--workers` 自动配置 PyTorch 线程池与 BLAS 单线程环境变量，防止多进程争抢核心，并支持 `--intra-threads` / `--inter-threads` 显式微调。运行摘要会自动记录后端、设备与库版本；默认 `PUSCH_DEVICE=cpu`，已安装 CUDA 版 PyTorch 的环境可设 `PUSCH_DEVICE=cuda`（或 `PUSCH_DEVICE=cuda:0`）。本次迁移回归与计时均在 CPU 上完成。

---

## 快速上手

以下命令均在**仓库根目录**执行，统一写成单行，Linux / macOS / Windows PowerShell / CMD 均可直接复制。每次运行默认在 `./results/` 下新建带 UTC 时间戳的独立目录（`results/pusch_<UTC>/`、`results/uplink_<UTC>/`、`results/ice_rce_<UTC>/`、`results/mcs_waterfall_<UTC>/`），**不会覆盖历史结果**。

| 实验目标 | CLI 入口（点击跳转） | 主要产物 | 参考耗时（多核 CPU） |
| :--- | :--- | :--- | :---: |
| 环境冒烟 / 单场景仿真 / 配置校验 | [`python -m pusch_baseline`](#1-环境冒烟与配置校验) *(或 `pusch-baseline`)* | BLER / 吞吐曲线 + CSV / JSON | ~5 秒 |
| 三套上行码本对比（Full / Partial / Non-coherent） | [`python run_uplink.py`](#2-三组上行码本对比与多种子汇总) | 三码本对比图 + 配对差值表（支持 `--seeds`） | 1–10 分钟 |
| SRS / DM-RS 理想 vs 实际估计（4 曲线） | [`python run_ice_rce.py`](#3-ice-vs-rce-四曲线对比) | 含低 SNR 放大图的 4 曲线对比图（支持 `--seeds`） | 2–10 分钟 |
| MCS 表 1 全 29 档 BLER 瀑布图 | [`python run_mcs_waterfall.py`](#4-mcs-表-1-全档位-bler-瀑布图) | 29 曲线瀑布图（PNG + PDF，可断点续跑） | 30 分钟–3 小时 |
| 离线汇总已有多种子目录 | [`python aggregate_seeds.py`](#2-三组上行码本对比与多种子汇总) | 跨场景均值图 + Student-t 95% CI + CSV / JSON | <1 秒 |

> [!NOTE]
> 当 `--snr` 或 `--snr-db` 的首个数值为负数时，务必使用等号连接（例如 `--snr=-16,-8,0`），避免命令行解析器将负号误判为新选项。

### 1. 环境冒烟与配置校验

使用 `python -m pusch_baseline`（或已安装入口 `pusch-baseline`）完成 5 秒冒烟验证、配置预检或单场景运行：

```bash
# 5 秒环境冒烟测试（pip install -e . --no-deps 后也可直接运行 `pusch-baseline`）
python -m pusch_baseline --snr=-25,25 --num-tb 4 --batch-size 2

# 仅校验配置与 CLI 阵面覆盖，不执行仿真
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --rx-ant 128 --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --bs-panel 8x16xdual --check

# TDL 2T2R 双流（仅画吞吐）/ TDD DSUDD 门限自适应 / 长 OLLA 配置快速试跑（自动收缩三窗口）
python -m pusch_baseline --config pusch_baseline/configs/tdl_2x2.json --metric thp
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r_dsudd.json --snr=0 --num-tb 5
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --snr=-12 --warmup-tb 30 --num-tb 30
```

冒烟测试预期输出（确认 BLER 从 `1` 收敛至 `0` 且目录生成 4 份产物）：

```text
SNR    -25 dB | BLER 1 (4/4) | THP 0.000 Mbps
SNR     25 dB | BLER 0 (0/4) | THP 5.072 Mbps
Saved .../results/pusch_<UTC>
# 产物：BLER_vs_SNR.png, THP_vs_SNR.png, results.csv, summary.json
```

### 2. 三组上行码本对比与多种子汇总

`run_uplink.py` 默认加载 [cdl_c_4t64r_codebooks.json](pusch_baseline/configs/cdl_c_4t64r_codebooks.json)（4T64R CDL-C、48 PRB、`DSUDD`、单流、目标 BLER 10%），在完全配对的信道上同步对比 **全相干码本（TPMI 0–27）**、**部分 + 非相干（TPMI 0–11）** 与 **仅非相干（TPMI 0–3）**，并可配合 `aggregate_seeds.py` 离线汇总历史多种子目录：

```bash
# 快速试跑 & 默认配置并行（可改 --seed 切换场景）
python run_uplink.py --snr=-16,-8,0 --warmup-tb 30 --num-tb 20
python run_uplink.py --workers 4 --seed 20261112

# 跨周期连续信道：单种子 vs 多随机种子自动汇总（输出 seed_<id>/ 与 aggregate/）
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seed 20261112 --workers 3
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seeds 101,102,103 --workers 3

# 切换 32R / 128R / 256R 基站接收阵面（省略 --snr 时按阵列增益自动平移参考 SNR）
python run_uplink.py --config pusch_baseline/configs/cdl_c_4t128r_codebooks.json --warmup-tb 30 --num-tb 20
python run_uplink.py --rx-ant 256 --warmup-tb 30 --num-tb 20
python run_uplink.py --bs-panel 8x16xdual --snr=-26,-18,-10 --warmup-tb 30 --num-tb 20

# 进阶：随机终端朝向 + Rel-15 单端口功率上限（per_port）
python run_uplink.py --snr=-16,-8,0 --warmup-tb 200 --num-tb 240 --ue-yaw-offsets=0,30,60,90,120,150,180,210,240,270,300,330 --tx-power-mode per_port --workers 3

# 离线汇总仅 seed 不同的历史结果目录（兼容 run_uplink / run_ice_rce / python -m pusch_baseline）
python aggregate_seeds.py dir_seed1 dir_seed2 dir_seed3 --output-dir results/multi_seed_agg
```

### 3. ICE vs RCE 四曲线对比

`run_ice_rce.py` 同步对比 SRS × DM-RS 的四种理想/实际信道估计组合。省略 `--snr` 时，内置 10 点参考网格按 CDL 接收天线数自动按阵列增益平移（**32R**：`−23..+3 dB`、**64R**：`−26, −24, −22, −20, −16, −12, −8, −6, −4, 0 dB`、**128R**：`−29..−3 dB`、**256R**：`−32..−6 dB`）；显式传入 `--snr` 时始终原样生效：

```bash
# 快速运行（连续信道，约 2 分钟）& 切换 128R 阵面（自动平移 10 点 SNR 网格）
python run_ice_rce.py --snr=-26,-20,-12,-4 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4
python run_ice_rce.py --rx-ant 128 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4

# 完整 10 点高精度扫频（示例图 1 参数）
python run_ice_rce.py --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --warmup-tb 240 --num-tb 300 --channel-evolution continuous --workers 10
```

### 4. MCS 表 1 全档位 BLER 瀑布图

`run_mcs_waterfall.py` 支持逐点断点续跑（相同 `--output-dir` 与参数重跑即可续算）及 `--snr-step`（`1` / `0.5` / `0.25` / `0.125` dB）陡降区间自动二分加密；省略 `--snr-db` 与 `--snr-from` 时按基站接收天线数自动对齐默认网格（**32R**：`−33..15 dB`、**64R**：`−36..12 dB`、**128R**：`−39..9 dB`、**256R**：`−42..6 dB`）。

- **大阵面磁盘空间提示**：48 PRB、512 TB 下共享信道/噪声 memmap 在 128R 约需 **21.1 GB**、256R 约需 **42.3 GB（39.4 GiB）**（超过 4 GiB 时脚本会主动提示），建议使用 `--bank-dir` 将临时信道库指向空间充裕的磁盘分区。

```bash
# 快速 29 档瀑布图（1 dB 步长）& 高精度平滑瀑布图（示例图 2 命令，16 核约 2.5–3 小时）
python run_mcs_waterfall.py --num-tb 128 --channel-evolution continuous --workers 8
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16

# 256R 阵面瀑布图并指定临时信道库目录（避免占用系统盘 %TEMP%）
python run_mcs_waterfall.py --config pusch_baseline/configs/cdl_c_4t256r_codebooks.json --num-tb 128 --bank-dir D:/scratch --workers 8

# 只测指定 MCS 档位并切换估计器（ls / lmmse / perfect）
python run_mcs_waterfall.py --mcs 9,10 --estimator lmmse --snr-db=-25,-23,-21,-19,-17,-15 --num-tb 128 --workers 2 --output-dir results/dmrs_lmmse_check
```

**跨入口比较请对齐 TPMI 候选集**：省略 `adaptation.rank_tpmi_candidates` 时，`simulate()` 与 `run_uplink.py --single` 仅使用配置中的单个 Rank 和 TPMI；`run_ice_rce.py` 与 `run_mcs_waterfall.py` 会展开所选 Rank 的全部候选（4 端口 Rank 1 共 28 个）；`run_uplink.py` 默认分别评估三组码本。

<details>
<summary><b>展开：完整命令行参数速查表与严格 JSON 规则（18 项常用选项）</b></summary>

配置、结果摘要和检查点的 JSON 最多允许 128 层对象或数组嵌套；读取时拒绝重复键和超出双精度有限范围的数值，范围内的整数保持原有精度。

| 参数 | 适用脚本 | 作用 |
| :--- | :--- | :--- |
| `--config PATH` | 全部仿真脚本 | 指定 JSON 场景配置文件 |
| `--rx-ant INT` | 全部仿真脚本 *(与 `--bs-panel` 互斥)* | 覆盖基站接收天线数：CDL 支持标准 `32/64/128/256`（映射为标准单/双极化阵面，省略 `--snr` 时按阵列增益自动平移默认 SNR，显式 `--snr` 始终原样生效）；AWGN/TDL 接受 `1–65536` 的正整数 |
| `--bs-panel SPEC` | 全部仿真脚本 *(与 `--rx-ant` 互斥)* | 覆盖 CDL 基站阵面尺寸与极化，格式 `ROWSxCOLS[xPOL]`（如 `4x8`、`8x16`、`16x16`、`4x4xdual`、`4x8xdual`、`8x8xdual`、`8x16xdual` / `xcross`） |
| `--output-dir PATH` | 全部脚本 *(含 `aggregate_seeds`)* | 指定结果保存目录（除瀑布图续跑外须为新目录） |
| `--bank-dir PATH` | `run_mcs_waterfall` | 指定临时共享信道/噪声 memmap 所在父目录（默认系统临时目录；128R/256R 大 TB 瀑布图建议指向空间充裕磁盘） |
| `--snr` / `--snr-db` | 全部仿真脚本 | 覆盖信噪比列表，负数开头需用等号（如 `--snr=-20,-12,-4`） |
| `--num-tb` / `--warmup-tb` | 全部仿真脚本 *(`--warmup-tb` 限含 OLLA 脚本)* | 覆盖评估 / 预热传输块数量；开启 OLLA 稳定性门限时自动收缩统计窗口 |
| `--channel-evolution` | 三个 `run_*.py` | 选择 `per_period`（每周期独立刷新）或 `continuous`（跨周期连续轨迹） |
| `--tx-power-mode` | `run_uplink` / `run_ice_rce` | 选择 `full_power`（Rel-16 满功率）或 `per_port`（Rel-15 单端口功率上限） |
| `--ue-yaw-offsets` | `run_uplink` / `run_ice_rce` | CDL 终端随机方位角偏移列表（单位：度） |
| `--snr-step` / `--snr-from` | `run_mcs_waterfall` | 陡降区自动加密步长（`1/0.5/0.25/0.125`）或复用已有 `summary.json` 网格 |
| `--single` | `run_uplink` | 仅按配置文件自身候选跑单条曲线（不做三码本对比） |
| `--check` | `python -m pusch_baseline` | 只校验配置和命令行覆盖值，包括所选精度下的噪声方差范围 |
| `--seed INT` | 全部仿真脚本 | 指定单个随机种子 |
| `--seeds LIST` | `run_uplink` / `run_ice_rce` | 逗号分隔的多个随机种子 *(与 `--seed` 互斥)*；逐种子写入 `seed_<id>/` 并在 `aggregate/` 输出跨场景均值与 Student-t 95% 置信区间 |
| `--workers INT` | 三个 `run_*.py` | 并行进程数上限（上行码本与 ICE/RCE 按 SNR 分组，瀑布图按 MCS 行分组） |
| `--intra-threads INT` / `--inter-threads INT` | 三个 `run_*.py` | 显式设置每进程的 PyTorch 算子内 / 算子间线程数（优先于对应环境变量） |
| `--compile-phy` | `run_uplink` / `run_ice_rce` / `python -m pusch_baseline` | 自适应场景可选：将 PUSCH 发射、信道作用、接收与判错编译为 PyTorch 图执行（数值与默认模式一致） |

</details>

> [!TIP]
> **无损仿真加速与并行调优**：
> - **默认开启的共享复用与预编码折叠**：`run_uplink.py` 与 `run_ice_rce.py` 按 SNR 分组在进程内复用 CIR、预处理后的 SRS 导频观测及同授权无噪发射信号；Rank 1/2/4 码本自适应链路将预编码矩阵折叠进等效信道，使所有 TPMI 共享同一 `PuschLink` 与图缓存；`run_mcs_waterfall.py` 在全功率自适应网格下按需计算实际测量 SNR 的预编码权重，并跨进程共享缓存。
> - **可选图执行（`--compile-phy`）**：自适应链路首次调用时初始化 Sionna 缓冲区，后续以 `torch.compile` 的 eager 后端捕获完整 FX 图（Python 接口通过 `simulate(cfg, compile_phy=True)` 启用）。默认使用 PyTorch 即时执行，短任务可省去建图耗时。
> - **线程精细控制**：三个 `run_*.py` 入口均支持用 `--intra-threads` 与 `--inter-threads` 覆盖默认线程配置，在不同核数与内存带宽机器上压满吞吐。

---

## 系统架构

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

| 子系统 | 核心能力速览 |
| :--- | :--- |
| **标准 NR PUSCH 物理层** | Sionna 2.2 原生上行链路 + 3GPP TS 38.214 精确 TBS 量化、TS 38.212 BG1/BG2 判决与低码率 RV0 速率匹配（QPSK–256-QAM，MCS 表 1–3；已与 MATLAB 逐比特核对）。 |
| **单资源多端口 SRS 探测** | 1/2/4 端口共用 comb-2 非跳频资源 + 正交循环移位 + 公共时延相位斜率补偿，结合 12 子载波 PRB Gram 去噪偏评分。 |
| **DM-RS LMMSE（Rank 1–4）与大阵列检测** | 时频可分离 LMMSE（CDM 组内 FD/TD-OCC 联合分离）+ LS / 理想 CSI；无偏 `RankOneDetector` 与 $O(N_{\mathrm{rx}} L^2 + L^3)$ `MultiRankLmmseDetector`（平滑扩展至 32R–256R）。 |
| **统一符号时钟与连续演化** | 固定授权与自适应统一 TS 38.211 §5.3.1 常规 CP 符号起点；自定义 CIR 按 `14 / slot_duration_s` 采样；`ContinuousCir` 以 $O(1)$ 内存推进连续轨迹。 |
| **公平配对与统计评估** | 按物理时隙共享 CIR、标准化 SRS/PUSCH 噪声与净荷前缀；输出 95% 循环块 Bootstrap 置信区间、配对差值与多种子 Student-t 聚合。 |

<details>
<summary><b>展开：深入实现细节（物理层修正、SRS 补偿、DM-RS LMMSE、符号时钟与统计设计）</b></summary>

- **标准 NR PUSCH 物理层**：基于 Sionna 2.2 原生上行链路（扰码、QAM、层映射、Type-I 码本预编码、DM-RS、20 迭代 LDPC），同时修正 Sionna 在 3GPP TS 38.214 §5.1.3.2 传输块大小（TBS）量化舍入与 TS 38.212 §6.2.2 LDPC BG1/BG2 边界选择上的偏差，并补齐低码率 RV0 速率匹配（QPSK–256-QAM，覆盖 MCS 表 1/2/3；48 PRB 全时隙单层各档及典型 TBS/BG 边界档位的 RV0 码字已与 MATLAB 5G Toolbox `nrTBS` / `nrULSCH` 逐比特核对一致）。
- **单资源多端口 SRS 探测**：按 3GPP TS 38.211 §6.4.1.4 / TS 38.214 §6.1.1.1 建模：1/2/4 根发射天线共用 1 个 SRS 资源（comb-2、带宽配置 `B_SRS = 0`、不跳频、占 1/2/4 个连续重复符号），通过正交循环移位（`0` / `0,4` / `0,2,4,6`）区分端口，总发射功率按端口均分（每端口功率为 $1 / N_{\mathrm{ap}}$）。解扩前先跨接收天线与端口汇聚相邻块相关性估计公共传播时延相位斜率并做单位模去旋转，插值后再恢复相位斜率，显著抑制大时延扩展下的循环移位端口间泄露且保持 AWGN 噪声方差精确不变；理想与实际 SRS 统一采用 12 子载波 PRB 级平均 Gram 评分（实际 SRS 额外扣除噪声能量偏置），确保零估计误差极限下二者一致。
- **DM-RS LMMSE（Rank 1–4）与大阵列检测**：内置支持 **Rank 1–4**（Config Type 1/2、Length 1/2）的时频可分离 **DM-RS LMMSE**（结合指数功率时延谱与 Jakes 多普勒先验），在同一 CDM 组内按求和协方差特征基联合分离 FD-OCC / TD-OCC 端口（无平坦衰落近似、消除大时延扩展下的端口泄露），同步输出信道估计值与估计误差方差，并支持在同一信道上对比 LS 与理想 CSI。LS 按发送端 DM-RS 掩码解扩，保留接收端幅度恰好为零的有效导频；接收检测对单流采用无偏 `RankOneDetector`，对 Rank 2–4 多流采用 `MultiRankLmmseDetector`（数据 RE 预提取 + 对角协方差白化 + $L \times L$ Gram 求解，$O(N_{\mathrm{rx}} L^2 + L^3)$ 复杂度，免构造 $N_{\mathrm{rx}} \times N_{\mathrm{rx}}$ 协方差矩阵），无缝扩展至 32R / 64R / 128R / 256R 大规模接收阵列。
- **统一符号时钟与连续信道演化**：固定授权与自适应模式均统一采用 TS 38.211 §5.3.1 常规 CP 符号起始时刻（与带宽/PRB 数无关）解析求值内置 CDL/TDL，自定义 CIR 统一按 `14 / slot_duration_s` 采样。除默认的每周期独立刷新外，`ContinuousCir` 支持预热与测量阶段沿同一条物理移动轨迹连续推进，内置 CDL/TDL 内存占用恒为 $O(1)$。
- **公平配对与置信区间**：自适应与对比实验按物理时隙共享同一 CIR、标准化 SRS 噪声与标准化 PUSCH 接收噪声，不同码本/MCS 授权统一截取同一净荷比特流前缀；单次运行自动输出考虑 OLLA 记忆 $n^{1/3}$ 与连续信道相干时间 $0.423 / f_D$ 的 **95% 循环块 Bootstrap** 吞吐量置信区间及配对差值，并支持通过 `--seeds` 或 `aggregate_seeds.py` 汇总多条独立信道场景的均值与 Student-t 95% 置信区间。

</details>

---

## 信道演化与预测接口

通过配置文件 `adaptation.channel_evolution` 或命令行 `--channel-evolution` 可在两种信道演化模式间一键切换：

| 模式 | 信道演化方式 | 内存占用 | 适用场景 |
| :--- | :--- | :---: | :--- |
| **`per_period`** *(默认)* | 每个 SRS 周期重新采样一次小尺度衰落，仅在单周期内部保持时间连续 | $O(1)$ | 快速遍历多衰落状态，比较算法长期平均性能 |
| **`continuous`** | 预热与测量沿同一条物理移动轨迹连续推进，内置 CDL/TDL 按 TS 38.211 常规 CP 符号起点解析采样 | 内置 CDL/TDL 为 $O(1)$ | **信道预测（CSI Prediction）**、时变跟踪、移动性评估 |

**研究扩展接口速查**：

| 研究目标 | 公开 API / 接入点 | 对应模块 |
| :--- | :--- | :--- |
| **AI/ML 信道预测（CSI Prediction）流式数据** | `SoundingChannel`, `sounding_epochs`, `SrsEstimator.estimate_from_pilots` | [adaptive_simulation.py](pusch_baseline/adaptive_simulation.py) · [srs.py](pusch_baseline/srs.py) |
| **接入外部自定义信道（射线追踪 / 实测 CIR）** | `channel.kind = "custom"` + `simulate(cfg, channel_model_factory=...)` | [simulation.py](pusch_baseline/simulation.py) · [link.py](pusch_baseline/link.py) |
| **Python 脚本编排批量仿真与结果导出** | `load_config`, `simulate`, `simulate_codebook_comparison`, `write_results` | [__init__.py](pusch_baseline/__init__.py) · [outputs.py](pusch_baseline/outputs.py) |

### 导出连续 SRS 观测与真实 PUSCH 信道（供信道预测使用）

研究 AI 或传统信道预测时，可直接调用 `SoundingChannel` 与 `sounding_epochs` 流式获取连续时间序列。内置 CDL / TDL 按需在任意精确 OFDM 符号时刻解析求值，超长序列也不会产生内存膨胀：

```python
from dataclasses import replace
import numpy as np
from pusch_baseline import load_config
from pusch_baseline.adaptive_simulation import SoundingChannel, sounding_epochs
from pusch_baseline.srs import SrsEstimator

cfg = load_config("pusch_baseline/configs/cdl_c_4t64r_codebooks.json")
cfg = replace(cfg, adaptation=replace(cfg.adaptation, channel_evolution="continuous"))
srs = SrsEstimator(4, cfg.carrier.n_size_grid, cfg.adaptation.srs_sequence_id, start_symbol=10)
epochs = list(sounding_epochs(cfg.adaptation, tb_limit=20))       # DSUDD 下每 5 个时隙发一次 SRS
# total_slots 仅自定义信道需要；内置 CDL/TDL 按需解析，可省略
stream = SoundingChannel(cfg, None, srs, total_slots=epochs[-1][-1] + 1)
rng = np.random.default_rng(cfg.sweep.seed)
snr_db = -10.0
noise_var = 10.0 ** (-snr_db / 10.0)                              # 参考 SNR 对应的每 RE 噪声方差

for epoch in epochs:
    srs_slot = epoch[0]
    # 首项为当前周期 SRS 导频频域响应，后续依次为该周期内各 PUSCH 时隙的完整频域响应
    slots = stream.slots(tuple(s - srs_slot for s in epoch), start_slot=srs_slot)
    pilots = np.asarray(next(slots))                              # [RX, TX, 4, M_pilot]
    h_srs_hat = srs.estimate_from_pilots(pilots, noise_var, rng)  # [K, RX, TX] 含噪 SRS 估计
    h_pusch_true = [h.detach().cpu().numpy() for h in slots]      # 每项形状 [1, 1, RX, 1, TX, 14, K]
```

<details>
<summary><b>展开：Python 脚本调用 simulate() 与接入自定义外部信道（channel.kind = "custom"）</b></summary>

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

如需接入射线追踪或实测信道等外部模型，只需将 `channel.kind` 设为 `"custom"`，并在调用 `simulate()` 时传入 `channel_model_factory(cfg, resource_grid)`。工厂返回的可调用对象接收 `(batch_size, num_time_steps, sampling_frequency)`，输出复数路径增益 `a[B, 1, R, 1, T, P, S]` 与秒级时延 `tau[B, 1, 1, P]`（或逐天线对时延），兼容 `per_period` 与 `continuous` 两种模式。在自适应链路中，自定义 CIR 接口按 `14 / slot_duration_s` 等间隔采样，连续模式会缓存整段自定义轨迹。

</details>

---

## 内置配置与物理口径

### 内置配置文件（共 13 套）

`pusch_baseline/configs/` 内置 **13 套**经过校验的 JSON 场景配置，覆盖 1T1R/2T2R 冒烟基线、4T32R–4T256R 固定授权参考、门限自适应基线以及 4T32R/64R/128R/256R 主码本对比配置（默认：[cdl_c_4t64r_codebooks.json](pusch_baseline/configs/cdl_c_4t64r_codebooks.json)）。所有内置 CDL 配置均沿用 TR 38.901 阵元方向图（`38.901`）、`0.5λ` 水平间距、`1.5λ` 垂直间距、10° 机械下倾与单极化 `"V"`；双极化 `±45°` 交叉阵面（如 `4x4xdual`、`4x8xdual`、`8x8xdual`、`8x16xdual`）可通过 `--bs-panel` 或 JSON `channel.bs_panel` 直接切换。

<details>
<summary><b>展开：全部 13 套内置配置文件清单（1T1R / 2T2R 与 4T32R / 64R / 128R / 256R）</b></summary>

| 配置文件 | 基站阵面（`bs_panel`） / 相对 64R 增益 | 默认 SNR 范围与适用场景 |
| :--- | :---: | :--- |
| [awgn_siso.json](pusch_baseline/configs/awgn_siso.json) | 1T1R | `−6..6 dB`；AWGN、24 PRB、固定 MCS 5 *(默认冒烟配置)* |
| [tdl_2x2.json](pusch_baseline/configs/tdl_2x2.json) | 2T2R | `−8..16 dB`；TDL-C、双流码本预编码、30 km/h |
| [cdl_c_4t32r.json](pusch_baseline/configs/cdl_c_4t32r.json) | 4T32R（`4×8` 单极化 `"V"` / `−3 dB`） | `−21..3 dB`；CDL-C、51 PRB、6.7 GHz、固定单流授权 |
| [cdl_c_4t64r.json](pusch_baseline/configs/cdl_c_4t64r.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−24..0 dB`；CDL-C、51 PRB、6.7 GHz、固定单流授权 |
| [cdl_c_4t128r.json](pusch_baseline/configs/cdl_c_4t128r.json) | 4T128R（`8×16` 单极化 `"V"` / `+3 dB`） | `−27..−3 dB`；CDL-C、51 PRB、6.7 GHz、固定单流授权 |
| [cdl_c_4t256r.json](pusch_baseline/configs/cdl_c_4t256r.json) | 4T256R（`16×16` 单极化 `"V"` / `+6 dB`） | `−30..−6 dB`；CDL-C、51 PRB、6.7 GHz、固定单流授权 |
| [cdl_c_4t64r_adaptive.json](pusch_baseline/configs/cdl_c_4t64r_adaptive.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−24..0 dB`；周期 SRS + 门限式 Rank/TPMI/MCS 自适应 |
| [cdl_c_4t64r_dsudd.json](pusch_baseline/configs/cdl_c_4t64r_dsudd.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−24..0 dB`；48 PRB、`DSUDD` TDD 图样 + 门限自适应 |
| [cdl_c_4t32r_codebooks.json](pusch_baseline/configs/cdl_c_4t32r_codebooks.json) | 4T32R（`4×8` 单极化 `"V"` / `−3 dB`） | `−17..3 dB`；**32R 主对比配置**：`DSUDD`、DM-RS LMMSE、在线 MCS 控速（100 预热 + 100 评估） |
| [cdl_c_4t64r_codebooks.json](pusch_baseline/configs/cdl_c_4t64r_codebooks.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−20..0 dB`；**默认 64R 主对比配置**：`DSUDD`、DM-RS LMMSE、在线 MCS 控速（100 预热 + 100 评估） |
| [cdl_c_4t128r_codebooks.json](pusch_baseline/configs/cdl_c_4t128r_codebooks.json) | 4T128R（`8×16` 单极化 `"V"` / `+3 dB`） | `−23..−3 dB`；**128R 主对比配置**：`DSUDD`、DM-RS LMMSE、在线 MCS 控速（100 预热 + 100 评估） |
| [cdl_c_4t256r_codebooks.json](pusch_baseline/configs/cdl_c_4t256r_codebooks.json) | 4T256R（`16×16` 单极化 `"V"` / `+6 dB`） | `−26..−6 dB`；**256R 主对比配置**：`DSUDD`、DM-RS LMMSE、在线 MCS 控速（100 预热 + 100 评估） |
| [cdl_c_4t64r_codebooks_long.json](pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−20..0 dB`；**高精度长扫点配置**：500 预热 + 600 评估，三窗口稳定性检查与信道指纹校验 |

</details>

<details>
<summary><b>展开：JSON 配置核心字段一览</b>（严格校验，未知字段直接报错，省略项取默认值）</summary>

| 配置节 | 关键字段与说明（完整定义见 [config.py](pusch_baseline/config.py)） |
| :--- | :--- |
| `carrier` | `subcarrier_spacing_khz`（15/30/60/120）、`n_size_grid`（连续分配 PRB 数，1–275）、`cell_id`、`slot_number` |
| `pusch` | `num_antenna_ports`（1/2/4）、`rank`（1–4）、`precoding`（`codebook`/`non-codebook`）、`tpmi`、`mcs_table`（1/2/3）、`mcs_index`、`mapping_type`（A/B）、`symbol_allocation`、`dmrs` |
| `channel` | `kind`（`awgn`/`tdl`/`cdl`/`custom`）、`profile`（A–E）、`delay_spread_ns`、`carrier_frequency_ghz`、`ue_speed_kmh`、`estimator`（`lmmse`/`ls`/`perfect`）、`normalize`、`ue_panel`、`bs_panel`、`ue_yaw_offsets_deg` |
| `sweep` | `snr_db`、`num_tb_per_snr`、`batch_size`（固定授权用）、`seed`、`target_block_errors`、`min_tb_per_snr`、`ul_duty_cycle` |
| `adaptation` | `tdd_pattern`（如 `DSUDD`）、`srs_period_slots`（TDD 下为两次 SRS 探测的最小间隔，单位为时隙）、`srs_start_symbol`、`srs_sequence_id`、`srs_estimator`（`real`/`perfect`）、`channel_evolution`（`per_period`/`continuous`）、`tx_power_mode`（`full_power`/`per_port`）、`rank_tpmi_candidates`、`mcs_indices`、`mcs_thresholds_db`、`sinr_margin_db`、`olla` |
| `adaptation.olla` | `control`（`mcs_index`/`sinr_margin`）、`mcs_axis`（`ladder`/`index`）、`target_bler`、`tolerance`、`warmup_tb`、`window_tb`、`step_mcs`、`max_mcs_spread` |

</details>

### 关键物理口径与输出校验

- **参考 SNR 不含基站阵列合并增益**：单根接收天线每复数 RE 噪声方差固定为 $\sigma_n^2 = 10^{-\mathrm{SNR}_{\mathrm{dB}}/10}$，因此 32R–256R 工作点落在负参考 SNR 区间而均衡后 SINR 为正（阵面翻倍增益约 +3 dB：**32R ~15 dB、64R ~18 dB、128R ~21 dB、256R ~24 dB**）。
- **发射功率模式**：`full_power` *(默认)* 将 PUSCH 预编码按总功率 1 归一化（Rel-16）；`per_port` 限制单端口功率不超过 $1 / N_{\mathrm{TX}}$（Rel-15）。SRS 始终由全部端口同时以每端口 $1 / N_{\mathrm{TX}}$ 发射。
- **输出产物与完整性校验**：每次运行自动导出高清 PNG/PDF 曲线、CSV 数据表与 `summary.json`（含逐时隙轨迹、开启稳定性检查时的预热/测量双阶段 SHA-256 信道指纹、多种子汇总严格一致性校验及 CSV 防公式注入转义）。

<details>
<summary><b>展开：详细物理口径、信道指纹、多种子汇总校验与 CSV 安全说明</b></summary>

- **参考 SNR 口径**：基站单根接收天线每复数 RE 的噪声方差固定为 $\sigma_n^2 = 10^{-\mathrm{SNR}_{\mathrm{dB}}/10}$。
  - **自适应 / 码本对比 / 瀑布图模式**：参考发射功率对应终端单个数据 RE 的总功率预算（固定为 1，预编码和过信道之前）。
  - **固定授权模式（无 `adaptation`）**：沿用 Sionna 原生约定，每层 QAM 符号平均能量为 1 后直接乘 38.211 预编码矩阵 $W$；实际总数据 RE 发射功率 $\lVert W \rVert_F^2$ 记录在 `metadata.pusch.effective_tx_data_re_power` 中（内置 `awgn_siso`、`tdl_2x2` 和 `cdl_c_4t64r` 均恰好为 1）。
  - 因参考 SNR 未计入基站多天线合并增益与 38.901 阵元方向图增益，大规模接收阵列的工作点落在负参考 SNR 区间：单极化 UPA 理论合并增益随接收天线翻倍每次递增约 3 dB（**32R 约 15 dB、64R 约 18 dB、128R 约 21 dB、256R 约 24 dB**）。在 128R/256R 的极低负参考 SNR 工作区，单天线导频信噪比同步降低，SRS/DM-RS 实际估计（RCE）相对理想估计（ICE）的损耗会更显著。
- **发射功率模式（自适应模式）**：
  - `full_power` *(默认)*：PUSCH 预编码矩阵按 $1 / \lVert W \rVert_F$ 归一化，无论选哪个 TPMI，发射端总功率恒为 1（对应 Rel-16 `fullpower` 全功放满功率终端，区别于仅增补特定码字的 Mode 1 或多 SRS 资源的 Mode 2）。
  - `per_port`：限制每根发射天线的平均功率不超过 $1 / N_{\mathrm{TX}}$（对应 Rel-15 各端口均分功放预算；4 端口单流下非相干 / 部分相干 / 全相干的总功率分别为 0.25 / 0.5 / 1.0）。
  - 两种模式下，多端口 SRS 均由全部 $N_{\mathrm{TX}}$ 根天线同时发射，每根天线在活跃 RE 上的功率为 $1 / N_{\mathrm{TX}}$，总活跃 RE 功率为 1。由于 comb-2 仅占一半子载波，SRS 单符号总能量为 PUSCH 的一半；按 38.213 等符号功率口径算，这里的 SRS 导频信噪比设定偏保守约 3 dB。
- **SRS 时序与 TDD 相位**：TDD 下在首个 `S` 时隙发送 SRS，之后每次选取距上次探测至少 `srs_period_slots` 个时隙的首个 `S` 时隙；实际探测间隔由 TDD 图样决定（例如 `DSUDD` 配置为 3 时每 5 个时隙探测一次，而 3GPP TS 38.211 §6.4.1.4.4 的周期 SRS 按配置的周期与偏移确定候选时隙）。每次 TDD 探测从 `srs_start_symbol` 起占用 4 个符号（默认符号 10–13），探测结果在下一个上行 `U` 时隙前生效（未额外建模调度与处理时延 $K_2 / N_2$）。预热结束后，测量阶段在同一物理 TDD 图样相位上无缝衔接，测量轨迹中的 `slot_index` 加上 `metadata.adaptation.measurement_start_slot` 即为从仿真起点计数的物理时隙索引。
- **TBS、基图与低码率口径**：传输块大小严格遵循 3GPP TS 38.214 §5.1.3.2（保留小数 $N_{\mathrm{info}}$ 并执行正向半整舍入），LDPC 基图选择严格遵循 TS 38.212 §6.2.2（按传输块净荷与目标码率判定 BG1/BG2），补齐 Sionna 2.2 在边界量化与低码率 RV0 速率匹配上的差异。
- **BLER 与吞吐量**：CRC 校验失败或译码比特与原始发送比特任一位不符均计为错块。TDD 真实吞吐量（`thp_wall_clock_mbps`）等于正确收到的净荷比特数除以包含 `D`、`S`、`U` 与完整周期首尾空闲时隙在内的全部物理时间（Mbps，不含 HARQ 软合并），确保零错块上限精确对齐物理周期容量且各完整周期簇时隙长度一致。
- **输出文件与信道指纹**：输出高清曲线图（`THP_vs_SNR*.png` / `BLER_vs_SNR*.png` 及瀑布图 `.pdf`）、扁平数据表（`results.csv`）、方案差值表（`paired_differences.csv` / `throughput_differences.csv`），以及含完整配置与逐时隙轨迹的 `summary.json`。自适应仿真开启 MCS 稳定性检查时，还会分别记录预热与测量阶段的 SHA-256 指纹，覆盖对应估计器的无噪 SRS 观测以及每个 PUSCH 时隙全部天线、符号和子载波的信道响应；跨版本核对时请先检查 `channel_fingerprint_definition`（旧版对数据时隙仅取首符号的首个子载波）。
- **多种子汇总与配对校验**：汇总时会逐个种子核对 SNR 网格、传输块数、错块数、BLER 和吞吐量。配置了固定 TB 数的测量必须跑满；若启用提前停止，实际 TB 数和错块数必须达到相应门限；已标记裁剪区间的历史结果按记录区间校验，不能与完整测量混合汇总。每个种子内还会检查各方案的测量起点、运行环境和物理信道配置，使用相同 SRS 估计方式时同时核对已记录的信道指纹；串行和并行 `--seeds` 任务均在汇总校验通过后才写入各个种子的结果。
- **CSV 防公式注入**：CSV 导出时，可能被表格软件识别为公式的文本标签会加上前导单引号，负数测量值保持数值格式；需要原始标签时请读取 `summary.json`。

</details>

---

## 目录结构

完整仓库路径索引（含「按任务快速找文件」、7 层模块地图、13 套配置对照、5 大功能域 33 个测试文件映射与本地结果目录规范）请查阅 **[docs/INDEX.md](docs/INDEX.md)**；本地历史与现行实验归档清单位于 `results/INDEX.md`（Git 忽略）。

<details>
<summary><b>展开：完整仓库目录树</b>（5 个 CLI 入口、24 个核心模块、13 套内置配置、33 个测试文件）</summary>

```text
.
├── run_uplink.py                 # 入口 1：三组码本对比（支持 --single / --seeds / --workers / --compile-phy / --channel-evolution）
├── run_ice_rce.py                # 入口 2：SRS/DM-RS × ICE/RCE 四曲线对比（共享 CIR + --seeds / --compile-phy）
├── run_mcs_waterfall.py          # 入口 3：MCS 表 1 全档位 BLER 瀑布图（断点续跑、亚 dB 加密与按需权重缓存）
├── aggregate_seeds.py            # 工具脚本：离线汇总仅 seed 不同的结果目录并输出跨场景 Student-t 95% 置信区间
├── README.md / README_EN.md      # 中英文说明文档
├── LICENSE                       # MIT 开源许可证
├── CITATION.cff                  # GitHub 学术引用元数据
├── requirements.txt              # 锁定版本的依赖清单
├── pyproject.toml                # Python 包元信息与 CLI 入口
├── .gitignore / .gitattributes   # Git 忽略规则（含顶层 results/）与 LF 换行约定
├── .github/workflows/ci.yml      # GitHub Actions 自动测试工作流
├── results/                      # 本地仿真输出与 4 类历史归档目录（.gitignore 忽略，含本地索引 results/INDEX.md）
├── docs/
│   ├── INDEX.md                  # 仓库总路径索引（按任务找文件、模块/配置/测试全景映射）
│   ├── sionna2-validation.md     # Sionna 2.2 / PyTorch 迁移验证报告、多普勒消融与 CPU 计时
│   └── figures/                  # README 示例图（两张精选连续信道仿真图）
└── pusch_baseline/               # 核心包（24 个 .py 模块）
    ├── __init__.py               # 公共导出：SimulationConfig, load_config, simulate, simulate_codebook_comparison
    ├── __main__.py               # 单场景 CLI（python -m pusch_baseline / pusch-baseline）
    ├── config.py                 # 配置数据类与严格参数校验
    ├── link.py                   # 单 UE PUSCH 收发链路封装（含 38.214 精确 TBS、跨时隙/MCS 组件共享与可选 PHY 图缓存）
    ├── fast_ldpc.py              # 边空间精确 boxplus-phi 5G NR LDPC 与传输块译码器
    ├── paired_inputs.py          # 按物理传输块索引可复现的 Philox 净荷比特、标准化复噪声与共享 noise.npy 内存映射
    ├── simulation.py             # 固定授权扫频、码本/接收机对比总控与运行时线程 / 图执行配置
    ├── adaptive_simulation.py    # TDD 物理时隙轴、SRS 周期调度、同槽无噪信号复用与外环自适应引擎
    ├── continuous_channel.py     # 跨周期连续 CIR 采样器与 38.211 常规 CP 符号时钟
    ├── srs.py                    # 38.211 单多端口循环移位 SRS 生成、跨 SNR 观测复用与时延斜率补偿 CDM 估计
    ├── adaptation.py             # 12 子载波 PRB Gram 去噪偏与 MI 准则 TPMI/Rank 选择
    ├── dmrs_lmmse.py             # Rank 1–4 时频可分离 DM-RS LMMSE 信道估计器（支持 FD/TD-OCC 联合分离）
    ├── rank_one_detector.py      # 单流无偏 LMMSE 检测与软解调（免构造 N_rx×N_rx 协方差）
    ├── multi_rank_detector.py    # Rank 2–4 对角协方差白化 + L×L Gram 无偏 LMMSE 检测与软解调（支持 32R–256R）
    ├── low_rate_tb.py            # 显式 BG1/BG2 选择与低码率 RV0 速率匹配（QPSK–256-QAM）
    ├── olla.py                   # 在线 MCS 状态控制器与 SINR 裕量 OLLA 控制器
    ├── mcs_stability.py          # 三窗口 MCS 漂移与 BLER 稳定性检查
    ├── throughput_statistics.py  # 循环块 Bootstrap 95% 吞吐量置信区间与配对差值计算
    ├── seed_aggregation.py       # 多随机种子独立场景汇总（均值、标准差、Student-t 95% CI、合并 BLER 与配对差值）
    ├── outputs.py                # 单场景结果写出（JSON / CSV / PNG）与天线标签格式化
    ├── comparison_outputs.py     # 三码本对比结果写出与绘图
    ├── mcs_waterfall_channel.py  # 瀑布图共享物理信道库与跨进程按需预编码权重缓存（memmap + SHA-256 指纹）
    ├── mcs_waterfall.py          # 固定 MCS 曲线自适应加密采样
    ├── mcs_waterfall_plot.py     # 瀑布图绘制（PNG + PDF）
    ├── configs/                  # 13 套内置 JSON 场景配置（覆盖 1T1R/2T2R 及 4T32R/64R/128R/256R）
    └── tests/                    # 33 个纯 Python 单元测试文件（共 346 项测试）与并行运行入口 run_parallel.py
```

</details>

---

## 单元测试

全部 **33 个纯 Python 单元测试文件（346 项测试）**无需 MATLAB 或 GPU，并由 GitHub Actions CI 在每次推送时自动回归验证：

```bash
# 多进程并行运行（推荐，支持任意工作目录）
python -B -m pusch_baseline.tests.run_parallel --workers 4

# 串行逐项运行（与 GitHub Actions CI 一致，在仓库根目录执行）
python -B -m unittest discover -s pusch_baseline/tests -v
```

<details>
<summary><b>展开：单元测试套件覆盖范围（33 个文件，346 项测试）</b></summary>

- **SRS 与信道时序**：多端口循环移位 SRS 正交性、公共时延斜率补偿（大时延扩展泄露抑制）与跨 SNR 观测复用、固定授权与自适应统一的 NR 常规 CP 符号时钟及 `ContinuousCir` 连续轨迹。
- **信道估计、编解码与检测**：Rank 1–4 DM-RS LMMSE 稠密后验一致性、Rank 1–4 大阵列无偏 LMMSE 检测（32R–256R）、3GPP TBS / BG1-BG2 边界与低码率 RV0（含 MATLAB `nrTBS` / `nrULSCH` 逐比特校验）、码本预编码折叠等价性与 `--compile-phy` PyTorch 图执行逐槽一致性。
- **TDD 调度、OLLA 与统计评估**：TDD 跨阶段相位衔接与完整周期时隙记账、按物理时隙配对的 PUSCH 噪声与净荷前缀、在线 OLLA 与三窗口稳定性（含连续模式漂移门限适配与预热爬升留白）、循环块 Bootstrap（含相干时间块长规则）及多随机种子聚合（`--seeds` / `aggregate_seeds.py`）。
- **瀑布图、CLI 与运行时**：亚 dB 瀑布图修订版 10 续跑校验、跨 MCS 噪声配对、批大小无关性、短符号授权切片、按需权重缓存、运行时线程覆盖及 ICE/RCE 同信道配对输出。

</details>

---

## 常见问题

<details>
<summary><b>Q1：需要安装 MATLAB 或配置 CUDA GPU 吗？</b></summary>

都不需要。所有仿真脚本与单元测试均为纯 Python 运行，不依赖 MATLAB 工具箱；普通多核 CPU 即可运行，传入 `--workers N` 会自动配置多进程以及 PyTorch / BLAS 线程数。如安装依赖报错，请优先确认 Python 版本为 **3.14 或 3.15**。

</details>

<details>
<summary><b>Q2：为什么 32R / 64R / 128R / 256R 仿真图的横轴参考 SNR 是负数（例如 4T64R 为 −26 至 −4 dB）？</b></summary>

这里的参考 SNR 定义在「进入基站接收阵列之前」，未计入多天线合并增益以及 38.901 阵元方向图增益。单极化 UPA 的合并增益每翻倍提升约 3 dB：**32R 约 15 dB、64R 约 18 dB、128R 约 21 dB、256R 约 24 dB**。计入阵列增益后，接收机解调处的等效 SINR 仍处于常规 0–25 dB 区间。随着接收阵面扩展至 128R/256R，工作参考 SNR 进一步下移 3–6 dB，单天线导频噪声相对更强，因此在低 SNR 区间 RCE 与 ICE 之间的导频估计差距也会相对扩大。

</details>

<details>
<summary><b>Q3：运行时间较长的瀑布图如果中途中断，需要从头重跑吗？</b></summary>

不需要。`run_mcs_waterfall.py` 每完成一个 `(MCS, SNR)` 点就原子写入 `mcs_checkpoints/`。在修订版 10 下，使用相同的 `--output-dir` 与仿真参数重新执行即可，允许调整 `--workers` 与线程数。脚本会重放采样规则，核对整条曲线；若整行记录损坏而逐点记录完整，脚本会自动重建整行；若无法校验，脚本会报错并保留原文件。

Python 接口 `simulate_mcs_curve()` 的 `completed_points` 只接受同一配置和信道库返回的未修改记录，包括 `checkpoint_sha256`。固定网格 `snr_points` 中的值不能重复。若信道库记录了 `slot_sha256`，首次测量和续跑都会核对帧内时隙与绝对时隙的顺序。检查点目录及其各 MCS 子目录不能使用符号链接或 Windows 目录联接。

切换接收机、种子或信道库时，请重新测量。旧版结果仍可读取，可在新目录中通过 `--snr-from` 复用其 SNR 网格。

</details>

<details>
<summary><b>Q4：如何接入自己的信道预测或链路自适应算法？</b></summary>

- **评估信道预测算法**：开启 `adaptation.channel_evolution = "continuous"` 并调用 `SoundingChannel`（见上方[信道演化与预测接口](#信道演化与预测接口)），按精确 OFDM 符号时刻连续获取含噪 SRS 估计与后续真实 PUSCH 信道。
- **接入自定义信道模型**：将 `channel.kind` 设为 `"custom"` 并在调用 `simulate()` 时传入 `channel_model_factory`，同时兼容 `per_period` 与 `continuous` 模式。

</details>

---

## 建模范围与参考标准

- **已覆盖**：单 UE、频域连续 PRB 分配、常规 CP、从符号 0 开始的 Mapping Type A/B、CP-OFDM、每调度时隙单传输块、首传净吞吐量。
- **暂未覆盖**：DFT-s-OFDM、跳频、HARQ 软合并、UCI 复用、多用户 MIMO 调度、大尺度路损/阴影衰落、射频损伤。
- **统计提示**：
  - **多种子独立场景**：在 `continuous` 模式下，单次运行对应一条由 `sweep.seed` 决定的移动轨迹。如需多场景统计均值与跨场景置信区间，可在 `run_uplink.py` / `run_ice_rce.py` 中传入 `--seeds`（如 `--seeds 101,102,103`），或用 `aggregate_seeds.py` 汇总仅种子不同的目录（输出均值、标准差、Student-t 95% CI、合并 BLER 与配对差值）。
  - **单种子循环块 Bootstrap**：95% 吞吐量置信区间按 SRS 周期划分块，块长自动取 $\max(\mathrm{round}(n^{1/3}), \lceil T_c / T_{\mathrm{SRS}} \rceil)$ 并上限于 $\lfloor n / 2 \rfloor$（连续内置衰落下 $T_c = 0.423 / f_D$，兼顾 OLLA 记忆与信道相干时间），反映当前单条轨迹评估阶段的时间波动，不含预热重采样与跨场景差异。
  - **瀑布图零错块标注**：倒三角标示**独立同分布二项假设下的名义 95% 置信上界**（$1 - 0.05^{1/N}$，当 $N = 512$ 时约 0.58%）；在 `continuous` 轨迹下，相邻传输块的时间相关性会使真实无错置信上界更宽。

### 3GPP 标准对照矩阵

| 物理层环节 | 3GPP 规范与条款 | 已实现内容 | 范围 / 备注 |
| :--- | :--- | :--- | :--- |
| **波形、CP 与参考信号** | [TS 38.211](https://www.3gpp.org/dynareport/38211.htm) §5.3.1, §6.4.1 | 常规 CP 符号起始时刻、CP-OFDM、Type 1/2 Length 1/2 DM-RS、comb-2 单资源多端口循环移位 SRS（`B_SRS = 0`） | 不含 DFT-s-OFDM 与跳频；TDD SRS 按图样 `S` 时隙间隔调度 |
| **信道编码与速率匹配** | [TS 38.212](https://www.3gpp.org/dynareport/38212.htm) §6.2.2, §5.4.2 | 显式 BG1/BG2 判定、精确边空间 5G NR LDPC 与不封顶低码率 RV0 速率匹配（已与 MATLAB `nrULSCH` 逐比特核对） | 仅首传 RV0，不含 HARQ 软合并与 UCI 复用 |
| **功率控制与参考口径** | [TS 38.213](https://www.3gpp.org/dynareport/38213.htm) | Rel-16 `full_power` 总功率归一化与 Rel-15 `per_port` 单端口功率上限；多端口 SRS 活跃 RE 均分功率 | comb-2 SRS 单符号能量较等符号功率口径偏保守约 3 dB |
| **TBS、MCS 与码本预编码** | [TS 38.214](https://www.3gpp.org/dynareport/38214.htm) §5.1.3.2, §6.1.1.1 | 正向半整舍入 TBS（已与 MATLAB `nrTBS` 核对）、MCS 表 1/2/3、Rank 1–4 Type-I 上行码本（Full / Partial / Non-coherent） | 单 UE 频域连续 PRB 分配，每调度时隙单 TB |
| **信道与阵面建模** | [TR 38.901](https://www.3gpp.org/dynareport/38901.htm) V16.1 | 显式 V16.1 参数表 CDL/TDL、`38.901` 阵元方向图、32R–256R 单/双极化 UPA、Sionna 2.2 离开方向上行多普勒 | 聚焦小尺度衰落与阵面响应，不含大尺度路损/阴影衰落 |

更多参考：[Sionna 2.2 发行说明](https://github.com/NVlabs/sionna/releases/tag/v2.2.0) · [Sionna 2.2 迁移报告](docs/sionna2-validation.md)。

---

## 引用

如果本仿真基线对你的研究有帮助，欢迎点击 GitHub 右侧栏 **Cite this repository**（[CITATION.cff](CITATION.cff)）或使用下方 BibTeX 引用。本项目基于 [MIT License](LICENSE) 开源：

```bibtex
@software{zhang2026nr_pusch_baseline,
  author  = {Zijian Zhang},
  title   = {5G NR PUSCH Link-Level Simulation Baseline},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/zhangzij15/nr-pusch-baseline}
}
```
