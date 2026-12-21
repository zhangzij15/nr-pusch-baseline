<div align="center">

# 5G NR PUSCH Link-Level Simulation Baseline

**基于 Sionna 2.2 的 5G NR 上行（PUSCH）链路级仿真基线**

**简体中文** | [English](README_EN.md)

[![CI](https://github.com/zhangzij15/nr-pusch-baseline/actions/workflows/ci.yml/badge.svg)](https://github.com/zhangzij15/nr-pusch-baseline/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.14%20%7C%203.15-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Sionna](https://img.shields.io/badge/Sionna-2.2-76B900)](requirements.txt)
[![3GPP NR](https://img.shields.io/badge/3GPP-NR%20Rel--15%2F16-00529B)](https://www.3gpp.org/dynareport/38211.htm)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

<p>
  <a href="#仿真效果示例">仿真效果示例</a> •
  <a href="#核心能力与系统架构">核心架构</a> •
  <a href="#环境安装">环境安装</a> •
  <a href="#快速上手">快速上手</a> •
  <a href="#信道演化模式与信道预测接口">信道预测接口</a> •
  <a href="#目录结构">目录结构</a> •
  <a href="docs/INDEX.md">路径索引</a> •
  <a href="#内置配置与口径说明">配置与口径</a> •
  <a href="#常见问题">常见问题</a> •
  <a href="#引用">引用</a>
</p>

</div>

---

这是一个纯 Python 编写的 **5G NR CP-OFDM 上行（PUSCH）链路级仿真基线**，底层基于 NVIDIA **Sionna 2.2**，开箱即用，无需 MATLAB 或 GPU。

如果你正在研究 **4T32R / 4T64R / 4T128R / 4T256R 大规模天线阵列上行码本预编码**、**SRS / DM-RS 信道估计**、**时变信道预测（CSI Prediction）**，或需要一套标准的 **MCS 0–28 BLER 瀑布图**作基线对照，可以直接使用本仓库开展实验。码本与估计器对比在同一物理时隙共享 CIR、标准化 SRS/PUSCH 接收噪声及净荷比特前缀，确保对比公平、结果可复现，并自动输出考虑时域相关性的 **95% 循环块 Bootstrap 吞吐量置信区间**与配对差值，支持一键多随机种子（`--seeds`）独立场景聚合。

---

## 仿真效果示例

以下两组示例均基于 **4T64R CDL-C、48 PRB（30 kHz 子载波间隔）、`DSUDD` TDD、6.7 GHz、3 km/h 步行速度、单流全码本（TPMI 0–27）、满功率模式（`full_power`）**，在 **Sionna 2.2 / PyTorch**（`sionna-no-rt 2.2.0` + `torch 2.15.0+cpu`，Python 3.14）上开启 **`--channel-evolution continuous`（跨周期连续移动信道）** 直接生成。

Sionna 2.2 使用 PyTorch 随机数流，相同种子可在同一后端与环境中精确重放；跨后端对照需共享实际信道、发送比特和接收噪声。内置信道显式选用 TR 38.901 V16.1 参数表并保留 TDL 直达径的 π/4 入射角，同时沿用 Sionna 2.2 按移动发射端离开方向计算上行 CDL 多普勒的物理修正。瀑布图修订版 10 支持更换 CPU 线程数后续跑，并逐点校验仿真配置、信道库和测量值。修订版 9 及更早的任务请使用新输出目录，可通过 `--snr-from` 复用原采样网格。详见[迁移验证与 CPU 实测](docs/sionna2-validation.md)。

### 1. 理想信道估计（ICE）vs 实际信道估计（RCE）吞吐量对比

<p align="center">
  <img src="docs/figures/thp_vs_snr_ice_rce_continuous.png" alt="PUSCH Throughput vs SNR | SRS and DM-RS ICE vs RCE | Continuous CIR" width="94%">
</p>

> `ICE` 表示理想信道已知，`RCE` 表示基于导频的实际信道估计。四条曲线分别组合 **SRS（预编码选择）** 与 **DM-RS（数据解调）** 的理想/实际估计方式，直观呈现两阶段各自的链路开销。

- **仿真配置**：4 根发射天线共用 1 个 SRS 资源（comb-2、4 个连续重复符号、正交循环移位 `0/2/4/6`，含公共时延相位斜率补偿），在 `DSUDD` 每个 `S` 时隙发送一次（周期 5 时隙 = 2.5 ms）；接收端采用时频可分离 DM-RS LMMSE，外环控速目标 BLER 为 10%。整条连续轨迹含 240 个预热块与 300 个评估块（完整计入 300 个 `DSUDD` 周期共 1,500 时隙，单次移动场景 `seed=20261112`），图中误差棒为块长 10 个 SRS 周期（25 ms，覆盖 6.7 GHz / 3 km/h 下约 22.7 ms 相干时间）的 95% 循环块 Bootstrap 置信区间。
- **主要现象**：低信噪比下四条曲线层次清晰。在该轨迹的 −26 dB 处，全理想估计（2.422 Mbps）领先全实际估计（1.913 Mbps）**0.509 Mbps**；仅将 DM-RS 切换为实际 LMMSE 估计时吞吐量下降 **0.317 Mbps**，仅将 SRS 切换为实际估计时下降 **0.200 Mbps**。随着信噪比升高，估计误差逐步收敛，自 −4 dB 起四条曲线共同达到 MCS 28 理论物理上限（**15.158 Mbps**，37,896 bit / 2.5 ms，零错块区间宽为 0）。

| 参考 SNR | SRS ICE + DMRS ICE | SRS RCE + DMRS ICE | SRS ICE + DMRS RCE | SRS RCE + DMRS RCE |
| :---: | :---: | :---: | :---: | :---: |
| **−26 dB** | 2.422 Mbps *(10.7%)* | 2.222 Mbps *(11.3%)* | 2.105 Mbps *(10.7%)* | 1.913 Mbps *(11.0%)* |
| **−20 dB** | 5.267 Mbps *(10.7%)* | 5.185 Mbps *(10.7%)* | 5.045 Mbps *(11.0%)* | 4.956 Mbps *(11.0%)* |
| **−12 dB** | 10.566 Mbps *(11.0%)* | 10.603 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* |
| **−4 / 0 dB** | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* |

> 表中括号内斜体百分比为对应信噪比下的实测评估 BLER（外环目标 10%）；吞吐量为计入全部 TDD 时隙的真实吞吐量（`thp_wall_clock_mbps`）。

<details>
<summary>点击展开：运行此场景的完整命令</summary>

```bash
python run_ice_rce.py --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --warmup-tb 240 --num-tb 300 --channel-evolution continuous --workers 10
```

> 省略 `--snr` 时默认扫描内置 10 个信噪比点（−26 至 0 dB）；可按本机物理 CPU 核数调整 `--workers`（不超过 SNR 点数，不影响最终数值），或传入 `--seeds 101,102,103` 自动运行多条独立移动轨迹并输出跨场景 Student-t 95% 置信区间汇总。四种 ICE/RCE 组合按 SNR 分组在同一进程内共享物理信道与无噪发射信号，并各自维护独立的接收机与 OLLA 状态。

</details>

---

### 2. MCS 表 1 全档位（MCS 0–28）BLER 瀑布图

<p align="center">
  <img src="docs/figures/bler_waterfall_mcs_table1_continuous.png" alt="NR PUSCH BLER Waterfall | MCS Table 1 | Continuous CIR" width="98%">
</p>

- **仿真配置**：依次固定 MCS 0 至 28（覆盖 QPSK / 16-QAM / 64-QAM），在共享连续信道库上每个采样点评估 **512 个连续传输块**（约 1.28 秒轨迹），跨 SNR 与跨 MCS 均按物理传输块索引配对标准化接收噪声与净荷前缀，并在陡降区间自动二分加密至 `0.25 dB` 步长（全表共实测 446 个点）。预编码由含噪 4 端口 SRS（每 5 时隙一次）选出，解调采用 DM-RS LMMSE。每条曲线首次出现「零错块」的位置以倒三角标出（在独立同分布二项假设下的名义 95% 置信上界约 0.58%，即 $3 / 512$；连续轨迹因相邻块存在时间相关性，真实统计上界会更宽）。
- **主要现象**：29 条曲线从 −28.1 dB 平滑排布至 −5.9 dB，总跨度约 **22.2 dB**，10% BLER 拐点随 MCS 严格单调递增。全表曲线均收敛至极低误块区（MCS 2–28 全部下降至零错块，零错块前最后非零误块率最高仅 1.2%、中位数 0.4%；MCS 0 与 MCS 1 在 −25 dB 已降至 0.20%，即 `1/512` 错块，满足自适应尾端停机阈值）。采用 DM-RS LMMSE 时，QPSK 顶档（MCS 9）与 16-QAM 起步档（MCS 10）的 10% BLER 门限分别为 −21.29 dB 和 −21.06 dB，仅相隔 **0.23 dB**，调制切换边界过渡平滑、无曲线倒挂。

| 代表档位 | 调制方式 | 传输块大小 (bits) | 10% BLER 对应参考 SNR |
| :---: | :---: | :---: | :---: |
| **MCS 0 / 5 / 9** | QPSK | 1,672 / 5,120 / 9,224 | −28.09 / −24.66 / −21.29 dB |
| **MCS 10 / 16** | 16-QAM | 9,224 / 17,928 | −21.06 / −16.18 dB |
| **MCS 17 / 24 / 28** | 64-QAM | 17,928 / 31,240 / 37,896 | −15.60 / −9.54 / −5.92 dB |

> [!NOTE]
> 以上两张示例图均基于 `seed=20261112` 的单条连续移动信道轨迹。如需多场景统计均值与跨场景置信区间，可直接在 `run_uplink.py` / `run_ice_rce.py` 中传入 `--seeds`（或用 `aggregate_seeds.py` 汇总已有的不同种子目录），详见[建模范围与参考标准](#建模范围与参考标准)中的统计提示。

<details>
<summary>点击展开：运行此场景的完整命令（支持断点续跑，16 核 CPU 参考耗时约 2.5–3 小时）</summary>

```bash
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16
```

</details>

---

## 核心能力与系统架构

```mermaid
flowchart LR
  CIR["3GPP 信道模型<br/>AWGN / TDL / CDL / Custom<br/>每周期独立 & 跨周期连续"] --> SRS["多端口 SRS 探测<br/>comb-2 + 循环移位<br/>实际 RCE / 理想 ICE"]
  SRS --> LA["链路自适应<br/>PRB Gram 去噪偏 + MI SINR<br/>TPMI / Rank 选择"]
  LA --> TX["Sionna NR PUSCH 发射机<br/>LDPC / 扰码 / QAM / 预编码<br/>标准 TBS/BG + 低码率 RV0"]
  TX --> CH["OFDM 频域信道<br/>叠加 AWGN 噪声"]
  CIR --> CH
  CH --> RX["接收机<br/>DM-RS LMMSE / LS / 理想 CSI<br/>单流无偏检测 + LDPC 译码"]
  RX -->|"ACK/NACK 反馈"| MCS["在线外环控速<br/>动态调 MCS / 稳住目标 BLER"]
  MCS --> TX
  RX --> OUT["结果与图表<br/>BLER / 真实吞吐 / 95% 置信区间<br/>PNG / PDF / CSV / JSON"]
```

| 模块 | 核心特性与实现要点 |
| :--- | :--- |
| **标准 NR PUSCH 物理层** | 基于 Sionna 2.2 原生上行链路（扰码、QAM、层映射、Type-I 码本预编码、DM-RS、20 迭代 LDPC），同时修正 Sionna 在 3GPP TS 38.214 §5.1.3.2 传输块大小（TBS）量化舍入与 TS 38.212 §6.2.2 LDPC BG1/BG2 边界选择上的偏差，并补齐低码率 RV0 速率匹配（QPSK–256-QAM，覆盖 MCS 表 1/2/3；48 PRB 全时隙单层各档及典型 TBS/BG 边界档位的 RV0 码字已与 MATLAB 5G Toolbox `nrTBS` / `nrULSCH` 逐比特核对一致）。 |
| **单资源多端口 SRS 探测** | 按 3GPP TS 38.211 / TS 38.214 建模：1/2/4 根发射天线共用 1 个 SRS 资源（comb-2、带宽配置 `B_SRS = 0`、不跳频、占 1/2/4 个连续重复符号），通过正交循环移位（`0` / `0,4` / `0,2,4,6`）区分端口，总发射功率按端口均分（每端口功率为 $1 / N_{\mathrm{ap}}$）。解扩前先跨接收天线与端口汇聚相邻块相关性估计公共传播时延相位斜率并做单位模去旋转，插值后再恢复相位斜率，显著抑制大时延扩展下的循环移位端口间泄露且保持 AWGN 噪声方差精确不变；理想与实际 SRS 统一采用 12 子载波 PRB 级平均 Gram 评分（实际 SRS 额外扣除噪声能量偏置），确保零估计误差极限下二者一致。 |
| **DM-RS LMMSE 估计与检测** | 内置支持 **Rank 1–4**（Config Type 1/2、Length 1/2）的时频可分离 **DM-RS LMMSE**（结合指数功率时延谱与 Jakes 多普勒先验），在同一 CDM 组内按求和协方差特征基联合分离 FD-OCC / TD-OCC 端口（无平坦衰落近似、消除大时延扩展下的端口泄露），同步输出信道估计值与估计误差方差，并支持在同一信道上对比 LS 与理想 CSI。LS 按发送端 DM-RS 掩码解扩，保留接收端幅度恰好为零的有效导频；接收检测对单流采用无偏 `RankOneDetector`，对 Rank 2–4 多流采用 `MultiRankLmmseDetector`（数据 RE 预提取 + 对角协方差白化 + $L \times L$ Gram 求解，$O(N_{\mathrm{rx}} L^2 + L^3)$ 复杂度，免构造 $N_{\mathrm{rx}} \times N_{\mathrm{rx}}$ 协方差矩阵），无缝扩展至 32R / 64R / 128R / 256R 大规模接收阵列。 |
| **统一符号时钟与连续信道演化** | 固定授权与自适应模式均统一采用 TS 38.211 §5.3.1 常规 CP 符号起始时刻（与带宽/PRB 数无关）解析求值内置 CDL/TDL，自定义 CIR 统一按 `14 / slot_duration_s` 采样。除默认的每周期独立刷新外，`ContinuousCir` 支持预热与测量阶段沿同一条物理移动轨迹连续推进，内置 CDL/TDL 内存占用恒为 $O(1)$。 |
| **公平配对与统计评估** | 自适应与对比实验按物理时隙共享同一 CIR、标准化 SRS 噪声与标准化 PUSCH 接收噪声，不同码本/MCS 授权统一截取同一净荷比特流前缀；单次运行自动输出考虑 OLLA 记忆 $n^{1/3}$ 与连续信道相干时间 $0.423 / f_D$ 的 **95% 循环块 Bootstrap** 吞吐量置信区间及配对差值，并支持通过 `--seeds` 或 `aggregate_seeds.py` 汇总多条独立信道场景的均值与 Student-t 95% 置信区间。 |

---

## 环境安装

推荐使用 Python 3.14 的免射线追踪环境。Python 3.15 使用完整 Sionna 发行包。两个环境均以 PyTorch 2.15 运行 PUSCH，默认使用 CPU。

```bash
git clone https://github.com/zhangzij15/nr-pusch-baseline.git
cd nr-pusch-baseline
conda create -n pusch_sionna2 -c conda-forge python=3.14.10 pip -y
conda activate pusch_sionna2
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

使用 **Python 3.15.2 + Sionna 2.2.1** 时，在仓库目录执行以下命令。Windows 的 h5py 由 conda-forge 提供。在这个环境中使用 PyPI 的 NumPy wheel，它自带 OpenBLAS；这样可以避免 Conda 的 BLAS DLL 与 PyTorch 冲突。

```bash
conda create -n pusch_sionna2_py315 -c conda-forge python=3.15.2 h5py=3.16.0 "libblas=*=*openblas" pip -y
conda activate pusch_sionna2_py315
python -m pip install --force-reinstall --no-deps --only-binary=:all: numpy==2.5.5
python -m pip install -e .
```

> [!TIP]
> **100% 纯 Python 运行，无需 MATLAB，也不强制 GPU。** 普通多核 CPU 电脑或服务器均可直接运行，脚本会根据 `--workers` 自动配置 PyTorch 线程池与 BLAS 单线程环境变量，防止多进程互相争抢核心；亦可通过 `--intra-threads` / `--inter-threads` 显式微调。

运行摘要记录后端、设备和库版本。CPU 验证使用 `PUSCH_DEVICE=cpu`（默认）；已配置 CUDA 版 PyTorch 的环境可显式选择 `PUSCH_DEVICE=cuda`（或 `PUSCH_DEVICE=cuda:0`）。本次迁移的回归和计时在 CPU 上完成。

---

## 快速上手

以下命令均在**仓库根目录**执行，统一写成单行，Linux / macOS / Windows PowerShell / CMD 均可直接复制运行。每次运行默认在 `./results/` 下新建带 UTC 时间戳的输出目录（如 `results/pusch_<UTC>/`、`results/uplink_<UTC>/`、`results/ice_rce_<UTC>/`、`results/mcs_waterfall_<UTC>/`），**不会覆盖历史结果**。

| 实验目标 | 入口脚本 | 主要产物 | 参考耗时（多核 CPU） |
| :--- | :--- | :--- | :---: |
| 环境冒烟 / 单场景仿真 | `python -m pusch_baseline` | BLER / 吞吐曲线 + CSV / JSON | ~5 秒 |
| 三套上行码本对比（Full / Partial / Non-coherent） | `python run_uplink.py` | 三码本对比图 + 配对差值表（支持 `--seeds` 聚合） | 1–10 分钟 |
| SRS / DM-RS 理想 vs 实际估计（4 曲线） | `python run_ice_rce.py` | 含低 SNR 放大图的 4 曲线对比图（支持 `--seeds` 聚合） | 2–10 分钟 |
| MCS 表 1 全 29 档 BLER 瀑布图 | `python run_mcs_waterfall.py` | 29 曲线瀑布图（PNG + PDF，可续跑） | 30 分钟–3 小时 |
| 已有不同种子目录汇总 | `python aggregate_seeds.py` | 跨场景均值图 + Student-t 95% CI + 汇总 CSV / JSON | <1 秒 |

> [!NOTE]
> 当 `--snr` 或 `--snr-db` 的首个数值为负数时，请务必使用等号连接（例如 `--snr=-16,-8,0`），避免命令行解析器将负号误判为新选项。

### 1. 5 秒环境冒烟测试

```bash
python -m pusch_baseline --snr=-25,25 --num-tb 4 --batch-size 2
```

（若已执行 `pip install -e . --no-deps`，也可直接运行 `pusch-baseline --snr=-25,25 --num-tb 4 --batch-size 2`。）

### 2. 三组上行码本对比（`run_uplink.py`）

默认加载 [cdl_c_4t64r_codebooks.json](pusch_baseline/configs/cdl_c_4t64r_codebooks.json)（4T64R CDL-C、48 PRB、`DSUDD`、单流、目标 BLER 10%），在完全配对的信道上同步对比 **全相干码本（TPMI 0–27）**、**部分 + 非相干（TPMI 0–11）** 和 **仅非相干（TPMI 0–3）**：

```bash
# 快速试跑
python run_uplink.py --snr=-16,-8,0 --warmup-tb 30 --num-tb 20

# 默认配置并行运行（可改 --seed 切换信道场景）
python run_uplink.py --workers 4 --seed 20261112

# 开启跨周期连续信道演化
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --workers 3

# 多随机种子独立场景自动汇总（输出各 seed_<id>/ 与 aggregate/ 目录）
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seeds 101,102,103 --workers 3

# 进阶测试：随机终端朝向 + Rel-15 单端口功率上限（per_port）
python run_uplink.py --snr=-16,-8,0 --warmup-tb 200 --num-tb 240 --ue-yaw-offsets=0,30,60,90,120,150,180,210,240,270,300,330 --tx-power-mode per_port --workers 3

# 切换 32R / 128R / 256R 基站接收阵面（使用内置配置或 CLI 覆盖；未显式传入 --snr 时自动按阵列增益平移参考 SNR）
python run_uplink.py --config pusch_baseline/configs/cdl_c_4t128r_codebooks.json --warmup-tb 30 --num-tb 20
python run_uplink.py --rx-ant 256 --warmup-tb 30 --num-tb 20
python run_uplink.py --bs-panel 8x16xdual --snr=-26,-18,-10 --warmup-tb 30 --num-tb 20
```

> 若已有多个仅 `seed` 不同的历史结果目录（支持 `run_uplink.py`、`run_ice_rce.py` 或 `python -m pusch_baseline` 产物），也可直接离线汇总：
> `python aggregate_seeds.py dir_seed1 dir_seed2 dir_seed3 --output-dir results/multi_seed_agg`

汇总时会逐个种子核对 SNR 网格、传输块数、错块数、BLER 和吞吐量。配置了固定 TB 数的测量必须跑满。若启用提前停止，实际 TB 数和错块数必须达到相应门限。已标记裁剪区间的历史结果按记录的区间校验，不能与完整测量混合汇总。

程序会在每个种子内检查各方案的测量起点、运行环境和物理信道配置。使用相同 SRS 估计方式时，还会核对已记录的信道指纹。串行和并行 `--seeds` 任务均在汇总校验通过后才写入各个种子的结果。

CSV 导出时，可能被表格软件识别为公式的文本标签会加上前导单引号。负数测量值保持数值格式。需要原始标签时请读取 `summary.json`。

**跨入口比较时请对齐 TPMI 候选集。** 省略 `adaptation.rank_tpmi_candidates` 时，`simulate()` 和 `run_uplink.py --single` 只使用配置中的 Rank 和 TPMI。`run_ice_rce.py` 和 `run_mcs_waterfall.py` 会展开所选 Rank 的全部候选（四端口 Rank 1 为 28 个）。`run_uplink.py` 默认分别评估三组码本。

### 3. SRS / DM-RS 的 ICE vs RCE 四曲线对比（`run_ice_rce.py`）

省略 `--snr` 时，默认在 4T64R 下扫描内置 10 个信噪比点（`−26, −24, −22, −20, −16, −12, −8, −6, −4, 0 dB`）；在 32R / 128R / 256R CDL 配置下会按阵列增益自动平移（32R 为 `−23..+3 dB`，128R 为 `−29..−3 dB`，256R 为 `−32..−6 dB`），显式传入 `--snr` 时始终按用户输入执行：

```bash
# 快速运行（连续信道模式，约 2 分钟）
python run_ice_rce.py --snr=-26,-20,-12,-4 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4

# 切换 128R / 256R 阵面（自动按阵列增益平移默认 10 点 SNR 网格）
python run_ice_rce.py --rx-ant 128 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4

# 完整 10 点高精度扫频（示例图 1 的仿真参数）
python run_ice_rce.py --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --warmup-tb 240 --num-tb 300 --channel-evolution continuous --workers 10
```

### 4. MCS 表 1 BLER 瀑布图（`run_mcs_waterfall.py`）

支持逐点断点续跑（中断后使用相同 `--output-dir` 与参数重新运行即可自动续算），并通过 `--snr-step`（可选 `1` / `0.5` / `0.25` / `0.125` dB）在曲线陡降区间自动二分加密。省略 `--snr-db` 与 `--snr-from` 时，CDL 默认扫频范围按基站接收天线数自动对齐（32R `−33..15 dB`、64R `−36..12 dB`、128R `−39..9 dB`、256R `−42..6 dB`）。大阵面长轨迹的共享信道与噪声内存映射文件体积较大（48 PRB、512 TB 下 128R 约需 21.1 GB，256R 约需 **42.3 GB / 39.4 GiB**），超过 4 GiB 时脚本会主动提示预计磁盘占用，可通过 `--bank-dir` 将临时信道库放到空间充裕的磁盘分区：

```bash
# 快速 29 档瀑布图（1 dB 步长）
python run_mcs_waterfall.py --num-tb 128 --channel-evolution continuous --workers 8

# 高精度平滑 29 档瀑布图（512 TB + 0.25 dB 自适应加密，示例图 2 同款命令；16 核 CPU 约 2.5–3 小时）
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16

# 256R 阵面瀑布图并指定临时信道库目录（避免占用系统盘 %TEMP%）
python run_mcs_waterfall.py --config pusch_baseline/configs/cdl_c_4t256r_codebooks.json --num-tb 128 --bank-dir D:/scratch --workers 8

# 只测指定几个 MCS 档位并切换估计器（ls / lmmse / perfect）
python run_mcs_waterfall.py --mcs 9,10 --estimator lmmse --snr-db=-25,-23,-21,-19,-17,-15 --num-tb 128 --workers 2 --output-dir results/dmrs_lmmse_check
```

### 5. 单场景命令行（`python -m pusch_baseline`）

```bash
# 只校验配置文件与参数，不执行仿真（支持 --rx-ant / --bs-panel 覆盖检查）
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --rx-ant 128 --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --bs-panel 8x16xdual --check

# TDL 2T2R 双流固定 MCS 场景，仅输出吞吐量曲线
python -m pusch_baseline --config pusch_baseline/configs/tdl_2x2.json --metric thp

# TDD DSUDD 门限式自适应快速试跑
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r_dsudd.json --snr=0 --num-tb 5

# 长扫点 OLLA 配置快速试跑（自动收缩稳定性窗口，防三窗口校验报错）
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --snr=-12 --warmup-tb 30 --num-tb 30
```

<details>
<summary>点击展开：常用命令行参数速查表</summary>

| 参数 | 适用脚本 | 作用 |
| :--- | :--- | :--- |
| `--config PATH` | 全部仿真脚本 | 指定 JSON 场景配置文件 |
| `--rx-ant INT` | 全部仿真脚本（与 `--bs-panel` 互斥） | 覆盖基站接收天线数：CDL 支持标准 `32/64/128/256`（映射为标准单/双极化阵面，省略 `--snr` 时按阵列增益自动平移默认 SNR，显式 `--snr` 始终原样生效）；AWGN/TDL 接受 `1–65536` 的正整数 |
| `--bs-panel SPEC` | 全部仿真脚本（与 `--rx-ant` 互斥） | 覆盖 CDL 基站阵面尺寸与极化，格式 `ROWSxCOLS[xPOL]`（如 `4x8`、`8x16`、`16x16`、`4x4xdual`、`4x8xdual`、`8x8xdual`、`8x16xdual` / `xcross`） |
| `--output-dir PATH` | 全部脚本（含 `aggregate_seeds`） | 指定结果保存目录（除瀑布图续跑外须为新目录） |
| `--bank-dir PATH` | `run_mcs_waterfall` | 指定临时共享信道/噪声 memmap 所在父目录（默认系统临时目录；128R/256R 大 TB 瀑布图建议指向空间充裕磁盘） |
| `--snr` / `--snr-db` | 全部仿真脚本 | 覆盖信噪比列表，负数开头需用等号（如 `--snr=-20,-12,-4`） |
| `--num-tb` / `--warmup-tb` | 全部仿真脚本（`--warmup-tb` 限含 OLLA 脚本） | 覆盖评估 / 预热传输块数量；开启 OLLA 稳定性门限时自动收缩统计窗口 |
| `--channel-evolution` | 三个 `run_*.py` | 选择 `per_period`（每周期独立刷新）或 `continuous`（跨周期连续轨迹） |
| `--tx-power-mode` | `run_uplink` / `run_ice_rce` | 选择 `full_power`（Rel-16 满功率）或 `per_port`（Rel-15 单端口功率上限） |
| `--ue-yaw-offsets` | `run_uplink` / `run_ice_rce` | CDL 终端随机方位角偏移列表（单位：度） |
| `--snr-step` / `--snr-from` | `run_mcs_waterfall` | 陡降区自动加密步长（`1/0.5/0.25/0.125`）或复用已有 `summary.json` 网格 |
| `--single` | `run_uplink` | 仅按配置文件自身候选跑单条曲线（不做三码本对比） |
| `--check` | `python -m pusch_baseline` | 只校验配置和命令行覆盖值，包括所选精度下的噪声方差范围 |
| `--seed INT` | 全部仿真脚本 | 指定单个随机种子 |
| `--seeds LIST` | `run_uplink` / `run_ice_rce` | 逗号分隔的多个随机种子（与 `--seed` 互斥）；逐种子写入 `seed_<id>/` 并在 `aggregate/` 输出跨场景均值与 Student-t 95% 置信区间 |
| `--workers INT` | 三个 `run_*.py` | 并行进程数上限（上行码本与 ICE/RCE 按 SNR 分组，瀑布图按 MCS 行分组） |
| `--intra-threads INT` / `--inter-threads INT` | 三个 `run_*.py` | 显式设置每进程的 PyTorch 算子内 / 算子间线程数（优先于对应环境变量） |
| `--compile-phy` | `run_uplink` / `run_ice_rce` / `python -m pusch_baseline` | 自适应场景可选：将 PUSCH 发射、信道作用、接收与判错编译为 PyTorch 图执行（数值与默认模式一致） |

</details>

> [!TIP]
> **无损仿真加速与并行调优**：
> - **默认开启的共享复用与预编码折叠**：`run_uplink.py` 与 `run_ice_rce.py` 按 SNR 分组在进程内复用 CIR、预处理后的 SRS 导频观测及同授权无噪发射信号；Rank 1/2/4 码本自适应链路将预编码矩阵折叠进等效信道，使所有 TPMI 共享同一 `PuschLink` 实例与图缓存（大幅降低构建与追踪开销）；`run_mcs_waterfall.py` 在全功率自适应网格下按需计算实际测量 SNR 的预编码权重，并通过跨进程文件缓存共享。
> - **可选图执行（`--compile-phy`）**。自适应链路首次调用时初始化 Sionna 缓冲区，后续以 `torch.compile` 的 eager 后端捕获完整 FX 图。可通过 `simulate(cfg, compile_phy=True)` 启用。默认使用 PyTorch 即时执行，短任务可省去建图耗时。
> - **线程精细控制**：三个 `run_*.py` 入口支持用 `--intra-threads` 与 `--inter-threads` 覆盖默认线程配置，便于在不同核数与内存带宽机器上压满吞吐。

---

## 信道演化模式与信道预测接口

通过配置文件中的 `adaptation.channel_evolution` 或命令行 `--channel-evolution`，可在两种信道演化模式间一键切换：

| 模式 | 信道演化方式 | 内存占用 | 适用场景 |
| :--- | :--- | :---: | :--- |
| **`per_period`**（默认） | 每个 SRS 周期重新采样一次小尺度衰落，仅在单周期内部保持时间连续 | $O(1)$ | 快速遍历多衰落状态，比较算法长期平均性能 |
| **`continuous`** | 预热与测量沿同一条物理移动轨迹连续推进，内置 CDL/TDL 按 TS 38.211 常规 CP 符号起点解析采样 | 内置 CDL/TDL 为 $O(1)$ | **信道预测（CSI Prediction）**、时变跟踪、移动性评估 |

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

### 在 Python 脚本中调用与接入自定义信道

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

---

## 目录结构

> 完整仓库路径索引（含「按任务快速找文件」、7 层模块地图、13 套配置对照、5 大功能域 33 个测试文件映射与本地结果目录规范）请查阅 **[docs/INDEX.md](docs/INDEX.md)**；本地历史与现行实验归档清单位于 `results/INDEX.md`（Git 忽略）。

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
└── pusch_baseline/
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
    └── tests/                    # 33 个纯 Python 单元测试文件（共 342 项测试）与并行运行入口 run_parallel.py
```

---

## 内置配置与口径说明

### 内置配置文件（共 13 套）

| 配置文件 | 基站阵面（`bs_panel`） / 相对 64R 增益 | 默认 SNR 范围与适用场景 |
| :--- | :---: | :--- |
| [awgn_siso.json](pusch_baseline/configs/awgn_siso.json) | 1T1R | `−6..6 dB`；AWGN、24 PRB、固定 MCS 5（默认冒烟配置） |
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

> 所有内置 CDL 配置沿用 TR 38.901 阵元方向图（`38.901`）、`0.5λ` 水平间距、`1.5λ` 垂直间距、10° 机械下倾与单极化 `"V"`；若需双极化 `±45°` 交叉阵面（如 32R `4x4xdual`、64R `4x8xdual`、128R `8x8xdual`、256R `8x16xdual`），可直接通过 CLI `--bs-panel` 或 JSON `channel.bs_panel` 配置。

<details>
<summary>点击展开：JSON 配置核心字段一览（严格校验，未知字段直接报错，省略项取默认值）</summary>

配置、结果摘要和检查点的 JSON 最多允许 128 层对象或数组嵌套。读取时会拒绝重复键和超出双精度有限范围的数值。范围内的整数保持原有精度。

| 配置节 | 关键字段与说明（完整定义见 [config.py](pusch_baseline/config.py)） |
| :--- | :--- |
| `carrier` | `subcarrier_spacing_khz`（15/30/60/120）、`n_size_grid`（连续分配 PRB 数，1–275）、`cell_id`、`slot_number` |
| `pusch` | `num_antenna_ports`（1/2/4）、`rank`（1–4）、`precoding`（`codebook`/`non-codebook`）、`tpmi`、`mcs_table`（1/2/3）、`mcs_index`、`mapping_type`（A/B）、`symbol_allocation`、`dmrs` |
| `channel` | `kind`（`awgn`/`tdl`/`cdl`/`custom`）、`profile`（A–E）、`delay_spread_ns`、`carrier_frequency_ghz`、`ue_speed_kmh`、`estimator`（`lmmse`/`ls`/`perfect`）、`normalize`、`ue_panel`、`bs_panel`、`ue_yaw_offsets_deg` |
| `sweep` | `snr_db`、`num_tb_per_snr`、`batch_size`（固定授权用）、`seed`、`target_block_errors`、`min_tb_per_snr`、`ul_duty_cycle` |
| `adaptation` | `tdd_pattern`（如 `DSUDD`）、`srs_period_slots`（TDD 下为两次 SRS 探测的最小间隔，单位为时隙）、`srs_start_symbol`、`srs_sequence_id`、`srs_estimator`（`real`/`perfect`）、`channel_evolution`（`per_period`/`continuous`）、`tx_power_mode`（`full_power`/`per_port`）、`rank_tpmi_candidates`、`mcs_indices`、`mcs_thresholds_db`、`sinr_margin_db`、`olla` |
| `adaptation.olla` | `control`（`mcs_index`/`sinr_margin`）、`mcs_axis`（`ladder`/`index`）、`target_bler`、`tolerance`、`warmup_tb`、`window_tb`、`step_mcs`、`max_mcs_spread` |

</details>

### 关键物理口径与输出产物

- **参考 SNR 口径**：基站单根接收天线每复数 RE 的噪声方差固定为 $\sigma_n^2 = 10^{-\mathrm{SNR}_{\mathrm{dB}}/10}$。
  - **自适应 / 码本对比 / 瀑布图模式**：参考发射功率对应终端单个数据 RE 的总功率预算（固定为 1，预编码和过信道之前）。
  - **固定授权模式（无 `adaptation`）**：沿用 Sionna 原生约定，每层 QAM 符号平均能量为 1 后直接乘 38.211 预编码矩阵 $W$；实际总数据 RE 发射功率 $\lVert W \rVert_F^2$ 记录在 `metadata.pusch.effective_tx_data_re_power` 中（内置 `awgn_siso`、`tdl_2x2` 和 `cdl_c_4t64r` 均恰好为 1）。
  - 因参考 SNR 未计入基站多天线合并增益与 38.901 阵元方向图增益，大规模接收阵列的工作点落在负参考 SNR 区间：单极化 UPA 理论合并增益随接收天线翻倍每次递增约 3 dB（**32R 约 15 dB、64R 约 18 dB、128R 约 21 dB、256R 约 24 dB**）。需注意在 128R/256R 的极低负参考 SNR 工作区，单天线导频信噪比同步降低，SRS/DM-RS 实际估计（RCE）相对理想估计（ICE）的损耗会更显著。
- **发射功率模式（自适应模式）**：
  - `full_power`（默认）：PUSCH 预编码矩阵按 $1 / \lVert W \rVert_F$ 归一化，无论选哪个 TPMI，发射端总功率恒为 1（对应 Rel-16 `fullpower` 全功放满功率终端，区别于仅增补特定码字的 Mode 1 或多 SRS 资源的 Mode 2）。
  - `per_port`：限制每根发射天线的平均功率不超过 $1 / N_{\mathrm{TX}}$（对应 Rel-15 各端口均分功放预算；4 端口单流下非相干 / 部分相干 / 全相干的总功率分别为 0.25 / 0.5 / 1.0）。
  - 两种模式下，多端口 SRS 均由全部 $N_{\mathrm{TX}}$ 根天线同时发射，每根天线在活跃 RE 上的功率为 $1 / N_{\mathrm{TX}}$，总活跃 RE 功率为 1。由于 comb-2 仅占一半子载波，SRS 单符号总能量为 PUSCH 的一半；按 38.213 等符号功率口径算，这里的 SRS 导频信噪比设定偏保守约 3 dB。
- **SRS 时序与 TDD 相位**：TDD 下在首个 `S` 时隙发送 SRS，之后每次选取距上次探测至少 `srs_period_slots` 个时隙的首个 `S` 时隙；实际探测间隔由 TDD 图样决定（例如 `DSUDD` 配置为 3 时每 5 个时隙探测一次，而 3GPP TS 38.211 §6.4.1.4.4 的周期 SRS 按配置的周期与偏移确定候选时隙）。每次 TDD 探测从 `srs_start_symbol` 起占用 4 个符号（默认符号 10–13），探测结果在下一个上行 `U` 时隙前生效（未额外建模调度与处理时延 $K_2 / N_2$）。预热结束后，测量阶段在同一物理 TDD 图样相位上无缝衔接，测量轨迹中的 `slot_index` 加上 `metadata.adaptation.measurement_start_slot` 即为从仿真起点计数的物理时隙索引。
- **TBS、基图与低码率口径**：传输块大小严格遵循 3GPP TS 38.214 §5.1.3.2（保留小数 $N_{\mathrm{info}}$ 并执行正向半整舍入），LDPC 基图选择严格遵循 TS 38.212 §6.2.2（按传输块净荷与目标码率判定 BG1/BG2），补齐 Sionna 2.2 在边界量化与低码率 RV0 速率匹配上的差异。
- **BLER 与吞吐量**：CRC 校验失败或译码比特与原始发送比特任一位不符均计为错块。TDD 真实吞吐量（`thp_wall_clock_mbps`）等于正确收到的净荷比特数除以包含 `D`、`S`、`U` 与完整周期首尾空闲时隙在内的全部物理时间（Mbps，不含 HARQ 软合并），确保零错块上限精确对齐物理周期容量且各完整周期簇时隙长度一致。
- **输出文件**：高清曲线图（`THP_vs_SNR*.png` / `BLER_vs_SNR*.png` 及瀑布图 `.pdf`）、扁平数据表（`results.csv`）、方案差值表（`paired_differences.csv` / `throughput_differences.csv`），以及包含完整配置与逐时隙轨迹的 `summary.json`。自适应仿真开启 MCS 稳定性检查时，还会分别记录预热与测量阶段的 SHA-256 指纹。每个指纹覆盖对应估计器的无噪 SRS 观测，以及每个 PUSCH 时隙全部天线、符号和子载波的信道响应。跨版本核对时请先检查 `channel_fingerprint_definition`，旧版对数据时隙仅取首符号的首个子载波。

---

## 运行单元测试

```bash
# 多进程并行运行（推荐，支持任意工作目录）
python -B -m pusch_baseline.tests.run_parallel --workers 4

# 串行逐项运行（与 GitHub Actions CI 一致，在仓库根目录执行）
python -B -m unittest discover -s pusch_baseline/tests -v
```

测试套件涵盖多端口循环移位 SRS 正交性、公共时延斜率补偿（大时延扩展泄露抑制）与跨 SNR 观测复用、固定授权与自适应统一的 NR 常规 CP 符号时钟及 `ContinuousCir` 连续轨迹、Rank 1–4 DM-RS LMMSE 稠密后验一致性、3GPP TBS / BG1-BG2 边界与低码率 RV0 编解码（含 MATLAB `nrTBS`/`nrULSCH` 逐比特校验）、TDD 跨阶段相位衔接与完整周期时隙记账、按物理时隙配对的 PUSCH 噪声与净荷前缀、码本预编码折叠等价性与 `--compile-phy` 图执行逐槽一致性、在线 OLLA 与三窗口稳定性（含连续模式漂移门限适配与预热爬升留白）、循环块 Bootstrap（含相干时间块长规则）与多随机种子聚合（`--seeds` / `aggregate_seeds.py`）、亚 dB 瀑布图跨 MCS 噪声配对 / 批大小无关性 / 短符号授权切片 / 按需权重缓存、运行时线程覆盖以及 ICE/RCE 同信道配对输出，全部在纯 Python 环境下运行，并由 GitHub Actions CI 自动回归验证。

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

不需要。`run_mcs_waterfall.py` 每完成一个 `(MCS, SNR)` 点就原子写入 `mcs_checkpoints/`。在修订版 10 下，使用相同的 `--output-dir` 与仿真参数重新执行即可，允许调整 `--workers` 与线程数。脚本会重放采样规则，核对整条曲线。若整行记录损坏而逐点记录完整，脚本会自动重建整行。若无法校验，脚本会报错并保留原文件。

Python 接口 `simulate_mcs_curve()` 的 `completed_points` 只接受同一配置和信道库返回的未修改记录，包括 `checkpoint_sha256`。固定网格 `snr_points` 中的值不能重复。若信道库记录了 `slot_sha256`，首次测量和续跑都会核对帧内时隙与绝对时隙的顺序。检查点目录及其各 MCS 子目录不能使用符号链接或 Windows 目录联接。

切换接收机、种子或信道库时，请重新测量。旧版结果仍可读取，可在新目录中通过 `--snr-from` 复用其 SNR 网格。

</details>

<details>
<summary><b>Q4：如何接入自己的信道预测或链路自适应算法？</b></summary>

- **评估信道预测算法**：开启 `adaptation.channel_evolution = "continuous"` 并调用 `SoundingChannel`（见上方[信道预测接口](#信道演化模式与信道预测接口)），按精确 OFDM 符号时刻连续获取含噪 SRS 估计与后续真实 PUSCH 信道。
- **接入自定义信道模型**：将 `channel.kind` 设为 `"custom"` 并在调用 `simulate()` 时传入 `channel_model_factory`，同时兼容 `per_period` 与 `continuous` 模式。

</details>

---

## 建模范围与参考标准

- **已覆盖**：单 UE、频域连续 PRB 分配、常规 CP、从符号 0 开始的 Mapping Type A/B、CP-OFDM、每调度时隙单传输块、首传净吞吐量。
- **暂未覆盖**：DFT-s-OFDM、跳频、HARQ 软合并、UCI 复用、多用户 MIMO 调度、大尺度路损/阴影衰落、射频损伤。
- **统计提示**：
  - 在 `continuous` 模式下，单次运行对应一条固定的终端移动轨迹（由 `sweep.seed` 决定初始相位、多径耦合与移动方向）。如需多场景统计均值与跨场景置信区间，可直接在 `run_uplink.py` / `run_ice_rce.py` 中传入 `--seeds`（如 `--seeds 101,102,103`），或使用 `aggregate_seeds.py` 汇总多个仅种子不同的结果目录，输出跨场景均值、标准差、Student-t 95% 置信区间、合并 BLER 与配对差值。
  - 单次运行内的 95% 吞吐量置信区间采用 **SRS 周期循环块 Bootstrap**，块长自动取 $\max(\mathrm{round}(n^{1/3}), \lceil T_c / T_{\mathrm{SRS}} \rceil)$ 并上限于 $\lfloor n / 2 \rfloor$（连续内置衰落下 $T_c = 0.423 / f_D$，同时兼顾外环控速记忆与信道相干时间），反映当前单条轨迹评估阶段的时间波动，不含预热重采样与跨场景差异。
  - 固定 MCS 瀑布图中的零错块倒三角标示的是**独立同分布二项假设下的名义 95% 置信上界**（即 $1 - 0.05^{1/N}$，当 $N = 512$ 时约 0.58%）；在 `continuous` 连续轨迹下，由于相邻传输块存在时间相关性，真实无错置信上界会比该名义值更宽。
- **参考标准**：[3GPP TS 38.211](https://www.3gpp.org/dynareport/38211.htm) · [TS 38.212](https://www.3gpp.org/dynareport/38212.htm) · [TS 38.213](https://www.3gpp.org/dynareport/38213.htm) · [TS 38.214](https://www.3gpp.org/dynareport/38214.htm) · [TR 38.901](https://www.3gpp.org/dynareport/38901.htm) · [Sionna 2.2 发行说明](https://github.com/NVlabs/sionna/releases/tag/v2.2.0)。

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
