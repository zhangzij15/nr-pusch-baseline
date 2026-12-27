# 架构、核心实现与物理口径（Architecture & Implementation Details）

[简体中文 README](../README.md) · [English README](../README_EN.md) · [使用与配置指南](usage.md) · **架构与实现细节** · [仓库路径总索引](INDEX.md) · [Sionna 2.2 迁移报告](sionna2-validation.md)

*English summary: End-to-end 5G NR PUSCH PHY architecture and core algorithm details (TBS/LDPC/LowRateTb, delay-slope CDM SRS, separable/non-separable 2D Wiener DM-RS LMMSE, Rank 1–4 32R–256R detectors, PRB Gram shrinkage, OLLA, FX graph cache), channel evolution & CSI prediction / custom CIR APIs, physical and statistical conventions, 3GPP compliance matrix, and unit test verification.*

**快速跳转**：[端到端链路与核心算法](#端到端链路与核心算法实现) · [信道演化与预测接口](#信道演化csi-预测与外部-cir-接口) · [物理与统计口径](#物理与统计口径) · [3GPP 标准与建模范围](#3gpp-标准对照与建模范围) · [单元测试与验证](#单元测试与验证)

---

## 端到端链路与核心算法实现

```mermaid
flowchart LR
  CIR["3GPP 信道模型<br/>AWGN / TDL / CDL / Custom<br/>per_period & continuous"] --> SRS["多端口 SRS 探测<br/>comb-2 + 循环移位<br/>实际 RCE / 理想 ICE"]
  SRS --> LA["链路自适应<br/>PRB Gram 去噪偏 + MI SINR<br/>TPMI / Rank 选择"]
  LA --> TX["Sionna NR PUSCH 发射机<br/>LDPC / 扰码 / QAM / 预编码<br/>标准 TBS/BG + 低码率 RV0"]
  TX --> CH["OFDM 频域信道<br/>叠加 AWGN 噪声"]
  CIR --> CH
  CH --> RX["接收机<br/>DM-RS LMMSE / LS / 理想 CSI<br/>Rank 1–4 检测 + LDPC 译码"]
  RX -->|"ACK/NACK 反馈"| MCS["在线外环控速<br/>动态调 MCS / 稳住目标 BLER"]
  MCS --> TX
  RX --> OUT["结果与图表<br/>BLER / 真实吞吐 / 95% 置信区间<br/>PNG / PDF / CSV / JSON"]
```

完整 24 个核心模块的 7 层职责映射请参见 [仓库路径总索引](INDEX.md#核心包-pusch_baseline-7-层模块地图7-layer-module-map)。以下分环节说明各核心模块的算法实现要点：

### 1. 发射链路、3GPP TBS、LDPC 与低码率 RV0（[link.py](../pusch_baseline/link.py)、[low_rate_tb.py](../pusch_baseline/low_rate_tb.py)、[fast_ldpc.py](../pusch_baseline/fast_ldpc.py)）

- **标准发射链路与缓存**：基于 Sionna 2.2 原生上行链路（28-bit 并行 Gold PRNG 扰码预填充、QAM、层映射、Type-I 码本预编码、DM-RS、发射资源网格缓存），支持跨时隙与跨空间授权的组件共享复用。
- **精确 TBS 与显式基图判定**：修正 Sionna 2.2 在 3GPP TS 38.214 §5.1.3.2 传输块大小量化（保留小数 $N_{\mathrm{info}}$ 并执行正向半整舍入）与 TS 38.212 §6.2.2 显式 `(TBS, target_coderate)` LDPC BG1/BG2 选择上的边界偏差。
- **不封顶低码率 RV0 速率匹配（`LowRateTb`）**：补齐低码率档位下超越 Sionna 原生 LDPC 码率下限的 RV0 速率匹配，覆盖 QPSK–256-QAM 与 MCS 表 1/2/3；48 PRB 全时隙单层全档位及典型 TBS/BG 边界档位的 RV0 码字已与 MATLAB 5G Toolbox `nrTBS` / `nrULSCH` 逐比特核对一致。
- **边空间精确 LDPC 译码（`FastLDPC5GDecoder` / `FastTBDecoder`）**：采用边空间精确 `boxplus-phi` 20 迭代 5G NR LDPC 译码，消除节点度数补零开销并内置 `±inf`/`NaN` 防护，数值与 Sionna 原生译码精确一致且兼容 `torch.compile(fullgraph=True)`。

### 2. 单资源多端口循环移位 SRS 估计（[srs.py](../pusch_baseline/srs.py)）

- **3GPP 导频结构**：`SrsEstimator` 按 TS 38.211 §6.4.1.4 与 TS 38.214 §6.1.1.1 建模——1/2/4 根发射天线共用 1 个 comb-2、`B_SRS = 0`、非跳频、占 1/2/4 连续重复符号的 SRS 资源，通过正交循环移位（`0` / `0,4` / `0,2,4,6`）区分端口，每端口在活跃 RE 上的发射功率为 $1 / N_{\mathrm{ap}}$。
- **公共时延相位斜率补偿 CDM**：在块 OCC 解扩前，跨全部接收天线与端口汇聚相邻块相关性以估计公共传播时延引起的频域相位斜率，使用单位模旋转因子去旋转后再完成解扩，插值至全带宽后恢复相位斜率。该设计显著抑制大时延扩展下的循环移位端口间泄露，同时保持 AWGN 统计分布与 `error_variance` 精确不变；模块内置连续内存预缓存路径并支持同信道跨 SNR 观测复用。

### 3. DM-RS 信道估计：时频可分离 / 非可分离 2D Wiener LMMSE 与 LS（[dmrs_lmmse.py](../pusch_baseline/dmrs_lmmse.py)、[link.py](../pusch_baseline/link.py)）

- **Rank 1–4 2D Wiener 先验**：`DmrsLmmseEstimator` 支持 Rank 1–4（Config Type 1/2、Length 1/2），采用指数功率时延谱（PDP）与 Jakes 多普勒先验（`dc_null` 时按真实物理子载波坐标构造频域协方差），同步输出信道估计值与估计误差方差。
- **可分离与非可分离 CDM 联合分离**：
  - 同一 CDM 组内先在求和导频协方差的连通分量上对角化（`_cdm_basis`），保留主特征模态并联合分离 FD-OCC / TD-OCC 端口，无需平坦衰落近似、消除大时延扩展下的端口泄露；
  - 对非笛卡尔双符号 CDM 图样，自动走压缩子空间**非可分离 2D 联合特征分解路径**（`_nonseparable_basis`，并利用时间反转对称块结构进一步提速），与全稠密 2D Wiener 后验精确一致；
  - 单流模式走零多余分配快路径，降低大带宽 CPU 内存开销。
- **LS 估计器**：按发送端 DM-RS 掩码解扩，保留接收端信号相消恰好为零的有效导频并正确输出噪声方差。

### 4. 32R–256R 无偏接收检测与软解调（[rank_one_detector.py](../pusch_baseline/rank_one_detector.py)、[multi_rank_detector.py](../pusch_baseline/multi_rank_detector.py)）

- **单流无偏检测（`RankOneDetector`）**：在数据符号预切片上直接执行单流无偏 LMMSE 与精确 1D PAM max-log 软解调（含极值防溢出与零方差保护），完全免除 $N_{\mathrm{rx}} \times N_{\mathrm{rx}}$ 协方差构造。
- **多流大阵列检测（`MultiRankLmmseDetector`，Rank 2–4）**：先提取纯数据 RE，按逐天线对角噪声与 CSI 估计误差方差白化，再在层空间求解 $L \times L$（$L \le 4$）`complex128` Gram 系统（内置混合零/无穷大方差 Schur 补与 7D 广播对齐），将复杂度由 $O(N_{\mathrm{rx}}^3)$ 降至 **$O(N_{\mathrm{rx}} L^2 + L^3)$**，数值等价于 Sionna `LinearDetector("lmmse", "bit", "maxlog")` 且平滑扩展至 32R / 64R / 128R / 256R。
- **向量化 Hermitian Jacobi 特征求解器（`_hermitian_eigh_jacobi`）**：纯 PyTorch `float64/complex128` 实现（支持 $L \le 4$，逐矩阵动态缩放至单位幅值域），规避 CUDA cuSOLVER 批处理 `eigh` 的大额工作区膨胀（约 536 KB/矩阵），在退化谱、秩亏与次正规输入下保持约 `1e-15` 正交精度，并完全兼容 `torch.compile(fullgraph=True)`。

### 5. 链路自适应、在线 OLLA 与三窗口稳态控制（[adaptation.py](../pusch_baseline/adaptation.py)、[olla.py](../pusch_baseline/olla.py)、[mcs_stability.py](../pusch_baseline/mcs_stability.py)）

- **PRB Gram 去噪偏与 TPMI/Rank 选择（`adaptation.py`）**：理想与实际 SRS 统一按 12 子载波 PRB 级平均 Gram 矩阵执行分组 GEMM 评分；实际 SRS 额外应用宽带 Wiener 收缩去噪偏，确保在零估计误差极限下与理想 SRS 一致。通过互信息（MI）等效 SINR 选择最优 `(rank, tpmi)` 与门限 MCS；Rank 1/2 采用闭式向量化路径，遇到极端缩放或 Gram 数值抵消时自动回退至单 PRB 信道域 SVD 并以对数域恢复防下溢。
- **在线外环控速（`McsIndexController` / `OllaController`）**：根据逐 TB 的 ACK/NACK 反馈在线调整连续 `mcs_index` 状态（支持跳过重复 TBS 档位的 `ladder` 轴或原生 `index` 轴）或旧版 `sinr_margin` 偏移，将评估 BLER 稳定在 `target_bler ± tolerance`。
- **三窗口稳态检查（`assess_mcs_stability`）**：检查评估阶段最近 3 个不重叠窗口（窗长 `window_tb`）的 MCS 均值漂移幅度（`max_mcs_spread`）与合并 BLER，判定长轨迹闭环是否达到稳态目标（`at_target`）。

### 6. 无损加速、`--compile-phy` FX 图缓存与 Sionna 2.2 / Waterfall rev-10

- **进程内共享与预编码折叠**：`run_uplink.py` 与 `run_ice_rce.py` 按 SNR 分组复用 CIR、预处理 SRS 观测与同授权无噪发射网格；自适应 Rank 1/2/4 码本将预编码矩阵折叠进等效信道，使同一 `(estimator, rank, MCS, slot)` 下所有 TPMI 共享单个 `PuschLink` 实例。
- **可选 FX 图缓存（`--compile-phy`）**：[link.py](../pusch_baseline/link.py) 中的 `make_adaptive_phy_graph_cache` 在首次调用时以即时执行初始化 Sionna 缓冲区，随后使用 `torch.compile` eager 后端捕获完整 FX 图（Python 接口通过 `simulate(cfg, compile_phy=True)` 开启）。图模式与即时执行逐槽数值一致；CPU 短作业默认关闭以省去建图启动开销。
- **Sionna 2.2 物理口径与 Waterfall rev-10**：内置信道显式选用 TR 38.901 V16.1 参数表、保留 TDL 直达径 $\pi/4$ 入射角，并采用 Sionna 2.2 按移动 UE 离开方向投影上行 CDL 多普勒的物理修正（详尽对照与多普勒消融见 [sionna2-validation.md](sionna2-validation.md)）。MCS 瀑布图修订版 10 支持跨进程按需共享预编码权重缓存（分条锁保护）与全链路逐点校验续跑。

---

## 信道演化、CSI 预测与外部 CIR 接口

通过配置文件 `adaptation.channel_evolution` 或命令行 `--channel-evolution` 可切换两种信道演化模式：

| 模式 | 信道演化方式 | 内存占用 | 适用场景 |
| :--- | :--- | :---: | :--- |
| **`per_period`** *(默认)* | 每个 SRS 周期重新采样一次小尺度衰落，仅在单周期内部保持时间连续 | $O(1)$ | 快速遍历多衰落状态，评估算法长期平均性能 |
| **`continuous`** | 预热与测量沿同一条物理移动轨迹连续推进，内置 CDL/TDL 按 TS 38.211 §5.3.1 常规 CP 符号起点解析采样 | 内置 CDL/TDL 恒为 $O(1)$ | **CSI 预测**、时变信道跟踪、移动性鲁棒性评估 |

*时钟统一性：固定授权与自适应模式对内置 CDL/TDL 均采用与 PRB 数无关的 TS 38.211 §5.3.1 常规 CP 符号起始时刻解析求值；自定义外部 CIR 统一按 `14 / slot_duration_s` 等间隔采样，连续模式会缓存整段自定义轨迹。*

### 研究扩展接口速查

| 研究目标 | 公开 API / 接入点 | 对应模块 |
| :--- | :--- | :--- |
| **AI/ML 信道预测（CSI Prediction）流式数据** | `SoundingChannel`, `sounding_epochs`, `SrsEstimator.estimate_from_pilots` | [adaptive_simulation.py](../pusch_baseline/adaptive_simulation.py) · [srs.py](../pusch_baseline/srs.py) |
| **接入外部自定义信道（射线追踪 / DeepMIMO / 实测 CIR）** | `channel.kind = "custom"` + `simulate(cfg, channel_model_factory=...)` | [simulation.py](../pusch_baseline/simulation.py) · [link.py](../pusch_baseline/link.py) |
| **Python 脚本编排批量仿真与结果导出** | `load_config`, `simulate`, `simulate_codebook_comparison`, `write_results` | [__init__.py](../pusch_baseline/__init__.py) · [outputs.py](../pusch_baseline/outputs.py) |

### 1. 流式导出连续 SRS 观测与真实 PUSCH 信道

使用 `SoundingChannel` 与 `sounding_epochs` 可在任意精确 OFDM 符号时刻按需解析连续移动轨迹，超长时序也不会造成内存膨胀：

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
# total_slots 仅自定义 CIR 需要；内置 CDL/TDL 按需解析，可省略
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

### 2. Python API 编排与外部自定义 CIR 接入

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

如需接入射线追踪（如 Sionna RT）、DeepMIMO 或实测 CIR 数据集，只需将配置 `channel.kind` 设为 `"custom"`，并向 `simulate()` 传入 `channel_model_factory(cfg, resource_grid)`：

- **工厂返回值契约**：返回一个可调用对象，接受 `(batch_size, num_time_steps, sampling_frequency)`，返回复数路径增益张量 `a`（形状 `[B, 1, R, 1, T, P, S]`）与秒级路径时延张量 `tau`（形状 `[B, 1, 1, P]` 或逐天线对时延）；
- **演化模式兼容**：同时支持 `per_period` 与 `continuous`（自适应链路按 `14 / slot_duration_s` 采样）。

---

## 物理与统计口径

### 1. 参考 SNR 校准、32R–256R 阵列增益与 RCE 导频噪声缩放

- **单天线噪声方差定义**：基站单根接收天线每复数 RE 的加性白高斯噪声方差固定为 $\sigma_n^2 = 10^{-\mathrm{SNR}_{\mathrm{dB}}/10}$。
- **发射功率基准**：
  - **自适应 / 码本对比 / 瀑布图模式**：参考发射功率 1 对应终端单个数据 RE 的总功率预算（预编码与过信道之前）；
  - **固定授权模式（无 `adaptation`）**：保留 Sionna 原生约定，每层 QAM 符号平均能量为 1 后直接乘 TS 38.211 预编码矩阵 $W$，实际总数据 RE 发射功率 $\lVert W \rVert_F^2$ 记录在 `metadata.pusch.effective_tx_data_re_power`（内置 `awgn_siso`、`tdl_2x2` 与 `cdl_c_4t*r` 均恰好为 `1.0`）。
- **32R–256R 阵列增益与 RCE 缩放效应**：参考 SNR 未计入基站多天线合并增益与 TR 38.901 阵元方向图增益，因此大阵面工作点落在负参考 SNR 区间而均衡后 SINR 为正。单极化 UPA 理论合并增益随接收天线翻倍递增约 +3 dB（**32R ~15 dB、64R ~18 dB、128R ~21 dB、256R ~24 dB**）。当阵面扩展至 128R/256R 时，工作参考 SNR 下移 3–6 dB，单根天线上每个导频 RE 的信噪比同步降低，使 SRS/DM-RS 实际估计（RCE）相对理想估计（ICE）的损耗在低 SNR 区间更为显著。

### 2. 发射功率模式、TDD SRS 时序与吞吐量口径

- **功率模式（自适应模式）**：
  - `full_power` *(默认)*：PUSCH 预编码矩阵按 $1 / \lVert W \rVert_F$ 归一化，任意 TPMI 的发射端总功率恒为 1（对应 Rel-16 `fullpower` 全功放终端，区别于 Mode 1 码字扩展或 Mode 2 多 SRS 资源）；
  - `per_port`：限制每根发射天线平均功率不超过 $1 / N_{\mathrm{TX}}$（对应 Rel-15 各端口均分功放；4 端口单流下非相干 / 部分相干 / 全相干总功率分别为 `0.25 / 0.5 / 1.0`）；
  - 两种模式下，多端口 SRS 均由全部 $N_{\mathrm{TX}}$ 根天线同时以每端口活跃 RE 功率 $1 / N_{\mathrm{TX}}$ 发射（总活跃 RE 功率为 1；因 comb-2 仅占一半子载波，单符号总能量为 PUSCH 的一半，较 TS 38.213 等符号功率口径偏保守约 3 dB）。
- **TDD SRS 调度与跨阶段相位**：TDD 下在首个 `S` 时隙发送 SRS，之后每次选取距上次探测至少 `srs_period_slots` 个时隙的首个 `S` 时隙（例如 `DSUDD` 配置 `3` 时每 5 时隙探测一次，区别于 TS 38.211 §6.4.1.4.4 按周期与偏移直接定义候选时隙）；每次探测占 4 个符号（默认 10–13），结果在下一个 `U` 时隙前生效（未建模 $K_2/N_2$ 调度与处理时延）。预热结束后，测量阶段在同一物理 TDD 相位无缝衔接，`slot_index + metadata.adaptation.measurement_start_slot` 即为全局物理时隙号。
- **BLER 与真实吞吐量**：CRC 失败或译码比特与原始发送比特任一位不符均计为错块。TDD 真实吞吐量（`thp_wall_clock_mbps`）等于正确收到的净荷比特数除以包含 `D`、`S`、`U` 与完整周期首尾空闲时隙在内的全部物理时间（Mbps，不含 HARQ 软合并），保证零错块上限精确对齐物理周期容量且各完整周期簇等长。

### 3. 公平同槽配对与 SHA-256 信道指纹

- **同槽配对输入（[paired_inputs.py](../pusch_baseline/paired_inputs.py)）**：码本对比、ICE/RCE 与瀑布图按物理时隙/物理 TB 索引隔离 Philox 随机流，生成完全可复现的净荷比特前缀与单位方差复 AWGN，并共享同一物理 CIR 与标准化 SRS 噪声；不同码本/MCS 授权统一截取同一净荷流前缀。
- **双阶段 SHA-256 指纹**：开启 MCS 稳定性检查时，自适应仿真分别记录预热与测量阶段的 SHA-256 信道指纹，覆盖对应估计器的无噪 SRS 观测以及每个 PUSCH 时隙全部天线、OFDM 符号与子载波的频域响应。跨版本对比时请核对 `channel_fingerprint_definition`（早期版本对数据时隙仅采样首符号的首子载波）。

### 4. 循环块 Bootstrap、多种子 Student-t 95% CI 与瀑布图上界

- **单种子循环块 Bootstrap 95% CI（[throughput_statistics.py](../pusch_baseline/throughput_statistics.py)）**：按 SRS 周期分块，块长自动取 $\max(\mathrm{round}(n^{1/3}), \lceil T_c / T_{\mathrm{SRS}} \rceil)$ 并上限于 $\lfloor n / 2 \rfloor$（连续内置衰落下相干时间 $T_c = 0.423 / f_D$，兼顾 OLLA 记忆与信道相干时间）。该区间刻画单条轨迹评估阶段的时间波动，不含预热重采样与跨场景差异。
- **多种子独立场景聚合（[seed_aggregation.py](../pusch_baseline/seed_aggregation.py)）**：`--seeds` 或 `aggregate_seeds.py` 汇总仅 `seed` 不同的多次运行，输出跨场景均值、标准差、Student-t 95% CI、合并 BLER 与配对差值。聚合前逐种子严格核对 SNR 网格、TB 数、早停门限、裁剪窗口一致性、错块数、BLER、吞吐量，以及单种子内各方案的测量起点、运行环境、物理信道配置与（同 SRS 估计器下的）SHA-256 指纹；串行与并行 `--seeds` 均在聚合校验通过后才写入各单种子结果。
- **瀑布图零错块标注**：倒三角标示**独立同分布二项假设下的名义 95% 置信上界**（$1 - 0.05^{1/N}$，$N = 512$ 时约 `0.58%`）；在 `continuous` 轨迹下，相邻传输块的时间相关性会使真实无错上界更宽。

### 5. Waterfall rev-10 检查点、CSV 防注入与原子写盘安全

- **Waterfall rev-10 完整性**：每个检查点记录配置摘要、信道库 `slot_sha256` 与逐点 `checkpoint_sha256`，续跑时重放采样决策并校验检查点与目录树安全性（`check_unlinked_directory_tree` 拒绝符号链接、Windows 目录联接与含 `..` 的逃逸路径）。
- **原子写盘与目录防护（[outputs.py](../pusch_baseline/outputs.py)）**：所有 JSON / CSV / 检查点通过保留 umask 权限的 `atomic_open` 原子落盘（避免半写损坏与竞态覆盖），并在启动仿真前由 `ensure_new_output_dir` 校验目标目录合法性。
- **CSV 防公式注入**：CSV 导出会对可能被表格软件解析为公式的文本标签添加前导单引号，同时保持负数测量值为纯数值格式；如需未转义原始标签请读取 `summary.json`。

---

## 3GPP 标准对照与建模范围

### 3GPP 规范对照矩阵

| 物理层环节 | 3GPP 规范与条款 | 已实现内容 | 范围 / 备注 |
| :--- | :--- | :--- | :--- |
| **波形、CP 与参考信号** | [TS 38.211](https://www.3gpp.org/dynareport/38211.htm) §5.3.1, §6.4.1 | CP-OFDM、精确常规 CP 符号起始时刻、Mapping Type A/B（从符号 0 起）、Config Type 1/2 Length 1/2 DM-RS（Rank 1–4）、comb-2 单资源多端口循环移位 SRS（`B_SRS = 0`，1/2/4 重复符号） | 不含 DFT-s-OFDM、扩展 CP、跳频及 §6.4.1.4.4 周期偏移式 SRS 调度 |
| **信道编码与速率匹配** | [TS 38.212](https://www.3gpp.org/dynareport/38212.htm) §5.4.2.1, §6.2.2 | 显式 `(TBS, target_coderate)` BG1/BG2 判定、精确边空间 20 迭代 `boxplus-phi` 5G NR LDPC 与不封顶低码率 RV0 速率匹配（已与 MATLAB `nrULSCH` 逐比特核对） | 仅首传 RV0 净吞吐量，不含 HARQ 软合并与 UCI 复用 |
| **功率控制与参考口径** | [TS 38.213](https://www.3gpp.org/dynareport/38213.htm) | Rel-16 `full_power` 总功率归一化与 Rel-15 `per_port` 单端口功率上限；多端口 SRS 活跃 RE 均分功率（$1 / N_{\mathrm{TX}}$）；在线 OLLA 闭环控速 | comb-2 SRS 单符号能量较等符号功率口径偏保守约 3 dB；不含闭环 TPC 命令与 $K_2/N_2$ 时延 |
| **TBS、MCS 与码本预编码** | [TS 38.214](https://www.3gpp.org/dynareport/38214.htm) §5.1.3.2, §6.1.1.1 | 正向半整舍入精确 TBS（已与 MATLAB `nrTBS` 核对）、MCS 表 1/2/3（QPSK–256-QAM）、Rank 1–4 Rel-15/16 Type-I 上行码本（Full / Partial / Non-coherent） | 单 UE 频域连续 PRB 分配，每调度时隙单 TB；不含 Rel-16 Mode 1/2 扩展与 MU-MIMO |
| **信道与阵面建模** | [TR 38.901](https://www.3gpp.org/dynareport/38901.htm) V16.1 | 显式 V16.1 参数表 CDL-A–E 与 TDL-A–E、`38.901` 阵元方向图、32R–256R 单/双极化 UPA、Sionna 2.2 离开方向上行 CDL 多普勒、TDL $\pi/4$ 直达径入射角 | 聚焦小尺度衰落与阵面响应，不含大尺度路损/阴影衰落与射频损伤 |

### 明确建模范围

- **已覆盖**：单 UE、频域连续 PRB 分配、常规 CP、从符号 0 开始的 Mapping Type A/B、CP-OFDM、每调度时隙单传输块、首传净吞吐量。
- **暂未覆盖**：DFT-s-OFDM、跳频、HARQ 软合并、UCI 复用、多用户 MIMO 调度、大尺度路损/阴影衰落、射频损伤、闭环 TPC 与 $K_2/N_2$ 处理时延。
- **上游与迁移参考**：[Sionna 2.2 发行说明](https://github.com/NVlabs/sionna/releases/tag/v2.2.0) · [Sionna 2.2 迁移报告](sionna2-validation.md)。

---

## 单元测试与验证

全部 **33 个纯 Python 单元测试文件（352 项测试）** 无需 MATLAB 或 GPU，由 GitHub Actions CI（Ubuntu Py3.14 + Windows Py3.14/3.15）在每次推送时自动回归验证：

```bash
# 多进程并行运行（推荐，按耗时 LPT 调度，支持任意工作目录）
python -B -m pusch_baseline.tests.run_parallel --workers 4

# 全量串行运行（与 GitHub Actions CI 一致，在仓库根目录执行）
python -B -m unittest discover -s pusch_baseline/tests -v

# 单文件定向运行示例
python -B -m unittest pusch_baseline/tests/test_srs.py -v

# CUDA 环境运行示例（需已安装 CUDA 版 PyTorch）
PUSCH_DEVICE=cuda python -B -m pusch_baseline.tests.run_parallel --workers 2
```

### 5 大功能域覆盖总览

完整 33 个测试文件逐项索引见 [仓库路径总索引 · 全部 33 个测试文件索引](INDEX.md#全部-33-个测试文件索引unit-test-index)：

| 功能域 | 文件数 | 测试数 | 核心覆盖范围 |
| :--- | :---: | :---: | :--- |
| **1. PHY 链路、编解码与接收检测** | 7 | 42 | FX 图缓存、信道重放、DM-RS LS、38.214/38.212 低码率 TB（含 MATLAB 逐比特核对）、Rank 1 与 Rank 2–4 LMMSE |
| **2. 连续信道、多端口 SRS 与 DM-RS LMMSE** | 4 | 53 | CDL/TDL 连续轨迹、38.211 常规 CP 时钟、DM-RS LMMSE（可分离/非可分离）、四曲线 ICE/RCE、多端口 SRS |
| **3. 链路自适应、在线 OLLA 与 TDD 调度总控** | 11 | 77 | PRB Gram 去噪偏、TPMI/Rank/MCS 选择、OLLA 控速、三窗口稳态、TDD `DSUDD`、全部 13 套配置校验 |
| **4. MCS 瀑布图、CLI、统计置信区间与汇总** | 6 | 80 | 4 入口默认输出契约、共享信道库、多 RX 阵面 CLI、Bootstrap 95% CI、多种子汇总与修订版 10 断点续跑 |
| **5. 无损加速等价性与全链路硬化回归** | 5 | 100 | Tier 1/2 数值等价性 + PHY / 信道 / 工作流三套审计级数值极值与安全边界回归 |
| **合计** | **33** | **352** | **全量单测套件** |

### 纯 Python 轻量化导入不变量

单测在子进程中强制验证：导入 `pusch_baseline`、`pusch_baseline.config`、`pusch_baseline.outputs` 与 `pusch_baseline.mcs_waterfall_plot` **不得触发**任何重型数值或绘图依赖（`torch`、`sionna`、`tensorflow`、`numpy`、`matplotlib`、`scipy`）。该不变量确保：

1. `python -m pusch_baseline --check` 零仿真配置预检瞬间完成；
2. 多进程入口的 `configure_worker_env()` 一定在 PyTorch / BLAS 初始化线程池之前生效，杜绝线程争抢与 inter-op 线程池提前冻结。
