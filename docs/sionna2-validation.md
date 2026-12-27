# Sionna 2.2 迁移验证

[简体中文 README](../README.md) · [English README](../README_EN.md) · [使用与配置指南](usage.md) · [架构与实现细节](architecture.md) · [仓库路径总索引](INDEX.md) · **Sionna 2.2 迁移验证**

*English summary: Migration validation on 2026-12-02 comparing legacy Sionna 1.2.2 / TensorFlow 2.19.0 (`42f48e6`) against Sionna 2.2 / PyTorch 2.15.0 CPU — fixed-input bit/block parity, 5-seed closed-loop ICE vs. RCE and uplink CDL Doppler ablation, and CPU runtime benchmarks.*

> [!NOTE]
> **验证摘要（2026-12-02 · 旧版基线 `42f48e6` · Windows x64 / AMD Ryzen 9 7945HX CPU）**
> - **逐块一致性**：固定输入 4T64R 瀑布曲线 48 次判决 100% 逐块一致（41 ACK / 7 NACK）；双精度 DM-RS 通道估计最大绝对差 `< 9.54e-15`，误差方差 `< 1.56e-15`。
> - **上行 CDL 多普勒差异归因**：Sionna 2.2 修正移动 UE 离开方向投影后，25 ms 时间相关系数由 0.94 变为约 0.76，但对 5 种子平均吞吐量的直接影响仅约 0.01–0.13 Mbit/s（0.4%–2.5%）。
> - **CPU 端到端加速**：Python 3.15.2 / PyTorch 默认路径相比 TensorFlow 默认路径总耗时减少约 38%（8.83 s vs 14.27 s），稳态速率提升至约 2.55 倍（11.16 vs 4.37 配对时隙/秒）。

**快速跳转**：[测试环境](#测试环境) · [相同输入下的比较](#相同输入下的比较) · [闭环吞吐量与 BLER](#闭环吞吐量与-bler) · [CPU 计时](#cpu-计时) · [相关回归测试](#相关回归测试regression-test-traceability)

---

## 测试环境

2026 年 12 月 2 日（`2026-12-02`）在 Windows x64、AMD Ryzen 9 7945HX 的 CPU 上比较了两代 PUSCH 仿真。旧版取自提交 `42f48e6`。各环境的参数、码字、物理信道和运行性能分别核对。

| 环境 | Python | Sionna | 计算后端 |
| :--- | :---: | :--- | :--- |
| 原基线 | `3.10.22` | `sionna-no-rt 1.2.2` | TensorFlow `2.19.0` |
| 免 RT 版 | `3.14.10` | `sionna-no-rt 2.2.0` | PyTorch `2.15.0` CPU |
| 完整版 | `3.15.2` | `sionna 2.2.1` | PyTorch `2.15.0` CPU |

- **测试通过情况**：两个新环境均通过 134 项测试。
- **依赖装配说明**：Python 3.15 环境使用 conda-forge 的 `h5py` 和 PyPI 的 NumPy wheel。在这台机器上，混用 Conda 的 NumPy BLAS 与 PyTorch 曾导致 OpenMP 冲突或 LDPC 初始化时进程退出。安装步骤见[中文说明](../README.md#环境安装)。

---

## 相同输入下的比较

| 检查项 | 测试条件 | 实测结果 |
| :--- | :--- | :--- |
| **发射波形与译码** | 2×2、Rank 2、12 PRB、每个 TB 2792 bit；旧版和新版共用发送比特、两径信道和复噪声 | 发射资源网格和无噪声接收信号逐元素相同；在 −10、2、22 dB，成功数分别为 0/3、1/3、3/3；全部译码比特和 CRC 相同 |
| **DM-RS 估计** | Rank 1–4，共用观测和先验，双精度 | 通道估计最大绝对差小于 `9.54e-15`，误差方差最大绝对差小于 `1.56e-15` |
| **4T64R 瀑布曲线** | 48 PRB、连续 CDL-C、DM-RS LMMSE；3 个种子各 4 个 TB，MCS 0 取 −30/−28 dB，MCS 14 取 −19.5/−17.5 dB；回放同一信道、SRS 权重、净荷和标准复噪声 | 免 RT 版和旧版的 48 次判决逐块相同，均为 41 个 ACK、7 个 NACK；两档 MCS 的 TBS 相同 |
| **衰落轨迹** | 2×2、50 km/h，冻结射线、速度和初相，在 7 个 NR 符号时刻采样 | TDL-C/D 路径时延相同，复增益最大绝对差小于 `7.4e-7`；CDL-C/D 初始时刻最大绝对差小于 `1.3e-7` |

### 移动上行 CDL 多普勒物理差异说明

- 移动上行 CDL 的时间演化有一项物理差异：Sionna 1.2.2 用接收方向计算多普勒，Sionna 2.2 按移动 UE 的发射方向投影速度。
- 在冻结射线的 50 km/h 实验中，仅将投影方向换回旧公式，各时刻的最大复增益绝对差降到 `4.6e-7` 以内。
- 迁移版采用 2.2 的原生公式，并用四分之一多普勒周期的相位旋转做回归测试；内置信道仍使用 TR 38.901 V16.1 参数表，TDL 直达径沿用 π/4 入射角。
- 上游实现对照：[旧版多普勒实现（v1.2.2）](https://github.com/NVlabs/sionna/blob/v1.2.2/src/sionna/phy/channel/tr38901/channel_coefficients.py#L560-L570) · [新版多普勒实现（v2.2.0）](https://github.com/NVlabs/sionna/blob/v2.2.0/src/sionna/phy/channel/tr38901/channel_coefficients.py#L583-L596)

---

## 闭环吞吐量与 BLER

### 5 种子闭环对照

采用 `cdl_c_4t64r_codebooks.json` 的 48 PRB、3 km/h、单层全码本与 OLLA 设置，启用连续信道。两个后端分别用种子 `142–146` 生成轨迹；每个种子、SNR 和接收机先预热 48 个 TB，再测量 96 个 TB。ICE 使用理想 SRS 和 DM-RS，RCE 使用带噪 SRS 和联合 DM-RS LMMSE，同一后端内两个接收机逐时隙配对。

| SNR | 后端 | ICE / RCE 平均吞吐量（Mbit/s） | ICE / RCE 合并 BLER | ICE − RCE（Mbit/s，95% 区间） |
| :---: | :--- | :---: | :---: | :---: |
| −22 dB | TensorFlow 旧版 | 2.781 / 2.527 | 11.25% / 11.04% | 0.253 [0.132, 0.374] |
| −22 dB | PyTorch 免 RT 版 | 2.253 / 1.934 | 11.67% / 11.67% | 0.319 [0.275, 0.364] |
| −16 dB | TensorFlow 旧版 | 5.932 / 5.692 | 10.83% / 11.25% | 0.240 [0.032, 0.448] |
| −16 dB | PyTorch 免 RT 版 | 4.971 / 4.801 | 11.46% / 11.67% | 0.170 [0.067, 0.273] |

- **统计口径**：吞吐量取含空闲 TDD 时隙的测量值 `thp_wall_clock_mbps`，纳入全部五个种子；每格 BLER 合并 480 个测量 TB，差值区间按五个独立种子内的配对差计算 Student-t 区间。
- **达标率统计**：以平台的 `at_target` 判据计，旧版两种接收机在两个 SNR 均有 5/5 个种子达标；新版在 −22 dB 均为 4/5，在 −16 dB 分别为 4/5 和 3/5。
- **跨环境一致性**：另用 Python 3.15.2 和 Sionna 2.2.1 完整版重跑种子 142；两个 SNR、两种接收机的四组结果中，所有逐点输出字段均与 Python 3.14.10 免 RT 版相同。

### 上行多普勒投影方向对照消融

两处 SNR 上 ICE 的平均吞吐量均高于 RCE。为分离「随机轨迹抽样方差」与「上行 CDL 多普勒公式修正」各自的贡献，在完全相同的 5 条 PyTorch 轨迹（种子 `142–146`）上进行了对照消融，仅切换多普勒投影方向：

| SNR | 多普勒投影方向 | ICE / RCE 平均吞吐量（Mbit/s） | ICE / RCE `at_target` 达标数 |
| :---: | :--- | :---: | :---: |
| −22 dB | Sionna 2.2 原生（UE 离开方向 `aod/zod`） | 2.253 / 1.934 | 4/5 / 4/5 |
| −22 dB | 旧版公式（BS 到达方向 `aoa/zoa`） | 2.263 / 1.976 | 5/5 / 5/5 |
| −16 dB | Sionna 2.2 原生（UE 离开方向 `aod/zod`） | 4.971 / 4.801 | 4/5 / 3/5 |
| −16 dB | 旧版公式（BS 到达方向 `aoa/zoa`） | 5.100 / 4.912 | 5/5 / 5/5 |

- **空间统计一致**：在 60 次 4T64R CDL-C 独立场景抽样下，两代版本的平均信道功率（Frobenius 范数平方均值 953.4 vs 958.3）与空间特征值分布一致。
- **多普勒修正影响有限**：将上行多普勒修正为离开方向后，由于 UE 端角度扩展更宽，连续轨迹的时间去相关略快（25 ms 相关系数约 0.76 vs 旧版 0.94），在 48 + 96 TB 的短轨迹上会小幅降低 `at_target` 达标率，但对 5 种子平均吞吐量的直接影响仅约 0.01–0.13 Mbit/s（0.4%–2.5%）。
- **均值差异主因**：上表两代 5 种子均值之间 15.6%–23.5% 的差异主要由 5 条独立随机轨迹的抽样方差引起。README 中的两组连续信道示例图均已使用 Sionna 2.2 / PyTorch 重新生成。

---

## CPU 计时

### 端到端配对时隙基准

以 `cdl_c_4t64r_dsudd.json` 的 4T64R 和 48 PRB 配置为基础，启用连续 CDL-C，在 −16 dB 固定 Rank 1、TPMI 12 和 MCS 9。每个作业处理 32 个 PUSCH 数据时隙，每个时隙运行 ICE 和 RCE 两个接收机；算子内 4 线程、算子间及 BLAS 各 1 线程。四种模式每次从独立进程启动，交替顺序串行运行，各测三次取中位数。

| 后端与模式 | 含导入与初始化的总耗时 | `simulate_receiver_comparison` 耗时 | 稳态配对时隙/秒 |
| :--- | :---: | :---: | :---: |
| TensorFlow 默认 | 14.27 s | 9.65 s | 4.37 |
| TensorFlow `--compile-phy` | 14.38 s | 9.91 s | 6.40 |
| Python 3.15.2 / PyTorch 默认 | **8.83 s** | **4.43 s** | **11.16** |
| Python 3.15.2 / PyTorch `--compile-phy` | 32.32 s | 27.97 s | 11.02 |

- **默认路径加速**：稳态速率统计第 8 个配对时隙结束到第 32 个配对时隙结束的时间，包含其间的信道生成、调度和收发处理。新版默认路径比旧版默认路径减少约 38% 总耗时，稳态速率约为 2.55 倍。
- **图模式启动开销**：新版图模式先用即时执行初始化各链路，再捕获完整 FX 图。在这个 CPU 作业中，建图增加了启动成本，稳态速率与默认模式接近。

### `TBDecoder` 单批译码耗时对比

在 48 PRB 单流固定档位下对比了 `batch_size=8`、2 线程的 `TBDecoder` 单批译码耗时：

| MCS 档位 | 码块与基图特征 | TensorFlow 旧版 | PyTorch 新版 | 相对结论 |
| :---: | :--- | :---: | :---: | :--- |
| MCS 9 | 单码块 / 高码率 | 0.541 s | **0.496 s** | PyTorch 更快 |
| MCS 28 | 单码块 / 高码率 | 0.915 s | **0.771 s** | PyTorch 更快 |
| MCS 10 | 低码率多码块 BG1 | **0.885 s** | 1.734 s | 约旧版 1.8–2.0 倍 |
| MCS 17 | 低码率多码块 BG1 | **1.144 s** | 2.154 s | 约旧版 1.8–2.0 倍 |

- 低码率多码块 BG1 档位由于 Sionna 2.2 采用稠密填充的校验/变量节点聚合（而非旧版稀疏 `RaggedTensor`），CPU 单批耗时约为旧版的 1.8–2.0 倍。
- 因此全 29 档 512 TB 瀑布图（含大量 MCS 10–22 多码块点）在 16 核 CPU 上全程耗时约 2.5–3 小时。以上计时只覆盖 CPU。

---

## 相关回归测试（Regression Test Traceability）

- **连续信道与移动上行多普勒**：[test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py)（常规 CP 时钟对齐、连续 CDL 轨迹核对及 UE 离开方向多普勒相位回归 `test_moving_uplink_transmitter_uses_departure_direction_for_doppler`）。
- **DM-RS LMMSE 与 3GPP 低码率编解码**：[test_dmrs_lmmse.py](../pusch_baseline/tests/test_dmrs_lmmse.py)（Rank 1–4 稠密后验一致性）· [test_low_rate_tb.py](../pusch_baseline/tests/test_low_rate_tb.py)（38.214 TBS、38.212 BG1/BG2 与 MATLAB `nrTBS`/`nrULSCH` 逐比特核对）。
- **FX 图模式与即时执行一致**：[test_adaptive_phy_graph.py](../pusch_baseline/tests/test_adaptive_phy_graph.py)（`--compile-phy` 图捕获与逐槽判决一致性）。
