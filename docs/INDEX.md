# 仓库路径总索引（Repository Path Index）

[简体中文 README](../README.md) · [English README](../README_EN.md) · [使用与配置指南](usage.md) · [架构与实现细节](architecture.md) · **仓库路径总索引** · [Sionna 2.2 迁移报告](sionna2-validation.md)

> **10 秒定位仓库任意文件**：涵盖全部 **5 个 CLI 入口**、**24 个核心模块**（7 层架构）、**13 套内置配置**、**33 个单元测试文件（352 项测试）**、文档 / CI / 打包配置，以及本地结果目录规范。

**快速跳转**：[顶层全景](#仓库顶层全景repository-overview) · [按任务找文件](#按任务快速找文件task-to-file-router) · [3GPP 条款速查](#3gpp-标准条款速查3gpp-clause-to-module-map) · [CLI 入口](#全部-5-个-cli-入口与默认输出路径cli-entrypoints) · [7 层模块地图](#核心包-pusch_baseline-7-层模块地图7-layer-module-map) · [13 套配置](#全部-13-套内置配置对照表built-in-configs) · [33 个测试文件](#全部-33-个测试文件索引unit-test-index) · [文档与本地结果](#文档ci打包与本地结果目录规范docs-ci-and-local-results)

---

## 仓库顶层全景（Repository Overview）

| 路径 | 角色 | 内容速览 |
| :--- | :--- | :--- |
| [run_uplink.py](../run_uplink.py) | 主实验入口 1 | 三码本（Full / Partial / Non-coherent）同信道配对对比，支持 `--single` 与 `--seeds` |
| [run_ice_rce.py](../run_ice_rce.py) | 主实验入口 2 | SRS × DM-RS 理想/实际估计（ICE vs RCE）四曲线配对对比与绘图 |
| [run_mcs_waterfall.py](../run_mcs_waterfall.py) | 主实验入口 3 | MCS 表 1（0–28）固定档位 BLER 瀑布图（断点续跑、亚 dB 加密、按需权重缓存） |
| [aggregate_seeds.py](../aggregate_seeds.py) | 离线汇总工具 | 合并多个仅 `seed` 不同的结果目录，输出跨场景 Student-t 95% 置信区间 |
| `pusch_baseline/` | 核心 Python 包 | 24 个扁平模块（见[7 层模块地图](#核心包-pusch_baseline-7-层模块地图7-layer-module-map)） |
| `pusch_baseline/configs/` | 场景配置文件 | 13 套内置 JSON 配置（见[13 套内置配置对照表](#全部-13-套内置配置对照表built-in-configs)） |
| `pusch_baseline/tests/` | 单元测试套件 | 33 个 `test_*.py`（**352 项测试**）+ 并行执行器 [run_parallel.py](../pusch_baseline/tests/run_parallel.py)（见[33 个测试文件索引](#全部-33-个测试文件索引unit-test-index)） |
| `docs/` | 文档、索引与示例图 | [使用与配置指南](usage.md)、[架构与实现细节](architecture.md)、本索引 [INDEX.md](INDEX.md)、[迁移验证报告](sionna2-validation.md)、[示例图目录](#文档ci打包与本地结果目录规范docs-ci-and-local-results) |
| `.github/workflows/` | 持续集成 | [ci.yml](../.github/workflows/ci.yml)（Ubuntu / Windows + Python 3.14 / 3.15 全量单测） |
| `results/` | 本地产物区（不入 Git） | 4 类归档（36 组实验）+ 本地索引 `results/INDEX.md` + 新运行默认落点（见[本地结果规范](#文档ci打包与本地结果目录规范docs-ci-and-local-results)） |

---

## 按任务快速找文件（Task-to-File Router）

| 我想做什么 | 先去哪个文件 | 关键符号 / 备注 |
| :--- | :--- | :--- |
| **修改阵面、PRB、SCS、TDD、信道或 OLLA 参数** | `pusch_baseline/configs/*.json` + [config.py](../pusch_baseline/config.py) | `SimulationConfig`, `load_config`（严格校验，未知字段直接报错） |
| **导出连续 SRS 观测与真实 PUSCH 信道（CSI 预测）** | [adaptive_simulation.py](../pusch_baseline/adaptive_simulation.py) + [continuous_channel.py](../pusch_baseline/continuous_channel.py) | `SoundingChannel`, `sounding_epochs`, `ContinuousCir` |
| **接入自定义外部信道（射线追踪 / 实测 CIR）** | [simulation.py](../pusch_baseline/simulation.py) + [link.py](../pusch_baseline/link.py) | `simulate(..., channel_model_factory=...)`, `build_cir_model` |
| **修改多端口 SRS 导频、循环移位解扩或时延斜率补偿** | [srs.py](../pusch_baseline/srs.py) | `SrsEstimator`（`prepare_pilots`, `estimate_from_observation`, `estimate_from_pilots`） |
| **修改 DM-RS LMMSE 先验协方差或 FD/TD-OCC 分离** | [dmrs_lmmse.py](../pusch_baseline/dmrs_lmmse.py) | `DmrsLmmseEstimator`（Rank 1–4、Config Type 1/2、Length 1/2） |
| **修改单流 / 多流 LMMSE 接收检测与软解调** | [rank_one_detector.py](../pusch_baseline/rank_one_detector.py) + [multi_rank_detector.py](../pusch_baseline/multi_rank_detector.py) | `RankOneDetector`（Rank 1）、`MultiRankLmmseDetector`（Rank 2–4 对角白化 + $L\times L$ Gram，适配 32R–256R） |
| **修改 TPMI / Rank 评分、PRB Gram 去噪偏或 MCS 门限** | [adaptation.py](../pusch_baseline/adaptation.py) | `select_grant`, `select_grants`, `select_mcs_for_precoder` |
| **修改 OLLA 步长、MCS 阶梯状态或三窗口稳定门限** | [olla.py](../pusch_baseline/olla.py) + [mcs_stability.py](../pusch_baseline/mcs_stability.py) | `McsIndexController`, `OllaController`, `assess_mcs_stability` |
| **修改 3GPP TBS 量化、LDPC 译码、BG1/BG2 或低码率 RV0** | [fast_ldpc.py](../pusch_baseline/fast_ldpc.py) + [low_rate_tb.py](../pusch_baseline/low_rate_tb.py) + [link.py](../pusch_baseline/link.py) + [config.py](../pusch_baseline/config.py) | `FastLDPC5GDecoder`, `FastTBDecoder`, `low_rate_plan`, `LowRateTb`, `effective_ldpc_coderate`, `PuschLink` |
| **修改配对净荷前缀、标准复噪声或 `--compile-phy` 图缓存** | [paired_inputs.py](../pusch_baseline/paired_inputs.py) + [link.py](../pusch_baseline/link.py) | `paired_pusch_inputs`, `make_adaptive_phy_graph_cache`, `PairedCir` |
| **修改吞吐量循环块 Bootstrap 95% CI、配对差或多种子聚合** | [throughput_statistics.py](../pusch_baseline/throughput_statistics.py) + [seed_aggregation.py](../pusch_baseline/seed_aggregation.py) | `bootstrap_block_length`, `add_throughput_statistics`, `paired_throughput_differences`, `aggregate_seed_runs` |
| **修改 MCS 瀑布图信道库、断点续跑校验或亚 dB 二分步长** | [run_mcs_waterfall.py](../run_mcs_waterfall.py) + [mcs_waterfall_channel.py](../pusch_baseline/mcs_waterfall_channel.py) + [mcs_waterfall.py](../pusch_baseline/mcs_waterfall.py) | `WATERFALL_REVISION`, `write_channel_bank`, `WaterfallWeights`, `simulate_mcs_curve` |
| **修改图表样式、配色、图例或 CSV / JSON 导出字段** | 按实验类型分属 5 处（ICE/RCE 绘图在根脚本）：<br>• 单场景：[outputs.py](../pusch_baseline/outputs.py)<br>• 三码本：[comparison_outputs.py](../pusch_baseline/comparison_outputs.py)<br>• 四曲线 ICE/RCE：[run_ice_rce.py](../run_ice_rce.py)<br>• MCS 瀑布图：[mcs_waterfall_plot.py](../pusch_baseline/mcs_waterfall_plot.py)<br>• 多种子汇总：[seed_aggregation.py](../pusch_baseline/seed_aggregation.py) | `write_results`, `write_comparison`, `write_ice_rce_comparison`, `write_mcs_waterfall_figure`, `write_seed_aggregate` |
| **排查线程配置、设备选择（CPU/CUDA）与多进程分片** | [simulation.py](../pusch_baseline/simulation.py) + 对应 `run_*.py` | `configure_worker_env`, `configure_runtime`（环境变量 `PUSCH_DEVICE` / `PUSCH_INTRA_THREADS` / `PUSCH_INTER_THREADS`） |
| **查阅完整安装、CLI 参数表、13 配置 Schema 与 FAQ** | [usage.md](usage.md) | Python 3.14/3.15、环境变量、18 项 CLI 参数、严格 JSON 规则与断点续跑 FAQ |
| **查阅核心算法细节、物理/统计口径与 3GPP 对照矩阵** | [architecture.md](architecture.md) | TBS/LDPC/SRS/DM-RS LMMSE/32R–256R 检测器、SNR 校准、Bootstrap/Student-t CI 与 3GPP 范围 |
| **查看 Sionna 2.2 迁移核对、多普勒消融与 CPU 计时** | [sionna2-validation.md](sionna2-validation.md) | TF 1.2.2 vs PyTorch 2.2 逐块核对与计时表 |
| **查找本地历史仿真结果与 README 原图数据** | 本地索引 `results/INDEX.md`（未入 Git） | 全部 36 组目录清单、历史路径迁移表与 SHA-256 溯源 |

---

## 3GPP 标准条款速查（3GPP Clause-to-Module Map）

| 3GPP 标准与条款 | 对应物理层功能 | 核心实现模块 |
| :--- | :--- | :--- |
| **TS 38.211 §5.3.1** | 常规 CP 符号定时与跨时隙物理时钟 | [continuous_channel.py](../pusch_baseline/continuous_channel.py) |
| **TS 38.211 §5.2.1 / §5.2.2 / §6.4.1.4** | Gold PRNG 扰码、低 PAPR comb-2 循环移位 SRS、`B_SRS=0` 带宽表（`Table 6.4.1.4.3-1`）与 DM-RS | [srs.py](../pusch_baseline/srs.py), [link.py](../pusch_baseline/link.py), [dmrs_lmmse.py](../pusch_baseline/dmrs_lmmse.py), [config.py](../pusch_baseline/config.py) |
| **TS 38.212 §6.2.2 / §5.4.2.1** | 显式 BG1/BG2 判定、不封顶低码率 RV0 速率匹配与 5G NR LDPC 译码 | [low_rate_tb.py](../pusch_baseline/low_rate_tb.py), [fast_ldpc.py](../pusch_baseline/fast_ldpc.py), [config.py](../pusch_baseline/config.py) |
| **TS 38.214 §5.1.3.2 / §6.1.1.1** | 精确 TBS 量化（`Table 5.1.3.2-1`）、MCS 表 1 与上行 Type-I 码本 TPMI / Rank 自适应 | [link.py](../pusch_baseline/link.py), [adaptation.py](../pusch_baseline/adaptation.py), [config.py](../pusch_baseline/config.py) |
| **TR 38.901 V16.1** | CDL/TDL 信道参数表、基站/终端阵面方向图与移动 UE 离开方向上行多普勒 | [continuous_channel.py](../pusch_baseline/continuous_channel.py), [link.py](../pusch_baseline/link.py), [config.py](../pusch_baseline/config.py) |

---

## 全部 5 个 CLI 入口与默认输出路径（CLI Entrypoints）

| CLI 命令与源码 | 默认配置与默认输出目录 | 主要输出文件 | 典型常用参数 |
| :--- | :--- | :--- | :--- |
| `python -m pusch_baseline`<br>（或 `pusch-baseline`）<br>[__main__.py](../pusch_baseline/__main__.py) | 配置：[awgn_siso.json](../pusch_baseline/configs/awgn_siso.json)<br>输出：`./results/pusch_<UTC>/` | `summary.json`, `results.csv`, `BLER_vs_SNR.png`, `THP_vs_SNR.png` | `--config`, `--rx-ant` / `--bs-panel`, `--snr=...`, `--num-tb`, `--warmup-tb`, `--batch-size`, `--metric`, `--check`, `--compile-phy` |
| `python run_uplink.py`<br>[run_uplink.py](../run_uplink.py) | 配置：[cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json)<br>输出：`results/uplink_<UTC>/` | `summary.json`, `results.csv`, `throughput_differences.csv`, `THP_vs_SNR.png`, `BLER_vs_SNR.png`（`--seeds` 时含 `seed_<id>/` 与 `aggregate/`） | `--config`, `--rx-ant` / `--bs-panel`, `--single`, `--snr=...`, `--warmup-tb`, `--num-tb`, `--channel-evolution`, `--tx-power-mode`, `--ue-yaw-offsets`, `--seed` / `--seeds`, `--workers`, `--compile-phy` |
| `python run_ice_rce.py`<br>[run_ice_rce.py](../run_ice_rce.py) | 配置：[cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json)（默认 10 点按 RX 增益平移；64R 为 `-26..0 dB`）<br>输出：`results/ice_rce_<UTC>/` | `summary.json`, `results.csv`, `paired_differences.csv`, `THP_vs_SNR_ice_rce.png`, `BLER_vs_SNR_ice_rce.png`（`--seeds` 时含 `seed_<id>/` 与 `aggregate/`） | `--config`, `--rx-ant` / `--bs-panel`, `--snr=...`, `--warmup-tb`, `--num-tb`, `--channel-evolution`, `--tx-power-mode`, `--ue-yaw-offsets`, `--seed` / `--seeds`, `--workers`, `--compile-phy` |
| `python run_mcs_waterfall.py`<br>[run_mcs_waterfall.py](../run_mcs_waterfall.py) | 配置：[cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json)（默认网格按 RX 增益平移；64R 为 `-36..12 dB`）<br>输出：`results/mcs_waterfall_<UTC>/` | `settings.json`, `channel_bank.json`, `mcs_checkpoints/`, `summary.json`, `results.csv`, `BLER_vs_SNR_MCS_table1.{png,pdf}` | `--config`, `--rx-ant` / `--bs-panel`, `--bank-dir`, `--num-tb`, `--batch-size`, `--snr-step`, `--snr-from` / `--snr-db=...`, `--mcs`, `--estimator`, `--channel-evolution`, `--seed`, `--workers` |
| `python aggregate_seeds.py <dirs...> --output-dir <dir>`<br>[aggregate_seeds.py](../aggregate_seeds.py) | 配置：无（读取各目录 `summary.json`）<br>输出：必填 `--output-dir` | `summary.json`, `results.csv`, `paired_differences.csv`, `THP_vs_SNR_seed_mean.png` | 兼容 `run_uplink.py`、`run_ice_rce.py` 及 `python -m pusch_baseline` 的单种子输出目录 |

> [!NOTE]
> **统一默认输出目录规范**
> - 全部 4 个仿真入口默认输出至顶层 `results/<prefix>_<UTC>/`，实验数据与 `pusch_baseline/` 源码包完全解耦并已列入 [`.gitignore`](../.gitignore)；也可通过 `--output-dir` 指定任意保存路径。
> - `run_*.py` 按仓库根目录 `PROJECT_DIR / "results"` 解析（跨工作目录落点一致）；`python -m pusch_baseline` / `pusch-baseline` 按当前工作目录 `./results` 解析（避免非可编辑安装写入只读 `site-packages`）。

---

## 核心包 `pusch_baseline/` 7 层模块地图（7-Layer Module Map）

包内共 **24 个 `.py` 模块**，保持扁平稳定的 `pusch_baseline.<module>` 导入契约与清晰的 7 层职责划分：

```mermaid
flowchart TB
  L1["L1 入口与配置<br/>__init__ · __main__ · config"]
  L5["L5 总控、闭环自适应与统计<br/>simulation · adaptive_simulation · olla<br/>mcs_stability · throughput_statistics"]
  L6["L6 MCS 瀑布图引擎<br/>mcs_waterfall_channel · mcs_waterfall<br/>mcs_waterfall_plot"]
  L3["L3 连续信道与 SRS<br/>continuous_channel · srs"]
  L4["L4 信道估计与链路自适应<br/>dmrs_lmmse · adaptation"]
  L2["L2 PHY 链路、编解码与配对输入<br/>link · fast_ldpc · low_rate_tb<br/>rank_one_detector · multi_rank_detector · paired_inputs"]
  L7["L7 结果写出、对比与多种子聚合<br/>outputs · comparison_outputs · seed_aggregation"]

  L1 --> L5
  L5 --> L3
  L5 --> L4
  L5 --> L2
  L5 --> L7
  L6 --> L3
  L6 --> L4
  L6 --> L2
  L3 --> L2
  L2 --> L4
```

*注：各业务层均读取 L1 `config.py` 的共享配置数据类，图中省略指向 L1 的基础边以突出主调用链。*

### L1. 入口与配置（3 个模块）

| 模块（行数） | 核心职责 | 关键公开 API | 主要测试 |
| :--- | :--- | :--- | :--- |
| [__init__.py](../pusch_baseline/__init__.py) (6) | 包顶层公共 API 导出 | `SimulationConfig`, `load_config`, `simulate`, `simulate_codebook_comparison` | 17 个端到端测试（见 [test_simulation.py](../pusch_baseline/tests/test_simulation.py) 等） |
| [__main__.py](../pusch_baseline/__main__.py) (118) | 单场景 CLI（`python -m pusch_baseline` / `pusch-baseline`，支持 `--rx-ant` / `--bs-panel`） | `main` | [test_simulation.py](../pusch_baseline/tests/test_simulation.py), [test_comparison_outputs.py](../pusch_baseline/tests/test_comparison_outputs.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py) |
| [config.py](../pusch_baseline/config.py) (1006) | 纯 Python（零 torch/sionna/numpy 依赖）配置数据类、严格 JSON 加载、32R–256R 标准阵面与 `--bs-panel` 解析（上限 65,536 天线）、SNR 范围与 38.214/38.212 有效码率检查 | `CarrierSettings`, `DmrsSettings`, `PuschSettings`, `PanelSettings`, `ChannelSettings`, `SweepSettings`, `OllaSettings`, `AdaptationSettings`, `SimulationConfig`, `SUPPORTED_RX_ANTENNAS`, `CANONICAL_BS_PANELS`, `rx_array_gain_shift_db`, `canonical_bs_panel`, `parse_bs_panel_spec`, `with_rx_antennas`, `load_config`, `loads_strict_json`, `effective_ldpc_coderate`, `validate_grant_coderate`, `checked_noise_variance`, `SRS_BANDWIDTHS_PRB` | [test_simulation.py](../pusch_baseline/tests/test_simulation.py), [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py) + 21 个测试 |

### L2. PHY 链路、编解码与配对输入（6 个模块）

| 模块（行数） | 核心职责 | 关键公开 API | 主要测试 |
| :--- | :--- | :--- | :--- |
| [link.py](../pusch_baseline/link.py) (1322) | 单 UE Sionna NR PUSCH 链路、38.214 精确 TBS 修正、DM-RS LS 估计、28-bit 并行 Gold PRNG/扰码预填充、发射网格缓存、单/多流大阵列 LMMSE 路由与可选 FX 图缓存 | `PuschLink`, `PairedCir`, `build_cir_model`, `precoder_amplitude_scale`, `make_adaptive_phy_graph_cache` | [test_dmrs_ls.py](../pusch_baseline/tests/test_dmrs_ls.py), [test_simulation.py](../pusch_baseline/tests/test_simulation.py), [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py), [test_channel_replay.py](../pusch_baseline/tests/test_channel_replay.py), [test_adaptive_phy_graph.py](../pusch_baseline/tests/test_adaptive_phy_graph.py), [test_compiled_tb_decoder.py](../pusch_baseline/tests/test_compiled_tb_decoder.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| [fast_ldpc.py](../pusch_baseline/fast_ldpc.py) (362) | 边空间精确 `boxplus-phi` 5G NR LDPC 与 TB 译码器（零度数补零、与 Sionna 精确一致、`fullgraph=True` 兼容） | `FastLDPC5GDecoder`, `FastTBDecoder` | [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_compiled_tb_decoder.py](../pusch_baseline/tests/test_compiled_tb_decoder.py), [test_low_rate_tb.py](../pusch_baseline/tests/test_low_rate_tb.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| [low_rate_tb.py](../pusch_baseline/low_rate_tb.py) (185) | 3GPP 38.212 §6.2.2 显式 BG1/BG2 判定与不封顶低码率 RV0 速率匹配（QPSK–256-QAM） | `LowRatePlan`, `LowRateTb`, `low_rate_plan`, `low_rate_tb`, `MAX_EFFECTIVE_CODERATE` | [test_low_rate_tb.py](../pusch_baseline/tests/test_low_rate_tb.py), [test_adaptive_phy_graph.py](../pusch_baseline/tests/test_adaptive_phy_graph.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| [rank_one_detector.py](../pusch_baseline/rank_one_detector.py) (346) | 单流无偏 LMMSE 与精确 1D PAM max-log 软解调（免构造 $N_{\mathrm{rx}}\times N_{\mathrm{rx}}$ 协方差、数据符号预切片、极值保护） | `RankOneDetector` | [test_rank_one_detector.py](../pusch_baseline/tests/test_rank_one_detector.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| [multi_rank_detector.py](../pusch_baseline/multi_rank_detector.py) (913) | Rank 2–4 对角协方差无偏 LMMSE 与 1D PAM 软解调（数据 RE 预提取 + 逐天线白化 + $L\times L$ Gram 求解，$O(N_{\mathrm{rx}} L^2 + L^3)$，适配 32R–256R） | `MultiRankLmmseDetector` | [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| [paired_inputs.py](../pusch_baseline/paired_inputs.py) (115) | 按物理 TB 索引隔离 Philox 流生成可复现净荷前缀、单位方差复 AWGN 及共享 `noise.npy` 内存映射 | `paired_pusch_inputs`, `paired_payload_bits`, `write_paired_noise_memmap` | [test_channel_replay.py](../pusch_baseline/tests/test_channel_replay.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |

### L3. 连续信道与 SRS（2 个模块）

| 模块（行数） | 核心职责 | 关键公开 API | 主要测试 |
| :--- | :--- | :--- | :--- |
| [continuous_channel.py](../pusch_baseline/continuous_channel.py) (654) | 跨 SRS 周期解析连续 CDL（缓存 `W_gemm`）/ TDL（正弦时间因子分解）采样器与 38.211 §5.3.1 常规 CP 符号时钟 | `ContinuousCir`, `sample_slot_cir` | [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py), [test_ice_rce.py](../pusch_baseline/tests/test_ice_rce.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) |
| [srs.py](../pusch_baseline/srs.py) (598) | 38.211 单资源多端口 comb-2 循环移位 SRS、公共时延相位斜率补偿 CDM 估计与预缓存连续内存路径 | `SrsEstimator` | [test_srs.py](../pusch_baseline/tests/test_srs.py), [test_adaptive_simulation.py](../pusch_baseline/tests/test_adaptive_simulation.py), [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) |

### L4. 信道估计与链路自适应（2 个模块）

| 模块（行数） | 核心职责 | 关键公开 API | 主要测试 |
| :--- | :--- | :--- | :--- |
| [dmrs_lmmse.py](../pusch_baseline/dmrs_lmmse.py) (779) | Rank 1–4 时频可分离 DM-RS LMMSE（指数 PDP + Jakes 先验、CDM 组 FD/TD-OCC 联合特征基分离、单流零多余分配路径） | `DmrsLmmseEstimator` | [test_dmrs_lmmse.py](../pusch_baseline/tests/test_dmrs_lmmse.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| [adaptation.py](../pusch_baseline/adaptation.py) (774) | 12 子载波 PRB Gram 分组 GEMM、宽带 Wiener 收缩去噪偏、Rank-1/2 闭式向量化 TPMI/MCS 选择与低精度信道域 SVD 回退 | `GrantKey`, `GrantCandidate`, `select_grant`, `select_grants`, `select_mcs_for_precoder` | [test_adaptation.py](../pusch_baseline/tests/test_adaptation.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) |

### L5. 总控、闭环自适应与统计（5 个模块）

| 模块（行数） | 核心职责 | 关键公开 API | 主要测试 |
| :--- | :--- | :--- | :--- |
| [simulation.py](../pusch_baseline/simulation.py) (355) | 固定授权扫频、三码本/接收机配对对比总控，天线覆盖、线程、种子与图模式 CLI/运行时辅助工具 | `simulate`, `simulate_codebook_comparison`, `simulate_receiver_comparison`, `add_antenna_arguments`, `apply_antenna_overrides`, `format_antenna_tag`, `default_intra_threads`, `configure_worker_env`, `configure_runtime`, `add_worker_thread_arguments`, `add_adaptive_phy_argument`, `add_seed_arguments` | [test_simulation.py](../pusch_baseline/tests/test_simulation.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py), [test_codebook_comparison.py](../pusch_baseline/tests/test_codebook_comparison.py), [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py), [test_waterfall_resume.py](../pusch_baseline/tests/test_waterfall_resume.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py) |
| [adaptive_simulation.py](../pusch_baseline/adaptive_simulation.py) (1082) | TDD 物理时隙轴、SRS 探测调度、缓存 `tap_response`、同槽无噪信号与发射网格复用、`matmul` 预编码折叠及 CSI 预测流接口 | `SoundingChannel`, `sounding_epochs`, `simulate_adaptive` | [test_adaptive_simulation.py](../pusch_baseline/tests/test_adaptive_simulation.py), [test_codebook_comparison.py](../pusch_baseline/tests/test_codebook_comparison.py), [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py), [test_target_sweep.py](../pusch_baseline/tests/test_target_sweep.py), [test_tdd_simulation.py](../pusch_baseline/tests/test_tdd_simulation.py), [test_mcs_index_adaptation.py](../pusch_baseline/tests/test_mcs_index_adaptation.py), [test_online_olla.py](../pusch_baseline/tests/test_online_olla.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) |
| [olla.py](../pusch_baseline/olla.py) (126) | 基于 ACK/NACK 反馈的外环控制器（旧版 `sinr_margin` 偏移与直控连续 `mcs_index` 状态机） | `OllaController`, `McsIndexController` | [test_olla.py](../pusch_baseline/tests/test_olla.py), [test_mcs_state.py](../pusch_baseline/tests/test_mcs_state.py), [test_online_olla.py](../pusch_baseline/tests/test_online_olla.py), [test_target_sweep.py](../pusch_baseline/tests/test_target_sweep.py) |
| [mcs_stability.py](../pusch_baseline/mcs_stability.py) (110) | 最近 3 个不重叠窗口的 MCS 漂移幅度与合并 BLER 稳定性检查 | `assess_mcs_stability` | [test_mcs_stability.py](../pusch_baseline/tests/test_mcs_stability.py) |
| [throughput_statistics.py](../pusch_baseline/throughput_statistics.py) (368) | SRS 周期循环块 Bootstrap 95% CI（块长兼顾 `n^(1/3)` 与相干时间 `0.423 / f_D`）、配对来源校验与配对差值 | `BOOTSTRAP_REPLICATES`, `BOOTSTRAP_SEED`, `COHERENCE_TIME_FACTOR`, `bootstrap_block_length`, `coherence_time_s`, `add_throughput_statistics`, `index_snr_points`, `validate_pairing_sources`, `paired_throughput_differences` | [test_throughput_statistics.py](../pusch_baseline/tests/test_throughput_statistics.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |

### L6. MCS 瀑布图引擎（3 个模块）

| 模块（行数） | 核心职责 | 关键公开 API | 主要测试 |
| :--- | :--- | :--- | :--- |
| [mcs_waterfall_channel.py](../pusch_baseline/mcs_waterfall_channel.py) (521) | 共享 memmap 物理信道与噪声库（内存直接 SHA-256 指纹）及分条锁保护的按需每 SNR 预编码权重缓存 | `slot_fingerprint`, `write_channel_bank`, `WaterfallWeights` | [test_mcs_waterfall_channel.py](../pusch_baseline/tests/test_mcs_waterfall_channel.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |
| [mcs_waterfall.py](../pusch_baseline/mcs_waterfall.py) (421) | 固定 MCS 批量评估、跨 SNR 共享噪声/净荷/发射网格复用、多线程 4 端口位精确折叠、RX 增益对齐的亚 dB 二分加密与逐点校验重放 | `WATERFALL_REVISION`, `WATERFALL_SNRS`, `validated_checkpoints`, `sample_curve`, `waterfall_snr_grid`, `simulate_mcs_curve` | [test_mcs_waterfall_channel.py](../pusch_baseline/tests/test_mcs_waterfall_channel.py), [test_waterfall_resume.py](../pusch_baseline/tests/test_waterfall_resume.py), [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |
| [mcs_waterfall_plot.py](../pusch_baseline/mcs_waterfall_plot.py) (180) | 多调制分组（QPSK / 16-QAM / 64-QAM / 256-QAM）对数 BLER 瀑布图 PNG / PDF 绘制 | `write_mcs_waterfall_figure` | [test_cli_and_aggregation.py](../pusch_baseline/tests/test_cli_and_aggregation.py) |

### L7. 结果写出、对比与多种子聚合（3 个模块）

| 模块（行数） | 核心职责 | 关键公开 API | 主要测试 |
| :--- | :--- | :--- | :--- |
| [outputs.py](../pusch_baseline/outputs.py) (561) | 逐点 Wilson/零错上界 BLER 汇总、天线标签格式化、保留 umask 权限的原子写盘（`atomic_open`）、无链接目录树与新目录前置校验、UTF-8 CSV 防公式注入与单场景 PNG 绘图 | `TARGET_THROUGHPUT`, `format_antenna_tag`, `uniform_antenna_tag`, `target_throughput_report`, `summarize_point`, `atomic_open`, `check_unlinked_directory_tree`, `ensure_new_output_dir`, `write_csv`, `write_results` | [test_comparison_outputs.py](../pusch_baseline/tests/test_comparison_outputs.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |
| [comparison_outputs.py](../pusch_baseline/comparison_outputs.py) (125) | 三码本对比结果（`summary.json`, `results.csv`, `throughput_differences.csv`）与带阵面标注的三曲线 PNG 绘制 | `write_comparison` | [test_comparison_outputs.py](../pusch_baseline/tests/test_comparison_outputs.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py) |
| [seed_aggregation.py](../pusch_baseline/seed_aggregation.py) (321) | 校验测量窗口、提前停止、错块数、BLER 与吞吐量，输出多随机种子汇总（均值、标准差、Student-t 95% CI、合并 BLER、配对差与均值图） | `load_runs`, `aggregate_seed_runs`, `write_seed_aggregate`, `aggregate_directories` | [test_cli_and_aggregation.py](../pusch_baseline/tests/test_cli_and_aggregation.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py), [test_throughput_statistics.py](../pusch_baseline/tests/test_throughput_statistics.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |

---

## 全部 13 套内置配置对照表（Built-in Configs）

所有内置配置均位于 `pusch_baseline/configs/`，可用 `python -m pusch_baseline --config <path> --check` 零仿真快速校验。

### 1. 基础固定授权与门限自适应（8 套）

| 配置文件 | 阵面（相对 64R 增益） | PRB / SCS 与信道 | 估计器（DM-RS / SRS）与调度 | 默认扫频与用途 |
| :--- | :--- | :--- | :--- | :--- |
| [awgn_siso.json](../pusch_baseline/configs/awgn_siso.json) | 1T1R | 24 / 30 kHz · AWGN | `ls` / — · 无 TDD · 固定 Rank 1、非码本、MCS 5（表 1） | `-6..6 dB`（7 点），100 TB，bs 8<br>`python -m pusch_baseline` 默认配置，环境冒烟与 SISO AWGN 基线 |
| [tdl_2x2.json](../pusch_baseline/configs/tdl_2x2.json) | 2T2R | 24 / 30 kHz · TDL-C（100 ns, 3.5 GHz, 30 km/h, `normalize=true`） | `ls` / — · 无 TDD · 固定 Rank 2、TPMI 0、MCS 6（DM-RS `additional_position=2`） | `-8..16 dB`（7 点），100 TB，bs 4<br>2×2 双流 MIMO 衰落基线 |
| [cdl_c_4t32r.json](../pusch_baseline/configs/cdl_c_4t32r.json) | 4T32R<br>（BS 4×8 单极化 `"V"` / `−3 dB`） | 51 / 30 kHz · CDL-C（100 ns, 6.7 GHz, 3 km/h, `normalize=false`） | `ls` / — · 无 TDD · 固定 Rank 1、TPMI 12、MCS 14 | `-21..3 dB`（7 点），50 TB，bs 1<br>固定授权 4T32R CDL-C 参考 |
| [cdl_c_4t64r.json](../pusch_baseline/configs/cdl_c_4t64r.json) | 4T64R<br>（UE 2×2 omni / BS 8×8 `"V"` 38.901 下倾 10° / `0 dB`） | 51 / 30 kHz · CDL-C（100 ns, 6.7 GHz, 3 km/h, `normalize=false`） | `ls` / — · 无 TDD · 固定 Rank 1、TPMI 12、MCS 14 | `-24..0 dB`（7 点），50 TB，bs 1<br>固定授权 4T64R CDL-C 参考 |
| [cdl_c_4t128r.json](../pusch_baseline/configs/cdl_c_4t128r.json) | 4T128R<br>（BS 8×16 单极化 `"V"` / `+3 dB`） | 51 / 30 kHz · CDL-C（100 ns, 6.7 GHz, 3 km/h, `normalize=false`） | `ls` / — · 无 TDD · 固定 Rank 1、TPMI 12、MCS 14 | `-27..-3 dB`（7 点），50 TB，bs 1<br>固定授权 4T128R CDL-C 参考 |
| [cdl_c_4t256r.json](../pusch_baseline/configs/cdl_c_4t256r.json) | 4T256R<br>（BS 16×16 单极化 `"V"` / `+6 dB`） | 51 / 30 kHz · CDL-C（100 ns, 6.7 GHz, 3 km/h, `normalize=false`） | `ls` / — · 无 TDD · 固定 Rank 1、TPMI 12、MCS 14 | `-30..-6 dB`（7 点），50 TB，bs 1<br>固定授权 4T256R CDL-C 参考 |
| [cdl_c_4t64r_adaptive.json](../pusch_baseline/configs/cdl_c_4t64r_adaptive.json) | 4T64R<br>（`8×8` `"V"` / `0 dB`） | 51 / 30 kHz · CDL-C（100 ns, 6.7 GHz, 3 km/h） | `ls` / `real` · 无 TDD；SRS 周期 4 时隙（`seq_id=1`）· Rank 1/2（5 对），门限 MCS `{5@7.5, 9@10.5, 14@17.0 dB}`，裕量 1 dB，无 OLLA | `-24..0 dB`（7 点），24 TB<br>非 TDD 周期 SRS + 门限式 Rank/TPMI/MCS 自适应 |
| [cdl_c_4t64r_dsudd.json](../pusch_baseline/configs/cdl_c_4t64r_dsudd.json) | 4T64R<br>（`8×8` `"V"` / `0 dB`） | 48 / 30 kHz（满足 `B_SRS=0`）· CDL-C（100 ns, 6.7 GHz, 3 km/h） | `ls` / `real` · `DSUDD`；SRS 间隔 5 时隙（符号 10–13）· Rank 1/2（5 对），门限 MCS `{5, 9, 14}`，裕量 1 dB，无 OLLA | `-24..0 dB`（7 点），24 TB<br>TDD `DSUDD` 门限自适应与 CPU 计时基准 |

### 2. TDD `DSUDD` + OLLA 主对比配置（5 套）

> **共同基线**：`48 PRB / 30 kHz` · `CDL-C`（`100 ns`, `6.7 GHz`, `3 km/h`, `normalize=false`）· TDD `DSUDD`（SRS 间隔 5 时隙，符号 10–13）· 估计器 `lmmse`（DM-RS）/ `real`（SRS）· Rank 1 + 27 档单调 `mcs_indices` 阶梯（表 1 跳过与前档 TBS 相同的边界档 MCS 10 与 MCS 17）· OLLA `mcs_index`（`ladder`，步长 `1.0`）· `seed=20261112`。

| 配置文件 | 阵面（相对 64R 增益） | OLLA 目标、窗口与稳态门限 | 默认扫频与样本 | 典型用途 |
| :--- | :---: | :--- | :--- | :--- |
| [cdl_c_4t32r_codebooks.json](../pusch_baseline/configs/cdl_c_4t32r_codebooks.json) | 4T32R（`4×8` `"V"` / `−3 dB`） | 目标 10%±5%，100 预热 + 100 评估，窗 20 | `-17..3 dB`（6 点），100 TB | 32R 主对比配置（码本 / ICE-RCE / 瀑布图） |
| [cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json) | 4T64R（`8×8` `"V"` / `0 dB`） | 目标 10%±5%，100 预热 + 100 评估，窗 20（脚本自动展开全码本 / 三子集） | `-20..0 dB`（6 点），100 TB | **`run_uplink.py`、`run_ice_rce.py`、`run_mcs_waterfall.py` 默认主配置** |
| [cdl_c_4t128r_codebooks.json](../pusch_baseline/configs/cdl_c_4t128r_codebooks.json) | 4T128R（`8×16` `"V"` / `+3 dB`） | 目标 10%±5%，100 预热 + 100 评估，窗 20 | `-23..-3 dB`（6 点），100 TB | 128R 主对比配置（码本 / ICE-RCE / 瀑布图） |
| [cdl_c_4t256r_codebooks.json](../pusch_baseline/configs/cdl_c_4t256r_codebooks.json) | 4T256R（`16×16` `"V"` / `+6 dB`） | 目标 10%±5%，100 预热 + 100 评估，窗 20 | `-26..-6 dB`（6 点），100 TB | 256R 主对比配置（码本 / ICE-RCE / 瀑布图） |
| [cdl_c_4t64r_codebooks_long.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json) | 4T64R（`8×8` `"V"` / `0 dB`） | 目标 10%±4%，**500 预热 + 600 评估**，窗 120，开启 `max_mcs_spread=1.5` 三窗口稳定门限 | `-20..0 dB`（9 点），600 TB | 高精度长扫频与 README 示例图 1 基线（配合 `--warmup-tb 240 --num-tb 300`） |

> [!TIP]
> 双极化交叉阵面无需另建配置文件，可直接通过 `--bs-panel 4x4xdual` / `4x8xdual` / `8x8xdual` / `8x16xdual` 在任一入口实时覆盖切换。

---

## 全部 33 个测试文件索引（Unit Test Index）

磁盘目录保持 `pusch_baseline/tests/test_*.py` 扁平布局（以对齐 CI 与相对配置路径），常用运行命令：

```bash
# 多进程并行运行（推荐，支持任意工作目录）
python -B -m pusch_baseline.tests.run_parallel --workers 4

# 全量串行运行（仓库根目录执行，与 CI 一致；33 个文件，共 352 项测试）
python -B -m unittest discover -s pusch_baseline/tests -v

# 单文件运行示例（仓库根目录执行）
python -B -m unittest pusch_baseline/tests/test_srs.py -v
```

### 5 大功能域总览

| 功能域 | 文件数 | 测试数 | 核心覆盖范围 |
| :--- | :---: | :---: | :--- |
| **1. PHY 链路、编解码与接收检测** | 7 | 42 | FX 图缓存、信道重放、DM-RS LS、38.214/38.212 低码率 TB、Rank 1 与 Rank 2–4 LMMSE |
| **2. 连续信道、多端口 SRS 与 DM-RS LMMSE** | 4 | 53 | CDL/TDL 连续轨迹、38.211 常规 CP 时钟、DM-RS LMMSE、四曲线 ICE/RCE、多端口 SRS |
| **3. 链路自适应、在线 OLLA 与 TDD 调度总控** | 11 | 77 | PRB Gram 去噪偏、TPMI/Rank/MCS 选择、OLLA 控速、三窗口稳态、TDD `DSUDD`、13 配置校验 |
| **4. MCS 瀑布图、CLI、统计置信区间与汇总** | 6 | 80 | 4 入口默认输出契约、共享信道库、多 RX 阵面 CLI、Bootstrap 95% CI、多种子汇总与断点续跑 |
| **5. 无损加速等价性与全链路硬化回归** | 5 | 100 | Tier 1/2 数值等价性 + PHY / 信道 / 工作流三套审计级数值与边界防护回归 |
| **合计** | **33** | **352** | **全量单测套件** |

<details>
<summary><strong>1. PHY 链路、编解码与接收检测（7 个文件，42 项测试）</strong></summary>

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_adaptive_phy_graph.py](../pusch_baseline/tests/test_adaptive_phy_graph.py) | 5 | `link.py`, `low_rate_tb.py`, `adaptive_simulation.py` | `--compile-phy` PyTorch FX 图执行与即时执行逐槽数值一致 |
| [test_channel_replay.py](../pusch_baseline/tests/test_channel_replay.py) | 7 | `link.py`, `paired_inputs.py` | 固定授权扫频信道重放；Philox 按物理 TB 索引配对净荷与噪声 |
| [test_compiled_tb_decoder.py](../pusch_baseline/tests/test_compiled_tb_decoder.py) | 1 | `link.py` | `TBDecoder` 跨时隙与跨空间授权缓存复用 |
| [test_dmrs_ls.py](../pusch_baseline/tests/test_dmrs_ls.py) | 2 | `link.py` | 导频精确抵消时 LS 解扩、含噪估计及方差与原生实现一致 |
| [test_low_rate_tb.py](../pusch_baseline/tests/test_low_rate_tb.py) | 8 | `low_rate_tb.py`, `link.py` | 38.214 TBS 正向半整舍入、38.212 BG1/BG2 边界与低码率 RV0 码字（含 MATLAB `nrTBS`/`nrULSCH` 逐比特核对） |
| [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py) | 11 | `multi_rank_detector.py`, `link.py`, `config.py`, `mcs_waterfall.py` | Rank 2–4 `MultiRankLmmseDetector` 与 Sionna `LinearDetector` 等价、极值/`torch.compile` 稳健性、32R–256R 配置与端到端冒烟 |
| [test_rank_one_detector.py](../pusch_baseline/tests/test_rank_one_detector.py) | 8 | `rank_one_detector.py`, `link.py` | 单流无偏检测器与 Sionna 完整线性接收机数值等价、共轭视图及零方差边界 |

</details>

<details>
<summary><strong>2. 连续信道、多端口 SRS 与 DM-RS LMMSE（4 个文件，53 项测试）</strong></summary>

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py) | 21 | `continuous_channel.py`, `adaptive_simulation.py`, `link.py`, `srs.py`, `simulation.py` | CDL/TDL/自定义信道连续轨迹、38.211 常规 CP 符号时钟、双精度多普勒相位与 UE 偏航角采样 |
| [test_dmrs_lmmse.py](../pusch_baseline/tests/test_dmrs_lmmse.py) | 11 | `dmrs_lmmse.py`, `link.py` | Rank 1–4 稠密后验一致性、非笛卡尔双符号 CDM 分离、零导频防 NaN 与大带宽初始化性能 |
| [test_ice_rce.py](../pusch_baseline/tests/test_ice_rce.py) | 8 | `run_ice_rce.py`, `continuous_channel.py` | 四曲线 ICE/RCE 同 CIR 分组共享、跨 SNR 指纹校验、低 SNR 放大图与 CSV/JSON 写出 |
| [test_srs.py](../pusch_baseline/tests/test_srs.py) | 13 | `srs.py` | 1/2/4 端口循环移位 SRS 正交性、公共时延斜率补偿抗大时延扩展泄露与跨 SNR 观测复用 |

</details>

<details>
<summary><strong>3. 链路自适应、在线 OLLA 与 TDD 调度总控（11 个文件，77 项测试）</strong></summary>

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_adaptation.py](../pusch_baseline/tests/test_adaptation.py) | 17 | `adaptation.py` | 12 子载波 PRB Gram 宽带收缩去噪偏、MI 准则 TPMI/Rank/MCS 选择、极值防溢出与高 SNR 秩亏信道 |
| [test_adaptive_simulation.py](../pusch_baseline/tests/test_adaptive_simulation.py) | 6 | `adaptive_simulation.py`, `srs.py`, `config.py` | SRS 探测周期、授权切换与吞吐量时隙记账 |
| [test_codebook_comparison.py](../pusch_baseline/tests/test_codebook_comparison.py) | 2 | `simulation.py`, `adaptive_simulation.py`, `link.py` | 固定秩三码本同信道配对对比与预编码折叠等价性 |
| [test_mcs_index_adaptation.py](../pusch_baseline/tests/test_mcs_index_adaptation.py) | 2 | `adaptive_simulation.py`, `link.py` | 在线直控 MCS 索引调度闭环回归 |
| [test_mcs_stability.py](../pusch_baseline/tests/test_mcs_stability.py) | 6 | `mcs_stability.py` | 三窗口 MCS 漂移与合并 BLER 判定状态机 |
| [test_mcs_state.py](../pusch_baseline/tests/test_mcs_state.py) | 6 | `olla.py`, `config.py` | `McsIndexController` 连续状态、`ladder`/`index` 轴映射与配置校验 |
| [test_olla.py](../pusch_baseline/tests/test_olla.py) | 8 | `olla.py`, `config.py` | `OllaController` 目标 BLER 校准与窗口边界配置 |
| [test_online_olla.py](../pusch_baseline/tests/test_online_olla.py) | 3 | `olla.py`, `adaptive_simulation.py` | 逐 TTI 外环反馈与测量期记账 |
| [test_simulation.py](../pusch_baseline/tests/test_simulation.py) | 14 | `simulation.py`, `config.py`, `link.py`, `__main__.py` | 原生链路端到端回归、全部 13 套内置配置校验、纯 Python 有效码率与噪声检查及 PyTorch 线程控制 |
| [test_target_sweep.py](../pusch_baseline/tests/test_target_sweep.py) | 6 | `adaptive_simulation.py`, `olla.py`, `link.py` | 共享衰落预热/测量衔接、连续模式漂移门限与目标吞吐状态判定 |
| [test_tdd_simulation.py](../pusch_baseline/tests/test_tdd_simulation.py) | 7 | `adaptive_simulation.py`, `config.py` | 非法调度图样/周期拦截、TDD `DSUDD` 物理时隙相位衔接与完整周期真实吞吐量记账 |

</details>

<details>
<summary><strong>4. MCS 瀑布图、CLI 入口、统计置信区间与输出汇总（6 个文件，80 项测试）</strong></summary>

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_cli_and_aggregation.py](../pusch_baseline/tests/test_cli_and_aggregation.py) | 13 | `seed_aggregation.py`, `mcs_waterfall_plot.py`, `__main__.py`, `aggregate_seeds.py`, `run_uplink.py`, `run_ice_rce.py`, `run_mcs_waterfall.py` | 4 入口默认顶层 `results/` 契约、进程池前置校验、多种子合法性、错块早停与瀑布图边界绘制 |
| [test_comparison_outputs.py](../pusch_baseline/tests/test_comparison_outputs.py) | 7 | `comparison_outputs.py`, `outputs.py`, `__main__.py`, `run_uplink.py` | 三码本曲线顺序、目标 BLER 标注、配对差值 CSV/JSON 与终端报告格式 |
| [test_mcs_waterfall_channel.py](../pusch_baseline/tests/test_mcs_waterfall_channel.py) | 21 | `mcs_waterfall_channel.py`, `mcs_waterfall.py`, `link.py` | 共享信道库指纹核对与重放、固定 SNR 去重、跨 MCS 噪声配对、批大小无关性、短符号切片与按需权重缓存 |
| [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py) | 8 | `simulation.py`, `__main__.py`, `run_uplink.py`, `run_ice_rce.py`, `run_mcs_waterfall.py`, `outputs.py`, `comparison_outputs.py`, `seed_aggregation.py` | 6 套 32R/128R/256R 配置、全 4 入口 `--rx-ant`/`--bs-panel`/`--bank-dir` 与 SNR 平移、天线元数据与四类图表标题 |
| [test_throughput_statistics.py](../pusch_baseline/tests/test_throughput_statistics.py) | 17 | `throughput_statistics.py`, `seed_aggregation.py`, `run_uplink.py` | 相干时间自适应块长、循环块 Bootstrap 95% CI、配对指纹/TB 数/历史裁剪区间校验与多种子 Student-t 汇总 |
| [test_waterfall_resume.py](../pusch_baseline/tests/test_waterfall_resume.py) | 14 | `run_mcs_waterfall.py`, `mcs_waterfall.py` | 瀑布图修订版 10、检查点来源与完整性校验、目录链接防护及固定/自适应网格整行恢复 |

</details>

<details>
<summary><strong>5. 无损加速等价性与全链路数值 / 工作流硬化回归（5 个文件，100 项测试）</strong></summary>

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py) | 7 | `fast_ldpc.py`, `dmrs_lmmse.py`, `rank_one_detector.py`, `link.py`, `simulation.py`, `paired_inputs.py`, `mcs_waterfall.py` | 边空间 LDPC 精确等价；1D PAM 解映射极值防溢出；组件共享、核心自适应线程预算与 `noise.npy` 回退 |
| [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py) | 6 | `link.py`, `mcs_waterfall.py`, `adaptive_simulation.py`, `continuous_channel.py`, `adaptation.py`, `srs.py`, `mcs_waterfall_channel.py`, `run_uplink.py`, `run_ice_rce.py`, `run_mcs_waterfall.py` | 28-bit Gold PRNG 与扰码预填充；发射网格缓存与扁平多种子进程池；CDL/TDL 缓存、Rank-1/2 闭式评分、SRS 加速与内存直接哈希 |
| [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) | 34 | `multi_rank_detector.py`, `dmrs_lmmse.py`, `rank_one_detector.py`, `fast_ldpc.py`, `link.py`, `low_rate_tb.py`, `paired_inputs.py` | `dc_null` 物理子载波频域协方差；极端幅值/弱无噪/空批 DM-RS LMMSE/LS；单/多流检测器（complex128 Gram、退化谱 Jacobi 正交、混零/无穷大方差 Schur 补、7D 广播对齐与样本隔离）；LDPC/低码率 `±inf`/`NaN` 防护；编译图、空批/广播信道/`no` 校验与噪声映射原子写盘 |
| [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) | 28 | `adaptation.py`, `continuous_channel.py`, `adaptive_simulation.py`, `srs.py`, `link.py`, `olla.py`, `mcs_stability.py`, `mcs_waterfall_channel.py` | 信道域 SVD 抵消抑制与秩亏零空间 tie-break；四阶 Gram 与单/双精度极值防溢出/下溢；CUDA `SoundingChannel` 归一化；CDL `rays.xpr` 与自定义 CIR 原地变更同步；信道库物理指纹、码本候选与 OLLA/稳定性边界防护 |
| [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) | 25 | `mcs_waterfall.py`, `mcs_waterfall_channel.py`, `mcs_waterfall_plot.py`, `run_mcs_waterfall.py`, `throughput_statistics.py`, `seed_aggregation.py`, `outputs.py`, `comparison_outputs.py`, `config.py`, `simulation.py`, `run_uplink.py`, `run_ice_rce.py`, `run_parallel.py` | 瀑布图配置/精度/噪声范围/严格 JSON（含重复键）/布尔混淆与损坏库/目录树（含 `..` 与祖先链接）防护；新输出目录断链与语法前置校验；`thp_scheduled_mbps` 输出；Bootstrap/多种子溢出防护、CSV 防注入与原子写盘；极值配置与多种子异常取消 |

</details>

---

## 文档、CI、打包与本地结果目录规范（Docs, CI and Local Results）

### 仓库内已跟踪的文档与工程文件

| 文件 | 用途 |
| :--- | :--- |
| [README.md](../README.md) / [README_EN.md](../README_EN.md) | 项目中英文精简主文档（核心结构、快速上手与实现概览） |
| [usage.md](usage.md) | 完整使用、安装、5 入口进阶示例、18 项 CLI 参数、13 套配置 Schema 与 FAQ 指南 |
| [architecture.md](architecture.md) | 端到端链路算法实现、CSI 预测与外部 CIR 接口、物理与统计口径、3GPP 对照矩阵与单测验证 |
| [sionna2-validation.md](sionna2-validation.md) | Sionna 2.2 / PyTorch 迁移验证报告、上行多普勒消融实验与 CPU 计时 |
| [figures/thp_vs_snr_ice_rce_continuous.png](figures/thp_vs_snr_ice_rce_continuous.png) | README 示例图 1：连续信道 ICE vs RCE 四曲线吞吐量图 |
| [figures/bler_waterfall_mcs_table1_continuous.png](figures/bler_waterfall_mcs_table1_continuous.png) | README 示例图 2：连续信道 MCS 表 1 全 29 档 BLER 瀑布图 |
| [pyproject.toml](../pyproject.toml) | Python 包元数据、`pusch-baseline` 入口脚本与 setuptools 打包范围（显式排除 `tests` 与 `results`） |
| [requirements.txt](../requirements.txt) | 锁定版本的运行时依赖（Sionna 2.2 + PyTorch 2.15 + NumPy/SciPy/Matplotlib） |
| [.github/workflows/ci.yml](../.github/workflows/ci.yml) | GitHub Actions 自动回归测试（Ubuntu Py3.14 + Windows Py3.14/3.15） |
| [.gitignore](../.gitignore) / [.gitattributes](../.gitattributes) | 忽略本地产物（`results/`、`pusch_baseline/results/`、`*.npy` 等）与强制 LF 换行符 |
| [CITATION.cff](../CITATION.cff) / [LICENSE](../LICENSE) | GitHub 引用元数据与 MIT 开源许可证 |

### 本地仿真结果目录规范（`.gitignore` 忽略，不入 Git）

本地运行的全部历史与现行实验产物统一存放在仓库顶层 `results/`（已从源码包 `pusch_baseline/` 解耦迁出），采用零数据丢失的 4 类归档结构，并配有本地检索总表 `results/INDEX.md`：

| 本地路径 | 存放内容 |
| :--- | :--- |
| `results/INDEX.md` | 全部 36 个历史/现行实验目录清单、历史路径迁移对照表与 README 示例图 SHA-256 溯源表 |
| `results/showcase_sionna2/` | 当前 Sionna 2.2 / PyTorch 的 README 两张示例图源数据（`showcase_ice_rce_sionna2`、`showcase_waterfall_sionna2`） |
| `results/validation_sionna2/` | Sionna 2.2 迁移逐块核对、5 种子对照与 CPU 计时数据包（`migration_sionna2_20261202`） |
| `results/archive_tf_baseline/` | 历史 TensorFlow / Sionna 1.2.2 完整扫频、瀑布图与消融归档（22 个目录） |
| `results/archive_pilots_smoke/` | 早期冒烟、三信道验收与小规模试点归档（11 个目录） |
| `results/<prefix>_<UTC>/` | **新运行默认落点**：执行 `python -m pusch_baseline`、`run_uplink.py`、`run_ice_rce.py` 或 `run_mcs_waterfall.py` 时生成（如 `results/uplink_<UTC>/`），与 4 个归档目录互不干扰 |

<details>
<summary><strong>目录整理约束与历史路径映射说明（展开查看）</strong></summary>

- **旧路径速查**：
  - 阶段一包内分类路径 `pusch_baseline/results/<分类目录>/<实验名>/` 现直接对应顶层 `results/<分类目录>/<实验名>/`；
  - 更早期未分类的旧平铺路径 `pusch_baseline/results/<实验名>/` 已归入顶层 4 大分类目录 `results/{showcase_sionna2,validation_sionna2,archive_tf_baseline,archive_pilots_smoke}/<实验名>/`（全部 36 组历史实验逐项对照表见 `results/INDEX.md` §4.1，可按旧路径或实验名全文检索）。
- **源码与测试保持稳定扁平路径的原因**：
  - 根部 `run_uplink.py` / `run_ice_rce.py` / `run_mcs_waterfall.py` / `aggregate_seeds.py` 直接由 README CLI 命令及单元测试顶层导入；
  - `pusch_baseline/*.py`（24 个模块）对外提供稳定的 `pusch_baseline.<module>` 扁平导入契约；
  - `pusch_baseline/tests/test_*.py`（33 个测试文件）与 [run_parallel.py](../pusch_baseline/tests/run_parallel.py) 绑定了 GitHub Actions CI 发现路径及 `Path(__file__).resolve().parents[1] / "configs"` 相对配置定位。因此通过本索引的 **7 层模块地图** 与 **5 大功能域测试表** 实现逻辑分层导航，避免拆分子包破坏外部导入与单测契约。

</details>
