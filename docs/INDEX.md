# 仓库路径总索引（Repository Path Index）

> **10 秒定位仓库任意文件**：涵盖全部 **5 个 CLI 入口**、**24 个核心模块**（7 层架构）、**13 套内置配置**、**33 个单元测试文件（346 项测试）**、文档/CI/打包配置，以及本地结果目录规范。<br>
> 返回主说明：[简体中文 README](../README.md) · [English README](../README_EN.md)

<p>
  <a href="#仓库顶层全景">顶层全景</a> •
  <a href="#按任务快速找文件">按任务找文件</a> •
  <a href="#全部-5-个-cli-入口与默认输出路径">CLI 入口</a> •
  <a href="#核心包-pusch_baseline-7-层模块地图">7 层模块地图</a> •
  <a href="#全部-13-套内置配置对照表">13 套配置</a> •
  <a href="#全部-33-个测试文件索引">33 个测试文件</a> •
  <a href="#文档ci打包与本地结果目录规范">文档与本地结果</a>
</p>

---

## 仓库顶层全景

| 路径 | 角色 | 内容速览 |
| :--- | :--- | :--- |
| [run_uplink.py](../run_uplink.py) | 主实验入口 1 | 三码本（Full / Partial / Non-coherent）同信道配对对比，支持 `--single` 与 `--seeds` |
| [run_ice_rce.py](../run_ice_rce.py) | 主实验入口 2 | SRS × DM-RS 理想/实际估计（ICE vs RCE）四曲线配对对比与绘图 |
| [run_mcs_waterfall.py](../run_mcs_waterfall.py) | 主实验入口 3 | MCS 表 1（0–28）固定档位 BLER 瀑布图（断点续跑、亚 dB 加密、按需权重缓存） |
| [aggregate_seeds.py](../aggregate_seeds.py) | 离线汇总工具 | 合并多个仅 `seed` 不同的结果目录，输出跨场景 Student-t 95% 置信区间 |
| `pusch_baseline/` | 核心 Python 包 | 24 个功能模块（见下方[7 层模块地图](#核心包-pusch_baseline-7-层模块地图)） |
| `pusch_baseline/configs/` | 场景配置文件 | 13 套内置 JSON 配置（见下方[13 套内置配置对照表](#全部-13-套内置配置对照表)） |
| `pusch_baseline/tests/` | 单元测试套件 | 33 个 `test_*.py` 文件（共 **346 项测试**）+ 并行执行入口 [run_parallel.py](../pusch_baseline/tests/run_parallel.py)（见下方[33 个测试文件索引](#全部-33-个测试文件索引)） |
| `docs/` | 文档、总索引与示例图 | 本索引 [INDEX.md](INDEX.md)、[迁移验证报告](sionna2-validation.md)、[示例图目录](#文档ci打包与本地结果目录规范) |
| `.github/workflows/` | 持续集成 | [ci.yml](../.github/workflows/ci.yml)（Ubuntu/Windows + Python 3.14/3.15 全量单测） |
| `results/` | 本地实验产物与统一输出区（不入 Git） | 4 大分类归档目录（36 组实验）+ 本地索引 `results/INDEX.md` + 新运行默认落点（见[本地结果目录规范](#文档ci打包与本地结果目录规范)） |

---

## 按任务快速找文件

| 我想做什么 | 先去哪个文件 | 关键符号 / 备注 |
| :--- | :--- | :--- |
| **修改天线阵列、PRB、SCS、TDD、信道或 OLLA 参数** | `pusch_baseline/configs/*.json` + [config.py](../pusch_baseline/config.py) | `SimulationConfig`, `load_config`（严格校验，未知字段直接报错） |
| **导出连续 SRS 观测与真实 PUSCH 信道（CSI 预测研究）** | [adaptive_simulation.py](../pusch_baseline/adaptive_simulation.py) + [continuous_channel.py](../pusch_baseline/continuous_channel.py) | `SoundingChannel`, `sounding_epochs`, `ContinuousCir` |
| **接入自定义外部信道（如射线追踪 / 实测 CIR）** | [simulation.py](../pusch_baseline/simulation.py) + [link.py](../pusch_baseline/link.py) | `simulate(..., channel_model_factory=...)`, `build_cir_model` |
| **修改多端口 SRS 导频、循环移位解扩或公共时延斜率补偿** | [srs.py](../pusch_baseline/srs.py) | `SrsEstimator`（`prepare_pilots`, `estimate_from_observation`, `estimate_from_pilots`） |
| **修改 DM-RS LMMSE 先验协方差或 FD/TD-OCC 联合分离** | [dmrs_lmmse.py](../pusch_baseline/dmrs_lmmse.py) | `DmrsLmmseEstimator`（支持 Rank 1–4、Config Type 1/2、Length 1/2） |
| **修改单流 / 多流 LMMSE 接收检测与软解调** | [rank_one_detector.py](../pusch_baseline/rank_one_detector.py) + [multi_rank_detector.py](../pusch_baseline/multi_rank_detector.py) | `RankOneDetector`（Rank 1 无偏检测）、`MultiRankLmmseDetector`（Rank 2–4 对角协方差白化 + $L\times L$ Gram 求解，适配 32R/64R/128R/256R） |
| **修改 TPMI / Rank 评分、PRB Gram 去噪偏或 MCS 门限** | [adaptation.py](../pusch_baseline/adaptation.py) | `select_grant`, `select_grants`, `select_mcs_for_precoder` |
| **修改外环控速 OLLA 步长、MCS 阶梯状态或三窗口稳定门限** | [olla.py](../pusch_baseline/olla.py) + [mcs_stability.py](../pusch_baseline/mcs_stability.py) | `McsIndexController`, `OllaController`, `assess_mcs_stability` |
| **修改 3GPP TBS 量化、LDPC 译码、BG1/BG2 判决或低码率 RV0** | [fast_ldpc.py](../pusch_baseline/fast_ldpc.py) + [low_rate_tb.py](../pusch_baseline/low_rate_tb.py) + [link.py](../pusch_baseline/link.py) + [config.py](../pusch_baseline/config.py) | `FastLDPC5GDecoder`, `FastTBDecoder`, `low_rate_plan`, `LowRateTb`, `effective_ldpc_coderate`, `PuschLink` |
| **修改配对净荷比特前缀、标准化复噪声或 `--compile-phy` 图缓存** | [paired_inputs.py](../pusch_baseline/paired_inputs.py) + [link.py](../pusch_baseline/link.py) | `paired_pusch_inputs`, `make_adaptive_phy_graph_cache`, `PairedCir` |
| **修改吞吐量循环块 Bootstrap 95% CI、配对差值或多种子聚合** | [throughput_statistics.py](../pusch_baseline/throughput_statistics.py) + [seed_aggregation.py](../pusch_baseline/seed_aggregation.py) | `bootstrap_block_length`, `add_throughput_statistics`, `paired_throughput_differences`, `aggregate_seed_runs` |
| **修改 MCS 瀑布图共享信道库、断点续跑校验或亚 dB 二分步长** | [run_mcs_waterfall.py](../run_mcs_waterfall.py) + [mcs_waterfall_channel.py](../pusch_baseline/mcs_waterfall_channel.py) + [mcs_waterfall.py](../pusch_baseline/mcs_waterfall.py) | `WATERFALL_REVISION`, `write_channel_bank`, `WaterfallWeights`, `simulate_mcs_curve` |
| **修改图表样式、配色、图例或导出的 CSV/JSON 字段** | 按实验类型分属 5 处（注意 ICE/RCE 绘图在根脚本内）：<br>• 单场景：[outputs.py](../pusch_baseline/outputs.py)<br>• 三码本：[comparison_outputs.py](../pusch_baseline/comparison_outputs.py)<br>• 四曲线 ICE/RCE：[run_ice_rce.py](../run_ice_rce.py)<br>• MCS 瀑布图：[mcs_waterfall_plot.py](../pusch_baseline/mcs_waterfall_plot.py)<br>• 多种子汇总：[seed_aggregation.py](../pusch_baseline/seed_aggregation.py) | `write_results`, `write_comparison`, `write_ice_rce_comparison`, `write_mcs_waterfall_figure`, `write_seed_aggregate` |
| **排查线程配置、设备选择（CPU/CUDA）与多进程分片** | [simulation.py](../pusch_baseline/simulation.py) + 对应 `run_*.py` | `configure_worker_env`, `configure_runtime`（环境变量 `PUSCH_DEVICE` / `PUSCH_INTRA_THREADS` / `PUSCH_INTER_THREADS`） |
| **查看 Sionna 2.2 迁移核对数据、多普勒消融与 CPU 计时** | [sionna2-validation.md](sionna2-validation.md) | TF 1.2.2 vs PyTorch 2.2 逐块核对与计时表 |
| **查找本地已跑完的历史仿真结果与 README 原图数据** | 本地索引 `results/INDEX.md`（未入 Git） | 含全部 36 个历史/现行实验目录、历史路径迁移对照表与 SHA-256 示例图溯源 |

---

## 全部 5 个 CLI 入口与默认输出路径

| CLI 命令 | 源码路径 | 默认配置 | 默认输出目录 | 主要输出文件 | 典型常用参数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `python -m pusch_baseline`<br>（或 `pusch-baseline`） | [__main__.py](../pusch_baseline/__main__.py) | [awgn_siso.json](../pusch_baseline/configs/awgn_siso.json) | `./results/pusch_<UTC>/` | `summary.json`, `results.csv`, `BLER_vs_SNR.png`, `THP_vs_SNR.png` | `--config`, `--rx-ant` / `--bs-panel`, `--snr=...`, `--num-tb`, `--warmup-tb`, `--batch-size`, `--metric`, `--check`, `--compile-phy` |
| `python run_uplink.py` | [run_uplink.py](../run_uplink.py) | [cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json) | `results/uplink_<UTC>/` | `summary.json`, `results.csv`, `throughput_differences.csv`, `THP_vs_SNR.png`, `BLER_vs_SNR.png`（`--seeds` 时含 `seed_<id>/` 与 `aggregate/`） | `--config`, `--rx-ant` / `--bs-panel`, `--single`, `--snr=...`, `--warmup-tb`, `--num-tb`, `--channel-evolution`, `--tx-power-mode`, `--ue-yaw-offsets`, `--seed` / `--seeds`, `--workers`, `--compile-phy` |
| `python run_ice_rce.py` | [run_ice_rce.py](../run_ice_rce.py) | [cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json)<br>（默认 10 点按 RX 增益平移；64R 为 `-26..0 dB`） | `results/ice_rce_<UTC>/` | `summary.json`, `results.csv`, `paired_differences.csv`, `THP_vs_SNR_ice_rce.png`, `BLER_vs_SNR_ice_rce.png`（`--seeds` 时含 `seed_<id>/` 与 `aggregate/`） | `--config`, `--rx-ant` / `--bs-panel`, `--snr=...`, `--warmup-tb`, `--num-tb`, `--channel-evolution`, `--tx-power-mode`, `--ue-yaw-offsets`, `--seed` / `--seeds`, `--workers`, `--compile-phy` |
| `python run_mcs_waterfall.py` | [run_mcs_waterfall.py](../run_mcs_waterfall.py) | [cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json)<br>（默认网格按 RX 增益平移；64R 为 `-36..12 dB`） | `results/mcs_waterfall_<UTC>/` | `settings.json`, `channel_bank.json`, `mcs_checkpoints/`, `summary.json`, `results.csv`, `BLER_vs_SNR_MCS_table1.{png,pdf}` | `--config`, `--rx-ant` / `--bs-panel`, `--bank-dir`, `--num-tb`, `--batch-size`, `--snr-step`, `--snr-from` / `--snr-db=...`, `--mcs`, `--estimator`, `--channel-evolution`, `--seed`, `--workers` |
| `python aggregate_seeds.py <dirs...> --output-dir <dir>` | [aggregate_seeds.py](../aggregate_seeds.py) | 无（读取输入目录的 `summary.json`） | 必填 `--output-dir` | `summary.json`, `results.csv`, `paired_differences.csv`, `THP_vs_SNR_seed_mean.png` | 兼容 `run_uplink.py`、`run_ice_rce.py` 及 `python -m pusch_baseline` 的单种子输出目录 |

> [!NOTE]
> **统一默认输出目录规范**<br>
> 全部 4 个仿真入口（`python -m pusch_baseline` / `pusch-baseline`、`run_uplink.py`、`run_ice_rce.py`、`run_mcs_waterfall.py`）均统一默认输出至顶层 `results/<prefix>_<UTC>/`（`run_*.py` 按仓库根目录 `PROJECT_DIR / "results"` 解析，确保跨工作目录调用落点一致；`pusch-baseline` 按当前工作目录 `./results` 解析，避免非可编辑安装时写入只读 `site-packages`）。实验数据完全脱离 `pusch_baseline/` 源码包目录，且已列入 [`.gitignore`](../.gitignore)，亦可通过 `--output-dir` 显式指定任意保存路径。

---

## 核心包 `pusch_baseline/` 7 层模块地图

包内共 **24 个 `.py` 模块**，保持扁平稳定的 `pusch_baseline.<module>` 导入路径与清晰的分层无环依赖：

```mermaid
flowchart TB
  L1["1. 入口与配置<br/>__init__ / __main__ / config"]
  L5["5. 总控、闭环自适应与统计<br/>simulation / adaptive_simulation / olla / mcs_stability / throughput_statistics"]
  L6["6. MCS 瀑布图引擎<br/>mcs_waterfall_channel / mcs_waterfall / mcs_waterfall_plot"]
  L3["3. 连续信道与 SRS<br/>continuous_channel / srs"]
  L4["4. 信道估计与链路自适应<br/>dmrs_lmmse / adaptation"]
  L2["2. PHY 链路、编解码与配对输入<br/>link / fast_ldpc / low_rate_tb / rank_one_detector / multi_rank_detector / paired_inputs"]
  L7["7. 结果写出、对比与多种子聚合<br/>outputs / comparison_outputs / seed_aggregation"]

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

| 层级 | 模块（行数） | 核心职责 | 关键公开类 / 函数 / 常量 | 主要对应测试文件 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 入口与配置** | [__init__.py](../pusch_baseline/__init__.py) (6) | 包顶层公共 API 导出 | `SimulationConfig`, `load_config`, `simulate`, `simulate_codebook_comparison` | 17 个端到端测试文件（见 [test_simulation.py](../pusch_baseline/tests/test_simulation.py) 等） |
| | [__main__.py](../pusch_baseline/__main__.py) (118) | 单场景 CLI（`python -m pusch_baseline` / `pusch-baseline`，支持 `--rx-ant` / `--bs-panel`） | `main` | [test_simulation.py](../pusch_baseline/tests/test_simulation.py), [test_comparison_outputs.py](../pusch_baseline/tests/test_comparison_outputs.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py) |
| | [config.py](../pusch_baseline/config.py) (1006) | 纯 Python（零 torch/sionna/numpy 依赖）配置数据类、严格 JSON 加载、32R–256R 标准阵面与 `--bs-panel` 解析（上限 65,536 天线）、SNR 范围与 38.214/38.212 有效码率检查 | `CarrierSettings`, `DmrsSettings`, `PuschSettings`, `PanelSettings`, `ChannelSettings`, `SweepSettings`, `OllaSettings`, `AdaptationSettings`, `SimulationConfig`, `SUPPORTED_RX_ANTENNAS`, `CANONICAL_BS_PANELS`, `rx_array_gain_shift_db`, `canonical_bs_panel`, `parse_bs_panel_spec`, `with_rx_antennas`, `load_config`, `loads_strict_json`, `effective_ldpc_coderate`, `validate_grant_coderate`, `checked_noise_variance`, `SRS_BANDWIDTHS_PRB` | [test_simulation.py](../pusch_baseline/tests/test_simulation.py), [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py) + 21 个测试 |
| **2. PHY、编解码与输入** | [link.py](../pusch_baseline/link.py) (1275) | 单 UE Sionna NR PUSCH 链路、38.214 精确 TBS 修正、DM-RS LS 估计、28-bit 并行 Gold PRNG/扰码预填充、发射网格缓存、单/多流大阵列 LMMSE 检测路由与可选 FX 图缓存 | `PuschLink`, `PairedCir`, `build_cir_model`, `precoder_amplitude_scale`, `make_adaptive_phy_graph_cache` | [test_dmrs_ls.py](../pusch_baseline/tests/test_dmrs_ls.py), [test_simulation.py](../pusch_baseline/tests/test_simulation.py), [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py), [test_channel_replay.py](../pusch_baseline/tests/test_channel_replay.py), [test_adaptive_phy_graph.py](../pusch_baseline/tests/test_adaptive_phy_graph.py), [test_compiled_tb_decoder.py](../pusch_baseline/tests/test_compiled_tb_decoder.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| | [fast_ldpc.py](../pusch_baseline/fast_ldpc.py) (362) | 边空间精确 `boxplus-phi` 5G NR LDPC 与传输块译码器（零度数补零、与 Sionna 精确一致、`fullgraph=True` 兼容） | `FastLDPC5GDecoder`, `FastTBDecoder` | [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_compiled_tb_decoder.py](../pusch_baseline/tests/test_compiled_tb_decoder.py), [test_low_rate_tb.py](../pusch_baseline/tests/test_low_rate_tb.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| | [low_rate_tb.py](../pusch_baseline/low_rate_tb.py) (185) | 3GPP 38.212 §6.2.2 显式 BG1/BG2 判定与不封顶低码率 RV0 速率匹配（QPSK–256-QAM） | `LowRatePlan`, `LowRateTb`, `low_rate_plan`, `low_rate_tb`, `MAX_EFFECTIVE_CODERATE` | [test_low_rate_tb.py](../pusch_baseline/tests/test_low_rate_tb.py), [test_adaptive_phy_graph.py](../pusch_baseline/tests/test_adaptive_phy_graph.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| | [rank_one_detector.py](../pusch_baseline/rank_one_detector.py) (346) | 单流无偏 LMMSE 检测与精确 1D PAM max-log 软解调（免构造 $N_{\mathrm{rx}}\times N_{\mathrm{rx}}$ 接收协方差、全数据符号预切片、极端幅值保护） | `RankOneDetector` | [test_rank_one_detector.py](../pusch_baseline/tests/test_rank_one_detector.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| | [multi_rank_detector.py](../pusch_baseline/multi_rank_detector.py) (913) | Rank 2–4 对角协方差无偏 LMMSE 检测与 1D PAM max-log 软解调（数据 RE 预提取 + 逐天线白化 + $L\times L$ Gram 求解，$O(N_{\mathrm{rx}} L^2 + L^3)$，适配 32R–256R） | `MultiRankLmmseDetector` | [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| | [paired_inputs.py](../pusch_baseline/paired_inputs.py) (115) | 按物理 TB 索引隔离 Philox 流生成可复现净荷比特前缀、单位方差复 AWGN 及共享 `noise.npy` 内存映射 | `paired_pusch_inputs`, `paired_payload_bits`, `write_paired_noise_memmap` | [test_channel_replay.py](../pusch_baseline/tests/test_channel_replay.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| **3. 连续信道与 SRS** | [continuous_channel.py](../pusch_baseline/continuous_channel.py) (654) | 跨 SRS 周期解析连续 CDL（缓存空间矩阵 `W_gemm`）/ TDL（正弦时间因子分解）采样器与 38.211 §5.3.1 常规 CP 符号时钟 | `ContinuousCir`, `sample_slot_cir` | [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py), [test_ice_rce.py](../pusch_baseline/tests/test_ice_rce.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) |
| | [srs.py](../pusch_baseline/srs.py) (598) | 38.211 单资源多端口 comb-2 循环移位 SRS、公共时延相位斜率补偿 CDM 估计与预缓存连续内存路径 | `SrsEstimator` | [test_srs.py](../pusch_baseline/tests/test_srs.py), [test_adaptive_simulation.py](../pusch_baseline/tests/test_adaptive_simulation.py), [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) |
| **4. 估计与链路自适应** | [dmrs_lmmse.py](../pusch_baseline/dmrs_lmmse.py) (779) | Rank 1–4 时频可分离 DM-RS LMMSE（指数 PDP + Jakes 先验，CDM 组 FD/TD-OCC 联合特征基分离，单流零多余分配路径） | `DmrsLmmseEstimator` | [test_dmrs_lmmse.py](../pusch_baseline/tests/test_dmrs_lmmse.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) |
| | [adaptation.py](../pusch_baseline/adaptation.py) (774) | 12 子载波 PRB Gram 分组 GEMM、宽带 Wiener 收缩去噪偏与 Rank-1/2 闭式向量化 TPMI/MCS 选择，Rank 1–4 在 Gram 矩阵精度不足时回到信道矩阵做 SVD | `GrantKey`, `GrantCandidate`, `select_grant`, `select_grants`, `select_mcs_for_precoder` | [test_adaptation.py](../pusch_baseline/tests/test_adaptation.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) |
| **5. 闭环控制与统计** | [simulation.py](../pusch_baseline/simulation.py) (355) | 固定授权扫频、三码本/接收机配对对比总控，天线覆盖/线程/种子/图模式 CLI 辅助与运行时配置工具 | `simulate`, `simulate_codebook_comparison`, `simulate_receiver_comparison`, `add_antenna_arguments`, `apply_antenna_overrides`, `format_antenna_tag`, `default_intra_threads`, `configure_worker_env`, `configure_runtime`, `add_worker_thread_arguments`, `add_adaptive_phy_argument`, `add_seed_arguments` | [test_simulation.py](../pusch_baseline/tests/test_simulation.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py), [test_codebook_comparison.py](../pusch_baseline/tests/test_codebook_comparison.py), [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py), [test_waterfall_resume.py](../pusch_baseline/tests/test_waterfall_resume.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py) |
| | [adaptive_simulation.py](../pusch_baseline/adaptive_simulation.py) (1083) | TDD 物理时隙轴、SRS 探测调度、缓存 `tap_response`、同槽无噪信号与发射网格复用、`matmul` 预编码折叠及 CSI 预测流接口 | `SoundingChannel`, `sounding_epochs`, `simulate_adaptive` | [test_adaptive_simulation.py](../pusch_baseline/tests/test_adaptive_simulation.py), [test_codebook_comparison.py](../pusch_baseline/tests/test_codebook_comparison.py), [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py), [test_target_sweep.py](../pusch_baseline/tests/test_target_sweep.py), [test_tdd_simulation.py](../pusch_baseline/tests/test_tdd_simulation.py), [test_mcs_index_adaptation.py](../pusch_baseline/tests/test_mcs_index_adaptation.py), [test_online_olla.py](../pusch_baseline/tests/test_online_olla.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) |
| | [olla.py](../pusch_baseline/olla.py) (126) | 基于 ACK/NACK 反馈的外环控制器（旧版 `sinr_margin` 偏移与直控连续 `mcs_index` 状态机） | `OllaController`, `McsIndexController` | [test_olla.py](../pusch_baseline/tests/test_olla.py), [test_mcs_state.py](../pusch_baseline/tests/test_mcs_state.py), [test_online_olla.py](../pusch_baseline/tests/test_online_olla.py), [test_target_sweep.py](../pusch_baseline/tests/test_target_sweep.py) |
| | [mcs_stability.py](../pusch_baseline/mcs_stability.py) (110) | 最近 3 个不重叠窗口的 MCS 漂移幅度与合并 BLER 稳定性检查 | `assess_mcs_stability` | [test_mcs_stability.py](../pusch_baseline/tests/test_mcs_stability.py) |
| | [throughput_statistics.py](../pusch_baseline/throughput_statistics.py) (366) | SRS 周期循环块 Bootstrap 95% 置信区间（块长兼顾 `n^(1/3)` 与相干时间 `0.423 / f_D`）、配对来源验证及配对差值 | `BOOTSTRAP_REPLICATES`, `BOOTSTRAP_SEED`, `COHERENCE_TIME_FACTOR`, `bootstrap_block_length`, `coherence_time_s`, `add_throughput_statistics`, `index_snr_points`, `validate_pairing_sources`, `paired_throughput_differences` | [test_throughput_statistics.py](../pusch_baseline/tests/test_throughput_statistics.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |
| **6. 瀑布图引擎** | [mcs_waterfall_channel.py](../pusch_baseline/mcs_waterfall_channel.py) (521) | 共享 memmap 物理信道与噪声库（内存直接 SHA-256 指纹）及分条锁保护的按需每 SNR 预编码权重文件缓存 | `slot_fingerprint`, `write_channel_bank`, `WaterfallWeights` | [test_mcs_waterfall_channel.py](../pusch_baseline/tests/test_mcs_waterfall_channel.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |
| | [mcs_waterfall.py](../pusch_baseline/mcs_waterfall.py) (421) | 固定 MCS 批量评估、跨 SNR 共享噪声/净荷/发射网格复用、多线程 4 端口位精确折叠与按 RX 增益对齐的亚 dB 自适应二分加密、逐点校验和采样重放 | `WATERFALL_REVISION`, `WATERFALL_SNRS`, `validated_checkpoints`, `sample_curve`, `waterfall_snr_grid`, `simulate_mcs_curve` | [test_mcs_waterfall_channel.py](../pusch_baseline/tests/test_mcs_waterfall_channel.py), [test_waterfall_resume.py](../pusch_baseline/tests/test_waterfall_resume.py), [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py), [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py), [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |
| | [mcs_waterfall_plot.py](../pusch_baseline/mcs_waterfall_plot.py) (180) | 多调制分组（QPSK / 16-QAM / 64-QAM / 256-QAM）对数 BLER 瀑布图 PNG/PDF 绘制 | `write_mcs_waterfall_figure` | [test_cli_and_aggregation.py](../pusch_baseline/tests/test_cli_and_aggregation.py) |
| **7. 输出与聚合** | [outputs.py](../pusch_baseline/outputs.py) (556) | 逐点 Wilson/零错上界 BLER 汇总、天线标签格式化、保留 umask 权限的原子写出（`atomic_open`）、无链接目录树与新目录前置校验、UTF-8 CSV 文本防公式注入与单场景 PNG 绘图 | `TARGET_THROUGHPUT`, `format_antenna_tag`, `uniform_antenna_tag`, `target_throughput_report`, `summarize_point`, `atomic_open`, `check_unlinked_directory_tree`, `ensure_new_output_dir`, `write_csv`, `write_results` | [test_comparison_outputs.py](../pusch_baseline/tests/test_comparison_outputs.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |
| | [comparison_outputs.py](../pusch_baseline/comparison_outputs.py) (125) | 三码本对比结果（`summary.json`, `results.csv`, `throughput_differences.csv`）与带阵面标注的三曲线 PNG 绘制 | `write_comparison` | [test_comparison_outputs.py](../pusch_baseline/tests/test_comparison_outputs.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py) |
| | [seed_aggregation.py](../pusch_baseline/seed_aggregation.py) (321) | 校验测量窗口、提前停止条件、错块数、BLER 和吞吐量，多随机种子独立场景汇总（均值、标准差、Student-t 95% CI、合并 BLER、配对差值与均值曲线图） | `load_runs`, `aggregate_seed_runs`, `write_seed_aggregate`, `aggregate_directories` | [test_cli_and_aggregation.py](../pusch_baseline/tests/test_cli_and_aggregation.py), [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py), [test_throughput_statistics.py](../pusch_baseline/tests/test_throughput_statistics.py), [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) |

---

## 全部 13 套内置配置对照表

所有内置配置均位于 `pusch_baseline/configs/`，可用 `python -m pusch_baseline --config <path> --check` 零仿真快速校验：

| 配置文件 | 天线 / 阵面（相对 64R 增益） | PRB / SCS | 信道模型 | TDD 与 SRS | 估计器（DM-RS / SRS） | 授权 / 自适应 / OLLA | 默认扫频范围与样本 | 典型用途 |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| [awgn_siso.json](../pusch_baseline/configs/awgn_siso.json) | 1T1R | 24 / 30 kHz | AWGN | 无 | `ls` / — | 固定 Rank 1、非码本、MCS 5（表 1） | `-6..6 dB`（7 点），100 TB，bs 8 | `python -m pusch_baseline` 默认配置，环境冒烟与 SISO AWGN 基线 |
| [tdl_2x2.json](../pusch_baseline/configs/tdl_2x2.json) | 2T2R | 24 / 30 kHz | TDL-C（100 ns, 3.5 GHz, 30 km/h, `normalize=true`） | 无 | `ls` / — | 固定 Rank 2、码本 TPMI 0、MCS 6（DM-RS `additional_position=2`） | `-8..16 dB`（7 点），100 TB，bs 4 | 2×2 双流 MIMO 衰落基线 |
| [cdl_c_4t32r.json](../pusch_baseline/configs/cdl_c_4t32r.json) | 4T32R（BS 4×8 单极化 `"V"` / `−3 dB`） | 51 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h, `normalize=false`） | 无 | `ls` / — | 固定 Rank 1、码本 TPMI 12、MCS 14 | `-21..3 dB`（7 点），50 TB，bs 1 | 固定授权 4T32R CDL-C 参考 |
| [cdl_c_4t64r.json](../pusch_baseline/configs/cdl_c_4t64r.json) | 4T64R（UE 2×2 omni / BS 8×8 `"V"` 38.901 下倾 10° / `0 dB`） | 51 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h, `normalize=false`） | 无 | `ls` / — | 固定 Rank 1、码本 TPMI 12、MCS 14 | `-24..0 dB`（7 点），50 TB，bs 1 | 固定授权 4T64R CDL-C 参考 |
| [cdl_c_4t128r.json](../pusch_baseline/configs/cdl_c_4t128r.json) | 4T128R（BS 8×16 单极化 `"V"` / `+3 dB`） | 51 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h, `normalize=false`） | 无 | `ls` / — | 固定 Rank 1、码本 TPMI 12、MCS 14 | `-27..-3 dB`（7 点），50 TB，bs 1 | 固定授权 4T128R CDL-C 参考 |
| [cdl_c_4t256r.json](../pusch_baseline/configs/cdl_c_4t256r.json) | 4T256R（BS 16×16 单极化 `"V"` / `+6 dB`） | 51 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h, `normalize=false`） | 无 | `ls` / — | 固定 Rank 1、码本 TPMI 12、MCS 14 | `-30..-6 dB`（7 点），50 TB，bs 1 | 固定授权 4T256R CDL-C 参考 |
| [cdl_c_4t64r_adaptive.json](../pusch_baseline/configs/cdl_c_4t64r_adaptive.json) | 4T64R（`8×8` `"V"` / `0 dB`） | 51 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h） | 无 TDD；SRS 周期 4 时隙（`seq_id=1`） | `ls` / `real` | Rank 1/2 候选（5 对），门限 MCS `{5@7.5, 9@10.5, 14@17.0 dB}`，裕量 1 dB，无 OLLA | `-24..0 dB`（7 点），24 TB | 非 TDD 周期 SRS + 门限式 Rank/TPMI/MCS 自适应 |
| [cdl_c_4t64r_dsudd.json](../pusch_baseline/configs/cdl_c_4t64r_dsudd.json) | 4T64R（`8×8` `"V"` / `0 dB`） | 48 / 30 kHz（满足 `B_SRS=0`） | CDL-C（100 ns, 6.7 GHz, 3 km/h） | `DSUDD`；SRS 间隔 5 时隙（符号 10–13） | `ls` / `real` | Rank 1/2 候选（5 对），门限 MCS `{5, 9, 14}`，裕量 1 dB，无 OLLA | `-24..0 dB`（7 点），24 TB | TDD `DSUDD` 门限自适应与 CPU 计时基准 |
| [cdl_c_4t32r_codebooks.json](../pusch_baseline/configs/cdl_c_4t32r_codebooks.json) | 4T32R（`4×8` `"V"` / `−3 dB`） | 48 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h） | `DSUDD`；SRS 间隔 5 时隙（符号 10–13） | `lmmse` / `real` | Rank 1，27 档单调 MCS 阶梯；OLLA `mcs_index`（100 预热 + 100 评估） | `-17..3 dB`（6 点），100 TB，`seed=20261112` | 32R 主对比配置（码本 / ICE-RCE / 瀑布图） |
| [cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json) | 4T64R（`8×8` `"V"` / `0 dB`） | 48 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h） | `DSUDD`；SRS 间隔 5 时隙（符号 10–13） | `lmmse` / `real` | Rank 1（脚本自动展开全码本 / 三子集），27 档单调 MCS 阶梯；OLLA `mcs_index`（`ladder`, 目标 10%±5%, 100 预热 + 100 评估, 窗 20, 步长 1.0） | `-20..0 dB`（6 点），100 TB，`seed=20261112` | **`run_uplink.py`、`run_ice_rce.py`、`run_mcs_waterfall.py` 的默认主配置** |
| [cdl_c_4t128r_codebooks.json](../pusch_baseline/configs/cdl_c_4t128r_codebooks.json) | 4T128R（`8×16` `"V"` / `+3 dB`） | 48 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h） | `DSUDD`；SRS 间隔 5 时隙（符号 10–13） | `lmmse` / `real` | Rank 1，27 档单调 MCS 阶梯；OLLA `mcs_index`（100 预热 + 100 评估） | `-23..-3 dB`（6 点），100 TB，`seed=20261112` | 128R 主对比配置（码本 / ICE-RCE / 瀑布图） |
| [cdl_c_4t256r_codebooks.json](../pusch_baseline/configs/cdl_c_4t256r_codebooks.json) | 4T256R（`16×16` `"V"` / `+6 dB`） | 48 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h） | `DSUDD`；SRS 间隔 5 时隙（符号 10–13） | `lmmse` / `real` | Rank 1，27 档单调 MCS 阶梯；OLLA `mcs_index`（100 预热 + 100 评估） | `-26..-6 dB`（6 点），100 TB，`seed=20261112` | 256R 主对比配置（码本 / ICE-RCE / 瀑布图） |
| [cdl_c_4t64r_codebooks_long.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json) | 4T64R（`8×8` `"V"` / `0 dB`） | 48 / 30 kHz | CDL-C（100 ns, 6.7 GHz, 3 km/h） | `DSUDD`；SRS 间隔 5 时隙（符号 10–13） | `lmmse` / `real` | 同上 27 档单调阶梯；OLLA 目标 10%±4%，**500 预热 + 600 评估**，窗 120，开启 `max_mcs_spread=1.5` 三窗口稳定门限 | `-20..0 dB`（9 点），600 TB，`seed=20261112` | 高精度长扫频与 README 示例图 1 基线（配合 `--warmup-tb 240 --num-tb 300`） |

> 注：`cdl_c_4t{32,64,128,256}r_codebooks.json` 与 `cdl_c_4t64r_codebooks_long.json` 中的 `mcs_indices` 含 27 个档位（在表 1 的 0–28 中跳过与前档 TBS 完全相同的边界档 MCS 10 与 MCS 17），使 OLLA `ladder` 阶梯单调递进；双极化交叉阵面可通过 `--bs-panel 4x4xdual` / `4x8xdual` / `8x8xdual` / `8x16xdual` 直接切换。

---

## 全部 33 个测试文件索引

全量串行命令（在仓库根目录执行）：`python -B -m unittest discover -s pusch_baseline/tests -v`（33 个文件，共 **346 项测试**）；多进程并行命令（支持任意工作目录执行）：`python -B -m pusch_baseline.tests.run_parallel --workers 4`；单文件运行示例（在仓库根目录执行）：`python -B -m unittest pusch_baseline/tests/test_srs.py -v`。下表按 **5 大功能域**分类检索（磁盘目录保持 `pusch_baseline/tests/test_*.py` 扁平布局以对齐 CI 与相对配置路径）：

### 1. PHY 链路、编解码与接收检测（7 个文件，42 项测试）

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_adaptive_phy_graph.py](../pusch_baseline/tests/test_adaptive_phy_graph.py) | 5 | `link.py`, `low_rate_tb.py`, `adaptive_simulation.py` | `--compile-phy` PyTorch FX 图执行与即时执行逐槽数值一致 |
| [test_channel_replay.py](../pusch_baseline/tests/test_channel_replay.py) | 7 | `link.py`, `paired_inputs.py` | 固定授权扫频的信道重放、Philox 按物理 TB 索引配对净荷与噪声 |
| [test_compiled_tb_decoder.py](../pusch_baseline/tests/test_compiled_tb_decoder.py) | 1 | `link.py` | `TBDecoder` 跨时隙与跨空间授权缓存复用 |
| [test_dmrs_ls.py](../pusch_baseline/tests/test_dmrs_ls.py) | 2 | `link.py` | 导频精确抵消时的 LS 解扩、含噪估计及方差与原生实现的一致性 |
| [test_low_rate_tb.py](../pusch_baseline/tests/test_low_rate_tb.py) | 8 | `low_rate_tb.py`, `link.py` | 38.214 TBS 正向半整舍入、38.212 BG1/BG2 边界与低码率 RV0 码字（含 MATLAB `nrTBS`/`nrULSCH` 逐比特核对） |
| [test_multi_rank_detector.py](../pusch_baseline/tests/test_multi_rank_detector.py) | 11 | `multi_rank_detector.py`, `link.py`, `config.py`, `mcs_waterfall.py` | Rank 2–4 `MultiRankLmmseDetector` 与 Sionna `LinearDetector` 数值等价、极值/`torch.compile` 稳健性、32R–256R 阵面配置与端到端 PHY 冒烟 |
| [test_rank_one_detector.py](../pusch_baseline/tests/test_rank_one_detector.py) | 8 | `rank_one_detector.py`, `link.py` | 单流无偏检测器与 Sionna 完整线性接收机数值等价、共轭视图及零方差边界 |

### 2. 连续信道、多端口 SRS 与 DM-RS LMMSE（4 个文件，53 项测试）

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_continuous_channel.py](../pusch_baseline/tests/test_continuous_channel.py) | 21 | `continuous_channel.py`, `adaptive_simulation.py`, `link.py`, `srs.py`, `simulation.py` | CDL/TDL/自定义信道连续轨迹、38.211 常规 CP 符号时钟、双精度多普勒相位与 UE 偏航角采样 |
| [test_dmrs_lmmse.py](../pusch_baseline/tests/test_dmrs_lmmse.py) | 11 | `dmrs_lmmse.py`, `link.py` | Rank 1–4 稠密后验一致性、非笛卡尔双符号 CDM 分离、零导频防 NaN 与大带宽初始化性能 |
| [test_ice_rce.py](../pusch_baseline/tests/test_ice_rce.py) | 8 | `run_ice_rce.py`, `continuous_channel.py` | 四曲线 ICE/RCE 同 CIR 分组共享、跨 SNR 指纹校验、低 SNR 放大图与 CSV/JSON 写出 |
| [test_srs.py](../pusch_baseline/tests/test_srs.py) | 13 | `srs.py` | 1/2/4 端口循环移位 SRS 正交性、公共时延斜率补偿抗大时延扩展泄露与跨 SNR 观测复用 |

### 3. 链路自适应、在线 OLLA 与 TDD 调度总控（11 个文件，77 项测试）

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_adaptation.py](../pusch_baseline/tests/test_adaptation.py) | 17 | `adaptation.py` | 12 子载波 PRB Gram 宽带收缩去噪偏、MI 准则 TPMI/Rank/MCS 选择、极端幅值防溢出及高信噪比秩亏信道 |
| [test_adaptive_simulation.py](../pusch_baseline/tests/test_adaptive_simulation.py) | 6 | `adaptive_simulation.py`, `srs.py`, `config.py` | SRS 探测周期、授权切换与吞吐量时隙记账 |
| [test_codebook_comparison.py](../pusch_baseline/tests/test_codebook_comparison.py) | 2 | `simulation.py`, `adaptive_simulation.py`, `link.py` | 固定秩三码本同信道配对对比与预编码折叠等价性 |
| [test_mcs_index_adaptation.py](../pusch_baseline/tests/test_mcs_index_adaptation.py) | 2 | `adaptive_simulation.py`, `link.py` | 在线直控 MCS 索引调度闭环回归 |
| [test_mcs_stability.py](../pusch_baseline/tests/test_mcs_stability.py) | 6 | `mcs_stability.py` | 三窗口 MCS 漂移与合并 BLER 判定状态机 |
| [test_mcs_state.py](../pusch_baseline/tests/test_mcs_state.py) | 6 | `olla.py`, `config.py` | `McsIndexController` 连续状态、`ladder`/`index` 轴映射与配置校验 |
| [test_olla.py](../pusch_baseline/tests/test_olla.py) | 8 | `olla.py`, `config.py` | `OllaController` 目标 BLER 校准与窗口边界配置 |
| [test_online_olla.py](../pusch_baseline/tests/test_online_olla.py) | 3 | `olla.py`, `adaptive_simulation.py` | 逐 TTI 外环反馈与测量期记账 |
| [test_simulation.py](../pusch_baseline/tests/test_simulation.py) | 14 | `simulation.py`, `config.py`, `link.py`, `__main__.py` | 原生链路端到端回归、全部 13 套内置配置校验、纯 Python 有效码率和噪声范围检查与 PyTorch 线程控制 |
| [test_target_sweep.py](../pusch_baseline/tests/test_target_sweep.py) | 6 | `adaptive_simulation.py`, `olla.py`, `link.py` | 共享衰落下的预热/测量衔接、连续模式漂移门限与目标吞吐状态判定 |
| [test_tdd_simulation.py](../pusch_baseline/tests/test_tdd_simulation.py) | 7 | `adaptive_simulation.py`, `config.py` | 非法调度图样与周期、TDD `DSUDD` 物理时隙相位衔接与完整周期真实吞吐量记账 |

### 4. MCS 瀑布图、CLI 入口、统计置信区间与输出汇总（6 个文件，80 项测试）

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_cli_and_aggregation.py](../pusch_baseline/tests/test_cli_and_aggregation.py) | 13 | `seed_aggregation.py`, `mcs_waterfall_plot.py`, `__main__.py`, `aggregate_seeds.py`, `run_uplink.py`, `run_ice_rce.py`, `run_mcs_waterfall.py` | 4 个仿真 CLI 默认顶层 `results/` 输出目录契约、CLI 进程池前置校验、多种子合法性检查、错块早停与瀑布图边界绘制 |
| [test_comparison_outputs.py](../pusch_baseline/tests/test_comparison_outputs.py) | 7 | `comparison_outputs.py`, `outputs.py`, `__main__.py`, `run_uplink.py` | 三码本曲线顺序、目标 BLER 标注、配对差值 CSV/JSON 与终端报告格式 |
| [test_mcs_waterfall_channel.py](../pusch_baseline/tests/test_mcs_waterfall_channel.py) | 21 | `mcs_waterfall_channel.py`, `mcs_waterfall.py`, `link.py` | 共享信道库时隙指纹核对与重放、固定 SNR 去重校验、跨 MCS 噪声配对、批大小无关性、短符号切片与按需预编码权重缓存 |
| [test_multi_rx_cli.py](../pusch_baseline/tests/test_multi_rx_cli.py) | 8 | `simulation.py`, `__main__.py`, `run_uplink.py`, `run_ice_rce.py`, `run_mcs_waterfall.py`, `outputs.py`, `comparison_outputs.py`, `seed_aggregation.py` | 6 套新 32R/128R/256R 配置、全 4 入口 `--rx-ant`/`--bs-panel`/`--bank-dir` 覆盖与 SNR 自动平移、天线元数据与四类图表标题 |
| [test_throughput_statistics.py](../pusch_baseline/tests/test_throughput_statistics.py) | 17 | `throughput_statistics.py`, `seed_aggregation.py`, `run_uplink.py` | 相干时间自适应块长、循环块 Bootstrap 95% CI、配对信道指纹、TB 数和历史裁剪区间校验、多种子 Student-t 汇总 |
| [test_waterfall_resume.py](../pusch_baseline/tests/test_waterfall_resume.py) | 14 | `run_mcs_waterfall.py`, `mcs_waterfall.py` | 瀑布图修订版 10、检查点来源、完整性校验、检查点目录链接防护、固定与自适应网格的整行恢复 |

### 5. 无损加速等价性与全链路数值/工作流硬化回归（5 个文件，94 项测试）

| 测试文件 | 用例数 | 主要覆盖模块 / 脚本 | 验证重点 |
| :--- | :---: | :--- | :--- |
| [test_tier1_optimizations.py](../pusch_baseline/tests/test_tier1_optimizations.py) | 7 | `fast_ldpc.py`, `dmrs_lmmse.py`, `rank_one_detector.py`, `link.py`, `simulation.py`, `paired_inputs.py`, `mcs_waterfall.py` | 边空间 LDPC 精确等价、1D PAM 解映射与极端幅值防溢出、组件共享、核心自适应线程预算与共享 `noise.npy` 回退 |
| [test_tier2_optimizations.py](../pusch_baseline/tests/test_tier2_optimizations.py) | 6 | `link.py`, `mcs_waterfall.py`, `adaptive_simulation.py`, `continuous_channel.py`, `adaptation.py`, `srs.py`, `mcs_waterfall_channel.py`, `run_uplink.py`, `run_ice_rce.py`, `run_mcs_waterfall.py` | 28-bit Gold PRNG 与扰码预填充、发射网格缓存、多种子扁平进程池、CDL/TDL 缓存与空间相关性、Rank-1/2 闭式评分、SRS 加速路径与内存直接哈希 |
| [test_audit_phy_fixes.py](../pusch_baseline/tests/test_audit_phy_fixes.py) | 31 | `multi_rank_detector.py`, `dmrs_lmmse.py`, `rank_one_detector.py`, `fast_ldpc.py`, `link.py`, `low_rate_tb.py`, `paired_inputs.py` | `dc_null` 物理子载波频域协方差、极端幅值与弱无噪/空批 DM-RS LMMSE/LS、单/多流检测器（complex128 Gram、退化特征谱 Jacobi 正交性、混零/无穷大方差 Schur 补、7D 广播对齐与逐样本隔离）、LDPC/低码率 `±inf`/`NaN` 防护、编译图与空批/广播信道/`no` 维度校验及噪声映射原子写入 |
| [test_audit_channel_fixes.py](../pusch_baseline/tests/test_audit_channel_fixes.py) | 27 | `adaptation.py`, `continuous_channel.py`, `adaptive_simulation.py`, `srs.py`, `link.py`, `olla.py`, `mcs_stability.py`, `mcs_waterfall_channel.py` | 信道域 SVD 上游抵消抑制与秩亏零空间 tie-break、四阶 Gram 与单/双精度极端幅值防溢出/下溢、CUDA `SoundingChannel` 归一化、CDL `rays.xpr` 与自定义 CIR 原地变更同步、信道库物理指纹校验、码本候选校验与 OLLA/稳定性边界防护 |
| [test_audit_workflow_fixes.py](../pusch_baseline/tests/test_audit_workflow_fixes.py) | 23 | `mcs_waterfall.py`, `mcs_waterfall_channel.py`, `mcs_waterfall_plot.py`, `run_mcs_waterfall.py`, `throughput_statistics.py`, `seed_aggregation.py`, `outputs.py`, `comparison_outputs.py`, `config.py`, `simulation.py`, `run_uplink.py`, `run_ice_rce.py`, `run_parallel.py` | 瀑布图配置/精度/噪声范围/严格 JSON（含重复键）/布尔混淆/损坏信道库与目录树（含 `..` 与祖先链接）防护、新输出目录断链与语法前置校验、`thp_scheduled_mbps` 对比输出、Bootstrap/多种子/汇总溢出防护、CSV 文本转义与原子写盘、配置极值与多种子异常取消 |

---

## 文档、CI、打包与本地结果目录规范

### 仓库内已跟踪的文档与工程文件

| 文件 | 用途 |
| :--- | :--- |
| [README.md](../README.md) / [README_EN.md](../README_EN.md) | 项目中英文主页（仿真示例、安装指南、快速上手与口径说明） |
| [sionna2-validation.md](sionna2-validation.md) | Sionna 2.2 / PyTorch 迁移验证报告、上行多普勒消融实验与 CPU 计时 |
| [figures/thp_vs_snr_ice_rce_continuous.png](figures/thp_vs_snr_ice_rce_continuous.png) | README 示例图 1：连续信道 ICE vs RCE 四曲线吞吐量图 |
| [figures/bler_waterfall_mcs_table1_continuous.png](figures/bler_waterfall_mcs_table1_continuous.png) | README 示例图 2：连续信道 MCS 表 1 全 29 档 BLER 瀑布图 |
| [pyproject.toml](../pyproject.toml) | Python 包元数据、`pusch-baseline` 入口脚本与 setuptools 打包范围（显式排除 `tests` 与 `results`） |
| [requirements.txt](../requirements.txt) | 锁定版本的运行时依赖（Sionna 2.2 + PyTorch 2.15 + NumPy/SciPy/Matplotlib） |
| [.github/workflows/ci.yml](../.github/workflows/ci.yml) | GitHub Actions 自动回归测试（Ubuntu Py3.14 + Windows Py3.14/3.15） |
| [.gitignore](../.gitignore) / [.gitattributes](../.gitattributes) | 忽略本地产物（`results/`、`pusch_baseline/results/`、`*.npy` 等）与强制 LF 换行符 |
| [CITATION.cff](../CITATION.cff) / [LICENSE](../LICENSE) | GitHub 引用元数据与 MIT 开源许可证 |

### 本地仿真结果目录规范（`.gitignore` 忽略，不入 Git）

本地运行的全部历史与现行实验产物统一存放在仓库顶层 `results/`（已从源码包 `pusch_baseline/` 中解耦迁出），采用零数据丢失的 4 类归档结构，并配有本地检索总表 `results/INDEX.md`：

- `results/INDEX.md`：本地 36 个历史/现行实验目录的完整检索清单、历史路径迁移对照表与 README 示例图 SHA-256 溯源表。
- `results/showcase_sionna2/`：当前 Sionna 2.2 / PyTorch 的 README 两张示例图源数据（`showcase_ice_rce_sionna2`、`showcase_waterfall_sionna2`）。
- `results/validation_sionna2/`：Sionna 2.2 迁移逐块核对、5 种子对照与 CPU 计时数据包（`migration_sionna2_20261202`）。
- `results/archive_tf_baseline/`：历史 TensorFlow / Sionna 1.2.2 完整扫频、瀑布图与消融归档（22 个目录）。
- `results/archive_pilots_smoke/`：早期冒烟、三信道验收与小规模试点归档（11 个目录）。
- **新运行落点**：执行 `python -m pusch_baseline`、`run_uplink.py`、`run_ice_rce.py` 或 `run_mcs_waterfall.py` 时，均默认在 `results/` 顶层生成带 UTC 时间戳的新目录（如 `results/uplink_<UTC>/`），与上述 4 个归档目录互不干扰。

### 目录整理约束与历史路径映射说明

- **旧路径速查**：
  - 阶段一包内分类路径 `pusch_baseline/results/<分类目录>/<实验名>/` 现直接对应顶层 `results/<分类目录>/<实验名>/`；
  - 更早期未分类的旧平铺路径 `pusch_baseline/results/<实验名>/` 已归入顶层 4 大分类目录 `results/{showcase_sionna2,validation_sionna2,archive_tf_baseline,archive_pilots_smoke}/<实验名>/`（全部 36 组历史实验的完整逐项对照表见 `results/INDEX.md` §4.1，可直接按旧路径或实验名全文检索）。
- **源码与测试保持稳定扁平路径的原因**：
  - 根部 `run_uplink.py` / `run_ice_rce.py` / `run_mcs_waterfall.py` / `aggregate_seeds.py` 直接由 README CLI 命令及单元测试顶层导入；
  - `pusch_baseline/*.py`（24 个模块）对外提供稳定的 `pusch_baseline.<module>` 扁平导入契约；
  - `pusch_baseline/tests/test_*.py`（33 个测试文件）与 [run_parallel.py](../pusch_baseline/tests/run_parallel.py) 绑定了 GitHub Actions CI 发现路径及 `Path(__file__).resolve().parents[1] / "configs"` 相对配置定位。因此通过本索引的 **7 层模块地图** 与 **5 大功能域测试表** 实现逻辑分层导航，避免拆分子包破坏外部导入与单测契约。
