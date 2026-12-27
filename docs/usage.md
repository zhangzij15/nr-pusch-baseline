# 使用与配置指南（Usage, CLI & Configuration Guide）

[简体中文 README](../README.md) · [English README](../README_EN.md) · **使用与配置指南** · [架构与实现细节](architecture.md) · [仓库路径总索引](INDEX.md) · [Sionna 2.2 迁移报告](sionna2-validation.md)

*English summary: Detailed installation steps (Python 3.14 / 3.15.2, CPU/CUDA, threading environment variables), all 5 CLI entrypoints with showcase reproduction and 32R–256R / multi-seed / waterfall examples, full 18-option CLI reference, strict JSON rules, all 13 built-in configs, JSON schema, and FAQ.*

**快速跳转**：[环境与安装细节](#环境与安装细节) · [全部 CLI 入口与进阶示例](#全部-cli-入口与进阶示例) · [CLI 参数与严格 JSON 规则](#cli-参数与严格-json-规则) · [内置配置文件与 Schema](#内置配置文件13-套与-json-schema) · [常见问题](#常见问题faq)

---

## 环境与安装细节

需要 **Python 3.14 或 3.15**（`>=3.14,<3.16`），以 **Sionna 2.2 + PyTorch 2.15** 纯 Python 运行，无需 MATLAB 或 GPU。

### 1. 推荐：Python 3.14 + 免射线追踪版 `sionna-no-rt 2.2.0`

```bash
git clone https://github.com/zhangzij15/nr-pusch-baseline.git
cd nr-pusch-baseline
conda create -n pusch_sionna2 -c conda-forge python=3.14.10 pip -y
conda activate pusch_sionna2
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`pip install -e . --no-deps` 注册命令行入口 `pusch-baseline`（等价于 `python -m pusch_baseline`），且不会覆盖 `requirements.txt` 中锁定的版本。

### 2. 备选：Python 3.15.2 + 完整版 Sionna 2.2.1（含 Windows OpenBLAS 说明）

在仓库根目录执行以下命令。Windows 的 `h5py` 由 conda-forge 提供，同时强制从 PyPI 安装带自带 OpenBLAS 的 NumPy wheel，避免 Conda 的 BLAS DLL 与 PyTorch 发生 OpenMP 冲突或 LDPC 初始化异常退出：

```bash
conda create -n pusch_sionna2_py315 -c conda-forge python=3.15.2 h5py=3.16.0 "libblas=*=*openblas" pip -y
conda activate pusch_sionna2_py315
python -m pip install --force-reinstall --no-deps --only-binary=:all: numpy==2.5.5
python -m pip install -e .
```

### 3. 设备与线程环境变量

运行摘要 `summary.json` 会自动记录后端、设备、Python 与库版本。所有 `run_*.py` 入口会按 `--workers` 自动预算每进程 PyTorch 线程数，并在多进程（`workers > 1`）时默认将 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` 设为 `1`，避免 CPU 核心过载争抢：

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `PUSCH_DEVICE` | `cpu` | 运行设备；已安装 CUDA 版 PyTorch 时可设为 `cuda`（自动规范化为当前 GPU，如 `cuda:0`）或指定 `cuda:N`；无可用 GPU 时显式报错。本次迁移回归与计时均在 CPU 完成 |
| `PUSCH_INTRA_THREADS` | 按物理核与 `--workers` 自动预算 | 每进程 PyTorch 算子内线程数（单进程上限 16，多进程按物理核均分且上限 8）；未设时兼容继承 `TF_NUM_INTRAOP_THREADS`，`--intra-threads` 优先级最高 |
| `PUSCH_INTER_THREADS` | 单进程 `2`，多进程 `1` | 每进程 PyTorch 算子间线程数；未设时兼容继承 `TF_NUM_INTEROP_THREADS`，`--inter-threads` 优先级最高。PyTorch 在首个并行算子后会冻结该池，请在启动进程前设置 |

### 4. 5 秒环境冒烟验证

```bash
python -m pusch_baseline --snr=-25,25 --num-tb 4 --batch-size 2
```

预期终端输出（确认 BLER 从 `1` 收敛至 `0` 且输出目录生成 4 份产物）：

```text
SNR    -25 dB | BLER 1 (4/4) | THP 0.000 Mbps
SNR     25 dB | BLER 0 (0/4) | THP 5.072 Mbps
Saved .../results/pusch_<UTC>
# 产物：BLER_vs_SNR.png, THP_vs_SNR.png, results.csv, summary.json
```

---

## 全部 CLI 入口与进阶示例

以下命令均在**仓库根目录**执行，统一写成单行，Linux / macOS / Windows PowerShell / CMD 均可直接复制。每次运行默认在顶层 `results/` 下创建带 UTC 时间戳的独立目录（`results/pusch_<UTC>/`、`results/uplink_<UTC>/`、`results/ice_rce_<UTC>/`、`results/mcs_waterfall_<UTC>/`），不会覆盖历史结果；`python -m pusch_baseline` 按当前工作目录 `./results` 解析，其余脚本按仓库根目录解析。

> [!NOTE]
> 当 `--snr` 或 `--snr-db` 的首个数值为负数时，务必使用等号连接（例如 `--snr=-16,-8,0`），防止参数解析器将负号误判为新选项。

### 5 个 CLI 入口总览

| CLI 入口 | 默认配置 | 主要产物 | 参考耗时（多核 CPU） |
| :--- | :--- | :--- | :---: |
| `python -m pusch_baseline` *(或 `pusch-baseline`)* | `awgn_siso.json` | `BLER_vs_SNR.png`, `THP_vs_SNR.png`, `results.csv`, `summary.json` | ~5 秒 |
| `python run_uplink.py` | `cdl_c_4t64r_codebooks.json` | 三码本对比图 + `throughput_differences.csv` + `results.csv` + `summary.json`（`--seeds` 含 `seed_<id>/` 与 `aggregate/`） | 1–10 分钟 |
| `python run_ice_rce.py` | `cdl_c_4t64r_codebooks.json` | 含低 SNR 放大图的 4 曲线对比图 + `paired_differences.csv` + `results.csv` + `summary.json`（支持 `--seeds`） | 2–10 分钟 |
| `python run_mcs_waterfall.py` | `cdl_c_4t64r_codebooks.json` | 29 曲线瀑布图 `BLER_vs_SNR_MCS_table1.{png,pdf}` + `mcs_checkpoints/` + `channel_bank.json` + `results.csv` + `summary.json` | 30 分钟–3 小时 |
| `python aggregate_seeds.py <dirs...> --output-dir <dir>` | 读取已有目录 `summary.json` | `THP_vs_SNR_seed_mean.png` + `paired_differences.csv` + `results.csv` + `summary.json`（Student-t 95% CI） | <1 秒 |

### 1. 复现 README 两张连续信道示例图

#### 示例图 1：ICE vs RCE 四曲线吞吐量对比（`4T64R CDL-C · 48 PRB · DSUDD · 6.7 GHz · 3 km/h · continuous CIR · seed=20261112`）

```bash
python run_ice_rce.py --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --warmup-tb 240 --num-tb 300 --channel-evolution continuous --workers 10
```

省略 `--snr` 时自动扫描内置 10 点（64R 为 `−26` 至 `0 dB`）；按本机物理 CPU 核数调整 `--workers`（不超过 SNR 点数）不影响最终数值。四种组合按 SNR 分组在同一进程内共享 CIR 与无噪发射信号，各自维护独立接收机与 OLLA 状态（240 预热 + 300 评估块，计入 300 个 `DSUDD` 周期共 1,500 时隙，95% 循环块 Bootstrap 块长 10 个 SRS 周期 = 25 ms）：

| 参考 SNR | SRS ICE + DMRS ICE | SRS RCE + DMRS ICE | SRS ICE + DMRS RCE | SRS RCE + DMRS RCE |
| :---: | :---: | :---: | :---: | :---: |
| **−26 dB** | 2.422 Mbps *(10.7%)* | 2.222 Mbps *(11.3%)* | 2.105 Mbps *(10.7%)* | 1.913 Mbps *(11.0%)* |
| **−20 dB** | 5.267 Mbps *(10.7%)* | 5.185 Mbps *(10.7%)* | 5.045 Mbps *(11.0%)* | 4.956 Mbps *(11.0%)* |
| **−12 dB** | 10.566 Mbps *(11.0%)* | 10.603 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* | 10.506 Mbps *(10.7%)* |
| **−4 / 0 dB** | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* | 15.158 Mbps *(0.0%)* |

*斜体百分比为实测评估 BLER（外环目标 10%）；吞吐量为含全部 TDD 时隙的真实吞吐量 `thp_wall_clock_mbps`（MCS 28 理论上限 `37,896 bit / 2.5 ms = 15.158 Mbps`）。*

#### 示例图 2：MCS 表 1 全 29 档 BLER 瀑布图（`512 TBs · --snr-step 0.25 · 446 实测点 · continuous CIR`）

```bash
python run_mcs_waterfall.py --num-tb 512 --snr-step 0.25 --channel-evolution continuous --workers 16
```

16 核 CPU 全程约 2.5–3 小时，支持逐点原子断点续跑。29 条曲线自 −28.1 dB 平滑排布至 −5.9 dB（跨度约 22.2 dB），代表档位 10% BLER 参考点如下：

| 代表档位 | 调制方式 | 传输块大小 (bits) | 10% BLER 对应参考 SNR |
| :---: | :---: | :---: | :---: |
| **MCS 0 / 5 / 9** | QPSK | 1,672 / 5,120 / 9,224 | −28.09 / −24.66 / −21.29 dB |
| **MCS 10 / 16** | 16-QAM | 9,224 / 17,928 | −21.06 / −16.18 dB |
| **MCS 17 / 24 / 28** | 64-QAM | 17,928 / 31,240 / 37,896 | −15.60 / −9.54 / −5.92 dB |

### 2. 单场景仿真与配置预检

```bash
# 仅校验 JSON 配置、阵面覆盖与噪声方差数值范围，不执行仿真
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --rx-ant 128 --check
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r.json --bs-panel 8x16xdual --check

# TDL 2T2R 双流（仅画吞吐）/ TDD DSUDD 门限自适应 / 长 OLLA 配置短试跑（自动收缩三窗口）
python -m pusch_baseline --config pusch_baseline/configs/tdl_2x2.json --metric thp
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r_dsudd.json --snr=0 --num-tb 5
python -m pusch_baseline --config pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json --snr=-12 --warmup-tb 30 --num-tb 30
```

### 3. 三码本对比、32R–256R 阵面切换与多种子汇总

`run_uplink.py` 在同槽配对信道上对比 **全相干（TPMI 0–27）**、**部分 + 非相干（TPMI 0–11）** 与 **仅非相干（TPMI 0–3）**。使用预设配置（`32r / 64r / 128r / 256r`）或 `--rx-ant` / `--bs-panel` 切换阵面时，省略 `--snr` 会按阵列增益自动平移默认参考 SNR（显式 `--snr` 始终原样生效）：

```bash
# 快速试跑 & 默认配置多进程并行
python run_uplink.py --snr=-16,-8,0 --warmup-tb 30 --num-tb 20
python run_uplink.py --workers 4 --seed 20261112

# 跨周期连续信道：单种子 vs 多随机种子自动汇总（生成 seed_<id>/ 与 aggregate/）
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seed 20261112 --workers 3
python run_uplink.py --snr=-16,-8,0 --warmup-tb 100 --num-tb 200 --channel-evolution continuous --seeds 101,102,103 --workers 3

# 切换 32R / 64R / 128R / 256R 预设与单/双极化 UPA 阵面
python run_uplink.py --config pusch_baseline/configs/cdl_c_4t32r_codebooks.json --warmup-tb 30 --num-tb 20
python run_uplink.py --config pusch_baseline/configs/cdl_c_4t128r_codebooks.json --warmup-tb 30 --num-tb 20
python run_uplink.py --rx-ant 256 --warmup-tb 30 --num-tb 20
python run_uplink.py --bs-panel 8x16xdual --snr=-26,-18,-10 --warmup-tb 30 --num-tb 20

# 进阶：随机 UE 朝向 + Rel-15 单端口功率上限（per_port）+ FX 图执行（--compile-phy）
python run_uplink.py --snr=-16,-8,0 --warmup-tb 200 --num-tb 240 --ue-yaw-offsets=0,30,60,90,120,150,180,210,240,270,300,330 --tx-power-mode per_port --workers 3
python run_uplink.py --snr=-16,-8,0 --warmup-tb 60 --num-tb 60 --compile-phy --workers 3

# 离线汇总仅 seed 不同的历史目录（兼容 run_uplink / run_ice_rce / python -m pusch_baseline）
python aggregate_seeds.py dir_seed1 dir_seed2 dir_seed3 --output-dir results/multi_seed_agg
```

### 4. ICE vs RCE 四曲线对比进阶示例

省略 `--snr` 时，内置 10 点参考网格按基站接收天线数自动平移：**32R** `−23..+3 dB`、**64R** `−26, −24, −22, −20, −16, −12, −8, −6, −4, 0 dB`、**128R** `−29..−3 dB`、**256R** `−32..−6 dB`：

```bash
# 快速 4 点连续信道对比（约 2 分钟）
python run_ice_rce.py --snr=-26,-20,-12,-4 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4

# 切换 128R 阵面（自动平移 10 点网格）或双极化 64R（4x8xdual）并跑多种子汇总
python run_ice_rce.py --rx-ant 128 --warmup-tb 60 --num-tb 60 --channel-evolution continuous --workers 4
python run_ice_rce.py --bs-panel 4x8xdual --snr=-26,-20,-12,-4 --warmup-tb 60 --num-tb 60 --seeds 101,102,103 --workers 4
```

### 5. MCS 瀑布图、临时信道库目录（`--bank-dir`）与定向排查

省略 `--snr-db` 与 `--snr-from` 时，默认扫频网格按接收天线数自动平移：**32R** `−33..15 dB`、**64R** `−36..12 dB`、**128R** `−39..9 dB`、**256R** `−42..6 dB`。

> [!WARNING]
> **128R / 256R 临时信道库磁盘空间提示**：在 48 PRB、512 TB 规格下，共享物理信道与噪声 memmap 在 **128R 约需 ~21.1 GB**、在 **256R 约需 ~42.3 GB（39.4 GiB）**。当预计占用超过 4 GiB 时脚本会主动提示；建议通过 `--bank-dir` 将临时信道库指向空间充裕的非系统盘分区。

```bash
# 快速 29 档瀑布图（1 dB 步长）
python run_mcs_waterfall.py --num-tb 128 --channel-evolution continuous --workers 8

# 256R 瀑布图并将临时信道库放到大容量分区（避免塞满系统盘 %TEMP%）
python run_mcs_waterfall.py --config pusch_baseline/configs/cdl_c_4t256r_codebooks.json --num-tb 128 --bank-dir D:/scratch --workers 8

# 定向测试 MCS 边界档位与不同估计器（ls / lmmse / perfect）
python run_mcs_waterfall.py --mcs 9,10 --estimator lmmse --snr-db=-25,-23,-21,-19,-17,-15 --num-tb 128 --workers 2 --output-dir results/dmrs_lmmse_check
```

### 6. 跨入口对齐与无损加速提示

- **跨入口比较务必对齐 TPMI 候选集**：省略 `adaptation.rank_tpmi_candidates` 时，`simulate()` 与 `run_uplink.py --single` 仅使用配置中指定的单个 Rank 与 TPMI；`run_ice_rce.py` 与 `run_mcs_waterfall.py` 会展开所选 Rank 的全部候选（4 端口 Rank 1 共 28 个）；`run_uplink.py` 默认分别评估三组码本。
- **默认无损加速与 `--compile-phy`**：`run_uplink.py` 与 `run_ice_rce.py` 按 SNR 分组在进程内共享 CIR、预处理 SRS 观测与同授权无噪发射信号；Rank 1/2/4 码本自适应将预编码矩阵折叠进等效信道，所有 TPMI 共享同一 `PuschLink`；`run_mcs_waterfall.py` 按需计算实际测量 SNR 的预编码权重并跨进程缓存。传入 `--compile-phy`（Python 接口 `simulate(cfg, compile_phy=True)`）可通过 `torch.compile` eager 后端捕获完整 FX 图（与即时执行逐槽数值一致；CPU 短作业建议保持默认即时执行以省去建图开销）。

---

## CLI 参数与严格 JSON 规则

### 完整命令行参数表（18 项常用选项）

| 参数 | 适用脚本 | 作用 |
| :--- | :--- | :--- |
| `--config PATH` | 全部仿真脚本 | 指定 JSON 场景配置文件 |
| `--rx-ant INT` | 全部仿真脚本 *(与 `--bs-panel` 互斥)* | 覆盖基站接收天线数：CDL 支持标准 `32/64/128/256`（映射为标准单/双极化阵面，省略 `--snr`/`--snr-db` 时按 `-round(10 log10(N_rx / N_ref))` 自动平移默认 SNR，显式 `--snr` 始终原样生效）；AWGN/TDL 接受 `1–65536` 正整数 |
| `--bs-panel SPEC` | 全部仿真脚本 *(与 `--rx-ant` 互斥)* | 覆盖 CDL 基站阵面尺寸与极化，格式 `ROWSxCOLS[xPOL]`（如 `4x8`、`8x16`、`16x16`、`4x4xdual`、`4x8xdual`、`8x8xdual`、`8x16xdual` / `xcross`） |
| `--output-dir PATH` | 全部脚本 *(含 `aggregate_seeds`)* | 指定结果保存目录（除瀑布图续跑外须为新目录） |
| `--bank-dir PATH` | `run_mcs_waterfall` | 指定临时共享信道/噪声 memmap 所在父目录（默认系统临时目录；128R/256R 大 TB 瀑布图建议指向空间充裕磁盘） |
| `--snr` / `--snr-db` | 全部仿真脚本 | 覆盖信噪比列表，负数开头需用等号（如 `--snr=-20,-12,-4`） |
| `--num-tb` / `--warmup-tb` | 全部仿真脚本 *(`--warmup-tb` 限含 OLLA 脚本)* | 覆盖评估 / 预热传输块数量；开启 OLLA 稳定性门限时自动收缩统计窗口 |
| `--channel-evolution` | 三个 `run_*.py` | 选择 `per_period`（每周期独立刷新）或 `continuous`（跨周期连续轨迹） |
| `--tx-power-mode` | `run_uplink` / `run_ice_rce` | 选择 `full_power`（Rel-16 满功率）或 `per_port`（Rel-15 单端口功率上限） |
| `--ue-yaw-offsets` | `run_uplink` / `run_ice_rce` | CDL 终端随机方位角偏移列表（逗号分隔，单位：度） |
| `--snr-step` / `--snr-from` | `run_mcs_waterfall` | 陡降区自动二分加密步长（`1/0.5/0.25/0.125` dB）或复用已有 `summary.json` 网格 |
| `--single` | `run_uplink` | 仅按配置文件自身候选跑单条曲线（不做三码本对比） |
| `--check` | `python -m pusch_baseline` | 仅校验配置与命令行覆盖值（含所选精度下的噪声方差数值范围与有效码率检查），不运行仿真 |
| `--seed INT` | 全部仿真脚本 | 覆盖单个随机种子 |
| `--seeds LIST` | `run_uplink` / `run_ice_rce` | 逗号分隔的多个随机种子 *(与 `--seed` 互斥)*；逐种子写入 `seed_<id>/` 并在 `aggregate/` 输出跨场景均值与 Student-t 95% 置信区间 |
| `--workers INT` | 三个 `run_*.py` | 并行进程数上限（上行码本与 ICE/RCE 按 SNR 分组，瀑布图按 MCS 行分组） |
| `--intra-threads INT` / `--inter-threads INT` | 三个 `run_*.py` | 显式设置每进程 PyTorch 算子内 / 算子间线程数（优先级高于环境变量） |
| `--compile-phy` | `run_uplink` / `run_ice_rce` / `python -m pusch_baseline` | 自适应场景可选：将 PUSCH 发射、信道作用、接收与判错编译为 PyTorch FX 图执行（数值与默认模式一致） |

### 严格 JSON 与配置校验规则

- **嵌套与字面量安全**：配置、结果摘要和瀑布图检查点 JSON 最多允许 **128 层**对象或数组嵌套；严格解析器（`loads_strict_json`）拒绝重复键、`NaN` / `Infinity` 以及超出双精度有限范围的数值，有限范围内的整数保持原有精确值。
- **Schema 强约束**：所有配置节均按数据类严格校验，**未知字段直接报错**，省略字段取默认值；布尔值与整数严格区分（例如 `true` 不会被当作 `1`）。
- **物理与数值前置校验**：自动检查 `n_size_grid`（开启 SRS 时须属于 TS 38.211 `Table 6.4.1.4.3-1` 的 `B_SRS=0` 合法 PRB 列表）、DM-RS 位置与零数据 RE 非法组合、有效 LDPC 码率上限（`<= 0.95`），以及所选 `precision`（`single` / `double`）下的噪声方差数值范围（`--check` 可零仿真执行全部预检）。

---

## 内置配置文件（13 套）与 JSON Schema

`pusch_baseline/configs/` 内置 **13 套**经过校验的 JSON 场景配置。全部内置 CDL 配置统一采用 TR 38.901 阵元方向图（`38.901`）、`0.5λ` 水平间距、`1.5λ` 垂直间距、10° 机械下倾与单极化 `"V"`；双极化 `±45°` 交叉阵面（如 `4x4xdual`、`4x8xdual`、`8x8xdual`、`8x16xdual`）可通过 `--bs-panel` 或 JSON `channel.bs_panel` 实时切换，无需另建文件。

### 全部 13 套内置配置文件一览

| 配置文件 | 基站阵面（`bs_panel`） / 相对 64R 增益 | 默认 SNR 范围与适用场景 |
| :--- | :---: | :--- |
| [awgn_siso.json](../pusch_baseline/configs/awgn_siso.json) | 1T1R | `−6..6 dB`（7 点，100 TB，bs 8）；AWGN、24 PRB、固定 MCS 5 *(默认冒烟配置)* |
| [tdl_2x2.json](../pusch_baseline/configs/tdl_2x2.json) | 2T2R | `−8..16 dB`（7 点，100 TB，bs 4）；TDL-C（100 ns, 3.5 GHz, 30 km/h）、Rank 2 码本预编码 |
| [cdl_c_4t32r.json](../pusch_baseline/configs/cdl_c_4t32r.json) | 4T32R（`4×8` 单极化 `"V"` / `−3 dB`） | `−21..3 dB`（7 点，50 TB）；CDL-C、51 PRB、6.7 GHz、固定 Rank 1 / TPMI 12 / MCS 14 |
| [cdl_c_4t64r.json](../pusch_baseline/configs/cdl_c_4t64r.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−24..0 dB`（7 点，50 TB）；CDL-C、51 PRB、6.7 GHz、固定 Rank 1 / TPMI 12 / MCS 14 |
| [cdl_c_4t128r.json](../pusch_baseline/configs/cdl_c_4t128r.json) | 4T128R（`8×16` 单极化 `"V"` / `+3 dB`） | `−27..−3 dB`（7 点，50 TB）；CDL-C、51 PRB、6.7 GHz、固定 Rank 1 / TPMI 12 / MCS 14 |
| [cdl_c_4t256r.json](../pusch_baseline/configs/cdl_c_4t256r.json) | 4T256R（`16×16` 单极化 `"V"` / `+6 dB`） | `−30..−6 dB`（7 点，50 TB）；CDL-C、51 PRB、6.7 GHz、固定 Rank 1 / TPMI 12 / MCS 14 |
| [cdl_c_4t64r_adaptive.json](../pusch_baseline/configs/cdl_c_4t64r_adaptive.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−24..0 dB`（7 点，24 TB）；非 TDD 周期 SRS（4 时隙）+ 门限式 Rank 1/2 / TPMI / MCS 自适应 |
| [cdl_c_4t64r_dsudd.json](../pusch_baseline/configs/cdl_c_4t64r_dsudd.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−24..0 dB`（7 点，24 TB）；48 PRB、`DSUDD` TDD 图样 + 门限自适应与 CPU 计时基准 |
| [cdl_c_4t32r_codebooks.json](../pusch_baseline/configs/cdl_c_4t32r_codebooks.json) | 4T32R（`4×8` 单极化 `"V"` / `−3 dB`） | `−17..3 dB`（6 点，100+100 TB）；**32R 主对比配置**：48 PRB、`DSUDD`、DM-RS LMMSE、在线 OLLA |
| [cdl_c_4t64r_codebooks.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−20..0 dB`（6 点，100+100 TB）；**默认 64R 主对比配置**（`run_uplink` / `run_ice_rce` / `run_mcs_waterfall` 默认） |
| [cdl_c_4t128r_codebooks.json](../pusch_baseline/configs/cdl_c_4t128r_codebooks.json) | 4T128R（`8×16` 单极化 `"V"` / `+3 dB`） | `−23..−3 dB`（6 点，100+100 TB）；**128R 主对比配置**：48 PRB、`DSUDD`、DM-RS LMMSE、在线 OLLA |
| [cdl_c_4t256r_codebooks.json](../pusch_baseline/configs/cdl_c_4t256r_codebooks.json) | 4T256R（`16×16` 单极化 `"V"` / `+6 dB`） | `−26..−6 dB`（6 点，100+100 TB）；**256R 主对比配置**：48 PRB、`DSUDD`、DM-RS LMMSE、在线 OLLA |
| [cdl_c_4t64r_codebooks_long.json](../pusch_baseline/configs/cdl_c_4t64r_codebooks_long.json) | 4T64R（`8×8` 单极化 `"V"` / `0 dB`） | `−20..0 dB`（9 点，500+600 TB）；**高精度长扫频配置**：三窗口 MCS 稳定检查（`max_mcs_spread=1.5`）与信道指纹 |

*注：5 套 `*_codebooks*.json` 主对比配置均使用 27 档单调 `mcs_indices` 阶梯（表 1 跳过与前档 TBS 相同的边界档 MCS 10 与 MCS 17）及 `seed=20261112`。*

### JSON Schema 核心字段参考

完整字段定义、默认值与校验逻辑见 [pusch_baseline/config.py](../pusch_baseline/config.py)：

| 配置节 | 关键字段与说明 |
| :--- | :--- |
| 顶层字段 | `precision`（`single` / `double`，与各配置节 `carrier`、`pusch`、`channel`、`sweep`、`adaptation` 同级） |
| `carrier` | `subcarrier_spacing_khz`（`15`/`30`/`60`/`120`）、`n_size_grid`（连续分配 PRB 数，`1–275`）、`cell_id`、`slot_number` |
| `pusch` | `num_antenna_ports`（`1`/`2`/`4`）、`rank`（`1–4`）、`precoding`（`codebook`/`non-codebook`）、`tpmi`、`mcs_table`（`1`/`2`/`3`）、`mcs_index`、`mapping_type`（`A`/`B`）、`symbol_allocation`（`[start, length]`）、`dmrs`（`config_type`、`length`、`additional_position`、`type_a_position`、`num_cdm_groups_without_data`） |
| `channel` | `kind`（`awgn`/`tdl`/`cdl`/`custom`）、`profile`（`A–E`）、`delay_spread_ns`、`carrier_frequency_ghz`、`ue_speed_kmh`、`num_rx_ant`、`estimator`（`lmmse`/`ls`/`perfect`）、`normalize`、`ue_panel`、`bs_panel`（`rows`、`cols`、`polarization`、`polarization_type`、`pattern`、`horizontal_spacing_lambda`、`vertical_spacing_lambda`、`orientation_deg`）、`ue_yaw_offsets_deg` |
| `sweep` | `snr_db`、`num_tb_per_snr`、`batch_size`（固定授权用）、`seed`、`target_block_errors`、`min_tb_per_snr`、`ul_duty_cycle` |
| `adaptation` | `tdd_pattern`（如 `DSUDD`）、`srs_period_slots`（TDD 下为两次 SRS 探测的最小间隔，单位为时隙）、`srs_start_symbol`、`srs_sequence_id`、`srs_estimator`（`real`/`perfect`）、`channel_evolution`（`per_period`/`continuous`）、`tx_power_mode`（`full_power`/`per_port`）、`rank_tpmi_candidates`、`mcs_indices`、`mcs_thresholds_db`、`sinr_margin_db`、`olla` |
| `adaptation.olla` | `control`（`mcs_index`/`sinr_margin`）、`mcs_axis`（`ladder`/`index`）、`target_bler`、`tolerance`、`warmup_tb`、`window_tb`、`step_mcs`、`max_mcs_spread` |

---

## 常见问题（FAQ）

### Q1：需要安装 MATLAB 或配置 CUDA GPU 吗？

都不需要。全部仿真脚本与 352 项单元测试均为纯 Python 运行，不依赖 MATLAB 工具箱；普通多核 CPU 即可运行，传入 `--workers N` 会自动配置多进程以及 PyTorch / BLAS 线程数。如安装依赖报错，请优先确认 Python 版本为 **3.14 或 3.15**，并在 Windows Python 3.15 环境下按上方 OpenBLAS 步骤装配 `h5py` 与 `numpy`。

### Q2：为什么 32R / 64R / 128R / 256R 仿真图的横轴参考 SNR 是负数（例如 4T64R 为 −26 至 −4 dB）？

这里的参考 SNR 定义在「进入基站接收阵列之前」，未计入多天线合并增益以及 TR 38.901 阵元方向图增益。单极化 UPA 的合并增益每翻倍提升约 3 dB：**32R 约 15 dB、64R 约 18 dB、128R 约 21 dB、256R 约 24 dB**。计入阵列增益后，接收机解调处的等效 SINR 仍处于常规 0–25 dB 区间。阵面扩展至 128R/256R 时，工作参考 SNR 进一步下移 3–6 dB，单天线导频噪声相对更强，因此在低 SNR 区间实际估计（RCE）相对理想估计（ICE）的损耗会更显著。

### Q3：运行时间较长的瀑布图如果中途中断，需要从头重跑吗？

不需要。`run_mcs_waterfall.py` 每完成一个 `(MCS, SNR)` 点就原子写入 `mcs_checkpoints/`。在修订版 10 下，使用相同的 `--output-dir` 与仿真参数重新执行即可续跑，允许调整 `--workers` 与线程数：

- 脚本会重放自适应采样规则并逐点校验曲线；若整行汇总记录损坏而逐点记录完整，脚本会自动重建整行；若无法校验，脚本会报错并保留原文件。
- Python 接口 `simulate_mcs_curve()` 的 `completed_points` 仅接受同一配置与信道库返回的未修改记录（含 `checkpoint_sha256`）；固定网格 `snr_points` 不允许重复值；若信道库记录了 `slot_sha256`，首次测量与续跑均会校验帧内时隙与绝对时隙顺序。
- 检查点目录及其各 MCS 子目录必须为普通目录，禁止使用符号链接或 Windows 目录联接。
- 切换接收机、种子或信道库时请新建输出目录重新测量；旧版（修订版 9 及更早）摘要仍可读取，可通过 `--snr-from` 在新目录中复用其 SNR 网格。

### Q4：如何接入自己的信道预测或链路自适应算法？

- **评估信道预测算法**：将 `adaptation.channel_evolution` 设为 `"continuous"`，调用 `SoundingChannel` 与 `sounding_epochs` 按精确 TS 38.211 OFDM 符号时刻流式获取含噪 SRS 估计与后续真实 PUSCH 信道。
- **接入自定义信道模型**：将 `channel.kind` 设为 `"custom"`，并在调用 `simulate()` 时传入 `channel_model_factory(cfg, resource_grid)`，同时兼容 `per_period` 与 `continuous` 两种演化模式。
- 完整代码示例与接口契约见 [架构与实现细节 · 信道演化、CSI 预测与外部 CIR 接口](architecture.md#信道演化csi-预测与外部-cir-接口)。
