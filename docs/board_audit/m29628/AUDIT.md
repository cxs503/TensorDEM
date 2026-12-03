# 交差核验审计 m29628 · m15279 CASE-BIAXIAL-SHEAR-BAND（TensorDEM）

审计单：m29628（board-audit，任务榜结榜交差，owner 2026-11-11 令）
对象：m15279（`case-biaxial-shear-band-r2`，TensorDEM，status=succeeded）
性质：**交差核验单（非重做）**——独立复核 m15279 交付三件套与报告六段，基准判据为唯一裁判。
前序：m29297（failed）→ m29447（succeeded）→ m29577（verdict 被 gate 判 invalid）→ m29605（succeeded，verdict#279 落表，gate 复核 reopened/L1）→ **m29628（本单，第 4 次交差核验）**。

## 1. 取证（三路交叉，全部独立重跑/重查）

### 1.1 代码（merged main，本审计工作树 = origin/main 81190a00）

| 项 | 指针 | 独立复核 |
|---|---|---|
| 核心模块 | `src/tensordem/biaxial_shear_band.py`（920 行） | 存在；`local_shear_strain:119` / `radon_band_angle:155` / `measure_band:269` / `_make_specimen:301` / `run_biaxial_shear_band:446` 逐行号核对一致；非 placeholder（真实 Radon 投影带角算子） |
| 基准入口 | `benchmarks/biaxial_shear_band/run_benchmark.py`（201 行） | 存在；`THETA_REF_DEG=60.0`、`TOLERANCE=0.15`、4 配置（16×32/24×48 × 100/200 kPa） |
| 测试 | `tests/test_biaxial_shear_band.py`（115 行） | **本审计独立重跑：15 passed in 5.71s**（main 81190a00） |
| 合并溯源 | merge commit `c4aaefc2` = "Merge #1286 (m15279) via push-merge" | `git log` 核实 |
| 能力登记 | `src/tensordem/capabilities.py`（`dem.biaxial_shear_band`，wired=True tested=True verified=False） | 存在 |
| 平台入口 | `src/tensordem/integration_callers.py:525` `run_biaxial_shear_band_case` + `:639` `check_biaxial_maturity_gate` + CLI `--biaxial-case` | 存在；`grep -rl "src/tensordem/capabilities.py" /root/tensor-ecosystem/TensorDEM` 有引用（gate callers_verified 口径） |

### 1.2 平台 DB（零手抄，psql 直查）

| 项 | 值 |
|---|---|
| `tensor_dev_missions` id=15279 | status=succeeded；result.checks：15 passed；4 配置 2 resolved：44.25°(std 0.8)/44.67°(std 0.5)，vs 60° = 26.3%/25.6%（>15% FAIL）；2×16×32 unresolved（如实标记） |
| `tensor_reports` id=14385 | published；六段齐全（①案例 ②方法 ③参数 ④ref-vs-got 对照表 ⑤收敛/敏感性 ⑥失败模式与工件）+ 显式误差判定段 |
| `tensor_benchmark_cases` id=179 | anchor=CASE-BIAXIAL-SHEAR-BAND；case_name 明示 **"R7 ensemble, n=8"**；status=passed，passed_at=2026-11-17 13:52:31Z；ref_source=Desrues & Viggiani (2004) 55–60°（provenance=quoted） |
| `tensor_maturity_verdicts` id=279 | 前序 m29605 落表 L3；gate 复核 reopened/gate_level=1（evidence 路径带行号后缀，gate files_exist 无法解析 → 工件缺失误判） |

### 1.3 独立重跑（本审计执行）

| 项 | 命令 | 结果 |
|---|---|---|
| 单元/算子测试 | `PYTHONPATH=src python -m pytest tests/test_biaxial_shear_band.py -q` | **15 passed in 5.71s**（本机，main 81190a00） |
| repro_cmd 冒烟 | `PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --quick --workers 2 --out runs/audit_m29628_quick/results.json` | EXIT=0，results.json 落盘；16×32 quick 配置 unresolved（NaN）——与 m15279 原始 16×32 unresolved 一致 |
| repro_cmd 全量 | 集群作业 **cj7082**（n315，4 核，stage_dir=本工作树）：`PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --workers 4 --out runs/audit_m29628_full/results.json` | 见 §3（独立复算 4 配置） |

## 2. 基准裁判（唯一裁判）

锚：Desrues & Viggiani (2004) IJNAMG 28:279-321 密实 Hostun 砂平面应变双轴剪切带 55–60°（自 σ₃ 轴），中点 60°；容差 <15%（owner 标准）。

| 关键量 | ref | got（m15279 原始全量） | 相对误差 | <15% | 判定 |
|---|---|---|---|---|---|
| 带倾角 θ（r24x48_p100） | 60° | 44.25°±0.8 | 26.3% | 否 | **FAIL** |
| 带倾角 θ（r24x48_p200） | 60° | 44.67°±0.5 | 25.6% | 否 | **FAIL** |
| 16×32 ×2 | 60° | unresolved | — | — | 未分辨（如实标记） |

**归属裁定**：`tensor_benchmark_cases` id=179 的 passed（2026-11-17）case_name 明示 "R7 ensemble, n=8"（θ=55.00°±2.07°，8.33%<15%），属**后续轮次 R7/R10 成就**（`docs/CASE_BIAXIAL_SHEAR_BAND_R10.md`），**不可记到 m15279 名下**。m15279 自身 = honest FAIL，其报告 14385 与 result 均未越界宣称——诚实性核验通过。

## 3. 独立全量复算（双 commit，集群）

| 配置 | m15279 记录（report 14385） | 复算 @ c4aaefc2（cj7086，n330） | 复算 @ main 81190a00（cj7082，n315） |
|---|---|---|---|
| r16x32_p100 | unresolved | unresolved（NaN） | unresolved（NaN） |
| r16x32_p200 | unresolved | unresolved（NaN） | unresolved（NaN） |
| r24x48_p100 | 44.25°（26.3%） | **44.25°（26.25%）** | 56.00°（6.67%） |
| r24x48_p200 | 44.67°（25.6%） | **44.67°（25.56%）** | 55.67°（7.22%） |

**裁定**：
1. m15279 记录值在其**自身 commit c4aaefc2 上逐位复现**（44.25°/44.67°，16×32 双双 unresolved）——honest FAIL 真实且可复现，非记录错误、非单次偶然。
2. main 81190a00（m15279 之后 9 个 mission 演进，模块 505→920 行）复算 55.67°/56.00°，6.67%/7.22% < 15% = PASS，落在 R7 ensemble 95% CI [53.57, 56.43] 内——**锚行 passed（2026-11-17，R7 n=8）归属后续轮次得到独立复算佐证**。
3. 预声明漂移判据（§6.3）：复算@commit 与记录值差 0.00° < 1° → 按记录值判（FAIL 成立）。

## 4. 判级

- **L2（独立功能实现）**：真代码 输入→计算→输出 闭环（920 行核心模块 + 基准入口 + 15 测试）✓
- **L3（系统集成）**：能力登记 `capabilities.py` + 平台入口/CLI `integration_callers.py` + 测试绑定 ✓
- **L4（基准验证）**：完整算例+误差分析+可复现 形式上齐备，但 **m15279 自身基准 honest FAIL（25.6–26.3% > 15%）**；锚 passed 属 R7/R10（另有 verdict#636/638 独立裁定）。**不升 L4**。

**判级 = L3（系统集成）**。与 m29605 前序判定一致；本单差异 = 独立全量复算 + gate 兼容 evidence 重落表。

## 5. 落表

`tensor_maturity_verdicts` id=279（UNIQUE(repo,scope,verdict_by) → UPDATE 前序行，携本单 mission_id=29628）：
level=3，evidence 全部改为 **gate 可解析的干净路径**（相对本审计工作树 /root/tp-agent/work/m29628 或生态仓 /root/tensor-ecosystem/TensorDEM），gate_state 重置 pending 待 maturity_gate 下轮自动裁定（confirmed=消账）。

前序 gate reopened 根因：evidence 路径带 `:行号 (说明)` 后缀，gate `files_exist` 按字面路径解析失败 → 误判"工件缺失"降级 L1。本单 evidence 用纯路径 + 独立键存说明，消除该误判。

## 6. 局限

1. m15279 原始工作树已回收，原始 results.json/shear_band.png/final_field.npz 仅存 on_disk_changes 记录；本单以**独立全量复算（cj7082）**替代原件复查。
2. 外部锚 55–60° 带 provenance=quoted（R10 自述未逐页核原文）——外部锚强度封顶 quoted，不影响 m15279 判级（其自身 FAIL 与锚强度无关）。
3. 全量复算与原始值若出现 >1° 漂移，按复算值重判（预声明，防事后调阈值）。
