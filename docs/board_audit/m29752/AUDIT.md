# Board-Audit m29752 — 交差核验 m15279 · CASE-BIAXIAL-SHEAR-BAND (TensorDEM)

- 审计单：m29752（task_key=`case-biaxial-shear-band-audit16`，audit16，继任链
  m29297→m29447→m29577→m29605→m29628→m29662→m29689→m29706→m29711→m29730）
- 被审计对象：m15279（`case-biaxial-shear-band-r2`，TensorDEM，status=succeeded，PR 1286 合并）
- 基准裁判（唯一裁判）：`tensor_benchmark_cases` 锚行 `CASE-BIAXIAL-SHEAR-BAND`（id=179）
- 本单性质：交差核验（非重做）；不新增任何计算，只独立复跑既有工件与判据
- 独立验证 HEAD：`36267d14`（Merge #1826 m29732，工作树 clean，up-to-date with origin/main）

## 1. 三件套核验（独立取证，零手抄）

### 1.1 run_artifacts
- **原始工件**：m15279 的 `artifacts/biaxial_shear_band/{results.json,shear_band.png,final_field.npz}` 与
  `logs/biaxial_shear_band_bench.log` **未随 PR 1286 提交**（`git show --stat c4aaefc2` 仅 5 文件：
  make_figure.py / run_benchmark.py / docs/BIAXIAL_SHEAR_BAND.md / src/tensordem/biaxial_shear_band.py /
  tests/test_biaxial_shear_band.py）；工作树 `/root/tp-agent/work/m15279` 已 prune（`git worktree list`
  标 prunable，目录不存在）→ 原始数值工件**物理丢失**，仅能经报告 14385 与 mission result 溯源。
- **本审计独立复跑**：`runs/audit_m29752_quick/results.json`（4127 B，EXIT=0，2026-12-03 07:46 生成）
  —— 证明 repro 管线可执行、可产出工件（--quick 冒烟路径）。

### 1.2 benchmark ref vs got（基准判据逐项）
| 项 | 值 | 判定 |
|---|---|---|
| 锚点 ref | θ_ref=60°（Desrues & Viggiani 2004 密实 Hostun 砂 55–60° 中点；=φ30° 时 Mohr–Coulomb） | — |
| 容差 | <15%（接受区间 51–69°） | — |
| m15279 got（r24x48_p100） | 44.25° | 相对误差 **26.25%** > 15% → **FAIL** |
| m15279 got（r24x48_p200） | 44.67° | 相对误差 **25.56%** > 15% → **FAIL** |
| 基准行 id=179 状态 | `passed`（passed_at=2026-11-17T13:52:31Z） | **属 R7 非 m15279**：case_name 明示 “R7 ensemble, n=8”；R7=mission 23141 / report 20780（θ=55.00°±2.07°，8.33%<15%） |

→ m15279 自身799 基准**未达标（honest FAIL）**；把 id=179 的 passed 记到 m15279 名下即构成虚标。

### 1.3 repro_cmd
- 全量：`PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --workers 4 --out …/results.json`
  （>10min 重计算，按纪律走 cluster_queue，本审计不重跑全量）。
- 冒烟：`--quick --out runs/audit_m29752_quick/results.json` —— **本审计独立重跑 EXIT=0**，产出 4127 B 工件。

## 2. 报告六段核验
- `tensor_reports` id=14385（mission_id=15279，published 2026-11-11）：①案例介绍（物理/几何/参数表）
  ②方法与实现（算子+代码指针）③参数表（无量纲数）④对照表（ref vs got 逐条打勾/打叉）⑤收敛性/参数敏感性
  ⑥失败模式与工件 + 显式「误差判定」段（26.3%/25.6%，不<3%、不<15% → 判据未达标）—— **六段齐全**。

## 3. 独立复跑与代码核验（本审计，HEAD 36267d14）
- 测试：`PYTHONPATH=src python -m pytest tests/test_biaxial_shear_band.py -q` → **15 passed in 7.70s**。
708- 实现：`src/tensordem/biaxial_shear_band.py`（920 行）—— theory_angles_deg:84 / fold_angle_deg:95 /
  local_shear_strain:119 / radon_band_angle:155 / measure_band:269 / _make_specimen:301 / run_biaxial_shear_band:446。
- 集成：`src/tensordem/capabilities.py:1984`（dem.biaxial_anchor_case）、`:2086`（dem.biaxial_shear_band）；
  `src/tensordem/integration_callers.py:525`（run_biaxial_shear_band_case）、`:584`（load_biaxial_case_result）、
  `:639`（check_biaxial_maturity_gate L2/L3/L4 阶梯）。
- 外部锚：`docs/BIAXIAL_SHEAR_BAND.md`（PR 1286 入库）。

## 4. 判级（L0–L5，功能实质）
- **L3（系统集成）**：真实 920 行模块（输入→计算→输出）+ 能力登记（capabilities.py）+ 平台入口/工件回读/
  成熟度门（integration_callers.py）+ 15 测试通过 + repro_cmd 可执行（EXIT=0）+ PR 1286 已合并 main。
- **不升 L4**：m15279 自身基准 = honest FAIL（26.25%/25.56% > 15%）；`tensor_benchmark_cases` id=179 的
  passed（2026-11-17）是后续 R7 轮次（mission 23141）成就，非 m15279。级别=功能实质，附百页报告不改变级别。
- 与既往 9 个成功继任审计（m29447/m29577/m29605/m29628/m29662/m29689/m29706/m29711/m29730）一致：**L3**。

## 5. 落表
- `tensor_maturity_verdicts` 唯一行（repo=TensorDEM, scope='m15279 CASE-BIAXIAL-SHEAR-BAND',
  verdict_by='board-audit'）id=279：UPDATE 携带本单 mission_id=29752、level=3、独立审计证据、
  gate_state='pending'（交 maturity_gate 机器复核：confirmed=消账 / reopened=返修）。
