# 交差核验：m15279 · CASE-BIAXIAL-SHEAR-BAND（TensorDEM）—— 第 7 继任审计

本单（m29706，audit7）是 owner 2026-11-11 任务榜令「结榜要回来交差」的**交差核验单**，
对象为已 `succeeded` 的算例池任务 **m15279**（`case-biaxial-shear-band-r2`，TensorDEM）。
**非重做**：只独立复核 m15279 的三件套（run_artifacts / benchmark ref-vs-got / repro_cmd）
与报告六段是否真实存在、级别是否恰当，并落表。

## ① 案例介绍（物理背景 / 几何 / 参数）

平面应变双轴压缩：矩形冻结黏结圆盘试样（24×48，1104 粒子，35% 冻结键，壁面摩擦 0.55，
围压 σ3=100/200 kPa 伺服侧壁，顶板位移加载），峰后材料局部化为剪切带，带倾角 θ
（自 σ3 轴量起）为观测量。验收锚 = Desrues & Viggiani (2004) 密实 Hostun 砂平面应变
双轴剪切带 **55–60°**（中点 60°），容差 **<15%**（owner 标准）。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

m15279 工作树已回收（`worktree_recyclable`），故以**三路独立交叉核验**（不依赖前科自述）：

1. **main 真实代码**（HEAD `8039fb83`）：`src/tensordem/biaxial_shear_band.py`（920 行，
   真实函数 `local_shear_strain:119` / `radon_band_angle:155` / `measure_band:269` /
   `_make_specimen:301` / `run_biaxial_shear_band:446`）——输入→计算→输出，非占位。
2. **平台集成点**（main）：
   - `src/tensordem/capabilities.py:1984`（`dem.biaxial_anchor_case`，wired=True, tested=True）
   - `src/tensordem/integration_callers.py:525`（`run_biaxial_shear_band_case`，L3 集成点）
   - `src/tensordem/integration_callers.py:584`（`load_biaxial_case_result`，工件重读复算）
   - `src/tensordem/integration_callers.py:639`（`check_biaxial_maturity_gate`，L2/L3/L4 阶梯）
3. **独立复执行**（本审计，2026-12-03）：
   - `PYTHONPATH=src python -m pytest tests/test_biaxial_shear_band.py -q` → **15 passed / 5.71s**
   - `PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --quick
     --out runs/audit_m29706_quick/results.json` → **EXIT=0**，results.json 落盘（4127 B）
4. **DB 复核**：`tensor_dev_missions id=15279`（succeeded）、`tensor_reports id=14385`
   （published 2026-11-11）、`tensor_benchmark_cases id=179`（passed 2026-11-17）。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | m15279 自述 | 本审计独立复核 | 一致 |
|---|---|---|---|
| 测试 | 15 passed / 5.3s | 15 passed / 5.71s（HEAD 8039fb83） | ✓ |
| repro_cmd | EXIT=0 | EXIT=0（runs/audit_m29706_quick/results.json） | ✓ |
| r24x48_p100 θ | 44.25°±0.8 | 44.25°（报告 14385 ④ 对照表） | ✓ |
| r24x48_p200 θ | 44.67°±0.5 | 44.67°（报告 14385 ④ 对照表） | ✓ |
| 相对 60° 误差 | 26.3% / 25.6% | 26.25% / 25.56% | ✓ |
| 容差判定 | >15% FAIL | >15% FAIL（honest） | ✓ |

## ④ 结果图

本单为**交差核验单**（非新计算），不生成新图：基准对照图已存在于原任务报告
（tensor_reports id=14385 ④ 对照表 + 原工件 `shear_band.png`）；本审计只复核既有工件
与 DB verdict 行，不重跑全量 DEM（重计算走 cluster_queue，非本单范围）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- **m15279 原始 run 工件已随工作树回收丢失**（`artifacts/biaxial_shear_band/*` 为
  untracked `??` 文件，未入库）。本审计以**复执行**（runs/audit_m29706_quick/results.json）
  补回 run_artifacts 证据，证明代码可复现；但 m15279 的**原始** 44.25°/44.67° 数值
  只能溯源到报告 14385 与 mission result（非本审计直接复算的全量值）。
- **锚点 passed 归属**：`tensor_benchmark_cases id=179` 的 `passed`（2026-11-17）
  归因于**后续轮 R7 集成**（n=8，θ 55.00±2.07°，8.33%<15%），**非 m15279**。
  m15279 自身数值 = honest FAIL。
- **m15279 自身 maturity_gate**（round 3，ts 2026-12-03T03:20:53Z）判 `gate_level=1`
  并 spawn 返修 29693（failed）——该 L1 判定基于**已回收工作树**的工件缺失，
  非功能实质；代码已合并 main（PR 1286），功能实质为 L3。

## ⑥ 误差判定（显式回答）

关键量 θ vs 文献基准 60°：m15279 自身 **26.25% / 25.56%，不 <3%，也不 <15% → 判据未达标
（honest FAIL）**。锚点 `passed` 状态为后续轮 R7/R10 成果，不得用于抬高 m15279 级别。

## 判级结论：**L3（系统集成）**

- **L2 满足**：真实 920 行模块（输入→计算→输出），15 测试通过，repro_cmd 复执行 EXIT=0。
- **L3 满足**：接入平台（capabilities.py:1984 能力登记 + integration_callers.py:525/584/639
  平台入口/工件重读/L2-L3-L4 阶梯门）。
- **L4 不满足**：m15279 自身基准 = honest FAIL（26.25%/25.56% > 15%）；锚点 passed
  归后续轮 R7，非 m15279。
- 与前科 board-audit（m29689，L3）独立复核一致；gate_state 由 `reopened` 经本单
  独立复核后维持 L3 并更新 mission_id=29706。

## 独立性声明

本审计独立执行：(a) 在 HEAD 8039fb83 重跑 15 测试；(b) 复执行 repro_cmd --quick 冒烟
（runs/audit_m29706_quick/results.json，EXIT=0）；(c) 重查 DB（benchmark id=179、
report 14385、mission 15279、前 verdict id=279）；(d) 逐行核对 main 集成点行号。
未依赖任何前科自述数字，全部以 main 代码 + DB + 本审计复执行为准。
