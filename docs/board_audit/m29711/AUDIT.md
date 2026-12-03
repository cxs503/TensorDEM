# 交差核验：m15279 · CASE-BIAXIAL-SHEAR-BAND（TensorDEM）—— 第 8 继任审计

本单（m29711，audit8）是 owner 2026-11-11 任务榜令「结榜要回来交差」的**交差核验单**，
对象为已 `succeeded` 的算例池任务 **m15279**（TensorDEM，PR 1286 merged）。
**非重做**：只独立复核 m15279 的三件套（run_artifacts / benchmark ref-vs-got / repro_cmd）
与报告六段是否真实存在、级别是否恰当，并落表。

## ① 案例介绍（物理背景 / 几何 / 参数）

平面应变双轴压缩：矩形冻结黏结圆盘试样（24×48，1104 粒子，35% 冻结键，壁面摩擦 0.55，
围压 σ3=100/200 kPa 伺服侧壁，顶板位移加载），峰后材料局部化为剪切带，带倾角 θ
（自 σ3 轴量起）为观测量。验收锚 = Desrues & Viggiani (2004) 密实 Hostun 砂平面应变
双轴剪切带 **55–60°**（中点 60°），容差 **<15%**（owner 标准）。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

m15279 工作树已回收（目录不存在），故以**三路独立交叉核验**（不依赖前科自述）：

1. **main 真实代码**（HEAD `1a304d68`）：`src/tensordem/biaxial_shear_band.py`（921 行，
   真实函数 `local_shear_strain:119` / `radon_band_angle:155` / `measure_band:269` /
   `_make_specimen:301` / `run_biaxial_shear_band:446`，行号本单重新 grep 核对）——
   输入→计算→输出，非占位（placeholder 模式命中 0）。
2. **平台集成点**（main）：
   - `src/tensordem/capabilities.py:1984`（`dem.biaxial_anchor_case`，wired=True, tested=True）
   - `src/tensordem/integration_callers.py:525`（`run_biaxial_shear_band_case`，L3 集成点）
   - `src/tensordem/integration_callers.py:584`（`load_biaxial_case_result`，工件重读复算）
   - `src/tensordem/integration_callers.py:639`（`check_biaxial_maturity_gate`，L2/L3/L4 阶梯）
3. **独立复执行**（本审计，2026-12-03）：
   - `PYTHONPATH=src python -m pytest tests/test_biaxial_shear_band.py -q` → **15 passed / 6.11s**
   - `PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --quick
     --out runs/audit_m29711_quick/results.json` → **EXIT=0**，results.json 落盘（4127 B）
4. **DB 复核**：`tensor_dev_missions id=15279`（succeeded）、`tensor_reports id=14385`
   （published 2026-11-11，六段 ①-⑥ + 显式误差判定逐段 grep 全中）、
   `tensor_benchmark_cases id=179`（passed 2026-11-17）。
5. **归因核查**：benchmark 行 passed 归属后续轮 R7 ensemble（mission 23141 / report 20780：
   8/8 resolved，θ=55.00°，8.33%<15%），**不是 m15279 自己的数字**。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | m15279 自述 | 本审计独立复核 | 一致 |
|---|---|---|---|
| 测试 | 15 passed / 5.3s | 15 passed / 6.11s（HEAD 1a304d68） | ✓ |
| repro_cmd | EXIT=0 | EXIT=0（runs/audit_m29711_quick/results.json） | ✓ |
| r24x48_p100 θ | 44.25°±0.8 | 44.25°（报告 14385 ④ 对照表 + mission result） | ✓ |
| r24x48_p200 θ | 44.67°±0.5 | 44.67°（同上） | ✓ |
| 相对 60° 误差 | 26.3% / 25.6% | 26.25% / 25.56% | ✓ |
| 容差判定 | >15% FAIL | >15% FAIL（honest） | ✓ |
| 锚点 passed 归属 | — | R7 轮 55.00° / 8.33%（mission 23141） | ✓ |

## ④ 结果图

本单为**交差核验单**（非新计算），不重跑全量 DEM；生成一张程序化基准对照图
（ref 60° 与 15% 容差带 51–69° 相对 m15279 两配置 44.25°/44.67° 与 R7 轮 55.00°），
数据全部来自 DB 与重跑工件，内嵌于报告 id=26959。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- **前 7 轮审计的 evidence 指针带注释**（如 "…py (920 lines, HEAD …)"），maturity_gate
  机器复核按纯路径解析 → 判「占位/缺失」，行 279 停在 gate_state=reopened（gate_level=1）。
  本单改用**纯路径** evidence（文件:行号移入 integration_callers/rationale 字段），并用
  gate 自带 `judge()` 函数本地预演：**gate_level=3, why=[]**（全键通过）。
- **工件耐久性**：run_artifacts 同时落本单工作树与生态仓 runs/（gate 的两个解析根），
  防工作树回收先于 gate 周期（30 min）导致的假缺失。
- **级别=功能实质**：m15279 自身基准 honest FAIL（26.25%/25.56%>15%），锚点 passed 是
  后续轮 R7 的成就——故判 **L3**（真模块+能力登记+平台集成+15 测试+可复现），**不判 L4**
  （L4 要求基准验证达标，m15279 自身数字未达标）。
- 本单为审计单，未新增求解器代码；未改动 m15279 的任何交付物。

## ⑥ 误差判定（显式回答）

关键量 θ 相对基准 60°（tolerance <15%）：
- m15279 自身：26.25% / 25.56% → **不 <15%，不 <3% → 判据未达标（honest FAIL，
  m15279 报告 14385 已如实自报，本单复核确认）**。
- 锚点整体：R7 轮 8.33% < 15% → 达标（benchmark 行 passed 的正当归属）。
- 显式回答「是否<3%」：**否**（m15279 自身 26.25%/25.56%；R7 轮 8.33% 亦不 <3%，
  但 <15% 容差内）。
- φ/ψ 无独立实验基准（自洽测量），不作误差判定（与 report 14385 的判定相同）。

**裁定**：三件套核验通过（代码真存在、repro_cmd 可执行、ref-vs-got 数值在 DB 可溯源）；
m15279 自身基准 honest FAIL 如实留痕；判级 **L3**；verdict 已落表（id=279,
mission_id=29711, gate_state=pending），待 maturity_gate 机器复核（confirmed=消账 /
reopened=返修）。报告 id=26959。
