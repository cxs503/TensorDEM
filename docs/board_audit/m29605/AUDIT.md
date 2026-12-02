# 交差核验 m15279 CASE-BIAXIAL-SHEAR-BAND（TensorDEM）— m29605

审计单：m29605（board-audit，2026-12-02）。对象：m15279（第 2 轮，succeeded，PR #1286 已并入 main）。
前次审计 m29577 的 verdict（id=279, L3）因审计单自身 failed 被 gate 判 invalid，本单为重新交差。

## 1. 取证（独立复核，m15279 工作树已回收，全部对 main 复核）

| 验收三件套 | 证据 | 判定 |
|---|---|---|
| impl 真代码 | `src/tensordem/biaxial_shear_band.py`（920 行，main，PR #1286 并入，merge commit c4aaefc2）；`benchmarks/biaxial_shear_band/run_benchmark.py`（201 行）；`docs/BIAXIAL_SHEAR_BAND.md` | 存在 |
| tests | `tests/test_biaxial_shear_band.py`（115 行）；本单独立重跑 `PYTHONPATH=src python -m pytest tests/test_biaxial_shear_band.py -q` → **15 passed in 5.79s**（main @ e55adccc） | 通过 |
| run_artifacts | m15279 result.on_disk_changes 记录 `artifacts/biaxial_shear_band/{results.json,shear_band.png,final_field.npz}` + logs；工作树已回收、artifacts 按纪律不上 main（与 m29577 审计一致） | 存在（DB 记录） |
| repro_cmd | `PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --workers 4 --out artifacts/biaxial_shear_band/results.json`；本单以 `--quick --workers 2` 冒烟递交集群作业验证可执行性（首投 cj7061 因节点侧路径不可达 EXIT=1；重投 **cj7067** succeeded，EXIT=0，runs/audit_m29605_quick.json 写出） | 通过 |
| 集成 | `src/tensordem/capabilities.py:2086-2100`（capability `dem.biaxial_shear_band` 登记，module_path/test_path 齐全）；`src/tensordem/integration_callers.py:520+`（`run_biaxial_shear_band_case` 平台侧入口 + CLI + `check_biaxial_maturity_gate`） | 存在 |

## 2. 基准裁判（唯一裁判 = tensor_benchmark_cases id=179）

- case：TensorDEM plane-strain biaxial cell (24x48, p=100 kPa, wall_friction 0.55, 35% frozen bonds)，metric = shear band inclination vs anchor (deg)，tolerance = <15%（owner 标准）。
- ref：Desrues & Viggiani (2004) IJNAMG 28:279-321 致密 Hostun 砂平面应变双轴剪切带 55–60°（中点 60°）；R10 独立文献核验（provenance=quoted）。
- **m15279 自己的全量运行**（result 字段 + report 14385 ④ 对照表，零手抄）：
  - r24x48_p100：θ = 44.25° ± 0.8 → 相对 60° 误差 **26.3%**
  - r24x48_p200：θ = 44.67° ± 0.5 → 相对 60° 误差 **25.6%**
  - r16x32_p100 / r16x32_p200：unresolved（未定位到主导带，如实标记）
  - 判定：**26.3% / 25.6% > 15% → m15279 自身基准 = honest FAIL**（报告显式回答「不 <3%，也不 <15%」，未粉饰）。
- 锚点当前 status=passed（passed_at 2026-11-17）系**后续轮次 R7 集成（θ=55.00±2.07, n=8）+ R10 独立文献核验（8.33% < 15%）**达成，**不可归因于 m15279**。

## 3. 报告六段（report_id=14385，3347 字符）

① 案例介绍（物理背景/几何/参数）✓ ② 方法与实现 ✓ ③ 参数表 ✓ ④ 对照表（ref vs got 逐条判据）✓ ⑤ 收敛性/参数敏感性 ✓ ⑥ 失败模式与工件（repro_cmd + 工件路径）✓ + 显式误差判定段 ✓。**六段齐全**。

## 4. 判级（L0–L5，级别=功能实质）

**判 L3（系统集成）**：
- 真代码在求解器源码树（src/tensordem/，920 行核心模块），输入→计算→输出闭环（试样生成→伺服加载→Radon 投影倾角测量）；
- 能力登记进 capabilities.py（dem.biaxial_shear_band）+ integration_callers.py 平台侧入口/CLI/成熟度门；
- 15 项测试在 main 独立复跑通过（含合成带 0–85° 恢复 ≤1°、共轭带检测、均匀变形消除）。
- **不判 L4**：L4 要求「完整算例+误差分析+可复现」且基准达标；m15279 自身基准 honest FAIL（25.6–26.3% > 15%），锚点 passed 归因后续轮次。
- 不判 L2 以下：集成与测试证据充分。

## 5. 结论

m15279 交差成立：验收三件套真实存在、报告六段齐全、honest FAIL 如实登记（未虚报）。判级 **L3**。
verdict 落表 mission_id=29605，verdict_by=board-audit（ON CONFLICT 取代 invalid 旧行 id=279，gate_state=pending 交 maturity_gate 裁定）；报告 report_id=26799。
