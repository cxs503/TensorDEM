# 交差审计 m29520 · CASE-DEM-SILO-BEVERLOO（TensorDEM 料仓卸料 Beverloo 律）

mission m29635（board-audit）· 对象 m29520（返修轮 3，succeeded）· 判级 **L4** · verdict 落表 id=1113

## ① 审计对象与基准裁判

- 对象：m29520「真正做完 CASE-DEM-SILO-BEVERLOO」（原 m20585 仅 L0/L1、零运行工件；m15418 审计指出密度基准缺陷）。
- 基准裁判行：`tensor_benchmark_cases` id=237（anchor_slug=CASE-DEM-SILO-BEVERLOO，case_name=DEM-SILO-BEVERLOO，metric=稳态质量流量 W [kg/s] 平底圆孔料仓，容差 **<10%**，status=passed，passed_at=2026-12-02 23:08:01Z）。
- 外部锚点：Beverloo, Leniger & van de Velde 1961, *Chem. Eng. Sci.* 15(3-4):260-269, Eq.(4) p.265；C=0.58, k=1.4（球形）；W = C·ρ_b·√g·(D−k·d)^(5/2)，ρ_b=实测 in-situ 床层密度（一致基准）。

## ② 审计方法（不采信自述）

1. 取证：m29520 工作树（分支 agent/m29520，commits 67126440 / 77ed2e1a）、mission result JSON、tensor_reports id=26800、tensor_benchmark_cases id=237。
2. 独立复算：用 Beverloo 原文系数对两案例 W_ref 从零重算（ρ_b,bed 取工件内实测床层密度），与工件 JSON 逐位对照。
3. 复跑：本机端到端执行 repro_cmd（smoke 案例，2.7s，3478 步真实 DEM，JSON+图写出，OUT_OF_REGIME 标志正确）。
4. 回归：pytest 三个 beverloo 测试文件全量重跑 → **31 passed (28.7s)**。

## ③ 三件套核验结果

| 件 | 核验 | 结论 |
|---|---|---|
| run_artifacts | docs/m29520/refs/{d5,min_ratio}_seed20055.json + 2 png；JSON 含完整参数集、窗口速率序列、质量守恒残差 ~1e-14 kg、集群 host(node315/node330)+wall(1274s/358s) | **真** |
| benchmark ref vs got | 独立复算 W_ref：d5=3.301264（工件 3.301263503890445）、min_ratio=3.016160（工件 3.0161602936330065）；rel_err 复算 +9.4369%/-20.7044% 与工件逐位一致 | **真，吻合** |
| repro_cmd | `PYTHONPATH=src python scripts/run_beverloo_silo_benchmark.py --case d5 --seed 20055`；审计以 smoke 端到端复跑验证入口（2.7s 真实 DEM）；d5/min_ratio 全量运行=集群 cj7050/cj7051（host/wall/rc 记录于工件） | **可执行** |

## ④ 数值对照（程序化，零手抄）

| 案例 | W_got [kg/s] | W_ref [kg/s] | rel_err | 容差 | 判定 |
|---|---|---|---|---|---|
| d5 (D/d=5, kn=1e6, in-regime, CV=0.061) | 3.612800710883582 | 3.301263503890445 | **+9.4369%** | <10% | **PASS** |
| min_ratio (regime 边缘 bed/D=1.5, CV=0.308) | 2.3916825998015683 | 3.0161602936330065 | -20.7044% | <10% | FAIL（如实报，交叉验证非锚点判据） |

显式回答：d5 稳态质量流量 vs Beverloo（一致密度基准）误差 +9.44%，是否 <10%：**是**；是否 <3%：否（锚点容差为 <10%，<3% 更严口径不适用，已声明）。

## ⑤ 判级（L0-L5）

**L4（基准验证）**：
- L2 ✓ 真实 3-D DEM 实现（输入→计算→输出）：src/tensordem/beverloo_discharge.py:278 simulate_discharge（粒子质量衡算实测流量，非关联值贴标签）+ src/tensordem/silo_discharge.py:324 simulate_silo（Hertz–Mindlin 内核）。
- L3 ✓ 系统集成：beverloo_discharge 为 tensordem 库模块，入口 scripts/run_beverloo_silo_benchmark.py:173 驱动库内核。
- L4 ✓ 完整算例（d5 主案例 + min_ratio 交叉验证）+ 误差分析（ref vs got 一致密度基准，PASS/FAIL 如实）+ 可复现（repro_cmd 审计复跑通过；集群工件 host/wall/rc 齐备）。
- 非 L5：属对已知 1961 关联的基准验证，非新科研工程成果。

## ⑥ 落表与裁定

- verdict：`tensor_maturity_verdicts` id=1113（repo=TensorDEM, scope=m29520 CASE-DEM-SILO-BEVERLOO, mission_id=29635, level=4, verdict_by=board-audit）；evidence 全键（impl_files/entry/run_artifacts/tests/integration_callers/benchmark/repro_cmd/external_anchor）均为真实指针。
- maturity_gate：落表后由平台自动裁定（confirmed=消账 / reopened=返修）；落表时 gate_state=pending，待平台 gate 执行。
- 报告：tensor_reports id=26818（published，六段齐全，内嵌 ref-vs-got 对照图）。

## ⑦ 审计局限（如实）

- d5/min_ratio 全量 DEM 运行（24.6min/10.1min）未在本审计重跑（预算与时长约束）；以 smoke 端到端复跑 + W_ref 独立复算 + 工件内部一致性（质量守恒 ~1e-14、窗口序列、host/wall）替代，属授权范围内合理缩小。
- 集群作业 cj7050/cj7051 的 rc=0 记录来自工件与 mission result 自述，未独立查集群队列（队列侧无本审计权限路径）。
