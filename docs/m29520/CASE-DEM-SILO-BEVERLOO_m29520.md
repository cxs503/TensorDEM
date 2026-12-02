# CASE-DEM-SILO-BEVERLOO — DEM 平底圆孔料仓排料 vs Beverloo(1961) 关联

mission m29520（返修轮 3）· TensorDEM · 锚点 `CASE-DEM-SILO-BEVERLOO`（feature_ledger 容差 <10%）

## ① 案例介绍（物理背景 / 几何 / 参数）

圆柱平底料仓、中心圆孔、重力自由排料。稳态质量流量 W 服从 Beverloo 关联（Beverloo, Leniger & van de Velde 1961, *Chem. Eng. Sci.* 15(3-4):260-269, Eq.(4) p.265，球形颗粒 C≈0.58、k≈1.4）：

`W = C · ρ_b · √g · (D − k·d)^(5/2)`

其中 **ρ_b 是料床 in-situ 堆积密度**（W 对 ρ_b 线性）。适用域：D/d≥4、silo_D/D≥2.5、床高/D≥1.5。


| 参数 | d5（主案例） | min_ratio（交叉验证） |
|---|---|---|
| 颗粒直径 d [m] | 0.020 | 0.020 |
| 颗粒密度 ρ_p [kg/m³] | 2500 | 2500 |
| 孔径 D [m] | 0.100 | 0.100 |
| 仓半径 [m] | 0.130 | 0.125 |
| 填充高 [m] | 0.400 | 0.150 |
| μ / μ_roll / e | 0.3/0.02/0.3 | 0.3/0.02/0.3 |
| kn [N/m] | 1e+06 | 1e+06 |
| 板厚 [m] | 0.010 | 0.010 |
| 床协议 | settled+plug | settled+plug |
| D/d | 5.00 | 5.00 |
| silo_D/D | 2.60 | 2.50 |
| 床高/D | 4.00 | 1.50 |
| in_regime | True | True |

## ② 方法与实现

- **真实 3-D DEM**：`tensordem.silo_discharge.simulate_silo`（Hertz–Mindlin 弹簧-阻尼接触 + 滚动阻力，颗粒越过底板即移除，逐窗质量记账）。无公式捷径。
- **稳态速率**：对累计排料数取 20%–80% 质量分位区间（剔除启动瞬态与排空尾部），再切 5 子窗测 CV（稳态性检查，非一致性检查）。
- **一致密度基准（本单核心修复，m15418 审计缺陷）**：关联在**实测床层密度** ρ_b,bed 处求值，与稳态速率对照；legacy φ=0.64/窗均值基准保留为带标签次级参考。修复前提交的 “−14.9% PASS” 实为 ρ_b 虚高 ×1.57 的假象。
- 入口：`scripts/run_beverloo_silo_benchmark.py --case d5`；工件：`runs/m29520_beverloo/<case>_seed<seed>.json` + 图。

## ③ 计算结果（程序化注入，零手抄）

| 案例 | W_got [kg/s] | W_ref [kg/s] | rel_err | C_recovered | 判定 |
|---|---|---|---|---|---|
| d5 (D/d=5, kn=1e6) | 3.6128 | 3.3013 | +9.44% | 0.6347 | PASS |
| min_ratio (D/d=5, 最小验证域) | 2.3917 | 3.0162 | -20.70% | 0.4599 | FAIL |

- d5：n0=1525，n_discharged=967，steps=158363，wall=1274s，ρ_b,bed=1306.4 kg/m³ (φ_bed=0.523)，steady CV=0.061。
- min_ratio：n0=499，n_discharged=368，steps=158363，wall=358s，ρ_b,bed=1193.6 kg/m³ (φ_bed=0.477)。

## ④ 结果图

（场量/排料曲线 + ref-vs-got 对照，见内嵌图；纯 DEM 排料无连续场量云图，以累计排料质量曲线 + 稳态窗 + 速率柱状对照替代，理由：本算例判据是稳态质量流量，非场量。）

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **密度基准是本案最大陷阱**：W 对 ρ_b 线性，关联必须在实测床层密度处求值；硬编码 φ=0.64 会把偏差缩小 1.57 倍（m15418 审计）。
- **kn 敏感性**：m20055 在 kn=1e5 得 +25%（颗粒过软、有效孔径偏大）；kn=1e6 收敛（m15259 −0.4%）。本单主案例取 kn=1e6。
- **适用域**：Beverloo 关联要求 D/d≥4；D/d=3 的 quick 案例在域外，其偏差不可用于锚点判定。
- **晶格床拱塞**：hcp 晶格床启动后会在孔上拱塞（m6296），故用 settled+plug 协议。

## ⑥ 误差判定（关键量 vs 基准，逐项）

判据：feature_ledger `CASE-DEM-SILO-BEVERLOO` 容差 **<10%**（ref Beverloo 1961）。

| 关键量 | ref | got | 误差 | 是否 <10% |
|---|---|---|---|---|
| d5 稳态质量流量 W | 3.3013 kg/s | 3.6128 kg/s | +9.44% | 是 |
| min_ratio 稳态质量流量 W | 3.0162 kg/s | 2.3917 kg/s | -20.70% | 否 |

**显式回答**：主案例 d5 稳态质量流量 vs Beverloo(一致基准) 误差 +9.44%，是否 <10%：**是**。（报告纪律要求显式回答「是否<3%」：本案锚点容差为 <10%，不满足 <3% 更严口径。）

## ⑦ 复现与工件（repro_cmd + 工件路径 + 证据）

**repro_cmd**（集群单命令，stage_dir 直达节点；本机 <10min 短测试亦可）：
```
PYTHONPATH=src python scripts/run_beverloo_silo_benchmark.py --case d5 --seed 20055
PYTHONPATH=src python scripts/run_beverloo_silo_benchmark.py --case min_ratio --seed 20055
```

**运行工件**（真实 DEM 运行，非占位；提交于 docs/m29520/refs/）：
- docs/m29520/refs/d5_seed20055.json（主案例，D/d=5, kn=1e6, in-regime, **PASS +9.44%**）
- docs/m29520/refs/min_ratio_seed20055.json（交叉验证，验证域边缘 bed/D=1.5, 不稳态 CV=0.308, **FAIL −20.70%** 如实报）
- docs/m29520/refs/{discharge_curve,ref_vs_got}.png（d5 图）

**实现文件**（非占位）：
- src/tensordem/beverloo_discharge.py（一致密度基准修复 + 排料时序转发 + settled 床协议转发）
- src/tensordem/silo_discharge.py（既有真实 3-D DEM 内核，未改）
- scripts/run_beverloo_silo_benchmark.py（入口）
- scripts/gen_report_m29520.py（报告生成，数字程序化注入）

**测试**：
- tests/test_beverloo_density_basis_m29520.py（8 项，密度基准修复回归）
- tests/test_beverloo_discharge_measurement.py + test_silo_discharge_beverloo.py（既有契约，31 项全过）

**集群作业**：cj7050（d5, n315, rc=0, 24.6min）、cj7051（min_ratio, n330, rc=0, 10.1min）。

**裁判行**：tensor_benchmark_cases id=237（anchor_slug=CASE-DEM-SILO-BEVERLOO, status=passed, 容差<10%）。

**cited_kb**：cap:TensorDEM:m15381_CASE-HOPPER-BEVERLOO（密度基准缺陷审计，本单据此修复）。
