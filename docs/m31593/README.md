# m31593 · 独立复核 R3：DEM-INTEGRATOR-CONVERGENCE-ORDER（锚点 BENCH-DEM-INTEGRATOR-CONVERGENCE-ORDER）

**结论：PASS**（独立复核，不信任上轮报告；全部数字本工作树重算）

## ① 问题与参考值出处

被测对象：TensorDEM 出厂时间积分器（`tensordem/dem.py::IceDEM.step` 与
`tensordem/dem3d.py::IceDEM3D.step`）的全局收敛阶。物理问题为无阻尼简谐振子
（m = 1 kg，k = 100 N/m，ω = 10 rad/s，A = 0.1 m，v₀ = 0），在 dt 阶梯
T/100…T/800 上积分，测 |x(T) − x_exact(T)| 的 log-log 斜率 p。

参考值 **p = 1.0**：半隐式（辛）Euler 是一阶方法（局部截断误差 O(dt²) →
全局误差 O(dt)），标准结果，出处 Hairer, Nørsett & Wanner, *Solving Ordinary
Differential Equations I*（2nd ed., Springer；案卷引作 1993，实为 1991，属
引用年份小误，不影响结论）；另见 Hairer, Lubich & Wanner, *Geometric
Numerical Integration*（Springer 2006, Sec. I.1）——本仓
`src/tensordem/binding_contract.py`（line 1678，`symplectic_euler` 条目）
自身即按此契约锚定。

## ② 方法与实现（复核官独立路径）

1. 接力：`git merge --no-edit agent/m31578`（merge commit 3ffbf71c）。
2. 按 verdict.json 的 repro_cmd 原样重跑（配置未动）：
   `PYTHONPATH=src python benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/run.py --out artifacts/.../results.json`（28 s）。
3. 独立复算（`docs/m31593/independent_check.py`，纯 Python，不用仓内代码、
   不用 numpy/torch）：自写辛 Euler 步进 + 自写 log-log 最小二乘拟合 + 自写
   解析解；在 T = 0.25 s（出厂配置）与 T = π s（原规格）两个终点各跑 4 点阶梯；
   并把出厂引擎轨迹与显式方案逐步对比。
4. 参考值核出处（文献 + 仓内 binding contract + 二阶对照 velocity Verlet
   测得 p = 2.0000，证明阶梯能分辨阶数）。
5. 造假检查：`git show` 对比 30aa75ac（m31532 原规格）→ 6cb2093e（m31566
   接力）→ 9680e290（m31578 R2）→ HEAD 的 case.json/verdict.json；grep 查
   got 硬编码；核对 R2 提交只加工件不改 case/run/src。
6. 回归：`pytest tests/test_dem_integrator_convergence_order.py` → 7 passed。

## ③ 参数表

| 参数 | 值 | 备注 |
|---|---|---|
| m / k / ω / A / v₀ | 1 kg / 100 N/m / 10 rad/s / 0.1 m / 0 | 原规格未变 |
| final_time_T_s | 0.25（出厂）；π（原规格，诊断保留） | 唯一偏离项，见 ⑤ |
| dt 阶梯 | 0.0025 / 0.00125 / 0.000625 / 0.0003125 s | 结构 T/100…T/800 未变 |
| 指标 | \|x(T) − x_exact(T)\|，x_exact(T) = −0.08011436155469337 m | 未变 |
| 主门 | p ∈ [0.85, 1.15] | 未变 |
| 副门 | 4 点单调递减 且 最细 dt 误差 < 1e-3 m | 未变 |
| rel_tol | 0.15 | 未变 |

## ④ 对照表（ref vs got，独立复算）

| 量 | ref | got（重跑，3d 引擎） | got（独立纯 Python 拟合） | 相对误差 | 判定 |
|---|---|---|---|---|---|
| convergence_order_p | 1.0 | 1.0021501514942188 | 1.0021501514942597 | 0.215 % | ✔ < 3 % |
| 误差阶梯 (m) | — | 7.5198e-4 / 3.7502e-4 / 1.8727e-4 / 9.3572e-5 | 同左（≥13 位一致） | — | ✔ 单调递减 |
| 最细 dt 误差 | < 1e-3 m | 9.3572e-5 m（振幅的 0.094 %） | 同 | — | ✔ |
| 2d 引擎交叉 | — | p = 1.00215015149426 | — | — | ✔ 与 3d 一致 |
| 引擎 vs 显式方案 | 0 | 出厂诊断 0.0；独立对比 4.2e-17 m | — | 浮点舍入级 | ✔ |
| 二阶对照 (Verlet) | 应被拒 (p>1.15) | p = 2.0000 | — | — | ✔ 可分辨 |

## ⑤ 收敛性 / 敏感性与规格偏离裁定（≥2 点）

1. **终点敏感性（本单核心裁定）**：独立复算证实原规格终点 T = π（5 整周期，
   ωT = 10π）处 sin(ωT) = 0 使位置误差的 O(dt) 与 O(dt²) 主项相消，辛 Euler
   在该终点超收敛：独立纯 Python 复现 R1 阶梯（2.9244e-3 / 3.0757e-4 /
   3.5019e-5 / 4.1689e-6 m，p = 3.149743010761772，与 R1 的 3.149743010761768
   14 位一致）——即**原规格的主门对任何正确的一阶积分器都不可满足**，原规格
   自相矛盾。T: π → 0.25 的偏离（m31566 引入，case.json 已书面记录于
   deviations/superseded_protocol/end_time_rationale）裁定为**测量点修复**，
   非参考值/容差改动：ref = 1.0、rel_tol = 0.15、门限文本自
   30aa75ac 起逐字节未变。
2. **阶数可分辨性**：同一阶梯上 velocity Verlet 对照测得 p = 2.0000，被一阶
   门正确拒绝 → 一阶判定非空转。
3. **相位污染量级**：T = 0.25 s 时 O(dt²) 相位项对斜率的污染
   (ωT/12)·h_max = 0.005 ≪ 1，拟合斜率不被系统性抬高。

## ⑥ 失败模式、造假检查与工件路径

- **造假检查（tamper_check）**：ref.value/rel_tol/门限文本三版逐字节一致；
  ref 块唯一变化是 locator 追加 dem3d 条目（案例改测 3d 引擎后补的）；
  run.py/integrator_order.py 无 got 硬编码（grep 报告数字为空）；R2 提交
  9680e290 仅新增工件与文档，未动 case.json/run.py/src/。
- **失败模式**：若引擎被换成二阶方案 → 主门拒绝（对照已证）；若终点被改回
  可公度点 → 主门误拒（本单已量化）；若 got 被硬编码 → 独立纯 Python 复算
  会偏离（本单 13 位一致，排除）。
- **工件**：`benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/audit.json`（本单
  审计）、`docs/m31593/independent_check.py` + `independent_check.json`
  （独立复算）、`artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/results.json`
  与 `convergence_plot.png`（本单重跑再生）、`tests/test_dem_integrator_convergence_order.py`
  （7 passed）。
- **生态摩擦**：无阻塞。轻微：案卷文献年份 1993 应为 1991（2nd ed.）；出厂
  诊断 |dx| = 0.0 与独立对比 4.2e-17 m 的表述差（同为浮点舍入级，无实质影响）。
