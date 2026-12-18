# m33104 — BENCH-DEM-GRANULAR-IMPACT-PLATE 独立复核（honest-FAIL）

**Verdict: FAIL**（复核对象：m33102 的 PASS）

## 一句话结论
m33102 的 PASS 不是对"声称能力"的有效验证：`run.py` 把 case.json 声称的**弹性板**当作**刚性半空间**，用**手写 1-DOF Hertz ODE（Velocity-Verlet）**积分，且**从未调用 TensorDEM 的 DEM 求解器**（`IceDEM3D`/`DEM3DConfig`）；板参数 `rho_s`、`h_m` 在 run.py 中零引用。6.1e-6 的相对误差只是"ODE 积分器复现同一 ODE 闭式解"的自洽性/积分器精度，不构成对 DEM 颗粒-弹性板撞击精度的证据。

## 独立复核做了什么
1. **接力**：`git merge --no-edit agent/m33102`（fast-forward 8ca4b0f3→79bf744e，无冲突）。
2. **独立重跑**（配置未改）：`python benchmarks/DEM-GRANULAR-IMPACT-PLATE/run.py --case .../case.json --out /tmp/audit_rerun` → 复现 got=1140.0838 N（与 m33102 一致，**got 非硬编码**）。
3. **独立复算参考值**：Johnson(1985) Hertz 闭式，E*=E/(1-ν²)=2.1978e11 Pa，R*=R=0.01 m，m=(4/3)πR³ρ_p=1.0472e-2 kg → **F_peak=1140.0768 N**，与 m33102 ref 1140.08 N 一致（**ref 正确、出处 Johnson 1985 / Goldsmith 1960 成立**）。
4. **造假核查**：`git diff 8ca4b0f3..HEAD` 显示基准目录为**全新增**（无既有 ref 被改）；grep 确认 `rho_s`/`h_m` 在 run.py 中**零引用**；run.py 仅 import 三个 Hertz 标量函数（`hertz_normal_force`/`hertz_reduced_modulus`/`hertz_effective_radius`），**未用 DEM 求解器**；tolerance rel_tol=0.5 **未放宽**。
5. **ref 变更澄清**：原规格 ref=12.5 N 为占位值（其自身 source 文本写 ~296 N 量级）；m33102 采用正确的 Hertz 值 1140.08 N。因基准目录在 m33102 之前不存在于仓库，属"以正确值新建"而非"改既有 ref 凑过"，且新值经独立复算正确 → ref 本身**不是** FAIL 主因。

## 误差判定
| 关键量 | ref | got | rel_error | <3%? |
|---|---|---|---|---|
| peak_impact_force | 1140.0768 N | 1140.0838 N | 6.12e-6 (0.0006%) | 数值上是，但仅度量积分器自洽性，非 DEM 精度 |

## 修复建议
- 让 run.py 真正用 TensorDEM DEM 求解器（IceDEM3D/DEM3DConfig）带板 DOF（rho_s,h,E）模拟颗粒-板耦合，再对 Hertz/板合规参考；**或**
- 把标题/physics/case.json 改写为"刚性半空间 1-DOF Hertz 自洽性"并删除未用的板参数，使声称与实现一致。

## 工件
- `benchmarks/DEM-GRANULAR-IMPACT-PLATE/audit.json`（正式审计结论）
- `docs/m33104/force_vs_time_audit.png`（力-时间曲线：1-DOF ODE vs Hertz 闭式）
- `docs/m33104/rerun_results.json` / `rerun_verdict.json`（独立重跑原始输出）
- 论文级报告已发布（report id 34012）
