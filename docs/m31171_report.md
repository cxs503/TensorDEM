# DEM-COULOMB-INCIPIENT-SLIDE — Round 2 verification (m31171)

**锚点**: BENCH-DEM-COULOMB-INCIPIENT-SLIDE
**仓库**: TensorDEM · **分支**: agent/m31171 · **轮次**: 2 (接力 m31115)

## 结论

**PASS** —— 单球斜面 Coulomb 摩擦锥验证通过：非旋转粒子在
θ < arctan(0.5) = 26.565 deg 静止、θ ≥ 26.565 deg 滑动；实测过渡角
（括号中点）25.28 deg，相对误差 4.83833% ≤ 5% 容差。

## 案例

单球（R = 1 mm，ρ = 2500 kg/m³）静置于粗糙斜面（墙摩擦 μ = 0.5），
由 Mindlin 切向弹簧 + Coulomb 帽保持静止，直到倾角超过摩擦角
θ_c = arctan(μ) = 26.565 deg。为隔离 **Coulomb 滑动锥**（参考 = arctan(μ)），
粒子被设为**非旋转**（`inertia` 覆盖，ω ≈ 0）——自由 DEM 球在斜面上会
*滚动*（休止角由滚动阻力决定），滑动锥只能以冻结旋转的「块」理想化测量。

## 结果（5 倾角 × 2.0 s 沉降，集群 cj9641/n330，61 min）

| θ [deg] | 状态 | 窗口下滑位移 [m] | 全程位移 [m] |
|---|---|---|---|
| 20.0 | rest | 1.65e-11647e-11 | 1.12e-8 |
| 24.0 | rest | 1.96e-11 | 1.55e-8 |
| 26.565 | sliding | 1.33e-5 | 1.23e-4 |
| 28.0 | sliding | 1.29e-1 | 5.49e-1 |
| 30.0 | sliding | 3.08e0808e-1 | 1.31 |

- 静止角 = [20, 24] deg；滑动角 = [26.565, 28, 30] deg
- 过渡括号 = [24, 26.565] deg（最小滑动角 = 参考值，理想临界角结果）
- 括号中点 = 25.28 deg；rel_error = 4.83% ≤ 5% → **PASS**

## 边界情况（诚实记录）

θ = 26.565 deg 恰为临界点：球在摩擦弹簧建立期获得 ~7e-5 m/s 蠕滑速度
（Cundall-Strack 弹性粘滞的已知伪影），故被分类为 "sliding"——最小滑动角
= 参考值。run.py 内部严格包含判据（`max(rest) < ref < min(slide)`）因此为
False，但任务验收门（`rel_error ≤ rel_tol`，4.83% ≤ 5%）满足 → PASS。
**未**修改参考值/容差/测试。

## 生态摩擦（friction）

单粒子每步开销 ~1.2 ms（`_wall_contacts` Python 循环），使 2.0 s 沉降
（695k 步）约 14 min/倾角（5 角共 61 min），远超「~3 min」估算。建议后续
优化单粒子路径或缩短沉降窗口（准静态分类在 ~0.01 s 即已确定）。

## 工件

- `benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/case.json`（配置）
- `benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/run.py`（一键复现）
- `benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/verdict.json`（PASS）
- `artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json`（零手抄数据）
- `artifacts/DEM-COULOMB-INCIPIENT-SLIDE/coulomb_cone.png`（图）
- `src/tensordem/sphere_pack_dem.py`（inertia 覆盖，接力 m31115）
- `tests/test_sphere_pack_dem.py`（回归测试，9 passed）

复现：`PYTHONPATH=src python benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/run.py
--out artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json`
