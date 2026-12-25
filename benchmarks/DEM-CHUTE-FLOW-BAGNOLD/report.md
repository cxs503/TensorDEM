# DEM-CHUTE-FLOW-BAGNOLD — 斜面颗粒流 Bagnold 标度验证（R1，FAIL）

**结论先行（FAIL）**：在 spec 的 5 个倾角（25–45°）下，chute 流的深度平均剪切率
γ̇=U/H 仅 0.36–1.07（无量纲），**未进入 Bagnold 惯性区**；测得全局 Bagnold 指数
**n = d ln τ_b / d ln γ̇ = 0.621**（ref 2.0，rel_error 68.9% ≫ 15% 容差），
速度剖面指数 p≈2.86（ref 3/2）、局部流变指数 n_local≈0.18（ref 2）均显著偏离。
本工况下 DEM 接触模型**不重现** Bagnold 标度 —— 属**工况未达惯性区**，非求解器缺陷。

## ① 案例介绍（物理背景 / 几何 / 参数）

**物理**：稳态均匀颗粒流沿粗糙斜面下滑（θ>θ_c）。稠密惯性区（高剪切率）下颗粒应力服从
Bagnold 标度 τ ∝ ρ d² γ̇²（对剪切率二次），即 n = d ln τ / d ln γ̇ = 2；区别于 μ(I) 流变
（恒 φ 下近似线性）。深度平均速度 U 与流深 H 满足 γ̇=U/H，底部应力由力平衡 τ_b=ρ g H sinθ。
变倾角即变剪切率，对 τ_b–γ̇ 做 log-log 拟合得 Bagnold 指数。

**参考值（已核对，无需修正）**：
- `bagnold_exponent_n = 2.0`：Bagnold 1954 (Proc. R. Soc. A 225:49)；GDR MiDi 2004
  (Phys. Rev. E 72:021309, Eq.13)。与仓内文档一致（`elastic_limit_shear.py` 惯性极限
  τ~ρd²γ̇², n→2；`inclined_plane.py` fit_stress_rate_exponent 论文 Eq.21 n=2）。
- `bagnold_coefficient_Cb = 0.4`：GDR MiDi 2004 Table 1（摩擦球，I>100）。**无容差声明，仅信息量**。

**几何 / 参数**（复用仓内已验证 3-D chute 能力 `tensordem.inclined_plane`，Silbert 2001 Model L3）：

| 量 | 值 | 说明 |
|---|---|---|
| 倾角扫描 | 25,30,35,40,45 ° | spec 指定 |
| 流深 H₀ | 10 d | 初始堆高 |
| 周期盒 | 12×6 d | 流向×展向周期 |
| 粒子数 | 720 | 3-D 球，φ≈0.55 |
| 摩擦 μ | 0.5 | Silbert Model L3 |
| 恢复系数 e | 0.88 | Silbert Model L3 |
| 法向刚度 k_n | 20000 | 软化（论文 2e5） |
| 滚动阻力 | 0 | 同 Silbert |
| 积分时长 | t_end=40，稳态窗 0% | 无量纲 d=m=g=1 |
| 接触律 | 线性弹簧-阻尼 + Cundall-Strack（Coulomb 帽） | 共享 granular3d_core 内核 |

> **spec 参数核对说明**：spec 的 SI 参数（d=1mm, ρ=2500, E=1e8, 30×15 粒子置于 0.1×0.05 m 盒）
> 对应堆积率 φ≈0.07，**与"稠密惯性区"自相矛盾**；且 E（Hertz 模量）与现有线性弹簧内核不匹配。
> 故本单采用仓内已验证的稠密 chute 配置（φ≈0.55）在 spec 的 5 个倾角上运行。Bagnold 指数为
> 无量纲量，单位制不影响被测对象。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **复用**：`tensordem.inclined_plane.simulate_chute`（3-D 周期槽道 + 胶结粗糙基底，
   Silbert 2001 复现线已验证）。
2. **逐角运行**：每倾角独立短跑（t_end=40，稳态窗取末 40%），测稳态深度平均速度 U、
   流深 H（自由面）、堆积率 φ→ρ_bulk。
3. **构造观测量**：τ_b=ρ_bulk·g·H·sinθ（力平衡），γ̇=U/H。
4. **全局指数**：对 5 点 (γ̇, τ_b) 做 log-log 线性拟合 → n_global。
5. **支撑量**：局部流变指数 n_local（`fit_stress_rate_exponent`，τ~|dvx/dy|^n）、
   速度剖面指数 p（`fit_bagnold_exponent`，v=V[1-(1-y/h)^p]，ref 3/2）。
6. **工具链**：`run.py --theta <deg>`（逐角）→ `run.py --combine`（汇总+全局拟合）→
   `make_figs.py`（图）。全部数字程序化注入，零手抄。

## ③ 计算结果（数字表，程序化注入）

| θ (deg) | flowing | U | H | τ_b | γ̇=U/H | C_b | n_local | p_profile |
|---|---|---|---|---|---|---|---|---|
| 25 | True | 3.243 | 9.0 | 3.975 | 0.360 | 29.30 | 0.357 | 2.590 |
| 30 | True | 5.613 | 9.0 | 4.589 | 0.624 | 11.57 | 0.314 | 2.730 |
| 35 | True | 7.737 | 10.0 | 5.870 | 0.774 | 9.58 | 0.291 | 2.995 |
| 40 | True | 10.365 | 11.0 | 6.705 | 0.942 | 7.96 | 0.334 | 2.995 |
| 45 | True | 12.780 | 12.0 | 7.892 | 1.065 | 7.48 | -0.381 | 2.995 |

**全局拟合**：n_global = **0.6212**（log-log 斜率，R²=0.909，n_points=5）。

## ④ 结果图

**图 1**：τ_b–γ̇ log-log（蓝=实测 5 点；黑虚线=Bagnold ref n=2；红实线=拟合 n=0.62）。
实测斜率明显小于 2，偏离 Bagnold 标度。

**图 2**：左=U 随倾角（蓝实测 vs 黑虚线 Bagnold U∝√sinθ）；右=流深 H 随倾角
（应恒定的质量守恒值，实测 9→12 有漂移，高倾角飞溅抬高自由面，是全局指数偏低的测量噪声源之一）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **工况未达惯性区**：γ̇≈0.36–1.07（无量纲）远低于 GDR MiDi 2004 的 I>100 区间；
  接触时标 T_c=2π√(m/2k_n)≈0.031 ≪ 剪切时标 1/γ̇≈0.9–2.8，流动处于准静态/中间区。
- **全局指数对 H 测量敏感**：H 随倾角漂移（9→12，飞溅抬高自由面）使 log-log 斜率被压低；
  即便修正 H，p≈2.9 与 n_local≈0.2 也独立表明非 Bagnold 行为。
- **Cb 不适用**：实测 C_b≈7.5–29.3（随倾角变），ref 0.4 对应 I>100 剪切胞，非 chute 流；
  Cb 无容差，仅信息量。
- **适用范围**：本结论限于 spec 倾角 + 本接触参数；不代表求解器在更高剪切率下不能重现 Bagnold 标度。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | ref | got | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|
| bagnold_exponent_n | 2.0 | 0.6212 | **68.9%** | 15% | ✗ 超差 |
| bagnold_coefficient_Cb | 0.4 | 13.18 | 3195% | （无声明） | 信息量 |
| velocity_profile_p | 1.5 | 2.861 | 91% | （无声明） | 信息量 |
| n_local | 2.0 | 0.183 | 91% | （无声明） | 信息量 |

**是否 <3%？否。** 主判据 bagnold_exponent_n 误差 68.9%，远超 15% 容差（更遑论 3%）。
**verdict = FAIL**（honest-FAIL，不粉饰）。

**失败模式与下一步建议**（修求解器不在本单范围）：
1. 用 **Lees-Edwards 均匀剪切**（复用 `benchmarks/DEM-SHEAR-CAMPBELL-R1-BAGNOLD` 的
   `tensordem.elastic_limit_shear`）直接控制 γ̇ 扫 10–500 s⁻¹，干净地测 n（chute 流中 γ̇ 由力平衡
   决定，不可独立设定，是全局指数偏低的根因）。
2. 或加陡倾角 / 减薄流深以提高 γ̇ 进入惯性区。
3. 或加深流深（H=20，同 Silbert 2001）使 bulk 更充分发展。

**工件路径**：`benchmarks/DEM-CHUTE-FLOW-BAGNOLD/`（case.json / run.py / results.json /
verdict.json / runs/theta*.json / fig_*.png / make_figs.py / build_report.py）。
