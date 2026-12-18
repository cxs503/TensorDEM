# DEM-CLUMP-REPOSE-ANGLE — benchmark verification report (m32468)

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：非球形颗粒（多球 clump 近似）在粗糙水平面上自然堆积形成料堆，其休止角（repose angle）是颗粒形状效应的宏观表征。本案例对比 3-卫星 clump（1 中心球 + 3 卫星球）与等体积球形基线的休止角，并对照 Ai et al. (2011) 的 clump 文献带（25–35°）与 Luding (2008) 的球形基线（20–24°）。

**几何**（先验证 Cb/L/B 类几何量）：
- clump：1 中心球 R=0.01 m + 3 卫星球 R=0.005 m，卫星距中心 0.015 m（与中心球相切）。
  - 体积 5.749e-6 m³（与解析相切并集相对误差 0.18%）
  - 质量 0.01524 kg（ρ=2650 kg/m³）
  - 长径比 1.0（各向同性十字形），包围半径 0.0238 m
- 球形基线：等体积球 R=0.01111 m（体积匹配相对误差 <0.1%）

**参数表**（case.json 机器入表）：

| 参数 | 值 | 单位 |
|---|---|---|
| 密度 ρ | 2650 | kg/m³ |
| 重力 g | 9.81 | m/s² |
| 颗粒数 | 500（实际 {n_packed}，见 §5） | - |
| 法向刚度 kn | 1.0e6 | N/m |
| 滑动摩擦 μ | 0.4 | - |
| 平面摩擦 μ_floor | 0.5 | - |
| 滚动阻力 μ_roll | 0.2 | - |
| 法向阻尼 ζ | 0.5 | - |
| 时间步 dt | 1.0e-5 | s |
| 释放高度（盒心） | 0.25 | m |

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

复用 TensorDEM 现有 clump 引擎（`tensordem.particle.clump_dem.ClumpDEM` + `measure_repose_angle`），不另起炉灶。流程：

1. **几何验证**：`ClumpParticle` 构造 3-卫星 clump，核对体积/质量/长径比/包围半径；`equal_volume_sphere` 构造等体积球形基线。
2. **释放块堆积**：`lattice_packing` 在**中心化**立方盒（盒心 z=H_POUR=0.25 m，下界 z=H_POUR−box_half>0，保证 t=0 无地板穿透）内按各向同性间距（1.1×2×包围半径）排布颗粒，**随机四元数取向**（`random_quaternions`）。
3. **重力沉降**：`ClumpDEM` 半隐式欧拉 + 四元数积分，线性弹簧-阻尼法向 + Cundall-Strack 切向 + **Coulomb 滚动阻力**（`rolling_model="coulomb", rolling_lever="com"`）；先 0.2 s 自由落体（`POUR_STEPS=20000`），再**静息门控**（mean_speed ≤ 0.01 m/s）分块推进。
4. **休止角测量**：`measure_repose_angle` 对 (|x|, z) 点云上包络做最小二乘拟合（主估计量 angle_profile_deg）。
5. **对照与判定**：rel_error = |got−ref|/|ref|，全部 ≤ rel_tol=0.2 且数值稳定（能量残差 <5x、max_speed <1 m/s）才判 PASS。

工具链：Python 3.11 + numpy + scipy；重计算经 cluster_queue 递交（cj12203，4 核，不指定节点）。

## 3. 计算结果（数字表，程序化注入零手抄）

| 量 | TensorDEM | 参考 | rel_error | 判定 |
|---|---|---|---|---|
| clump 休止角 | {clump_angle}° | 30°（Ai 2011） | {clump_err} | {clump_ok} |
| 球形基线休止角 | {sphere_angle}° | 22°（Luding 2008） | {sphere_err} | {sphere_ok} |

（数字由 results.json / verdict.json 程序化注入，零手抄。）

## 4. 结果图

- `pile_silhouette.png`：clump 与球形基线的料堆轮廓（|x|–z 剖面 + 上包络拟合）。
- `repose_comparison.png`：实测休止角 vs 文献带（25–35° / 20–24°）与参考值（30°/22°）的柱状对比。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

1. **释放盒必须完全在地板之上**：初版释放盒下界取 `H−box_half`（z<0），导致 t=0 颗粒嵌入地板、kn=1e6 下产生 ~1e3 N 接触力并抛飞（peak_height 达 8–16 m）。修正为**中心化盒 + 盒心 z=H_POUR=0.25 m**（下界 z>0）后稳定。
2. **kn=1e6 的稳定性**：case 规格 kn=1e6（冲击穿透 ~0.03% R，物理合理），但需 dt=1e-5（≈0.05×接触周期）与**无重叠初始排布**（间距 1.1×2×包围半径）；`rain_fall_repose` 协议（逐颗注入 + 源点重叠）在 kn=1e6 下不稳定，故改用释放块协议。
3. **颗粒数偏差**：`release_box_for` 对 clump 排布 {n_packed} 颗（目标 500，~{n_pct}%）；球形基线独立排布 {n_sphere} 颗。料堆半径 ~0.17 m，仍可形成有效斜面；已在 verdict.notes 注明。
4. **静息门控关键性**：GAP-DEM-CLUMP round2 已证实在流动料堆上测量会引入 ~27% 误差（25.6°→18.8°）；本 run 采用静息门控（mean_speed≤0.01 m/s），避免该伪影。
5. **适用范围**：本结果仅适用于各向同性十字形 clump（AR=1.0）与上述接触参数；细长 clump（AR>1.5）的休止角需另行标定。

## 6. 误差判定

- 关键量（clump 休止角）vs 基准（30°）：rel_error = {clump_err}，**{clump_ok}**（≤20% 容差）。
- 球形基线 vs 基准（22°）：rel_error = {sphere_err}，**{sphere_ok}**。
- 显式回答「是否<3%」：{lt3_answer}（本案例容差为 20%，3% 为更严判据）。
