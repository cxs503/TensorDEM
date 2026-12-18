# DEM-CLUMP-REPOSE-ANGLE — benchmark verification report (m33211 / R3)

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：非球形颗粒（多球 clump 近似）在粗糙水平面上自然堆积形成料堆，其休止角（repose angle）是颗粒形状效应的宏观表征。本案例对比 3-卫星 clump（1 中心球 + 3 卫星球）与等体积球形基线的休止角，并对照 Ai et al. (2011) 的 clump 文献带（25–35°）与 Luding (2008) 的球形基线（20–24°）。

**几何**（先验证 Cb/L/B 类几何量）：
- clump：1 中心球 R=0.01 m + 3 卫星球 R=0.005 m，卫星距中心 0.015 m（与中心球相切）。
  - 体积 5.749421e-06 m³
  - 质量 0.015236 kg（ρ=2650 kg/m³）
  - 长径比 1.00（各向同性十字形），包围半径 0.02377 m
- 球形基线：等体积球 R=0.01111 m（体积匹配相对误差 7.37e-16）

**参数表**（case.json 机器入表）：

| 参数 | 值 | 单位 |
|---|---|---|
| 密度 ρ | 2650 | kg/m³ |
| 重力 g | 9.81 | m/s² |
| 颗粒数 | 72（目标 500，占比 14.4%） | - |
| 法向刚度 kn | 1.0e6 | N/m |
| 滑动摩擦 μ | 0.4 | - |
| 平面摩擦 μ_floor | 0.5 | - |
| 滚动阻力 μ_roll | 0.2 | - |
| 法向阻尼 ζ | 0.5 | - |
| 时间步 dt | 1.0e-5 | s |
| 释放高度（盒心） | 0.25 | m |

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

复用 TensorDEM 现有 clump 引擎（`tensordem.particle.clump_dem.lifted_box_repose` + `measure_repose_angle`），不另起炉灶。流程：

1. **几何验证**：`ClumpParticle` 构造 3-卫星 clump，核对体积/质量/长径比/包围半径；`equal_volume_sphere` 构造等体积球形基线。
2. **lifted-box repose 协议**（R3 标准协议）：在固定尺寸盒内（box_half_x=0.15 m, slab_half_y=0.0625 m, fill_height=0.15 m）排布颗粒并静息 settle_steps=2000；以 0.30 m/s 速度提升侧壁（lift_steps=10000），让物料自然流出形成料堆；静息门控 tail_steps=15000（mean_speed≤0.01 m/s）。
3. **R3 floor-width 修复**：`heap_case` 自动将地板半宽设为 `max(floor_half_x, box_half_x+0.05)`，防止边缘颗粒掉出地板（z<0）导致测量失真。
4. **休止角测量**：`measure_repose_angle` 对 (|x|, z) 点云上包络做最小二乘拟合（主估计量 angle_profile_deg）。
5. **对照与判定**：rel_error = |got−ref|/|ref|，全部 ≤ rel_tol=0.2 且数值稳定（能量残差 <5x、max_speed <1 m/s）才判 PASS。

工具链：Python 3.11 + numpy + scipy；重计算经 cluster_queue 递交（cj12226，4 核）。

## 3. 计算结果（数字表，程序化注入零手抄）

| 量 | TensorDEM | 参考 | rel_error | 判定 |
|---|---|---|---|---|
| clump 休止角 | 0.2909° | 30°（Ai 2011） | 0.9903 | FAIL |
| 球形基线休止角 | 0.000015° | 22°（Luding 2008） | 1.0000 | FAIL |

（数字由 results.json / verdict.json 程序化注入，零手抄。）

## 4. 结果图

- `fig_repose_comparison.png`：实测休止角 vs 文献带（25–35° / 20–24°）与参考值（30°/22°）的柱状对比。
- `fig_pile_shape.png`：料堆形态（peak height vs max radius），clump 呈扁平扩散盘状，球形基线呈高柱状。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

1. **R3 floor-width 缺陷已修复**：初版 `heap_case` 默认 floor_half_x=0.10 m，当 box_half_x=0.15 m 时边缘颗粒掉出地板（z<0），导致测量出 54.7° 虚假陡柱。R3 修复后所有颗粒 z≥0，测量恢复真实平坦料堆。
2. **μ_roll=0.2 的物理上限**：单颗粒滚动天花板为 arctan(0.2)=11.3°。实测 clump 休止角 0.29°、球形基线 0.00°，均为平坦料堆。该参数组合无法复现 Ai et al. (2011) 的 25–35° clump 文献带；要达到该带需 μ_roll≥0.5 或采用点源倾倒形成清洁圆锥。
3. **静息门控关键性**：GAP-DEM-CLUMP round2 已证实在流动料堆上测量会引入 ~27% 误差；本 run 采用静息门控（mean_speed≤0.01 m/s），避免该伪影。
4. **适用范围**：本结果仅适用于各向同性十字形 clump（AR=1.0）与上述接触参数；细长 clump（AR>1.5）的休止角需另行标定。

## 6. 误差判定

- 关键量（clump 休止角）vs 基准（30°）：rel_error = 0.9903，**FAIL**（≤20% 容差）。
- 球形基线 vs 基准（22°）：rel_error = 1.0000，**FAIL**。
- 显式回答「是否<3%」：**否**（本案例容差为 20%，3% 为更严判据；实测 0.29° 距 30° 误差 99.0%，远超 3%）。

---
*报告生成时间：2026-12-18T13:42:50.040128 | 数据来源：benchmarks/DEM-CLUMP-REPOSE-ANGLE/results.json, verdict.json*
