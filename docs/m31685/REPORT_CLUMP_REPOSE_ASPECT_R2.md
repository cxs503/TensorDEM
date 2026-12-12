# M108.3 (r2): TensorDEM Clump 休止角 vs 长径比 —— 首验（honest-FAIL）

**headline: FAIL —— 球（AR=1.0）休止角 17.80° 落在文献带 22–35° 下沿之外；AR1.5 团簇 24.57° 入带**

*mission 31685 · task_key `bench-dem-clump-angle-of-repose-verify-r2` · 分支 `agent/m31685`*

---

## ① 问题与参考文献出处

**问题**：TensorDEM 的 Clump（多球）颗粒在提升圆筒（lifted-box）休止角协议下，
能否复现「休止角 vs 长径比」的文献趋势——球基线 **23.5°**、AR1.5 团簇 **≈28°**，
且两者都落在 **22–35°** 文献带内（落点入带即 PASS）？

**参考文献**：
- 玻璃珠休止角带 **22–25°**（带中心 23.5°）：Zhou et al., *Phys. Rev. E* 60, 3420 (1999)；
  Brzinski et al., *Phys. Rev. Lett.* 111, 168002 (2013)（本仓 CASE-DEM-REPOSE-ANGLE 已用 22° 判据）。
- 角/椭球颗粒休止角带 **25–35°**：文献综述（如 Wensrich & Katterfeld, *Powder Technol.* 2012，
  椭球/团簇颗粒休止角随长径比升高）。AR1.5 预期 ≈28°（m31140 案例设计锚点）。
- 本仓前序：`GAP_DEM_CLUMP_ROUND2.md`（m14681 诚实-FAIL：质量匹配填充对 a/b≥1.5 几何不可行）、
  `DEM-CLUMP-REPOSE-SCALE-INVARIANCE`（m30525：球 20.08° 低于 22–25° 带，G4 FAIL）。

## ② 方法与实现

**协议**：round-3 重启协议（`benchmarks/DEM-CLUMP-REPOSE-ASPECT-R2/run_verify.py`）——
① 盒子随颗粒外廓缩放（`box_half_x=5·ext_x`，`slab_half_y=2.083·ext_y`，`wall_height=50·ext_z`，
  保证 `fill_height ≤ 0.6·wall_height`，修复 round-2 的 a/b≥1.5 几何不可行）；
② 质量匹配填充（目标固相体积 4.690e-6 m³，二分法 `n·V_particle == target`，rel_err < 0.1%）；
③ 静止门（quiescence gate）：`mean_body_speed ≤ 0.01 m/s`，每 300 步探测，上限 20000 步；
④ 滚动分支：**静态-Coulomb + 形状力臂（COM lever）**（round-2 候选律，`mu_roll=0.3`）；
⑤ 每形状 3 个随机种子（seed 0/1/2），取可测（quiesced）角度的均值±std。

**工具链**：`tensordem.particle.clump_dem.lifted_box_repose`（Cundall–Strack 切向 + EPSD 滚阻），
loong64 集群（n315/n330），4 核并行，全网格 6 堆 wall ≈ 4 min。

## ③ 参数表

| 参数 | 值 | 单位 |
|---|---|---|
| 颗粒密度 ρ | 2500 | kg/m³ |
| 横向半轴 b | 0.0012 | m |
| 长径比 AR | 1.0（球）/ 1.5（团簇） | – |
| 团簇成员数 n | 1 / 3 | – |
| 滚动摩擦系数 μ_roll | 0.3 | – |
| 滚动模型 | coulomb + com-lever | – |
| 静止门阈值 | 0.01 | m/s |
| 尾步上限 | 20000 | – |
| 目标固相体积 | 4.690e-6 | m³ |
| 填充 rel_err | 0.008%（球）/ 0.097%（AR1.5） | – |
| 种子 | 0,1,2 | – |

## ④ 对照表（ref vs got + 误差）

| 形状 | 参考值 [°] | 实测均值 [°] | std [°] | 相对误差 | 入带(22–35°) | 判定 |
|---|---|---|---|---|---|---|
| 球 AR=1.0 | 23.5 | **17.80** | 0.65 | **24.2%** | **否**（低于 22° 下沿 4.2°） | **✗ FAIL** |
| 团簇 AR=1.5 | 28.0 | **24.57** | 0.74 | **12.3%** | **是** | **✓ PASS** |

- 球：3/3 种子 quiesced（17.13–18.42°），均值 17.80804°，低于带下沿 4.2°。
- AR1.5：3/3 种子 quiesced（23.73–25.12°），均值 24.57°，入带但低于参考 28° 约 3.4°。
- **总体判定：FAIL**（判据为「每个实测角都入带」，球不满足）。

## ⑤ 收敛性 / 敏感性（≥2 点）

1. **种子敏感性**：球 3 种子 std=0.65°（17.13–18.42°），AR1.5 3 种子 std=0.74°（23.73–25.12°）。
   堆体测量在种子间稳定（<1°），非随机噪声主导。
2. **协议敏感性（round-1 固定尾 vs round-3 静止门）**：`run_round1_compare.py` 用固定 1200 步尾
   复跑同一网格，球 17.83°（尾速 0.0014–0.0016 m/s，已静止）、AR1.5 24.41°（尾速 0.0057–0.0071 m/s）。
   与静止门结果（17.80°/24.57°）**差 <0.2°**——即本网格下固定尾已自然静止，协议不是球偏低的来源；
   球偏低是**滚动律/标定**的固有结果（与 m30525 的 20.08° 同向，均低于 22° 带）。
3. **形状效应**：AR1.5 团簇比球高 **6.8°**（24.57 vs 17.80），方向与文献一致（角/椭球颗粒更陡），
   但幅度低于参考（28° vs 24.57°，-12.3%）。

## ⑥ 失败模式与工件路径

**fail_stage**：`repose_angle_sphere_below_band`（球基线未入带）。
**failure_reason**：球（AR=1.0）在静止门 + 静态-Coulomb/COM-lever 滚动律下休止角 17.80°，
低于玻璃珠文献带 22–25° 下沿 4.2°（相对带中心 23.5° 误差 24.2%）。根因是**滚动阻力标定缺口**：
μ_roll=0.3 的静态-Coulomb 分支（无接触历史/弹性-塑性弹簧）对球提供的静态坡面支撑不足，
堆体在长尾步中缓慢摊平（与 m30525 的 20.08°、m14681 round-2 的 14.86–17.47° 同向）。
**非求解器缺陷**：形状效应（球<团簇）方向正确、AR1.5 入带、几何/质量匹配/静止门均通过。

**工件**：
- `benchmarks/DEM-CLUMP-REPOSE-ASPECT-R2/run_verify.py`（主验证，一键复现）
- `benchmarks/DEM-CLUMP-REPOSE-ASPECT-R2/run_round1_compare.py`（round-1 协议对比）
- `artifacts/DEM-CLUMP-REPOSE-ASPECT-R2/results.json`（零手抄源）
- `artifacts/DEM-CLUMP-REPOSE-ASPECT-R2/verdict.json`（PASS/FAIL 判定）
- `artifacts/DEM-CLUMP-REPOSE-ASPECT-R2/fig_repose_vs_ar.png`、`fig_per_seed.png`（图）
- 集群作业：cj10546（主验证）、cj10556（round-1 对比）

**生态摩擦**：knowledge_base 语义检索引擎离线（:8021 connection refused），
negative_knowledge_ledger 检索 TensorDEM 0 命中；本单以仓内前序文档（GAP_DEM_CLUMP_ROUND2、
DEM-CLUMP-REPOSE-SCALE-INVARIANCE）作为同域能力对账。
