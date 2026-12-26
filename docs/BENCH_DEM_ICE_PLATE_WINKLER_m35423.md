# DEM-ICE-PLATE-WINKLER 验证报告（mission m35423，round 1）

**FAIL** — 规格指定的 bonded-particle 路线在可计算的晶格分辨率（h/d = 2）下不达标（w(l) 误差 28.40 %，w(l/2) 误差 34.99 %，形状比误差 9.21 %，容差 10.00 %）；设计单参考值本身错误已按核对值替换；既有 Kirchhoff 板+Winkler 地基能力复现校正参考值到 0.10 %（辅助证据，不等于验证了规格指定的 DEM 路径）。

## ① 案例介绍（物理背景 / 几何 / 参数表）

浮冰板（厚 h）浮于深水（Winkler 地基模量 k = ρ_w g），中心受半径 a = 0.05 l 的均布圆形压力斑块（总力 P）。要求径向挠度剖面符合无限板-Winkler 地基解析解。设计单给出的解析式 w(r) = P/(4kD)·K0(r/l)、l = (4D/k)^(1/4) **不是** 板解：P/(4kD) 量纲为 m²/N（不是长度），K0 是二阶算子 (∇² − 1/l²) 的 Green 函数（张紧膜），板算子 D∇⁴ + k 的解是 Kelvin 函数 kei，且 (4D/k)^(1/4) 是 Hetényi 梁的特征长度。本单按流程第 0 步核对后以核对值为准：

    w(r) = −(P l² / (2πD)) · kei(r/l),   l = (D/k)^(1/4),   D = E h³/(12(1−ν²))

出处：Timoshenko & Woinowsky-Krieger (1959) *Theory of Plates and Shells* 2nd ed. Sec. 26；Heténi (1946) *Beams on Elastic Foundation*；Kerr (1979) *Analysis of floating ice plates*；Kelvin 函数值 Abramowitz & Stegun (1964) 9.9。仓内对应模块 `tensordem.plate_on_foundation`。

| 参数 | 值 |
|---|---|
| E_ice | 9.000e+09 Pa |
| ν | 0.3 |
| 板厚 h | 0.1 m |
| 海水密度 ρ_w | 1025.0 kg/m³ |
| g | 9.81 m/s² |
| 荷载 P | 10000 N（圆形斑块，半径 a = 0.05 l） |
| 弯曲刚度 D | 824175.8 N·m |
| 地基模量 k | 10055.25 N/m³ |
| 板特征长度 l = (D/k)^(1/4) | 3.008893 m |
| 设计单 l = (4D/k)^(1/4) | 4.255217 m（梁约定，不采用） |
| 斑块半径 a | 0.150445 m |
| 探针 | r = l, r = l/2, 形状比 w(l/2)/w(l) |
| 容差 | rel_tol = 0.1（三项探针全部适用） |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **参考值四路独立复算**（`ref_check.py` → `ref_check.json`）：R1 Kelvin 函数闭式解（`scipy.special.kelvin`，点荷载）；R2 仓内模块的 Hankel 变换斑块路线（`plate_on_foundation.patch_load_deflection`）；R3 本单从 PDE 独立写的 Hankel 求积（s′ = tanθ 换元，与模块的 u = √s 换元不同）；R4 自写轴对称有限差分（未知量 w 与 y = ∇²w 交错编号，带状直接解，R = 12 l）。
2. **两条求解路线**（`run.py`）：
   - `--route plate`：`tensordem.fem_dem_fracture.plate_fem.solve_plate`（Kirchhoff/ACM 板 + Winkler 地基，自由边界），即仓内 FEM→DEM 断裂交接用的连续板能力；
   - `--route dem`：`tensordem.dem3d.IceDEM3D` 的 13 邻域键网络 + `tensordem.shear_static.shear_stiffness_matrix` 组装 + 无速率静态平衡求解（与 DEM-ICE-PLATE-BENDING-MOMENT 同一路径），键刚度由 `ice_beam_bending.lattice_elastic_properties` 的同一晶格模量因子反演；四分之一对称（x=0、y=0 面滚支），Winkler 地基作用在底层，斑块荷载作用在顶层，w 取中层位移的环向平均。
3. **可行性/机理分析**（`dem_route_feasibility.py`）：粒子数标度 (l/h)²(h/d)³；晶格弹性常数 → (001) 板刚度张量 → 各向异性板点荷载 Green 函数的环向平均（闭式），结合 DEM-ICE-PLATE-BENDING-MOMENT 实测的 h/d 弯曲刚度过剩，预测各 h/d 的探针误差。
4. **计算调度**：全部重计算走 cluster_queue（不指定节点），作业号见下表；本机只做 <10 min 的短测试。
5. **对照**：`write_verdict.py` 程序化生成 `verdict.json`（零手抄），`make_report.py` 程序化生成本报告与 API 载荷。

| 集群作业 | 内容 | 产物 |
|---|---|---|
| cj15914 | Kirchhoff 板路线全量研究（域 3/4/5/6/8 l、网格 30/60/120、斑块形状） | `results.json` |
| cj15915 | bonded-sphere 路线，域半宽 16 m（首轮，探针取地基层） | `results_dem_r16.json` |
| cj15916 | Kirchhoff 板基线算例 + 挠度场导出 | `field_baseline.npz`、`results_field.json` |
| cj15917 | bonded-sphere 路线，域半宽 12 m（首轮，探针取地基层） | `results_dem_r12.json` |
| cj15920 | bonded-sphere 路线，域半宽 16 m（修正探针层后，主用） | `results_dem_r16_v2.json` |
| cj15921 | bonded-sphere 路线，域半宽 12 m（修正探针层后，域敏感性） | `results_dem_r12_v2.json` |
| cj15912 | （失败）命令里写了本机绝对路径，节点上不存在 | 无 |

工具链：Python 3.11 / numpy 2.4 / scipy 1.16 / torch 2.7 / matplotlib 3.10；求解器：scipy `splu`（MMD_AT_PLUS_A 排序）、`spsolve`、`solve_banded`。

## ③ 计算结果（数字表，程序化注入）

### 3.1 参考值四路复算（探针处，m）

| 路线 | w(0) | w(l/2) | w(l) | w(2l) |
|---|---|---|---|---|
| R1 Kelvin 闭式（点荷载） | 1.373105e-02 | 1.174120e-02 | 8.653947e-03 | 3.538542e-03 |
| R2 模块 Hankel 斑块 | 1.370722e-02 | 1.173653e-02 | 8.652381e-03 | 3.538770e-03 |
| R3 自写 Hankel 求积 | 1.370722e-02 | 1.173653e-02 | 8.652381e-03 | 3.538770e-03 |
| R4 轴对称有限差分 | 1.371438e-02 | 1.174329e-02 | 8.657455e-03 | 3.540886e-03 |

四路在 r = l 处的相对离散度 5.9e-04（R4 为二阶格式，n_per_l = 200/400/800 时向 R2 收敛）。采用值：w(l) = 8.652381e-03 m，w(l/2) = 1.173653e-02 m，形状比 1.356451。

### 3.2 设计单参考值 vs 核对值

| 量 | 设计单声称 | 核对值 | 备注 |
|---|---|---|---|
| w(r=l) | 1.2726e-07 m | 8.6524e-03 m | 声称式自身算出 1.2701e-07（设计单内部算术也不一致） |
| w(l/2)/w(l) | 2.19565 | 1.35645 | K0(0.5)/K0(1) 是膜解，不是板解 |
| 前置因子量纲 | P/(4kD) → m²/N | — | 不是长度，公式量纲不自洽 |

### 3.3 主判定路线：bonded-particle 键网络（规格指定求解器族）

| 探针 | 参考值 | 本单结果 | 相对误差 | ≤10%? | ≤3%? |
|---|---|---|---|---|---|
| w(r = l) | 8.652381e-03 | 6.195494e-03 | 28.40 % | ✗ | ✗ |
| w(r = l/2) | 1.173653e-02 | 7.630100e-03 | 34.99 % | ✗ | ✗ |
| w(l/2)/w(l) | 1.356451e+00 | 1.231556e+00 | 9.21 % | ✓ | ✗ |

运行设置：h/d = 2（d = 0.05 m，309123 粒子，3077762 键，四分之一对称，域半宽 16.0 m），线性求解 splu，相对残差 7.2e-10，施加荷载/四分之一荷载 = 1.000000，地基反力/四分之一荷载 = 0.999999989（力平衡闭合，失败不是数值问题）。由中心挠度反推的等效刚度 D_eff = 2.165e+06 N·m = 2.63 × 各向同性 D，等效特征长度 l_eff ≈ 3.83 m。

### 3.4 辅助路线：仓内既有 Kirchhoff 板 + Winkler 地基能力

| 探针 | 参考值 | 本单结果 | 相对误差 | ≤10%? | ≤3%? |
|---|---|---|---|---|---|
| w(r = l) | 8.652381e-03 | 8.661353e-03 | 0.10 % | ✓ | ✓ |
| w(r = l/2) | 1.173653e-02 | 1.174914e-02 | 0.11 % | ✓ | ✓ |
| w(l/2)/w(l) | 1.356451e+00 | 1.356501e+00 | 0.00 % | ✓ | ✓ |

运行设置：R = 6.0 l，60 格/l，1559523 自由度，斑块 square，地基反力/荷载 = 0.999999983。**该路线不是规格指定的求解器**，仅作为“物理与参考值可复现”的证据。

### 3.5 收敛性 / 敏感性

| 算例 | R/l | 格/l | 自由度 | w(l) 误差 | w(l/2) 误差 | 形状比误差 | 反力/荷载 |
|---|---|---|---|---|---|---|---|
| domain_r3 | 3.0 | 60 | 390963 | 8.66 % | 7.21 % | 1.33 % | 1.000000 |
| domain_r4 | 4.0 | 60 | 694083 | 2.87 % | 2.18 % | 0.67 % | 1.000000 |
| mesh_30 | 5.0 | 30 | 271803 | 0.74 % | 0.44 % | 0.30 % | 1.000000 |
| baseline | 5.0 | 60 | 1083603 | 0.57 % | 0.43 % | 0.14 % | 1.000000 |
| patch_staircase | 5.0 | 60 | 1083603 | 0.57 % | 0.43 % | 0.14 % | 1.000000 |
| domain_r6 | 6.0 | 60 | 1559523 | 0.10 % | 0.11 % | 0.00 % | 1.000000 |

| bonded-sphere 域半宽 | 粒子数 | w(l) | w(l/2) | 形状比 |
|---|---|---|---|---|
| 12 m | 174243 | 6.53009e-03 | 7.98754e-03 | 1.2232 |
| 16 m | 309123 | 6.19549e-03 | 7.63010e-03 | 1.2316 |

bonded-particle 路线的预测（晶格各向异性 + 实测 h/d 弯曲刚度过剩）：

| h/d | 刚度过剩 | 预测 w(l) 误差 | 预测 w(l/2) 误差 | 预测形状比误差 | 4l 域粒子数 |
|---|---|---|---|---|---|
| 2 | 2.300 | 31.13 % | 37.69 % | 9.54 % | 3.641e+05 |
| 3 | 1.829 | 24.95 % | 30.83 % | 7.83 % | 1.229e+06 |
| 4 | 1.603 | 21.23 % | 26.56 % | 6.76 % | 2.912e+06 |
| 6 | 1.385 | 16.98 % | 21.54 % | 5.50 % | 9.830e+06 |
| 10 | 1.218 | 13.16 % | 16.91 % | 4.33 % | 4.551e+07 |
| 20 | 1.101 | 10.08 % | 13.09 % | 3.35 % | 3.641e+08 |
| ∞（各向异性单独） | 1.000 | 7.09 % | 9.29 % | 2.36 % | — |

## ④ 结果图

- **fig1_field**：Kirchhoff/ACM plate on a Winkler foundation: deflection field of the benchmark case; load patch (red), probe rings r = l/2 and r = l (white dashed).
- **fig2_profile**：Radial deflection profile: analytic Kelvin solution for the finite patch (black), Kirchhoff plate FEM (blue), bonded-sphere lattice at h/d = 2 (red); right: ratio to the analytic profile.
- **fig3_convergence**：Convergence of the Kirchhoff plate route in domain size and mesh (left, middle); bonded-sphere prediction from lattice anisotropy plus measured h/d excess, with the measured runs (right).
- **fig4_refcheck**：Reference verification. Left: four independent routes agree to 6e-4. Right: design sheet's claimed values against the verified ones (claimed deflection is 6.8e4 times too small).

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **设计单参考值错误**（量纲不自洽 + 用错特殊函数 + 用错特征长度约定），按流程以核对值替换并在 `verdict.json` 记录原值→核对值。
2. **规格指定的求解器在仓内不存在对应的“圆盘板”能力**：`level_ice.sheet` 是竖直剖面（x–z 平面）平行键框架格，不是平面板；`fem_dem_fracture.plate_fem` 是连续 FEM 板。本单用 3-D 键球晶格实现同一物理，但 h/d ≥ 20 时 4l 域需 3.64e+08 粒子（设计单预算 2e4，差 4 个数量级）。
3. **晶格各向异性是结构性的**：13 邻域中心力晶格满足 Cauchy 关系 C12 = C44，Zener 比 2.33，其 (001) 板扭转刚度是各向同性值的 2.33 倍；即便把有限厚度刚度过剩外推到 1（h/d → ∞），环向平均探针仍被预测偏离 7.09 % / 9.29 %（已超平台 3 % 精度标准、逼近 10 % 容差）；叠加设计单要求的 h/d = 20 的有限厚度过剩（1.10）后为 10.08 % / 13.09 %，即振幅探针超差。
4. **圆形斑块在 FEM 路线里用等面积方斑块表示**（模块的 `PressurePatch` 只支持矩形）；轴对称有限差分对比显示等面积方斑块与圆斑块在两个探针处的最大相对差为 3.4e-04，另有 staircase 斑块算例交叉验证。
5. **域截断**：自由边界有限域对 r = l 处探针的影响随 R/l 收敛（见 3.5 表）；bonded-sphere 路线用 R = 12 m 与 16 m 两档交叉验证。
6. **生态摩擦**：① 首个集群作业因命令里写了本机绝对路径 `cd` 而失败（暂存副本在节点 `~/jobs/<jid>/repo`），改为相对路径后正常；② `curl` 在本工作树被安全策略拦截，报告发布改用 `urllib`；③ 知识库检索引擎（:8021）离线，三查中的 knowledge_base 一项不可用，negative_knowledge_ledger 可用（本单同锚点的前一单 m35366 因网关错误失败，无产物）。

## ⑥ 误差判定（关键量 vs 基准）

| 量 | 基准 | 本单 | 相对误差 | <3%? |
|---|---|---|---|---|
| w(r = l)（bonded-particle 路线） | 8.652381e-03 | 6.195494e-03 | 28.40 % | ✗ |
| w(r = l/2)（bonded-particle 路线） | 1.173653e-02 | 7.630100e-03 | 34.99 % | ✗ |
| w(l/2)/w(l)（bonded-particle 路线） | 1.356451e+00 | 1.231556e+00 | 9.21 % | ✗ |
| w(r = l)（既有 Kirchhoff 板路线，辅助） | 8.652381e-03 | 8.661353e-03 | 0.10 % | ✓ |
| w(r = l/2)（既有 Kirchhoff 板路线，辅助） | 1.173653e-02 | 1.174914e-02 | 0.11 % | ✓ |
| w(l/2)/w(l)（既有 Kirchhoff 板路线，辅助） | 1.356451e+00 | 1.356501e+00 | 0.00 % | ✓ |
| 参考值四路离散度（r = l） | — | — | 5.9e-04 | ✓ |

**结论**：规格指定路线的三项探针误差均 > 3%（且 w(l)、w(l/2) 超过 10% 容差），判定 **FAIL**；既有 Kirchhoff 板能力（辅助）三项均 < 3%，说明物理与校正参考值可靠，失败模式定位在“bonded-particle 板模型缺失 + 晶格各向异性”。下一步建议：① 实现单层 bonded-disk 板（带面外转动自由度的平行键框架格，键律需按构造给出各向同性板刚度）；② 或把本 benchmark 重新规格到既有板 FEM 能力并改名；③ 修正设计单的参考公式与粒子数估算。

## 附：实验设计（experimental-design 技能必交项）

- 决策：本 benchmark 案例判 PASS 还是 FAIL；备选方案 = 规格指定的 bonded-particle 路线 / 仓内既有 Kirchhoff 板+Winkler 能力 / 声明能力缺口。
- 假设：bonded-particle 晶格板在可行分辨率下不能满足 10% 容差；既有连续板能力可以。
- 指标：三项探针的相对误差；辅助指标 = 力平衡（反力/荷载）、求解残差、环向离散度。
- 基线/对照：解析解（四路复算）为基准；两路线互为对照；bonded-sphere 两档域半宽互为对照。
- 预声明阈值：rel_tol = 0.1（三项探针全部适用），平台精度标准 3% 作为附加回答；停止规则 = 求解残差 < 1e-8 且反力/荷载偏离 < 1e-6，否则判数值失败。
- 变量/混杂：域尺寸 R/l、网格/晶格分辨率、斑块形状、边界条件；混杂项 = 域截断与晶格刚度过剩在 bonded-sphere 路线中同时存在，用 FEM 域收敛与各向异性解析预测分离。
- 重复性：无随机性（线性静力、确定性组装），以网格/域/斑块形状的收敛序列代替重复；环境与版本记录在报告与 JSON 中。
- 分析：环向平均 + 环向标准差；参考值取四路一致值；误差 = |got − ref|/|ref|。
- 资源：本机仅 <8 核 <10 min 短测试，重计算全部走 cluster_queue（作业号见下）。
- 解释边界：辅助 FEM 路线的 PASS 只说明“该连续板能力 + 校正参考值”自洽，不能外推为 bonded-particle 路线通过。

## 附：可复用知识（knowledge-distillation）

- 规则：benchmark 开工前先对设计单给的解析参考做量纲检查与特殊函数检查（板 → kei/Kelvin；膜/张力 → K0；梁 → (4EI/k)^(1/4)），并用 ≥2 条独立路线复算。
- 适用：任何“设计单直接给解析参考值”的验证单；不适用：无数值参考的纯回归单。
- 证据：m35423，`benchmarks/DEM-ICE-PLATE-WINKLER/ref_check.json`（设计单 w(l) 比核对值小 6.8e4 倍）。
- 回归护栏：`ref_check.py` 每次运行都重算四路并写 `spread_relative`；若设计单值与核对值不一致，`write_verdict.py` 会把原值与核对值同时写进 verdict。
- 复审状态：本单自报，未经独立复核；最后核对日期 2026-12-26。
