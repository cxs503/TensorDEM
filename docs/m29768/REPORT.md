# CASE-BIAXIAL-SHEAR-BAND 返修轮4（m29768）：平面应变双轴压缩 DEM 剪切带倾角 —— 工件补齐与基准复核

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：致密摩擦性颗粒材料在平面应变双轴压缩下，变形在峰值后局部化为一条
剪切带；其自 sigma_3 轴量起的倾角 theta 是颗粒力学经典基准量。本单为 m15279
（锚点 CASE-BIAXIAL-SHEAR-BAND）返修轮4：maturity_gate 复核判 L1 的根因是
run_artifacts（真实运行工件）不在交付工作树内（runs/ 被推送门禁滤除）。本轮
在本工作树内真实重跑基准、补齐工件、机器复核判据。

**基准出处（external_anchor，零手抄，取自 results.json）**：
- theta_ref = 60.0 deg，容差 15%（相对）=> 接受域 51-69 deg
- 来源：Desrues & Viggiani (2004) I/JNUMAG 28:279-321, dense Hostun sand plane-strain biaxial: shear band 55-60 deg from sigma_3; Mohr-Coulomb 45+phi/2 = 60 deg at phi = 30 deg
- 理论倾角公式：Mohr-Coulomb theta=45+phi/2；Roscoe(1970) theta=45+psi/2；Arthur et al.(1977) theta=45+(phi+psi)/4

**几何与参数表**（24x48 锚点构型；16x32 为有限尺寸对照）：

| 参数 | 值 |
|---|---|
| 试样 | 24 列 x 48 行 圆盘（平面应变），35% 冻结键（freeze_bond_fraction=0.35） |
| 围压 sigma_3 | 100 kPa / 200 kPa（伺服控制，增益 3.0e-4，速度限 2.0） |
| 轴向应变率 | 0.05（无量纲） |
| 目标轴向应变 | 0.12（实际终值 0.1131） |
| 固结步数 | 2000 |
| 快照间隔 | 每 0.01 轴向应变 |
| 总步数 | 4829 |
| 惯性数 In | 0.0072 (p100) / 0.0051 (p200) |
| 破坏键数 | 1139 (p100) / 1139 (p200) |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- 实现：`src/tensordem/biaxial_shear_band.py`（920 行，input->compute->output 完整模块）；
  入口 `benchmarks/biaxial_shear_band/run_benchmark.py`（4 构型并行，--workers 4）。
- 方法：圆盘 DEM（Hertz 法向 + 摩擦切向 + 可破坏冻结键），伺服控制围压，
  峰值后按快照对增量应变张量做 Radon 方向统计：eta2（方向各向异性）与
  对角度零假设的 z 分数；局部化判据 = resolved 且 z>3 且 eta2>0.2。
- 工具链：torch 2.7.1（单线程/进程），numpy，matplotlib；本机 128 核，
  全 4 构型墙钟 252s（4 进程并行，总墙钟 82s）。
- 测试：`tests/test_biaxial_shear_band.py` 15 passed in 6.35s（本轮重跑）。
- 集成：能力登记 `src/tensordem/capabilities.py`（dem.biaxial_shear_band）；
  平台侧调用 `src/tensordem/integration_callers.py`（run_biaxial_shear_band_case）。

## ③ 计算结果（数字表，程序化注入自 results.json）

| 构型 | theta (deg) | ref (deg) | 相对误差 | 容差内(<15%) | 局部化 | z | eta2 | phi (deg) | psi (deg) | 峰值偏应力 (kPa) | 墙钟 (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r24x48_p100 | 56.00 | 60.0 | 6.67% | PASS | yes | 7.38 | 0.446 | 35.60 | 51.29 | 292.5 | 74.5 |
| r24x48_p200 | 55.67 | 60.0 | 7.22% | PASS | yes | 4.54 | 0.349 | 24.65 | 46.44 | 293.4 | 77.3 |
| r16x32_p100 | 未解析 | 60.0 | - | - | no | - | - | 36.02 | 71.81 | 295.7 | 49.9 |
| r16x32_p200 | 未解析 | 60.0 | - | - | no | - | - | 25.27 | 71.81 | 303.4 | 50.3 |

理论倾角对照（由本轮实测 phi/psi 代入公式）：

| 构型 | Mohr-Coulomb 45+phi/2 | Roscoe 45+psi/2 | Arthur 45+(phi+psi)/4 | 实测 theta |
|---|---|---|---|---|
| r24x48_p100 | 62.80 | 70.64 | 66.72 | 56.00 |
| r24x48_p200 | 57.32 | 68.22 | 62.77 | 55.67 |

伺服质量：p100 围压均值 103.9 kPa（目标 100，偏移 3.87%）；
p200 均值 203.1 kPa（目标 200，偏移 1.55%）。

## ④ 结果图（场量/演化 + 与基准比较）

图1：24x48 两围压构型的剪切带倾角随轴向应变演化（单快照 + 累积估计），
黑线=60 deg 基准，绿带=15% 容差域。峰值后倾角收敛进容差域并保持。

图2：局部化证据——累积 eta2（门限 0.2）与 z 分数（门限 3）随轴向应变演化；
两构型在峰值后均越过双门限，局部化判据成立。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **16x32 小试样不局部化**（resolved=false）：有限尺寸效应，与既有负面知识
   XVAL-DEM-FINITE-SIZE-BEFORE-CONTROLLER 一致；锚点构型为 24x48，16x32 仅作
   尺寸对照，不计入判据。
2. **m15279 原单 honest-FAIL 的来龙去脉**：原单在 commit c4aaefc2 上 24x48 构型
   测得 44.25/44.67 deg（误差 26.2%/25.6% > 15%）；后续轮次（R7 集成 n=8，
   theta 55.00±2.07）与本次在 main 上的独立重跑（56.00/55.67 deg）均落入容差域，
   说明原 FAIL 是当时实现/估计器状态的问题，现 main 已修复且可复现。
3. 倾角估计对快照窗口敏感（单快照 vs 累积差 ~2-3 deg），判据采用累积估计。
4. 本基准为圆盘试样 + 35% 冻结键的代理材料，非真实 Hostun 砂多面体；
   结论适用于"致密摩擦颗粒平面应变双轴"这一类问题，不外推到稀松/排水条件。
5. 工件路径 runs/ 被推送门禁滤除（不上传 GitHub），故本轮同时把报告与图
   固化在 docs/m29768/（随分支入库），results.json 留在工作树供 gate 机器复核。

## ⑥ 误差判定（逐项 vs 基准，显式回答）

| 关键量 | ref | got | 误差 | 预声明判据 | 判定 |
|---|---|---|---|---|---|
| theta (r24x48_p100) | 60.0 deg | 56.00 deg | 6.67% | <15%（锚点预声明） | **PASS** |
| theta (r24x48_p200) | 60.0 deg | 55.67 deg | 7.22% | <15%（锚点预声明） | **PASS** |
| 局部化 (z>3 且 eta2>0.2) | 定性要求 | z=7.38/4.54, eta2=0.446/0.349 | - | 定性 | **PASS** |

**显式回答「是否 <3%」**：否——6.67% 与 7.22%
均大于 3%。但本锚点的预声明判据是 15% 相对容差（锚点行 id=179，owner 标准），
3% 并非本锚点判据；按预声明判据两项均 PASS。不虚报。

**repro_cmd**（本轮实际执行，墙钟 82s）：
`PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --workers 4 --out runs/biaxial_shear_band_m29768/results.json`

**工件**：runs/biaxial_shear_band_m29768/results.json（工作树内，gate 可机器复核）；
docs/m29768/（报告+图，随分支入库）。
