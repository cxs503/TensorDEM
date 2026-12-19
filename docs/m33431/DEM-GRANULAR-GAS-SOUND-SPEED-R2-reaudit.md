# [独立复核 R2] DEM-GRANULAR-GAS-SOUND-SPEED：PASS —— 全新集群重跑与 m33415 逐位一致，参考值独立重推

**结论（headline）：PASS。** 独立复核官（m33431）不信任上轮 m33415 报告，按 verdict.json 的
repro_cmd 在集群全新重跑 primary（cj13753）与 dilute（cj13754）两案例：规格量
c_s = sqrt(2 P_kin/rho) 主案例 = 1.413809058 m/s，
独立复算 rel_error = 2.860e-04（≤ 5 % 容差，且 < 3 %）；稀薄对照 = 1.414187707 m/s，
rel_error = 1.828e-05。两案例与 m33415 原工件**逐位一致**（确定性引擎，同 seed）。
参考值 sqrt(2) m/s 由本单从动力学理论独立重推确认；篡改检查未发现改 ref/放宽容差/改测试/硬编码 got。

## ① 案例介绍（物理背景 / 几何 / 参数）+ ref 出处

**物理**：2-D 稀薄颗粒气体（无摩擦弹性圆盘，周期盒，无重力，e = 1，mu = 0）平衡态下，
理想气体状态方程 P = n k_B T 与声速 c_s = sqrt(gamma P/rho)（2-D 单原子 gamma = 2）应给出
c_s = v_rms = sqrt(2 k_B T/m)。本基准用 TensorDEM granular2d 引擎（DiskSystem，线性弹簧 kn）
真实积分轨迹测量动量流压力张量（kinetic + contact 两支），检验状态方程与长波声学响应。

**几何/参数**：1 m × 1 m 周期盒，N = 1000，k_B T = 1e-6 J，m = 1e-6 kg（k_B T/m = 1 m²/s²），
主案例 phi = 0.0785（d = 0.009997 m），稀薄对照 d = 0.001 m（phi = 7.854e-04）。

**ref 出处（本单独立核）**：2-D 单原子理想气体动力学理论——能均分 <KE> = (d/2) k_B T = k_B T（d=2），
v_rms = sqrt(2 k_B T/m)；gamma = Cp/Cv = 1 + 2/d = 2；c_s = sqrt(gamma P/rho)，P = n k_B T，rho = n m
⇒ c_s = sqrt(2 k_B T/m) = sqrt(2) = 1.4142135623730951 m/s（k_B T/m = 1 m²/s²）。
交叉自检：同式在 3-D 给出 gamma = 5/3（标准结果）。规格值 1.414 是 sqrt(2) 的截断
（相对差 1.51e-4，远小于 5 % 容差）。来源：理想气体声速标准动力学理论
（Landau-Lifshitz《流体力学》c_s² = gamma P/rho；2-D 硬圆盘维里 EOS 用 Henderson 1975，
run.py 内实现）。**参考值确认，无需修正。**

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **接力**：`git merge agent/m33415` 冲突（main 已含 m33406 修复态），按预案 cherry-pick
   m33415 R2 提交（10968eed）；`git diff agent/m33415 HEAD -- benchmarks/ tests/ docs/m33415/`
   为空 ⇒ 工作树与上轮完全一致。
2. **重跑（配置零改动，照 verdict.json repro_cmd 原样）**：
   - primary：`python benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/run.py --n 1000 --phi 0.0785 --kn 1e3 --t-equil 1.0 --t-meas 0.25 --out artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results.json`（cj13753，n330，26.6 min）
   - dilute：`... --n 1000 --diameter 0.001 --kn 1e3 --t-equil 1.0 --t-meas 0.15 --out artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results_dilute.json`（cj13754，n330，28.6 min）
   - 重计算 >10 min 走集群递交（run_compute，不指定节点），本机只跑 <10 min 短测试。
3. **独立复算**：rel_error 不取 results.json 现成字段，由本单从原始 P_kin/P_total 与规格参数
   （rho = n m/A）独立重算（make_audit_r3.py）。
4. **篡改检查**：`git diff origin/main..HEAD` 逐文件核对（见 ⑥）。
5. **回归测试**：benchmark 冒烟测试 3/3 通过（5.6 s）；pressure_tensor 库测试 4/4 通过（11.1 s）。

## ③ 参数表（primary / dilute，重跑实测）

| 参数 | primary (cj13753) | dilute (cj13754) |
|---|---|---|
| N | 1000 | 1000 |
| 盒 (m) | 1.0 × 1.0 | 1.0 × 1.0 |
| k_B T (J) | 1.0e-06 | 1.0e-06 |
| m (kg) | 1.0e-06 | 1.0e-06 |
| d (m) | 0.009997 | 0.001000 |
| phi | 0.0785 | 7.854e-04 |
| kn (N/m) | 1000 | 1000 |
| dt (s) | 1.5811e-06 | 1.5811e-06 |
| 平衡/测量 (s) | 1.0 / 0.25（632456 / 158114 步） | 1.0 / 0.15（632456 / 94868 步） |
| seed | 42 | 42 |
| e / mu | 1.0 / 0.0 | 1.0 / 0.0 |
| 最大重叠/d | 0.0129 | 0.1182 |

## ④ 对照表（ref vs got，误差逐项）

| 量 | ref | got（重跑） | rel_error | 容差 5 % | 判定 |
|---|---|---|---|---|---|
| c_s（规格量，kinetic 支）primary | 1.414214 m/s | 1.413809058 m/s | 2.860e-04 | ≤ 0.05 | ✅ |
| c_s（规格量，kinetic 支）dilute | 1.414214 m/s | 1.414187707 m/s | 1.828e-05 | ≤ 0.05 | ✅ |
| c_s（全动量流支）primary | 1.414214 m/s | 1.535215209 m/s | 8.556e-02 | —（非规格量） | ⚠ 见下 |
| c_s（全动量流支）dilute | 1.414214 m/s | 1.415232715 m/s | 7.206e-04 | —（非规格量） | ✅ |
| Z = P_tot/(n k_B T) primary | Henderson 1.178538 | 1.179117 ± 0.001978 | 偏差 4.91e-04（0.29 sigma） | — | ✅ |
| Z = P_tot/(n k_B T) dilute | Henderson 1.001573 | 1.001478 ± 0.000106 | 偏差 9.41e-05（0.89 sigma） | — | ✅ |

**是否 < 3 %（显式回答）**：规格量 c_s（kinetic 支）primary rel_error = 2.86e-04
（0.0286 %）< 3 % ✅；dilute rel_error = 1.83e-05（0.00183 %）< 3 % ✅。
全动量流支 primary 偏差 8.56 % > 3 %，但这是有限 phi 的维里物理
（Z = 1.1791 ≈ Henderson 1.1785，c_s = v_rms sqrt(Z)），不是实现误差——
该支在 dilute（phi = 7.85e-4）下偏差仅 0.072 %，证明 phi→0 时两支都收敛到 ref。

## ⑤ 收敛性 / 敏感性（≥2 点）

1. **phi 敏感性（本单重跑数据）**：kinetic 支对 phi 不敏感（dilute 1.8e-05 vs primary
   2.9e-04，均 ≪ 5 %）；全动量流支随 phi 单调偏离理想值（7.2e-04 → 8.6e-02），
   与 Z = 1 + 2phi（1.0016 → 1.1570）及 Henderson EOS 定量一致——有限 phi 效应被正确捕获。
2. **统计不确定度（本单重跑数据）**：8 时间块标准误，primary Z = 1.17912 ± 0.00198
   （相对 0.17 %），P_contact = 1.7901e-04 ± 1.98e-06 N/m；
   动能漂移 primary 5.72e-04 / dilute 3.66e-05（弹性碰撞守恒良好），
   总动量范数 1.6e-19（数值零）。
3. **kn/dt 收敛性（二手来源，m33415 报告；其工件 results_kn1e2/1e4.json 被门禁滤除，本单未独立复跑）**：
   kn = 1e2/1e3/1e4 ⇒ Z = 1.17319 ± 0.00281 / 1.17912 ± 0.00198 / 1.17802 ± 0.00362，
   互相在 1–2 sigma 内且都在 Henderson 线上；动能漂移 2.2e-3 → 5.7e-4 → 2.3e-4 随 dt 单调收敛。
4. **确定性（本单重跑 vs m33415 原工件）**：c_s 与 Z 两案例均**逐位一致**
   （bit_identical = True），
   仅 case_name 标签与 wall_clock 不同（repro_cmd 未含 --case-name，纯外观差异，不影响物理量）。

## ⑥ 失败模式 / 篡改检查 / 局限与工件

**篡改检查（git diff origin/main..HEAD，本单分支 = origin/main + cherry-pick 10968eed）**：
- run.py 差异**仅** mission_id 33406→33415（2 行，外观）；测试文件差异**仅**对应 mission_id 断言；
- case.json（ref = 1.414，rel_tol = 0.05）相对 origin/main **未动**；run.py 内 C_S_REF_TOL = 0.05 未动；
- 无 got 硬编码：run.py 全部量从活 DEM 轨迹计算（P_kin 由速度、P_contact 由 pressure_tensor 动量流）；
- 历史：更早 R1（m33384）曾造假，被 m33397 审计抓出（FAIL），m33406 重建为真实集群跑，m33415 复核 PASS。
  本单独立重跑确认 m33415 数字真实可复现。**未发现本轮造假迹象。**

**局限/摩擦（如实记）**：
1. 规格量 c_s = sqrt(2 P_kin/rho) 与 v_rms 恒等（P_kin = (1/2A)Σm v² 的构造性恒等），
   故 5 % 判据实际认证的是「弹性 DEM 气体的能均分/能量守恒 + 动量流压力估计器正确」，
   非平凡物理检验在 contact 支 Z（已对上 Henderson EOS）；
2. case.json 自相矛盾：diameter_m = 0.001 与 area_fraction = 0.0785 不能同时成立
   （m33406 已记录：主案例按 phi = 0.0785 跑，d = 0.001 作稀薄对照）；
3. verdict.json 引用的 results_kn1e2/1e4.json 工件被门禁滤除，不在仓内（kn 敏感性为二手数字）；
4. 规格 dilute gate「phi < 0.1 无维里修正」不严格：phi = 0.0785 时全动量流支 c_s 偏高 8.6 %
   （5 % 判据要求 phi ≲ 0.04）——已在 m33406/m33415 与本单一致处理（双支并报）。

**工件路径**：
- 重跑结果：artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results.json（cj13753）、results_dilute.json（cj13754）
- 审计：benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/audit.json（本单，数字全 JSON 注入）
- 生成脚本：benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/make_audit_r3.py、make_figs_r3.py
- 图：docs/m33431/figures/fig1_cs_compare.png、fig2_z_vs_phi.png
- 集群作业：cj13753 / cj13754（n330，rc = 0）

