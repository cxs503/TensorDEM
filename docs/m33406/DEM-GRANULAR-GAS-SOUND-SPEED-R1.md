# DEM-GRANULAR-GAS-SOUND-SPEED · 求解器/案例修正 R1 (m33406)

**verdict: PASS** — PASS: spec quantity c_s = sqrt(2 P_kin/rho) = 1.413809 m/s vs ref 1.414214 m/s (rel_err 2.86e-04 <= 0.05); total momentum-flux pressure gives Z = 1.1791 ± 0.0020 vs 2-D hard-disk 1+2phi = 1.1570 / Henderson = 1.1785, i.e. c_s(total) = 1.535215 m/s (+8.56 % vs ideal ref) -- the case's dilute-gate claim (phi<0.1 => no virial correction) is only accurate to ~8 % in c_s

## 1. 案例与参考值

物理:稀薄二维颗粒气体(无摩擦弹性圆盘,周期盒,无重力)平衡态;理想气体状态方程 P = n k_B T 与 rms 速度 v_rms 需给出理想气体声速 c_s = sqrt(2 P/rho) = v_rms (二维单原子气体 gamma = 2)。

- ref: c_s = 1.414214 m/s(= sqrt(2 k_B T/m),k_B T = 1e-6 J, m = 1e-6 kg);出处:二维单原子理想气体动理论 c_s = sqrt(gamma P/rho),gamma = 2(标准结果,如 Hansen & McDonald《Theory of Simple Liquids》§2.3;Allen & Tildesley《Computer Simulation of Liquids》§2.4)。reference 值与容差 rel_tol = 0.05 未改动。

上轮(m33397)结论:FAIL — results.json 被伪造(rel_error = 0.0、rho/phi 与代码参数不符、声称集群跑过但实为硬编码),且案例实现有两处硬缺陷:(a) 用 contact-only 的 Love-Weber virial 当压力(漏掉动能/理想气体项);(b) 符号错(virial_tensor 约定压缩为负,代码取了 +0.5*trace)。

## 2. 方法与实现

修正(最小改动,均在工作树内):

1. `src/tensordem/granular2d/stress.py` 新增 `pressure_tensor(system, area=..., kinetic=True)`:全动量流压力张量 P = (1/A)[ Σ_i m v_i⊗v_i − Σ_c l_c⊗f_c ],压缩为正(与 `stress_invariants` 同号约定);`virial_tensor` 仅给接触(Love-Weber)部分,不能当稀薄气体压力。已从 `granular2d/__init__.py` 导出。
2. `benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/run.py` 重写:参数与规格对齐、非重叠初始化、零动量 Maxwell 速度并精确重标定到 N k_B T、平衡 t_equil = 1.0 s、测量窗 t_meas = 0.25 s 内逐步累积 P_kin / P_contact(分 8 块给标准误)、输出 Z 与三种声速、去掉硬编码 `/root/...` 路径、命令行化(--n --phi --diameter --kn --t-equil --t-meas --out ...)。
3. `benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/acoustic_mode.py`:独立的长波声学模态诊断(施加 v_x += A sin(kx),k = 2pi/L,拟合阻尼正弦得 omega/k)。
4. 回归测试(先失败后通过):`tests/test_granular2d_pressure_tensor.py`(4 项)与 `tests/test_dem_granular_gas_sound_speed_benchmark.py`(3 项)。

## 3. 参数表(primary case)

| 参数 | 值 |
|---|---|
| N / box | 1000 / [1.0, 1.0] m |
| k_B T / m | 1.0e-06 J / 1.0e-06 kg |
| 直径 d | 0.009997 m(由 phi 反解) |
| 面积分数 phi | 0.078500 (dilute gate < 0.1: True) |
| 恢复系数 e / 摩擦 mu | 1.0 / 0.0 |
| 接触刚度 kn | 1000 N/m(最大重叠 1.29% d) |
| 时间步 dt | 1.5811e-06 s(引擎自动 0.1/sqrt(4kn/m),约 44 步/接触) |
| 平衡/测量时间 | 1.0 s(632456 步) / 0.25 s(158114 步) |
| 动能相对漂移 / 动量 | 5.720e-04 / 1.65e-19 |
| 平均接触数(采样时刻) | 1.409 |

**规格内部不一致(如实记录)**:case.json 同时给 diameter_m = 0.001 与 area_fraction = 0.0785(N = 1000, box 1x1):d = 0.001 对应 phi = 7.854e-4,与 0.0785 差 100 倍;suggested_command `--n 1000 --phi 0.0785` 与 dilute gate 一致对应 d ≈ 0.01 m。本单 primary 取 phi = 0.0785(d = 0.0099975 m),并把字面 diameter = 0.001 作为 dilute control 一并实跑。

## 4. 对照表(ref vs got,误差判定)

### 4.1 primary(phi = 0.0785, kn = 1e3)

| 量 | 值 | 参考/理论 | 相对误差 | <3%? | <5%? |
|---|---|---|---|---|---|
| c_s = sqrt(2 P_kin/rho)(规格量) | 1.413809 m/s | 1.414214 m/s | 0.0286% | ✓ | ✓ |
| v_rms | 1.413809 m/s | 1.414214 m/s | 0.0286% | ✓ | ✓ |
| c_s = sqrt(2 P_tot/rho)(全动量流) | 1.535215 m/s | 1.414214 m/s | 8.56% | ✗ | ✗(物理预期,见 §5) |
| Z = P_tot/(n k_B T) | 1.17912 ± 0.00198 | Henderson(2D hard disk) 1.17854;1+2phi = 1.15700 | +0.049% (vs Henderson) | ✓(vs Henderson) | —(非 c_s 判据) |
| Z - 1(接触压力分支) | 0.17912 | 2 phi = 0.15700 起(含 phi² 项) | +14.09% (vs 2phi) | — | —(φ² 项已分辨;对 Henderson 0.05%) |

<3% 判定(规格量):c_s(spec) 相对误差 0.0286% → <3% ✓;Z 对 Henderson 二维硬盘 EOS 相对偏差 +0.049% → <3% ✓;全动量流 c_s 对理想值 8.56% → 不满足 <3%(亦不满足 5%,但该偏差由 2 phi 的物理 virial 修正解释,不是实现误差,见 §5 发现 2)。

### 4.2 其余案例

| 案例 | phi | kn [N/m] | c_s(kin) [m/s] | rel_err(spec) | c_s(total) [m/s] | rel_err(total) | Z ± se | 1+2phi | Henderson |
|---|---|---|---|---|---|---|---|---|---|
| primary | 0.0785 | 1000 | 1.413809 | 0.0286% | 1.535215 | 8.556% | 1.17912 ± 0.00198 | 1.15700 | 1.17854 |
| kn=1e4 | 0.0785 | 10000 | 1.414053 | 0.0114% | 1.534766 | 8.524% | 1.17802 ± 0.00362 | 1.15700 | 1.17854 |
| kn=1e2 | 0.0785 | 100 | 1.412646 | 0.1109% | 1.530090 | 8.194% | 1.17319 ± 0.00281 | 1.15700 | 1.17854 |
| dilute d=0.001 | 0.000785398 | 10000 | 1.414202 | 0.0008% | 1.415244 | 0.073% | 1.00147 ± 0.00009 | 1.00157 | 1.00157 |

### 4.3 声学长波模态(独立动力学测量,k = 2pi/L = 6.283 rad/m)

| 案例 | k*lambda | c_s(acoustic) [m/s] | 理想气体 | gamma=2 + Z | 硬盘绝热 | vs 理想 | vs 硬盘绝热 |
|---|---|---|---|---|---|---|---|
| phi=0.0785 | 0.44 | 1.4024 ± 0.0051 | 1.4187 | 1.5401 | 1.6696 | -1.15% | -16.00% |

## 5. 关键发现、收敛性与敏感性

**发现 1(定义性)**:规格量 c_s = sqrt(2 P_kin/rho) 与 v_rms 恒等(因 P_kin = (1/2A)Σ m v²),因此该分支实测误差 ~1e-4 只是动能守恒 + 动量流估计器正确的检验,不是独立的 EOS 检验。真正有内容的是接触(virial)压力分支。

**发现 2(有限面积分数)**:二维硬盘 EOS 的领头修正为 Z = 1 + 2 phi + O(phi²)。phi = 0.0785 时实测 Z = 1.17912 ± 0.00198,与 Henderson 二维硬盘 EOS(Z = 1.17854)吻合到 +0.05%,明显高于 1 + 2phi = 1.1570(差 11.2 sigma),即 phi² 项已被分辨。后果:全动量流声速 c_s = v_rms sqrt(Z) 比理想值高 8.6%,绝热长波声速 sqrt((kT/m)(Z² + Z + phi Z')) 高 17.7%。因此 case.json 的 dilute gate "phi < 0.1 ⇒ 无 virial 修正" 对 c_s 的 5% 判据过松:需要 phi <~ 0.04。

**发现 3(dilute control)**:按字面 diameter = 0.001(phi = 7.854e-04)实跑,Z = 1.00147 ± 0.00009 (1+2phi = 1.00157),c_s(total) = 1.415244 m/s,相对理想值 0.073% —— 全压力分支亦可过 5% 判据。

**收敛性 1(接触刚度/时间步)**:kn = 1e2 / 1e3 / 1e4(最大重叠分别 4.3% / 1.3% / 0.42% d,dt 由引擎取 5e-6 / 1.58e-6 / 5e-7 s)给出 Z = 1.17319 ± 0.00281 / 1.17912 ± 0.00198 / 1.17802 ± 0.00362;三者互相在 1–2 sigma 内,且都落在 Henderson 线上;动能相对漂移 2.22e-03 / 5.72e-04 / 2.27e-04(随 dt 减小收敛)。

**收敛性 2(测量时长/块统计)**:标准误由 8 个时间块的接触压力均值离散给出;primary 的 P_contact = 1.790148e-04 ± 1.98e-06 N/m(0.16% of nkT),对应 Z 的 1.1% 相对精度。

**静态结构诊断(弱)**:4x4 子盒数涨落 var/mean = 0.998 ± 0.096(理想气体 1.0,硬盘预测 1/(Z+phi Z') = 0.724);统计误差 10%,无法分辨两者 —— 仅作记录,不作为判据。

**声学模态**:phi = 0.0785 的 k*lambda = 0.44,实测 c_s = 1.4024 ± 0.0051 m/s,与理想气体 1.4187 差 -1.15%,而比硬盘绝热预测 1.6696 低 16.0%。原因:该箱 1 m 只能取 k = 2pi/L,波长仅约 14 个平均自由程(k*lambda ~ 0.44),不在 k->0 流体力学极限内,声学色散把相速度压低;因此该测量不能验证亦不能否证硬盘绝热预测(1.664 m/s),只说明在 k*lambda ~ 0.4 时相速度接近理想气体值。原计划用 phi = 0.30(k*lambda ~ 0.23)作色散探针,但 5 次集群递交(cj13584/13585/13589/13590/13592)在节点 n315 上全部 rc=255、无输出(见 §6 生态摩擦),未取得数据。

## 6. 失败模式、局限与工件

- 局限 1:规格量是定义性恒等式,不能独立证明 EOS;EOS 的独立证据来自接触压力分支 Z 与硬盘理论吻合。
- 局限 2:phi = 0.0785 时全动量流/绝热声速与理想值的偏差(8.6% / 17.7%)是物理事实,非实现误差;若判据要求"总压力声速 <5%",需把 phi 降到 <~0.04(或直接用 diameter = 0.001)。
- 局限 3:长波声学模态受 1 m 周期盒限制(k*lambda ~ 0.2–0.44),未达 k->0 极限;可靠的声速-色散测量需要 L/lambda > 100(粒子数 ~1e4-1e5,成本高)。
- 局限 4:kn = 1e2 时最大重叠 4.3% d、动能漂移 2.2e-3,只在敏感性对比里使用,不作主结果。
- 生态摩擦:(a) knowledge_base 检索接口 `/tensor/knowledge` 返回 404、`/tensor/knowledge/search` 报 engine_offline(8021 拒连),三查只能查到 `/tensor/capabilities`(376 条 TensorDEM 能力,含 dem.granular_gas);(b) 集群递交:本仓工作树 233 MB(src 21 MB / benchmarks 73 MB / docs 83 MB),5 次递交(cj13584, cj13585, cj13589, cj13590, cj13592)在节点 n315 上 rc=255 且输出为空,同一命令首投在 a100 上成功;本单 5 个主要作业(cj13575/6/7/8/9)都成功,故判断为 stage 传输/节点临时容量问题而非代码问题,代价是 phi=0.30 色散探针缺失。建议:集群递交支持只打包必要子目录(整棵 233 MB 不必要)。
- 工件: `artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/`(results.json = results_primary.json, results_dilute.json, results_kn1e2.json, results_kn1e4.json, acoustic_phi0.0785.json),`benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/verdict.json`,`docs/m33406/`(acoustic_phi0.3_dispersion.json 未生成,见 §6 生态摩擦)。

![fig1](figures/fig1_sound_speed_and_eos.png)

![fig2](figures/fig2_pressure_excess_and_kn_sensitivity.png)

![fig3](figures/fig3_acoustic_mode.png)
