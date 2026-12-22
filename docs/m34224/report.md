# 颗粒床一维固结与超孔压消散：Terzaghi 解析级数锚 + r_u(T_v) 时间标度门

**战役节点** P147-W2-N10 · **任务** m34224 · **仓** TensorDEM · **判定** PASS

## 1 案例介绍（物理背景 / 几何 / 参数）

饱水颗粒床在 t=0 承受阶跃超载 d_sigma 后，超孔压 u(z,t) 沿排水路径消散，
骨架按有效应力原理 sigma' = sigma - u 逐步承担载荷，产生沉降-时间曲线。
本节点把 r_u(t)（以及沉降-时间曲线）变成**有解析锚的确定性量**，供液化链
（下游判据脚本）直接引用。物理模型为 Terzaghi 一维固结：

- 控制方程：du/dt = C_v · d²u/dz²，其中 C_v = k_d·E_oed/γ_w（m²/s）；
- 时间因子：T_v = C_v·t/H_dr²（无量纲）；
- 初始/边界：u(z,0) = d_sigma；顶底排水（双排水，H_dr = H/2，u=0）；
- 解析锚：1 − U(T_v) = (8/π²)·Σₘ (2m+1)⁻²·exp(−(2m+1)²π²T_v/4)，
  U<53 %（T_v<0.22）段用 √(4T_v/π) 近似（切换点两分支偏差 <1 %）。

几何与参数（SI）：

| 量 | 值 | 单位 |
|---|---|---|
| 柱高 H | 2.0 | m |
| 截面 A | 1.0 | m² |
| 固结模量 E_oed | 2.000e+06 | Pa |
| Darcy 渗透率 k_d | 1.000e-05 | m/s |
| 水重度 γ_w | 9810 | N/m³ |
| 阶跃超载 d_sigma | 1.000e+04 | Pa |
| 参考颗粒数 N | 40 | - |
| 参考 C_v = k_d·E_oed/γ_w | 2.0387e-03 | m²/s |
| 排水长度 H_dr | 1.0 | m |
| 解析最终沉降 s_f = d_sigma·H/E_oed | 1.0000e-02 | m |

**适用域声明（fail-closed）**：达西区（Re_p<1）、全饱和、无化学胶结；
碎冰堆积的融冻胶结工况**不适用**——导出表与判据门在域外输入时拒绝出判
（PermissionError），不给出任何液化结论。

## 2 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **解析锚**（模块 consolidation.terzaghi）：全区间 Fourier 级数 +
   小 T_v 平方根近似，r_u(T_v) = 1 − U(T_v)（柱平均超孔压比）。
2. **DEM + 流体**（模块 consolidation.dem_fluid，SaturatedBed）：N 个离散
   单元（rest 长度 h=H/N，线性弹性接触刚度 k_c = E_oed·A/h，使链的固结
   模量恰为 E_oed）+ N+1 个面节点上的超孔压场。每步**分步（staggered）**：
   (i) Darcy 显式 FTCS（r = C_v·dt/dz² ≤ 0.45，稳定限 0.5）；
   (ii) 有效应力 sigma' = d_sigma − u（Terzaghi 有效应力原理：骨架只
   响应 sigma'，流体承担 u）；(iii) 准静态 DEM 更新（固结过程 Stokes 数
   ≪1，惯性可忽略），重叠量 delta = sigma'·h/E_oed，沉降 s(t)=Σdelta。
3. **C_v 反演**（模块 consolidation.backout）：对数值 U(t) 曲线做
   log 空间最小二乘拟合 T_v 标度因子，1σ 置信区间取线性化协方差并加
   1 % 对数下限（覆盖离散床与解析曲线的系统失配）。
4. **导出接口**（模块 consolidation.export）：r_u(T_v) 采样表 JSON
   （schema tensordem.consolidation.ru_table/v1，含适用域元数据）。
5. **下游判据门**（模块 consolidation.liquefaction_gate）：只读 JSON 表，
   对数线性插值 r_u，阈值判据 r_u≥1.0 → liquefied，≥0.9 → near，
   否则 stable；域外 regime 拒绝出判（fail-closed）。
6. **工具链**：numpy/scipy/matplotlib；一键复现脚本 run.py（本运行目录），
   判据测试 test_consolidation_m34224.py（pytest，7 用例）。

## 3 计算结果（数字表，全部由 results.json 程序化注入）

### G1 五点 U 对比（T_v ∈ [0.05, 2]，判据 ≤5 %）

| T_v | U_num (DEM) | U_ana (Terzaghi) | 相对偏差 |
|---|---|---|---|
| 0.05 | 0.25345 | 0.25231 | 0.451 % |
| 0.50 | 0.76424 | 0.76395 | 0.038 % |
| 1.00 | 0.93136 | 0.93126 | 0.011 % |
| 1.50 | 0.98002 | 0.97998 | 0.003 % |
| 2.00 | 0.99418 | 0.99417 | 0.001 % |

最大相对偏差 0.451 %（判据 5 %）→ **PASS**

### G2 C_v 反演一致性（判据 ≤10 %）

- 反演 C_v = 2.0413e-03 m²/s；输入 C_v = k_d·E_oed/γ_w = 2.0387e-03 m²/s
- 相对偏差 = 0.124 %；1σ 置信区间 [2.0210e-03, 2.0618e-03] m²/s（覆盖输入值）
- 拟合 rms(U) = 3.45e-04（无量纲）→ **PASS**

### G3 最终沉降（判据 ≤5 %）

- 数值 s_f = 9.9419e-03 m；解析 s_f = d_sigma·H/E_oed = 1.0000e-02 m
- 相对偏差 = 0.581 % → **PASS**

### G4 颗粒数扫描（N = 20/40/80，T_v=1 探针，判据 ≤5 %）

| N | U(T_v=1) | 相对解析偏差 |
|---|---|---|
| 20 | 0.93166 | 0.0430 % |
| 40 | 0.93136 | 0.0103 % |
| 80 | 0.93128 | 0.0022 % |

最大漂移 0.0430 % → **PASS**

### G5 r_u(T_v) 导出表端到端（下游判据门读取并参与判据）

- 表 ru_table.json（61 点，T_v ∈ [1e-4, 2]，对数网格）由导出接口写出；
- 下游 LiquefactionGate 只读该 JSON：T_v=0.005 → r_u=0.9202 → 判 **near**；
  T_v=2.0 → r_u=5.83e-03 → 判 **stable**；
- 表插值 r_u(0.5)=0.23626 vs 解析 0.23605，偏差 0.089 %；
- fail-closed：regime=freeze_bonded_brash_ice 输入被拒（PermissionError）→ **PASS**

### 门汇总

| 门 | 判定 |
|---|---|
| G1_U_vs_terzaghi_5pt_le5pct | PASS |
| G2_Cv_backout_le10pct | PASS |
| G3_sf_le5pct | PASS |
| G4_Nscan_U_drift_le5pct | PASS |
| G5_ru_table_end_to_end | PASS |

**总体判定：PASS**

## 4 结果图

图 1：U(T_v) 与 r_u(T_v)——DEM+Darcy 床（N=40，蓝实线）对 Terzaghi 解析
（红虚线）；右图 r_u 对数轴，黑点线为液化阈值 r_u=1.0，灰点线为 near 阈值 0.9。

图 2：左——沉降-时间曲线（数值 vs 解析 s_f·U(T_v)）；右——颗粒数扫描
N=20/40/80 的 U(T_v) 曲线对解析（T_v=1 探针处最大漂移 0.043 %）。

## 5 注意点（坑 / 局限 / 适用范围）

1. **准静态 DEM**：固结过程惯性可忽略（Stokes 数 ≪1），骨架更新取准静态
   平衡；若用于快速冲击/液化触发瞬态，需补回惯性项（本节点范围外）。
2. **线性骨架**：接触为线性弹性（k_c 标定到 E_oed），不含塑性/非线性
   压缩（Cc-log 型）；对软黏土类非线性骨架需扩展。
3. **离散平均 vs 解析平均**：数值 U 在 T_v=0.05 处偏差最大（0.45 %），
   来自离散面节点平均与解析柱平均的 O(1/N²) 差异；N=20 已足够（G4）。
4. **C_v 置信区间**：残差极小导致纯统计区间过窄，已加 1 % 对数下限以
   诚实覆盖系统失配；区间仍远小于 10 % 判据。
5. **适用域 fail-closed**：达西区（Re_p<1）、全饱和、无胶结；融冻碎冰
   胶结床、非达西（惯性）孔流一律拒绝出判。
6. **单柱一维**：无侧向排水/剪切耦合；三维液化链引用时须声明该简化。

## 6 误差判定（关键量 vs 基准，逐项）

| 关键量 | 数值 | 基准 | 误差 | 是否 <3 % |
|---|---|---|---|---|
| U(T_v) 五点最大偏差 | 0.451 % | Terzaghi 解析级数 | 0.451 % | 是 |
| C_v 反演偏差 | 0.124 % | 输入 k_d·E_oed/γ_w | 0.124 % | 是 |
| s_f 偏差 | 0.581 % | d_sigma·H/E_oed | 0.581 % | 是 |
| N 扫描 U 最大漂移 | 0.0430 % | Terzaghi 解析 | 0.0430 % | 是 |
| r_u 表插值偏差 (T_v=0.5) | 0.089 % | Terzaghi 解析 | 0.089 % | 是 |

全部关键量误差 <3 %（判据 5 %/10 % 亦全部满足）。

## 审计链

- 判据测试：test_consolidation_m34224.py（pytest，7 用例全过）
- 一键复现：运行目录内 run.py（重跑即再生 results.json / verdict.json / 图）
- 数字溯源：本报告全部数字注入自 results.json（零手抄）；verdict.json 为机器判定
- 原始曲线：results.json 内 curves 段（t / U_num / ru_num / s_num / 解析对照）
