# m30408 — BENCH-DEM-DIRECT-SHEAR-MU-CALIB 修正轮（证据目录）

本目录是 m30408 单（owner 2026-12-02 benchmark 专项线）的证据目录：
上轮 R1（m30377）对 `benchmarks/DEM-DIRECT-SHEAR-MU-CALIB` 判 FAIL，理由是
**同一 seed / 同一命令四次给出 mu_macro = 0.3138 / 0.3443 / 0.3509 / 0.4548**，
且三次违反 benchmark 自己的平稳性门（G2）。

| 文件 | 内容 | 生成方式 |
|---|---|---|
| `ANALYSIS.md` | 根因分析 + 证据表（数字全部由工件注入） | `python3 docs/m30408/build_analysis.py` |
| `prefix_behaviour.json` | **修前**行为探针（在 git HEAD 的旧代码上直接跑） | `python3 docs/m30408/prefix_behaviour_check.py` |
| `ablation/probe_ab_*.json` | 消融：同一 headline 点，逐项打开修正 | 集群作业 `probe_ab.py` |
| `ablation/probe_hist_*.json` | 消融的牵引历史（tau(gamma)） | 同上 |
| `profile/probe_profile_*.json` | 速度剖面（剪切带定位） | 集群作业 `probe_profile.py` |

## 根因（一句话）

牵引在本装置里于 gamma ~ 0.5 处有强度峰再软化到残余平台，**声明的剪切应变 0.40 正好落在峰上**；
同时接触模型缺切向耗散（牵引永不达准静态）、墙接触忽略颗粒自旋、牵引点采样与切向接触周期混叠、
接触对求和次序随 SciPy 版本变化 —— 四者叠加，使"宏观摩擦系数"测的是峰上的瞬态窗口均值，
于是不可复现。

## 修法

1. 补 Cundall-Strack 切向 dashpot（阻尼比 = 法向模式同一值，**不向文献锚标定**）；
2. 墙接触改用与颗粒接触一致的接触点运动学（含颗粒自旋）；
3. 牵引采样改为采样区间内的时间平均（抗混叠）；
4. 接触对按 (i, j) 规范排序后求和（浮点求和次序确定）；
5. 协议：声明应变 0.40 变为**下限**，未达平稳（benchmark 自己的 G2 判据 + 局部双窗口判据）
   则续剪至声明上限 1.50。

参考值 0.38、容差 10%、G1/G2/G3 三道门与 ladder 参数一律未改。

## 回归测试

`tests/test_shear_cell_macro_friction_m30408.py`（8 项，全绿）逐条锁住上面 1/2/3 项；
修前行为由 `prefix_behaviour_check.py` 在旧代码上直接复现（fails-before 证据）。
