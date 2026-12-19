# DEM-DIRECT-SHEAR-CALIB-V2 — R1 根因分析（m33413）

## 任务
修复 TensorDEM 的 Direct-Shear Calibration (v2) 案例，直到达标：
在粒子摩擦系数阶梯 `mu_p ∈ {0.2, 0.3, 0.4, 0.5, 0.6}` 上，找到使宏观摩擦
`mu_macro` 复现 GDR MiDi 准静态带 `0.36–0.40`（中心 0.38）的 `mu_p`，
容差 10%，双种子（6107/6108）G1..G4 全过。

## 上轮状态
- 上轮（m33383）只写了 `run.py` + `case.json`，未跑完、未写 `verdict.json`
  （终局 runaway_guard）。本单接力：先跑通，再修。

## 根因假设（先于结果，待集群验证）
**假设 H1：pre-consol 8000 Pa（2× 测试应力 4000 Pa）过度压实床体，使
`mu_macro` 抬升到 GDR MiDi 带之上，导致目标 0.38 在阶梯上不可达。**

证据（同设备、同协议、390 粒子小箱）：
| 协议 | mu_p=0.5, σ=4000 Pa | mu_macro | 出处 |
|---|---|---|---|
| 无 pre-consol | 0.5 | **0.378**（0.55% 偏差，带内） | `DEM-DIRECT-SHEAR-CALIB-INVERSE/artifacts/quick.json` |
| 无 pre-consol | 0.5 | **0.384**（1.06% 偏差，带内） | `DEM-DIRECT-SHEAR-MU-CALIB/verdict.json`（m30521 R3） |
| pre-consol 8000 Pa | 0.5 | **0.491**（seed 6107）/ **0.447**（seed 6108） | `DEM-DIRECT-SHEAR-CALIB-INVERSE/verdict.json`（m30613 R3） |

即：pre-consol 把 `mu_macro` 从 ~0.38 抬到 ~0.45–0.49（+18%–29%），
超出 10% 容差带 [0.342, 0.418]。

**物理机制**：pre-consol 8000 Pa（2× 测试应力）使床体处于**超固结**状态。
超固结土在低应力剪切下**剪胀**（dilate），剪胀提高表观摩擦角 →
`mu_macro` 高于正常固结（GDR MiDi 准静态）值。这是土力学标准现象
（over-consolidation ratio > 1 → dilative → higher peak friction），
不是数值 bug，而是**协议选择不当**：GDR MiDi 带 0.36–0.40 对应的是
正常固结/重力沉降的密实球堆，不是 2× 预压的超固结床。

**次要假设 H2（待排除）**：V2 大箱（1928 粒子）与 390 粒子小箱行为不同，
大箱可能减弱边界效应、使 `mu_macro` 更接近带内。若 H2 成立，则
pre-consol 的影响可能被大箱稀释，案例可能直接 PASS。

## 验证计划
1. 跑通 V2 案例（集群 cj13630，10 点 × 1928 粒子）→ 看 `mu_macro(mu_p)` 曲线。
2. 若 FAIL（H1 成立）：修案例协议——去掉/降低 pre-consol，使设备复现
   GDR MiDi 带；附回归测试（修前 FAIL、修后 PASS）。
3. 若 PASS（H2 成立）：无需修，直接写 verdict + 报告。

## 回归测试设计（待校准）
- 用能体现 pre-consol 效应的几何（≥ 100 粒子、settle ≥ 0.1 s）。
- 断言：`pre_consol_stress=None` 时 `mu_macro(mu_p=0.5, σ=4000) ∈ [0.342, 0.418]`；
  `pre_consol_stress=8000` 时 `mu_macro > 0.42`（修前 FAIL 的判据）。
- 若小几何无法体现效应，则退化为「协议一致性」测试（case.json 的
  pre-consol 与 GDR MiDi 带匹配性）。
