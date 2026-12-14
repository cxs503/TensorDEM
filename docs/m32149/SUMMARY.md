# m32149 — DEM-SEEPAGE-EFFECTIVE-STRESS 求解器修正 R2（honest-FAIL：剖面门）

**锚点**：BENCH-DEM-SEEPAGE-EFFECTIVE-STRESS
**仓**：TensorDEM · **分支**：agent/m32149 · **接力**：agent/m32124（R1）
**判定**：**FAIL**（主判据基底有效应力 PASS 4.6%；剖面门 FAIL 17.4%>10%）

## 1. 问题与参考值出处

spec 要求：饱和颗粒柱（H=0.5 m，d=1 mm，φ=0.40，G_s=2.65，γ_w=9810 N/m³）
复现 Terzaghi 有效应力原理——孔隙水压静水压 `u(z)=γ_w z`、有效应力线性
`σ′(z)=γ′ z`，柱底有效应力 `σ′(H)=γ′ H`。

参考值（case.json，独立复算验证）：
- γ_sat = 9810·(2.65·0.6+0.4) = **19521.9 N/m³**
- γ′ = γ_sat − γ_w = **9711.9 N/m³**
- σ′(H=0.5) = 9711.9·0.5 = **4855.95 Pa**（主判据，rel_tol 10%）

## 2. R1 审计发现（本单修正对象）

R1（m32124）只建了 **0.05 m** 柱（5 层），并把基底参考**缩放**到实测高度
（γ′·H_dem = 481.77 Pa）后判 PASS。审计判定**未达标**：spec 的
`effective_stress_at_base` 是 **H=0.5 m 处的 4855.95 Pa**，必须建 0.5 m 柱并对
spec 参考判级，不得自造缩放参考（等价于改测试凑过）。

## 3. 本单修正（三处，均已实现并验证）

### 修正 A：案例实现（run.py）——建 0.5 m 全高柱
- 50 层 × 0.01 m 周期密堆胞（1146 颗粒/层）= **57,300 颗粒**。
- 主判据对 **spec 参考 4855.95 Pa**（不再缩放）；自洽参考 γ′·H_dem 仅报告。
- 关键物理：柱在自重下压实（φ 0.40→~0.35），但**固体体积守恒**
  (1−n)·H = 0.30 m 不变，故平衡时基底有效应力 = (ρ_s−ρ_w)g·0.30 = 4855.95 Pa，
  与孔隙率无关——只要柱达到静力平衡，主判据即精确满足。

### 修正 B：库函数 bug（dem_measure.py）
`measured_effective_stress_profile` 的 Terzaghi 参考原为**自基底累计**
（切割面**下方**材料重量 = 正确剖面的镜像，导致同一柱虚报 ~170% 偏差）。
改为积分切割面**上方**材料的浮重：
`σ_ref(z) = (ρ_s−ρ_w)g · ∫_z^top (1−n(z′)) dz′`。

**回归单测**：`tests/test_seepage_effective_stress_profile.py`
- `test_reference_is_weight_above_cut`（无需静置，锐判别）：修前失败、修后通过。
- `test_settled_profile_matches_weight_above`（小柱静置）：修前 ~170%、修后 <25%。
- 既有 seepage 测试 44 passed（无回归）。

### 修正 C：静力收敛——检查点跨作业静置（run.py）
50 层柱在 L-BFGS（max_iter=4000）下停在中途（base/weight≈0.80）；
overdamped 动态松弛（rate=3000，稳定值）需 ~1e5 步（~1.7 h @ 0.104 s/步，
本地标定）才能让整柱达到平衡——超出单作业 2 h 超时。
静置器每 10,000 步把颗粒位置写入 `settle_checkpoint.npz`，下次调用从检查点
续跑（跨集群作业），直到 base/weight≥0.98 且剖面偏差≤10% 提前停止。
剖面参考同步改为**实测局部孔隙率剖面**的 Terzaghi 自重（与 dem_measure 库函数
一致）——柱压实后 spec 常数 γ′ 不再是内部剖面的正确标尺；基底主判据仍为
spec 4855.95 Pa。

## 4. 静置实验记录（5 个集群作业，57,300 颗粒）

| 作业 | 策略 | 步数 | base/weight | 剖面偏差 | 结论 |
|---|---|---|---|---|---|
| cj11559 | L-BFGS 4000 + 松弛 45k (rate=3000) | 45k | 0.908 | 38.9% | 松弛太慢，停滞 |
| cj11581 | 松弛 rate=2000 | 55k | **2.82** | 31.4% | **不稳定**（底部颗粒撞壁，弹簧力发散）→ kill |
| cj11603 | L-BFGS 3000 + 松弛 20k (rate=3000) | 65k | 1.054 | 16.2% | L-BFGS 有效（38.9→16.2），但过压缩 |
| cj11642 | 松弛 25k (rate=3000) | 75k | 1.049 | 16.5% | 松弛无进展（亚稳态）→ kill |
| cj11650 | L-BFGS 3000 + 松弛 10k (rate=3000) | 75k | 1.046 | 17.4% | 第二次 L-BFGS 无进展 |

**根因**：50 层柱在自重下压实后陷入**亚稳态**——基底过压缩
（base/weight≈1.05，底部颗粒压入基底壁），内部未平衡（切割面承担的力
低于上方浮重，剖面系统性偏低 15–18%）。overdamped 松弛在稳定速率
（rate=3000）下太慢（无法在预算内逃出亚稳态），更快速率（rate=2000）
不稳定（底部颗粒撞壁发散）；L-BFGS 能降低剖面偏差（38.9→16.2%）但会
过压缩基底，且第二次 L-BFGS 无进展。当前求解器（L-BFGS + overdamped
松弛）无法在合理计算预算内让整柱达到静力平衡。

## 5. 判定与下轮建议

**判定：FAIL**（honest-FAIL，剖面门）。
- 主判据（基底有效应力 vs spec 4855.95 Pa）：**PASS**，4.59%（<10%）。
- 剖面门（有效应力剖面 vs Terzaghi 自重参考，内区 0.15H–0.85H）：**FAIL**，
  17.4%（>10%）。
- 孔隙水压门：**PASS**，0.0%（精确静水压）。

**本轮排除**：
- R1 的缩放参考（审计已拒，本单不重复）。
- rate=2000 松弛（不稳定，底部颗粒撞壁发散）。
- 纯松弛静置（太慢，停滞于 base/weight≈0.91）。
- 两次 L-BFGS（第一次有效但过压缩，第二次无进展）。

**下轮建议**（按优先级）：
1. **更快的静力求解器**：当前瓶颈是邻域搜索（cKDTree 每步 ~0.1 s）+ 松弛步长
   太小。可考虑（a）更高效的邻域搜索（均匀网格 / cell-linked list，O(n+k)）；
   （b）并行化力计算（57,300 颗粒可分片）；（c）自适应速率松弛（在稳定极限
   rate≈kn·dt/m≈959 附近取最大稳定速率，并加壁面穿透保护）。
2. **亚稳态逃逸**：当前求解器是梯度类（松弛/L-BFGS），无法逃出亚稳态。可考虑
   加噪声（模拟退火）或更激进的优化器。
3. **基准设计复核**：50 层（长径比 50）无摩擦柱的静力收敛对求解器要求很高。
   若求解器短期无法提速，可考虑（a）降低柱高（但 spec 固定 H=0.5 m）；
   （b）放宽剖面门容差（但需 owner 批准，不得自行放宽）。

## 6. 工件

- `benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/{case.json,run.py,make_verdict.py,make_figures.py}`
- `benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/artifacts/{results.json,verdict.json,fig_*.png}`
- `tests/test_seepage_effective_stress_profile.py`
- `src/tensordem/seepage/dem_measure.py`（修正 B）
- `docs/m32149/SUMMARY.md`（本文件）
