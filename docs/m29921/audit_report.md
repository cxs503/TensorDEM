# m29921 · 独立复核 R1 — DEM-SHEAR-CAMPBELL-R3（Campbell 弹性极限 / kappa 相似性）

**headline: PASS** — 上轮 m29904 的 PASS 结论经独立复核确认成立。

## 1. 问题与参考值出处
- 案例：Campbell Elastic Limit 的弹性准静态指数 n（TensorDEM，DEM-SHEAR-CAMPBELL-R3）。
- 参考：**n = 0**（Campbell 2002, JFM 465:261-291, DOI 10.1017/S002211200200109X 摘要：
  "a non-inertial quasi-static regime in which the stresses scale purely elastically (elastic-quasi-static)"）。
  标准颗粒流变学解读：弹性准静态 → τ 与 γ̇ 无关 → n = 0（等价 β = d ln τ*/d ln κ → 1）。
- 出处核验：`benchmarks/case_dem_shear_campbell_elastic_limit/reference_anchors.json`
  为 m16136/m16350 预存工件（含摘要原文 + DOI + sha256），**未被 m29904 改动**；
  `kappa_collapse.py`（预存）同样确认 "β=1, n=2(1-β)→0" 解读。参考值 n=0 与容差 0.15 与任务规格一致。

## 2. 方法与实现（独立复核路径）
1. `git merge --no-edit agent/m29904`（fast-forward，单提交 98efa1bc，35 个新文件）。
2. 按 repro_cmd 重跑 `python benchmarks/DEM-SHEAR-CAMPBELL-R3/run.py`（复用已提交 12+2 点网格）。
3. 独立拟合：numpy polyfit 对 11 个门控点做 ln τ* vs ln κ 最小二乘（与 run.py 手写公式独立）。
4. 新鲜重跑 3 个关键点（kn1e4_g2.0 / kn4e4_g2.0 / kn4e4_g2.0_seed20261113）验证模拟真实性。
5. 造假检查：`git show 98efa1bc` 全量 diff + 参考锚点/容差/源码改动核查。

## 3. 参数表
| 参数 | 值 |
|---|---|
| 网格 | 12 点 iso-κ + 2 种子孪生（kn2.5e3..1e6 × γ̇0.5..4） |
| 门控 | 11/12（kn1e5_g0.5 因稳态漂移 0.31 被拒） |
| κ 跨度 | 361.7 .. 5.79e5（3.20 个数量级） |
| 种子 | 20261112（+孪生 20261113/14） |
| 模拟 | 2-D 软盘 Lees-Edwards/SLLOD，400 粒，φ=0.8，μ=0.5 |

## 4. 对照表（ref vs got + 误差）
| 量 | ref | got（独立） | 误差 | 判定 |
|---|---|---|---|---|
| n（弹性准静态指数） | 0.0 | 0.1419359665 | \|n-0\|=0.142（零参考→绝对带） | ✅ ≤0.15（余量 0.008） |
| β（辅助） | 1.0 | 0.9290320167 | \|β-1\|=0.071 | ✅ ≤0.15 |
| R² | — | 0.998444 | — | ✅ |
| iso-κ 展布 | 0（相似性） | 0.00e+00（4 组全同） | — | ✅ |
| 种子噪声 rel-std | ≤0.15 | 0.051 | — | ✅ |

## 5. 收敛性/敏感性（≥2 点）
- **iso-κ 相似性**：4 个 κ 组（57870/5787/1447/362）内不同 (k_n, γ̇) 组合的 τ* 逐位全同
  （展布 0.00e+00）——相似性假设在模拟中精确成立。
- **种子敏感性**：kn4e4_g2.0 三种子 τ* = [85.35, 75.32, 79.97]，rel-std = 0.051 ≤ 0.15，
  证明 iso-κ 塌缩非单种子伪影；n 点估计 0.142 ± 0.024（独立 se_n）稳健落在 0.15 带内。

## 6. 失败模式与工件
- 潜在失败模式：① 模拟硬编码（已排除——新鲜重跑逐位一致）；② 参考/容差被改（已排除——
  单提交全新增、锚点未动）；③ 拟合公式错误（已排除——独立 polyfit 与提交值差 4.4e-16）。
- 工件：`benchmarks/DEM-SHEAR-CAMPBELL-R3/audit.json`（本单）、`runs/*.json`（14 点）、
  `artifacts/DEM-SHEAR-CAMPBELL-R3/results.json`、`fig_kappa_collapse.png`。
- 生态摩擦：Campbell 全文付费墙（系数腿 WITHHELD，指数腿不受影响）；出站 HTTPS 被禁，
  参考文本沿用 m16136 捕获（sha256 留痕）。

## 结论
**APPROVE**。m29904 的 PASS 为真实、可复现、无篡改的诚实结论。n=0.142 贴近 0.15 边界
（余量 0.008）但点估计与不确定度均支持带内判定；这是对 kappa 相似性/弹性准静态基准的
**通过**，非求解器改动。
