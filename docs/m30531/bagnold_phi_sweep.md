# m30531 · TensorDEM Bagnold 指数 n(φ) 扫描（DEM-SHEAR-CAMPBELL 系列 R1B/R2/R4）

> 任务：W69 科研任务·论文生产线 (paper-exp) · 课题 `tensordem-granular-verification`
> research_plan 任务 2 重派（rework1）。前序 m30469 failed（gate=no-evidence）⇒ 本单重开。

## 交付物（全部在 worktree 内，零手抄）

| 工件 | 路径 | 说明 |
|---|---|---|
| 主数据 | `papers/tensordem-granular-verification/data/bagnold_phi_sweep.json` | φ 四档、n(φ)、R4 归因、kappa_c、sha256 |
| 逐位复现 | `papers/tensordem-granular-verification/run.py` | 执行 `bagnold_phi_sweep.py`（sha256 绑定） |
| 扫描脚本 | `papers/tensordem-granular-verification/bagnold_phi_sweep.py` | 24 点并行（4 核），~90 s |
| 图 | `papers/tensordem-granular-verification/data/fig_bagnold_phi_sweep.png` | n(φ)/τ(γ̇)/动能占比三面板 |
| 报告 | `post_report_m30531.py` → 已 POST（id 28717） | 六要素 + 逐项误差判定 |

## 判据逐项

- ① **φ ∈ {0.4, 0.5, 0.55, 0.6} 四档扫描**：24 点全过门（能量/重合/稳态/配位/正压/有限）。
- ② **n(φ) 曲线全报**：φ=0.4→1.6704，φ=0.5→1.6007，φ=0.55→1.5592，φ=0.6→1.3626
  （R² 0.96-0.99，6/6 过门点）。
- ③ **R4 FAIL（n=0.217）归因（重合度墙）显式**：从已提交 R4 分析直读
  `n_deepest_local=0.2169`（gmid=9.53）、墙点 `kn1e4_g32.0`（κ=5.65，
  `mean_overlap=0.1330 > 0.12` 门）——定容 φ=0.80 惯性支不可达。
- ④ **切换点 kappa_c 定位**：`n=1` 分支切换 κ~63-247（φ=0.5-0.6，本扫描数据）；
  R2 动能占比交叉 `kappa_c=5787`（φ~0.22，m30285 PASS）在更稀支。
- ⑤ **逐位复现 run.py**：`run.py` 执行 `bagnold_phi_sweep.py`（sha256
  `949158c1…` 绑定），确定性种子，重跑逐位一致。

## 外部锚（对比核心）

- Bagnold 1954 惯性支 `n=2`（`tau ~ rho d^2 gdot^2`）：本扫描 n(φ) 1.36→1.67，
  相对误差 16-32%，**未达 3%**（R1B 在 φ=0.05 达 1.70，15% 带内）。
- Haff 1983 冷却指数 `-2`：本单未重测（前序 m30390 已测，~-0.53，FAIL）。
- mu(I) 文献 `mu_s=0.38`：本单未重测（前序 m30390 未达稳态，WITHHELD）。

## 误差判定（显式回答）

**本单没有任何一项关键量以 3% 精度"证明"到其基准上**——属 honest-FAIL（对 3% 精度），
但任务五判据（四档扫描/n(φ)全报/R4归因/kappa_c定位/逐位复现）**全部达标**，不做粉饰。

## 复现

```bash
cd <repo>
python3 papers/tensordem-granular-verification/bagnold_phi_sweep.py --force   # ~90 s
python3 papers/tensordem-granular-verification/make_figure.py                  # 图
python3 post_report_m30531.py --dry-run                                        # 报告（dry）
```
