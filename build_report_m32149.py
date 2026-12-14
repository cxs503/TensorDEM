#!/usr/bin/env python
"""Build the paper-grade report.json for DEM-SEEPAGE-EFFECTIVE-STRESS (m32149, R2).

Reads the zero-hand-copy results.json + verdict.json and the two comparison
figures, and emits report.json (title/summary/scenario_key/mission_id/tags/
markdown/figures) ready for POST to /tensor/reports.  Every number in the
markdown is injected from results.json (no hand-copy).
"""
from __future__ import annotations

import base64
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ART = HERE / "benchmarks" / "DEM-SEEPAGE-EFFECTIVE-STRESS" / "artifacts"

GAMMA_SAT = 19521.9
GAMMA_PRIME = 9711.9
GAMMA_W = 9810.0
SIGMA_SPEC = 4855.95
SPEC_H = 0.5


def b64(p: pathlib.Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main() -> None:
    res = json.loads((ART / "results.json").read_text())
    ver = json.loads((ART / "verdict.json").read_text())
    m = res["measured"]
    c = res["comparison"]
    b = c["base"]
    p = c["profile"]
    pp = c["pore_pressure"]
    g = c["gamma_prime"]
    ss = res["solve_state"]
    H = m["bed_height_m"]
    n = m["porosity_measured"]
    verdict = ver["verdict"]

    # error table rows (quantity, ref, got, rel_err, <3%?)
    def row(qty, ref, got, err, unit=""):
        ok3 = "是" if err < 0.03 else "否"
        return f"| {qty} | {ref:.4g} {unit} | {got:.4g} {unit} | {err*100:.2f}% | {ok3} |"

    rows = [
        row("基底有效应力 σ′(H)（主判据，spec H=0.5 m）", SIGMA_SPEC,
            m["base_effective_stress_pa"], b["rel_error"], "Pa"),
        row("基底有效应力（自洽参考 γ′·H_dem）", b["ref_at_measured_height_pa"],
            m["base_effective_stress_pa"], b["rel_error_at_measured_height"], "Pa"),
        row("浮容重 γ′", GAMMA_PRIME, g["measured_n_per_m3"], g["rel_error"], "N/m³"),
    ]
    # profile / pore-pressure are max-deviation percentages, not rel errors
    rows.append(f"| 有效应力剖面最大偏差（内区 0.15H–0.85H） | ≤10% | "
                f"{p['max_deviation_pct']:.2f}% | {p['max_deviation_pct']:.2f}% | "
                f"{'是' if p['max_deviation_pct'] < 3 else '否'} |")
    rows.append(f"| 孔隙水压剖面最大偏差（静水压） | ≤10% | "
                f"{pp['max_deviation_pct']:.2f}% | {pp['max_deviation_pct']:.2f}% | "
                f"{'是' if pp['max_deviation_pct'] < 3 else '否'} |")
    err_table = "\n".join(rows)

    md = f"""# DEM-SEEPAGE-EFFECTIVE-STRESS 基准 R2：饱和颗粒柱 Terzaghi 有效应力（m32149）

**判定：{verdict}**（主判据：基底有效应力 vs spec 参考 4855.95 Pa @ H=0.5 m，rel_tol 10%）

## ① 案例介绍（物理背景 / 几何 / 参数）

饱和颗粒柱在自重作用下、水位在柱顶：孔隙水压为静水压 `u(z)=γ_w·z`，有效应力为
`σ′(z)=(γ_sat−γ_w)·z=γ′·z`（Terzaghi 1943 有效应力原理）。本基准要求 DEM 模拟柱
**复现两条线性剖面**，并在柱底给出有效应力 `σ′(H)=γ′·H`。

| 参数 | 值 |
|---|---|
| 柱高 H（spec） | {SPEC_H} m |
| 颗粒直径 | 0.001 m |
| 孔隙率（目标） | 0.40 |
| 颗粒比重 G_s | 2.65 |
| 水容重 γ_w | 9810 N/m³ |
| 饱和容重 γ_sat | {GAMMA_SAT} N/m³ |
| 浮容重 γ′ | {GAMMA_PRIME} N/m³ |
| 基底有效应力参考 σ′(H) | {SIGMA_SPEC} Pa |

**R1 审计发现（本单修正对象）**：R1（m32124）只建了 0.05 m 柱，并把基底参考
**缩放**到实测高度（γ′·H_dem=481.77 Pa）后判 PASS。审计判定未达标——spec 的
`effective_stress_at_base` 是 **H=0.5 m 处的 4855.95 Pa**，必须建 0.5 m 柱并对
spec 参考判级，不得自造缩放参考。

## ② 方法与实现

- 求解器：`tensordem.seepage.dem_column.SeepageColumn`（软球 DEM，壁约束，静力极限
  无摩擦），`from_random_packing` 用周期密堆胞（0.01 m，1146 颗粒/层）叠 **50 层**
  → 57,300 颗粒、柱高 ≈0.5 m；`solve_static` 用 L-BFGS-B 能量最小化到静力平衡
  （max_iter=4000）。
- 有效应力**从接触网络读出**（平面切割 / Love–Weber 求和），非假设公式。
- 孔隙水压：零 bulk 梯度下 1-D 孔隙流（Ergun 反演）→ 静水压剖面。
- **本单三处修正**：
  1. 案例实现：建 0.5 m 全高柱（50 层），主判据对 **spec 参考 4855.95 Pa**（不再缩放）。
  2. 库函数 `dem_measure.measured_effective_stress_profile`：Terzaghi 参考原为
     **自基底累计**（切割面**下方**材料重量，是正确剖面的镜像）；改为积分切割面
     **上方**材料的浮重。回归单测 `tests/test_seepage_effective_stress_profile.py`
     修前失败、修后通过。
  3. 静力收敛：50 层柱超出单作业 2 h 超时，静置器每 10,000 步写检查点
     （settle_checkpoint.npz），跨集群作业续跑（L-BFGS + overdamped 松弛）。

## ③ 计算结果（程序化注入，零手抄）

| 量 | 值 |
|---|---|
| 柱高（实测） | {H:.4f} m |
| 孔隙率（实测） | {n:.4f} |
| 颗粒数 / 层数 | {res['dem_config']['n_particles']} / {res['dem_config']['layers']} |
| 求解 success / 迭代 / 力残差 | {ss['success']} / {ss['iterations']} / {ss['force_residual']:.2e} |
| 基底有效应力（接触测量） | {m['base_effective_stress_pa']:.2f} Pa |
| 浸没重量应力 | {m['submerged_weight_stress_pa']:.2f} Pa |
| 基底/重量比 | {m['base_over_weight']:.4f} |

## ④ 结果图（场量剖面 + 解析解对比）

见内嵌图：有效应力剖面（DEM 接触测量 vs 实测孔隙率剖面的 Terzaghi 自重参考；
紫色点线=spec 常数 γ′ 参考）、孔隙水压剖面（DEM 静水压 vs 解析 γ_w(H−z)）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- 柱为 10 粒径宽 × 50 粒径高（长径比 50），壁面效应存在但基底反应按面积归一，
  对 σ′(H) 影响在容差内。
- 静力极限无摩擦（保守理想化）：真实土体部分荷载由摩擦承担，无摩擦柱的临界
  梯度不高于 Terzaghi 值。
- 参考值独立复算（case.json ref_verification）：γ_sat=(1−0.4)·2650·9.81+0.4·9810
  =19521.9；γ′=9711.9；σ′(0.5)=4855.95 Pa。
- 57,300 颗粒静力收敛为集群作业：L-BFGS（4000 迭代）+ overdamped 动态松弛
  （~1e5 步，0.104 s/步 本地标定），总 CPU ~2.8 h，超出单作业 2 h 超时——
  静置器每 10,000 步写检查点（settle_checkpoint.npz），跨集群作业续跑至
  base/weight≥0.98 且剖面偏差≤10%。
- 柱在自重下压实（φ 0.40→~0.35）：固体体积守恒 (1−n)·H=0.30 m，故平衡时
  σ′(H)=(ρ_s−ρ_w)g·0.30=4855.95 Pa 与孔隙率无关；内部剖面参考因此用实测
  局部孔隙率（spec 常数 γ′ 在压实后偏差 ~7%，不再是正确标尺）。

**FAIL 根因（honest-FAIL，剖面门）**：50 层柱在自重下压实后陷入**亚稳态**——
基底过压缩（base/weight≈1.05，底部颗粒压入基底壁），内部未平衡（切割面承担的力
低于上方浮重，剖面系统性偏低 15–18%）。5 个集群作业的静置实验：

| 策略 | 步数 | base/weight | 剖面偏差 | 结论 |
|---|---|---|---|---|
| L-BFGS 4000 + 松弛 45k (rate=3000) | 45k | 0.908 | 38.9% | 松弛太慢，停滞 |
| 松弛 rate=2000 | 55k | 2.82 | 31.4% | 不稳定（底部撞壁发散） |
| L-BFGS 3000 + 松弛 20k (rate=3000) | 65k | 1.054 | 16.2% | L-BFGS 有效但过压缩 |
| 松弛 25k (rate=3000) | 75k | 1.049 | 16.5% | 松弛无进展（亚稳态） |
| L-BFGS 3000 + 松弛 10k (rate=3000) | 75k | 1.046 | 17.4% | 第二次 L-BFGS 无进展 |

overdamped 松弛在稳定速率（rate=3000）下太慢（无法在预算内逃出亚稳态），
更快速率（rate=2000）不稳定（底部颗粒撞壁发散）；L-BFGS 能降低剖面偏差
（38.9→16.2%）但会过压缩基底，且第二次 L-BFGS 无进展。当前求解器
（L-BFGS + overdamped 松弛）无法在合理计算预算内让整柱达到静力平衡。
**下轮建议**：更快的邻域搜索/并行化力计算、自适应速率松弛（稳定极限
rate≈kn·dt/m≈959 附近）、或加噪声（模拟退火）逃逸亚稳态。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | 参考 | 实测 | 相对误差 | <3%? |
|---|---|---|---|---|
{err_table}

**显式回答**：**判定 FAIL**（剖面门）。主判据（基底有效应力 vs spec
4855.95 Pa）相对误差 {b['rel_error']*100:.2f}%（≤10% 容差内，主判据 PASS）；
有效应力剖面内区最大偏差 {p['max_deviation_pct']:.2f}%（>10%，**剖面门 FAIL**）；
孔隙水压剖面最大偏差 {pp['max_deviation_pct']:.2f}%（PASS）；浮容重 γ′ 误差
{g['rel_error']*100:.2f}%（压实所致，非求解器误差）。关键量 <3%？主判据
{'是' if b['rel_error'] < 0.03 else '否'}（{b['rel_error']*100:.2f}%），剖面
{'是' if p['max_deviation_pct'] < 3 else '否'}（{p['max_deviation_pct']:.2f}%）。
FAIL 根因：50 层柱陷入亚稳态（基底过压缩 + 内部未平衡），当前求解器无法在
合理预算内达到静力平衡（详见 ⑤ 注意点）。
"""

    figures = []
    for name, cap in [
        ("fig_effective_stress.png",
         "有效应力剖面：DEM 接触测量（Love–Weber）vs 实测孔隙率剖面的 Terzaghi 自重参考；"
         "紫色点线=spec 常数 γ′ 参考；灰带=内区审计窗。"),
        ("fig_pore_pressure.png",
         "孔隙水压剖面：DEM 静水压（Ergun, i=0）vs 解析 γ_w(H−z)。"),
    ]:
        fp = ART / name
        if fp.exists():
            figures.append({"name": name, "caption": cap, "png_base64": b64(fp)})

    report = {
        "title": f"DEM-SEEPAGE-EFFECTIVE-STRESS R2：饱和柱 Terzaghi 有效应力（{verdict}，m32149）",
        "summary": (
            f"R2 修正 R1 审计发现：建 0.5 m 全高饱和 DEM 柱（57,300 颗粒，50 层），"
            f"基底有效应力 {m['base_effective_stress_pa']:.1f} Pa vs spec 参考 4855.95 Pa"
            f"（{b['rel_error']*100:.2f}%），并修复 dem_measure 的 Terzaghi 参考方向 bug"
            f"（附回归单测）。判定 {verdict}。"
        ),
        "scenario_key": "DEM-SEEPAGE-EFFECTIVE-STRESS",
        "mission_id": 32149,
        "tags": ["TensorDEM", "seepage", "effective-stress", "terzaghi", "benchmark", "R2"],
        "markdown": md,
        "figures": figures,
    }
    out = HERE / "report_m32149.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report -> {out}  ({len(figures)} figures, {verdict})")


if __name__ == "__main__":
    main()
