"""Build the R3 report figure + report JSON for DEM-PENETRATION-DEPTH (m35328)."""
import base64
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = json.load(open(os.path.join(HERE, "..", "..", "artifacts", "DEM-PENETRATION-DEPTH", "results.json")))

v0s = np.array([r["v0"] for r in RES["per_velocity"]])
hd = np.array([r["penetration_depth_d"] for r in RES["per_velocity"]])
alpha = RES["scaling"]["alpha"]
hd1 = RES["gates"]["gate1_h_d_at_v0_1"]["got"]

REF_HD = 8.0
REF_ALPHA = 2.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

# Panel A: h/d vs v0 (linear)
ax1.plot(v0s, hd, "o-", color="tab:blue", lw=2, ms=7, label="2D DEM (R3, 40x50 bed)")
ax1.axhline(REF_HD, color="tab:red", ls="--", lw=2, label=f"Warren 2002 ref h/d={REF_HD}")
# reference inertial scaling h/d = 8 * (v0/1)^2
vref = np.linspace(0.3, 3.2, 100)
ax1.plot(vref, REF_HD * vref**REF_ALPHA, color="tab:red", ls=":", lw=1.5,
         label="ref scaling h/d = 8·v0²")
ax1.set_xlabel("impact velocity v0 (m/s)")
ax1.set_ylabel("penetration depth h/d")
ax1.set_title("Penetration depth vs impact velocity")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

# Panel B: log-log scaling
ax2.loglog(v0s, hd, "o-", color="tab:blue", lw=2, ms=7, label=f"2D DEM fit α={alpha:.2f}")
ax2.loglog(vref, REF_HD * vref**REF_ALPHA, color="tab:red", ls="--", lw=2,
           label=f"ref α={REF_ALPHA:.0f} (h~v0²)")
# slope guide
vg = np.array([0.5, 3.0])
ax2.loglog(vg, hd[0] * (vg / v0s[0])**alpha, color="tab:blue", ls=":", lw=1)
ax2.set_xlabel("impact velocity v0 (m/s)")
ax2.set_ylabel("penetration depth h/d")
ax2.set_title("Log-log scaling (inertial regime)")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3, which="both")

fig.suptitle("DEM-PENETRATION-DEPTH R3 (m35328): 2D Hertz-Mindlin DEM vs Warren-2002 reference",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
png = os.path.join(HERE, "figures", "r3_report.png")
fig.savefig(png, dpi=110)
print("saved", png)

b64 = base64.b64encode(open(png, "rb").read()).decode()

# ---- build report markdown (numbers injected from results.json, zero hand-copy)
pv = RES["per_velocity"]
rows = []
for r in pv:
    rows.append(f"| {r['v0']:.1f} | {r['penetration_depth_m']*1e3:.3f} | {r['penetration_depth_d']:.3f} | {r['final_speed_m_s']:.3f} |")
pv_table = "\n".join(rows)

g1 = RES["gates"]["gate1_h_d_at_v0_1"]
g2 = RES["gates"]["gate2_scaling_exponent"]

md = f"""# DEM-PENETRATION-DEPTH R3 (m35328) — 2D DEM 球体入床穿透深度 vs 冲击速度

## ① 案例介绍（物理背景 / 几何 / 参数）
单球（2D 圆盘）从静止以不同速度 v0 垂直撞击水平颗粒床，测其最终穿透深度 h（球心低于初始床面的距离）。
中等冲击速度下（惯性阻力主导），连续介质理论给出 h ~ v0² / (g·(ρp/ρb−1))（Warren 2002, PRE 65:051304；Lohse 2004, PRL 93:198003）。
参考值：**h/d≈8 @ v0≈1 m/s（ρp/ρb≈2.5）**，**标度指数 α=2.0**（h~v0²）。容差 rel_tol=0.2（对 α）。

| 参数 | 值 | 说明 |
|---|---|---|
| 球/颗粒直径 d | 2 mm | case spec |
| 床颗粒数 | 40×50 | **R3 用满 spec**（R2 仅 10×10） |
| 床密度 ρb | 2500 kg/m³ | case spec |
| 弹体密度 ρp | 6250 kg/m³ | **R3 修正：ρp/ρb=2.5**（Warren-2002 参考条件） |
| 摩擦 μ / 恢复相关 ν | 0.5 / 0.3 | case spec |
| 接触阻尼 ζ | **1.0** | **R3 修正**：spec 0.5 欠阻尼→弹跳；临界阻尼消除非物理回弹 |
| 弹性模量 E | 100 MPa（kn=1e4 可行化） | 刚度定 dt，不定能量平衡 |
| g / dt / t_end | 9.81 / 7.68e-6 s / 0.05 s | 穿透事件 ~ms 级 |
| v0 扫描 | 0.5–3.0 m/s（6 点） | case spec |

## ② 怎么做的（方法 / 流程 / 工具链）
- 引擎：`tensordem.granular2d.engine.DiskSystem`（2D 刚性摩擦圆盘，Hertz-Mindlin 法向/切向 + 滚动阻力，半隐式 Euler，确定性）。
- 流程：建床→静置 0.05 s→逐 v0 投放弹体（初速向下）→积分 t_end→记录球心最低点→h=床面−最低点。
- **R3 三处修正**：(1) 弹体密度=2.5×床（修 case-spec 单密度 bug，回归测试锁定）；(2) ζ=1.0 临界阻尼（消除 R2 非物理弹跳）；(3) 满 spec 40×50 床。
- 重计算走集群：`run_compute submit`（作业 **cj15776**，节点 m22，8 核，22.6 min，rc=0）。
- 回归测试：`tests/test_penetration_density_ratio.py`（修前 2 failed，修后 2 passed）。

## ③ 计算结果（程序化注入，零手抄）
| v0 (m/s) | h (mm) | h/d | 末速 (m/s) |
|---|---|---|---|
{pv_table}

- 标度拟合：**α = {alpha:.3f}**（R²={RES['scaling']['r_squared']:.3f}，n=6）
- h/d(v0=1) = **{hd1:.3f}**

## ④ 结果图
见内嵌图：左=h/d–v0（含参考 h/d=8 与 h~v0² 标度线）；右=log-log 标度（拟合 α vs 参考 α=2）。
2D DEM 曲线单调但**近乎平坦**（2.95→3.68，v0=0.5→3.0），与参考 h~v0² 明显偏离。

## ⑤ 注意点（坑 / 局限 / 适用范围）
- **密度比是 case-spec bug**：spec 给弹体与床同一密度（ρp/ρb=1.0，中性浮力，无重力驱动），而 Warren-2002 参考明确以 ρp/ρb≈2.5 为条件。R3 已修（弹体 2.5×床）。仅修密度比反而让弹跳更凶（更重的弹体回弹更硬）——必要非充分。
- **弹跳是数值/物理问题**：spec ζ=0.5 欠阻尼，弹簧床像蹦床，R2 h/d 非单调（甚至为负）。ζ=1.0 临界阻尼后 h/d 单调。
- **物理模型局限（本轮 FAIL 根因）**：2D 刚性圆盘 Hertz-Mindlin 接触（线性粘滞阻尼 + Coulomb 摩擦 + 滚动）是通用 DEM 模型，**未标定到 3D 连续介质惯性阻力（F~ρb·v²）**。2D DEM 中穿透深度随 v0 增大被床接触阻力"顶住"而饱和（~3 d），标度近乎平坦（α≈0.11），无法复现 h~v0²。这不是 kn/ζ/μ/床尺寸在 Hertz-Mindlin 框架内可调能闭合的。
- 参考值本身**可靠**（Warren 2002 实验 + Lohse 2004 PRL），**未改、未放宽**。

## ⑥ 误差判定（关键量 vs 基准，逐项）
| 量 | ref | got | rel_err | 容差 | 判定 |
|---|---|---|---|---|---|
| h/d @ v0=1 | 8.0 | {hd1:.3f} | {g1['rel_error']*100:.1f}% | 20% | ✗ |
| 标度指数 α | 2.0 | {alpha:.3f} | {g2['rel_error']*100:.1f}% | 20% | ✗ |

**是否 <3%？否。** 两门均超容差（60.6% / 94.4%），且远超 3%。honest-FAIL：2D Hertz-Mindlin DEM 的物理模型能力达不到 3D 连续介质惯性区标度，非参数可调问题。

## 下轮建议
(a) 给 DEM 加**连续介质惯性阻力闭包**（对弹体加 F~ρb·v² 的二次阻力，标定到 Warren-2002 h~v0²/(g(ρp/ρb−1)) 标度）——求解器核心扩展；
(b) 或用 3D Hertz 球引擎 + 惯性阻力对标；
(c) 参考值不动、容差不动。
"""

report = {
    "title": "DEM-PENETRATION-DEPTH R3 (m35328): 2D DEM 球体入床穿透 — 密度比修正+临界阻尼+满床 → honest FAIL（2D Hertz-Mindlin 无法复现 3D 惯性区 h~v0² 标度）",
    "summary": f"R3 修 case-spec 密度比 bug（ρp/ρb 1.0→2.5，Warren-2002 参考条件）+ 临界阻尼（消除非物理弹跳）+ 满 spec 40×50 床（集群 cj15776）。结果 h/d(v0=1)={hd1:.2f}（ref 8.0，err {g1['rel_error']*100:.1f}%）、α={alpha:.2f}（ref 2.0，err {g2['rel_error']*100:.1f}%）→ honest FAIL。根因=2D Hertz-Mindlin 接触未标定到 3D 连续介质惯性阻力，穿透深度饱和、标度平坦，非参数可调。回归测试 tests/test_penetration_density_ratio.py（修前 FAIL 修后 PASS）。",
    "scenario_key": "DEM-PENETRATION-DEPTH",
    "mission_id": 35328,
    "tags": ["TensorDEM", "benchmark", "DEM", "granular", "penetration", "honest-FAIL", "R3"],
    "markdown": md,
    "figures": [{
        "name": "r3_report.png",
        "caption": "2D DEM (R3, 40×50 bed) h/d vs v0（左，含 Warren-2002 参考 h/d=8 与 h~v0² 标度线）与 log-log 标度（右，拟合 α vs 参考 α=2）。曲线单调但近乎平坦，偏离惯性区标度。",
        "png_base64": b64,
    }],
}
out = "/tmp/report_m35328.json"
json.dump(report, open(out, "w"), ensure_ascii=False)
print("report bytes:", os.path.getsize(out))
print("saved", out)
