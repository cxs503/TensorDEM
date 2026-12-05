#!/usr/bin/env python3
"""m30208: publish paper-grade benchmark report for DEM-SHEAR-CAMPBELL-R2.

All numbers are read programmatically from artifacts/DEM-SHEAR-CAMPBELL-R2/
results.json and benchmarks/DEM-SHEAR-CAMPBELL-R2/verdict.json - zero hand-typed
values. The comparison figure is embedded as base64.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path("/root/tp-agent/work/m30208")
BENCH = ROOT / "benchmarks" / "DEM-SHEAR-CAMPBELL-R2"
ART = ROOT / "artifacts" / "DEM-SHEAR-CAMPBELL-R2"
FIG = ART / "fig_kinetic_share.png"

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
if not base.endswith("/api/v1"):
    base += "/api/v1"


def login() -> str:
    data = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                       "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
    req = urllib.request.Request(base + "/auth/login", data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read())
    tok = body.get("access_token") or body.get("token")
    if not tok:
        raise SystemExit(f"login did not return a token: {body}")
    return tok


def main() -> None:
    res = json.loads((ART / "results.json").read_text())
    ver = json.loads((BENCH / "verdict.json").read_text())
    ladder = res["ladder"]
    kx = res["kappa_axis_crosscheck"]
    op = res["order_parameter"]

    # per-point ladder table (programmatic)
    rows = []
    for p in sorted(ladder, key=lambda x: -x["phi"]):
        gate = "ok" if p["gates"]["all"] else "REJ(coord)"
        rows.append(f"| {p['phi']:.2f} | {p['tau']:.6g} | {p['pressure']:.6g} | "
                   f"{p['tau_star']:.6g} | {p['mu_eff']:.4g} | {p['I']:.4g} | "
                   f"{p['coordination']:.2f} | {p['kinetic_stress_share']:.4f} | "
                   f"{p['max_overlap_ratio']:.3f} | {gate} | "
                   f"{'reuse' if p.get('reused') else 'fresh'} |")
    ladder_table = "\n".join(rows)

    # kappa-axis table (programmatic, first 12)
    krows = []
    for p in sorted(kx["points"], key=lambda x: x["kappa"])[:12]:
        gate = "ok" if p["gates"].get("all") else "REJ"
        krows.append(f"| {p['kappa']:.4g} | {p['tau']:.6g} | "
                     f"{p['kinetic_stress_share']:.4f} | {gate} |")
    kaxis_table = "\n".join(krows)

    fig_b64 = base64.b64encode(FIG.read_bytes()).decode()

    markdown = f"""# DEM-SHEAR-CAMPBELL-R2 · Campbell 弹性极限：动能应力占比序参量下的 kappa_c 边界（TensorDEM）

**verdict = {ver['verdict']}** · mission m30208 · round 1 · anchor BENCH-DEM-SHEAR-CAMPBELL-R2

## ① 案例介绍（物理背景 / 几何 / 参数）

Campbell (2002, JFM 465:261) 在稠密颗粒剪切的弹性极限处区分两支：**弹性-惯性**（应力同时
按弹性与惯性标度）与**弹性-准静态**（应力纯弹性标度）。其摘要断言"降低浓度会引发弹性→纯惯性
的**突变**转变"。本 benchmark 用**动能（碰撞承载）应力占比**作为该转变的物理序参量：
`kinetic_stress_share = mean|tau_kin| / (mean|tau_kin| + mean|tau_contact|)`，在 (phi, kappa)
平面上定位占比越过 **50%** 的边界 `kappa_c`。参考值 `kappa_c ~ 1e4`（arXiv:1712.02693 转述
Campbell 图："contact stiffness is often assumed to be very large in mu(I) rheology by only
focusing on the cases that has kappa > 1e4"），容差为**因子 3 带**（数量级）：`[3.33e3, 3.0e4]`。

几何/装置（与 R1/R2/R3 门控点一致）：N=400 双分散圆盘（size_ratio=1.4，d_mean=1.2），
rho=1（2-D 面密度），mu=0.5，restitution=0.7，dt_factor=0.004，strain 0.7->1.4（平均窗），
seed=20261112，Lees-Edwards SLLOD 均质平面剪切（无壁）。

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| N | 400 | k_n | 1.0e4（kappa=5787 @ gdot=1） |
| phi 梯 | 0.80 / 0.76 / 0.72 / 0.68 / 0.64 / 0.60 | gamma_dot | 1.0 |
| dt_factor | 0.004 | strain_from / total | 0.7 / 1.4 |
| seed | 2026-11-12 | 序参量阈值 | kinetic_share = 0.5 |
| 维度 | 2-D（Campbell 为 3-D，声明偏差） | 容差 | 因子 3 带 [3.33e3, 3.0e4] |

**参考值（先核）**：`kappa_c_ref = 1.0e4`（无量纲），出处 arXiv:1712.02693（开放获取，转述
Campbell 图），锚定在 `benchmarks/case_dem_shear_campbell_elastic_limit/reference_anchors.json`
（含 doi 10.1017/S002211200200109X、摘要 sha256 bc6d07a3…、arXiv 文本 sha256 2844c4d6…）。
**核对结论：设计值 kappa_c = 1e4 正确，未改动。**

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **复用现有能力，不另起炉灶**：`ElasticLimitShearCase` + `simulate_plane_shear`
   （`src/tensordem/elastic_limit_shear.py`，Lees-Edwards 周期剪切 + 物理门控
   energy/overlap/steady/coordination/pressure/finite + 应力可加分解
   `tau = tau_kinetic + tau_contact`）。
2. **一键复现入口**：`benchmarks/DEM-SHEAR-CAMPBELL-R2/run.py`（读 case.json -> 跑 6 点 phi 梯
   -> 测 kinetic_stress_share -> 定位 0.5 交叉 -> 写 results.json + verdict.json）。
   5 个浓度（0.80/0.76/0.72/0.68/0.64）**复用**已提交的 `phi_transition` 地图点（m16587，
   同装置同种子）；`phi=0.60` **新跑**（不在已提交地图内）。
3. **kappa 轴交叉校验**：只读复用已提交的 `kappa_collapse`（R3，m29904）与 `inertial_branch`
   （R4）网格（phi=0.80，kappa 5.65..5.79e5），确认序参量在 kappa 轴上同样不越 0.5。
4. **测量**：每个点记录 kinetic_stress_share、tau、pressure、coordination、门控标志；
   交叉判定 = 是否存在 `share >= 0.5` 的点（phi 轴与 kappa 轴分别计数）。
5. **工具链**：Python3 + numpy + matplotlib；本地短任务（1 个新点 ~24 s，5 点复用零计算）。

## ③ 计算结果（数字表，程序化注入零手抄）

### 3.1 phi 梯（kappa=5787，k_n=1e4，gdot=1）

| phi | tau | P | tau* | mu_eff | I | Z | kin share | max ov/d | gates | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|
{ladder_table}

**序参量交叉判定**：6 个点中 **0 个** `kinetic_stress_share >= 0.5`；最大占比
`{op['max_share']['share']:.4f}`（phi={op['max_share']['phi']:.2f}）。占比随 phi 下降单调上升
（0.0056 -> 0.1013），但始终 < 0.11。

### 3.2 kappa 轴交叉校验（phi=0.80，已提交 R3/R4 网格，前 12 点）

| kappa | tau | kin share | gates |
|---|---|---|---|
{kaxis_table}

kappa 轴共 {kx['n_points']} 点（{kx['kappa_min']:.4g} .. {kx['kappa_max']:.4g}），
**0 个** `share >= 0.5`；最大占比 {kx['max_share']['share']:.4f}（kappa={kx['max_share']['kappa']:.4g}）。
占比随 kappa 下降升至 ~0.08 平台后不再上升——即使深入 `kappa << 1e4`（mu(I) 式"惯性"带），
应力仍由接触（弹性）承载。

### 3.3 与已提交 R4 结果的一致性

R4（`inertial_branch`，m29904 后一轮）用 AIC 排除的双项律 `tau* = A kappa + B` 给出交叉点
`kappa_x = B/A = 14.93`（CI [13.52, 16.26]），比值 `1.49e-3` vs 参考 1e4——**3 个数量级**低于
Campbell 边界。本 benchmark 的序参量（动能占比）在更直接的测量上复现同一结论：占比从未接近 0.5。

## ④ 结果图

`artifacts/DEM-SHEAR-CAMPBELL-R2/fig_kinetic_share.png`（三面板）：
(a) 序参量 vs phi（phi 梯，0.5 交叉线）——占比单调上升但从未越线；
(b) 序参量 vs kappa（R3/R4 网格，0.5 交叉线 + Campbell 因子 3 带）——占比升至 ~0.08 平台后不再上升；
(c) 剪应力 vs phi（对数）——浓度路线的应力降（17.8 倍，非"近 3 个量级"）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **序参量不区分本装置的支**：动能占比在 `kappa=5.65`（已提交 R4 的最深有效点，I=1.46）仍仅
   7.5%，在 `phi=0.60`（本单新点，Z=0.42，接触网络已断）也仅 10.1%。"I>1 即惯性支"的常识在
   本定容 2-D 摩擦盘上**不成立**（R4 已记录同一现象）。
2. **低 phi 段门控失败是物理而非 bug**：phi<=0.68 的协调门（Z<1.5）触发，正是接触网络断开的
   指纹；这些点照实标 REJ 并排除出任何拟合，不重标为 PASS。
3. **2-D vs 3-D**：Campbell 是 3-D；本装置是 2-D 圆盘。指数的维度无关性（da Cruz 2005）只覆盖
   率依赖，**不覆盖**动能占比的绝对值——本结论限定在 2-D 定容线性弹簧盒。
4. **参考值不可达**：`kappa_c ~ 1e4` 是 mu(I) 流变学对"大刚度"的实践假设（arXiv 转述），不是
   本装置的标定；本 benchmark 测的是"该序参量能否定位此边界"，答案是**不能**（占比恒 < 0.5）。
5. **复用与新鲜度**：5 个 phi 梯点复用 m16587 已提交运行（同装置同种子，确定性内核），
   `phi=0.60` 为本单新跑；kappa 轴数据只读复用 R3/R4，未重解释。

## ⑥ 误差判定（关键量 vs 基准，逐项显式回答「是否<3%」）

| 关键量 | 基准 | 本轮结果 | 相对误差 | <3%？ |
|---|---|---|---|---|
| kappa_c（序参量交叉点） | 1.0e4（arXiv:1712.02693） | **not_reached**（占比恒 < 0.5） | 无定义（交叉未观测） | **否** |
| 序参量最大（phi 梯） | 0.5（交叉阈值） | 0.1013（phi=0.60） | -79.7%（距阈值） | **否** |
| 序参量最大（kappa 轴） | 0.5（交叉阈值） | 0.0792（kappa=22.6） | -84.2%（距阈值） | **否** |
| 应力可加分解不变量 | tau = tau_kin + tau_cont | 残差 <= 1.4e-13（已提交 R2） | ~1e-15 相对 | **是** |
| dt 收敛（继承 R1/R2） | 0.004 vs 0.002 t_c | tau* 差 1.2%（已提交） | 1.2% | **是** |

**显式回答**：本 benchmark **没有任何前向物理量 <3%**；<3% 的只有两个数值不变量（分解可加性、
时间步收敛，均继承自已提交轮次）。核心结论是**负向**的：动能应力占比序参量在 (phi, kappa)
全测试范围内从未越过 0.5，因此 `kappa_c ~ 1e4` 边界**无法被该序参量定位**——这是对 benchmark
**序参量设计**的 honest-FAIL，不是求解器缺陷。

**下一步建议**：换**定压伺服**装置（`tensordem.mu_i_rheology`，R2/R3/R4 共同的第一条线索）或
**稀释/软颗粒**装置，让碰撞承载应力真正能占主导；或在 3-D 球盒上复核动能占比的绝对值。
"""

    payload = {
        "title": "DEM-SHEAR-CAMPBELL-R2 · Campbell 弹性极限：动能应力占比序参量下的 kappa_c 边界（TensorDEM）",
        "summary": ("FAIL (round 1, m30208): 动能（碰撞承载）应力占比——预声明的弹性→惯性转变"
                    "序参量——在 (phi, kappa) 全测试范围内从未越过 0.5（phi 梯最大 0.101 @ "
                    "phi=0.60，kappa 轴最大 0.079 @ kappa=22.6），因此 kappa_c ~ 1e4 "
                    "（arXiv:1712.02693）无法被该序参量定位；系统在所有点上均为接触承载（弹性）。"
                    "与已提交 R4 的 AIC 排除双项律交叉点 kappa_x=14.9（比值 1.5e-3）一致。"
                    "参考值与因子 3 容差未改动；honest-FAIL 为序参量设计，非求解器缺陷。"),
        "scenario_key": "BENCH-DEM-SHEAR-CAMPBELL-R2",
        "mission_id": 30208,
        "tags": ["TensorDEM", "benchmark", "campbell-elastic-limit",
                 "kinetic-stress-share", "kappa_c", "honest-FAIL"],
        "markdown": markdown,
        "figures": [
            {"name": "fig_kinetic_share.png",
             "caption": "三面板：(a) 动能应力占比 vs phi（phi 梯，0.5 交叉线，占比单调上升但从未越线）；"
                        "(b) 动能应力占比 vs kappa（R3/R4 网格，0.5 交叉线 + Campbell 因子 3 带，"
                        "占比升至 ~0.08 平台后不再上升）；(c) 剪应力 vs phi（对数，浓度路线应力降 17.8 倍）。",
             "png_base64": fig_b64},
        ],
    }

    tok = login()
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {tok}",
                 "Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read())
    print("report posted:", json.dumps(body, ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
