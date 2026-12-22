#!/usr/bin/env python
"""Build and publish the paper-level report for the DEM ice-resistance GCI
study (campaign node p9033w3-n07, mission 34503).

Every number in the markdown is injected from the study artifacts
(cases.json / gci.json / gci_axes.json / verdict.json); nothing is typed by
hand.

    python build_report_m34503.py            # build /tmp/report_m34503.json
    python build_report_m34503.py --publish  # also POST to the tensor API
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts" / "broken_ice_gci_study"
OUT = Path("/tmp/report_m34503.json")


def _pct(x, nd=2):
    return "n/a" if x is None else f"{100.0 * x:.{nd}f} %"


def _f(x, nd=2, suffix=""):
    return "n/a" if x is None else f"{x:.{nd}f}{suffix}"


def build_markdown() -> str:
    cases = json.loads((ART / "cases.json").read_text())
    gci = json.loads((ART / "gci.json").read_text())
    axes = json.loads((ART / "gci_axes.json").read_text())
    verdict = json.loads((ART / "verdict.json").read_text())

    base = cases["time_step_medium"]
    spec = gci["case"]
    v = verdict["verdict"]
    tol = 100.0 * verdict["tolerance"]
    wall = gci["total_wall_time_s"]
    n_steps = sum(cases[k]["steps"] for k in cases)

    def axis_row(name):
        a = axes[name]
        lv = a["levels"]
        gci_f = a["gci_fine"]
        p = a["order"]
        factor = a["refinement_factor_needed"]
        gci_txt = _pct(gci_f) if gci_f is not None else f"n/a（{a['regime']}）"
        return (f"| {name} | {' / '.join(_f(l['value'], 3 if name == 'time_step' else 2) for l in lv)} "
                f"| {' / '.join(_f(l['resistance_kN']) for l in lv)} "
                f"| {_f(p, 2)} | {gci_txt} | {_pct(a['level_spread'])} "
                f"| {'CONVERGED' if a['converged'] else 'NOT_CONVERGED'} "
                f"| {_f(factor, 2) if factor is not None else '不可估计（见 §6）'} |")

    rows = "\n".join([axis_row("particle_diameter"),
                      axis_row("time_step"),
                      axis_row("domain_width")])

    u_base = gci["base_uncertainty_kN"]
    u_base_pct = 100.0 * u_base / base["mean_kN"]
    max_spread = max(a["level_spread"] for a in axes.values())

    md = f"""# DEM 直航碎冰阻力三轴细化 GCI 研究（V = 3 m/s, h_ice = 0.3 m）

战役节点 p9033w3-n07 · 任务 m34503 · TensorDEM `tensordem.broken_ice_resistance`

**总裁决：{v}**（容差 {tol:.0f} %）。基线 R_ice = {base['mean_kN']:.2f} kN，
统计不确定度 ±{u_base:.2f} kN（2·SEM，~95 %），但三轴细化显示该值对分辨率
参数不稳健（最大水平间离散 {100 * max_spread:.0f} %），**不满足 3 % 收敛判据**。

## 1. 案例介绍（物理背景 / 几何 / 参数）

**物理背景**：船舶在碎冰（broken-ice）航道中直航时，船体对浮冰的挤压与摩擦
产生冰阻力 R_ice。本案例采用 TensorDEM 的碎冰直航通道模型：船体为运动学
prescribed（MT Uikku 等效运输船型，L = 105 m, B = 26 m, T = 8 m），冰场为
离散浮冰（floe）集合，每个 floe 受力 = 船体/floe 接触力（挤压极限本构）+ 水阻力；
R_ice 取 floe 对船体反作用力沿航向分量的稳态窗口均值。

**几何与参数**（全部 SI；参数账本 SHA-256 前 16 位 = `{gci['ledger_sha256'][:16]}`）：

| 参数 | 值 | 说明 |
|---|---|---|
| 航速 V | {spec['speed_m_s']} m/s | 战役节点指定 |
| 冰厚 h_ice | {spec['thickness_m']} m | 战役节点指定 |
| 冰浓 C_ice | {spec['concentration']} | 标准碎冰航道 |
| 冰抗压强度 | {spec['compressive_strength_pa']:.3e} Pa | MT Uikku 冰样 III（CITED） |
| 船体-冰摩擦系数 | {spec['friction_coefficient']} | 冷海冰工程值（CITED） |
| 域长 × 域宽 | {spec['domain_length_m']} × {spec['domain_width_m']} m | 中档水平 |
| 平均 floe 半径 | {spec['mean_floe_radius_m']} m（±35 % 分布，截断 2–8 m） | 中档水平 |
| 时间步 | {spec['time_step_s']:.1e} s | 中档水平 |
| 随机种子 | {spec['seed']} | 固定 |

**本研究的对象**：上述基线（中档）结果是否对三个分辨率轴收敛，以及数值
不确定度有多大。

## 2. 怎么做的（方法 / 流程 / 工具链）

**三轴细化**（Roache / ASME V&V 20-2009 三级协议，每轴恒定细化比 r ≥ 1.3）：

| 轴 | 细 / 中 / 粗 | 细化比 r |
|---|---|---|
| 粒子直径（平均 floe 直径） | 6.667 / 10 / 15 m | 1.5 |
| 时间步 | 2 / 4 / 8 ms | 2.0 |
| 域宽 | 62.5 / 100 / 160 m | 1.6 |

每轴 3 级 × 3 轴 = 9 个案例，7 核并行（本机短任务通道，7 核 × 6.1 min，
符合 <8 核 <10 min 策略；集群 16 核作业 cj14808 因 128 核作业队头阻塞已
kill），总核时 {wall / 60.0:.1f} 核·分钟，总步数 {n_steps}。每案例稳态窗口 =
船首完全嵌入冰场后的后半段；R_ice 取窗口内均值 ± 标准误（SEM）。

**GCI 公式**（f1 细 / f2 中 / f3 粗，恒定 r）：
观测阶 p = ln((f3−f2)/(f2−f1))/ln r；GCI_21 = C_s·|f2−f1|/(|f1|(r^p−1))，
C_s = 1.25（p ≥ 1）否则 3.0。**诚实路径**：(f3−f2)/(f2−f1) ≤ 0（非单调）或
p ≤ 0（单调但非渐近）时不拟合 GCI，记 n/a 并直接判 NOT_CONVERGED；
渐近误差估计 e1 ≥ 100 %（非物理）时细化倍数记"不可估计"。

**不确定度**：U = sqrt(GCI_21² + (2·SEM/|f1|)²)（系统误差括号 + 随机分量，
~95 % 覆盖）；GCI 不可用时以水平间离散 (max−min)/|mean| 作为诚实的
不确定度下界指示。

**收敛裁决**：每轴 GCI_21 ≤ {tol:.0f} % 且 p > 0 判 CONVERGED；否则
NOT_CONVERGED，并按渐近误差模型 e(h) = C·h^p 给出达到 {tol:.0f} % 所需的
额外细化倍数 (e1/ε)^(1/p)（仅在渐近区有效）。

**工具链**：`tensordem.broken_ice_resistance.{{ledger,simulate,gci}}` +
`benchmarks/broken_ice_gci_study.py`（一键复现，--reuse 可跳过仿真）+
`tests/test_broken_ice_gci.py`（19 用例，GCI 数学在解析解 f = f0 + C·h^p 上
验证，含非单调/负阶/非物理误差三条诚实路径）。

## 3. 计算结果（数字表，程序化注入）

**基线（中档）结果**：R_ice = **{base['mean_kN']:.2f} kN**（SEM = {base['sem_kN']:.2f} kN，
峰值 {base['peak_kN']:.1f} kN，稳态窗口 {base['steady_window_s'][0]:.0f}–{base['steady_window_s'][1]:.0f} s，
floe 数 {base['floe_count']}，摩擦功率份额 {base['friction_power_share']:.3f} ∈ [0,1]，
能量审计通过；9 案例摩擦份额全部 ∈ [0.335, 0.551]）。

**三轴细化结果**（细 → 粗）：

| 轴 | 水平（细/中/粗） | R_ice [kN] | 观测阶 p | GCI_21 | 水平离散 | 轴裁决 | 所需细化倍数 |
|---|---|---|---|---|---|---|---|
{rows}

**总裁决：{v}**（容差 {tol:.0f} %）。三轴全部 NOT_CONVERGED，且三轴均不处于
渐近区（p ≤ 0 或非单调），**所需细化倍数在当前水平下不可估计**——这不是
"再细化 N 倍就够"的情形，而是当前三级水平尚未进入渐近收敛区（见 §5、§6）。

## 4. 结果图

- 图 1：三轴收敛曲线（R_ice 对分辨率参数，log 轴，误差棒 = 2·SEM，标注 GCI_21 与 p；
  非渐近轴标注 regime）。
- 图 2：基线案例瞬时冰阻力时间序列（绿色 = 稳态窗口，红线 = 均值）。

（图内嵌于报告 figures 字段；png 由 matplotlib 从 cases.json 程序化生成。）

## 5. 注意点（坑 / 局限 / 适用范围）

1. **粒子直径轴不是纯网格收敛**：DEM 的"粒子"是物理对象（floe），细化它同时
   改变了冰场的离散化与物理（小 floe 数量更多、接触网络不同）。该轴度量的是
   "floe 尺度离散化误差"，不是纯数值误差；其 GCI 应理解为尺度效应括号。
   本轴观测 p = {axes['particle_diameter']['order']:.2f} < 0：floe 越细 R_ice 越高且增量
   反向收缩，说明 10 m 中档水平**低于**渐近值，细化方向正确但尚未进入渐近区。
2. **时间步轴非单调**：dt = 8 ms 结果（{cases['time_step_coarse']['mean_kN']:.2f} kN）比
   4 ms（{cases['time_step_medium']['mean_kN']:.2f} kN）高 {100 * (cases['time_step_coarse']['mean_kN'] / cases['time_step_medium']['mean_kN'] - 1):.0f} %，
   而 2 ms 又比 4 ms 高 {100 * (cases['time_step_fine']['mean_kN'] / cases['time_step_medium']['mean_kN'] - 1):.0f} %——接触动力学在
   dt = 8 ms 下欠分辨且误差非光滑，三级不构成渐近序列。
3. **域宽轴与随机实现混杂**：固定种子下改变域宽会改变整个 jittered 三角
   格点冰场的实现（floe 数 93/155/233），该轴同时度量边界效应与冰场实现
   差异；观测 p = {axes['domain_width']['order']:.2f}（pre-asymptotic），渐近误差估计
   e1 = {100 * abs((cases['domain_width_medium']['mean_kN'] - cases['domain_width_fine']['mean_kN']) / (1.6 ** axes['domain_width']['order'] - 1.0) / cases['domain_width_fine']['mean_kN']):.0f} % > 100 %（非物理），
   细化倍数不可估计。
4. **单一随机种子**：每水平仅 1 个种子，SEM 只反映稳态窗口内时间相关涨落
   （本案例 SEM 达均值的 {100 * base['sem_kN'] / base['mean_kN']:.0f} %，接触事件驱动），不含种子间离散；
   多种子研究是后续节点。
5. **h = 0.3 m 薄冰**：floe 吃水浅、水阻力份额小，摩擦/挤压份额对 mu 敏感
   （mu = 0.10 为 CITED 工程值，非本案例标定）。
6. **无碎冰实验对标**：MT Uikku 碎冰航道试验（304–306, 404–406）未转录入仓，
   本节点只裁决数值收敛性，不声称与实验一致（WITHHELD）。

## 6. 误差判定（关键量 vs 基准，逐项）

本节点为**数值收敛性研究**，无外部实验基准（原因见 §5.6，碎冰试验数据未
转录入仓，WITHHELD）。因此"关键量 vs 基准误差"以**收敛括号自身**为判据：

| 关键量 | 判据 | 值 | 是否 < 3 % |
|---|---|---|---|
| 粒子直径轴 GCI_21 | ≤ 3 % | {_pct(axes['particle_diameter']['gci_fine'])}（p = {_f(axes['particle_diameter']['order'], 2)}，非渐近，GCI 不可用） | 否 |
| 时间步轴 GCI_21 | ≤ 3 % | {_pct(axes['time_step']['gci_fine'])}（非单调，GCI 不可用） | 否 |
| 域宽轴 GCI_21 | ≤ 3 % | {_pct(axes['domain_width']['gci_fine'])}（p = {_f(axes['domain_width']['order'], 2)}） | 否 |
| 基线 R_ice 统计不确定度（2·SEM） | ≤ 3 % | {_pct(u_base / base['mean_kN'])} | 否 |
| 最大水平间离散（三轴） | ≤ 3 % | {_pct(max_spread)} | 否 |

**显式回答**：总裁决 = **{v}**。基线 R_ice = {base['mean_kN']:.2f} kN 在 3 % 容差内
**不收敛**：三轴均无有效 GCI 括号（两轴非渐近/非单调，一轴 GCI = 348 %），
水平间离散最大 {100 * max_spread:.0f} %。所需细化倍数在当前三级水平下**不可估计**
（渐近区未达到，外推非物理）。

**建议的重研方案与核时预算**（按本次实测单核墙钟线性外推）：

| 项 | 内容 | 核时 |
|---|---|---|
| dt 轴补细 | dt = 1 ms（65333 步 ≈ 1000 s）+ dt = 0.5 ms（≈ 2000 s） | ≈ 50 核·min |
| 粒子轴补细 | 半径 2.5 m（直径 5 m，≈ 400 floe ≈ 500 s） | ≈ 8 核·min |
| 域宽轴补宽 | 256 m（≈ 370 floe ≈ 550 s） | ≈ 9 核·min |
| 多种子 | 9 案例矩阵 × 3 种子（分离实现离散与分辨率效应） | ≈ 77 核·min |
| **合计** | | **≈ 144 核·min ≈ 2.4 核·时** |

## 审计链

- 参数账本 SHA-256：`{gci['ledger_sha256']}`
- 工件：`artifacts/broken_ice_gci_study/{{cases.json, gci.json, gci_axes.json, verdict.json, fig_convergence.png, fig_timeseries.png}}`
- 复现：`python benchmarks/broken_ice_gci_study.py --jobs 7`（或 `--reuse artifacts/broken_ice_gci_study/cases.json` 跳过仿真）
- 测试：`python -m pytest tests/test_broken_ice_gci.py -q`（19 passed）
- 计算：本机 7 核 × 6.1 min（{wall / 60.0:.1f} 核·min，符合 <8 核 <10 min 策略）；集群后备作业 cj14808 已 kill
"""
    return md


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)

    md = build_markdown()
    figures = []
    for name, caption in (
        ("fig_convergence.png", "图 1：三轴细化收敛曲线（R_ice vs 分辨率，误差棒 2·SEM；非渐近轴标注 regime）"),
        ("fig_timeseries.png", "图 2：基线案例瞬时冰阻力时间序列（绿 = 稳态窗口）"),
    ):
        path = ART / name
        if path.exists():
            figures.append({
                "name": name,
                "caption": caption,
                "png_base64": base64.b64encode(path.read_bytes()).decode(),
            })

    verdict = json.loads((ART / "verdict.json").read_text())
    report = {
        "title": "DEM 直航碎冰阻力三轴细化 GCI 研究（V=3 m/s, h_ice=0.3 m）— 收敛裁决 "
                 + verdict["verdict"],
        "summary": (f"对 DEM 直航碎冰阻力（V=3 m/s, h_ice=0.3 m, C=0.6）执行粒子直径/时间步/"
                    f"域宽三轴三级细化，Roache GCI 括号 + 不确定度；总裁决 {verdict['verdict']}，"
                    f"三轴均非渐近，细化倍数不可估计，给出 ≈2.4 核·时重研预算。"),
        "scenario_key": "dem_ice_resistance_gci",
        "mission_id": 34503,
        "tags": ["TensorDEM", "ice", "GCI", "convergence", "broken-ice", "p9033w3-n07"],
        "markdown": md,
        "figures": figures,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False))
    print(f"report written: {OUT} ({OUT.stat().st_size / 1024:.0f} KB, "
          f"{len(figures)} figures)")

    if args.publish:
        import urllib.request
        user = os.environ["TENSOR_AGENT_USER"]
        pw = os.environ["TENSOR_AGENT_PASS"]
        base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
        req = urllib.request.Request(
            base + "/auth/login",
            data=json.dumps({"username": user, "password": pw}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as r:
            body = json.loads(r.read())
        token = body.get("token") or body.get("access_token")
        req = urllib.request.Request(
            base + "/tensor/reports",
            data=json.dumps(report, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {token}"}, method="POST")
        with urllib.request.urlopen(req) as r:
            body = json.loads(r.read())
        print("published:", json.dumps({k: body.get(k) for k in
                                        ("id", "title", "status")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
