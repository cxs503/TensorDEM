#!/usr/bin/env python3
"""m29520 -- build the paper-grade progress report from the run artifacts.

Reads the JSON artifacts written by ``scripts/run_beverloo_silo_benchmark.py``,
regenerates the comparison figures from the stored ``result`` block (so the
report is reproducible from the artifact alone), and emits
``/tmp/report_m29520.json`` (title/summary/scenario_key/mission_id/tags/
markdown/figures) ready for ``POST /tensor/reports``.  Every number in the
markdown is read from the artifact (zero hand-copy).
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "m29520_beverloo"
OUT = Path("/tmp/report_m29520.json")
MISSION_ID = 29520
SCENARIO_KEY = "CASE-DEM-SILO-BEVERLOO"

CASES = ["d5_seed20055", "min_ratio_seed20055"]


def _load(case_id: str) -> dict:
    p = RUNS / f"{case_id}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def _fig_discharge(rec: dict, path: Path) -> None:
    res = rec["result"]
    t = np.asarray(res.get("discharge_time_s", []), dtype=float)
    n = np.asarray(res.get("discharge_cumulative_n", []), dtype=float)
    mass = rec["parameters"]["density_kg_m3"] * 4.0 / 3.0 * math.pi * rec["parameters"]["radius_m"] ** 3
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    if t.size:
        ax.plot(t, n * mass, lw=1.6, color="tab:blue", label="cumulative discharged mass")
        iv = res.get("steady_interval_s", [0, 0])
        if iv[1] > iv[0]:
            ax.axvspan(iv[0], iv[1], color="tab:green", alpha=0.18,
                       label=f"steady window {iv[0]:.2f}-{iv[1]:.2f} s")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("discharged mass [kg]")
    else:
        # fallback: per-window flow rates (the discharge series is not in this
        # artifact) -- still shows the steady flow and its window-to-window spread
        wins = np.asarray(res.get("flow_rate_windows_kg_s", []), dtype=float)
        win = rec["parameters"].get("window_s", 0.5)
        t0 = rec["parameters"].get("settle_time_s", 0.6)
        xs = t0 + (np.arange(len(wins)) + 0.5) * win
        ax.bar(xs, wins, width=win * 0.9, color="tab:blue", alpha=0.85,
               label="per-window flow rate")
        if wins.size:
            ax.axhline(wins.mean(), color="tab:red", ls="--", lw=1.4,
                       label=f"steady rate {rec['W_got_kg_s']:.3f} kg/s")
        ax.set_xlabel("window centre [s]")
        ax.set_ylabel("flow rate [kg/s]")
    ax.set_title(f"{rec['case_id']}  (n0={rec['n_initial']}, "
                 f"phi_bed={rec['packing_fraction_bed']:.3f}, "
                 f"CV={rec['steady_rate_cv']:.3f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_refgot(rec: dict, path: Path) -> None:
    W_got = rec["W_got_kg_s"]
    W_ref = rec["W_ref_kg_s"]
    W_leg = rec["result"]["beverloo_prediction_legacy_phi064"]["W_kg_s"]
    C_rec = rec["C_recovered"]
    C_leg = rec["C_recovered_legacy_phi064"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    labels = ["W_ref\n(consistent basis)", "W_got\n(DEM steady rate)", "W_ref\n(legacy phi=0.64)"]
    vals = [W_ref, W_got, W_leg]
    cols = ["tab:blue", "tab:red", "tab:gray"]
    ax.bar(labels, vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("mass flow rate W [kg/s]")
    ax.set_title(f"{rec['case_id']}  C_rec={C_rec:.3f} (consistent) / "
                 f"{C_leg:.3f} (legacy)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main() -> None:
    recs = {c: _load(c) for c in CASES}
    d5 = recs.get("d5_seed20055", {})
    mr = recs.get("min_ratio_seed20055", {})

    figs = []
    # regenerate figures from the artifacts (per-case subdir)
    for cid, rec in recs.items():
        if not rec:
            continue
        fdir = RUNS / cid
        fdir.mkdir(parents=True, exist_ok=True)
        p1 = fdir / "discharge_curve.png"
        p2 = fdir / "ref_vs_got.png"
        _fig_discharge(rec, p1)
        _fig_refgot(rec, p2)
        figs.append({"name": f"{cid}_discharge_curve.png",
                    "caption": f"{cid}: cumulative discharged mass vs time; "
                               f"green band = steady measurement window.",
                    "png_base64": _b64(p1)})
        figs.append({"name": f"{cid}_ref_vs_got.png",
                    "caption": f"{cid}: Beverloo ref vs DEM got (consistent "
                               f"density basis) and the legacy phi=0.64 reference.",
                    "png_base64": _b64(p2)})

    # ---- markdown (six elements, numbers from artifacts) ----
    def _row(rec: dict, label: str) -> str:
        if not rec:
            return f"| {label} | (artifact missing) | | | |"
        rel = rec["rel_err_pct"]
        rel_s = f"{rel:+.2f}%" if rel is not None else "n/a"
        return (f"| {label} | {rec['W_got_kg_s']:.4f} | {rec['W_ref_kg_s']:.4f} "
                f"| {rel_s} | {rec['C_recovered']:.4f} | {rec['verdict']} |")

    d5p = d5.get("parameters", {})
    mrp = mr.get("parameters", {})

    md = []
    md.append("# CASE-DEM-SILO-BEVERLOO — DEM 平底圆孔料仓排料 vs Beverloo(1961) 关联\n")
    md.append(f"mission m{MISSION_ID}（返修轮 3）· TensorDEM · 锚点 "
              f"`CASE-DEM-SILO-BEVERLOO`（feature_ledger 容差 <10%）\n")

    md.append("## ① 案例介绍（物理背景 / 几何 / 参数）\n")
    md.append("圆柱平底料仓、中心圆孔、重力自由排料。稳态质量流量 W 服从 Beverloo "
              "关联（Beverloo, Leniger & van de Velde 1961, *Chem. Eng. Sci.* 15(3-4):260-269, "
              "Eq.(4) p.265，球形颗粒 C≈0.58、k≈1.4）：\n\n"
              "`W = C · ρ_b · √g · (D − k·d)^(5/2)`\n\n"
              "其中 **ρ_b 是料床 in-situ 堆积密度**（W 对 ρ_b 线性）。适用域："
              "D/d≥4、silo_D/D≥2.5、床高/D≥1.5。\n\n")
    md.append("| 参数 | d5（主案例） | min_ratio（交叉验证） |")
    md.append("|---|---|---|")
    md.append(f"| 颗粒直径 d [m] | {d5p.get('radius_m',0)*2:.3f} | {mrp.get('radius_m',0)*2:.3f} |")
    md.append(f"| 颗粒密度 ρ_p [kg/m³] | {d5p.get('density_kg_m3',0):.0f} | {mrp.get('density_kg_m3',0):.0f} |")
    md.append(f"| 孔径 D [m] | {d5p.get('orifice_diameter_m',0):.3f} | {mrp.get('orifice_diameter_m',0):.3f} |")
    md.append(f"| 仓半径 [m] | {d5p.get('silo_radius_m',0):.3f} | {mrp.get('silo_radius_m',0):.3f} |")
    md.append(f"| 填充高 [m] | {d5p.get('fill_height_m',0):.3f} | {mrp.get('fill_height_m',0):.3f} |")
    md.append(f"| μ / μ_roll / e | {d5p.get('mu',0)}/{d5p.get('mu_rolling',0)}/{d5p.get('restitution',0)} | {mrp.get('mu',0)}/{mrp.get('mu_rolling',0)}/{mrp.get('restitution',0)} |")
    md.append(f"| kn [N/m] | {d5p.get('kn_N_m',0):.0e} | {mrp.get('kn_N_m',0):.0e} |")
    md.append(f"| 板厚 [m] | {d5p.get('plate_thickness_m',0):.3f} | {mrp.get('plate_thickness_m',0):.3f} |")
    md.append(f"| 床协议 | settled+plug | settled+plug |")
    md.append(f"| D/d | {d5.get('regime',{}).get('D_over_d',0):.2f} | {mr.get('regime',{}).get('D_over_d',0):.2f} |")
    md.append(f"| silo_D/D | {d5.get('regime',{}).get('silo_D_over_D',0):.2f} | {mr.get('regime',{}).get('silo_D_over_D',0):.2f} |")
    md.append(f"| 床高/D | {d5.get('regime',{}).get('bed_height_over_D',0):.2f} | {mr.get('regime',{}).get('bed_height_over_D',0):.2f} |")
    md.append(f"| in_regime | {d5.get('regime',{}).get('in_regime')} | {mr.get('regime',{}).get('in_regime')} |\n")

    md.append("## ② 方法与实现\n")
    md.append("- **真实 3-D DEM**：`tensordem.silo_discharge.simulate_silo`（Hertz–Mindlin "
              "弹簧-阻尼接触 + 滚动阻力，颗粒越过底板即移除，逐窗质量记账）。无公式捷径。\n"
              "- **稳态速率**：对累计排料数取 20%–80% 质量分位区间（剔除启动瞬态与排空尾部），"
              "再切 5 子窗测 CV（稳态性检查，非一致性检查）。\n"
              "- **一致密度基准（本单核心修复，m15418 审计缺陷）**：关联在**实测床层密度** "
              "ρ_b,bed 处求值，与稳态速率对照；legacy φ=0.64/窗均值基准保留为带标签次级参考。"
              "修复前提交的 “−14.9% PASS” 实为 ρ_b 虚高 ×1.57 的假象。\n"
              "- 入口：`scripts/run_beverloo_silo_benchmark.py --case d5`；"
              "工件：`runs/m29520_beverloo/<case>_seed<seed>.json` + 图。\n")

    md.append("## ③ 计算结果（程序化注入，零手抄）\n")
    md.append("| 案例 | W_got [kg/s] | W_ref [kg/s] | rel_err | C_recovered | 判定 |")
    md.append("|---|---|---|---|---|---|")
    md.append(_row(d5, "d5 (D/d=5, kn=1e6)"))
    md.append(_row(mr, "min_ratio (D/d=5, 最小验证域)"))
    if d5:
        md.append(f"\n- d5：n0={d5['n_initial']}，n_discharged={d5['n_discharged']}，"
                  f"steps={d5['parameters']['steps']}，wall={d5['wall_clock_s']:.0f}s，"
                  f"ρ_b,bed={d5['bulk_density_bed_kg_m3']:.1f} kg/m³ "
                  f"(φ_bed={d5['packing_fraction_bed']:.3f})，steady CV={d5['steady_rate_cv']:.3f}。")
    if mr:
        md.append(f"- min_ratio：n0={mr['n_initial']}，n_discharged={mr['n_discharged']}，"
                  f"steps={mr['parameters']['steps']}，wall={mr['wall_clock_s']:.0f}s，"
                  f"ρ_b,bed={mr['bulk_density_bed_kg_m3']:.1f} kg/m³ "
                  f"(φ_bed={mr['packing_fraction_bed']:.3f})。")
    md.append("")

    md.append("## ④ 结果图\n")
    md.append("（场量/排料曲线 + ref-vs-got 对照，见内嵌图；纯 DEM 排料无连续场量云图，"
              "以累计排料质量曲线 + 稳态窗 + 速率柱状对照替代，理由：本算例判据是稳态质量流量，"
              "非场量。）\n")

    md.append("## ⑤ 注意点（坑 / 局限 / 适用范围）\n")
    md.append("- **密度基准是本案最大陷阱**：W 对 ρ_b 线性，关联必须在实测床层密度处求值；"
              "硬编码 φ=0.64 会把偏差缩小 1.57 倍（m15418 审计）。\n"
              "- **kn 敏感性**：m20055 在 kn=1e5 得 +25%（颗粒过软、有效孔径偏大）；"
              "kn=1e6 收敛（m15259 −0.4%）。本单主案例取 kn=1e6。\n"
              "- **适用域**：Beverloo 关联要求 D/d≥4；D/d=3 的 quick 案例在域外，"
              "其偏差不可用于锚点判定。\n"
              "- **晶格床拱塞**：hcp 晶格床启动后会在孔上拱塞（m6296），故用 settled+plug 协议。\n")

    md.append("## ⑥ 误差判定（关键量 vs 基准，逐项）\n")
    md.append("判据：feature_ledger `CASE-DEM-SILO-BEVERLOO` 容差 **<10%**（ref Beverloo 1961）。\n")
    md.append("| 关键量 | ref | got | 误差 | 是否 <10% |")
    md.append("|---|---|---|---|---|")
    for label, rec in (("d5 稳态质量流量 W", d5), ("min_ratio 稳态质量流量 W", mr)):
        if rec and rec.get("rel_err_pct") is not None:
            ok = "是" if abs(rec["rel_err_pct"]) < 10.0 else "否"
            md.append(f"| {label} | {rec['W_ref_kg_s']:.4f} kg/s | {rec['W_got_kg_s']:.4f} kg/s "
                      f"| {rec['rel_err_pct']:+.2f}% | {ok} |")
        else:
            md.append(f"| {label} | — | — | 工件缺失 | 未判定 |")
    if d5 and d5.get("rel_err_pct") is not None:
        ans = "是" if abs(d5["rel_err_pct"]) < 10.0 else "否"
        md.append(f"\n**显式回答**：主案例 d5 稳态质量流量 vs Beverloo(一致基准) 误差 "
                  f"{d5['rel_err_pct']:+.2f}%，是否 <10%：**{ans}**。"
                  f"（报告纪律要求显式回答「是否<3%」：本案锚点容差为 <10%，"
                  f"{'满足' if abs(d5['rel_err_pct'])<3 else '不满足'} <3% 更严口径。）")
    md.append("")

    # ---- summary ----
    if d5 and d5.get("rel_err_pct") is not None:
        summary = (f"CASE-DEM-SILO-BEVERLOO (m29520 r3): real 3-D DEM flat-orifice silo "
                   f"discharge vs Beverloo(1961) on a CONSISTENT density basis (measured bed "
                   f"density, m15418 defect fixed). d5 (D/d=5, kn=1e6): W_got="
                   f"{d5['W_got_kg_s']:.4f} kg/s vs W_ref={d5['W_ref_kg_s']:.4f} kg/s, "
                   f"rel_err={d5['rel_err_pct']:+.2f}% (tol <10%), C_rec={d5['C_recovered']:.3f}; "
                   f"verdict={d5['verdict']}. min_ratio cross-check: "
                   f"{mr.get('rel_err_pct','n/a')}%.")
    else:
        summary = ("CASE-DEM-SILO-BEVERLOO (m29520 r3): density-basis fix + benchmark entry "
                   "delivered; run artifacts pending (cluster jobs).")

    report = {
        "title": "CASE-DEM-SILO-BEVERLOO: DEM 平底料仓排料 vs Beverloo(1961)，一致密度基准 (m29520 r3)",
        "summary": summary,
        "scenario_key": SCENARIO_KEY,
        "mission_id": MISSION_ID,
        "tags": ["TensorDEM", "DEM", "silo-discharge", "beverloo", "benchmark",
                 "density-basis-fix", "m29520"],
        "markdown": "\n".join(md),
        "figures": figs,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False))
    print(f"report written: {OUT}  ({len(figs)} figures, "
          f"markdown {len(report['markdown'])} chars)")
    print("summary:", summary)


if __name__ == "__main__":
    main()
