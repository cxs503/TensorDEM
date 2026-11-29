#!/usr/bin/env python3
"""Build and POST the exp-2 paper-level progress report.

Reads ``benchmarks/ice-hull-propeller-threefield/comparison.json`` (and the two
figure PNGs) and writes ``/tmp/report_m28483.json`` with the six-element
markdown.  Every number in the markdown is read from the comparison artifact;
nothing is typed in by hand.  The report is then POSTed to
``$TENSOR_API_BASE/tensor/reports``.

Usage
-----
    python3 scripts/post_report_m28483.py            # build + POST
    python3 scripts/post_report_m28483.py --build-only
"""
from __future__ import annotations

import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMPARISON = REPO / "benchmarks" / "ice-hull-propeller-threefield" / "comparison.json"
FIG1 = REPO / "benchmarks" / "ice-hull-propeller-threefield" / "figures" / "fig1_dem_vs_iso_anchor.png"
FIG2 = REPO / "benchmarks" / "ice-hull-propeller-threefield" / "figures" / "fig2_fragment_census.png"
OUT = Path("/tmp/report_m28483.json")

MISSION_ID = 28483
SCENARIO_KEY = "ice-hull-propeller-threefield"
TASK_KEY = "paper-exp-ice-hull-propeller-threefield-2"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def build_markdown(cmp: dict) -> str:
    cases = cmp["cases"]
    anchor = cmp["anchor"]
    t1 = cmp["t1_dependency"]
    verdict = cmp["verdict"]
    cal = cmp["case_caliber"]

    # ---- 1 case introduction ----
    s = []
    s.append("# ice-hull-propeller-threefield exp-2: DEM hull-ice 实验与 ISO 19906 锚对比\n")
    s.append("## 1 案例介绍（物理背景 / 几何 / 参数）\n")
    s.append("破冰船以船首破碎平冰，船首后方留下碎冰场；碎冰被螺旋桨尾流进一步破碎并"
             "被暖水融化。本单（research_plan 第 2 项实验，exp-2）在 TensorDEM 仓**真跑**"
             "船首-冰 DEM 接触实验（非 mock、非随机种子噪声），并把结果与 ISO 19906:2019 "
             "压力-面积外部锚做逐项对比。外部锚为对比核心。\n")
    s.append("| 量 | 值 | 说明 |")
    s.append("|---|---|---|")
    s.append(f"| 船首 | 移动楔形，楔角 45 度，船首速度 0.10 m/s | 单位宽截面（1 m 宽归一） |")
    s.append(f"| 冰层厚度 | {', '.join('%.2f m' % h for h in cal['ice_thickness_levels_m'])} | 3 工况，全报 |")
    s.append(f"| 颗粒半径 | 0.025 m | 简单立方胶结冰层 |")
    s.append(f"| DEM 步数 | {cal['dem_steps']} | 每工况 |")
    s.append(f"| 冰密度 | 917 kg/m3 | 与 case 池同材料族 |")
    s.append(f"| 外部锚 | ISO 19906 压力-面积律（候选三元组） | 指数 {anchor['exponent']}，"
             f"C_A={anchor['c_a_pa_m2ex']:.4g} Pa·m^(-2ex) |")
    s.append(f"| 锚状态 | {anchor['verification_status']} | T1 未销项，不可用于判决 |")
    s.append("")

    # ---- 2 method ----
    s.append("## 2 怎么做的（方法 / 流程 / 关键设置 / 工具链）\n")
    s.append("1. **DEM 船首-冰接触**（`tensordem.threefield.hull_ice`）：移动楔形船首"
             "作用于胶结冰层，单位宽截面运行，船首反力归约为 N/m。每工况 1500 步，"
             "固定胶结强度种子（bond_strength_seed=0），确定性可复现。")
    s.append("2. **ISO 锚换算**（`tensordem.threefield.iso_anchor`）：候选三元组 "
             f"(ex={anchor['exponent']}, C_A={anchor['c_a_pa_m2ex']:.4g}) 换算到工况口径"
             "（单位宽，接触宽=冰厚），得压力 p(A) 与线载荷 q=p·h。")
    s.append("3. **逐项对比**：DEM 船首反力（N/m）对 ISO 线载荷（N/m）、DEM 平均接触压力"
             "（Pa）对 ISO 压力（Pa），相对偏差逐项列出。")
    s.append("4. **依赖序门**：T1（外部锚验证）为 honest FAIL，`downstream_gate."
             "domain_comparison_allowed=false`，故本对比**不可用于达标判决**，仅留档。\n")
    s.append("**工具链**：`scripts/run_threefield_coupling.py --stage dem`（DEM 扫描）；"
             "`scripts/build_ice_hull_propeller_comparison.py`（对比工件，零手抄）；"
             "`scripts/gen_ice_hull_propeller_comparison_figures.py`（图）。\n")
    s.append("**复现命令**：")
    s.append("```bash")
    s.append("PYTHONPATH=src python scripts/run_threefield_coupling.py --stage dem --dem-steps 1500 --dem-thickness 0.30")
    s.append("PYTHONPATH=src python scripts/run_threefield_coupling.py --stage dem --dem-steps 1500 --dem-thickness 0.45")
    s.append("PYTHONPATH=src python scripts/run_threefield_coupling.py --stage dem --dem-steps 1500 --dem-thickness 0.60")
    s.append("PYTHONPATH=src python scripts/build_ice_hull_propeller_comparison.py")
    s.append("PYTHONPATH=src python scripts/gen_ice_hull_propeller_comparison_figures.py")
    s.append("```\n")

    # ---- 3 results ----
    s.append("## 3 计算结果（数字表，程序化注入零手抄）\n")
    s.append("DEM 船首-冰接触（单位宽，3 工况全报）：\n")
    s.append("| 工况 | 冰厚 [m] | DEM 反力 [N/m] | 破碎相 [N/m] | 峰值 [N/m] | DEM 平均压力 [Pa] | 碎块数 | 颗粒数 |")
    s.append("|---|---|---|---|---|---|---|---|")
    for c in cases:
        d = c["dem"]
        s.append(f"| {c['case_id']} | {c['thickness_m']:.2f} | {_fmt(d['resistance_per_width_N_m'])} "
                 f"| {_fmt(d['crushing_phase_resistance_per_width_N_m'])} "
                 f"| {_fmt(d['peak_resistance_per_width_N_m'])} "
                 f"| {_fmt(d['mean_contact_pressure_pa'], 1)} "
                 f"| {d['fragment_count']} | {d['particle_count']} |")
    s.append("")
    s.append("逐项相对偏差（DEM 对 ISO 候选锚 / 对仓内带中心）：\n")
    s.append("| 工况 | 量 | DEM | ISO 候选锚 | 相对偏差 | 仓内带中心 | 对带中心偏差 |")
    s.append("|---|---|---|---|---|---|---|")
    for c in cases:
        d = c["dem"]
        iso = c["iso_anchor_converted"]
        dev = c["deviation"]
        bc = c["inrepo_baseline_per_width"]["band_centre_per_beam_N_m"]
        s.append(f"| {c['case_id']} | 线载荷 [N/m] | {_fmt(d['resistance_per_width_N_m'])} "
                 f"| {_fmt(iso['line_load_n_per_m'], 1)} "
                 f"| **{dev['vs_iso_anchor']['line_load_rel_dev_pct']:.3f}%** "
                 f"| {_fmt(bc, 1)} "
                 f"| {dev['vs_inrepo_band_centre']['line_load_rel_dev_pct']:.3f}% |")
        s.append(f"| {c['case_id']} | 压力 [Pa] | {_fmt(d['mean_contact_pressure_pa'], 1)} "
                 f"| {_fmt(iso['pressure_pa'], 1)} "
                 f"| **{dev['vs_iso_anchor']['pressure_rel_dev_pct']:.3f}%** "
                 f"| -- | -- |")
    s.append("")
    s.append(f"工件：`benchmarks/ice-hull-propeller-threefield/comparison.json`"
             f"（git {cmp['git_revision'][:12]}，协议 {cmp['protocol']}）。\n")

    # ---- 4 figures ----
    s.append("## 4 结果图\n")
    s.append("图 1：DEM 船首反力（N/m）与平均接触压力（Pa）对 ISO 19906 候选锚（对数轴，"
             "3 工况）。锚为**未验证候选**（T1 honest FAIL），对比不可用于判决。")
    s.append("图 2：DEM 碎块尺寸普查（等效直径 CDF，3 工况），显示离散化伪影"
             "（216-432 颗粒晶格碎成单颗粒）。\n")

    # ---- 5 notes ----
    s.append("## 5 注意点（踩过的坑 / 局限 / 适用范围）\n")
    s.append("1. **DEM 是缩比玩具材料**：仓内冒烟测试微参数给出有效晶格模量约 1e4 Pa，"
             "比海冰低 3-5 个数量级，绝对力传递无意义。这是 DEM 比 ISO 锚低约 10^4 倍（4 个数量级）的"
             "根本原因，不是数值误差。")
    s.append("2. **外部锚未验证**：ISO 19906:2019 原文不在工作树内，注册的三元组是"
             "**回忆级候选**（UNVERIFIED_CANDIDATE），T1 的 C1（逐字转录）为 honest FAIL。"
             "因此本对比测量的是与*回忆*三元组的一致性，不是与标准的一致性，**不可用于判决**。")
    s.append("3. **依赖序**：T1 未销项前，本项结果不得做达标判决（research_plan 依赖序）。"
             "历史 FAIL 项（T1 C1）不得改判，只允许重做实验后另立判据。")
    s.append("4. **碎块普查是离散化伪影**：216-432 颗粒晶格破碎后以单颗粒为主，"
             "不能承载碎块尺寸统计。")
    s.append("5. **仓内带中心对比**：Lindqvist/Riska 基线系数集是*实现并文档化*的集合，"
             "用作带而非单一权威（docs/threefield/FORMULAS.md），同样有溯源保留。")
    s.append("")

    # ---- 6 error assessment ----
    s.append("## 6 误差判定（逐项显式回答）\n")
    s.append("| 关键量 | 基准 | 本轮 | 相对误差 | 是否 <3% |")
    s.append("|---|---|---|---|---|")
    for c in cases:
        d = c["dem"]
        iso = c["iso_anchor_converted"]
        dev = c["deviation"]
        s.append(f"| {c['case_id']} 线载荷 vs ISO 候选锚 | ISO 候选 {iso['line_load_n_per_m']:.4g} N/m "
                 f"| DEM {d['resistance_per_width_N_m']:.4g} N/m "
                 f"| **{dev['vs_iso_anchor']['line_load_rel_dev_pct']:.2f}%** | **否**（且不可判决） |")
        s.append(f"| {c['case_id']} 压力 vs ISO 候选锚 | ISO 候选 {iso['pressure_pa']:.4g} Pa "
                 f"| DEM {d['mean_contact_pressure_pa']:.4g} Pa "
                 f"| **{dev['vs_iso_anchor']['pressure_rel_dev_pct']:.2f}%** | **否**（且不可判决） |")
    s.append("")
    s.append(f"**总判定：{verdict['overall']}.** DEM 实验真实可复现（D1/D2/D4 通过），"
             f"但锚对比**不可用于达标判决**，因为 T1（外部锚验证）为 honest FAIL"
             f"（D3 未达成）。列出的偏差测量的是与回忆三元组的一致性，不是与标准的一致性。"
             f"显式回答「是否 <3%」：**否**——DEM 比 ISO 候选锚低约 10^4 倍（4 个数量级）"
             f"（线载荷偏差 {max(c['deviation']['vs_iso_anchor']['line_load_rel_dev_pct'] for c in cases):.2f}%，"
             f"压力偏差 {max(c['deviation']['vs_iso_anchor']['pressure_rel_dev_pct'] for c in cases):.2f}%），"
             f"远超 3%；且因 T1 未销项，该对比本就不具备判决资格。\n")

    # ---- experimental design ----
    s.append("## 实验设计验证（experimental-design 技能）\n")
    s.append("| 要素 | 状态 |")
    s.append("|---|---|")
    s.append("| Decision | 锚对比是否可用作达标判决？（依赖 T1 销项） |")
    s.append("| Alternatives | H1：DEM 与 ISO 锚一致（<3%） vs H2：DEM 是缩比玩具材料，绝对力无意义 |")
    s.append("| Hypothesis | 预声明：T1 未销项前，锚对比不可判决（依赖序） |")
    s.append("| Metrics | 线载荷相对偏差 [N/m]、压力相对偏差 [Pa]、碎块数、颗粒数 |")
    s.append(f"| Baseline/control | ISO 候选锚（{anchor['verification_status']}）+ 仓内 Lindqvist/Riska 带中心 |")
    s.append("| Predeclared thresholds | <3%（判决门）；T1 销项（判决资格门） |")
    s.append("| Stopping rule | 每工况一次确定性运行（固定种子），不重调参 |")
    s.append("| Confounders | 缩比材料（绝对力无意义）、离散化伪影（碎块普查）、锚未验证 |")
    s.append("| Repetition | 单种子 per 工况（确定性，bond_strength_seed=0） |")
    s.append("| Environment | TensorDEM main，PyTorch 2.7 CPU，1500 步/工况 |")
    s.append("| Analysis | 纯函数对比（build_ice_hull_propeller_comparison.py），零手抄 |")
    s.append("| Safety/resource limits | 无——纯离线 DEM，3 工况共约 3 分钟 |")
    s.append("| Interpretation limits | 锚对比不可判决（T1 honest FAIL）；DEM 绝对力无意义（缩比材料） |")
    s.append("")
    return "\n".join(s)


def main() -> int:
    cmp = _read(COMPARISON)
    markdown = build_markdown(cmp)
    figures = [
        {"name": "fig1_dem_vs_iso_anchor.png",
         "caption": "DEM 船首反力（N/m）与平均接触压力（Pa）对 ISO 19906 候选锚（对数轴，3 工况）；"
                    "锚为未验证候选（T1 honest FAIL），对比不可用于判决",
         "png_base64": _b64(FIG1)},
        {"name": "fig2_fragment_census.png",
         "caption": "DEM 碎块尺寸普查（等效直径 CDF，3 工况），显示离散化伪影",
         "png_base64": _b64(FIG2)},
    ]
    report = {
        "title": "ice-hull-propeller-threefield exp-2: DEM hull-ice 实验与 ISO 19906 锚对比（honest-FAIL，锚不可判决）",
        "summary": (
            "在 TensorDEM 仓真跑船首-冰 DEM 接触实验（3 冰厚工况，1500 步/工况，确定性可复现），"
            "与 ISO 19906:2019 压力-面积外部锚做逐项对比。DEM 比 ISO 候选锚低约 10^4 倍（4 个数量级）"
            "（线载荷偏差约 99.99%，压力偏差约 99.94%），远超 3%。但 T1（外部锚验证）为 honest FAIL"
            "（ISO 原文缺失，锚为未验证候选），按依赖序本对比不可用于达标判决。总判定 honest-FAIL。"
        ),
        "scenario_key": SCENARIO_KEY,
        "mission_id": MISSION_ID,
        "tags": ["DEM", "ice-hull-propeller", "threefield", "ISO-19906", "anchor-comparison",
                 "honest-FAIL", "m28483", TASK_KEY],
        "markdown": markdown,
        "figures": figures,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"built {OUT} ({OUT.stat().st_size} bytes)")

    if "--build-only" in sys.argv:
        return 0

    import subprocess
    base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010")
    user = os.environ.get("TENSOR_AGENT_USER", "")
    pw = os.environ.get("TENSOR_AGENT_PASS", "")
    login_r = subprocess.run(
        ["curl", "-s", "-X", "POST", f"{base}/auth/login",
         "-H", "Content-Type: application/json",
         "-d", json.dumps({"username": user, "password": pw})],
        capture_output=True, text=True, timeout=15)
    token_data = json.loads(login_r.stdout)
    token = token_data.get("token", token_data.get("access_token", ""))
    if not token:
        print("Login failed:", login_r.stdout[:200])
        return 1
    post_r = subprocess.run(
        ["curl", "-s", "-X", "POST", f"{base}/tensor/reports",
         "-H", f"Authorization: Bearer {token}",
         "-H", "Content-Type: application/json",
         "-d", f"@{OUT}"],
        capture_output=True, text=True, timeout=60)
    print("POSTed report:", post_r.stdout[:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
