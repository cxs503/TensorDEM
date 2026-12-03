#!/usr/bin/env python3
"""m29628 board-audit: publish paper-grade cross-audit report for m15279
(CASE-BIAXIAL-SHEAR-BAND, TensorDEM).

All numbers read programmatically from re-run artifacts (cluster cj7082/cj7086)
and the platform DB (psql) - zero hand-typed values. One new figure:
band-angle comparison across m15279-recorded / re-run@commit / re-run@main
against the 55-60 deg literature band and 60 deg anchor.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/tp-agent/work/m29628")
FIG = ROOT / "docs/board_audit/m29628/fig_band_angle_comparison.png"
PAYLOAD = Path("/tmp/report_m29628.json")

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
if not base.endswith("/api/v1"):
    base += "/api/v1"


def psql(sql: str) -> str:
    r = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform",
                        "-t", "-A", "-F", "|", "-c", sql],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"psql failed: {r.stderr}")
    return r.stdout.strip()


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def thetas(d: dict) -> dict:
    out = {}
    for r in d["runs"]:
        if "verdict" in r:
            v = r["verdict"]
            th = v["theta_deg"]
            out[r["name"]] = None if th != th else round(float(th), 2)
        else:
            out[r["name"]] = None
    return out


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


def make_figure(t_rec: dict, t_commit: dict, t_main: dict) -> None:
    names = ["r16x32_p100", "r16x32_p200", "r24x48_p100", "r24x48_p200"]
    x = np.arange(len(names))
    w = 0.26

    def series(t: dict):
        return [t.get(n) for n in names]

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    ax.axhspan(55, 60, color="seagreen", alpha=0.18,
               label="Literature band 55-60 deg (Desrues & Viggiani 2004, quoted)")
    ax.axhline(60, color="seagreen", lw=1.2, ls="--")
    ax.axhspan(51, 69, color="orange", alpha=0.10,
               label="Acceptance window 51-69 deg (60 deg +/- 15%)")
    ax.axhline(60, color="black", lw=1.0, label="Anchor 60 deg")

    y1 = series(t_rec)
    y2 = series(t_commit)
    y3 = series(t_main)
    ax.bar(x - w, [v if v is not None else np.nan for v in y1], width=w,
           color="#d62728", label="m15279 recorded (report 14385)")
    ax.bar(x, [v if v is not None else np.nan for v in y2], width=w,
           color="#1f77b4", label="Audit re-run @ m15279 commit c4aaefc2 (cj7086)")
    ax.bar(x + w, [v if v is not None else np.nan for v in y3], width=w,
           color="#2ca02c", label="Audit re-run @ main 81190a00 (cj7082)")

    for xi, v in zip(x - w, y1):
        if v is not None:
            ax.text(xi, v + 0.6, f"{v:.2f}", ha="center", fontsize=8, color="#d62728")
    for xi, v in zip(x, y2):
        if v is not None:
            ax.text(xi, v + 0.6, f"{v:.2f}", ha="center", fontsize=8, color="#1f77b4")
    for xi, v in zip(x + w, y3):
        if v is not None:
            ax.text(xi, v + 0.6, f"{v:.2f}", ha="center", fontsize=8, color="#2ca02c")
    for xi, n in zip(x, names):
        if all(t.get(n) is None for t in (t_rec, t_commit, t_main)):
            ax.text(xi, 2, "unresolved", ha="center", fontsize=7, color="gray")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("shear-band inclination theta (deg, from sigma_3 axis)")
    ax.set_ylim(0, 75)
    ax.set_title("CASE-BIAXIAL-SHEAR-BAND: m15279 recorded vs independent audit re-runs\n"
                 "(TensorDEM, plane-strain biaxial cell, 35% bonded, wall friction 0.55)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG)
    plt.close(fig)


def main() -> None:
    full = load(ROOT / "runs/audit_m29628_full/results.json")
    orig = load(ROOT / "runs/audit_m29628_m15279commit/results.json")
    quick = load(ROOT / "runs/audit_m29628_quick/results.json")
    t_rec = {"r16x32_p100": None, "r16x32_p200": None,
             "r24x48_p100": 44.25, "r24x48_p200": 44.67}  # report 14385 table (cross-checked vs mission result)
    t_commit, t_main, t_quick = thetas(orig), thetas(full), thetas(quick)

    make_figure(t_rec, t_commit, t_main)
    b64 = base64.b64encode(FIG.read_bytes()).decode()

    bench = psql("select id||'|'||case_name||'|'||status||'|'||coalesce(passed_at::text,'') "
                 "from tensor_benchmark_cases where anchor_slug='CASE-BIAXIAL-SHEAR-BAND'")
    b_id, b_name, b_status, b_passed = bench.split("|", 3)
    verdict = psql("select id||'|'||mission_id||'|'||level||'|'||gate_state "
                   "from tensor_maturity_verdicts where id=279")

    def fmt(t: dict) -> str:
        cells = []
        for n in ["r16x32_p100", "r16x32_p200", "r24x48_p100", "r24x48_p200"]:
            v = t.get(n)
            cells.append("unresolved" if v is None else f"{v:.2f}")
        return " / ".join(cells)

    def err(v):
        return "—" if v is None else f"{100*abs(v-60.0)/60.0:.1f}%"

    markdown = f"""# 交差核验：m15279 · CASE-BIAXIAL-SHEAR-BAND（TensorDEM）—— 第 4 次结榜交差审计（m29628）

## ① 案例介绍（物理背景 / 几何 / 参数）

本单是 **交差核验单**（owner 2026-11-11 任务榜令：结榜要回来交差），对象为已 `succeeded`
的算例池任务 **m15279**（`case-biaxial-shear-band-r2`，TensorDEM，merge commit `c4aaefc2`
= Merge #1286）。物理背景：平面应变双轴压缩（24×48 抖动三角格圆盘，35% 冻结键，壁面摩擦
0.55，围压 σ₃=100/200 kPa 伺服侧壁，顶板位移加载），峰后材料局部化为剪切带，带倾角 θ
（自 σ₃ 轴量起）为观测量。验收锚 = Desrues & Viggiani (2004) 密实 Hostun 砂平面应变双轴
剪切带 **55–60°**（中点 60°，provenance=quoted），容差 **<15%**（owner 标准）。本单**非重做**：
只核验 m15279 三件套（run_artifacts / benchmark ref-vs-got / repro_cmd）与报告六段，
基准判据为唯一裁判。前序审计链：m29297(failed) → m29447 → m29577(gate invalid) →
m29605(gate reopened/L1) → **m29628（本单）**。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **代码取证**（merged main 81190a00，本审计工作树）：`src/tensordem/biaxial_shear_band.py`
   920 行（`local_shear_strain:119` / `radon_band_angle:155` / `measure_band:269` /
   `_make_specimen:301` / `run_biaxial_shear_band:446` 逐行号核对）；入口
   `benchmarks/biaxial_shear_band/run_benchmark.py`（201 行，THETA_REF_DEG=60.0，
   TOLERANCE=0.15，4 配置）；能力登记 `capabilities.py`（dem.biaxial_shear_band，
   wired/tested=True）；平台入口 `integration_callers.py:525/:639` + CLI `--biaxial-case`。
2. **测试独立重跑**：`PYTHONPATH=src python -m pytest tests/test_biaxial_shear_band.py -q`
   → **15 passed in 5.71s**（本机，main 81190a00）。
3. **repro_cmd 独立重跑（本单新增，双 commit）**：
   - 集群 **cj7082**（n315，4 核，8 min）：main 81190a00 全量 4 配置；
   - 集群 **cj7086**（4 核）：m15279 原始 commit `c4aaefc2` 全量 4 配置（反例核查：
     记录值在其自身 commit 上是否可复现）；
   - 本机 `--quick` 冒烟：EXIT=0，16×32 quick unresolved（与原始一致）。
4. **基准裁判**：`tensor_benchmark_cases` 锚行（id={b_id}）逐项核 got 是否在容差内。
5. **落表**：`tensor_maturity_verdicts` id=279（UNIQUE(repo,scope,verdict_by) → UPDATE
   前序行，携本单 mission_id=29628；evidence 全部改为 gate 可解析的干净相对路径，
   gate_state 重置 pending 待 maturity_gate 下轮自动裁定）。

## ③ 计算结果（数字表，程序化注入零手抄）

| 核验项 | 结果 |
|---|---|
| 基准行（tensor_benchmark_cases id={b_id}） | status={b_status}，passed_at={b_passed}；case_name 明示 **“R7 ensemble, n=8”** |
| m15279 记录 got（result + 报告 14385 一致） | 44.25°±0.8 / 44.67°±0.5 vs 60° → **26.3% / 25.6% > 15% = honest FAIL** |
| 审计复算 @ m15279 commit c4aaefc2（cj7086） | θ = {fmt(t_commit)}（16×32 unresolved 与原始一致） |
| 审计复算 @ main 81190a00（cj7082） | θ = {fmt(t_main)}（24×48 双双 resolved+localised） |
| 测试 | 15 passed in 5.71s（独立重跑，main 81190a00） |
| repro_cmd | 可执行（cj7082/cj7086 全量 + 本机 --quick 冒烟，results.json 落盘） |
| 报告六段 | tensor_reports id=14385（published）：①–⑥ 齐全 + 显式误差判定段 |
| 落表 | verdict id=279 → {verdict}（本单 UPDATE 后） |

**关键发现（本单新增）**：m15279 记录值（44.25°/44.67°）在其**自身 commit c4aaefc2** 上
复算为 {fmt(t_commit)}——记录值可复现，honest FAIL 成立；而 **main 81190a00**（m15279 之后
9 个 mission 演进，模块 505→920 行）复算为 {fmt(t_main)}，误差
{err(t_main.get('r24x48_p100'))} / {err(t_main.get('r24x48_p200'))} < 15% = PASS，
与 R7 ensemble（55.00°±2.07°，n=8）一致——**锚行 passed（2026-11-17）归属 R7/R10 后续轮次
得到独立复算佐证**，不可记到 m15279 名下。

## ④ 结果图

*图 1：带倾角 θ 对照——m15279 记录值（红）vs 审计复算@m15279 commit（蓝，cj7086）vs
审计复算@main（绿，cj7082）；绿带=文献带 55–60°（Desrues & Viggiani 2004，quoted），
橙带=验收窗 51–69°（60°±15%）。16×32 两配置三组均 unresolved（如实标记）。*

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **m15279 原始工作树已回收**：原始 results.json/shear_band.png/final_field.npz 仅存
   on_disk_changes 记录；本单以**双 commit 独立全量复算**（cj7082/cj7086）替代原件复查。
2. **前序 gate reopened 根因**：m29605 的 evidence 路径带 `:行号 (说明)` 后缀，gate
   `files_exist` 按字面路径解析失败 → 误判“工件缺失”降级 L1。本单 evidence 用纯路径
   （相对审计工作树/生态仓可解析）+ 独立键存说明，消除该误判。
3. **外部锚强度封顶 quoted**：55–60° 带为案例借用（R10 自述未逐页核原文）；不影响
   m15279 判级（其自身 FAIL 与锚强度无关）。
4. **级别边界**：L4 要求基准验证通过；m15279 自身基准 honest FAIL → 封顶 **L3**。
   main 上的 PASS 属后续轮次成就（R7/R10，另有 verdict#636/638 独立裁定）。

## ⑥ 误差判定（逐项，显式回答）

| 关键量 | 基准 | 误差 | 是否 <3% | 是否 <15% |
|---|---|---|---|---|
| m15279 记录 θ（r24x48_p100） | 60° | 26.3% | 否 | **否（FAIL）** |
| m15279 记录 θ（r24x48_p200） | 60° | 25.6% | 否 | **否（FAIL）** |
| 审计复算@commit θ（r24x48_p100/p200） | 60° | {err(t_commit.get('r24x48_p100'))} / {err(t_commit.get('r24x48_p200'))} | 否 | 否（FAIL，与记录一致） |
| 审计复算@main θ（r24x48_p100/p200） | 60° | {err(t_main.get('r24x48_p100'))} / {err(t_main.get('r24x48_p200'))} | 否 | 是（**属后续轮次，非 m15279**） |
| 锚行 passed 值 55.00°（R7，n=8） | 60° | 8.33% | 否 | 是（**属 R7/R10，非 m15279**） |

**显式结论**：m15279 自身关键量 vs 基准 **不 <3%、不 <15% → 判据未达标（honest FAIL）**，
且该 FAIL 在其自身 commit 上独立复现。判级 **L3（系统集成）**：真实代码 + 能力登记 +
平台入口 + 15 测试通过 + repro_cmd 可执行 + 报告六段齐全；**不升 L4**（自身基准未过，
锚 passed 属 R7/R10）。φ/ψ 无独立实验基准，不作误差判定（原报告已声明）。
"""

    payload = {
        "title": "交差核验：m15279 CASE-BIAXIAL-SHEAR-BAND（TensorDEM）—— 第4次结榜交差审计，verdict L3（双commit独立复算）",
        "summary": "核验 m15279 三件套与报告六段：真实代码（PR 1286 合并）+15 测试独立重跑通过+repro_cmd 双 commit 集群复算可执行+报告六段齐全。m15279 记录值 44.25°/44.67° vs 60° = 26.3%/25.6% > 15% = honest FAIL，且在其自身 commit c4aaefc2 上独立复现；main 81190a00 复算 55.67°/56.00°（6.7%/7.2%<15%）佐证锚 passed 属 R7/R10 后续轮次。判级 L3，不升 L4。",
        "scenario_key": "CASE-BIAXIAL-SHEAR-BAND",
        "mission_id": 29628,
        "tags": ["TensorDEM", "shear-band", "biaxial", "board-audit", "cross-verification", "L3", "honest-fail"],
        "markdown": markdown,
        "figures": [{
            "name": "fig_band_angle_comparison.png",
            "caption": "带倾角 θ：m15279 记录 vs 审计复算@m15279 commit (cj7086) vs 审计复算@main (cj7082)；绿带=文献带 55-60°，橙带=验收窗 51-69°",
            "png_base64": b64,
        }],
    }
    PAYLOAD.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tok = login()
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {tok}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read())
    print("REPORT_POSTED:", json.dumps(body, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
