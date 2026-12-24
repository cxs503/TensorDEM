#!/usr/bin/env python
"""m35007 — build and post the paper-grade report (numbers injected from
results.json / verdict.json, zero hand-copy)."""
from __future__ import annotations

import base64
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "artifacts" / "DEM-PLANE-SHEAR-MUI-FULLCURVE"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "plane_shear_mu_i"))
from reference_archive import archived_law  # noqa: E402

BASE = os.environ.get("TENSOR_API_BASE", "").rstrip("/")
USER = os.environ.get("TENSOR_AGENT_USER", "")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")


def post(path: str, body: dict, token: str | None = None) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {token}"} if token else {})},
        method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def main() -> int:
    login = post("/auth/login", {"username": USER, "password": PASS})
    token = login.get("access_token") or login.get("token")
    if not token:
        raise SystemExit("login failed")

    results = json.loads((ART / "results.json").read_text())
    verdict = json.loads((ART / "verdict.json").read_text())
    law = archived_law()
    j = results["judgment"]
    points = results["points"]
    V = verdict["verdict"]
    gates = j["rel_error"]
    within = j["within"]
    curve = j["got"]["curve"]
    fit_mu = j["got"]["fit_mu_wall"]
    fit_phi = j["got"]["fit_phi_gap"]
    fit_mub = j["got"]["fit_mu_bulk"]
    got_mub01 = j["got"]["mu_bulk_at_I_0.1"]

    # ---- table: full sweep ------------------------------------------------
    rows = []
    for c in curve:
        rows.append(
            f"| {c['I_target']:g} | {fmt(c['I_bulk_mean'])} | "
            f"{fmt(c['mu_wall_mean'])} | {fmt(c['mu_ref'])} | "
            f"{c['rel_err_mu']*100:+.1f} % | {fmt(c['phi_gap_mean'])} | "
            f"{fmt(c['phi_ref'])} | {c['rel_err_phi']*100:+.1f} % | "
            f"{fmt(c['mu_bulk_mean'])} |")
    sweep_table = "\n".join(rows)

    # ---- per-seed at I=0.1 -------------------------------------------------
    at = [p for p in points if abs(p["I_target"] - 0.1) < 1e-12]
    seed_rows = "\n".join(
        f"| {p['seed']} | {fmt(p['mu_wall'])} | {fmt(p['phi_gap'])} | "
        f"{fmt(p['mu_bulk'])} | {fmt(p['I_bulk'])} | {fmt(p['p_wall_over_P'], 3)} |"
        for p in sorted(at, key=lambda p: p["seed"]))

    gate_rows = "\n".join(
        f"| {k} | {fmt(gates[k]*100,1)} % | {'PASS' if within[k] else 'FAIL'} |"
        for k in ("mu_bulk_at_I_0.1", "mu_fit_slope", "mu_fit_intercept",
                  "phi_fit_slope", "phi_fit_intercept"))

    headline = (f"{V} — 全曲线 mu(I)/phi(I) 对 da Cruz 2005 线性律："
                f"mu_wall 拟合斜率 {fit_mu['slope']:.3f}（ref 1.0，"
                f"误差 {gates['mu_fit_slope']*100:.1f} %），"
                f"mu_bulk@I=0.1 {got_mub01:.3f}（ref 0.32，"
                f"误差 {gates['mu_bulk_at_I_0.1']*100:.1f} %），容差 10 %")

    md = f"""# {headline}

**案例**：DEM-PLANE-SHEAR-MUI-FULLCURVE（owner 2026-12-02 benchmark 专项线，round 1，mission 35007）
**判据**：2-D 单分散盘平面剪切格（30-d 间隙，x 周期，两行钉死粗壁）在 I=0.005-0.2 全扫上，
mu_wall（钉死壁行牵引，主判据）与 phi_gap（自由盘面积分数，主判据）的**整条曲线**对
归档 da Cruz 2005 线性律 mu = 0.22 + 1.00 I、phi = 0.81 - 0.30 I（I <= 0.2），
rel_tol = 10 %；mu_bulk（Love-Weber 维里）仅作一致性检查。

## 1. 案例介绍（物理背景 / 几何 / 参数）

da Cruz, Emam, Prochnow, Roux & Chevoir (2005, Phys. Rev. E 72:021309) 对 2-D 摩擦盘
（mu_p=0.4）平面剪切给出流变律 mu = 0.22 + 1.00 I、phi = 0.81 - 0.30 I（I <= 0.2，
I = gammadot d / sqrt(P/rho)）。本算例在**该律自己的维度**（2-D 盘）上复现它并判**整条曲线**：
W = 0.40 m (40 d) x gap = 0.30 m (30 d)，1220 个自由盘 d = 10 mm，x 周期，
上下两行钉死粗壁盘（wall_translate=True），顶行 y 向伺服恒压 P = 1e4 Pa。

| 参数 | 值 |
|---|---|
| 单元 / 盘数 | 0.40 x 0.30 m / 1220 盘（d = 10 mm 单分散） |
| seeds | 0, 1, 2 |
| P / kn / mu_p / mu_rolling | 1e4 Pa / 1e5 N/m / 0.4 / 0.0 |
| 协议 | 恒压压实 60 d/sqrt(P/rho) → 0.5 应变暂态 → 1.0 应变测量窗 |
| I 扫 | 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 |
| 判据量 / 容差 | mu_wall, phi_gap 全曲线拟合斜率/截距 + mu_bulk@I=0.1 / rel_tol 0.10 |

**参考值核对（流程第 0 步）**：设计值 mu=0.22+1.00 I、phi=0.81-0.30 I 与仓内归档律
（reference_archive.archived_law，源自 da Cruz 2005 PDF 摘录；reference_2d
provenance digest cf6c4b0930ef14c9）逐位一致，判据未改。独立审计（m34864）：
arXiv cond-mat/0503682 PDF SHA-256 c3635a0d... 与归档 PDF 完全一致。

## 2. 怎么做的（方法 / 流程 / 工具链）

- 装置复用 `benchmarks/plane_shear_mu_i/plane_shear_2d.py`（R24-R35 归档 2-D 装置，
  本律自己的维度），不另起炉灶；入口 `benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run.py`
  （case.json 驱动，一键复现；`--I-index i` 集群分片；`--aggregate` 纯算术合并）。
- 全扫 6 I 点 x 3 seeds = 18 点，集群作业 cj15205（6 分片，每片 1 个 I 点 x 3 seeds，
  单核，不指定节点）；回传分片 JSON 后本地 `--aggregate` 出 results.json + verdict.json。
- 判据：对**实测**横坐标 I_bulk（R34 pairing-audit 约定）拟合 mu_wall(I) 与 phi_gap(I)，
  拟合斜率/截距对律常数 (1.0, 0.22) 与 (-0.3, 0.81)；mu_bulk@I=0.1 作一致性门。
  全部门 ≤ rel_tol 0.10 才 PASS。
- 数字全部程序化注入（results.json → 本报告），零手抄。

## 3. 计算结果（全扫对照表，均值 over seeds 0-2）

| I | I_bulk(实测) | mu_wall | mu_ref | mu 误差 | phi_gap | phi_ref | phi 误差 | mu_bulk(检查) |
|---|---|---|---|---|---|---|---|---|
{sweep_table}

**判据门（rel_tol 0.10）**：

| 门 | 相对误差 | 判定 |
|---|---|---|
{gate_rows}

**I=0.1 逐种子**：

| seed | mu_wall | phi_gap | mu_bulk | I_bulk | p_wall/P |
|---|---|---|---|---|---|
{seed_rows}

## 4. 结果图

见附图 fullcurve.png：左=mu(I)（mu_wall 与 mu_bulk 对 da Cruz 律），右=phi(I)
（phi_gap 对 da Cruz 律），黑虚线=律，圆点=实测均值（seeds 0-2）。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

- **已知装置局限（R24-R35，m34827 审计）**：该 2-D 装置的 mu_wall 在低-中 I 段近乎平坦
  （~0.30-0.36），对 da Cruz 律的 I 依赖偏弱；全曲线斜率门因此 FAIL。这是本 benchmark
  存在的意义——如实记录装置与律的偏差，不修求解器（非本单职责）。
- **横坐标漂移（R34）**：实测 I_bulk 高于名义值（伺服欠压，p_wall/P<1 于低 I），
  拟合用实测 I_bulk，名义值对照仅作敏感性报告。
- **薄/厚层支歧义（R32）**：da Cruz 原文对薄层给 nu_max=0.78（mu=0.4），厚层 0.81；
  本算例按设计判厚层支（摩擦律不受层厚支影响）。
- **弹性带**：最不利点 I=0.2（gdot=40 1/s）Campbell kappa = k_n/(rho d^3 gdot^2) ≈ 1.6e4，
  全判据区间在弹性带内。

## 6. 误差判定（关键量 vs 基准，逐项）

| 关键量 | got | ref | 相对误差 | <10 %? |
|---|---|---|---|---|
| mu_bulk @ I=0.1 | {fmt(got_mub01)} | 0.32 | {fmt(gates['mu_bulk_at_I_0.1']*100,1)} % | {'是' if within['mu_bulk_at_I_0.1'] else '否'} |
| mu_wall 拟合斜率 | {fmt(fit_mu['slope'])} | 1.0 | {fmt(gates['mu_fit_slope']*100,1)} % | {'是' if within['mu_fit_slope'] else '否'} |
| mu_wall 拟合截距 | {fmt(fit_mu['intercept'])} | 0.22 | {fmt(gates['mu_fit_intercept']*100,1)} % | {'是' if within['mu_fit_intercept'] else '否'} |
| phi_gap 拟合斜率 | {fmt(fit_phi['slope'])} | -0.3 | {fmt(gates['phi_fit_slope']*100,1)} % | {'是' if within['phi_fit_slope'] else '否'} |
| phi_gap 拟合截距 | {fmt(fit_phi['intercept'])} | 0.81 | {fmt(gates['phi_fit_intercept']*100,1)} % | {'是' if within['phi_fit_intercept'] else '否'} |

**结论**：{V}。全曲线判据下装置未复现 da Cruz 线性律的 I 依赖（斜率门 FAIL），
mu_bulk@I=0.1 一致性门通过；失败模式=装置 mu_wall 低-中 I 段平坦（已知局限），
下一步建议=修装置（如增大 polydispersity / 换 bulk 维里判据）或改判据，非本单职责。
"""
    payload = {
        "title": headline,
        "summary": (
            f"TensorDEM 2-D 盘平面剪切全曲线 mu(I)/phi(I) 对 da Cruz 2005 线性律："
            f"verdict {V}；mu_wall 拟合斜率 {fit_mu['slope']:.3f} vs 1.0 "
            f"(rel {gates['mu_fit_slope']*100:.1f}%)，"
            f"phi_gap 拟合斜率 {fit_phi['slope']:.3f} vs -0.3 "
            f"(rel {gates['phi_fit_slope']*100:.1f}%)，"
            f"mu_bulk@I=0.1 {got_mub01:.3f} vs 0.32 "
            f"(rel {gates['mu_bulk_at_I_0.1']*100:.1f}%)；"
            "参考值经 provenance 归档与独立 PDF 审计双重核对未改；"
            "失败=装置已知局限（mu_wall 低-中 I 平坦），如实记录。"
        ),
        "scenario_key": "DEM-PLANE-SHEAR-MUI-FULLCURVE",
        "mission_id": 35007,
        "tags": ["TensorDEM", "plane-shear", "mu-I", "da-Cruz-2005",
                 "full-curve", "benchmark", "FAIL", "granular-rheology"],
        "markdown": md,
        "figures": [{
            "name": "fullcurve.png",
            "caption": "DEM-PLANE-SHEAR-MUI-FULLCURVE：左=mu(I)（mu_wall 主判据 + "
                       "mu_bulk 一致性检查 vs da Cruz 律），右=phi(I)（phi_gap vs "
                       "da Cruz 律）；黑虚线=律，圆点=实测均值（seeds 0-2）。",
            "png_base64": b64(ART / "fullcurve.png"),
        }],
    }
    res = post("/tensor/reports", payload, token)
    print(json.dumps(res, ensure_ascii=False)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
