#!/usr/bin/env python3
"""Publish the m35563 progress report to the TensorPlatform report API.

    python benchmarks/DEM-PLANE-SHEAR-MUI-3D/publish_report.py

Every number in the markdown is read from ``verdict.json`` / ``results.json``;
the figures are the PNGs written by ``finalize.py`` (palette-quantised to keep
the payload small).
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / "artifacts" / "DEM-PLANE-SHEAR-MUI-3D"

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")


def shrink_png(path: Path, max_w: int = 640) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.LANCZOS)
    im = im.quantize(colors=64, method=Image.MEDIANCUT)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def token() -> str:
    tok = os.environ.get("TOKEN")
    if tok:
        return tok
    p = Path("/tmp/tok_m35563.txt")
    if p.exists():
        return p.read_text().strip()
    body = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                       "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
    req = urllib.request.Request(BASE + "/login", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["access_token"]


def main() -> None:
    v = json.loads((HERE / "verdict.json").read_text())
    res = json.loads((ART / "results.json").read_text())
    pts = res["points"]
    sens = res.get("sensitivity", {})
    g = pts["0.1"]
    got, ref, rel = v["got"], v["ref"], v["rel_error"]
    tol = v["tolerance"]["rel_tol"]
    gate_err = rel["mu_bulk_at_I_0.1"]

    rows = "\n".join(
        f"| {k} | {d['I_measured']:.4f} | {d['mu_bulk']:.4f} | {d['mu_bulk_se']:.4f} | "
        f"{d['mu_law_at_I_target']:.4f} | {d['rel_err_mu']*100:.1f}% | {d['phi_mean']:.4f} | "
        f"{d['Z_mean']:.2f} | {d['p_err']*100:.1f}% |"
        for k, d in sorted(pts.items(), key=lambda kv: float(kv[0])))
    srows = "\n".join(
        f"| {k} | {d['kappa']:.0f} | {d['dt_s']:.3e} | {d['mu_bulk']:.4f} | "
        f"{d['p_err']*100:.1f}% |" for k, d in sorted(sens.items()))
    blocks = "\n".join(
        f"| {k} | {d['I_measured']:.4f} | {d['mu_bulk']:.4f} |"
        for k, d in sorted(pts.items(), key=lambda kv: float(kv[0])))

    md = f"""# DEM-PLANE-SHEAR-MUI-3D：三维平面剪切 mu(I) 体积摩擦对 Jop 2006 定律的验证

**判定 {v['verdict']}** —— 门控量 mu_bulk(I=0.1) = {got['mu_bulk_at_I_0.1']:.4f}，
设计参考值 0.407，相对误差 {gate_err*100:.1f}%（容差 {tol*100:.0f}%）。

## 1 案例介绍（物理背景 / 几何 / 参数表）

密颗粒流 mu(I) 流变学：惯性数 I = gdot·d/sqrt(P/rho)，体积摩擦 mu_bulk = tau/P，
Jop et al. 2006 本构律 mu = mu_s + (mu_2 - mu_s)/(I0/I + 1)。本仓 2D 圆盘 mu(I)
案例在 da Cruz 线性律门控上失败过（I=0.2 处偏差 59%），且历史值多为**壁面**摩擦；
本案例用三维球、无壁 Lees-Edwards 周期剪切，直接测**体相**摩擦。

| 量 | 值 |
|---|---|
| 颗粒 | 单分散三维球 R=1 mm，rho=2500 kg/m3，N=8000 |
| 接触 | kn=1e6 N/m，kt=0.5kn，mu_p=0.5，e=0.5，滚动阻力 0（设计单未给，取 0） |
| 单元 | 立方，x/z 周期，x-y 平面 Lees-Edwards 剪切，无重力 |
| 压力 | P=1 MPa（设计单未给 P，取 kappa=kn/(Pd)=500，重叠/d~1.8e-3） |
| 时间步 | dt=t_c/20={g['dt_s']:.3e} s，velocity Verlet |
| 剪切率 | gdot = I·sqrt(P/rho)/d，I 扫描 {sorted(pts, key=float)} |
| 测量 | 预剪切 gamma>=2 后取 gamma=1 窗（另报规格要求的 2000 步窗） |

## 2 怎么做的（方法 / 流程 / 关键设置 / 工具链）

复用 TensorDEM 三维颗粒内核 `src/tensordem/granular3d_core.py`（`build_pairs` +
`contact_forces`：线性弹簧-阻尼法向力、Cundall-Strack 切向弹簧），本案例驱动
`benchmarks/DEM-PLANE-SHEAR-MUI-3D/run.py` 只补三件内核没有的东西：

1. **Lees-Edwards 镜像**：粒子 + 上下两层镜像（x 方向按 gamma·Ly 仿射平移、
   速度按 gdot·Ly 平移），邻居搜索在实验室系做（y 方向开放、镜像覆盖），
   丢弃镜像-镜像重复对；
2. **法向应力伺服**：各向同性采样控制器（每 400 步取后 300 步平均的 ln P 对
   压缩应变的回归斜率，增益 0.5，单次修正上限 0.4%/2%），把 sigma_yy 稳在
   P_target，于是 I 被控制住；
3. **Irving-Kirkwood 维里应力**：sigma = (1/V)[Σ f⊗r + Σ m·u⊗u]，u 为扣除
   gamma·y 流场后的脉动速度；P=sigma_yy，tau=|sigma_xy|。

流程：FCC+9% 空位初始构型（phi0=0.50，无初始重叠）→ 伺服固结到 P →
预剪切 gamma>=2 → 测量窗。计算走 cluster_queue（6 个作业 cj16234-cj16239，
`stage_dir=/tmp/stage_m35563`，不指定节点）。

## 3 计算结果（数字表，程序化注入）

| I_target | I_measured | mu_bulk | block SE | mu_law(0.32,0.65,0.28) | 相对误差 | phi | Z | p_err |
|---|---|---|---|---|---|---|---|---|
{rows}

敏感性（I=0.1）：

| run | kappa | dt [s] | mu_bulk | p_err |
|---|---|---|---|---|
{srows}

## 4 结果图

- fig1：mu(I) 实测点（含 block 标准误）对三条 Jop 形式三参数读法与 da Cruz 线性律；
- fig2：门控点 I=0.1 的 mu 与 P 时间序列（固结 + 稳态 + 测量窗）；
- fig3：phi(I) 剪胀与配位数 Z；
- fig4：刚度 kappa 与时间步敏感性。

## 5 注意点（踩过的坑 / 局限 / 适用范围）

- **设计单自相矛盾**：Lx=Ly=Lz=20R 装不下 8000 球（固相分数 4.19），改为
  L=13·a_FCC + 伺服控制 Ly，并在 case.json/resolved_protocol 记录。
- **参考值出处存疑**：0.407 与设计单自述三参数 (0.32,0.65,0.28) 自洽
  （0.32+0.33/3.8=0.40684），但仓内 `reference_provenance.py` 另存两条
  Jop 形式三参数 (0.379,0.641,0.279)、(0.36,0.84,0.30)，均标注
  QUOTED/ATTRIBUTED-NOT-ARCHIVED，对应 mu(0.1)=0.448/0.480 —— 参考值自身的
  出处不确定度约 ±10%，与容差同量级。设计值未被任何归档来源否证，故仍以设计值
  为门控，另两条读法画在 fig1 里。da Cruz 的 b=1.0 已由仓内 PDF 归档核实
  （"mu_min ≃ 0.22 and b ≃ 1.0"）。
- **da Cruz 线性律不门控**：它是 2D 圆盘、mu_p=0.4 的结果，本案例是 3D 球、
  mu_p=0.5；容差块也只点名 mu_bulk_at_I_0.1。
- 伺服在低密度"流动"区斜率只有 20-90（远小于堵塞后的 ~500），早期版本用固定
  斜率 500 会欠调，改为回归斜率 + 蠕变上限后收敛。
- 2D 案例的壁面摩擦与本例的体相摩擦不可直接比较；本例无壁。
- 局限：单分散、无滚动阻力、线性弹簧接触（kappa=500）、单个种子。

## 6 误差判定（关键量 vs 基准）

| 量 | 基准 | 实测 | 相对误差 | 是否达标 |
|---|---|---|---|---|
| mu_bulk_at_I_0.1（门控） | {ref['mu_bulk_at_I_0.1']['value']} | {got['mu_bulk_at_I_0.1']:.4f} | {gate_err*100:.2f}% | {"是" if gate_err <= tol else "否"}（容差 {tol*100:.0f}%） |
| mu_law_slope_low_I（补充） | {ref['mu_law_slope_low_I']['value']} | {got['mu_law_slope_low_I']:.3f} | {rel['mu_law_slope_low_I']*100:.1f}% | 不门控 |

**是否 <3%？** 门控量 mu_bulk(I=0.1) 的相对误差为 {gate_err*100:.2f}%，
{"小于 3%" if gate_err < 0.03 else "大于 3%"}；门控判据是 ≤{tol*100:.0f}%，
{"满足" if gate_err <= tol else "不满足"}。逐点（全部 I）：
{blocks}
"""

    figs = []
    for name, caption in (
        ("fig1_mu_I.png", "mu(I)：TensorDEM 三维实测点 vs Jop 形式三条读法与 da Cruz 线性律"),
        ("fig2_steady_state.png", "门控点 I=0.1：伺服压力与 mu 的稳态时间序列"),
        ("fig3_phi_Z.png", "剪胀 phi(I) 与配位数 Z"),
        ("fig4_sensitivity.png", "刚度 kappa 与时间步敏感性（I=0.1）"),
    ):
        p = ART / "figures" / name
        if p.exists():
            figs.append({"name": name, "caption": caption,
                         "png_base64": shrink_png(p)})

    payload = {
        "title": f"DEM-PLANE-SHEAR-MUI-3D R1：三维平面剪切 mu(I) 体积摩擦验证 → {v['verdict']}",
        "summary": (f"TensorDEM 三维 Lees-Edwards 平面剪切 mu(I) 基准：mu_bulk(I=0.1)="
                    f"{got['mu_bulk_at_I_0.1']:.4f} vs Jop 设计参考 0.407，相对误差 "
                    f"{gate_err*100:.1f}%（容差 {tol*100:.0f}%）→ {v['verdict']}；"
                    f"参考值出处不确定度约 ±10% 已记录。"),
        "scenario_key": "DEM-PLANE-SHEAR-MUI-3D",
        "mission_id": 35563,
        "tags": ["TensorDEM", "DEM", "benchmark", "mu(I)", "granular",
                 "Lees-Edwards", "verification"],
        "markdown": md,
        "figures": figs,
    }
    body = json.dumps(payload).encode()
    print(f"payload {len(body)/1024:.1f} KB, figures {len(figs)}")
    assert len(payload["summary"]) <= 500, len(payload["summary"])
    assert len(payload["title"]) <= 200
    req = urllib.request.Request(BASE + "/tensor/reports", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {token()}")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.loads(r.read().decode())
        print("POST ok:", json.dumps(out)[:400])
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:600])
        raise


if __name__ == "__main__":
    main()
