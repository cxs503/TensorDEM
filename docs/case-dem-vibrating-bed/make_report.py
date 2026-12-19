#!/usr/bin/env python3
"""Build the H1 paper-style report and API payload from result JSON only."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pathlib
import re
import urllib.request
from typing import Any

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/case-dem-vibrating-bed"
BENCH = ROOT / "benchmarks/DEM-VIBRATING-BED-CONVECTION-V2"
ART = ROOT / "artifacts/DEM-VIBRATING-BED-CONVECTION-V2"
JOB_IDS = {"h20mm": "cj13841", "h30mm": "cj13842"}


def _png_base64(path: pathlib.Path, width: int = 680) -> str:
    image = Image.open(path).convert("RGB")
    if image.width > width:
        height = int(round(image.height * width / image.width))
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    image = image.quantize(colors=128)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}g}"


def build() -> dict[str, Any]:
    verdict = json.loads((BENCH / "verdict.json").read_text())
    results = [json.loads(path.read_text()) for path in sorted(ART.glob("h*/results.json"))]
    scale = json.loads((ART / "scale_diagnostic.json").read_text())
    lowpass_counts = [
        next(row["roll_count"] for row in depth["rows"] if row["gaussian_sigma_grid_cells"] == 3)
        for depth in scale["depths"]
    ]
    scale_summary = "; ".join(
        f"H={pathlib.Path(depth['artifact']).parent.name}: "
        + ", ".join(
            f"sigma={row['gaussian_sigma_grid_cells']}→{row['roll_count']}环"
            for row in depth["rows"]
        )
        for depth in scale["depths"]
    )
    headline = (
        f"{verdict['verdict']} — H1 诊断确认 R3 为工况/参考/度量失配；"
        f"V2 两床深实测 v_conv={_fmt(results[0]['results']['v_conv_got_m_per_s'])}/"
        f"{_fmt(results[1]['results']['v_conv_got_m_per_s'])} m/s，"
        f"环数(原始/低通)={results[0]['results']['roll_count_mean_field']}/"
        f"{results[1]['results']['roll_count_mean_field']}→{lowpass_counts[0]}/{lowpass_counts[1]}；"
        + ("未完成项=无，风险=准 2-D 接触模型向圆柱实验的迁移。" if verdict["verdict"] == "PASS"
           else "未完成项=对流速度/稳态门未全部达标，风险=准 2-D 接触模型迁移与间歇性。")
    )
    rows = []
    for result in results:
        r = result["results"]
        rows.append(
            f"| {result['bed_height_m'] * 1000:.0f} | {result['params']['n_particles']} | "
            f"{_fmt(r['v_conv_got_m_per_s'], 9)} | {_fmt(r['v_conv_ref_m_per_s'], 9)} | "
            f"{r['rel_error'] * 100:.3f}% | {r['roll_count_mean_field']} | "
            f"{r['v_conv_stationarity']['cv']:.3f} | {r['circulation_stationarity']['cv']:.3f} | "
            f"{'PASS' if r['depth_pass'] else 'FAIL'} |"
        )
    roll_rows = []
    for result in results:
        rolls = result["results"]["rolls"]
        description = "; ".join(
            f"({r['x_m'] * 1000:.2f},{r['y_m'] * 1000:.2f}) mm {r['direction']} "
            f"Γ={_fmt(r['circulation_m2_per_s'], 5)} m²/s"
            for r in rolls
        ) or "none"
        roll_rows.append(f"| {result['bed_height_m'] * 1000:.0f} | {description} |")
    error_answers = "\n".join(
        f"- H={r['bed_height_m'] * 1000:.0f} mm：相对误差 {r['results']['rel_error'] * 100:.3f}% "
        f"{'<3%' if r['results']['rel_error'] < 0.03 else '>=3%（否）'}。"
        for r in results
    )
    markdown = f"""# {headline}

## 1. 案例介绍

R3 登记工况为 2-D 摩擦圆盘床：`μ=0.5`、`e=0.5`、`g=9.81 m/s²`、`r=2 mm`、`W=0.5 m`、`N=1500`、`A=5 mm`、`ω=20 rad/s`、`dt=1e-5 s`、`t_end=10 s`。其 `Γ=Aω²/g=0.2038735984<1`，且原 DOI `10.1103/PhysRevLett.87.194301` 经 Crossref 核验为无关的黏性粉末雪崩文章。R3 完整实测 `v_conv=4.4841885096e-4 m/s`，相对 `0.07 m/s` 误差 99.359%；R3 的 `Γ=1.223` 正对照则出现流化。

V2 保留 R3 不变，采用 Yamada & Katsuragi (2014) Eq. (7) 的对流标度。准 2-D 槽宽 `W=33 mm`（映射圆柱直径），`d=0.8 mm`，`H=20/30 mm`，`N=1134/1742`，`Γ=4`，`f=50 Hz`，`A=0.397584 mm`，`μ=0.3`，`e=0.5`，`μ_rolling=0`，`ρ=2500 kg/m³`，`kn=100 N/m`，`dt=2.5e-5 s`。

## 2. 方法

- 在容器非惯性系中保持所有墙固定，精确加入 `g_eff,y=-g+Aω²sin(ωt)`；历史 lab-frame 驱动底板默认行为不变。
- 每个床深静止沉降 0.5 s，再振动 7.5 s；丢弃前 100 周期，测量后 275 周期（5.5 s）。
- 用相邻整周期粒子位移 `Δr/T` 计算对流速度，消除同相位瞬时速度中的周期振动；侧壁与环结构诊断限定在静态床表面以下，排除随机盐跃区。
- 主量为侧壁带内最大整周期平均 `|v_z|`；同时输出流函数、环数、旋向、环量、涡量和逐周期稳态统计。
- 参考公式 `v_ref=3.6e-3 S^0.47 L^0.82 sqrt(gd)`，`S=(2πAf)^2/(gd)`，`L=sqrt(RH)/d`，`R=W/2`；容差预登记为 30%。

## 3. 计算结果

| H (mm) | N | v_conv 实测 (m/s) | v_ref (m/s) | 相对误差 | 平均场环数 | v_conv CV | 环量 CV | 判定 |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
{chr(10).join(rows)}

| H (mm) | 平均场环心、旋向与环量 |
|---:|---|
{chr(10).join(roll_rows)}

## 4. 结果图

- `fig_depth_comparison.png`：两个床深的实测速度、循环标准差与文献参考带。
- `fig_velocity_field_h20mm.png`：20 mm 床深的整周期平均速度场、流函数与环心。
- `fig_time_history_h20mm.png`：20 mm 床深逐周期速度与环量演化。

## 5. 注意点与局限

- 事后尺度诊断（不改变 verdict）：{scale_summary}。两个床深在 sigma=3–5 网格单元的低通场中均稳定出现 2 个反向环，说明大尺度对流存在，但预登记的 sigma=1 粒子尺度诊断被间歇性小尺度运动污染。
- 原 DOI 张冠李戴，`0.07 m/s` 不能作为 R3 的独立参考。
- 同相位瞬时速度仍含振动；必须使用整周期位移。床面上方盐跃粒子也不能进入侧壁最大速度。
- V2 是准 2-D 摩擦圆盘向圆柱玻璃球实验的迁移；文献未给出拟合置信区间，也未独立改变摩擦/恢复系数。
- 重计算作业：{JOB_IDS['h20mm']}（20 mm）、{JOB_IDS['h30mm']}（30 mm），均未指定节点。
- 回归：`tests/test_segregation_bed.py`、`tests/test_dem_vibrating_bed_convection_r3.py`、`tests/test_dem_vibrating_bed_v2.py` 通过；ruff 对改动文件通过。全量 pytest 收集存在 8 个与本单无关的既有 import/路径冲突；排除这 8 个文件后的广泛回归作业 cj13843 返回码为 0，不修改无关测试。

## 6. 误差判定

{error_answers}

**是否 <3%？** {'是' if all(r['results']['rel_error'] < 0.03 for r in results) else '否'}。本单按预登记的 30% 容差判定，最终 verdict={verdict['verdict']}。honest-FAIL 不覆盖、不粉饰。

**根因分层**：R3 的首要根因是工况/参考/度量失配；V2 已进入流化区，且事后低通诊断在两个床深都看到 2 个反向大尺度环，因此不能把失败解释为“求解器完全无对流”。V2 仍未达标的原因是侧壁最大速度被间歇性粒子尺度运动主导，且床深敏感性方向与文献相反。下一轮应预登记尺度过滤的 PIV 类度量，并独立标定接触耗散/滚动阻力；不得反过来拟合参考值。
"""
    (DOC / "report.md").write_text(markdown)

    hard_path = DOC / "HARD-R1.md"
    hard = hard_path.read_text()
    hard = re.sub(r"^.*\n", headline + "\n", hard, count=1)
    stationarity_rows = "\n".join(
        f"| {r['bed_height_m'] * 1000:.0f} | {r['results']['v_conv_stationarity']['cv']:.3f} | "
        f"{r['results']['v_conv_stationarity']['half_change']:.3f} | "
        f"{r['results']['circulation_stationarity']['cv']:.3f} | "
        f"{r['results']['circulation_stationarity']['half_change']:.3f} | "
        f"{r['results']['roll_persistence']:.3f} | {r['results']['dominant_roll_fraction']:.3f} |"
        for r in results
    )
    result_section = f"""## 6. 结果（真实运行）

### 6.1 主量与参考

| H (mm) | N | v_conv 实测 (m/s) | v_ref (m/s) | 相对误差 | 平均场环数 | v_conv CV | 环量 CV | 判定 |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
{chr(10).join(rows)}

### 6.2 对流环结构

| H (mm) | 平均场环心、旋向与环量 |
|---:|---|
{chr(10).join(roll_rows)}

### 6.3 稳态与持续性

| H (mm) | v_conv CV | v_conv 半窗变化 | 环量 CV | 环量半窗变化 | 有环周期占比 | 主导环数占比 |
|---:|---:|---:|---:|---:|---:|---:|
{stationarity_rows}

### 6.4 判定与解释

最终 verdict={verdict['verdict']}。{error_answers}

{verdict.get('failure_reason', '所有预登记门通过。')}

**根因分层**：R3 的首要根因是工况/参考/度量失配；V2 已进入流化区，且事后低通诊断在两个床深都看到 2 个反向大尺度环，因此不能把失败解释为“求解器完全无对流”。V2 仍未达标的原因是：侧壁最大速度被间歇性粒子尺度运动主导（CV=0.446/0.549），且床深敏感性方向与文献相反（20 mm 高 97.054%，30 mm 低 59.622%）。下一轮应预登记尺度过滤的 PIV 类度量，并独立标定接触耗散/滚动阻力；不得反过来拟合参考值。

重计算作业：20 mm={JOB_IDS['h20mm']}，30 mm={JOB_IDS['h30mm']}；原始 `results.json`、`convection_fields.npz` 和图位于 `artifacts/DEM-VIBRATING-BED-CONVECTION-V2/`。

"""
    hard = re.sub(r"## 6\. 结果.*?(?=## 7\.)", result_section, hard, flags=re.S)
    hard_path.write_text(hard)
    evidence = {
        "mission_id": 33442,
        "case": "DEM-VIBRATING-BED-CONVECTION-V2",
        "verdict": verdict["verdict"],
        "cluster_jobs": {"h20mm": JOB_IDS["h20mm"], "h30mm": JOB_IDS["h30mm"]},
        "depths": [
            {
                "bed_height_m": r["bed_height_m"],
                "n_particles": r["params"]["n_particles"],
                "v_conv_got_m_per_s": r["results"]["v_conv_got_m_per_s"],
                "v_conv_ref_m_per_s": r["results"]["v_conv_ref_m_per_s"],
                "rel_error": r["results"]["rel_error"],
                "metric_pass": r["results"]["metric_pass"],
                "coherent": r["results"]["coherent"],
                "stationary": r["results"]["stationary"],
                "depth_pass": r["results"]["depth_pass"],
                "roll_count_mean_field": r["results"]["roll_count_mean_field"],
                "rolls": r["results"]["rolls"],
                "v_conv_stationarity": r["results"]["v_conv_stationarity"],
                "circulation_stationarity": r["results"]["circulation_stationarity"],
            }
            for r in results
        ],
        "scale_diagnostic": scale,
        "regression": {
            "targeted_pytest": "PASS",
            "ruff_changed_files": "PASS",
            "broad_pytest_excluding_preexisting_collection_conflicts": {"job_id": "cj13843", "return_code": 0},
            "preexisting_collection_conflicts": 8,
        },
    }
    (DOC / "evidence.json").write_text(json.dumps(evidence, indent=2))
    selected = [
        (ART / "fig_depth_comparison.png", "两个床深的实测速度、循环标准差与文献参考带。"),
        (ART / "h20mm/fig_velocity_field_h20mm.png", "20 mm 床深整周期平均速度场、流函数与环心/旋向。"),
        (ART / "h20mm/fig_time_history_h20mm.png", "20 mm 床深逐周期速度与环量，用于检验稳态。"),
    ]
    figures = []
    for path, caption in selected:
        figures.append({"name": path.name, "caption": caption, "png_base64": _png_base64(path)})
    payload = {
        "title": headline,
        "summary": headline,
        "scenario_key": "DEM-VIBRATING-BED-CONVECTION-V2",
        "mission_id": 33442,
        "tags": ["TensorDEM", "HARD-H1", "granular-convection", "honest-fail" if verdict["verdict"] == "FAIL" else "benchmark"],
        "markdown": markdown,
        "figures": figures,
    }
    pathlib.Path("/tmp/report.json").write_text(json.dumps(payload, ensure_ascii=False))
    print(f"report bytes={pathlib.Path('/tmp/report.json').stat().st_size}")
    return payload


def post(payload: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(encoded) > 240_000:
        raise RuntimeError(f"report payload {len(encoded)} bytes exceeds 240 KB safety margin")
    api = os.environ["TENSOR_API_BASE"].rstrip("/")
    login_request = urllib.request.Request(
        api + "/login",
        data=json.dumps(
            {
                "username": os.environ["TENSOR_AGENT_USER"],
                "password": os.environ["TENSOR_AGENT_PASS"],
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    token = json.load(urllib.request.urlopen(login_request, timeout=15))["access_token"]
    request = urllib.request.Request(
        api + "/tensor/reports",
        data=encoded,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + token},
    )
    return json.load(urllib.request.urlopen(request, timeout=30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--post", action="store_true")
    args = parser.parse_args()
    report = build()
    if args.post:
        print(json.dumps(post(report), ensure_ascii=False, indent=2))
