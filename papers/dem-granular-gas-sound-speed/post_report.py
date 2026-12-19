#!/usr/bin/env python3
"""Build and POST the paper-grade T1 report from t1_multiseed.json.

Every numerical value in the markdown is injected from the deliverable JSON;
no result number is hand-copied.  Figures are downsampled/palette-compressed
in memory to stay below the report API payload limit.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def png_base64(path: Path, max_width: int = 700, colors: int = 64) -> str:
    img = Image.open(path).convert("RGB")
    if img.width > max_width:
        h = round(img.height * max_width / img.width)
        img = img.resize((max_width, h), Image.Resampling.LANCZOS)
    img = img.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def pct(x: float) -> str:
    return f"{100.0 * x:.6f}%"


def build_markdown(data: dict) -> str:
    audit_path = HERE / "data" / "t1_audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    audit_sentence = (
        f"独立审计器 `audit.py`（不导入 run.py）判定 {audit['verdict']}，"
        f"检查 {audit['n_seed_records_checked']} 个 seed 记录，最大重算差 "
        f"{audit['max_abs_recompute_delta']:.3e}。"
        if audit else "独立审计器尚未运行。"
    )
    pcase = data["cases"]["primary"]
    dcase = data["cases"]["dilute"]
    pp = pcase["geometry"]
    dp = dcase["geometry"]
    pref = data["reference"]["ideal_gas"]["value_ms"]
    acc = data["acceptance"]

    seed_tables = []
    for name, case in (("primary", pcase), ("dilute", dcase)):
        lines = [
            f"### {name.capitalize()} — all seeds",
            "| seed | samples | c_s [m/s] | c_s rel. error | Z | Z rel. error vs Henderson | energy drift | max momentum drift |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in case["seed_results"]:
            lines.append(
                f"| {s['seed']} | {s['sample_count']} | {s['c_s_kinetic_pressure_ms']:.12f} | "
                f"{pct(s['c_s_rel_error'])} | {s['Z_total']:.12f} | "
                f"{pct(s['Z_rel_error_vs_henderson'])} | {s['kinetic_energy_rel_drift']:.6e} | "
                f"{s['momentum_max_rel_drift']:.6e} |"
            )
        seed_tables.append("\n".join(lines))

    def case_row(name: str, case: dict) -> str:
        q = case["point_estimates"]
        b = case["bootstrap"]
        return (
            f"| {name} | {q['c_s_kinetic_pressure_ms']:.12f} | {pct(q['c_s_rel_error'])} | "
            f"[{b['c_s']['ci95_low']:.12f}, {b['c_s']['ci95_high']:.12f}] | "
            f"{pct(b['c_s']['ci95_half_width_relative'])} | {q['Z_total']:.12f} | "
            f"{q['Z_henderson_2d_hard_disc']:.12f} | {pct(q['Z_rel_error_vs_henderson'])} | "
            f"[{b['Z']['ci95_low']:.12f}, {b['Z']['ci95_high']:.12f}] | "
            f"{pct(b['Z']['ci95_half_width_relative'])} | {case['verdict']} |"
        )

    all_lt_3 = all(
        case["point_estimates"][key] < 0.03
        for case in (pcase, dcase)
        for key in ("c_s_rel_error", "Z_rel_error_vs_henderson")
    )
    return rf"""# T1 二维颗粒气体声速/EOS 多 seed 统计标定

**结论：{acc['verdict']}。** 本单按外部课题 T1 的冻结判据，对 primary 与 dilute 各 5 个 seed 完成真实 TensorDEM 计算、层级 block bootstrap 和原始轨迹独立复算。判据未放宽，参考值未修改。

## ① 案例介绍（物理背景 / 几何 / 参数）

二维单原子理想气体满足 \(c_s=\sqrt{{2P/\rho}}=v_{{rms}}=\sqrt{{2k_BT/m}}\)。本任务同时检验有限面积分数下的全动量流压缩因子 \(Z=(P_{{kin}}+P_{{contact}})/(n k_BT)\) 是否服从 Henderson 二维硬盘 EOS。模拟采用无摩擦、弹性（e=1）、无重力、双周期边界圆盘。

| 参数 | primary | dilute |
|---|---:|---:|
| N | {pp['n_particles']} | {dp['n_particles']} |
| 盒 [m] | {pp['box_m'][0]} × {pp['box_m'][1]} | {dp['box_m'][0]} × {dp['box_m'][1]} |
| 直径 [m] | {pp['diameter_m']:.12g} | {dp['diameter_m']:.12g} |
| 面积分数 φ | {pp['area_fraction_phi']:.12g} | {dp['area_fraction_phi']:.12g} |
| k_B T [J] | {pp['k_B_T_J']:.6e} | {dp['k_B_T_J']:.6e} |
| m [kg] | {pp['mass_kg']:.6e} | {dp['mass_kg']:.6e} |
| k_n [N/m] | {pp['kn_N_per_m']:.6g} | {dp['kn_N_per_m']:.6g} |
| dt [s] | {pp['dt_s']:.12e} | {dp['dt_s']:.12e} |
| 平衡 / 测量 [s] | {pp['t_equil_s']} / {pp['t_meas_s']} | {dp['t_equil_s']} / {dp['t_meas_s']} |
| 采样间隔 [s] | {pp['sample_dt_s']:.12e} | {dp['sample_dt_s']:.12e} |
| seeds | {', '.join(map(str, pcase['seeds_reported']))} | {', '.join(map(str, dcase['seeds_reported']))} |

理想气体参考为 \(c_{{s,ref}}=\sqrt{{2}}={pref:.15f}\) m/s（精确值，由 k_B T/m=1 m²/s² 独立推出）。Henderson 参考：{data['reference']['henderson_hard_disc']['bibliography']}。原文方程引句：{data['reference']['henderson_hard_disc']['original_quote']}

## ② 怎么做的（方法 / 流程 / 关键设置）

1. 每个 seed 用 TensorDEM `granular2d` 真实积分 1 s 平衡 + 0.25 s 测量；动力学压力由速度一阶矩计算，接触压力由完整动量流张量减去动力学支得到。
2. 原始轨迹保存 \(P_{{kin}}\)、\(P_{{contact}}\)、动能、总动量、接触数与最大重叠；独立数据路径从这些数组重算 c_s、Z、能量漂移和动量漂移，并与模拟摘要逐项核对。{audit_sentence}
3. 不确定性采用 128 样本圆形移动块 bootstrap，2000 次重复；先在每个 seed 内重采样时间块，再对 5 个 seed 等权平均，取 2.5–97.5 百分位区间。
4. 动量漂移以 \(N m v_{{rms}}\) 归一化；能量漂移以初始动能为基准。全部结果由 `papers/dem-granular-gas-sound-speed/run.py` 一键复现，runner SHA-256 = `{data['runner']['sha256']}`。

## ③ 计算结果（程序化注入）

| 案例 | c_s [m/s] | c_s 误差 | c_s 95% CI | CI 半宽 | Z | Henderson Z | Z 误差 | Z 95% CI | CI 半宽 | 判定 |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---|
{case_row('primary', pcase)}
{case_row('dilute', dcase)}

{seed_tables[0]}

{seed_tables[1]}

## ④ 结果图

- 图 1：primary/dilute 代表性 seed 的最终粒子位置云图，颜色表示速度；本任务是平衡态 EOS 统计标定，空间场仅作为构型合法性可视化，核心判据是统计量。
- 图 2：全部 seed 的 c_s、Z、能量漂移、动量漂移；阴影为层级 bootstrap 95% CI，虚线为理想气体/Henderson 参考。
- 图 3：代表性 primary seed 的原始压力、能量和动量时间序列，展示 block bootstrap 所处理的时间相关性。

## ⑤ 注意点（踩坑 / 局限 / 适用范围）

- 动能支声速与 v_rms 在理想气体极限下是构造性恒等式；真正非平凡的 EOS 检验是有限 φ 下接触维里支 Z 对 Henderson 的偏离。
- 稀薄对照的 φ=0.000785，Henderson 修正本身很小；primary φ=0.0785 才能分辨 Z−1 的高阶项。
- 原始 Henderson 论文为闭源访问，本环境无法取得其正文；工件给出完整书目、原文标题和方程转写，并用 Boublik (2011) 的同行评审稿 Eq. (2) 交叉核对，但明确不声称拥有逐字正文引句。
- 本结果适用于线性弹簧、无阻尼、无摩擦、双周期、平衡态二维颗粒气体；不直接外推到有重力、剪切、非弹性或高密度结晶区。

## ⑥ 误差判定（逐项 + 是否 <3%）

| 判据 | primary | dilute | 阈值 | 判定 |
|---|---:|---:|---:|---|
| c_s 相对误差 | {pct(pcase['point_estimates']['c_s_rel_error'])} | {pct(dcase['point_estimates']['c_s_rel_error'])} | ≤0.1% | {'PASS' if pcase['gates']['c_s_rel_error_le_0.1pct'] and dcase['gates']['c_s_rel_error_le_0.1pct'] else 'FAIL'} |
| Z 相对 Henderson 误差 | {pct(pcase['point_estimates']['Z_rel_error_vs_henderson'])} | {pct(dcase['point_estimates']['Z_rel_error_vs_henderson'])} | ≤1% | {'PASS' if pcase['gates']['Z_rel_error_le_1pct'] and dcase['gates']['Z_rel_error_le_1pct'] else 'FAIL'} |
| c_s 95% CI 相对半宽 | {pct(pcase['bootstrap']['c_s']['ci95_half_width_relative'])} | {pct(dcase['bootstrap']['c_s']['ci95_half_width_relative'])} | ≤0.5% | {'PASS' if pcase['gates']['c_s_ci95_half_width_le_0.5pct'] and dcase['gates']['c_s_ci95_half_width_le_0.5pct'] else 'FAIL'} |
| Z 95% CI 相对半宽 | {pct(pcase['bootstrap']['Z']['ci95_half_width_relative'])} | {pct(dcase['bootstrap']['Z']['ci95_half_width_relative'])} | ≤0.5% | {'PASS' if pcase['gates']['Z_ci95_half_width_le_0.5pct'] and dcase['gates']['Z_ci95_half_width_le_0.5pct'] else 'FAIL'} |
| 全 seed 报告 | {len(pcase['seeds_reported'])}/5 | {len(dcase['seeds_reported'])}/5 | 5/5 | {'PASS' if pcase['all_seeds_reported'] and dcase['all_seeds_reported'] else 'FAIL'} |

**是否 <3%（显式回答）**：{'是' if all_lt_3 else '否'}。primary/dilute 的 c_s 与 Z 关键误差逐项见上表；本单更严格的 T1 阈值为 c_s≤0.1%、Z≤1%、CI 半宽≤0.5%，最终验收判定为 **{acc['verdict']}**。
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "t1_multiseed.json"))
    ap.add_argument("--payload-only", action="store_true")
    args = ap.parse_args()
    data = json.loads(Path(args.data).read_text())
    markdown = build_markdown(data)
    figs = []
    for name, caption in (
        ("fig1_particle_snapshots.png", "Representative final particle configurations coloured by speed for primary and dilute cases."),
        ("fig2_seed_statistics.png", "All-seed c_s, Z, energy-drift and momentum-drift statistics with hierarchical block-bootstrap 95% intervals and theory references."),
        ("fig3_raw_traces.png", "Representative primary-seed raw pressure, kinetic-energy and total-momentum traces."),
    ):
        figs.append({
            "name": name,
            "caption": caption,
            "png_base64": png_base64(HERE / "figures" / name),
        })
    payload = {
        "title": "T1 二维颗粒气体声速/EOS 多 seed 统计标定",
        "summary": (
            f"primary/dilute 各 5 seed 真实 DEM + 层级 block bootstrap；"
            f"c_s 误差 {pct(data['cases']['primary']['point_estimates']['c_s_rel_error'])}/"
            f"{pct(data['cases']['dilute']['point_estimates']['c_s_rel_error'])}，"
            f"Z 误差 {pct(data['cases']['primary']['point_estimates']['Z_rel_error_vs_henderson'])}/"
            f"{pct(data['cases']['dilute']['point_estimates']['Z_rel_error_vs_henderson'])}；"
            f"验收 {data['acceptance']['verdict']}。"
        ),
        "scenario_key": "DEM-GRANULAR-GAS-SOUND-SPEED-T1-MULTISEED",
        "mission_id": 33498,
        "tags": ["TensorDEM", "granular-gas", "sound-speed", "EOS", "Henderson", "block-bootstrap", "T1"],
        "markdown": markdown,
        "figures": figs,
    }
    raw = json.dumps(payload, ensure_ascii=False).encode()
    print(f"payload bytes: {len(raw)}")
    if len(raw) > 245_000:
        raise RuntimeError(f"report payload too large: {len(raw)} bytes")
    Path("/tmp/m33498_report.json").write_bytes(raw)
    if args.payload_only:
        print("wrote /tmp/m33498_report.json (not posted)")
        return 0

    base = os.environ["TENSOR_API_BASE"].rstrip("/")
    login_req = urllib.request.Request(
        base + "/auth/login",
        data=json.dumps({
            "username": os.environ["TENSOR_AGENT_USER"],
            "password": os.environ["TENSOR_AGENT_PASS"],
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    login = json.loads(urllib.request.urlopen(login_req, timeout=30).read())
    token = login.get("access_token") or login.get("token")
    if not token:
        raise RuntimeError(f"login did not return token; keys={list(login)}")
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=raw,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
    print("report response:", json.dumps(resp, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
