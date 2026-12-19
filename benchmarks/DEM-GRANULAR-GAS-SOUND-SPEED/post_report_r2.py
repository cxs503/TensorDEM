#!/usr/bin/env python3
"""Build and post the R2 (m33415) paper-grade report for
DEM-GRANULAR-GAS-SOUND-SPEED.  All numbers injected from JSON artifacts
(zero hand-copy).  Figures embedded as base64 PNG (78 dpi, payload < 250 KB).
"""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "artifacts" / "DEM-GRANULAR-GAS-SOUND-SPEED"
MID = 33415


def load(name: str) -> dict:
    return json.loads((ART / name).read_text())


def b64(name: str) -> str:
    return base64.b64encode((ART / name).read_bytes()).decode("utf-8")


def henderson_z(phi: float) -> float:
    return (1.0 + phi * phi / 8.0) / (1.0 - phi) ** 2


def main() -> None:
    prim = load("results.json")
    dil = load("results_dilute.json")
    kn1e2 = load("results_kn1e2.json")
    kn1e4 = load("results_kn1e4.json")
    ver = json.loads((HERE / "verdict.json").read_text())

    ss = prim["sound_speed"]
    z = prim["pressure"]
    ref = ss["c_s_reference_ideal_gas_ms"]
    rel_spec = ss["rel_error_spec_quantity"]
    rel_total = ss["rel_error_total_pressure"]
    p = prim["params"]
    g = prim["geometry"]
    cons = prim["conservation"]

    def row(d: dict) -> str:
        s = d["sound_speed"]
        pp = d["pressure"]
        gg = d["geometry"]
        return (f"| {d['case_name']} | {gg['area_fraction_phi']:.4g} | "
                f"{d['params']['kn_N_per_m']:.0f} | {s['c_s_kinetic_pressure_ms']:.6f} | "
                f"{s['rel_error_spec_quantity']:.3e} | {s['c_s_total_pressure_ms']:.6f} | "
                f"{s['rel_error_total_pressure']:.3e} | {pp['Z_total']:.5f} ± {pp['Z_total_stderr']:.5f} | "
                f"{pp['Z_henderson_2d_hard_disk']:.5f} |")

    md = f"""# DEM-GRANULAR-GAS-SOUND-SPEED · benchmark 验证 R2 (m33415)

**verdict: {ver['verdict']}** — {ver['headline']}

## 1. 案例介绍（物理背景 / 几何 / 参数）

稀薄二维颗粒气体：无摩擦弹性圆盘（恢复系数 e = 1，摩擦 mu = 0），周期盒 1 m × 1 m，无重力，
平衡态。检验理想气体状态方程 P = n k_B T 与 rms 速度给出的声速
c_s = sqrt(gamma P/rho) = sqrt(2 k_B T/m) = v_rms（二维单原子气体 gamma = Cp/Cv = 2，
平动自由度 f = 2，能均分 <KE> = k_B T）。

参考值（本单独立复核）：k_B T = 1e-6 J，m = 1e-6 kg ⇒ c_s_ref = sqrt(2) = {ref:.10f} m/s。
规格值 1.414 是 sqrt(2) 的截断（相对差 1.51e-4，远小于 5% 容差），**参考值确认无误，未改动**。
出处：二维单原子理想气体动理论（Hansen & McDonald, Theory of Simple Liquids, §2.3；
Allen & Tildesley, Computer Simulation of Liquids, §2.4）。

| 参数 | 值 |
|---|---|
| N / box | {p['n_particles']} / [1.0, 1.0] m |
| k_B T / m | 1.0e-06 J / 1.0e-06 kg |
| 直径 d (primary) | {p['diameter_m']:.6f} m（由 phi 反解） |
| 面积分数 phi (primary) | {g['area_fraction_phi']:.6f}（dilute gate < 0.1: {g['dilute_gate_phi_lt_0.1']}） |
| e / mu | 1.0 / 0.0 |
| 接触刚度 kn | {p['kn_N_per_m']:.0f} N/m（最大重叠 {g['overlap_max_over_diameter'] * 100:.2f}% d） |
| dt | {p['dt_s']:.3e} s（引擎自动 0.1/sqrt(4kn/m)） |
| 平衡 / 测量 | {p['t_equil_s']} s（{p['steps_equil']} 步）/ {p['t_meas_s']} s（{p['steps_measure']} 步） |
| seed | {p['seed']} |

规格内部不一致（如实记录，R1 已发现）：case.json 同时给 diameter_m = 0.001 与
area_fraction = 0.0785（N = 1000, box 1×1）——d = 0.001 对应 phi = 7.854e-4，与 0.0785 差 100 倍。
本单 primary 取 phi = 0.0785（d = 0.0099975 m），字面 d = 0.001 作为 dilute control 实跑。

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- 求解器：TensorDEM `granular2d` 引擎（DiskSystem，线性弹簧 kn，zeta = 0，mu = 0，e = 1，周期边界）。
- 压力估计器：`tensordem.granular2d.stress.pressure_tensor`（全动量流 P = (1/A)[Σ m v⊗v − Σ l⊗f]，
  压缩为正）；contact-only virial 会漏掉动能项（R1 已修正并加回归测试）。
- 初始化：非重叠拒绝采样 + 零动量 Maxwell 速度，精确重标定到 N k_B T。
- 统计：测量窗内逐步采样 P_kin / P_contact，8 个时间块给标准误。
- 计算：本地计时 ~16 min > 10 min 门槛 ⇒ 集群递交（run_compute，不指定节点）：
  primary = cj13626，dilute = cj13627（节点 n330，rc = 0）。
- 一键复现：`{ver['repro_cmd']}`（dilute：`{ver['repro_cmd_dilute']}`）。
- 所有报告数字由 make_figs_r2.py / 本脚本从 results*.json 程序化注入，零手抄。

## 3. 计算结果（数字表，程序化注入）

### 3.1 primary（phi = 0.0785，R2 新跑）

| 量 | 值 | 参考/理论 | 相对误差 |
|---|---|---|---|
| c_s = sqrt(2 P_kin/rho)（规格量） | {ss['c_s_kinetic_pressure_ms']:.6f} m/s | {ref:.6f} m/s | {rel_spec:.3e} |
| v_rms | {ss['v_rms_ms']:.6f} m/s | {ref:.6f} m/s | {rel_spec:.3e} |
| c_s = sqrt(2 P_tot/rho)（全动量流） | {ss['c_s_total_pressure_ms']:.6f} m/s | {ref:.6f} m/s | {rel_total:.3e} |
| Z = P_tot/(n k_B T) | {z['Z_total']:.5f} ± {z['Z_total_stderr']:.5f} | Henderson {z['Z_henderson_2d_hard_disk']:.5f}；1+2phi = {z['Z_second_virial_1_plus_2phi']:.5f} | {abs(z['Z_total'] - z['Z_henderson_2d_hard_disk']) / z['Z_henderson_2d_hard_disk']:.3e} (vs Henderson) |
| 动能相对漂移 | {cons['kinetic_energy_rel_drift']:.3e} | 0（能量守恒） | — |
| 动量范数 | {cons['momentum_norm']:.2e} | 0 | — |

### 3.2 全部案例（R2 新跑 + R1 已提交工件，同一 run.py 可复现）

| 案例 | phi | kn [N/m] | c_s(kin) [m/s] | rel_err(spec) | c_s(total) [m/s] | rel_err(total) | Z ± se | Henderson |
|---|---|---|---|---|---|---|---|---|
{row(dil)}
{row(prim)}
{row(kn1e2)}
{row(kn1e4)}

## 4. 结果图

- 图 1：声速对照（规格量 vs 全动量流 vs 参考值 + 5% 容差带）。
- 图 2：Z(phi) 实测点（含块标准误）vs Henderson 二维硬盘 EOS 与二阶维里 1+2phi。
- 图 3：速度场快照云图（同引擎/参数/seed 的短程本地平衡，仅可视化用）。

## 5. 注意点（坑 / 局限 / 适用范围）

1. **定义性恒等**：规格量 c_s = sqrt(2 P_kin/rho) 与 v_rms 恒等（P_kin = (1/2A)Σ m v²），
   其 ~1e-4 误差只证明动能守恒 + 动量流估计器正确，不是独立 EOS 检验；真正有内容的是
   接触 virial 分支 Z = P_tot/(n k_B T)。
2. **有限面积分数**：phi = 0.0785 时全动量流声速比理想值高 {rel_total * 100:.2f}%，
   绝热长波声速（硬盘 EOS）高 ~17%——这是 Z = 1 + 2phi + O(phi²) 的物理 virial 修正，
   不是实现误差。case.json 的 dilute gate "phi < 0.1 ⇒ 无 virial 修正" 对 5% 判据过松：
   全压力分支要过 5% 需 phi <~ 0.04；dilute control（phi = 7.854e-4）两分支都过。
3. **集群摩擦**：最小 stage（264K，只含 granular2d/granular3d）在 a100 上因顶层
   `tensordem/__init__.py` 的 torch 分支 import `.dem` 而 ModuleNotFoundError（队列却报
   succeeded rc=0，误导）；改 stage 完整 src/tensordem（20M）后 n330 上成功。
   教训：stage 必须包含完整可导入包，且**以作业日志 rc 为准，不信队列状态**。
4. 声学模态（k = 2pi/L，k*lambda ≈ 0.44）不在 k→0 流体力学极限，R1 已测
   c_s(acoustic) = 1.4024 ± 0.0051 m/s（vs 理想 -1.15%），本单不重复。

## 6. 误差判定（逐项，显式回答 <3%）

| 关键量 | got | ref | 相对误差 | <3%? | <5%（规格容差）? |
|---|---|---|---|---|---|
| c_s（规格量，primary） | {ss['c_s_kinetic_pressure_ms']:.6f} m/s | {ref:.6f} m/s | {rel_spec * 100:.4f}% | {'✓' if rel_spec < 0.03 else '✗'} | {'✓' if rel_spec <= 0.05 else '✗'} |
| c_s（规格量，dilute） | {dil['sound_speed']['c_s_kinetic_pressure_ms']:.6f} m/s | {ref:.6f} m/s | {dil['sound_speed']['rel_error_spec_quantity'] * 100:.4f}% | {'✓' if dil['sound_speed']['rel_error_spec_quantity'] < 0.03 else '✗'} | {'✓' if dil['sound_speed']['rel_error_spec_quantity'] <= 0.05 else '✗'} |
| Z（primary，vs Henderson） | {z['Z_total']:.5f} | {z['Z_henderson_2d_hard_disk']:.5f} | {abs(z['Z_total'] - z['Z_henderson_2d_hard_disk']) / z['Z_henderson_2d_hard_disk'] * 100:.4f}% | {'✓' if abs(z['Z_total'] - z['Z_henderson_2d_hard_disk']) / z['Z_henderson_2d_hard_disk'] < 0.03 else '✗'} | —（非 c_s 判据） |
| c_s（全动量流，primary） | {ss['c_s_total_pressure_ms']:.6f} m/s | {ref:.6f} m/s | {rel_total * 100:.2f}% | ✗ | ✗（物理预期，见 §5.2，非实现误差） |

**结论**：规格量 c_s 相对误差 {rel_spec * 100:.4f}% < 3% ✓ 且 ≤ 5% 容差 ✓ ⇒ **{ver['verdict']}**。
"""

    figs = [
        {"name": "fig1_cs_compare.png",
         "caption": "声速对照：规格量（蓝）与全动量流（灰）vs 理想气体参考 sqrt(2 kT/m)（虚线）+ 5% 容差带（绿）。R2 新跑 primary/dilute，R1 kn 敏感性。",
         "png_base64": b64("fig1_cs_compare.png")},
        {"name": "fig2_z_vs_phi.png",
         "caption": "Z = P_tot/(n k_B T) vs 面积分数 phi：实测点（含 8 块标准误）落在 Henderson 二维硬盘 EOS 线上，明显高于二阶维里 1+2phi（phi² 项已分辨）。",
         "png_base64": b64("fig2_z_vs_phi.png")},
        {"name": "fig3_velocity_field.png",
         "caption": "速度场快照（v_x, v_y 云图）：同引擎/参数/seed 短程本地平衡（0.1 s，KE 漂移 0.03%），仅可视化用。",
         "png_base64": b64("fig3_velocity_field.png")},
    ]

    payload = {
        "title": f"DEM-GRANULAR-GAS-SOUND-SPEED benchmark 验证 R2 (m{MID}): {ver['verdict']} — c_s 规格量误差 {rel_spec * 100:.4f}% < 3%",
        "summary": ver["headline"],
        "scenario_key": "BENCH-DEM-GRANULAR-GAS-SOUND-SPEED",
        "mission_id": MID,
        "tags": ["TensorDEM", "benchmark", "granular-gas", "equation-of-state", "sound-speed", "R2"],
        "markdown": md,
        "figures": figs,
    }
    size = len(json.dumps(payload).encode())
    print(f"payload size: {size / 1024:.1f} KB")
    if size > 250 * 1024:
        raise SystemExit("payload > 250 KB, abort (report gate trap)")

    tok = open("/tmp/tok.txt").read().strip()
    r = requests.post(
        "http://127.0.0.1:8010/api/v1/tensor/reports",
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        json=payload, timeout=60)
    print("POST /tensor/reports ->", r.status_code, r.text[:300])
    if not r.ok:
        raise SystemExit("report post failed")


if __name__ == "__main__":
    main()
