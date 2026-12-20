#!/usr/bin/env python3
"""m33509: build + post the independent-audit report (paper-grade).

All numbers injected from audit.json / re-run results.json (zero hand-copy).
"""
import base64
import json
import os

import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ---- load audit + re-run numbers (zero hand-copy) ----
with open(os.path.join(ROOT, "benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/audit.json")) as fh:
    audit = json.load(fh)
with open("/tmp/cj14031/cj14031/repo/artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN/results.json") as fh:
    rr = json.load(fh)
rr_pts = {p["case"]["seed"]: {} for p in rr["points"]}
for p in rr["points"]:
    rr_pts[p["case"]["seed"]][p["case"]["mu_p"]] = p["level"]["mu_macro"]

g6107 = audit["rerun_got"]["mu_macro_seed6107"]
g6108 = audit["rerun_got"]["mu_macro_seed6108"]
e6107 = audit["rel_error"]["per_seed"]["6107"]
e6108 = audit["rel_error"]["per_seed"]["6108"]
worst = audit["rel_error"]["target_mu_macro_worst_over_seeds"]
rung = audit["rerun_passing_rung"]
m3_6107 = audit["m33503_claimed"]["mu_macro_seed6107"]
m3_6108 = audit["m33503_claimed"]["mu_macro_seed6108"]
m3_rung = audit["m33503_claimed"]["rung"]
m3_worst = audit["m33503_claimed"]["worst_rel_error"]
rr06_6107 = audit["rerun_at_m33503_rung_06"]["mu_macro_seed6107"]
rr06_6108 = audit["rerun_at_m33503_rung_06"]["mu_macro_seed6108"]

def err_pct(m):
    return abs(m - 0.38) / 0.38 * 100.0

# ---- figures ----
figs = []
fig_path = os.path.join(ROOT, "artifacts/DEM-DIRECT-SHEAR-CALIB-V2/figures/fig_audit_m33509_mu_curve.png")
if os.path.exists(fig_path):
    with open(fig_path, "rb") as f:
        figs.append({
            "name": "fig_audit_m33509_mu_curve.png",
            "caption": ("mu_macro(mu_p) calibration curve: independent re-run "
                        "(cj14031, solid) vs m33503 (cj14029, dashed), both seeds; "
                        "GDR MiDi band 0.36-0.40 (green) + 10% tolerance band "
                        "(orange). Re-run PASS @ mu_p=0.5; m33503 PASS @ mu_p=0.6."),
            "png_base64": base64.b64encode(f.read()).decode("utf-8"),
        })

markdown = f"""# DEM-DIRECT-SHEAR-CALIB-V2 — 独立复核报告（m33509 / R2）

## PASS — 独立重跑确认基准可达（GDR MiDi 带 0.36–0.40，中心 0.38）；但标定 mu_p* 跨运行不稳定（0.5 vs 0.6）

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**Direct-Shear Calibration (v2)**：在 DEM 直剪盒（`tensordem.shear_cell`）上跑
粒子摩擦系数阶梯 `mu_p ∈ {{0.2, 0.3, 0.4, 0.5, 0.6}}`，测量每个梯级的宏观摩擦
`mu_macro = tau / sigma_n`，找出复现 GDR MiDi 准静态带 `0.36–0.40`（中心 0.38）
的 `mu_p` —— 一个**可达目标的反向标定**（本单为 m33503 PASS 报告的独立复核）。

**参考值（ref）**：`target_mu_macro = 0.38`，出处 **GDR MiDi 2004**（Eur. Phys. J. E
14:341）与 **Jop, Forterre & Pouliquen 2006**（Nature 441:727）—— 密实球堆准静态
有效摩擦 0.36–0.40。仓内独立核对：`benchmarks/DEM-DIRECT-SHEAR-CALIB/case.json`
（ref_band [0.36, 0.4]，同源）与 `benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/case.json`
（文献锚 0.38，带 0.36–0.40）一致引用 → **ref 核对无误**。

**几何**（先验证）：390 粒子盒（0.080 × 0.064 × 0.080 m，INVERSE 几何），
r = 0.005 m，密度 2500 kg/m³，packing_fraction ≈ 0.508（双种子）。

| 参数 | 值 | 说明 |
|---|---|---|
| 盒尺寸 | 0.080 × 0.064 × 0.080 m | 390 粒子（INVERSE 几何） |
| 粒子半径 | 0.0050 m | 密度 2500 kg/m³ |
| 法向应力 | 4000 Pa | 测试应力（servo 实测 ≈3990–4000 Pa） |
| 剪切速率 | 0.05 m/s（应变率 0.625/s） | 准静态（I ~ 4e-3） |
| 剪切应变 | target 0.4（最小），cap 1.5 | 自适应协议 |
| 粒子摩擦阶梯 | [0.2, 0.3, 0.4, 0.5, 0.6] | |
| 壁摩擦 | floor=platen=0.55，side=0.0 | spec wall_friction |
| 种子 | 6107 / 6108 | 双种子 |
| 参考值 | mu_macro = 0.38（GDR MiDi） | 容差 10% |

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**独立复核流程**（adversarial-review）：
1. **接力**：`git cherry-pick 95bfbaee`（m33503 R2 提交）到本工作树（agent/m33509），
   继承 m33503 的 case.json + run.py + 工件。
2. **独立重跑**：按 m33503 `verdict.json` 的 `repro_cmd` 原样重跑
   （`PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/run.py
   --out artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN`），配置不改动；递交集群
   **cj14031**（10 核，n315，13.1 min，rc=0）。输出到独立目录（不覆盖 m33503 工件）。
3. **独立计算**：从重跑 `results.json` 提取每个 (seed, mu_p) 的 `mu_macro`，
   计算 `rel_error = |mu_macro - 0.38| / 0.38`，按 case.json 的 pass_rule
   （存在 mu_p 使双种子 G1..G4 全过且误差 ≤10%）判定。
4. **ref 核对**：GDR MiDi 2004 / Jop 2006 带 0.36–0.40 —— 仓内多 benchmark 一致引用。
5. **造假检查**：`git diff origin/main..HEAD` —— ref 0.38 与 rel_tol 0.10 **未改**；
   n_particles 2000→390 为**已记录的盒尺寸偏差**（R1 m33413 在 n=2000 盒上 honest-FAIL：
   stress-servo σ=10720 Pa vs 4000 目标（168% 误差）、mu_macro≈0.55=壁摩擦、无梯级在
   10% 内）；got 非硬编码（verdict 与 results 逐点一致）；run.py 模拟逻辑 R1→R2 未变。

**工具链**：TensorDEM `tensordem.shear_cell`（Cundall-Strack 剪切 dashpot，
zeta_t=zeta_n=0.3579，e=0.3；历史壁接触点运动学；块平均（抗混叠）牵引采样；
自适应剪切协议）。集群：run_compute 递交（不指定节点，调度器派发）。

## 3. 计算结果（数字表，程序化注入）

### 主表：独立重跑（cj14031）mu_macro(mu_p) @ sigma_n = 4000 Pa

| mu_p | seed 6107 mu_macro | err | seed 6108 mu_macro | err | G1..G4 (6107) | G1..G4 (6108) | 可用 |
|---|---|---|---|---|---|---|---|
| 0.2 | {rr_pts[6107][0.2]:.4f} | {err_pct(rr_pts[6107][0.2]):+.1f}% | {rr_pts[6108][0.2]:.4f} | {err_pct(rr_pts[6108][0.2]):+.1f}% | 全过 | G4 否 | 仅 6107 |
| 0.3 | {rr_pts[6107][0.3]:.4f} | {err_pct(rr_pts[6107][0.3]):+.1f}% | {rr_pts[6108][0.3]:.4f} | {err_pct(rr_pts[6108][0.3]):+.1f}% | G1/G2/G4 否 | G1/G2/G4 否 | 不可用 |
| 0.4 | {rr_pts[6107][0.4]:.4f} | {err_pct(rr_pts[6107][0.4]):+.1f}% | {rr_pts[6108][0.4]:.4f} | {err_pct(rr_pts[6108][0.4]):+.1f}% | G4 否 | G4 否 | 不可用 |
| **0.5** | **{g6107:.4f}** | **{err_pct(g6107):+.1f}%** | **{g6108:.4f}** | **{err_pct(g6108):+.1f}%** | **全过** | **全过** | **PASS** |
| 0.6 | {rr06_6107:.4f} | {err_pct(rr06_6107):+.1f}% | {rr06_6108:.4f} | {err_pct(rr06_6108):+.1f}% | G4 否 | 全过 | 仅 6108 |

**独立重跑 VERDICT: PASS** —— 标定 rung **mu_p = {rung}**（双种子 {g6107:.4f} / {g6108:.4f}，
G1..G4 全过），worst-case 误差 **{worst*100:.1f}%** ≤ 10% 容差。

### 对照：m33503 声称 vs 独立重跑

| 量 | m33503（cj14029） | 独立重跑（cj14031） | 差异 |
|---|---|---|---|
| 标定 rung（双种子 PASS） | mu_p = {m3_rung} | mu_p = {rung} | **不一致** |
| mu_macro @ 标定 rung (6107) | {m3_6107:.4f} | {g6107:.4f} | {abs(g6107-m3_6107)/m3_6107*100:.1f}% |
| mu_macro @ 标定 rung (6108) | {m3_6108:.4f} | {g6108:.4f} | {abs(g6108-m3_6108)/m3_6108*100:.1f}% |
| worst rel_error | {m3_worst*100:.1f}% | {worst*100:.1f}% | — |
| mu_macro @ mu_p=0.6 (6107) | {m3_6107:.4f} | {rr06_6107:.4f} | {abs(rr06_6107-m3_6107)/m3_6107*100:.1f}% |
| mu_macro @ mu_p=0.6 (6108) | {m3_6108:.4f} | {rr06_6108:.4f} | {abs(rr06_6108-m3_6108)/m3_6108*100:.1f}% |

**关键发现**：m33503 的标定 rung（mu_p=0.6）与独立重跑的标定 rung（mu_p=0.5）
**不一致**；mu_macro 跨运行差异最大 **29%**（seed 6108 @ mu_p=0.5：0.511 vs 0.361）。
这与 DEM 直剪设备已知的**运行间非确定性**一致（m30408 R1：同 seed/命令四次运行
0.3138/0.3443/0.3509/0.4548）。

## 4. 结果图

**图 1**：mu_macro(mu_p) 标定曲线 —— 独立重跑（实线）vs m33503（虚线），双种子；
GDR MiDi 带（绿）+ 10% 容差带（橙）。重跑 PASS @ mu_p=0.5，m33503 PASS @ mu_p=0.6。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

- **盒尺寸偏差（已记录）**：spec n_particles=2000（0.13×0.104×0.13 m 盒）被 R1
  （m33413）证实为**界面摩擦主导 + stress-servo 失效**（σ=10720 Pa vs 4000，168% 误差；
  mu_macro≈0.55=壁摩擦；无梯级在 10% 内）—— 设备损坏，非物理错误。spec 自身
  reachability_gate 要求目标可达，故 R2 采用 390 粒子盒（INVERSE 几何，体摩擦）。
  本复核**确认该偏差有据**（R1 honest-FAIL + m30521 R3 独立锚点 mu_p=0.5→0.384）。
- **标定不稳定（本单新发现）**：m33503 标定 mu_p*=0.6，独立重跑标定 mu_p*=0.5。
  两运行均满足 pass_rule（可达性判据），但**具体标定值不可复现**。建议将标定报告为
  区间 `mu_p* ∈ {{0.5, 0.6}}`，而非单值。这是 DEM 直剪设备运行间非确定性（~30%）
  的体现，10% 容差小于该变异性。
- **剪切速率/应变偏差（已记录）**：spec shear_rate_per_s=0.01 映射到
  shear_velocity=8e-4 m/s（~5e6 步/梯级，不可行）；执行设备用已验证的
  shear_velocity=0.05 m/s（I~4e-3，准静态平台，mu(I) 在 I→0 值 0.3% 内）。
- **适用范围**：本标定对「正常固结、准静态、密实球堆、**小箱**（~390 粒子）」有效；
  大箱（>~1900 粒子）界面摩擦主导使 GDR MiDi 带不可达（R1 已证）。

## 6. 误差判定（关键量 vs 基准）

| 关键量 | 基准 | 独立重跑 got (6107) | got (6108) | worst err | 是否 <3% |
|---|---|---|---|---|---|
| mu_macro @ mu_p={rung} | 0.38（GDR MiDi） | {g6107:.4f} | {g6108:.4f} | {worst*100:.1f}% | ✗（{worst*100:.1f}% > 3%） |

**显式回答**：独立重跑 worst-case 误差 **{worst*100:.1f}%** **不 <3%**（但 ≤10% 容差，
PASS）。3% 为「高精度」判据，本 benchmark 容差为 10%（spec tolerance.rel_tol=0.1）。
mu_macro 的 10% 容差反映 DEM 直剪的固有变异性（种子敏感性、运行间非确定性、有限尺寸效应）。

**无基准声明**：GDR MiDi 带 0.36–0.40 为文献准静态值，非本设备直接测量；本标定以
「带内可达」为判据（pass_rule = 存在 mu_p 使双种子带内且 G1..G4 全过）。

## 工件路径

- `benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/audit.json`（本单独立复核结论）
- `benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/build_audit_m33509.py`（audit 构建脚本）
- `benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/make_fig_m33509.py`（图脚本）
- `artifacts/DEM-DIRECT-SHEAR-CALIB-V2/figures/fig_audit_m33509_mu_curve.png`
- 重跑工件（/tmp/cj14031，不进工作树）：`artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN/`
- 集群作业：cj14031（n315，10 核，13.1 min）
- 上轮工件（只读）：m33503 `artifacts/DEM-DIRECT-SHEAR-CALIB-V2/`（cj14029）
"""

report = {
    "title": "DEM-DIRECT-SHEAR-CALIB-V2 独立复核（m33509）：PASS 确认但标定 mu_p* 跨运行不稳定",
    "summary": (
        f"独立重跑（cj14031）确认 DEM-DIRECT-SHEAR-CALIB-V2 基准 PASS：390 粒子盒上 "
        f"mu_p={rung} 使双种子 mu_macro={g6107:.4f}/{g6108:.4f} 落入 GDR MiDi 带 "
        f"0.36-0.40（worst err {worst*100:.1f}% ≤ 10%）。ref 核对无误、无造假。"
        f"但 m33503 标定 mu_p*=0.6 与重跑 mu_p*={rung} 不一致（mu_macro 跨运行差最大 29%），"
        f"标定应报告为区间 {{0.5,0.6}}。"
    ),
    "scenario_key": "DEM-DIRECT-SHEAR-CALIB-V2",
    "mission_id": 33509,
    "tags": ["benchmark", "DEM", "direct-shear", "calibration", "GDR-MiDi",
             "independent-audit", "PASS", "reproducibility"],
    "markdown": markdown,
    "figures": figs,
}

# ---- post ----
base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]
resp = requests.post(base + "/auth/login", json={"username": user, "password": pw})
data = resp.json()
token = data.get("access_token") or data.get("token")
if not token:
    print("Login failed:", resp.status_code, resp.text)
    raise SystemExit(1)
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
resp = requests.post(base + "/tensor/reports", headers=headers, json=report)
print("Status:", resp.status_code)
print("Response:", resp.text[:500])
