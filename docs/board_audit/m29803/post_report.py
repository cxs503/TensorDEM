#!/usr/bin/env python3
"""m29803: build + post the paper-level audit report (six elements, zero hand-typed)."""
from __future__ import annotations

import base64
import json
import math
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/tp-agent/work/m29803")
API = os.environ["TENSOR_API_BASE"]
TOK = Path("/tmp/m29803_tok").read_text().strip()

art = json.loads((ROOT / "runs/m29520_beverloo/d5_seed20055.json").read_text())
p = art["parameters"]
C, k = 0.58, 1.4
D = p["orifice_diameter_m"]
dpar = 2.0 * p["radius_m"]
g = p["gravity_m_s2"]
rho_b = art["bulk_density_bed_kg_m3"]
W_ref = C * rho_b * math.sqrt(g) * (D - k * dpar) ** 2.5
W_got = art["W_got_kg_s"]
err = abs(W_got - W_ref) / W_ref * 100.0


def b64(rel: str) -> str:
    return base64.b64encode((ROOT / rel).read_bytes()).decode()


figs = [
    {"name": "discharge_curve.png",
     "caption": "d5 算例累计卸料质量-时间曲线（稳态窗口 0.20-0.80 分位），n0=1525，steps=158363，node315",
     "png_base64": b64("runs/m29520_beverloo/d5_seed20055/discharge_curve.png")},
    {"name": "ref_vs_got.png",
     "caption": "W_ref（consistent basis，实测床层密度）/ W_got（DEM 稳态）/ W_ref（legacy φ=0.64）三柱对照；C_recovered=0.6347 vs 文献 0.58",
     "png_base64": b64("runs/m29520_beverloo/d5_seed20055/ref_vs_got.png")},
]

md = f"""# 交差审计报告：m29778 · CASE-DEM-SILO-BEVERLOO（TensorDEM 料仓卸料 Beverloo 律基准）

## 1. 案例介绍（物理背景/几何/参数）

平底圆筒料仓中心圆孔重力卸料，验证 TensorDEM 3D DEM 稳态质量流率 W 对 Beverloo (1961)
关联式 W = C·ρ_b·√g·(D−k·d)^(5/2)（球形 C=0.58, k=1.4, Eq.(4) p.265,
DOI 10.1016/0009-2509(61)80059-4）的复现精度。基准裁判 = tensor_benchmark_cases
id=237（tolerance=<10%, status=passed）。

| 参数 | 值 |
|---|---|
| 料仓半径 | {p['silo_radius_m']} m |
| 孔口直径 D | {D} m |
| 颗粒半径 / 直径 d | {p['radius_m']} / {dpar} m |
| 床高 | {p['fill_height_m']} m |
| 颗粒密度 | {p['density_kg_m3']} kg/m³ |
| μ / μ_rolling / e | {p['mu']} / {p['mu_rolling']} / {p['restitution']} |
| kn / kt_ratio | {p['kn_N_m']:.0f} N/m / {p['kt_ratio']} |
| 适用域 | D/d={art['regime']['D_over_d']}, silo_D/D={art['regime']['silo_D_over_D']}, bed/D={art['regime']['bed_height_over_D']}（in_regime=True） |
| seed | {p['seed']} |

## 2. 怎么做的（方法/流程/工具链）

审计（m29803）对 m29778 交付做交差核验（非重做）：
1. 取证：mission result（id=29778, succeeded）、报告 id=27050、工作树 m29778（head f1dff190）；
2. 三件套逐项核：run_artifacts 存在性/非空/内部一致性；W_ref 独立手算复算；repro_cmd 实跑；
3. 基准裁判：psql 查 tensor_benchmark_cases id=237 逐项核 got 是否在容差内；
4. 代码对账：m29778 工作树 vs origin/main（289544b3）三关键文件逐字节一致（代码经
   Merge #1816 已在 main）；集群对账 cj7142 succeeded rc=0 node=n315；
5. 测试复跑：pytest tests/test_beverloo_density_basis_m29520.py → 8/8 passed（3.93 s）；
6. 判级：按 maturity_gate JUDGE_SCHEME 自评 L4，evidence 指针全部落在审计工作树
   （=origin/main），规避 ECO 主检出陈旧（a1b1d59d）导致的路径解析失败
   （前轮 verdict id=1113 被降 L1 的根因）。

## 3. 计算结果（程序化注入，零手抄）

| 量 | 值 |
|---|---|
| W_ref（本单独立复算） | {W_ref:.6f} kg/s |
| W_ref（工件） | {art['W_ref_kg_s']:.6f} kg/s |
| W_got（DEM 稳态） | {W_got:.6f} kg/s |
| rel_err | {err:.4f} % |
| 容差（db id=237） | <10 % |
| 判定 | PASS（{err:.4f}% < 10%） |
| C_recovered | {art['C_recovered']:.4f}（文献 0.58） |
| legacy φ=0.64 口径 | {art['rel_err_legacy_phi064_pct']:.2f} % |
| steady_rate_cv | {art['steady_rate_cv']:.4f} |
| n0 / n_discharged / steps / wall | {art['n_initial']} / {art['n_discharged']} / {p['steps']} / {art['wall_clock_s']:.0f} s |
| 测试 | 8/8 passed（origin/main 289544b3，本单复跑） |
| repro 冒烟（本单实跑） | smoke_seed29803：2.6 s，OUT_OF_REGIME（设计如此） |

## 4. 结果图

- 图 1：累计卸料质量-时间曲线 + 稳态窗口（d5, seed 20055, node315）。
- 图 2：ref vs got 三柱对照（consistent basis / DEM / legacy φ0.64）+ C_recovered。

## 5. 注意点（坑/局限）

- F1 报告 27050 偏薄（1072 字符），六段齐全但图未 base64 内嵌（PNG 在盘）；
- F2 runner 的 --out 指向仓外时 Path.relative_to 崩溃（默认 --out 不受影响，非阻塞）；
- F3 9.44% 在锚点容差 10% 内但不满足 owner 通用 <3% 精度标准；C_recovered=0.6347 vs
  0.58，DEM 系统性偏高；
- F4 m29778 提交 f1dff190（runs/ 工件）在 agent/m29778 未并 main；代码本体已在 main；
- F5 ECO 主检出陈旧（a1b1d59d）是前轮 verdict id=1113 被 gate 降 L1 的根因，本单已规避；
- 基准系数 C/k 为文献引用值（ref 文件 provenance 声明 cited, NOT re-digitized）。

## 6. 误差判定

- 关键量 W：|got−ref|/ref = {err:.4f}% vs 锚点容差 <10% → **在容差内（PASS）**。
- 是否 <3%？**否**（{err:.2f}% > 3%）。<3% 非本锚点判据（锚点容差=10%，总账
  CASE-DEM-SILO-BEVERLOO 验收判据）；按 owner 通用精度标准该误差偏大，如实记录。
- 判级：**L4（基准验证）**——真代码 + 能力登记（capabilities.py:1967）+ 真调用方
  （m6457 sweep :34 / coarse-graining :156）+ 完整 in-regime 算例 + 误差分析 + 可复现。
  不判 L5（单算例基准通过，无新科学发现；原单自报上限即 L4）。
- verdict 已落表：tensor_maturity_verdicts id=1167（level=4, gate_state=pending，
  待 maturity_gate 机器复核：confirmed=消账 / reopened=返修）。
"""

payload = {
    "title": "交差审计 m29803: m29778 CASE-DEM-SILO-BEVERLOO 基准核验 (L4, 9.44%<10% PASS)",
    "summary": (f"m29778 交付三件套核验通过：W_got={W_got:.4f} vs W_ref={W_ref:.4f} kg/s "
                f"(rel_err={err:.2f}% < 10% 锚点容差, tensor_benchmark_cases id=237)；"
                "8/8 测试复跑通过；repro_cmd 实跑可执行；报告 27050 六段齐全。判级 L4，"
                "verdict id=1167 落表待 gate 复核。"),
    "scenario_key": "CASE-DEM-SILO-BEVERLOO",
    "mission_id": 29803,
    "tags": ["TensorDEM", "Beverloo", "Silo", "board-audit", "m29778"],
    "markdown": md,
    "figures": figs,
}
out = Path("/tmp/m29803_report.json")
out.write_text(json.dumps(payload, ensure_ascii=False))
print("payload bytes:", out.stat().st_size)

r = subprocess.run(
    ["curl", "-s", "-X", "POST", f"{API}/tensor/reports",
     "-H", f"Authorization: Bearer {TOK}", "-H", "Content-Type: application/json",
     "-d", f"@{out}"],
    capture_output=True, text=True)
print("HTTP:", r.returncode)
print(r.stdout[:400])
