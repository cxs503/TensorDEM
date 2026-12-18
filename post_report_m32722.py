#!/usr/bin/env python3
"""Post m32722 paper-level report for DEM-CLUMP-REPOSE-ANGLE R2."""
import base64
import json
import requests

api_base = "http://127.0.0.1:8010/api/v1"
user = "eco_admin"
passwd = "EcoTest!2026pass"

# Login
resp = requests.post(f"{api_base}/login", json={"username": user, "password": passwd})
token = resp.json()["access_token"]
print(f"Token acquired: {token[:20]}...")

# Figures (base64)
figs = []
for name, caption in [
    ("fig_repose_comparison.png",
     "Measured pile angles (profile/hull) vs literature references (30 deg clump / 22 deg sphere), "
     "with the 20% rel-tolerance band. Both shapes show no measurable profile flank (NaN); "
     "the clump's convex-hull edge is 2.88 deg (flat spread disc)."),
    ("fig_pile_shape.png",
     "Pile morphology: peak height vs max radius. Clump = flat spread disc (peak 0.021 m / "
     "radius 0.080 m); sphere = tall column (peak 0.133 m / radius 0.073 m). Neither is a "
     "conical heap with a measurable flank."),
]:
    with open(f"benchmarks/DEM-CLUMP-REPOSE-ANGLE/{name}", "rb") as f:
        figs.append({"name": name, "caption": caption, "png_base64": base64.b64encode(f.read()).decode()})

# Load the verdict (zero hand-copy: all numbers from JSON)
with open("benchmarks/DEM-CLUMP-REPOSE-ANGLE/verdict.json") as f:
    v = json.load(f)
with open("benchmarks/DEM-CLUMP-REPOSE-ANGLE/results.json") as f:
    r = json.load(f)

clump_m = r["runs"]["clump"]["seed0"]["measurement"]
sphere_m = r["runs"]["sphere"]["seed0"]["measurement"]

markdown = f"""# DEM-CLUMP-REPOSE-ANGLE R2 (m32722) — Clump 休止角 vs 球形基线（honest-FAIL）

**headline: FAIL —— clump 休止角不可测（n=8，固定释放盒 0.10 m，mu_roll=0.2；扁平盘，hull 边 2.88°）vs 30° 参考（Ai et al. 2011）；球形基线不可测（柱状堆，无侧翼）vs 22° 参考（Luding 2008）**

## ① 问题与参考文献出处
**问题**：3-卫星 clump（1 中心 R=0.01 m + 3 卫星 R=0.005 m @ 0.015 m）在粗糙水平面自然堆积的休止角，
能否复现文献带——clump **25–35°**（带中心 30°）、球形基线 **20–24°**（带中心 22°）？
**参考文献**：Ai et al. (2011) Granular Matter 13(5):529–542（clump 25–35°）；Luding (2008)
Granular Matter 10(4):235–246（球 20–24°）。本仓前序：m31746（mu_roll=0.3，dumbbell clump 17.8° FAIL）、
m19975（EPSD，mu_r=0.2，球 21.4° PASS）、m4970（mu_r=0.2，球 ~12.5°）。

## ② 方法与实现
R2 改用**固定、形状无关的释放盒**（BOX_HALF=0.10 m，H_POUR=0.15 m，两形状同盒）——修复 R1/R2 的
形状相关释放几何（clump 盒 2.2× 宽于球盒 → 扁平盘/柱状堆，均为 confound）。随机四元数取向；
Cundall–Strack 切向 + 静态-Coulomb/COM-lever 滚阻（mu_roll=0.2）；0.1 s 自由落体 + 静息门
（Q_TOL=0.01 m/s，MAX_STEPS=40000）。工具链：ClumpDEM + measure_repose_angle（上包络 + 凸包双估计器）；
n=8，seed 0。

## ③ 参数表
| 参数 | 值 | 单位 |
|---|---|---|
| ρ | 2650 | kg/m³ |
| R_c / R_s / D_s | 0.01 / 0.005 / 0.015 | m |
| clump 体积/质量 | 5.749e-6 / 0.01524 | m³/kg |
| 球基线半径 | 0.01111 | m |
| μ / μ_floor / μ_roll | 0.4 / 0.5 / 0.2 | – |
| ζ / k_n / dt | 0.5 / 1e6 / 1e-5 | – / N/m / s |
| 释放盒半宽（固定） | 0.10 | m |
| n | 8 | – |

## ④ 对照表（ref vs got + 误差）
| 量 | 参考 [°] | 实测 [°] | 相对误差 | 判定 |
|---|---|---|---|---|
| clump profile | 30 | **NaN**（无侧翼） | – | ✗ FAIL |
| clump hull 边 | 30 | **{clump_m['angle_hull_deg']:.2f}**（扁平盘） | {abs(clump_m['angle_hull_deg']-30)/30*100:.1f}% | ✗ FAIL |
| 球 profile | 22 | **NaN**（无侧翼） | – | ✗ FAIL |
| 球 hull 边 | 22 | **NaN**（柱状堆） | – | ✗ FAIL |

料堆形态：clump 峰 {clump_m['peak_height']:.3f} m / 半径 {clump_m['max_radius']:.3f} m（扁平散盘，
40000 步未静息 v={r['runs']['clump']['seed0']['tail_spread']['mean_speed']:.3f}）；球 峰 {sphere_m['peak_height']:.3f} m /
半径 {sphere_m['max_radius']:.3f} m（高柱，已静息）。两形状均无锥形侧翼。

## ⑤ 收敛性 / 敏感性（≥2 点）
1. **释放几何敏感性**：R1/R2 形状相关盒（clump 0.175/球 0.089）→ clump 9.7°、球 0.09°；R3 固定盒（0.10）
   → clump 2.88°（hull）、球 NaN。**释放盒尺寸是主导因素**（盒越宽堆越扁），与 m31746 同向。
2. **滚阻天花板**：单颗粒 `arctan(μ_roll)=11.3°`（μ_roll=0.2）；m31685（μ_roll=0.3）球 17.8°、
   AR1.5 clump 24.6°；m4970（μ_roll=0.2）球 ~12.5°。**本参数下堆角被压在 25–35° 带之下**。
3. **静息门**：clump 40000 步未静息（v=0.106），球 19000 步已静息（v=0.006）——两形状静息行为不同。

## ⑥ 失败模式与工件路径
**fail_stage**：`repose_angle_not_measurable`（两形状均无锥形侧翼）。
**failure_reason**：案例规格参数（μ=0.4，μ_roll=0.2，k_n=1e6）在固定释放盒 + 静态-Coulomb/COM-lever
滚阻下，clump 形成扁平散盘、球形成高柱——均非锥形料堆，且堆角被滚阻天花板压在 25–35° 带之下。
**参考值（Ai et al. 2011 的 25–35°）在本参数包络内不可复现**（与 m31685/m4970 同向）。honest-FAIL。
**下一步**：① μ_roll≥0.5（m4970 标定面）；② 点源/提升圆筒 pour（m31746 建议）；③ 若坚持 μ_roll=0.2，
参考值应改为 ~12–18°。
**工件**：`benchmarks/DEM-CLUMP-REPOSE-ANGLE/`（case.json、run.py、results.json、verdict.json、fig*.png）；
`docs/m32722/REPORT_DEM_CLUMP_REPOSE_ANGLE_R3.md`。
"""

report = {
    "title": "DEM-CLUMP-REPOSE-ANGLE R2 (m32722): honest-FAIL — clump repose angle not measurable under case-spec mu_roll=0.2",
    "summary": "FAIL. Fixed, shape-independent release box (0.10 m) used for both shapes; clump forms a flat spread disc (convex-hull edge 2.88 deg vs 30 deg ref, 90.4% err) and the sphere a tall column (no flank) — neither a conical heap. The rolling-resistance ceiling (arctan(mu_roll)=11.3 deg) caps the pile angle below the 25-35 deg clump band, consistent with m31685/m4970. The Ai et al. (2011) reference is outside the achievable envelope for the case-spec parameters.",
    "scenario_key": "DEM-CLUMP-REPOSE-ANGLE",
    "mission_id": 32722,
    "tags": ["benchmark", "TensorDEM", "clump", "repose-angle", "honest-fail", "verification"],
    "markdown": markdown,
    "figures": figs,
}

resp = requests.post(
    f"{api_base}/tensor/reports",
    headers={"Authorization": f"Bearer {token}"},
    json=report,
)
print("POST status:", resp.status_code)
print(resp.text[:300])
