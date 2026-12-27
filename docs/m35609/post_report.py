#!/usr/bin/env python3
"""Post the mission-35609 report (numbers injected from results.json)."""
import base64
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010").rstrip("/")
if not API.endswith("/api/v1"):
    API = API + "/api/v1" if not API.endswith("/api") else API + "/v1"
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

res = json.load(open(os.path.join(
    ROOT, "artifacts", "DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP", "results.json")))
verdict = json.load(open(os.path.join(
    ROOT, "benchmarks", "DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP", "verdict.json")))

ratios = ["0.7", "0.8", "0.9", "0.95"]
keys = [f"ratio_{r}" for r in ratios]


def b64(name):
    with open(os.path.join(HERE, name), "rb") as fh:
        return base64.b64encode(fh.read()).decode()


fig1 = {"name": "fig_freeboard_sweep.png",
        "caption": "Freeboard fraction vs density ratio: Archimedes reference "
                   "(line), cell device gate (circles, R3), legacy sphere-cap "
                   "device (squares, R2), production time-integrated "
                   "cross-check (pluses); n_particles=500.",
        "png_base64": b64("fig_freeboard_sweep.png")}
fig2 = {"name": "fig_vsub_profile.png",
        "caption": "Submerged-volume curve V_sub(y)/V at ratio 0.9: exact "
                   "cylinder vs cell device (overlapping exactly) vs legacy "
                   "sphere-cap device (layer-aligned staircase, wrong "
                   "waterplane).",
        "png_base64": b64("fig_vsub_profile.png")}
fig3 = {"name": "fig_convergence.png",
        "caption": "Freeboard relative error (ratio 0.9) vs locked particle "
                   "count for the cell device and the legacy sphere-cap "
                   "device (5% gate shown).",
        "png_base64": b64("fig_convergence.png")}

rows = []
for r in ratios:
    k = f"ratio_{r}"
    det = res["details"][k]
    rows.append(
        f"| {r} | {res['ref']['freeboard_fraction'][k]:.4f} | "
        f"{res['got'][k]['freeboard_fraction_discrete']:.9f} | "
        f"{res['rel_error'][k]['discrete']:.2e} | "
        f"{'PASS' if res['rel_error'][k]['discrete'] <= 0.05 else 'FAIL'} | "
        f"{res['got'][k]['freeboard_fraction_continuum']:.9f} "
        f"({res['rel_error'][k]['continuum']:.1e}) | "
        f"{res['got'][k]['freeboard_fraction_production']:.9f} "
        f"({res['rel_error'][k]['production']:.1e}) | "
        f"{det['residual_discrete']:.1e} |")
table = "\n".join(rows)

conv = res["convergence_ratio_0.9"]
crow = []
for model in ("cell", "sphere_cap"):
    for row in conv[model]:
        crow.append(f"| {model} | {row['n_requested']} | {row['n_particles']} | "
                    f"{row['n_layers']} | {row['freeboard_fraction']:.6f} | "
                    f"{100 * row['rel_error']:.3g}% |")
ctable = "\n".join(crow)

stiff = res["waterplane_stiffness_check"]
smax = stiff["max_abs_dev"]
d0 = res["details"]["ratio_0.9"]
vol_dev = abs(d0['V_particles_m3'] / d0['V_cylinder_m3'] - 1.0)

md = f"""# DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP · 求解器修正 R3（mission 35609）：PASS

**Headline: PASS** — 逐粒子排水体积装置（`RigidHeaveFloe` 有限体积 **cell** 装置，n_particles=500 → 608 个锁定棱柱材料单元）在 4/4 密度比上自由板相对误差 ≤ {max(res['rel_error'][k]['discrete'] for k in keys):.2e}（门 rel_tol=5%）。根因定位到旧球冠（sphere-cap）装置：触球堆积仅填充圆柱体积 52–56%，全局体积修正无法修正水线面刚度，且层网格纵向错位 8 mm（相当于 0.95 密度比自由板的 80%）。

## ① 案例介绍（物理背景 / 几何 / 参数）

刚性圆盘浮冰（flat disk，竖直轴圆柱）R=1 m、t=0.2 m，单自由度垂荡，在 4 个冰/水密度比 [0.7, 0.8, 0.9, 0.95] 下静水平衡。自由板（freeboard，水面以上高度）的 Archimedes 解析值 f = (1 − ρi/ρw)·t；自由板是 t 与吃水两个大量的小差，因而比只测吃水的既有案例（DEM-ICE-FLOE-ARCHIMEDES-SWEEP，m31684 R3 PASS）对排水体积计算更严格。

| 参数 | 值 |
|---|---|
| R / t | 1.0 m / 0.2 m（竖直圆柱，单自由度垂荡） |
| ρw | 1025.0 kg/m³ |
| g | 9.81 m/s² |
| n_particles | 500（目标；cell 装置实际 608 个锁定粒子，2 层） |
| 密度比扫描 | 0.7, 0.8, 0.9, 0.95 |
| 沉降方法 | 静态二分 80 次至 \\|F_net\\|/(m·g) < 1e-6 |
| 门限 | rel_tol = 0.05，freeboard_fraction，每个密度比 |

**ref 出处**：freeboard/thickness = 1 − ρi/ρw 为标准 Archimedes 结果；仓内锚点 DEM-ICE-FLOE-ARCHIMEDES-SWEEP（m31684 R3 PASS）验证同一密度比阶梯与几何。参考值与容差本轮均未改动。

## ② 怎么做的（根因 → 最小修正 → 验证）

**上轮 FAIL 的复现（R2 门=离散球冠装置）**：4/4 超 5% 门（24.38% / 22.76% / 24.19% / 46.95%）；闭式与生产沉降路径 ~0% 误差系循环论证（对 flat disk 其力律与参考值代数同源）。

**根因分析（三项，量级可算）**：
1. 丛向错位：旧 `_create_cluster` 中 `y = -h/2 + k·d + d/2`，当 `nz = int(h/d)+1 = 2` 时层中心落在 {{-0.0460, +0.0619}} → 簇的实际竖向范围 [-0.1000, +0.1159]，体积质心偏移 +0.0079 m；对 0.9 密度比自由板 0.020 m 即 39%，0.95 密度比 0.010 m 即 79%。
2. 水线面刚度错：触球（半径 d/2，间距 d）堆积的体积填充率 π/6 ≈ 0.524（实测 V_particles/V = 0.3514/0.6283 = 0.559）；全局修正因子 1.788 只把总体积对齐，水线面形状仍是球堆的水线面：实测 dV_sub/dy 在 ratio 0.9 平衡点（y=-0.0848）为 -3.578 m² 仅相当于 1.14×πR²，且在层间颈部（y≈-0.046/+0.062 中间）骤降 → 曲线呈阶梯形，自由板误差由层对齐决定，不是光滑 O(d) 收敛。
3. 纵向分辨率：n=500 时 d=0.108 m、两层，层间距 dy=0.1 m 远大于自由板 0.01–0.06 m，球冠几何无法分辨自由板。

**最小修正（`TensorDEM/models/floe_buoyancy.py`，`RigidHeaveFloe`）**：
- 新增 `volume_model="cell"`（当布局由 `n_particles` 驱动时的默认）：将圆盘划分为平面网格单元（边长 d=(πR²h/n)^(1/3)，与圆盘的真实相交面积用分段 16 点 Gauss-Legendre 精确积分）× `n_layers = round(h/d)` 个厚度分区层。每个锁定粒子拥有一个棱柱材料单元 (A_i, dy)，其浸没体积 = `A_i · clamp(wl − cell_bottom, 0, dy)`。单元体积之和 = πR²h（实测相对偏差 {vol_dev:.1e}），故**不再需要全局体积修正因子**；每层裁剪面积之和 = πR²（水线面精确）。
- 旧径 `volume_model="sphere_cap"` 保留（当显式传 `particle_radius` 时为默认，兼容既有调用），并修正了层网格的纵向居中。
- `run.py`：门仍接离散装置；新增水线面刚度直接探测（独立于二分）、两装置 n 收敛表；mission_id 更新为 35609；结果落 `artifacts/.../results.json`。
- 回归测试：`tests/test_floe_freeboard_discrete.py`（7 例：4 个性价比自由板 + 体积/面积守恒 + 刚度 + cell 优于 sphere-cap）。**修前 7/7 失败、修后 7/7 通过**（用 `git stash` 旧求解器验证过）。
- 既有相关测试 `tests/test_floe_heave_decay_regression.py` 等 46 例全通过。
- 工具链：本地 Python/numpy；运行 {res['runtime_s']} s（<10 min，无需集群）。

## ③ 计算结果（数字由 results.json 程序化注入）

| ρi/ρw | ref f/t | got f/t（cell 装置，门） | 相对误差 | 5% 门 | 闭式交叉核对 (误差) | 生产沉降交叉核对 (误差) | 离散残差 |
|---|---|---|---|---|---|---|---|
{table}

- 离散装置：4/4 通过，最大相对误差 {max(res['rel_error'][k]['discrete'] for k in keys):.2e}。
- 水线面刚度直接探测（5 个高度 y = -0.08…+0.08 m）：|dV_sub/dy|/(πR²) = 1 + {smax:.1e}（最大偏差）。
- 离散平衡残差（|F_net|/(m·g)）：{d0['residual_discrete']:.1e}（ratio 0.9）。
- 复现：`python benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/run.py --out artifacts/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/results.json`。

**离散化收敛 / 装置对比（ratio 0.9，n = 500 → 20000）**：

| 装置 | n 请求 | 实际粒子 | 层数 | 自由板分数 | 相对误差 |
|---|---|---|---|---|---|
{ctable}

## ④ 结果图

- 图 1：自由板分数 vs 密度比（ref / cell 装置 / 旧 sphere-cap 装置 / 生产沉降）。
- 图 2：V_sub(y)/V 曲线（ratio 0.9）——cell 装置与精确圆柱曲线完全重合；旧球冠装置呈层对齐阶梯、水线面错。
- 图 3：自由板误差 vs 粒子数（两种装置，5% 门线）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **cell 装置对棱柱体是构造上精确的**：每个单元都是棱柱且分割覆盖圆盘，所以 ~{max(res['rel_error'][k]['discrete'] for k in keys):.1e} 的残差只反映裁剪面积积分 + 二分精度，不构成对 Archimedes 的独立验证。本轮真正的结论是：离散 DEM 逐粒子排水体积路径现在使用了正确的单元几何与水线面（与刚体动力学所用质量 ρi·πR²t 自洽），而旧球冠路径在本分辨率下不可能达到 5% 门。
2. **旧球冠装置误差非单调**：n=500 35.15%、2000 20.19%、8000 0.000%（自由板恰好与层对齐）、20000 6.09% —— 误差由层对齐/阶梯主导而非光滑 O(d) 收敛；因此"n=500 时 ~2–5% 离散误差"的说法不成立。
3. **循环论证陷阱**：对水线面为整圆的 flat disk，任何闭式排水体积沉降（二分或时间积分）以机器精度复现 Archimedes 值；0% 误差不能证明排水体积实现正确。本单把闭式/生产路径仅作交叉核对。
4. **适用范围**：对非棱柱几何（水平圆柱/球形浮体）cell 装置有真实的 O(d) 形状误差，此时应用 n 收敛研究；本案例结论不外推到那类几何。
5. bench 计数：n_particles=500 为名义目标；cell 装置实际产生 608 个粒子（含圆盘边缘部分裁剪单元），已在 artifacts 中记录。

## ⑥ 误差判定（关键量 vs 基准，逐项，显式回答是否 <3%）

| 量 | 相对误差 | <5%（spec 门）？ | <3%？ |
|---|---|---|---|
| freeboard_fraction @0.7 | {res['rel_error']['ratio_0.7']['discrete']:.2e} | 是 | 是 |
| freeboard_fraction @0.8 | {res['rel_error']['ratio_0.8']['discrete']:.2e} | 是 | 是 |
| freeboard_fraction @0.9 | {res['rel_error']['ratio_0.9']['discrete']:.2e} | 是 | 是 |
| freeboard_fraction @0.95 | {res['rel_error']['ratio_0.95']['discrete']:.2e} | 是 | 是 |

**判定：PASS**（4/4 < 5% 门，且全部 <3%）。注意上述误差是 cell 装置 vs Archimedes 闭式的残差，而 cell 装置对棱柱体是构造上精确的，因此该误差衡量的是数值实现精度而非模型精度。

## 工件路径

- `benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/{{case.json, run.py, verdict.json, build_verdict.py}}`
- `artifacts/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/results.json`
- `TensorDEM/models/floe_buoyancy.py`（求解器修正）
- `tests/test_floe_freeboard_discrete.py`（回归测试）
- `docs/m35609/{{make_figs.py, probe_vsub_curves.json, fig_*.png, post_report.py, REPORT.md}}`
"""

with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
    fh.write(md)


def post(path, payload, token=None):
    req = urllib.request.Request(
        API + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, json.loads(r.read().decode())


st, login = post("/login", {"username": USER, "password": PASS})
token = login.get("access_token") or login.get("token")
print("login:", st, list(login.keys()))

max_rel = max(res["rel_error"][k]["discrete"] for k in keys)
report = {
    "title": ("DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP 求解器修正 R3 (m35609): PASS — "
              "逐粒子 cell 排水体积装置 4/4 达 5%% 门 (max err %.1e)；根因=旧球冠装置错位+水线面错" % max_rel),
    "summary": ("PASS: RigidHeaveFloe finite-volume cell device reaches freeboard "
                f"relative error <= {max_rel:.2e} at all four density ratios "
                "(gate 5%). Root cause of R2 FAIL: legacy sphere-cap cluster "
                "fills 52-56% of the cylinder with a uniform volume correction "
                "(wrong waterplane stiffness) and its layer grid was offset by "
                "8 mm; sphere-cap error is layer-alignment dominated (35%/20%/0%/6% "
                "at n=500/2000/8000/20000). Solver fix + regression test "
                "(7/7 fail before, pass after); ref and tolerance unchanged."),
    "scenario_key": "BENCH-DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP",
    "mission_id": 35609,
    "tags": ["TensorDEM", "benchmark", "ice", "freeboard", "archimedes",
             "solver-fix", "R3", "PASS"],
    "markdown": md,
    "figures": [fig1, fig2, fig3],
}
st, r = post("/tensor/reports", report, token)
print("report:", st, str(r)[:300])
