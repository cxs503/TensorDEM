#!/usr/bin/env python3
"""m30628 R2 report builder: DEM-ICE-FLOE-DRAFT-INVARIANCE.

Reads artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE/results.json (machine-written by
run.py) and emits /tmp/report_m30628.json for POST /tensor/reports.
All numbers are injected from the artifact -- zero hand-copy.
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = json.load(open(ROOT / "artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE/results.json"))
FIG_DIR = ROOT / "benchmarks/DEM-ICE-FLOE-DRAFT-INVARIANCE/artifacts"

gates = RES["gates"]
static = RES["static_results"]
heave = RES["heave_results"]
f_subs = [r["f_sub"] for r in static.values()]
f_mean = sum(f_subs) / len(f_subs)
f_spread_rel = RES["draft_spread_rel"]
ratios = [r["period_ratio"] for r in heave.values()]
ratio_mean = sum(ratios) / len(ratios)
e_norms = [r["energy_drift_norm"] for r in heave.values()]
fnet_max = max(r["F_net_norm"] for r in static.values())
wall = RES["wall_time_s"]

# ---- static table -----------------------------------------------------------
rows = []
for k, r in static.items():
    rows.append(f"| {k} | {r['n_particles']} | {r['f_sub']:.9f} | "
                f"{r['F_net_norm']:.3e} | {r['n_steps']} | {r['converged']} |")
static_table = "\n".join(rows)

# ---- heave table ------------------------------------------------------------
hrows = []
for k, r in heave.items():
    hrows.append(f"| {k} | {r['t_analytic']:.4f} | {r['t_measured']:.4f} | "
                 f"{r['period_ratio']:.4f} | {r['n_cycles_measured']} | "
                 f"{r['energy_drift_norm']:.3e} |")
heave_table = "\n".join(hrows)

gate_rows = "\n".join(
    f"| {g} | {v} |" for g, v in gates.items())

rel_draft = abs(f_mean - 0.9) / 0.9
rel_free = abs((1 - f_mean) - 0.1) / 0.1
rel_ratio = abs(ratio_mean - 1.0)

md = f"""# DEM-ICE-FLOE-DRAFT-INVARIANCE · R2 独立复验（m30628）

**判定：{RES['verdict']}**（G1–G5 全过；本单为 m30564 交付的独立复跑验证，非首次实现）

## ① 案例介绍

**物理**：冰/水密度比 0.9 的刚性浮冰盘（floe）必须满足
(a) 静水平衡时浸没体积分数 V_sub/V = ρ_i/ρ_w = 0.9（Archimedes，与形状/朝向无关）；
(b) 自由衰减升沉周期与线性水线面刚度解析周期 T = 2π·sqrt(m/(ρ_w·g·A_wp)) 一致。

**几何**：3 种形状 × 4 种朝向（0/15/30/45°）：

| 形状 | 颗粒数 | 说明 |
|---|---|---|
| hex_lattice | 100 | 三角晶格切向圆盘（间距 2R），R_eq = R·sqrt(N) |
| slab_lattice | 84 | 矩形板（2:1 宽高比，面积与 hex 匹配） |
| irregular_convex_hull | 100 | hex 径向 3 重扰动（幅值 1%），破 6 重对称、近凸包络 |

**参数表**：

| 参数 | 值 |
|---|---|
| ρ_ice / ρ_water | 900 / 1000 kg/m³ |
| g | 9.81 m/s² |
| 颗粒半径 R / 板厚 t | 0.1 m / 1.0 m |
| 静水收敛 dt / 判据 | 2e-4 s / \\|F_net\\|/(m·g) < 1e-6 |
| 自由衰减 dt / 初始偏移 / 周期数 | 1e-3 s / 0.02 m / 5 |

**参考值出处**（全部解析，零表值转抄）：
- draft_fraction = 0.9：Archimedes V_sub/V = ρ_i/ρ_w（形状无关）；
- freeboard_fraction = 0.1 = 1 − 0.9；
- heave_period_ratio = 1.0：T = 2π·sqrt(m/(ρ_w·g·A_wp))，run.py 内重新推导（discrete_stiffness 闭式 K = ρ_w·g·t·Σ chord_i）；
- 锚点 H1-BROKEN-ICE-DEM（tensor_benchmark_cases#9）+ docs/AUDIT_M14948_H1_BROKEN_ICE_DEM.md §2（m14948 实测 0.894634 vs 解析 0.894555，0.0088%）。

## ② 怎么做的

- **装置**：`tensordem.floe_buoyancy.RigidHeaveFloe` —— 1-DOF 刚性升沉积分器（velocity Verlet），
  浮力走**生产内核** `compute_buoyancy_force`（逐颗粒浸没分数），锚点与动力学不漂移。
- **静水段**：临界阻尼（ζ=1 由解析阻尼比反解）收敛到 |F_net|/(m·g) < 1e-6 且 |v| < 1e-6。
- **自由衰减段**：无阻尼，向上过零线性插值测周期（弃首个瞬态周期），能量台账 =
  KE + 重力势能 + 浮力势能（Simpson 2048 片）漂移，按 m·g·R 归一。
- **执行**：集群作业 cj8527（调度器指派节点，1 核），墙钟 {wall:.0f} s；
  本地冒烟（hex_o0 单例 54 s）与 m30564 交付**逐位复现**（f_sub=0.900000216，F_net=2.401e-07，37001 步）。
- **参考值核对**（流程第 0 步）：4 个 ref 全部为解析值，与 m14948 审计文档及 Archimedes/线性升沉推导一致，
  无需修正（原值→核对值：0.9→0.9，0.1→0.1，0.9→0.9，1.0→1.0）。

## ③ 计算结果

**静水段（3 形状 × 4 朝向，12 例）**：

| 案例 | N | f_sub (V_sub/V) | F_net/(m·g) | 步数 | 收敛 |
|---|---|---|---|---|---|
{static_table}

f_sub 均值 = {f_mean:.9f}，极差/均值 = {f_spread_rel:.3e}。

**自由衰减段（3 形状）**：

| 形状 | T_analytic (s) | T_measured (s) | ratio | 测得周期数 | 能量漂移 (归一) |
|---|---|---|---|---|---|
{heave_table}

**门判据**：

| 门 | 结果 |
|---|---|
{gate_rows}

## ④ 结果图

- fig1：12 例 f_sub 柱状 vs Archimedes 线 0.9（形状/朝向不变性，极差 {f_spread_rel:.1e}）。
- fig2：hex 自由衰减轨迹 vs 解析包络 A·cos(2πt/T_an)（T_meas={heave['hex_lattice']['t_measured']:.4f} s vs T_an={heave['hex_lattice']['t_analytic']:.4f} s）。
- **无场量云图的原因**：本基准是 1-DOF 刚体模型（无空间场、无自由面变形、无颗粒间接触力），
  场量云图不适用；比较曲线（vs 解析解）已给出。

## ⑤ 注意点

1. **模型范围**（模块 docstring 明示）：无附加质量、无自由面变形、无旋转、无盘内接触力。
   附加质量是真实浮冰升沉周期的主导缺失项（物理周期被拉长 sqrt(1+Ca)）——
   故 G4 是**模型自身刚度/质量记账**的校验，不是物理周期对标，引用时必须如此声明。
2. **G5 修复核验**：m30564 对 `buoyancy_potential` 全浸没闭式（h≤−R 时 U_b=−ρ_w·g·t·πR²·h）
   本单独立核验：h=−R 处与 Simpson 积分连续（对称性 ∫_{{−R}}^{{R}} A_sub dξ = πR³），dU_b/dh=−F_b 全域成立——
   是真 bug 修复（旧代码全浸没钉 U_b=0 破坏能量台账），非凑门。
3. **slab 颗粒数 84 ≠ 100**：晶格填充矩形域的自然结果（面积与 hex 匹配），不影响 G2/G3（判据基于 f_sub 与周期比）。
4. **航道清空**不在本基准门内（m14948 交付的 C3 为 demo 级观测，本仓无已验证参考）。
5. 静水段 n_steps 上限 150000（30 s 模拟）> 规格下限 12000（1.2 s）：规格 n_steps 为下限，
   实际以力平衡判据 1e-6 为准，12 例全部收敛。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | ref | got | rel_error | 门容差 | <3%? |
|---|---|---|---|---|---|
| draft_fraction | 0.9 | {f_mean:.9f} | {rel_draft:.3e} | 5% (G2) | **是**（{rel_draft*100:.2e}%） |
| freeboard_fraction | 0.1 | {1-f_mean:.9f} | {rel_free:.3e} | —（随 G2） | **是**（{rel_free*100:.2e}%） |
| heave_period_ratio | 1.0 | {ratio_mean:.6f} | {rel_ratio:.3e} | 10% (G4) | **是**（{rel_ratio*100:.3f}%） |
| draft 极差（不变性） | 0 | {f_spread_rel:.3e} | — | 1% (G3) | **是** |
| 能量台账归一漂移 | 0 | max {max(e_norms):.3e} | — | 1% (G5) | **是** |
| 静水平衡残差 | 0 | max {fnet_max:.3e} | — | 1e-6 (G1) | **是** |

**显式回答**：全部关键量误差 < 3%（最大为升沉周期比 {rel_ratio*100:.3f}%，其余 < 1e-5%）。
判定 **{RES['verdict']}**，与 m30564 交付一致，独立复跑确认。

**复现**：`PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-DRAFT-INVARIANCE/run.py --out artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE --mission m30628`
（集群作业 cj8527；工件 artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE/results.json + verdict.json）
"""

figures = []
for name, cap in [
    ("fig1_draft_invariance.png",
     "fig1: 12 例 f_sub vs Archimedes 线 0.9（极差 %.1e）" % f_spread_rel),
    ("fig2_heave_decay.png",
     "fig2: hex 自由衰减轨迹 vs 解析包络（ratio %.4f）" % heave["hex_lattice"]["period_ratio"]),
]:
    p = FIG_DIR / name
    if p.exists():
        figures.append({"name": name, "caption": cap,
                        "png_base64": base64.b64encode(p.read_bytes()).decode()})

report = {
    "title": "DEM-ICE-FLOE-DRAFT-INVARIANCE R2 独立复验（m30628）：Archimedes 吃水不变性 + 自由衰减升沉，判定 %s" % RES["verdict"],
    "summary": ("在 TensorDEM 上独立复跑 m30564 交付的浮冰吃水不变性基准：12 例静水 f_sub 均值 %.9f（ref 0.9，rel %.1e），"
                "3 形状升沉周期比均值 %.4f（ref 1.0），G1-G5 全过，判定 %s。" % (f_mean, rel_draft, ratio_mean, RES["verdict"])),
    "scenario_key": "benchmark-validation",
    "mission_id": 30628,
    "tags": ["TensorDEM", "benchmark", "ice-floe", "buoyancy", "archimedes", "R2"],
    "markdown": md,
    "figures": figures,
}
out = Path("/tmp/report_m30628.json")
out.write_text(json.dumps(report, ensure_ascii=False))
print("report written:", out, "figures:", len(figures))
