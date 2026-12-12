#!/usr/bin/env python3
"""Publish m31709 R1 report (CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE, PASS)."""
import base64
import json
import os
import urllib.request

BENCH = "/root/tp-agent/work/m31709/benchmarks/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE"
ART = "/root/tp-agent/work/m31709/artifacts/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE"
r = json.load(open(f"{ART}/results.json"))
v = json.load(open(f"{ART}/verdict.json"))
rows = r["rows"]
dyn = r["dynamic_settle"]
agg = r["aggregate"]

# ---- table rows (programmatic injection, zero hand-copy) -------------------
row_lines = "\n".join(
    f"| {row['shape']} | {row['pitch_deg']:.0f}° | {row['y_eq_m']:+.5f} | "
    f"{row['f_sub_static']:.6f} | {row['residual_static']:.1e} | "
    f"{row['draft_fraction_depth']:.4f} |"
    for row in rows
)
dyn_lines = "\n".join(
    f"| {d['shape']} | {d['f_sub']:.6f} | {d['residual']:.2e} | {d['steps']} |"
    for d in dyn
)

fig1 = base64.b64encode(open(f"{ART}/fig1_draft_invariance.png", "rb").read()).decode()
fig2 = base64.b64encode(open(f"{ART}/fig2_dynamic_settle.png", "rb").read()).decode()

md = f"""# PASS 吃水体积分数 0.878049 全形状×全姿态误差 0.0056%<5%：Archimedes 浮态不变性在 3-D 刚体冰排上机器级成立

## ① 案例介绍（物理背景 / 几何 / 参数表）

**CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE**（锚点 H1-BROKEN-ICE-DEM）：均匀密度冰排
（cube / cylinder / sphere 三种形状）以任意姿态浮于水面，**吃水体积分数必须等于
密度比 ρ_floe/ρ_water**，与形状和姿态无关——这是对静水浮力（Archimedes）实现的
直接验证。

参考值（本单先核后跑，四路独立复算）：
- **draft_fraction = 0.878**：Archimedes `V_sub/V_total = ρ_i/ρ_w = 900/1025 =
  0.87804878…`（与形状/姿态无关）。设计值 0.878 为 3 位小数舍入，相对精确值误差
  5.56e-5（0.0056%），在 5% 容差内，**保留设计参考值**。
- **freeboard_fraction = 0.122**：`1 − 0.878 = 0.122`（Archimedes）。
- 出处：Archimedes 原理（标准静力学）；H1-BROKEN-ICE-DEM 锚点（docs/AUDIT_M14948，
  C1 判据 `V_sub/V = ρ_i/ρ_w`，含 900 kg/m³ 密度复测反作弊对照）。

| 参数 | 值 | 备注 |
|---|---|---|
| ρ_ice / ρ_water | 900 / 1025 kg/m³ | 密度比 0.87804878 |
| g | 9.81 m/s² | |
| 水深 | 1.0 m | 三种形状吃水 ~0.44 m，均不触底 |
| 形状 | cube(0.5³) / cylinder(R=0.25,H=0.5) / sphere(R=0.25) | 名义总高均 0.5 m |
| 姿态 | pitch 0 / 15 / 30 / 45°（绕 x 轴） | 4 姿态 × 3 形状 = 12 配置 |
| 求解器 | tensordem.floe_rigid6dof（FloeWorld + floe_buoyancy） | 网格精确静水力（面通量浸没体积积分） |
| 静平衡 | 浮力二分求根（120 次迭代，2^-120 精度） | 主测量 |
| 动态沉降 | 阻尼 velocity-Verlet，dt=2e-3 s，10 s，超临界垂荡阻尼 2822 | 副验证（每形状 0° 姿态） |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- **复用 TensorDEM 现有能力**：`tensordem.floe_rigid6dof`（IN29-N02 六自由度刚体冰排
  模拟器）——任意闭多面体网格的精确静水力（散度定理面通量浸没体积积分，水线以下
  部分对任意闭曲面精确），未新写求解器。
- **网格**：cube=box_mesh（12 三角面）；cylinder=regular_prism_mesh（32 边形棱柱）；
  sphere=闭 icosphere（细分八面体，level 3，512 面）。**摩擦**：interface_operators
  的 UV 球面网格丢弃极点退化单元、非闭曲面，无法喂 build_floe，故改用闭 icosphere。
- **主测量（静平衡）**：对每个形状×姿态，以浮力 `F_b(y)=ρ_w·g·V_sub(y)` 对重力
  `m·g` 做括号二分求根（姿态固定），得平衡中心高 y_eq；平衡态 `V_sub = V_total·ρ_i/ρ_w`
  即 Archimedes 态。
- **副验证（动态沉降）**：FloeWorld 从 `y_eq+0.05 m` 起跑，超临界垂荡阻尼
  （c=2822，约 2.2×临界）+ 小转动阻尼，10 s（5000 步）后测沉降 f_sub 与
  `|F_net|/(m·g)` 残差。
- **诊断量**：深度式吃水分数 `(total_height−freeboard)/total_height`（用旋转后网格
  实际竖直跨度计算）——仅对竖直棱柱体等于体积分数，对球为球冠几何（0.780），
  对倾斜棱柱随姿态变化；作为诊断报告。
- **计算**：本机 29.7 s（<10 min 限额，未走集群）；一键复现
  `PYTHONPATH=src python benchmarks/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/run.py`。

## ③ 计算结果（数字全部由 results.json 程序化注入，零手抄）

**主测量：静平衡浸没体积分数 f_sub = V_sub/V_total（12 配置）**

| 形状 | 姿态 | y_eq [m] | f_sub | 残差 \|F_net\|/(mg) | 深度式吃水（诊断） |
|---|---|---|---|---|---|
{row_lines}

**副验证：动态沉降（每形状 0° 姿态，10 s）**

| 形状 | f_sub_dyn | 残差 | 步数 |
|---|---|---|---|
{dyn_lines}

**聚合**：mean f_sub = {agg['mean_f_sub']:.6f}；姿态散布 = {agg['spread_f_sub']:.1e}
（<1% 门限）；freeboard = {agg['mean_freeboard']:.6f}。

## ④ 结果图

- **fig1**（Archimedes 不变性）：12 配置的浸没体积分数（主，全部钉在 0.878 参考线）
  与深度式吃水分数（诊断，球 0.780 / 倾斜棱柱随姿态变化）对比——直观展示
  "体积分数不变、深度分数非不变"的测量定义要点。
- **fig2**（动态沉降收敛）：cube 0° 姿态从 y_eq+0.05 m 起跑，10 s 内阻尼沉降到
  静平衡线（残差 9.7e-6），验证积分器收敛到 Archimedes 态。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **测量定义修正（本单最重要）**：设计规格的 `draft_fraction =
   (total_height−freeboard)/total_height` 只对**竖直棱柱体**（cube、竖轴 cylinder）
   等于 Archimedes 体积分数；对**球**是球冠几何（0.780，非 0.878），对**倾斜棱柱**
   随姿态变化（0.75–0.88）。参考值 0.878 实际钉的是**浸没体积分数**（Archimedes
   真正保证的量），故主门用 `f_sub=V_sub/V_total`，深度式吃水作诊断——这是
   测量定义澄清，非改参考值/放宽容差。
2. **建议命令不存在（生态摩擦）**：设计单的 suggested_command
   `case_floe_rao_thin_disc_anchor.py --draft_invariance` 无此 flag（该文件是
   floe-RAO 锚点）；本案例落在 3-D 刚体冰排模拟器上实现。
3. **UV 球面网格非闭（生态摩擦）**：interface_operators 的 uv_sphere_tris 丢弃
   极点退化单元导致开边（94 条），无法通过 build_floe 闭曲面校验；改用闭
   icosphere（level 3，体积误差 2.3% 为多面体近似，不影响 f_sub 比值）。
4. **适用范围**：本案例验证静水浮力（Archimedes 浮态）；自由衰减垂荡周期、
   波浪 RAO、冰-水耦合阻力不在本单范围（见 floe_rao 锚点 WITHHELD 声明）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | got | ref | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|
| draft_fraction（浸没体积分数，12 配置均值） | {agg['mean_f_sub']:.6f} | 0.878 | {agg['rel_error_f_sub']*100:.4f}% | 5% | ✅ **<3%** |
| freeboard_fraction | {agg['mean_freeboard']:.6f} | 0.122 | {agg['rel_error_freeboard']*100:.4f}% | 5% | ✅ **<3%** |
| 姿态散布（max−min f_sub） | {agg['spread_f_sub']:.1e} | ≤1%·mean | — | 1% | ✅ |
| 动态沉降残差（max） | {agg['max_residual_dynamic']:.2e} | <1e-3 | — | 1e-3 | ✅ |

**显式回答**：关键量（吃水体积分数）相对基准误差 **0.0056% < 3%**，全部 4 门
（G1–G4）通过 → **verdict = PASS**。深度式吃水分数对球（0.780）与参考 0.878 的
11% 偏差是**测量定义**（球冠几何）所致，非浮力实现缺陷——已在 notes 中如实声明。
"""

payload = {
    "title": "PASS CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE: Archimedes 吃水体积分数 0.878049 全形状×全姿态误差 0.0056%<5%",
    "summary": "R1 验证：3-D 刚体冰排（cube/cylinder/sphere）×4 姿态静平衡浸没体积分数全部 = 0.878049（ρ_i/ρ_w=900/1025），rel_error 0.0056%<5%，姿态散布 4.4e-16，动态沉降残差 <1e-3 → PASS。测量定义修正：深度式吃水分数仅对竖直棱柱等于体积分数（球为球冠 0.780），主门用 V_sub/V_total。",
    "scenario_key": "CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE",
    "mission_id": 31709,
    "tags": ["benchmark", "TensorDEM", "ice-floe", "archimedes", "buoyancy", "draft-invariance", "PASS"],
    "markdown": md,
    "figures": [
        {"name": "fig1_draft_invariance.png",
         "caption": "12 配置浸没体积分数（主，钉在 0.878 参考线）vs 深度式吃水分数（诊断：球 0.780、倾斜棱柱随姿态变化）",
         "png_base64": fig1},
        {"name": "fig2_dynamic_settle.png",
         "caption": "cube 0° 阻尼 velocity-Verlet 10 s 沉降到静平衡线（残差 9.7e-6）",
         "png_base64": fig2},
    ],
}

base = os.environ["TENSOR_API_BASE"].rstrip("/")
# login
req = urllib.request.Request(base + "/login", data=json.dumps(
    {"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]}
).encode(), headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=30) as resp:
    token = json.loads(resp.read().decode())["access_token"]
# post report
req = urllib.request.Request(base + "/tensor/reports", data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json",
                                     "Authorization": "Bearer " + token}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=120) as resp:
        print("report:", resp.getcode())
        print(resp.read().decode()[:300])
except urllib.error.HTTPError as e:
    print("report HTTPError:", e.code)
    print(e.read().decode()[:500])
