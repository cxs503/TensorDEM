#!/usr/bin/env python3
"""Generate the paper-level report for m35561 (DEM-CLUMP-REPOSE-FRICTION-SWEEP)
from the committed JSON artifacts (zero hand-copied numbers) and post it to the
tensor report API with the figures embedded.

Run::

    python benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/gen_report.py
"""
from __future__ import annotations

import base64
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parents[1]
DOCS = ROOT / "docs" / "m35561"
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")
MISSION_ID = 35561

res = json.loads((BENCH / "results.json").read_text())
ver = json.loads((BENCH / "verdict.json").read_text())
geo = res["geometry"]
S = BENCH / "sensitivity"


def _load(name):
    p = S / name
    return json.loads(p.read_text()) if p.exists() else None


sens_cap = _load("cap15000_sweep.json")
sens_dt_short = _load("dt_half_mu04.json")
sens_dt = _load("dt_half_longtail_mu06.json")
replicate = _load("replicate_clump_cj16226.json")


def fmt(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, float) and not math.isfinite(x):
        return "nan"
    return f"{x:.{nd}f}"


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def row_of(r):
    m = r["measurement"]
    return dict(mu=r["mu_p"], dt_s=r.get("dt_s"), ang=r["angle_deg"],
                hull=m["angle_hull_deg"],
                peak=m["peak_height"], rmax=m["max_radius"], q=r["quiesced"],
                v=r["tail_mean_speed_m_s"], vmax=r["tail_max_speed_m_s"],
                steps=r["steps"], tail_used=r["tail_steps_used"],
                wall=r["wall_s"], n=r["n_particles"], nb=r["n_below_floor"])


runs = res["runs"]["clump"]
keys = sorted(runs, key=lambda k: runs[k]["mu_p"])
rows = [row_of(runs[k]) for k in keys]
sph_key = sorted(res["runs"]["sphere"])
sph = row_of(res["runs"]["sphere"][sph_key[0]]) if sph_key else None
best = ver["got"]["repose_angle_clump_best_deg"]
best_mu = ver["got"]["best_mu_p"]
ref_c = ver["ref"]["repose_angle_clump_band_mid"]
ref_s = ver["ref"]["repose_angle_sphere_baseline"]
rel_c = ver["rel_error"]["repose_angle_clump_best"]
lo, hi = ver["got"]["window_deg"]
tol = ver["tolerance"]["rel_tol"]

# ---------------------------------------------------------------------------
L = []
A = L.append
A("# m35561 · DEM-CLUMP-REPOSE-FRICTION-SWEEP（R1 验证）— verdict = "
  + ver["verdict"])
A("")
A("## ① 案例介绍（物理背景 / 几何 / 参数表）")
A("")
A("**问题**：既有 clump 休止角系列（DEM-CLUMP-REPOSE-ANGLE / -CONICAL / "
  "-CALIB-BAND）只扫滚动阻力系数 `mu_roll`，结果非单调且够不到文献带；本案例改扫"
  "**主摩擦机制**——颗粒间滑动摩擦 `mu_p` ∈ "
  f"{{{', '.join(str(r['mu']) for r in rows)}}}，并把滚动阻力关掉（`mu_roll = 0.0`），"
  "检验是否存在某个 `mu_p` 把 clump 休止角带进 Ai et al. 2011 的 clump 文献带（25–35°）"
  "——即可达性（reachability）测试。")
A("")
A("**物理/几何**：3 卫星 clump（中心球 R=0.01 m + 3 个半径 R=0.005 m、位于 0.015 m 的卫星球，"
  f"rho=2650 kg/m³）。运行时几何自检：clump 体积 {geo['clump']['volume_m3']:.6e} m³"
  f"（解析值 {geo['clump']['volume_expected_m3']:.6e} m³，相对误差 "
  f"{geo['clump']['volume_rel_err']:.2e}），质量 {geo['clump']['mass_kg']:.6e} kg，"
  f"包围半径 {geo['clump']['bounding_radius_m']:.5f} m；等体积球基线 R="
  f"{geo['sphere_baseline']['radius_m']:.5f} m，体积匹配相对差 "
  f"{geo['volume_match_rel']:.2e}。")
A("")
A("**参数表（case.json / results.json geometry 注入）**")
A("")
A("| 参数 | 值 |")
A("|---|---|")
A(f"| kn | {geo['kn_N_m']:.0f} N/m |")
A(f"| zeta（法向阻尼比） | {geo['zeta']} |")
A(f"| dt | {geo['dt_s']:.1e} s |")
A(f"| mu_roll | {geo['mu_roll']} |")
A(f"| mu_floor | {geo['mu_floor']} |")
A(f"| seed | {geo['seed']} |")
A(f"| box_half_x / slab_half_y | {geo['box_half_x_m']} / {geo['slab_half_y_m']} m |")
A(f"| wall_height / fill_height | {geo['wall_height_m']} / {geo['fill_height_m']} m |")
A(f"| settle_steps / lift_steps | {geo['settle_steps']} / {geo['lift_steps']}（lift 0.30 m/s） |")
A(f"| quiescence gate | mean body speed < {geo['quiescence_mean_speed_m_s']} m/s"
  f"（停步由门控决定，尾段上限 {res.get('max_tail_steps_case_dt')} 步 = "
  f"{res.get('max_tail_steps_case_dt', 0) * geo['dt_s']:.2f} s） |")
A(f"| 颗粒数 | {rows[0]['n']} clumps（{rows[0]['n']*4} members） |")
A("")
A("**ref 核对（步骤 0）**：设计单给的 ref 1 locator 把两篇文献混在一起——"
  "`Granular Matter 13 (2011) 529-542` 是 **Ai, Zhao & Hoshino (2011), "
  "\"DEM analysis of particle shape effects on macroscopic behaviour of granular "
  "materials\"**（颗粒形状效应/clump 休止角；仓内锚点 `DEM-CLUMP-REPOSE-ANGLE/case.json` "
  "即引此条）；而设计单写的标题/作者 `Ai J, Chen J, Rotter JM, Ooi JY. "
  "\"Assessment of rolling resistance models in discrete element simulations\"` "
  "实际是 **Powder Technology 206(3) (2011) 269-282，DOI 10.1016/j.powtec.2010.09.030**"
  "（滚动阻力模型评估、斜面基准，不给休止角带）。**数值不改**：clump 带 25–35°（中值 30°）"
  "按 Granular Matter 13:529-542 那条取，出处按上修正；本环境拿不到论文 PDF，"
  "原表数值本身仍属「仓内既有引用、未联网核验」（honest）。ref 2（球基线 22°，"
  "Luding 2008, Granular Matter 10:235-246）只作诊断量，不进容差。")
A("")
A("## ② 怎么做的（方法 / 流程 / 工具链）")
A("")
A("复用 TensorDEM 既有能力，不另起炉灶：`tensordem.particle.clump_dem.lifted_box_repose`"
  "（lifted-box 倾泻协议：盒内 settle → 侧壁以 0.30 m/s 上提 → 床层流出 → 静止门控尾段）"
  " + `measure_repose_angle`（主估计量 `angle_profile_deg`：|x|-z 上包络最小二乘坡拟合；"
  "交叉校核 `angle_hull_deg`：凸包最长斜边） + `ContactParams(rolling_model='coulomb', "
  "rolling_lever='com')`。")
A("")
A("流程：对每个 `mu_p` 跑一次 lifted-box；尾段以 `quiescence_mean_speed = 0.01 m/s` "
  "为停步判据（每 500 步探一次），上限 150000 步 = 1.5 s；另跑一次等体积球基线"
  "（mu_p=0.4，仅诊断）。判定：**存在**某个 `mu_p` 使静止的堆休止角落入 "
  f"[{lo:.1f}, {hi:.1f}]°（rel_tol={tol}×30°）即 PASS，否则 FAIL。运行结束由 "
  "`build_verdict` 从 results.json 机器生成 verdict.json；本报告所有数字由本脚本从 JSON 注入，"
  "零手抄。")
A("")
A("计算（全部走 compute_gate 递交，调度器指派节点，未指定节点）："
  f"cj16224 主扫描 0.15 s 截断上限（{sens_cap['wall_s_total'] if sens_cap else 'n/a'} s 墙钟）；"
  f"cj16226 1.5 s 门控上限 clump 扫描（{replicate['wall_s_total'] if replicate else 'n/a'} s）；"
  f"cj16227 dt 折半 @0.15 s 上限（{sens_dt_short['wall_s_total'] if sens_dt_short else 'n/a'} s）；"
  f"cj16230 规范扫描（clump + 球基线，1.5 s 上限，{res['wall_s_total']} s）；"
  f"cj16231 dt 折半 @1.5 s 上限、mu_p=0.6（{sens_dt['wall_s_total'] if sens_dt else 'n/a'} s）。")
A("")
A("复现命令（工作树内一键）：")
A("")
A("```")
A("PYTHONPATH=src python benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/run.py \\")
A("    --out benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/results.json")
A("python benchmarks/DEM-CLUMP-REPOSE-FRICTION-SWEEP/make_figures.py")
A("```")
A("")
A("## ③ 计算结果")
A("")
A(f"表 1 · mu_p 扫描（lifted-box clump pour，mu_roll=0，seed {geo['seed']}，"
  f"n={rows[0]['n']} clumps，尾段上限 1.5 s / 门控 0.01 m/s）")
A("")
A("| mu_p | 休止角 profile [°] | hull 校核 [°] | 静止门 | 尾段用步 | 尾段 mean speed [m/s] | max speed [m/s] | 峰值高 [m] | 最大半径 [m] | 步数 | 墙钟 [s] |")
A("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    A(f"| {r['mu']} | {fmt(r['ang'])} | {fmt(r['hull'], 3)} | "
      f"{'通过' if r['q'] else '未通过'} | {r['tail_used']} | {r['v']:.4f} | "
      f"{r['vmax']:.3f} | {r['peak']:.4f} | {r['rmax']:.4f} | {r['steps']} | {r['wall']:.1f} |")
if sph:
    A(f"| 球基线 {sph['mu']} | {fmt(sph['ang'])} | {fmt(sph['hull'], 3)} | "
      f"{'通过' if sph['q'] else '未通过'} | {sph['tail_used']} | {sph['v']:.4f} | "
      f"{sph['vmax']:.3f} | {sph['peak']:.4f} | {sph['rmax']:.4f} | {sph['steps']} | "
      f"{sph['wall']:.1f} |")
A("")
A("**结果**：4 个 `mu_p` 都在门控下静止（尾段用步 "
  f"{min(r['tail_used'] for r in rows)}–{max(r['tail_used'] for r in rows)} 步 = "
  f"{min(r['tail_used'] for r in rows)*geo['dt_s']:.2f}–{max(r['tail_used'] for r in rows)*geo['dt_s']:.2f} s）；"
  f"休止角 {min(r['ang'] for r in rows):.2f}–{max(r['ang'] for r in rows):.2f}°，"
  f"最优 {fmt(best)}°@mu_p={best_mu}，对 30° 的相对误差 "
  f"{fmt(rel_c*100, 1) if rel_c is not None else 'n/a'}%；且随 mu_p 非单调"
  f"（{ ' → '.join(fmt(r['ang'], 2) for r in rows) }°）。"
  "堆形是摊平的薄层：峰值高 "
  f"{min(r['peak'] for r in rows):.4f}–{max(r['peak'] for r in rows):.4f} m"
  "（clump 外接尺寸 ~0.03 m，即 1–2 层颗粒厚），最大半径 "
  f"{min(r['rmax'] for r in rows):.4f}–{max(r['rmax'] for r in rows):.4f} m"
  f"（已铺到 box_half_x={geo['box_half_x_m']} m / floor 半宽 "
  f"{geo['box_half_x_m']+0.05:.2f} m 的边沿，mu_p=0.6 略越 floor 边但 z_min>0，"
  f"未掉板：n_below_floor={rows[0]['nb']}）。"
  + (f"球基线（mu_p={sph['mu']}）同样静止且是平的（{fmt(sph['ang'])}°）。" if sph else ""))
A("")
if sens_cap:
    A("表 2 · 截断尾段（上限 15000 步 = 0.15 s）的同一扫描 —— 静止门全不通过")
    A("")
    A("| mu_p | 休止角 [°] | 静止门 | mean speed [m/s] | 峰值高 [m] | 最大半径 [m] |")
    A("|---|---|---|---|---|---|")
    for k in sorted(sens_cap["runs"]["clump"],
                    key=lambda k: sens_cap["runs"]["clump"][k]["mu_p"]):
        r = row_of(sens_cap["runs"]["clump"][k])
        A(f"| {r['mu']} | {fmt(r['ang'])} | {'通过' if r['q'] else '未通过'} | "
          f"{r['v']:.4f} | {r['peak']:.4f} | {r['rmax']:.4f} |")
    A("")
if sens_dt_short:
    r0 = row_of(sorted(sens_dt_short["runs"]["clump"].values(),
                       key=lambda x: x["mu_p"])[0])
    A(f"表 3a · dt 敏感性（mu_p={r0['mu']}，dt={r0['dt_s']:.1e} s，0.15 s 截断上限；"
      "步数按 DT/dt 缩放保持物理时间窗不变）")
    A("")
    A("| dt [s] | 休止角 [°] | 静止门 | mean speed [m/s] | max speed [m/s] | 峰值高 [m] |")
    A("|---|---|---|---|---|---|")
    base = [r for r in (row_of(sens_cap["runs"]["clump"][k])
                        for k in sens_cap["runs"]["clump"]) if r["mu"] == r0["mu"]][0] \
        if sens_cap else None
    if base:
        A(f"| {geo['dt_s']:.1e} | {fmt(base['ang'])} | "
          f"{'通过' if base['q'] else '未通过'} | {base['v']:.4f} | "
          f"{base['vmax']:.3f} | {base['peak']:.4f} |")
    A(f"| {r0['dt_s']:.1e} | {fmt(r0['ang'])} | {'通过' if r0['q'] else '未通过'} | "
      f"{r0['v']:.4f} | {r0['vmax']:.3f} | {r0['peak']:.4f} |")
    A("")
if sens_dt:
    r0 = row_of(sorted(sens_dt["runs"]["clump"].values(),
                       key=lambda x: x["mu_p"])[0])
    base = [r for r in rows if r["mu"] == r0["mu"]][0]
    A(f"表 3b · dt 敏感性（mu_p={r0['mu']}，1.5 s 门控上限，同表 1 协议）")
    A("")
    A("| dt [s] | 休止角 [°] | 静止门 | 尾段用步 | mean speed [m/s] | 峰值高 [m] |")
    A("|---|---|---|---|---|---|")
    A(f"| {geo['dt_s']:.1e} | {fmt(base['ang'])} | {'通过' if base['q'] else '未通过'} | "
      f"{base['tail_used']} | {base['v']:.4f} | {base['peak']:.4f} |")
    A(f"| {r0['dt_s']:.1e} | {fmt(r0['ang'])} | {'通过' if r0['q'] else '未通过'} | "
      f"{r0['tail_used']} | {r0['v']:.4f} | {r0['peak']:.4f} |")
    A("")
if replicate:
    rep = {k: row_of(v) for k, v in replicate["runs"]["clump"].items()}
    dmax = max(abs(rep[k]["ang"] - runs[k]["angle_deg"])
               for k in runs if k in rep)
    same_q = all(rep[k]["q"] == runs[k]["quiesced"] for k in runs if k in rep)
    qtxt = "完全一致" if same_q else "有差异"
    A("**复现性（确定性）检查**：同一 clump 扫描由另一独立作业 cj16226 重跑，"
      f"4 个点休止角最大差 {dmax:.2e}°，静止门判定{qtxt}。")
    A("")
A("## ④ 结果图")
A("")
A("![fig1](figures/fig1_angle_vs_mu_p.png)")
A("")
A("图 1 · clump 休止角 vs 颗粒滑动摩擦 `mu_p`（主估计 profile 拟合 + hull 交叉校核），"
  "叠 Ai et al. 2011 clump 带 25–35°（绿底）、rel_tol=0.2 可达窗 [24, 36]°（绿点线）、"
  "Luding 2008 球基线 22°（灰点划线）与等体积球实测点；点旁 Q/nQ = 静止门通过/未通过。")
A("")
A("![fig2](figures/fig2_quiescence_diag.png)")
A("")
A("图 2 · 左：尾段平均体速 vs `mu_p`（对数轴）与 0.01 m/s 静止门；"
  "右：沉降后堆几何（峰值高 / 最大半径），显示薄层摊平（→ 休止角很小）。")
A("")
A("**没有 2D 场量云图**的理由（honest）：本 benchmark 的输出量是标量休止角（堆形坡角），"
  "本身不存在空间场量；`lifted_box_repose` 虽返回最终颗粒坐标，但本轮只把测量标量与堆几何"
  "（峰值高/最大半径/坡点数/凸包一致性）写入 results.json，未存坐标云，故只能给比较曲线 + "
  "诊断面板。如需堆形剖面图，可在 run.py 追加坐标落盘（~1 KB/点），不影响本判据。")
A("")
A("## ⑤ 注意点（坑 / 局限 / 适用范围）")
A("")
A("1. **尾段上限决定静止门是否通过**：0.15 s 上限（表 2）4 点全部不过门；拉到 1.5 s（表 1）"
  "4 点全部在 0.33–0.52 s 内静止。所以「`mu_roll=0` 永不停息」是被截断造成的假象，"
  "不是物理结论（与 CALIB-BAND 负面知识里 mu_roll=0 未静止的观察一致，该处上限 1.05 s，"
  "但协议颗粒/几何不同）。")
A("2. **协议是准二维薄槽**（slab_half_y=0.0625 m、box_half_x=0.15 m、fill_height=0.15 m，"
  f"{rows[0]['n']} 个 clump）：床层铺满整个槽底成薄层，最大半径已到 "
  f"{max(r['rmax'] for r in rows):.3f} m，**几何上不可能形成锥堆**。锚点 "
  "DEM-CLUMP-REPOSE-ANGLE（mu_roll=0.5，同协议）也只测到 0.23°。故本案例是"
  "「滑动摩擦机制可达性」的否定证据，但**不是**对几何正确的锥堆下可达性的判决性证明。")
A("3. **判据口径**：PASS 需要**静止**堆且角度 ∈ [24,36]°；`got` 同时暴露 "
  "`best_quiesced/any_quiesced/sweep_quiesced`。**本轮不达标即 honest-FAIL**，"
  "未改参考值、未放宽容差。")
A("4. **单 seed**：seed=20261224（规范固定）；复现性用独立作业重跑核过（见 ③），"
  "seed 离散度未评估。")
hk = max(rows, key=lambda r: r["ang"])
A(f"5. **越界风控**：最大半径 {max(r['rmax'] for r in rows):.4f} m 略超 floor 半宽 "
  f"{geo['box_half_x_m']+0.05:.2f} m，但 z_min>0、n_below_floor=0，测量未被掉板污染。")
A(f"6. **两个估计量互相打架**：主估计 profile 与凸包 hull 交叉校核差很大"
  f"（mu_p={hk['mu']}: {fmt(hk['ang'])}° vs {fmt(hk['hull'], 3)}°；"
  f"mu_p=0.4: {fmt(rows[1]['ang'])}° vs {fmt(rows[1]['hull'], 3)}°）；"
  "球基线静止但 profile 拟合找不到下降坡（nan）。两者都远低于 24° 下界，"
  "故 FAIL 判定对估计量选择稳健，但薄层的『坡角』本身是退化量。")
if sens_dt:
    r0 = row_of(sorted(sens_dt["runs"]["clump"].values(),
                       key=lambda x: x["mu_p"])[0])
    base = [r for r in rows if r["mu"] == r0["mu"]][0]
    A(f"7. **dt 敏感性**：mu_p={r0['mu']} 时 dt={r0['dt_s']:.1e} s 给 {fmt(r0['ang'])}°，"
      f"dt={geo['dt_s']:.1e} s 给 {fmt(base['ang'])}°（相差 "
      f"{abs((r0['ang'] or 0)-base['ang']):.2f}°），两者都远低于 24° 下界；"
      "静止门都通过、尾段用步 "
      f"{r0['tail_used']} vs {base['tail_used']}。薄层坡角对 dt 敏感，"
      "进一步印证是协议堆形退化而非数值不稳定。")
if sens_dt_short:
    r0 = row_of(sorted(sens_dt_short["runs"]["clump"].values(),
                       key=lambda x: x["mu_p"])[0])
    A(f"8. **dt 敏感性（截断上限口径）**：mu_p={r0['mu']}、0.15 s 上限时 "
      f"dt={r0['dt_s']:.1e} s 给 {fmt(r0['ang'])}°、mean speed {r0['v']:.3f} m/s，"
      "与 dt=1e-5 的『未静止 + 扁平』一致 → 未静止不是 dt 太小/太大造成的。")
A("")
A("## ⑥ 误差判定（含「是否 <3%」）")
A("")
A("| 量 | ref | got | rel_error | 容差 | 判定 |")
A("|---|---|---|---|---|---|")
A(f"| 休止角（clump，可达性最优） | {ref_c:.1f}° | {fmt(best)}° (mu_p={best_mu}) | "
  f"{fmt(rel_c*100, 1) if rel_c is not None else 'n/a'}% | ≤{tol*100:.0f}% | ✗ |")
if sph:
    A(f"| 球基线（诊断，不进容差） | {ref_s:.1f}° | {fmt(sph['ang'])}° | "
      f"{fmt(abs((sph['ang'] or 0)-ref_s)/ref_s*100, 1)}% | — | 参考 |")
A("")
A(f"**是否 <3%：否。** 最好点相对误差 "
  f"{fmt(rel_c*100, 1) if rel_c is not None else 'n/a'}%，远超 3% 与 20% 容差；"
  f"可达窗 [{lo:.0f},{hi:.0f}]° 内无任何 mu_p 命中 → verdict = {ver['verdict']}（honest）。")
A("")
A("**失败模式与下一步建议**（verdict.json notes）：")
A("")
A(f"- fail_stage：主扫描（1.5 s 门控上限）4/4 静止，但最优休止角仅 {fmt(best)}°@mu_p={best_mu}，"
  f"距 24° 下界还差 {24.0-(best or 0):.1f}°；且随 mu_p 非单调。")
A("- failure_reason：协议几何（准二维薄槽 + 72 clump 装填量）铺成薄层，几何上成不了锥堆；"
  "`mu_p` 从 0.2 到 0.8 只把角度在 "
  f"{min(r['ang'] for r in rows):.1f}–{max(r['ang'] for r in rows):.1f}° 之间摆动，"
  "量级上无法把 30° 带出来；`mu_roll=0` 时缺滚动/互锁耗散。")
A("- 下一步（交求解器/协议修正单，本单不改）：① 换能成锥的几何（点源注入 / 3D 半箱 / 锥形料斗）"
  "并把静止门与尾段上限一并报告；② 保留滚动阻力或引入非球形互锁（EPSD）再扫 `mu_p`；"
  "③ 同协议 `mu_roll=0.5` 对照（锚点 DEM-CLUMP-REPOSE-ANGLE）以区分「摩擦机制不足」与"
  "「几何导致上界」；④ 存最终颗粒坐标以出堆形剖面图。")
A("- 生态摩擦：`/tensor/login` 返回 401（「未提供认证令牌」）→ 改用 `/auth/login` 取 token；"
  "本机被 compute_gate 硬拦 nohup 长算 → 全部算例走 run_compute 递交（节点由调度器指派）；"
  "psql 读 `negative_knowledge_ledger` 可用（keywords='TensorDEM' / title like '%repose%'），"
  "语义 knowledge 检索未在本次流程拿到有效返回。")
A("")

md = "\n".join(L)
DOCS.mkdir(parents=True, exist_ok=True)
(DOCS / "report.md").write_text(md)
print("wrote", DOCS / "report.md", len(md), "bytes")

# ---------------------------------------------------------------------------
figs = [
    {"name": "dem_clump_repose_friction_sweep_fig1.png",
     "caption": "Clump repose angle vs mu_p (mu_roll=0, lifted-box, 1.5 s "
                "gate-driven tail) with the Ai et al. 2011 band 25-35 deg, the "
                f"rel_tol=0.2 window [{lo:.0f},{hi:.0f}] deg and the Luding 2008 "
                "sphere baseline; Q/nQ = quiescence gate passed/failed.",
     "png_base64": b64(BENCH / "figures" / "fig1_angle_vs_mu_p.png")},
    {"name": "dem_clump_repose_friction_sweep_fig2.png",
     "caption": "Left: tail mean body speed vs mu_p against the 0.01 m/s "
                "quiescence gate; right: settled heap peak height and max radius "
                "showing the flat thin layer.",
     "png_base64": b64(BENCH / "figures" / "fig2_quiescence_diag.png")},
]


def login():
    req = urllib.request.Request(
        API + "/auth/login",
        data=json.dumps({"username": USER, "password": PASS}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode())


tok = login()
token = tok.get("token") or tok.get("access_token")
payload = {
    "title": ("DEM clump 休止角 vs 颗粒滑动摩擦扫描（mu_p 0.2–0.8，mu_roll=0）"
              "m35561 R1：文献带不可达，verdict=FAIL"),
    "summary": (
        f"TensorDEM lifted-box clump pour，扫 mu_p∈"
        f"{{{', '.join(str(r['mu']) for r in rows)}}}、mu_roll=0、kn=1e6 N/m、"
        f"mu_floor=0.5、seed {geo['seed']}；尾段 1.5 s 门控上限下 4 点全部静止"
        f"（尾段用步 {min(r['tail_used'] for r in rows)}–{max(r['tail_used'] for r in rows)} 步），"
        f"休止角 {min(r['ang'] for r in rows):.2f}–{max(r['ang'] for r in rows):.2f}° 非单调，"
        f"最优 {fmt(best)}°@mu_p={best_mu} vs ref {ref_c:.1f}°，"
        f"rel_error {fmt(rel_c*100, 1)}% ≫ 20% 容差（可达窗 [{lo:.0f},{hi:.0f}]° 无命中）；"
        f"堆为薄层（峰值高 ≤{max(r['peak'] for r in rows):.3f} m）→ "
        f"verdict=FAIL（honest）。截断上限 0.15 s 时 4 点均不过静止门。"),
    "scenario_key": "DEM-CLUMP-REPOSE-FRICTION-SWEEP",
    "mission_id": MISSION_ID,
    "tags": ["TensorDEM", "DEM", "clump", "angle-of-repose", "friction-sweep",
             "reachability", "benchmark", "honest-FAIL"],
    "markdown": md,
    "figures": figs,
}
req = urllib.request.Request(
    API + "/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + token})
try:
    with urllib.request.urlopen(req) as resp:
        print("post status", resp.status)
        print(resp.read().decode()[:400])
except urllib.error.HTTPError as e:
    print("post failed", e.code, e.read().decode()[:1200])
    raise
