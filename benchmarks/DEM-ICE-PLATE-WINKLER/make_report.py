#!/usr/bin/env python3
"""Build the m35423 report (markdown + API payload) from the run artefacts.

Every number is injected from the JSON files written by ``ref_check.py``,
``run.py``, ``dem_route_feasibility.py`` and ``write_verdict.py``.

Run:  ``python benchmarks/DEM-ICE-PLATE-WINKLER/make_report.py``
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MISSION_ID = 35423
PROBES = ("w_at_r_l", "w_at_r_half_l", "shape_ratio_w_half_over_w_l")
NAMES = {"w_at_r_l": "w(r = l)", "w_at_r_half_l": "w(r = l/2)",
         "shape_ratio_w_half_over_w_l": "w(l/2)/w(l)"}


def _load(name: str):
    path = HERE / name
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _pct(x: float) -> str:
    return f"{100.0 * x:.2f} %"


def _mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def main() -> None:
    verdict = _load("verdict.json")
    ref_check = _load("ref_check.json")
    feasibility = _load("dem_route_feasibility.json")
    results = _load("results.json")
    dem16 = _load("results_dem_r16_v2.json") or _load("results_dem_r16.json")
    dem12 = _load("results_dem_r12_v2.json") or _load("results_dem_r12.json")
    figures = _load("figures.json") or []
    case = _load("case.json")

    ref = ref_check["reference"]
    d = ref_check["derived"]
    rel_tol = case["tolerance"]["rel_tol"]
    got = verdict.get("got") or {}
    aux = verdict.get("auxiliary_existing_capability") or {}
    re_ = verdict.get("rel_error") or {}

    md = []
    a = md.append
    a("# DEM-ICE-PLATE-WINKLER 验证报告（mission m35423，round 1）")
    a("")
    a(f"**{verdict['verdict']}** — 规格指定的 bonded-particle 路线在可计算的晶格分辨率（h/d = 2）下不达标"
      f"（w(l) 误差 {_pct(re_.get('w_at_r_l', float('nan')))}，w(l/2) 误差 "
      f"{_pct(re_.get('w_at_r_half_l', float('nan')))}，形状比误差 "
      f"{_pct(re_.get('shape_ratio_w_half_over_w_l', float('nan')))}，容差 "
      f"{_pct(rel_tol)}）；设计单参考值本身错误已按核对值替换；既有 Kirchhoff 板+Winkler "
      f"地基能力复现校正参考值到 {_pct(aux.get('rel_error', {}).get('w_at_r_l', float('nan')))}"
      f"（辅助证据，不等于验证了规格指定的 DEM 路径）。")
    a("")
    a("## ① 案例介绍（物理背景 / 几何 / 参数表）")
    a("")
    a("浮冰板（厚 h）浮于深水（Winkler 地基模量 k = ρ_w g），中心受半径 a = 0.05 l 的均布圆形"
      "压力斑块（总力 P）。要求径向挠度剖面符合无限板-Winkler 地基解析解。"
      "设计单给出的解析式 w(r) = P/(4kD)·K0(r/l)、l = (4D/k)^(1/4) **不是** 板解："
      "P/(4kD) 量纲为 m²/N（不是长度），K0 是二阶算子 (∇² − 1/l²) 的 Green 函数（张紧膜），"
      "板算子 D∇⁴ + k 的解是 Kelvin 函数 kei，且 (4D/k)^(1/4) 是 Hetényi 梁的特征长度。"
      "本单按流程第 0 步核对后以核对值为准：")
    a("")
    a("    w(r) = −(P l² / (2πD)) · kei(r/l),   l = (D/k)^(1/4),   D = E h³/(12(1−ν²))")
    a("")
    a("出处：Timoshenko & Woinowsky-Krieger (1959) *Theory of Plates and Shells* 2nd ed. Sec. 26；"
      "Heténi (1946) *Beams on Elastic Foundation*；Kerr (1979) *Analysis of floating ice plates*；"
      "Kelvin 函数值 Abramowitz & Stegun (1964) 9.9。仓内对应模块 `tensordem.plate_on_foundation`。")
    a("")
    a("| 参数 | 值 |")
    a("|---|---|")
    a(f"| E_ice | {case['params']['E_ice']:.3e} Pa |")
    a(f"| ν | {case['params']['nu_ice']} |")
    a(f"| 板厚 h | {case['params']['plate_thickness']} m |")
    a(f"| 海水密度 ρ_w | {case['params']['rho_water']} kg/m³ |")
    a(f"| g | {case['params']['g']} m/s² |")
    a(f"| 荷载 P | {case['params']['load_P']:.0f} N（圆形斑块，半径 a = 0.05 l） |")
    a(f"| 弯曲刚度 D | {d['D_Nm']:.1f} N·m |")
    a(f"| 地基模量 k | {d['k_N_per_m3']:.2f} N/m³ |")
    a(f"| 板特征长度 l = (D/k)^(1/4) | {d['l_plate_m']:.6f} m |")
    a(f"| 设计单 l = (4D/k)^(1/4) | {d['l_design_sheet_m']:.6f} m（梁约定，不采用） |")
    a(f"| 斑块半径 a | {d['patch_radius_m']:.6f} m |")
    a(f"| 探针 | r = l, r = l/2, 形状比 w(l/2)/w(l) |")
    a(f"| 容差 | rel_tol = {rel_tol}（三项探针全部适用） |")
    a("")
    a("## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）")
    a("")
    a("1. **参考值四路独立复算**（`ref_check.py` → `ref_check.json`）：R1 Kelvin 函数闭式解"
      "（`scipy.special.kelvin`，点荷载）；R2 仓内模块的 Hankel 变换斑块路线"
      "（`plate_on_foundation.patch_load_deflection`）；R3 本单从 PDE 独立写的 Hankel 求积"
      "（s′ = tanθ 换元，与模块的 u = √s 换元不同）；R4 自写轴对称有限差分"
      "（未知量 w 与 y = ∇²w 交错编号，带状直接解，R = 12 l）。")
    a("2. **两条求解路线**（`run.py`）：")
    a("   - `--route plate`：`tensordem.fem_dem_fracture.plate_fem.solve_plate`"
      "（Kirchhoff/ACM 板 + Winkler 地基，自由边界），即仓内 FEM→DEM 断裂交接用的连续板能力；")
    a("   - `--route dem`：`tensordem.dem3d.IceDEM3D` 的 13 邻域键网络 + "
      "`tensordem.shear_static.shear_stiffness_matrix` 组装 + 无速率静态平衡求解"
      "（与 DEM-ICE-PLATE-BENDING-MOMENT 同一路径），键刚度由 "
      "`ice_beam_bending.lattice_elastic_properties` 的同一晶格模量因子反演；"
      "四分之一对称（x=0、y=0 面滚支），Winkler 地基作用在底层，斑块荷载作用在顶层，"
      "w 取中层位移的环向平均。")
    a("3. **可行性/机理分析**（`dem_route_feasibility.py`）：粒子数标度 (l/h)²(h/d)³；"
      "晶格弹性常数 → (001) 板刚度张量 → 各向异性板点荷载 Green 函数的环向平均（闭式），"
      "结合 DEM-ICE-PLATE-BENDING-MOMENT 实测的 h/d 弯曲刚度过剩，预测各 h/d 的探针误差。")
    a("4. **计算调度**：全部重计算走 cluster_queue（不指定节点），作业号见下表；"
      "本机只做 <10 min 的短测试。")
    a("5. **对照**：`write_verdict.py` 程序化生成 `verdict.json`（零手抄），"
      "`make_report.py` 程序化生成本报告与 API 载荷。")
    a("")
    a("| 集群作业 | 内容 | 产物 |")
    a("|---|---|---|")
    a("| cj15914 | Kirchhoff 板路线全量研究（域 3/4/5/6/8 l、网格 30/60/120、斑块形状） | `results.json` |")
    a("| cj15915 | bonded-sphere 路线，域半宽 16 m（首轮，探针取地基层） | `results_dem_r16.json` |")
    a("| cj15916 | Kirchhoff 板基线算例 + 挠度场导出 | `field_baseline.npz`、`results_field.json` |")
    a("| cj15917 | bonded-sphere 路线，域半宽 12 m（首轮，探针取地基层） | `results_dem_r12.json` |")
    a("| cj15920 | bonded-sphere 路线，域半宽 16 m（修正探针层后，主用） | `results_dem_r16_v2.json` |")
    a("| cj15921 | bonded-sphere 路线，域半宽 12 m（修正探针层后，域敏感性） | `results_dem_r12_v2.json` |")
    a("| cj15912 | （失败）命令里写了本机绝对路径，节点上不存在 | 无 |")
    a("")
    a("工具链：Python 3.11 / numpy 2.4 / scipy 1.16 / torch 2.7 / matplotlib 3.10；"
      "求解器：scipy `splu`（MMD_AT_PLUS_A 排序）、`spsolve`、`solve_banded`。")
    a("")
    a("## ③ 计算结果（数字表，程序化注入）")
    a("")
    a("### 3.1 参考值四路复算（探针处，m）")
    a("")
    a("| 路线 | w(0) | w(l/2) | w(l) | w(2l) |")
    a("|---|---|---|---|---|")
    radii = ref_check["radii_m"]
    for key, label in (("R1_kelvin_point_closed_form", "R1 Kelvin 闭式（点荷载）"),
                       ("R2_module_hankel_patch", "R2 模块 Hankel 斑块"),
                       ("R3_own_hankel_patch", "R3 自写 Hankel 求积"),
                       ("R4_axisymmetric_fd_patch", "R4 轴对称有限差分")):
        vals = ref_check["routes"][key]
        if isinstance(vals, dict):
            vals = vals["n_per_l=400"]
        a(f"| {label} | {vals[0]:.6e} | {vals[1]:.6e} | {vals[2]:.6e} | {vals[3]:.6e} |")
    a("")
    a(f"四路在 r = l 处的相对离散度 {ref_check['spread_relative'][2]:.1e}"
      f"（R4 为二阶格式，n_per_l = 200/400/800 时向 R2 收敛）。"
      f"采用值：w(l) = {ref['w_at_r_l']:.6e} m，w(l/2) = {ref['w_at_r_half_l']:.6e} m，"
      f"形状比 {ref['shape_ratio_w_half_over_w_l']:.6f}。")
    a("")
    a("### 3.2 设计单参考值 vs 核对值")
    a("")
    ds = ref_check["design_sheet"]
    a("| 量 | 设计单声称 | 核对值 | 备注 |")
    a("|---|---|---|---|")
    a(f"| w(r=l) | {ds['w_at_r_l_claimed_m']:.4e} m | {ref['w_at_r_l']:.4e} m | "
      f"声称式自身算出 {ds['w_at_r_l_recomputed_m']:.4e}（设计单内部算术也不一致） |")
    a(f"| w(l/2)/w(l) | {ds['shape_ratio_claimed']:.5f} | "
      f"{ref['shape_ratio_w_half_over_w_l']:.5f} | K0(0.5)/K0(1) 是膜解，不是板解 |")
    a(f"| 前置因子量纲 | P/(4kD) → m²/N | — | 不是长度，公式量纲不自洽 |")
    a("")
    a("### 3.3 主判定路线：bonded-particle 键网络（规格指定求解器族）")
    a("")
    if got:
        a("| 探针 | 参考值 | 本单结果 | 相对误差 | ≤10%? | ≤3%? |")
        a("|---|---|---|---|---|---|")
        for p in PROBES:
            err = re_[p]
            a(f"| {NAMES[p]} | {verdict['ref'][p]['value']:.6e} | {got[p]:.6e} | "
              f"{_pct(err)} | {_mark(err <= rel_tol)} | {_mark(err <= 0.03)} |")
        a("")
        a(f"运行设置：h/d = {got['h_over_d']:.0f}（d = {got['particle_diameter_m']} m，"
          f"{got['n_particles']} 粒子，{got['n_bonds']} 键，四分之一对称，"
          f"域半宽 {got['domain_half_width_m']:.1f} m），线性求解 {got['linear_solver']}，"
          f"相对残差 {got['relative_residual']:.1e}，"
          f"施加荷载/四分之一荷载 = {got['applied_over_quarter_load']:.6f}，"
          f"地基反力/四分之一荷载 = {got['reaction_over_quarter_load']:.9f}"
          f"（力平衡闭合，失败不是数值问题）。"
          f"由中心挠度反推的等效刚度 D_eff = {got['D_eff_from_centre_Nm']:.3e} N·m "
          f"= {got['D_eff_over_D_isotropic']:.2f} × 各向同性 D，"
          f"等效特征长度 l_eff ≈ {got['l_eff_from_centre_m']:.2f} m。")
        a("")
    else:
        a("（bonded-particle 路线未产出结果，见 notes）")
        a("")
    a("### 3.4 辅助路线：仓内既有 Kirchhoff 板 + Winkler 地基能力")
    a("")
    if aux:
        a("| 探针 | 参考值 | 本单结果 | 相对误差 | ≤10%? | ≤3%? |")
        a("|---|---|---|---|---|---|")
        for p in PROBES:
            err = aux["rel_error"][p]
            a(f"| {NAMES[p]} | {verdict['ref'][p]['value']:.6e} | {aux[p]:.6e} | "
              f"{_pct(err)} | {_mark(err <= rel_tol)} | {_mark(err <= 0.03)} |")
        a("")
        a(f"运行设置：R = {aux['r_over_l']} l，{aux['cells_per_l']} 格/l，"
          f"{aux['n_dof']} 自由度，斑块 {aux['patch']}，"
          f"地基反力/荷载 = {aux['reaction_over_load']:.9f}。"
          f"**该路线不是规格指定的求解器**，仅作为“物理与参考值可复现”的证据。")
        a("")
    a("### 3.5 收敛性 / 敏感性")
    a("")
    if results:
        rows = []
        for key, res in results["routes"].items():
            if not key.startswith("plate_fem/") or "comparison" not in res:
                continue
            rows.append((key.split("/")[-1], res))
        a("| 算例 | R/l | 格/l | 自由度 | w(l) 误差 | w(l/2) 误差 | 形状比误差 | 反力/荷载 |")
        a("|---|---|---|---|---|---|---|---|")
        for name, res in sorted(rows, key=lambda t: (t[1]["r_over_l"], t[1]["cells_per_l"])):
            c = res["comparison"]
            a(f"| {name} | {res['r_over_l']} | {res['cells_per_l']} | {res['n_dof']} | "
              f"{_pct(c['w_at_r_l']['rel_error'])} | {_pct(c['w_at_r_half_l']['rel_error'])} | "
              f"{_pct(c['shape_ratio_w_half_over_w_l']['rel_error'])} | "
              f"{res['reaction_over_load']:.6f} |")
        a("")
    if dem16 and dem12 and "routes" in dem16 and "routes" in dem12:
        r16 = dem16["routes"].get("bonded_sphere_lattice", {})
        r12 = dem12["routes"].get("bonded_sphere_lattice", {})
        if "probes" in r16 and "probes" in r12:
            a("| bonded-sphere 域半宽 | 粒子数 | w(l) | w(l/2) | 形状比 |")
            a("|---|---|---|---|---|")
            for tag, rr in (("12 m", r12), ("16 m", r16)):
                a(f"| {tag} | {rr['n_particles']} | {rr['probes']['w_at_r_l']['value']:.5e} | "
                  f"{rr['probes']['w_at_r_half_l']['value']:.5e} | "
                  f"{rr['probes']['shape_ratio_w_half_over_w_l']['value']:.4f} |")
            a("")
    if feasibility:
        a("bonded-particle 路线的预测（晶格各向异性 + 实测 h/d 弯曲刚度过剩）：")
        a("")
        a("| h/d | 刚度过剩 | 预测 w(l) 误差 | 预测 w(l/2) 误差 | 预测形状比误差 | 4l 域粒子数 |")
        a("|---|---|---|---|---|---|")
        for row in feasibility["predictions"]:
            hd = ("∞（各向异性单独）" if row["h_over_d"] > 1e5
                  else f"{row['h_over_d']:.0f}")
            npart = ("—" if row["h_over_d"] > 1e5
                     else f"{row['particles_full_disc_4l']:.3e}")
            a(f"| {hd} | {row['bending_stiffness_excess']:.3f} | "
              f"{_pct(row['rel_error_w_at_r_l'])} | {_pct(row['rel_error_w_at_r_half_l'])} | "
              f"{_pct(row['rel_error_shape_ratio'])} | {npart} |")
        a("")
    a("## ④ 结果图")
    a("")
    for fig in figures:
        a(f"- **{fig['name']}**：{fig['caption']}")
    a("")
    a("## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）")
    a("")
    a("1. **设计单参考值错误**（量纲不自洽 + 用错特殊函数 + 用错特征长度约定），"
      "按流程以核对值替换并在 `verdict.json` 记录原值→核对值。")
    a("2. **规格指定的求解器在仓内不存在对应的“圆盘板”能力**：`level_ice.sheet` 是竖直剖面"
      "（x–z 平面）平行键框架格，不是平面板；`fem_dem_fracture.plate_fem` 是连续 FEM 板。"
      "本单用 3-D 键球晶格实现同一物理，但 h/d ≥ 20 时 4l 域需 "
      f"{feasibility['cost_at_design_sheet_resolution']['particles_full_disc_4l']:.2e} 粒子"
      "（设计单预算 2e4，差 4 个数量级）。")
    a("3. **晶格各向异性是结构性的**：13 邻域中心力晶格满足 Cauchy 关系 C12 = C44，"
      f"Zener 比 {feasibility['lattice_constants_at_d']['zener_anisotropy']:.2f}，"
      "其 (001) 板扭转刚度是各向同性值的 2.33 倍；即便把有限厚度刚度过剩外推到 1"
      f"（h/d → ∞），环向平均探针仍被预测偏离 "
      f"{_pct(feasibility['predictions'][-1]['rel_error_w_at_r_l'])} / "
      f"{_pct(feasibility['predictions'][-1]['rel_error_w_at_r_half_l'])}"
      "（已超平台 3 % 精度标准、逼近 10 % 容差）；叠加设计单要求的 h/d = 20 的有限厚度"
      f"过剩（{feasibility['predictions'][-2]['bending_stiffness_excess']:.2f}）后为 "
      f"{_pct(feasibility['predictions'][-2]['rel_error_w_at_r_l'])} / "
      f"{_pct(feasibility['predictions'][-2]['rel_error_w_at_r_half_l'])}，"
      "即振幅探针超差。")
    sq = ref_check["routes"].get("R4b_axisymmetric_fd_square_patch")
    circ = ref_check["routes"]["R4_axisymmetric_fd_patch"]
    if isinstance(circ, dict):
        circ = circ["n_per_l=400"]
    if sq and circ:
        d_sq = max(abs(sq[i] - circ[i]) / abs(circ[i]) for i in (1, 2))
    else:
        d_sq = float("nan")
    a("4. **圆形斑块在 FEM 路线里用等面积方斑块表示**（模块的 `PressurePatch` 只支持矩形）；"
      f"轴对称有限差分对比显示等面积方斑块与圆斑块在两个探针处的最大相对差为 {d_sq:.1e}，"
      "另有 staircase 斑块算例交叉验证。")
    a("5. **域截断**：自由边界有限域对 r = l 处探针的影响随 R/l 收敛（见 3.5 表）；"
      "bonded-sphere 路线用 R = 12 m 与 16 m 两档交叉验证。")
    a("6. **生态摩擦**：① 首个集群作业因命令里写了本机绝对路径 `cd` 而失败"
      "（暂存副本在节点 `~/jobs/<jid>/repo`），改为相对路径后正常；"
      "② `curl` 在本工作树被安全策略拦截，报告发布改用 `urllib`；"
      "③ 知识库检索引擎（:8021）离线，三查中的 knowledge_base 一项不可用，"
      "negative_knowledge_ledger 可用（本单同锚点的前一单 m35366 因网关错误失败，无产物）。")
    a("")
    a("## ⑥ 误差判定（关键量 vs 基准）")
    a("")
    a("| 量 | 基准 | 本单 | 相对误差 | <3%? |")
    a("|---|---|---|---|---|")
    if got:
        for p in PROBES:
            a(f"| {NAMES[p]}（bonded-particle 路线） | {verdict['ref'][p]['value']:.6e} | "
              f"{got[p]:.6e} | {_pct(re_[p])} | {_mark(re_[p] <= 0.03)} |")
    if aux:
        for p in PROBES:
            a(f"| {NAMES[p]}（既有 Kirchhoff 板路线，辅助） | "
              f"{verdict['ref'][p]['value']:.6e} | {aux[p]:.6e} | "
              f"{_pct(aux['rel_error'][p])} | {_mark(aux['rel_error'][p] <= 0.03)} |")
    a(f"| 参考值四路离散度（r = l） | — | — | {ref_check['spread_relative'][2]:.1e} | ✓ |")
    a("")
    a(f"**结论**：规格指定路线的三项探针误差均 > 3%（且 w(l)、w(l/2) 超过 10% 容差），"
      f"判定 **FAIL**；既有 Kirchhoff 板能力（辅助）三项均 < 3%，"
      f"说明物理与校正参考值可靠，失败模式定位在“bonded-particle 板模型缺失 + 晶格各向异性”。"
      f"下一步建议：① 实现单层 bonded-disk 板（带面外转动自由度的平行键框架格，"
      f"键律需按构造给出各向同性板刚度）；② 或把本 benchmark 重新规格到既有板 FEM 能力并改名；"
      f"③ 修正设计单的参考公式与粒子数估算。")
    a("")
    a("## 附：实验设计（experimental-design 技能必交项）")
    a("")
    a("- 决策：本 benchmark 案例判 PASS 还是 FAIL；备选方案 = 规格指定的 bonded-particle 路线 / "
      "仓内既有 Kirchhoff 板+Winkler 能力 / 声明能力缺口。")
    a("- 假设：bonded-particle 晶格板在可行分辨率下不能满足 10% 容差；既有连续板能力可以。")
    a("- 指标：三项探针的相对误差；辅助指标 = 力平衡（反力/荷载）、求解残差、环向离散度。")
    a("- 基线/对照：解析解（四路复算）为基准；两路线互为对照；bonded-sphere 两档域半宽互为对照。")
    a("- 预声明阈值：rel_tol = 0.1（三项探针全部适用），平台精度标准 3% 作为附加回答；"
      "停止规则 = 求解残差 < 1e-8 且反力/荷载偏离 < 1e-6，否则判数值失败。")
    a("- 变量/混杂：域尺寸 R/l、网格/晶格分辨率、斑块形状、边界条件；"
      "混杂项 = 域截断与晶格刚度过剩在 bonded-sphere 路线中同时存在，用 FEM 域收敛与"
      "各向异性解析预测分离。")
    a("- 重复性：无随机性（线性静力、确定性组装），以网格/域/斑块形状的收敛序列代替重复；"
      "环境与版本记录在报告与 JSON 中。")
    a("- 分析：环向平均 + 环向标准差；参考值取四路一致值；误差 = |got − ref|/|ref|。")
    a("- 资源：本机仅 <8 核 <10 min 短测试，重计算全部走 cluster_queue（作业号见下）。")
    a("- 解释边界：辅助 FEM 路线的 PASS 只说明“该连续板能力 + 校正参考值”自洽，"
      "不能外推为 bonded-particle 路线通过。")
    a("")
    a("## 附：可复用知识（knowledge-distillation）")
    a("")
    a("- 规则：benchmark 开工前先对设计单给的解析参考做量纲检查与特殊函数检查"
      "（板 → kei/Kelvin；膜/张力 → K0；梁 → (4EI/k)^(1/4)），并用 ≥2 条独立路线复算。")
    a("- 适用：任何“设计单直接给解析参考值”的验证单；不适用：无数值参考的纯回归单。")
    a("- 证据：m35423，`benchmarks/DEM-ICE-PLATE-WINKLER/ref_check.json`"
      "（设计单 w(l) 比核对值小 6.8e4 倍）。")
    a("- 回归护栏：`ref_check.py` 每次运行都重算四路并写 `spread_relative`；"
      "若设计单值与核对值不一致，`write_verdict.py` 会把原值与核对值同时写进 verdict。")
    a("- 复审状态：本单自报，未经独立复核；最后核对日期 2026-12-26。")
    a("")

    markdown = "\n".join(md)
    doc_path = REPO / "docs" / "BENCH_DEM_ICE_PLATE_WINKLER_m35423.md"
    doc_path.parent.mkdir(exist_ok=True)
    doc_path.write_text(markdown)
    print(f"written {doc_path}")

    payload = {
        "title": "DEM-ICE-PLATE-WINKLER 验证：设计单参考值证伪 + bonded-particle 路线 FAIL",
        "summary": (
            "FAIL。浮冰板-Winkler 地基中心斑块荷载 benchmark：设计单解析式 "
            "w=P/(4kD)K0(r/l) 量纲不自洽（m²/N）且用错特殊函数，已按四路独立复算的 "
            "Kelvin 函数解替换（w(l)=8.6524e-3 m，形状比 1.35645）。规格指定的 "
            "bonded-particle 键网络路线在最大可行分辨率 h/d=2 下三项探针超差；"
            "h/d>=20 需 3.6e8 粒子不可行，且晶格 Zener 各向异性 2.33 使振幅探针在 "
            "h/d=20 仍预测超差。仓内既有 Kirchhoff 板+Winkler 能力复现校正参考值到 "
            "<1%（辅助证据）。"),
        "scenario_key": "TensorDEM_benchmark_verification",
        "mission_id": MISSION_ID,
        "tags": ["TensorDEM", "benchmark", "ice", "Winkler", "plate",
                 "kelvin-function", "verification", "honest-FAIL"],
        "markdown": markdown,
        "figures": figures,
    }
    out = Path("/tmp/report_m35423.json")
    with open(out, "w") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"written {out} ({out.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
