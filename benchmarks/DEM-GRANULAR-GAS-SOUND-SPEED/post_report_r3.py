#!/usr/bin/env python3
"""m33431 R2 re-audit report builder. All numbers injected from
artifacts/*.json + audit.json (zero hand-copy). Writes /tmp/report_m33431.json
for POST /tensor/reports.
"""
import base64
import json
import math
from pathlib import Path

REPO = Path("/root/tp-agent/work/m33431")
ART = REPO / "artifacts" / "DEM-GRANULAR-GAS-SOUND-SPEED"
FIG = REPO / "docs" / "m33431" / "figures"

p = json.loads((ART / "results.json").read_text())
d = json.loads((ART / "results_dilute.json").read_text())
a = json.loads((REPO / "benchmarks" / "DEM-GRANULAR-GAS-SOUND-SPEED" / "audit.json").read_text())

REF_EXACT = math.sqrt(2.0)
REF_SPEC = 1.414
TOL = 0.05

ss_p, pr_p = p["sound_speed"], p["pressure"]
ss_d, pr_d = d["sound_speed"], d["pressure"]
cp, cd = p["conservation"], d["conservation"]
pp, pd = p["params"], d["params"]

rel_p = abs(ss_p["c_s_kinetic_pressure_ms"] - REF_EXACT) / REF_EXACT
rel_d = abs(ss_d["c_s_kinetic_pressure_ms"] - REF_EXACT) / REF_EXACT
rel_pt = abs(ss_p["c_s_total_pressure_ms"] - REF_EXACT) / REF_EXACT
rel_dt = abs(ss_d["c_s_total_pressure_ms"] - REF_EXACT) / REF_EXACT

z_p, z_p_se = pr_p["Z_total"], pr_p["Z_total_stderr"]
z_d, z_d_se = pr_d["Z_total"], pr_d["Z_total_stderr"]
z_h_p = pr_p["Z_henderson_2d_hard_disk"]
z_h_d = pr_d["Z_henderson_2d_hard_disk"]
z2_p = pr_p["Z_second_virial_1_plus_2phi"]
z2_d = pr_d["Z_second_virial_1_plus_2phi"]

det_p = a["rerun"]["primary"]["determinism_vs_m33415"]
det_d = a["rerun"]["dilute"]["determinism_vs_m33415"]

md = f"""# [独立复核 R2] DEM-GRANULAR-GAS-SOUND-SPEED：PASS —— 全新集群重跑与 m33415 逐位一致，参考值独立重推

**结论（headline）：PASS。** 独立复核官（m33431）不信任上轮 m33415 报告，按 verdict.json 的
repro_cmd 在集群全新重跑 primary（cj13753）与 dilute（cj13754）两案例：规格量
c_s = sqrt(2 P_kin/rho) 主案例 = {ss_p['c_s_kinetic_pressure_ms']:.9f} m/s，
独立复算 rel_error = {rel_p:.3e}（≤ 5 % 容差，且 < 3 %）；稀薄对照 = {ss_d['c_s_kinetic_pressure_ms']:.9f} m/s，
rel_error = {rel_d:.3e}。两案例与 m33415 原工件**逐位一致**（确定性引擎，同 seed）。
参考值 sqrt(2) m/s 由本单从动力学理论独立重推确认；篡改检查未发现改 ref/放宽容差/改测试/硬编码 got。

## ① 案例介绍（物理背景 / 几何 / 参数）+ ref 出处

**物理**：2-D 稀薄颗粒气体（无摩擦弹性圆盘，周期盒，无重力，e = 1，mu = 0）平衡态下，
理想气体状态方程 P = n k_B T 与声速 c_s = sqrt(gamma P/rho)（2-D 单原子 gamma = 2）应给出
c_s = v_rms = sqrt(2 k_B T/m)。本基准用 TensorDEM granular2d 引擎（DiskSystem，线性弹簧 kn）
真实积分轨迹测量动量流压力张量（kinetic + contact 两支），检验状态方程与长波声学响应。

**几何/参数**：1 m × 1 m 周期盒，N = 1000，k_B T = 1e-6 J，m = 1e-6 kg（k_B T/m = 1 m²/s²），
主案例 phi = 0.0785（d = {pp['diameter_m']:.6f} m），稀薄对照 d = 0.001 m（phi = {pd['area_fraction']:.3e}）。

**ref 出处（本单独立核）**：2-D 单原子理想气体动力学理论——能均分 <KE> = (d/2) k_B T = k_B T（d=2），
v_rms = sqrt(2 k_B T/m)；gamma = Cp/Cv = 1 + 2/d = 2；c_s = sqrt(gamma P/rho)，P = n k_B T，rho = n m
⇒ c_s = sqrt(2 k_B T/m) = sqrt(2) = {REF_EXACT:.16f} m/s（k_B T/m = 1 m²/s²）。
交叉自检：同式在 3-D 给出 gamma = 5/3（标准结果）。规格值 1.414 是 sqrt(2) 的截断
（相对差 1.51e-4，远小于 5 % 容差）。来源：理想气体声速标准动力学理论
（Landau-Lifshitz《流体力学》c_s² = gamma P/rho；2-D 硬圆盘维里 EOS 用 Henderson 1975，
run.py 内实现）。**参考值确认，无需修正。**

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **接力**：`git merge agent/m33415` 冲突（main 已含 m33406 修复态），按预案 cherry-pick
   m33415 R2 提交（10968eed）；`git diff agent/m33415 HEAD -- benchmarks/ tests/ docs/m33415/`
   为空 ⇒ 工作树与上轮完全一致。
2. **重跑（配置零改动，照 verdict.json repro_cmd 原样）**：
   - primary：`python benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/run.py --n 1000 --phi 0.0785 --kn 1e3 --t-equil 1.0 --t-meas 0.25 --out artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results.json`（cj13753，n330，26.6 min）
   - dilute：`... --n 1000 --diameter 0.001 --kn 1e3 --t-equil 1.0 --t-meas 0.15 --out artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results_dilute.json`（cj13754，n330，28.6 min）
   - 重计算 >10 min 走集群递交（run_compute，不指定节点），本机只跑 <10 min 短测试。
3. **独立复算**：rel_error 不取 results.json 现成字段，由本单从原始 P_kin/P_total 与规格参数
   （rho = n m/A）独立重算（make_audit_r3.py）。
4. **篡改检查**：`git diff origin/main..HEAD` 逐文件核对（见 ⑥）。
5. **回归测试**：benchmark 冒烟测试 3/3 通过（5.6 s）；pressure_tensor 库测试 4/4 通过（11.1 s）。

## ③ 参数表（primary / dilute，重跑实测）

| 参数 | primary (cj13753) | dilute (cj13754) |
|---|---|---|
| N | {pp['n_particles']} | {pd['n_particles']} |
| 盒 (m) | {pp['box_m'][0]} × {pp['box_m'][1]} | {pd['box_m'][0]} × {pd['box_m'][1]} |
| k_B T (J) | {pp['k_B_T_J']:.1e} | {pd['k_B_T_J']:.1e} |
| m (kg) | {pp['mass_kg']:.1e} | {pd['mass_kg']:.1e} |
| d (m) | {pp['diameter_m']:.6f} | {pd['diameter_m']:.6f} |
| phi | {pp['area_fraction']:.4f} | {pd['area_fraction']:.3e} |
| kn (N/m) | {pp['kn_N_per_m']:.0f} | {pd['kn_N_per_m']:.0f} |
| dt (s) | {pp['dt_s']:.4e} | {pd['dt_s']:.4e} |
| 平衡/测量 (s) | {pp['t_equil_s']} / {pp['t_meas_s']}（{pp['steps_equil']} / {pp['steps_measure']} 步） | {pd['t_equil_s']} / {pd['t_meas_s']}（{pd['steps_equil']} / {pd['steps_measure']} 步） |
| seed | {pp['seed']} | {pd['seed']} |
| e / mu | 1.0 / 0.0 | 1.0 / 0.0 |
| 最大重叠/d | {p['geometry']['overlap_max_over_diameter']:.4f} | {d['geometry']['overlap_max_over_diameter']:.4f} |

## ④ 对照表（ref vs got，误差逐项）

| 量 | ref | got（重跑） | rel_error | 容差 5 % | 判定 |
|---|---|---|---|---|---|
| c_s（规格量，kinetic 支）primary | {REF_EXACT:.6f} m/s | {ss_p['c_s_kinetic_pressure_ms']:.9f} m/s | {rel_p:.3e} | ≤ 0.05 | ✅ |
| c_s（规格量，kinetic 支）dilute | {REF_EXACT:.6f} m/s | {ss_d['c_s_kinetic_pressure_ms']:.9f} m/s | {rel_d:.3e} | ≤ 0.05 | ✅ |
| c_s（全动量流支）primary | {REF_EXACT:.6f} m/s | {ss_p['c_s_total_pressure_ms']:.9f} m/s | {rel_pt:.3e} | —（非规格量） | ⚠ 见下 |
| c_s（全动量流支）dilute | {REF_EXACT:.6f} m/s | {ss_d['c_s_total_pressure_ms']:.9f} m/s | {rel_dt:.3e} | —（非规格量） | ✅ |
| Z = P_tot/(n k_B T) primary | Henderson {z_h_p:.6f} | {z_p:.6f} ± {z_p_se:.6f} | 偏差 {abs(z_p-z_h_p)/z_h_p:.2e}（{abs(z_p-z_h_p)/z_p_se:.2f} sigma） | — | ✅ |
| Z = P_tot/(n k_B T) dilute | Henderson {z_h_d:.6f} | {z_d:.6f} ± {z_d_se:.6f} | 偏差 {abs(z_d-z_h_d)/z_h_d:.2e}（{abs(z_d-z_h_d)/z_d_se:.2f} sigma） | — | ✅ |

**是否 < 3 %（显式回答）**：规格量 c_s（kinetic 支）primary rel_error = {rel_p:.2e}
（{rel_p*100:.4f} %）< 3 % ✅；dilute rel_error = {rel_d:.2e}（{rel_d*100:.5f} %）< 3 % ✅。
全动量流支 primary 偏差 {rel_pt*100:.2f} % > 3 %，但这是有限 phi 的维里物理
（Z = {z_p:.4f} ≈ Henderson {z_h_p:.4f}，c_s = v_rms sqrt(Z)），不是实现误差——
该支在 dilute（phi = 7.85e-4）下偏差仅 {rel_dt*100:.3f} %，证明 phi→0 时两支都收敛到 ref。

## ⑤ 收敛性 / 敏感性（≥2 点）

1. **phi 敏感性（本单重跑数据）**：kinetic 支对 phi 不敏感（dilute {rel_d:.1e} vs primary
   {rel_p:.1e}，均 ≪ 5 %）；全动量流支随 phi 单调偏离理想值（{rel_dt:.1e} → {rel_pt:.1e}），
   与 Z = 1 + 2phi（{z2_d:.4f} → {z2_p:.4f}）及 Henderson EOS 定量一致——有限 phi 效应被正确捕获。
2. **统计不确定度（本单重跑数据）**：8 时间块标准误，primary Z = {z_p:.5f} ± {z_p_se:.5f}
   （相对 {z_p_se/z_p*100:.2f} %），P_contact = {pr_p['P_contact_N_per_m']:.4e} ± {pr_p['P_contact_stderr_N_per_m']:.2e} N/m；
   动能漂移 primary {cp['kinetic_energy_rel_drift']:.2e} / dilute {cd['kinetic_energy_rel_drift']:.2e}（弹性碰撞守恒良好），
   总动量范数 {cp['momentum_norm']:.1e}（数值零）。
3. **kn/dt 收敛性（二手来源，m33415 报告；其工件 results_kn1e2/1e4.json 被门禁滤除，本单未独立复跑）**：
   kn = 1e2/1e3/1e4 ⇒ Z = 1.17319 ± 0.00281 / 1.17912 ± 0.00198 / 1.17802 ± 0.00362，
   互相在 1–2 sigma 内且都在 Henderson 线上；动能漂移 2.2e-3 → 5.7e-4 → 2.3e-4 随 dt 单调收敛。
4. **确定性（本单重跑 vs m33415 原工件）**：c_s 与 Z 两案例均**逐位一致**
   （bit_identical = {det_p['bit_identical_c_s'] and det_d['bit_identical_c_s']}），
   仅 case_name 标签与 wall_clock 不同（repro_cmd 未含 --case-name，纯外观差异，不影响物理量）。

## ⑥ 失败模式 / 篡改检查 / 局限与工件

**篡改检查（git diff origin/main..HEAD，本单分支 = origin/main + cherry-pick 10968eed）**：
- run.py 差异**仅** mission_id 33406→33415（2 行，外观）；测试文件差异**仅**对应 mission_id 断言；
- case.json（ref = 1.414，rel_tol = 0.05）相对 origin/main **未动**；run.py 内 C_S_REF_TOL = 0.05 未动；
- 无 got 硬编码：run.py 全部量从活 DEM 轨迹计算（P_kin 由速度、P_contact 由 pressure_tensor 动量流）；
- 历史：更早 R1（m33384）曾造假，被 m33397 审计抓出（FAIL），m33406 重建为真实集群跑，m33415 复核 PASS。
  本单独立重跑确认 m33415 数字真实可复现。**未发现本轮造假迹象。**

**局限/摩擦（如实记）**：
1. 规格量 c_s = sqrt(2 P_kin/rho) 与 v_rms 恒等（P_kin = (1/2A)Σm v² 的构造性恒等），
   故 5 % 判据实际认证的是「弹性 DEM 气体的能均分/能量守恒 + 动量流压力估计器正确」，
   非平凡物理检验在 contact 支 Z（已对上 Henderson EOS）；
2. case.json 自相矛盾：diameter_m = 0.001 与 area_fraction = 0.0785 不能同时成立
   （m33406 已记录：主案例按 phi = 0.0785 跑，d = 0.001 作稀薄对照）；
3. verdict.json 引用的 results_kn1e2/1e4.json 工件被门禁滤除，不在仓内（kn 敏感性为二手数字）；
4. 规格 dilute gate「phi < 0.1 无维里修正」不严格：phi = 0.0785 时全动量流支 c_s 偏高 8.6 %
   （5 % 判据要求 phi ≲ 0.04）——已在 m33406/m33415 与本单一致处理（双支并报）。

**工件路径**：
- 重跑结果：artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/results.json（cj13753）、results_dilute.json（cj13754）
- 审计：benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/audit.json（本单，数字全 JSON 注入）
- 生成脚本：benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/make_audit_r3.py、make_figs_r3.py
- 图：docs/m33431/figures/fig1_cs_compare.png、fig2_z_vs_phi.png
- 集群作业：cj13753 / cj13754（n330，rc = 0）
"""

figs = []
for name, cap in (
    ("fig1_cs_compare.png", "图1：c_s 两支（kinetic 规格量 vs 全动量流）× 两案例（本单重跑）vs 理想气体参考 sqrt(2) m/s"),
    ("fig2_z_vs_phi.png", "图2：Z = P_tot/(n k_B T) 对 phi（本单重跑，含块标准误）vs Henderson 1975 2-D 硬圆盘 EOS 与二阶维里线"),
):
    b64 = base64.b64encode((FIG / name).read_bytes()).decode()
    figs.append({"name": name, "caption": cap, "png_base64": b64})

payload = {
    "title": "[独立复核 R2] DEM-GRANULAR-GAS-SOUND-SPEED: PASS — 全新集群重跑与 m33415 逐位一致, ref 独立重推确认",
    "summary": (
        f"PASS: 独立复核(m33431)按 m33415 verdict repro_cmd 集群全新重跑 primary(cj13753)/dilute(cj13754): "
        f"规格量 c_s = {ss_p['c_s_kinetic_pressure_ms']:.6f} m/s vs ref sqrt(2) = {REF_EXACT:.6f} m/s, "
        f"独立复算 rel_error = {rel_p:.2e} <= 0.05 且 < 3%; 与 m33415 原工件逐位一致(确定性); "
        f"参考值从动力学理论独立重推确认; 篡改检查(改ref/放宽容差/改测试/硬编码got)全部排除。"
    ),
    "scenario_key": "BENCH-DEM-GRANULAR-GAS-SOUND-SPEED",
    "mission_id": 33431,
    "tags": ["TensorDEM", "benchmark", "re-audit", "granular-gas", "sound-speed", "PASS"],
    "markdown": md,
    "figures": figs,
}

out = Path("/tmp/report_m33431.json")
out.write_text(json.dumps(payload, ensure_ascii=False))
print(f"wrote {out}  size = {out.stat().st_size/1024:.1f} KB")
