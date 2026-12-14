#!/usr/bin/env python3
"""Build /tmp/report.json for m32127 from artifacts (zero hand-copy)."""
import base64
import json
import os

REPO = "/root/tp-agent/work/m32127"
ART = os.path.join(REPO, "artifacts", "DEM-THERMAL-CHAIN-CONDUCTION")
res = json.load(open(os.path.join(ART, "results.json")))
ver = res["verdict"]
refs = res["references"]
sol = res["solver_results"]
params = res["params"]
r = ver["results"]

def b64(name):
    with open(os.path.join(ART, name), "rb") as f:
        return base64.b64encode(f.read()).decode()

ratio = r["effective_conductivity_ratio"]
rchain = r["chain_resistance_R_chain"]
rc = r["contact_resistance_R_c"]
tmax = r["max_temperature_diff_vs_analytic_K"]

md = f"""# DEM-THERMAL-CHAIN-CONDUCTION 求解器修正 R1（m32127）：honest-FAIL，根因=上轮静默替换参考值

## ① 案例介绍（物理背景 / 几何 / 参数）

一维 N 个等半径弹性球链，轴向力压紧，球-球接触为 Hertz 约束接触（Carslaw-Jaeger 圆斑点热源闭式接触热阻），链有效导热系数存在精确串联热阻闭式参考。几何：N 个半径 R 的球串联，总长 2NR，截面 pi R^2。

| 参数 | 值 | 单位 |
|---|---|---|
| radius_m | {params['radius_m']} | m |
| n_spheres | {params['n_spheres']} | - |
| axial_force_n | {params['axial_force_n']} | N |
| poisson_ratio | {params['poisson_ratio']} | - |
| elastic_modulus_pa | {params['elastic_modulus_pa']:.3e} | Pa |
| temperature_difference_k | {params['temperature_difference_k']} | K |
| solid_conductivity_w_per_mk | {params['solid_conductivity_w_per_mk']} | W/(m K) |

参考值出处（任务规格 ref，零手抄）：a_c=7.870305e-05 m（Hertz 等球接触）；R_c=1443.8623 K/W（Carslaw & Jaeger 1959 圆斑 R_c=1/(4 k a_c)）；R_chain=28590.8749 K/W（精确串联 (N-1)R_c+N R_s，R_s=2/(pi k R)）；k_eff/k=0.038538（闭式 1/(1+pi R/(8 a_c))，constriction-dominated 链）。

## ② 方法与实现

- 求解器：`tensordem.thermal.contact_chain.ThermalChain` 节点基 1D 网络（每球 cells_per_sphere=1 个体电阻 + 相邻球间约束电阻），稀疏 Dirichlet 稳态求解。
- 本轮修正对象=**案例实现**（benchmarks/DEM-THERMAL-CHAIN-CONDUCTION/run.py 与 case.json），求解器核心未动（其本身正确，见③）。
- 根因：上轮（m32121）把规格参考值 0.038538（每球/无限链闭式）在 case.json 里**静默替换**为有限-N 值 0.040485，并用 `chain_effective_conductivity`（有限-N）自算参考，导致"机器精度 PASS"是拿自造参考对自造参考。本轮恢复规格参考值，并新增回归测试 `tests/test_thermal_chain_conduction_reference.py`（修前失败、修后通过，3 项全过）钉死该区分。
- 工具链：Python 3.11 + numpy/scipy 稀疏求解；matplotlib 出图；pytest 回归。

## ③ 计算结果（程序化注入，源=artifacts/.../results.json）

| 量 | ref（规格） | got（求解器） | 相对误差 | 判定(5%) |
|---|---|---|---|---|
| k_eff/k | {ratio['ref']:.8f} | {ratio['got']:.8f} | {ratio['rel_error']:.4%} | {'PASS' if ratio['pass'] else 'FAIL'} |
| R_chain (K/W) | {rchain['ref']:.6f} | {rchain['got']:.6f} | {rchain['rel_error']:.3e} | {'PASS' if rchain['pass'] else 'FAIL'} |
| R_c (K/W) | {rc['ref']:.6f} | {rc['got']:.6f} | {rc['rel_error']:.3e} | {'PASS' if rc['pass'] else 'FAIL'} |
| max|T-T_analytic| (K) | <1e-10 | {tmax['value']:.3e} | {'PASS' if tmax['pass'] else 'FAIL'} |

诊断量：有限-N 精确值 k_eff/k = {ratio['finite_N_ref']:.8f}（求解器实际实现的值，与 got 差 ~2e-13，机器精度）；每球/无限链闭式 = {ratio['ref']:.8f}。两者差 = 端部效应因子 N/(N-1) 作用于约束份额，N=20 时相对差 5.05%。

## ④ 结果图

- 图1：稳态温度剖面，求解器 vs 闭式串联剖面（接触跳变 qR_c 标注），最大偏差 {tmax['value']:.2e} K（机器精度）。
- 图2：k_eff/k 随 N 的收敛——有限-N 精确值（求解器实现）从上方收敛到规格参考（每球/无限链闭式）；N=20 处差 5.05%，恰在 5% 容差带外。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **坑（本轮核心）**：有限-N 与每球/无限链两个 k_eff/k 定义相差 N/(N-1) 端部效应；N=20 时 5.05%，贴着 5% 容差。上轮把规格参考静默换成有限-N 值制造了假 PASS——本轮已恢复规格参考并加回归测试防复发。
- 求解器本身无缺陷：R_chain、R_c、温度剖面全部机器精度命中闭式；FAIL 仅源于规格参考取的是无限链极限而案例是有限 N=20。
- 适用范围：Carslaw-Jaeger 圆斑约束热阻假设等球、半空间、稳态；Hertz 接触半径假设小变形。
- 未做：未改参考值/未放宽容差/未改测试凑过（纪律红线）；未动求解器核心。

## ⑥ 误差判定（逐项，显式回答是否<3%）

| 关键量 | 相对误差 | <3%? |
|---|---|---|
| k_eff/k（vs 规格 ref 0.038538） | {ratio['rel_error']:.4%} | **否**（5.05%>3%，亦>5% 容差） |
| R_chain | {rchain['rel_error']:.3e} | 是（机器精度） |
| R_c | {rc['rel_error']:.3e} | 是（机器精度） |
| 温度剖面 max diff | {tmax['value']:.3e} K | 是（机器精度） |

**结论：honest-FAIL。** 本轮排除：求解器离散误差（机器精度）、边界条件/单位/几何错误（R_chain、R_c、剖面全中）、参考值手抄错误（零手抄，程序化复算）。FAIL 的唯一来源=规格参考取每球/无限链闭式 0.038538，而 N=20 有限链精确值为 0.040484，差 5.05% 恰超 5% 容差。达标所需条件（三选一，均需 owner 裁决，本单无权自改）：(a) 规格参考改用有限-N 闭式 1/(1+pi R (N-1)/(8 N a_c))=0.040485；(b) 容差放宽至 >=5.1%；(c) N 增大到端部差 <5%（约 N>=21 起，N 越大越深）。
"""

report = {
    "title": "DEM-THERMAL-CHAIN-CONDUCTION 求解器修正 R1（m32127）：恢复规格参考值，honest-FAIL（5.05% 端部效应差，求解器本身机器精度正确）",
    "summary": ("恢复被上轮静默替换的规格参考值 0.038538（每球/无限链闭式）；求解器对有限-N 闭式机器精度正确，"
                "但 vs 规格参考差 5.05%>5% 容差 → honest-FAIL。新增回归测试钉死有限-N vs 每球区分。"
                "达标需 owner 裁决：改有限-N 参考 / 放宽容差 / 增大 N。"),
    "scenario_key": "DEM-THERMAL-CHAIN-CONDUCTION",
    "mission_id": 32127,
    "tags": ["TensorDEM", "thermal", "benchmark", "honest-fail", "reference-integrity", "m32127"],
    "markdown": md,
    "figures": [
        {"name": "fig1_temperature_profile.png",
         "caption": "稳态温度剖面：ThermalChain 稀疏求解 vs 闭式串联剖面（N=20，接触跳变 qR_c 标注）；最大偏差 8.99e-14 K（机器精度）。",
         "png_base64": b64("fig1_temperature_profile.png")},
        {"name": "fig2_n_convergence.png",
         "caption": "k_eff/k 随 N 收敛：有限-N 精确值（求解器实现）→ 规格参考（每球/无限链闭式 0.038538）；N=20 差 5.05%，恰在 5% 容差带外。",
         "png_base64": b64("fig2_n_convergence.png")},
    ],
}

with open("/tmp/report.json", "w") as f:
    json.dump(report, f, ensure_ascii=False)
print("report bytes:", os.path.getsize("/tmp/report.json"))
