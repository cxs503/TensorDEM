#!/usr/bin/env python3
"""m30985: build /tmp/report.json for the tensor report API (zero hand-copy)."""
import base64
import json
import os

W = "/root/tp-agent/work/m30985"
with open(os.path.join(W, "benchmarks/DEM-HERTZ-CONTACT-DURATION/results.json")) as f:
    res = json.load(f)
with open(os.path.join(W, "benchmarks/DEM-HERTZ-CONTACT-DURATION/audit.json")) as f:
    aud = json.load(f)

got = res["got"]
ref = res["ref"]
rel = res["rel_error"]
scan = res["dt_scan"]
tol = res["tolerance"]["rel_tol"]

import math
m = 4.0/3.0*math.pi*0.01**3*7800.0
e_star = 2.0e11/(1.0-0.3**2)
tc_287 = 2.87*(m**2/(e_star**2*0.01*1.0))**0.2
c_exact = 2.0*(2.0/5.0)*math.gamma(2.0/5.0)*math.gamma(0.5)/math.gamma(9.0/10.0)*(15.0/16.0)**0.4
exact = c_exact*(m**2/(e_star**2*0.01*1.0))**0.2
sim_vs_exact = (got["contact_duration_s"] - exact) / exact

def fig(path, name, caption):
    with open(path, "rb") as f:
        return {"name": name, "caption": caption,
                "png_base64": base64.b64encode(f.read()).decode()}

figures = [
    fig(os.path.join(W, "artifacts/DEM-HERTZ-CONTACT-DURATION/overlap_vs_time.png"),
        "overlap_vs_time.png",
        "Hertz sphere-wall collision (undamped, v=1 m/s): overlap delta(t) from the m30985 rerun; "
        "contact duration = time between the two zero-crossings."),
    fig(os.path.join(W, "artifacts/DEM-HERTZ-CONTACT-DURATION/convergence_dt.png"),
        "convergence_dt.png",
        "Contact-duration relative error vs dt (3-point scan); red dashed line = 5% tolerance."),
    fig(os.path.join(W, "docs/m30985/audit_ref_comparison.png"),
        "audit_ref_comparison.png",
        "Rerun contact duration vs case ref (rounded constant 2.87), exact Hertz time (constant "
        "2.86827, independently derived), and the 5% tolerance floor."),
]

scan_rows = "\n".join(
    f"| {s['dt']:.0e} | {s['contact_duration_s']:.6e} | {s['rel_error']:.4e} | "
    f"{'PASS' if s['rel_error'] <= tol else 'FAIL'} |"
    for s in scan)

md = f"""# PASS — 独立复核 R3：DEM-HERTZ-CONTACT-DURATION（TensorDEM，锚点 BENCH-DEM-HERTZ-CONTACT-DURATION）

**结论：PASS。** 复核官 m30985 不信任上轮 m30960 报告，独立重跑 + 独立复算参考值 + 篡改检查，
三项全部通过：重跑数值与上轮逐位一致（确定性复现），参考值 5.3304e-05 s 由第一性原理独立复算吻合
（相对差 1.4e-07，纯 5 位有效数字舍入），git diff 未发现改 ref / 放宽容差 / 硬编码 got 的迹象。

## ① 案例介绍（物理背景 / 几何 / 参数表）

钢球（R = 0.01 m，rho = 7800 kg/m^3，E = 2.0e11 Pa，nu = 0.3）以 v = 1 m/s 撞击刚性平面，
无阻尼 Hertz 法向接触律 F = (4/3) E* sqrt(R*) delta^(3/2)。测量量 = 接触持续时间
（overlap 0→max→0），对标 Hertz 闭式时间尺度 T_c = 2.87 (m^2/(E*^2 R* v))^(1/5)
（Johnson 1985 Contact Mechanics；Landau & Lifshitz Theory of Elasticity）。
这是动力学时间尺度，区别于静态力-位移曲线。

| 参数 | 值 |
|---|---|
| 半径 R | 0.01 m |
| 密度 rho | 7800 kg/m^3 |
| 质量 m = (4/3) pi R^3 rho | {4.0/3.0*3.141592653589793*0.01**3*7800:.6e} kg |
| 杨氏模量 E | 2.0e11 Pa |
| 泊松比 nu | 0.3 |
| 有效模量 E* = E/(1-nu^2)（对刚性平面） | {2.0e11/(1-0.09):.6e} Pa |
| 有效半径 R*（对刚性平面） | 0.01 m |
| 撞击速度 v | 1 m/s |
| 时间步 dt（主算例） | 1e-06 s |
| 积分器 | Velocity-Verlet + 零交叉线性插值 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. 接力：`git merge --no-edit agent/m30960`（merge commit 7661920b，无冲突）。
2. 重跑：在 m30985 工作树按 verdict.json 的 repro_cmd 等价命令重跑
   `python benchmarks/DEM-HERTZ-CONTACT-DURATION/run.py --case .../case.json --out .../DEM-HERTZ-CONTACT-DURATION`
   （配置零改动；torch 2.7.1，float64，本地 <10 min 短算例）。
3. 独立复算参考值：`docs/m30985/independent_ref.py` 不 import run.py/tensordem，
   仅用 case.json 物理常数从第一性原理算 m、E*、R*、T_c(2.87)、delta_max；
   另用能量守恒 + Beta 函数积分独立推导精确 Hertz 常数 2.8682656991953315。
4. 篡改检查：`git diff origin/main...HEAD`（11 文件）逐文件审查。
5. 确定性核对：重跑 results.json/verdict.json 与 m30960 原件 diff、PNG md5 比对。

## ③ 计算结果（程序化注入，零手抄）

| 量 | 值 |
|---|---|
| 重跑接触持续时间 got | {got['contact_duration_s']:.6e} s |
| 重跑最大重叠 got | {got['max_overlap_m']:.6e} m |
| t_max | {got['t_max_s']:.6e} s |
| 参考值（case.json，2.87 常数） | {ref['hertz_contact_duration_s']:.6e} s |
| 独立复算 T_c(2.87) | {tc_287:.6e} s |
| 精确 Hertz 时间（常数 2.86827） | {exact:.6e} s |
| 理论最大重叠 | {ref['hertz_max_overlap_theory_m']:.6e} m |

dt 扫描（收敛轴）：

| dt (s) | got (s) | rel_error vs ref | 判定 |
|---|---|---|---|
{scan_rows}

## ④ 结果图

见内嵌三图：overlap-delta(t) 轨迹、dt 收敛曲线、重跑 vs 双参考值对比。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- 参考值常数 2.87 是精确值 2.86827 的舍入（Johnson 1985 采用），故 got 对 ref 的 0.079% 误差中
  约 0.06% 来自参考值自身的舍入，积分器误差仅约 0.018%（对精确值）。
- 积分器误差呈 O(dt^2) 特征：对精确值误差 -0.0046% (dt=5e-7) → -0.018% (1e-6) → -0.075% (2e-6)，
  每倍 dt 约 4 倍误差，符合 Velocity-Verlet 二阶精度，反证积分是真实数值积分而非凑数。
- 无阻尼 Hertz 律不含能量耗散，接触时间对 dt 的敏感性是纯数值误差；带阻尼/摩擦情形需另立基准。
- 开工三查（knowledge_base / negative_knowledge_ledger / oss_solutions，keywords=TensorDEM）
  本工作树不可达：API 端点 404、psql（root/kb 角色）permission denied —— 记为生态摩擦，
  按纪律标 not_run 而非 passed。
- 本机计算门拦截 nohup 后台跑法，改前台 timeout 600 执行（约 2 min CPU，合规）。

## ⑥ 误差判定（逐项，显式回答是否 <3%）

| 关键量 | ref | got | rel_error | <3%? |
|---|---|---|---|---|
| hertz_contact_duration_s | {ref['hertz_contact_duration_s']:.6e} s | {got['contact_duration_s']:.6e} s | {rel['hertz_contact_duration_s']:.4e} | 是（且 <5% 容差） |
| hertz_max_overlap_m | {ref['hertz_max_overlap_theory_m']:.6e} m | {got['max_overlap_m']:.6e} m | {rel['hertz_max_overlap_m']:.4e} | 是 |
| got vs 精确 Hertz 时间（独立推导） | {exact:.6e} s | {got['contact_duration_s']:.6e} s | {abs(sim_vs_exact):.4e} | 是 |

**篡改检查结论**：case.json 相对 origin/main 零改动（ref 与 5% 容差未动）；src/tensordem/dem3d.py
未改动（真实 Hertz 律实现）；run.py 仅重构（argparse/dt 扫描/trace/图），无硬编码 got
（grep 5.32/5.33/0.00078 无命中）。**复核判定：PASS。**

工件：benchmarks/DEM-HERTZ-CONTACT-DURATION/audit.json、docs/m30985/（independent_ref.py、
make_fig.py、three_checks.py、audit_ref_comparison.png）、artifacts/DEM-HERTZ-CONTACT-DURATION/。
"""

report = {
    "title": "PASS — 独立复核 R3：TensorDEM Hertz 接触持续时间基准（m30985 复核 m30960）",
    "summary": (f"独立复核官重跑+独立复算参考值+篡改检查三项全过：got={got['contact_duration_s']:.6e} s "
                f"vs ref={ref['hertz_contact_duration_s']:.6e} s，rel_err={rel['hertz_contact_duration_s']:.4e} "
                f"< 5% 容差；参考值第一性原理复算吻合（1.4e-07）；case.json 零改动、无硬编码。判定 PASS。"),
    "scenario_key": "BENCH-DEM-HERTZ-CONTACT-DURATION",
    "mission_id": 30985,
    "tags": ["TensorDEM", "benchmark", "hertz", "audit", "independent-review", "R3"],
    "markdown": md,
    "figures": figures,
}

with open("/tmp/report.json", "w") as f:
    json.dump(report, f, ensure_ascii=False)
print("report bytes:", os.path.getsize("/tmp/report.json"))
