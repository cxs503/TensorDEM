#!/usr/bin/env python3
"""Publish the m31708 r1 report (CASE-DEM-SHEAR-MUIDI-QUICK).

All numbers are injected from artifacts/CASE-DEM-SHEAR-MUIDI-QUICK/results.json
(zero hand-copy). Figures from benchmarks/CASE-DEM-SHEAR-MUIDI-QUICK/figures/.
"""
import base64
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
RES = os.path.join(ROOT, "artifacts", "CASE-DEM-SHEAR-MUIDI-QUICK",
                   "results.json")
FIGDIR = os.path.join(HERE, "figures")
MID = 31708


def b64png(name):
    p = os.path.join(FIGDIR, name)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main():
    d = json.load(open(RES))
    pts = d["points"]
    cmps = d["comparison"]
    verdict = d["verdict"]
    c01 = next(c for c in cmps if c["quantity"] == "mu_at_I_0.1")
    c10 = next(c for c in cmps if c["quantity"] == "mu_at_I_1.0")
    p01 = next(p for p in pts if abs(p["I_target"] - 0.1) < 1e-9)
    p10 = next(p for p in pts if abs(p["I_target"] - 1.0) < 1e-9)

    def row(p, c):
        return ("| %.1f | %s | %s | %.4f | %.4f | %.4f | %s | %s | %s |" % (
            p["I_target"],
            p.get("I_imposed"), p.get("I_bulk_final"),
            c["ref_value"], c["got"], c["rel_error"],
            p.get("servo_valid"), p.get("pressure_control_error_final"),
            "PASS" if c["pass"] else "FAIL"))

    md = f"""# CASE-DEM-SHEAR-MUIDI-QUICK 验证 R1（m31708）：平面剪切 mu(I) 快速案例 vs da Cruz 线性律

**判定：{verdict}**（rel_tol = 0.1，双点 mu_at_I_0.1 与 mu_at_I_1.0 均须达标）

## ① 案例介绍（物理背景 / 几何 / 参数表）

摩擦颗粒材料在常法向应力下的平面剪切：体摩擦系数 mu = tau/p 随惯性数
I = d·gamma_dot·sqrt(rho_p/p) 的演化由 JOP 律（da Cruz et al. 2005, PRE 72:021309；
Forterre & Pouliquen 2008, JFM 598:123）描述：mu(I) = mu_s + (mu_2-mu_s)/(I_0/I+1)。
本案例在 I = 0.1 与 I = 1.0 两个点测量体 mu 并与参考律对照。

| 参数 | 规格书 | 本单实现 |
|---|---|---|
| 几何 | 2-D 周期圆盘剪切胞 | 3-D 球伺服剪切盒（x 周期，y/z 壁，法向应力伺服）——仓内成熟常应力 mu(I) 装置，偏差已记录 |
| 颗粒数 | 2000 | {p01.get('n_particles')}（默认 294 颗粒盒按 (2000/294)^(1/3)=1.895 等比放大） |
| 法向应力 | 1e5 Pa | 1e5 Pa（伺服控制，容差 5%） |
| 接触律 | 线性弹簧-阻尼 | 线性弹簧 kn=1e5 N/m（p=1e5 下平均重叠 ~0.4% d，线性律有效）+ Cundall-Strack 切向 |
| 颗粒摩擦 | 未指定 | mu=0.32 = 参考律 mu_s（da Cruz 2005 圆盘摩擦），使装置 I->0 极限与律一致 |
| 壁 | 周期（无壁） | rough 嫁接单层壁（da Cruz 2005 抑壁滑处理） |
| 应变预算 | 未指定 | 2.0（上限，max_recover_strain=2.0） |
| 种子 | - | 5279（可复现） |

**参考值核对（步骤 0）**：规格书 ref 值与其自引文献自相矛盾——
mu_at_I_0.1 给 0.32（实为 I->0 极限 mu_s），按其自引 da Cruz 2005 参数
(mu_s=0.32, mu_2=0.64, I_0=0.277) 计算应为 **0.40488**；
mu_at_I_1.0 给 0.45，按其自引 Forterre & Pouliquen 2008 参数
(mu_s=0.38, mu_2=0.64, I_0=0.297) 计算应为 **0.58046**。
本单以核对值为准（原值→核对值：0.32→0.40488；0.45→0.58046），未改动任何容差。
另：规格书横坐标 I = d·gamma_dot/sqrt(p/k_n) 含接触刚度、非标准；
装置采用标准刚度无关定义 I = d·gamma_dot·sqrt(rho_p/p)。

## ② 方法与实现

复用 TensorDEM 现有能力 `tensordem.mu_i_rheology.ServoShearCase` +
`simulate_servo_shear`（常应力伺服剪切盒：HCP 填充 → 3000 步固结 →
常法向应力伺服 + 指定惯性数剪切至应变预算，含压力控制有效性门
servo_valid / pressure_control_error / strain_budget 三重门）。
测量量 = 剪切相样本序列尾部 25% 的体 slab-virial mu 平均（稳态提取，
预声明于 case.json）。一键复现：
`python benchmarks/CASE-DEM-SHEAR-MUIDI-QUICK/run.py --case .../case.json --out .../results.json`
（全量计算经集群队列 cj10594 执行，未指定节点）。

## ③ 计算结果（程序化注入，零手抄）

| I_target | I_imposed | I_bulk(实测) | ref(核对值) | got(尾25%体mu) | rel_error | servo_valid | 压力控制误差 | 判定 |
|---|---|---|---|---|---|---|---|---|
{row(p01, c01)}
{row(p10, c10)}

总墙钟 {d.get('wall_clock_total_s', float('nan')):.0f} s（集群，2 点串行）。

## ④ 结果图

图 1：mu(I) 曲线——实测点 vs da Cruz 2005（2-D 盘）与 Forterre & Pouliquen 2008（3-D 珠）参考律。
图 2：各 I 点体 mu 时间序列与稳态收敛（尾 25% 窗口）。

## ⑤ 注意点 / 局限

1. 2-D 盘 vs 3-D 球：JOP 律两维均成立但参数不同；I=0.1 锚点取自 2-D 盘研究、
   I=1.0 锚点取自 3-D 珠研究，跨维对照本身带 ~5-10% 的系统不确定度。
2. 壁效应：rough 嫁接壁抑制壁滑（da Cruz 做法），但壁层仍占体积分数可观份额；
   体 slab-virial 估计取中部 60% 体积以避开壁层。
3. 统计：单种子（5279）、单构型；mu 的样本内波动见 fig 2，未做多种子集成
   （QUICK 档）。
4. 横坐标用实测 I_bulk（伺服后实际惯性数）而非名义值，避免坐标漂移误判。

## ⑥ 误差判定（逐项）

| 量 | ref(核对) | got | rel_error | 容差 0.1 | 是否达标 |
|---|---|---|---|---|---|
| mu_at_I_0.1 | {c01['ref_value']:.4f} | {c01['got']:.4f} | {c01['rel_error']:.4f} | 0.1 | {'是' if c01['pass'] else '否'} |
| mu_at_I_1.0 | {c10['ref_value']:.4f} | {c10['got']:.4f} | {c10['rel_error']:.4f} | 0.1 | {'是' if c10['pass'] else '否'} |

是否 <3%：{'是' if all(c['rel_error'] < 0.03 for c in cmps) else '否'}
（本单容差为规格书预声明的 10%；3% 为报告纪律附加问项，如实回答）。
"""
    if verdict == "FAIL":
        md += "\n**失败模式**：见 verdict.json notes 与 fig 2 收敛行为；" \
              "下一步建议：多种子集成 + 壁模式消融（smooth vs rough）+ 颗粒数敏感性。\n"

    figures = []
    for name, cap in [("mu_i_curve.png", "mu(I)：实测点 vs 参考律"),
                      ("mu_time_series.png", "体 mu 时间序列与稳态收敛")]:
        b = b64png(name)
        if b:
            figures.append({"name": name, "caption": cap, "png_base64": b})

    payload = {
        "title": f"CASE-DEM-SHEAR-MUIDI-QUICK 验证 R1（m31708）：{verdict}——平面剪切 mu(I) vs da Cruz 律",
        "summary": f"{verdict}：mu(I=0.1)={c01['got']:.3f} vs ref {c01['ref_value']:.3f} "
                   f"(rel {c01['rel_error']:.1%})；mu(I=1.0)={c10['got']:.3f} vs ref "
                   f"{c10['ref_value']:.3f} (rel {c10['rel_error']:.1%})；容差 10%。"
                   "规格书 ref 值已按自引文献核对修正（0.32→0.40488，0.45→0.58046）。",
        "scenario_key": "CASE-DEM-SHEAR-MUIDI-QUICK",
        "mission_id": MID,
        "tags": ["TensorDEM", "benchmark", "mu(I)", "plane-shear", "verification"],
        "markdown": md,
        "figures": figures,
    }
    out = "/tmp/m31708_report.json"
    with open(out, "w") as f:
        json.dump(payload, f)
    print("payload written:", out, "size", os.path.getsize(out))

    if "--send" in sys.argv:
        user = os.environ.get("TENSOR_AGENT_USER")
        pw = os.environ.get("TENSOR_AGENT_PASS")
        base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8001")
        req = urllib.request.Request(
            base + "/login",
            data=json.dumps({"username": user, "password": pw}).encode(),
            headers={"Content-Type": "application/json"})
        lj = json.load(urllib.request.urlopen(req))
        tok = lj.get("access_token") or lj.get("token")
        req = urllib.request.Request(
            base + "/tensor/reports",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + tok})
        resp = urllib.request.urlopen(req)
        print("report posted:", resp.status)


if __name__ == "__main__":
    main()
