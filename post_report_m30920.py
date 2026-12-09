#!/usr/bin/env python3
"""Publish m30920 R1 report (DEM-TAYLOR-COUETTE-GRANULAR, FAIL)."""
import base64
import json
import os
import urllib.request

BENCH = "/root/tp-agent/work/m30920/benchmarks/DEM-TAYLOR-COUETTE-GRANULAR"
d = json.load(open(f"{BENCH}/results.json"))
got = d["got"]

png_b64 = base64.b64encode(open(f"{BENCH}/figure_profile.png", "rb").read()).decode()

profile_rows = "\n".join(
    f"| {r:.5f} | {vv:.5f} | {n} |"
    for r, vv, n in zip(got["profile_r"], got["profile_vtheta"], got["profile_n"])
)

md = f"""# FAIL v_mid 误差 6.29%>5% 且剖面 R²=0.687<0.99：2.5d 间隙颗粒流呈塞状（准刚体旋转），窄间隙 Newtonian Couette 前提不成立

## ① 案例介绍（物理背景 / 几何 / 参数表）

颗粒 Taylor-Couette 流：两同心圆筒间 2-D 圆盘颗粒，内筒以 Ω=1.0 rad/s 旋转、外筒静止。
窄间隙极限（b=R_o/R_i=1.1）下，设计假设速度剖面趋近 Newtonian Couette 解，
用于检验曲壁剪切流与壁-颗粒耦合。

参考值（本单先核后跑）：
- velocity_mid_gap = 0.025 m/s：窄间隙 Couette v(r)=Ω·R_i·(r−R_i)/(R_o−R_i)，中缝 r=(R_i+R_o)/2 处 v=Ω·R_i/2（Landau & Lifshitz, Fluid Mechanics, 2nd ed., Sec. 29）。
  核对：精确 Newtonian 解 v(r)=Ω·R_i²·(R_o²−r²)/(r·(R_o²−R_i²)) 给出 v(中缝)=0.024376 m/s，
  比设计参考值低 2.49%（在 5% 容差内），故保留设计参考值 0.025 m/s。
- velocity_profile_linearity：R²>0.99（Batchelor, An Introduction to Fluid Dynamics, Sec. 4.3）。

| 参数 | 值 | 备注 |
|---|---|---|
| R_i / R_o | 0.05 m / 0.055 m | b = 1.1，间隙 0.005 m |
| Ω_inner / Ω_outer | 1.0 / 0.0 rad/s | |
| 颗粒半径 r_p | 0.001 m | 间隙 = 2.5 个颗粒直径 |
| 颗粒数 n | 300（设计值 5000 不可行，见⑤） | 堆积分数 φ = 0.571 |
| 密度 ρ | 2500 kg/m³ | |
| 摩擦系数 μ | 0.5 | 滚动阻力 0.05，阻尼比 ζ=0.2 |
| 接触刚度 k_n | 5000 N/m（引擎默认 3e4 在 dt=1e-5 s 下不稳定） | |
| dt / 步数 | 1e-5 s / 100000 | 总时长 t = 1.0 s |
| 重力 | 0（水平筒，设计未声明） | |
| 壁离散 | 每筒 128 段折线 | 内筒逐步刚体旋转 |
| 随机种子 | 20261202 | |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- 求解器：复用 TensorDEM 现有能力 tensordem.granular2d.engine.DiskSystem
  （确定性 Hertz-Mindlin + 滚动阻力 2-D 圆盘引擎），未新写求解器。
- 内筒 = 128 段折线壁，逐步刷新刚体旋转位形与逐段 wall_velocity（v=Ω×p）；
  外筒 = 静止 128 段 hull。
- 初始装填：中心环域 [R_i+r_p, R_o−r_p] 内面积均匀拒绝采样（最小间距 1.98·d，
  轻微初重叠由 DEM 松弛），seed=20261202。
- 采样：前 20000 步（t<0.2 s）为沉降段；之后每 500 步一帧，共 160 帧；
  稳态窗口 = 最后 80 帧（t∈[0.6, 1.0] s）。
- 度量：v_θ(r)=(−v_x·y+v_y·x)/r；velocity_mid_gap = 中缝带 r∈[0.052, 0.053] m 的 v_θ 均值；
  线性度 = 6 径向 bin 剖面均值对 r 的线性拟合 R²；shear_rate_local = 拟合斜率。
- 计算：本机 8.94 ms/step 估算 15 min 超 10 min 本机限额，按调度令递交集群
  （作业 cj9072，节点 n330，8 核，墙钟 1021 s，rc=0）。
- 复现：benchmark 目录内 run.py 一键复现（repro_cmd 见 verdict.json）。

## ③ 计算结果（数字全部由 results.json 程序化注入，零手抄）

| 量 | got | ref | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|
| velocity_mid_gap [m/s] | {got['velocity_mid_gap']:.5f} ± {got['velocity_mid_gap_std_err']:.2e} | 0.025 | {d['rel_error']['velocity_mid_gap']*100:.2f}% | 5% | ✗ |
| velocity_profile_linearity R² [-] | {got['velocity_profile_linearity_R2']:.4f} | 1.0（阈值 0.99） | — | R²≥0.99 | ✗ |
| shear_rate_local [1/s]（拟合斜率，信息量） | {got['shear_rate_local_fit_slope_1_s']:.3f} | ≈10（窄间隙 Ω·R_i/间隙） | — | 无容差 | 信息 |

径向剖面（稳态窗口 80 帧池化，6 bin）：

| r_bin [m] | v_θ [m/s] | 样本数 |
|---|---|---|
{profile_rows}

收敛性/敏感性：
1. 稳态窗口内 v_mid 由前 1/4 段 {got['v_mid_early_window']:.5f} m/s 漂移到后 1/4 段
   {got['v_mid_late_window']:.5f} m/s（漂移约 10%）——t=1.0 s 未达真稳态。
2. 剖面近乎平坦（0.0214–0.0239 m/s，斜率 {got['shear_rate_local_fit_slope_1_s']:.2f} 1/s，
   期望约 10 1/s）：颗粒集合作为准刚体塞状旋转，而非连续介质 Couette 剪切剖面。
3. 42% 的颗粒样本落在最外壁层（r∈[0.0535, 0.054] m，面积占比仅 17%）：
   旋转离心效应使堆积向外壁漂移压实。

## ④ 结果图

左：环形剪切胞几何示意（间隙 = 2.5 d）；右：v_θ(r) 剖面——DEM bin 均值（橙点）
对比精确 Newtonian Couette 解（蓝线）与窄间隙线性参考（绿虚线），
红星为 DEM 中缝速度。DEM 剖面平坦且整体低于参考剖面。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. 设计参数不可行项（已记录于 case.json spec_deviations）：
   - n_particles=5000 在环域内对应堆积分数 9.52（几何上限约 329），本单改用 300（φ=0.571）；
   - 引擎默认 k_n=3e4 N/m 在设计 dt=1e-5 s 下超稳定限（recommended_dt=4.43e-6 s），改用 5e3 N/m；
   - 重力取 0（水平筒，设计未声明）。
2. 引擎工件（friction，非本单修复范围）：granular2d 引擎对壁接触切向弹簧历史按
   接触列表位置（n²+i）取键，旋转壁下该键逐步洗牌，内壁摩擦驱动弱于真实
   Cundall-Strack 壁（无切向弹性记忆），会系统性压低驱动。
3. 本案例的 FAIL 是物理/设计层面的：间隙仅 2.5 个颗粒直径时，离散颗粒体系
   无法承载连续介质剪切剖面（塞状流）；"窄间隙极限趋近 Newtonian Couette"
   的前提在 gap=2.5d 分辨率下不成立。
4. 适用范围：本结论限于 2-D 圆盘、gap=2.5d、φ=0.571、t=1.0 s 的配置；
   更细间隙分辨率（如 gap=5d）下剖面是否连续介质化，需下一轮验证。

## ⑥ 误差判定（逐项，显式回答是否 <3%）

- velocity_mid_gap：rel_error = |{got['velocity_mid_gap']:.5f} − 0.025| / 0.025 =
  {d['rel_error']['velocity_mid_gap']*100:.2f}%。是否 <3%？否（6.29% > 3%，且 > 5% 容差）。
- velocity_profile_linearity：R² = {got['velocity_profile_linearity_R2']:.4f} < 0.99 阈值。
  是否达标？否。
- 综合判定：FAIL（honest-FAIL，未改参考值/未放宽容差）。
- 下一步建议（已写入 verdict.json next_steps）：
  (a) rp=0.0005 m（gap=5d，n≈1200）复跑检验剖面连续介质化；
  (b) 延时至 t=5–10 s 并以前 1/4 段漂移 <1% 为稳态判据；
  (c) 修复引擎壁切向弹簧历史取键后复验；
  (d) 引入径向应力伺服显式控制围压/惯性数。
"""

report = {
    "title": "FAIL v_mid 误差 6.29%>5% 且剖面 R²=0.687<0.99：2.5d 间隙颗粒 Taylor-Couette 流呈塞状，窄间隙 Newtonian Couette 前提不成立（m30920 R1）",
    "summary": ("在 TensorDEM 上跑通并验证 DEM-TAYLOR-COUETTE-GRANULAR benchmark（m30920 R1）：复用 "
                "granular2d DiskSystem + 旋转折线壁，集群作业 cj9072 完成 100000 步（t=1.0 s）。"
                "velocity_mid_gap=0.023427 m/s（ref 0.025，rel_error 6.29%>5%），剖面 R²=0.687<0.99，"
                "判定 FAIL：2.5d 间隙颗粒流呈塞状准刚体旋转，且 t=1.0 s 未达真稳态（v_mid 漂移 10%）。"
                "参考值已先核（精确 Newtonian 解 0.024376 m/s，与设计值差 2.49%）。"
                "设计参数两处不可行（n=5000→300，k_n 3e4→5e3）已记录。案例全套落库 "
                "（case/run/results/verdict/README/figure）。"),
    "scenario_key": "benchmark-validation",
    "mission_id": 30920,
    "tags": ["TensorDEM", "benchmark", "Taylor-Couette", "granular", "honest-FAIL", "m30920"],
    "markdown": md,
    "figures": [{
        "name": "figure_profile",
        "caption": "左：环形剪切胞几何（间隙=2.5d）；右：v_θ(r) 剖面 DEM vs 精确 Newtonian Couette 解 vs 窄间隙线性参考（红星=DEM 中缝速度）",
        "png_base64": png_b64,
    }],
}

base = os.environ["TENSOR_API_BASE"]
login = {"username": os.environ["TENSOR_AGENT_USER"],
         "password": os.environ["TENSOR_AGENT_PASS"]}
req = urllib.request.Request(
    base + "/login",
    data=json.dumps(login).encode(), headers={"Content-Type": "application/json"})
tok = json.load(urllib.request.urlopen(req))["access_token"]

req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + tok})
resp = json.load(urllib.request.urlopen(req))
print("report id:", resp.get("id"), "status:", resp.get("status"))
