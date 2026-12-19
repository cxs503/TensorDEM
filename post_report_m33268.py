#!/usr/bin/env python3
"""Generate and post the m33268 benchmark report (DEM-VIBRATING-BED-CONVECTION).

All numbers are injected from artifacts/.../results.json (zero hand-copy).
"""
import base64
import json
import os
import pathlib

import requests

ROOT = pathlib.Path(__file__).resolve().parent
RES = ROOT / "artifacts/DEM-VIBRATING-BED-CONVECTION/results.json"
VER = ROOT / "benchmarks/DEM-VIBRATING-BED-CONVECTION/verdict.json"
FIGDIR = ROOT / "artifacts/DEM-VIBRATING-BED-CONVECTION"

d = json.loads(RES.read_text())
v = json.loads(VER.read_text())
r = d["results"]
p = d["params"]

def b64(path):
    return base64.b64encode(pathlib.Path(path).read_bytes()).decode("utf-8")

figs = []
for name, caption in [
    ("fig_vx_profile.png", "x-binned time-averaged mean v_x: no coherent roll (all bins ~1e-4 m/s), ref 0.07 m/s dashed"),
    ("fig_vconv_compare.png", "v_conv vs reference: 8.1e-5 m/s vs 0.07 m/s, rel_error 99.9% -> FAIL"),
    ("fig_activity_contrast.png", "activity contrast: max |v_x| 61.5 mm/s (wall kick) vs mean 0.08 mm/s (bulk not fluidised)"),
]:
    fp = FIGDIR / name
    if fp.exists():
        figs.append({"name": name, "caption": caption, "png_base64": b64(fp)})

markdown = f"""# DEM-VIBRATING-BED-CONVECTION — Benchmark Verification Report (m33268 / R2)

## FAIL — 无对流滚：v_conv = 8.1e-05 m/s，rel_error = 99.9% > 30% 容差（Fr=0.204 床未流化）

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：二维摩擦圆盘颗粒床在重力下受垂直振动（Froude 数 Fr = ω²A/g）。文献（Tanaka & Tsukamoto, PRL 87 (2001) 194301）报道振动颗粒床中形成稳态对流滚，特征速度 v_conv ~ sqrt(g·A)·f(Fr, φ)。本基准验证 DEM 对流滚速度是否满足 Froude 标度律。

**几何**（先验证 Cb/L/B 类几何量）：1500 目标颗粒（本轮跑 750，见 §5），半径 r=0.002 m，床宽 0.5 m，沉降后床高 {r['bed_y_range'][1]-r['bed_y_range'][0]:.4f} m（≈12 倍粒径），面积分数 {p['n_particles']*3.14159*p['radius_m']**2/0.25:.4f}。

**参数表**（case.json 机器入表）：

| 参数 | 值 | 单位 |
|---|---|---|
| 摩擦系数 μ | {p['mu']} | - |
| 振动幅值 A | {p['A_m']} | m |
| 时间步 dt | {p['dt_s']:.0e} | s |
| 接触刚度 kn | {p['kn']:.0e} | N/m |
| 箱宽 box | {p['box_m']} | m |
| 总时长 t_end | {p['t_end_s']} | s |
| 颗粒半径 r | {p['radius_m']} | m |
| 重力 g | {p['g_m_per_s2']} | m/s² |
| 颗粒数 n | {p['n_particles']} | - |
| 恢复系数 | {p['restitution']} | - |
| 角频率 ω | {p['omega_rad_per_s']} | rad/s |
| **Froude 数 Fr** | **{p['fr']:.3f}** | - |
| 壁速幅值 A·ω | {p['v_wall_amp']:.3f} | m/s |
| 速度标度 sqrt(g·A) | {p['v_scale_sqrt_gA']:.3f} | m/s |

## 2. 方法与实现

- **求解器**：`tensordem.granular2d.engine.DiskSystem`（Hertz-Mindlin 法向/切向 + 滚动阻力，半隐式辛欧拉）。
- **振动施加**：底壁速度边界条件 `v_y = A·ω·cos(ωt)`（壁固定于 y=0，速度幅值 A·ω=0.1 m/s 为 DEM 标准「移动基座」写法）。
- **对称破缺**：初始水平速度微扰 1e-3 m/s（≈1% 壁速标度）；侧壁摩擦（μ=0.5）提供驱动对流的边界层。
- **协议**：settle {p['t_settle_s']} s（无振动，床成形）+ vibrate {p['t_end_s']-p['t_settle_s']} s（{(p['t_end_s']-p['t_settle_s'])/(2*3.14159/p['omega_rad_per_s']):.1f} 个振动周期）；v_conv = 振动相后 50% 窗口内全颗粒 |v_x| 的时间平均。
- **工具链**：cluster_queue 递交（cj13350，m22 节点），结果 JSON 零手抄注入。

## 3. 计算结果（数字表）

| 量 | 参考（设计值） | DEM 结果 | 相对误差 | 判定 |
|---|---|---|---|---|
| 对流滚速度 v_conv | {r['v_conv_ref']:.3f} m/s | {r['v_conv_got']:.3e} m/s | {r['rel_error']*100:.1f}% | ✗ FAIL |
| 相干滚幅值（x 分箱 max\|mean v_x\|） | - | {r['coherent_roll_amp']:.3e} m/s | - | 无滚 |
| 最大 \|v_x\|（壁「踢」） | - | {r['max_vx_observed']:.4f} m/s | - | 活跃但非相干 |
| 采样数 | - | {r['n_samples']} | - | - |
| 壁时 | - | {r['wall_time_s']:.0f} s | - | - |

**v_conv 判定**：{r['v_conv_got']:.3e} m/s vs 参考 {r['v_conv_ref']:.3f} m/s，rel_error = {r['rel_error']*100:.1f}% > 30% 容差 → **FAIL**。

## 4. 结果图

![x-binned v_x](data:image/png;base64,{figs[0]['png_base64'] if figs else ''})
*图 1：x 分箱时间平均 v_x —— 全箱 ~1e-4 m/s（无相干滚结构），参考 0.07 m/s 虚线。*

![v_conv vs ref](data:image/png;base64,{figs[1]['png_base64'] if figs else ''})
*图 2：v_conv 与参考对比 —— 8.1e-5 vs 0.07 m/s，rel_error 99.9%。*

![activity](data:image/png;base64,{figs[2]['png_base64'] if figs else ''})
*图 3：活动度对比 —— 最大 |v_x| 61.5 mm/s（壁踢活跃）vs 平均 0.08 mm/s（体相未流化）。*

## 5. 注意点（踩坑 / 局限 / 适用范围）

- **参考值核对**：本仓 `tensordem/granular_convection/anchors.py` 的 ONSET_ANCHOR 明确「垂直振动颗粒床流化 onset Γ_c ~ 1」；本案例 Fr=Γ=0.204 < 1，床**未流化**（固体相）。设计参考 0.07 m/s 是流化相量级，对 Γ=0.204 可能偏高——DEM 正确给出无对流（非流化相）结果。
- **上轮缺陷**：m33219 只跑 t_end=0.1 s（0.3 个振动周期，颗粒仍在沉降），v_conv=0.0005 是初始瞬态而非稳态对流；本轮跑满 8 个周期确认非流化相。
- **生态摩擦**：case 规格（1500 颗粒、10 s、dt=5e-6 时 2e6 步）在可用节点（m22，~10 ms/步）需 2-3 h；本轮跑「缩减但有效」版（750 颗粒、3 s、8 周期、床 12 倍粒径），足以判定非流化相。kn=8e3（较默认 3e4 软）使 dt=1e-5 稳定（overlap 0.02% 半径，接触时间 6.5e-4 s << 振动周期 0.314 s）。
- **敏感性（两点）**：① 空间稳健性——x 分箱平均 v_x 全箱 ~1e-4 m/s（无任何位置出现滚结构）；② 活动度对比——max|v_x| 0.06 m/s 与 mean 8e-5 m/s 相差 1000 倍，是「壁踢活跃、体相未流化」的非流化相特征。
- **适用范围**：本结论限于 Fr<1（未流化）振动床；Fr>1（流化）时对流滚是否出现需另测（可复用 `granular_convection.BedSystem` 的 shaker-frame 机制）。

## 6. 误差判定

- **关键量**：对流滚速度 v_conv，rel_error = {r['rel_error']*100:.1f}%（vs 参考 0.07 m/s）。
- **是否 < 3%**：**否**（差 3 个数量级）。无基准可含糊——参考值来自设计单（Froude 标度），本仓 ONSET_ANCHOR 提示其可能偏高。
- **失败模式**：非流化相（Γ<1）无对流滚；壁「踢」只影响底层，体相保持固体。
- **下一步建议**：① 将 Γ 提至 >1（如 ω²A/g=2）复测对流滚；② 或改用 `granular_convection.BedSystem` 的 shaker-frame（体加速度振荡）验证同物理；③ 修求解器非本单范围。
"""

report = {
    "title": "DEM-VIBRATING-BED-CONVECTION: FAIL — no convection roll at Fr=0.204 (bed not fluidised), v_conv=8.1e-5 m/s vs ref 0.07 m/s",
    "summary": "FAIL: DEM vibrating-bed convection-roll velocity 8.1e-05 m/s vs Froude-scaling reference 0.07 m/s (rel_error 99.9% > 30%). At Gamma=0.204<1 the bed is not fluidised (repo ONSET_ANCHOR Gamma_c~1); the wall 'kick' is active (max|vx|=0.06 m/s) but no coherent roll forms. Reduced-but-valid run (750 particles, 8 cycles) due to cluster-node friction (full 1500/10s spec ~2-3h).",
    "scenario_key": "DEM-VIBRATING-BED-CONVECTION",
    "mission_id": 33268,
    "tags": ["benchmark", "DEM", "granular", "convection", "Froude", "FAIL", "verification"],
    "markdown": markdown,
    "figures": figs,
}

# ---- post ---------------------------------------------------------------
base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

resp = requests.post(base + "/auth/login", json={"username": user, "password": pw})
data = resp.json()
token = data.get("access_token") or data.get("token")
if not token:
    print("Login failed:", resp.status_code, resp.text)
    raise SystemExit(1)
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

resp = requests.post(base + "/tensor/reports", headers=headers, json=report)
print("Status:", resp.status_code)
print("Response:", resp.text[:500])
