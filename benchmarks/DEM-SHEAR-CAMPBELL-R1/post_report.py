#!/usr/bin/env python3
"""Build + post the paper-level report for BENCH-DEM-SHEAR-CAMPBELL-R1 (m29762).

Six-section report (owner 2026-10-29): ①case+ref ②method ③numbers (zero
hand-copy) ④figure ⑤caveats ⑥error verdict.  The figure is embedded as
base64; the payload is kept < 250 KB (KNOWN_TRAPS: >250 KB silently fails).
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R1"

# ---- numbers are read from the artifact, never hand-copied ------------------
res = json.loads((ART / "results.json").read_text())
pts = res["points"]
n_raw = res["n_raw"]
rel_err = res["rel_error"]

def fmt(x, n=4):
    return f"{x:.{n}f}" if isinstance(x, float) else str(x)

rows = "\n".join(
    f"| {p['shear_rate']:5.1f} | {p['kappa']:.5f} | {p['tau']:.6f} | "
    f"{p['tau_star']:.6f} | {p['mu_eff']:.4f} | {p['I']:.3f} | "
    f"{p['coordination']:.3f} | {p['kinetic_stress_share']:.4f} | "
    f"{p['max_overlap_ratio']:.4f} | {p['mean_overlap_ratio']:.4f} | "
    f"{'NO' if not p['gates']['all'] else 'YES'} |"
    for p in pts)

markdown = f"""# BENCH-DEM-SHEAR-CAMPBELL-R1 — Bagnold 指数（惯性支）验证：honest-FAIL

## 1 案例介绍（物理背景 / 几何 / 参数）

Campbell (2002, *J. Fluid Mech.* **465**, 261-291, DOI 10.1017/S002211200200109X)
以无量纲刚度 `kappa = k_n/(rho d^3 gdot^2)` 组织颗粒剪切的弹性极限：`kappa >> 1`
为弹性/准静态支（应力由刚度决定、与剪切率无关，`n -> 0`）；`kappa << 1` 为
**惯性（Bagnold）支**，`tau ~ rho d^2 gdot^2`，即剪切率指数 `n = d ln tau/d ln gdot = 2`
（Bagnold 1954）。本单把现有装置最软的一档（`kn = 1`，`kappa = 0.58 .. 2.3e-3`）
以 5 个剪切率直接驱动，测 `n`。

| 量 | 值 | 说明 |
|---|---|---|
| 颗粒 | 2-D 双分散圆盘（d_s=1, d_b=1.4, rho=1 面密度） | 与 case 池同装置 |
| 试样 | N=400, phi=0.8 | 体积分数 |
| 接触 | 线性弹簧-阻尼（restitution 0.7, mu=0.5, kt/kn=0.5） | `tensordem.elastic_limit_shear` |
| 刚度 | **kn=1.0**（最软档） | kappa=0.58..2.3e-3 |
| 剪切 | gdot = 1,2,4,8,16；strain_total=1.4, 平均窗 0.7->1.4 | dt_factor=0.004 |
| 种子 | 20261112 | 确定性 |
| 基准（预声明） | **n = 2**（Bagnold 1954 / Campbell 2002 惯性支） | 容差 15% |

## 2 怎么做的（方法 / 流程 / 关键设置 / 工具链）

复用现有能力 `tensordem.elastic_limit_shear.simulate_plane_shear`（均匀
Lees-Edwards 剪切 + SLLOD + 线性弹簧-阻尼法向 + Coulomb 切向 + 维里应力 +
独立能量审计），不另起炉灶。每个剪切率一个点，5 点共 ~10 s（本地跑，<10 min
不占集群）。

```
python benchmarks/DEM-SHEAR-CAMPBELL-R1/run.py
  |-- 对每个 gdot in [1,2,4,8,16]：ElasticLimitShearCase(kn=1, phi=0.8, ...)
  |-- simulate_plane_shear -> kappa/tau/tau*/mu/I/Z/kinetic_share/overlap/gates
  |-- n_raw = log-log 斜率(tau vs gdot)（全 5 点）
  |-- n_gated = 同上但只取过闸点（>=3 才有效）
  |-- rel_error = |n-2|/2；verdict = PASS iff 过闸且 <=15%
```

**工具链**：`src/tensordem/elastic_limit_shear.py`（既有）；`benchmarks/
DEM-SHEAR-CAMPBELL-R1/run.py`（本单入口）；`make_figure.py`（图）。

## 3 计算结果（数字表，程序化注入零手抄）

| gdot | kappa | tau | tau* | mu_eff | I | Z | 动能应力占比 | max 重叠/d | 平均重叠/d | 过闸 |
|---|---|---|---|---|---|---|---|---|---|---|
{rows}

**主判据**：`n_raw = {fmt(n_raw)}`（全 5 点，未过闸）；`n_gated = None`
（0/5 点过闸，`shear_rate_exponent` 返回 refused）。`rel_error = {fmt(rel_err)}`
（vs 基准 n=2）。

## 4 结果图

三面板（`artifacts/DEM-SHEAR-CAMPBELL-R1/dem_shear_campbell_r1.png`）：
(a) `tau` vs `gdot` 对数坐标——实测为**平线**（n=-0.03），与 Bagnold n=2 参考斜率
（虚线）方向相反；(b) `tau*` vs `kappa`——实测点塌缩到弹性支
`tau* ~ kappa`（beta=1, n=0），即**与基准目标相反的支**；(c) 平均重叠比 vs
`gdot`——全部点高于线性弹簧有效性闸门 0.12。

## 5 注意点（踩过的坑 / 局限 / 适用范围）

1. **kn=1 的软探针落在线性弹簧有效性带之外**：平均重叠 0.19-0.21（>0.12 闸门）、
   最大 0.47-0.50（≈0.50 闸门），接触已到「order d」重叠，线性弹簧力律不再可信。
2. **应力被弹性接触力主导**：动能（碰撞）应力占比 0.08 -> 0.0008（gdot 1->16），
   系统实际在弹性/准静态支（n≈0），不是惯性支——`kappa << 1` 的映射在此装置
   参数下不成立。
3. **与既有结论一致**：case 文档明示「a linear-spring cell only reaches it with
   contact overlaps of order d」；R4 分析 P2=NOT_SUPPORTED（最深有效点 kappa=9 处
   n=0.22，未达 0.5）。本单是同一限制在更软一档的独立复现。
4. **2-D vs Campbell 3-D**：指数是几何不敏感部分（da Cruz 2005），系数支本就
   WITHHELD；本单只判指数。
5. **参考值与容差未动**：n=2 与 15% 均按 case 池原值；这是基准的 honest-FAIL，
   不是求解器修复。

## 6 误差判定（逐项显式回答）

| 关键量 | 基准 | 本轮 | 相对误差 | 是否 <3% |
|---|---|---|---|---|
| Bagnold 指数 n（全 5 点原始） | 2.0（Bagnold 1954 / Campbell 2002） | {fmt(n_raw)} | **{fmt(rel_err*100,1)}%** | **否**（且 >15% 容差） |
| 过闸点数 | >=3 | 0 | -- | **否**（测量无效） |
| 动能应力占比（最深点） | 惯性支应 ~1 | 0.0008 | -- | **否**（弹性主导） |

**总判定：FAIL（honest-FAIL）。** 失败模式=软探针（kn=1）超出线性弹簧有效性
（重叠闸门），测得 n≈0（弹性支）而非 Bagnold n=2；下一步建议=换可容忍大重叠的
接触模型（如 Hertz 非线性 / 压力控制恒压剪切）或提高刚度使动能应力占比主导，
再测惯性支指数。

## 生态摩擦（如实记）

无新摩擦：本单完全复用 `tensordem.elastic_limit_shear` 现有能力，5 点 ~10 s
本地跑通，未触发集群；唯一「摩擦」是既有装置对惯性支的已知不可达（已入
R4 分析，本单独立复现并落盘为基准 FAIL）。
"""

# ---- figure ----------------------------------------------------------------
png = (ART / "dem_shear_campbell_r1.png").read_bytes()
b64 = base64.b64encode(png).decode()

payload = {
    "title": "BENCH-DEM-SHEAR-CAMPBELL-R1 — Bagnold 指数（惯性支）验证：honest-FAIL（kn=1 软探针超线性弹簧有效性带，n≈0 非 n=2）",
    "summary": ("TensorDEM 基准专项 R1：在 kn=1（kappa=0.58..2.3e-3）以 5 剪切率"
                "测 Bagnold 指数，n_raw=-0.03（tau 近常数 0.0389->0.0360），"
                "rel_error vs n=2 为 101%>>15%；0/5 点过重叠闸门（平均重叠 "
                "0.19-0.21>0.12），动能应力占比 0.08->0.0008 弹性主导——"
                "honest-FAIL，与 case 文档及 R4(P2 NOT_SUPPORTED) 一致，"
                "参考值与容差未动。"),
    "scenario_key": "BENCH-DEM-SHEAR-CAMPBELL-R1",
    "mission_id": 29762,
    "tags": ["benchmark", "TensorDEM", "BENCH-DEM-SHEAR-CAMPBELL-R1", "m29762", "honest-fail", "bagnold"],
    "markdown": markdown,
    "figures": [
        {"name": "dem_shear_campbell_r1.png",
         "caption": ("三面板：(a) tau vs gdot 实测平线(n=-0.03) vs Bagnold n=2 参考；"
                     "(b) tau* vs kappa 塌缩到弹性支(beta=1,n=0)；"
                     "(c) 平均重叠比全部高于线性弹簧有效性闸门 0.12"),
         "png_base64": b64},
    ],
}

# ---- post -------------------------------------------------------------------
base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
if not base.endswith("/api/v1"):
    base = base.rstrip("/") + "/api/v1"
login = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                    "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
req = urllib.request.Request(base + "/auth/login", data=login,
                             headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=180) as resp:
    body = json.loads(resp.read())
tok = body.get("access_token") or body.get("token")
if not tok:
    raise SystemExit("no token: " + str(body)[:200])

print(f"payload size: {len(json.dumps(payload).encode())/1024:.1f} KB")
req = urllib.request.Request(base + "/tensor/reports",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json",
                                      "Authorization": "Bearer " + tok}, method="POST")
with urllib.request.urlopen(req, timeout=180) as resp:
    print("report posted:", resp.read().decode()[:300])
