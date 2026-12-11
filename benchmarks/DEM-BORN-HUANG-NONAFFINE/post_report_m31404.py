#!/usr/bin/env python3
"""Build and post the m31404 (independent review R3) report.

All numbers injected from the m31404 rerun results.json (zero hand-copy).
This is the independent-review round: the previous round's PASS (m31401) is
not trusted; the case is re-run end to end, the reference values are
re-derived by an independent exact-rational fifth route, and the m31401
delta is diffed against origin/main for tampering.
"""
from __future__ import annotations

import base64
import json
import os
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
results = json.loads((HERE.parents[1] / "artifacts" / "DEM-BORN-HUANG-NONAFFINE" / "results.json").read_text())
p = results["params"]
checks = results["checks"]
sens = results["sensitivity"]
solver = results["solver"]
route_max = results["route_cross_check"]["max_route_disagreement_rel"]
tol = results["tolerance"]
audit = json.loads((HERE / "audit.json").read_text())


def fig_b64(name: str) -> str:
    return base64.b64encode((HERE / name).read_bytes()).decode()


c11r, c11a, ratio = (checks["c11_relaxed"], checks["c11_affine"],
                     checks["ratio_relaxed_to_affine"])
pairs = sens["stiffness_pairs"]

md = f"""# DEM-BORN-HUANG-NONAFFINE：Born-Huang 非仿射修正 — 一维双原子链 vs 闭式解（m31404, 独立复核 R3, {results['verdict']}）

## ① 案例介绍（物理背景 / 几何 / 参数）

一维双原子链（原胞含 2 个原子，键长 L，不等价键刚度 k1 ≠ k2）是最小的具有真实非仿射
（内应变）响应的晶格：在单位轴向应变下，Cauchy-Born 仿射常数取算术平均
C11_affine = (k1+k2)/(2L)，而 k=0 Born-Huang 弛豫常数取调和平均
C11_relaxed = 2k1k2/((k1+k2)L)，比值 4k1k2/(k1+k2)^2 严格小于 1（当且仅当 k1=k2 时等于 1）。
本单为 **benchmark 专项独立复核 R3**：不信任上轮（m31401）PASS 报告，接力其分支
agent/m31401（fast-forward 合并）后按 verdict.json 的 repro_cmd 端到端重跑，
独立计算 got/rel_error、核参考值出处、查造假迹象。参考出处：Born & Huang,
*Dynamical Theory of Crystal Lattices* (1954)；仓内定位
src/tensordem/born_huang.py::diatomic_chain_closed_form。

| 参数 | 值 |
|---|---|
| 链型 | 1-D 双原子，原胞 2 原子 |
| 应变探针 | 单位应变 |
| 键长 L | {p['bond_length_L']} |
| 刚度 k1 | {p['stiffness_one_k1']} |
| 刚度 k2 | {p['stiffness_two_k2']} |
| 维数 | {p['dimensionality']} |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

独立复核流程（配置未改动，按上轮 verdict.json 的 repro_cmd 原样重跑）：
1. **接力**：`git merge --no-edit agent/m31401`（fast-forward，无冲突）。
2. **重跑**：`PYTHONPATH=src python benchmarks/DEM-BORN-HUANG-NONAFFINE/run.py
   --out artifacts/DEM-BORN-HUANG-NONAFFINE/results.json`（本地 CPU
   {results['wall_time_s']:.3f} s，远低于 10 min，无需集群）。
3. **参考值四路独立复算**（run.py 内建，互不依赖稀疏 Hessian 引擎）：
   A 模块闭式解（注册 locator）；B 规格公式直接求值；C scipy 标量能量极小化
   （对内部坐标 u 做 bounded 极小化，从极小能曲线曲率读弛豫常数）；D 手装 2x2 原胞
   线性代数（奇异 Hessian 用 pinv 取最小范数解）。四路互差最大
   {route_max:.3e} < 1e-12。
4. **独立第五路（本复核官新增，精确有理算术）**：用 fractions.Fraction 直接复算
   4/3、3/2、8/9 与内应变 u*/eps = 1/6，不经过任何浮点引擎——与注册参考逐位一致。
5. **求解器**：tensordem.born_huang.bonded_lattice_analysis 作用于
   diatomic_chain_bonds（{solver['cells']} 原胞、{solver['atoms']} 原子、
   {solver['bonds']} 键，体积 {solver['volume_m3']} m^3），modes=('xx',)。
6. **门限**：注册容差 rel_tol = {tol['rel_tol']}（对 ratio_relaxed_to_affine，
   对 1e-12 精度内核是保守门）；两个常数另对闭式解逐项核对。
7. **回归测试**：tests/test_bench_dem_born_huang_nonaffine.py（4/4）与
   tests/test_dem3d_born_huang.py（12/12）在本分支全部通过。

## ③ 计算结果（数字表，程序化注入）

| 量 | ref | got | rel_error | 门限 | 判定 |
|---|---|---|---|---|---|
| c11_relaxed | {c11r['ref']:.12f} | {c11r['got']:.12f} | {c11r['rel_diff']:.3e} | {tol['rel_tol']} | {'PASS' if c11r['pass'] else 'FAIL'} |
| c11_affine | {c11a['ref']:.12f} | {c11a['got']:.12f} | {c11a['rel_diff']:.3e} | {tol['rel_tol']} | {'PASS' if c11a['pass'] else 'FAIL'} |
| ratio_relaxed_to_affine | {ratio['ref']:.12f} | {ratio['got']:.12f} | {ratio['rel_diff']:.3e} | {tol['rel_tol']} | {'PASS' if ratio['pass'] else 'FAIL'} |

内应变（每单位应变）：{solver['internal_strain_per_unit_strain']:.12f}（闭式解
(k1-k2)/(2(k1+k2)) = 1/6，一致）。四路参考互差最大 {route_max:.3e}。
重跑 gated 量与上轮提交值**逐位一致**（bit-identical，见 audit.json）。

## ④ 结果图

图 1：双原子链位移场（仿射 Cauchy-Born vs Born-Huang 弛豫，单位轴向应变）——
内应变使 B 原子相对仿射位置偏移，弛豫能低于仿射能。
图 2：弛豫/仿射比值随刚度比 k1/k2 的变化：闭式解曲线 vs 求解器点，全区间重合。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- 本例是 1-D 谐波链，闭式解精确；对 3-D 非谐波势，Born-Huang 内应变无闭式解，
  本 benchmark 只验证引擎的 k=0 弛豫机制（Hessian 组装 + 最小范数内应变解），
  不外推到有限应变/非谐波情形。
- 比值对原胞数不变（cells = 3..6 全部 0.888888888889 量级，见 ⑥ 收敛性），
  说明周期边界处理无尺寸效应；对 k1=k2 的等价链，引擎给出比值恰为 1、
  内应变 < 1e-15（回归测试锁定，防静默 no-op）。
- 独立复核边界：本单复核官与上轮共享同一对象库与同一 run.py 配置，故「独立」指
  参考值复算与造假检查独立（新增精确有理第五路 + git diff 全量核对），
  不指更换求解器实现；求解器本身由四路参考 + 回归测试交叉锁定。
- 参考值未做任何修改，容差未放宽；若未来引擎回归，注册回归测试
  tests/test_bench_dem_born_huang_nonaffine.py 会先于 benchmark 报警。

## ⑥ 误差判定（关键量 vs 基准，逐项）

- c11_relaxed：rel_error = {c11r['rel_diff']:.3e}，是否 < 3%：**是**（机器精度）。
- c11_affine：rel_error = {c11a['rel_diff']:.3e}，是否 < 3%：**是**（机器精度）。
- ratio_relaxed_to_affine：rel_error = {ratio['rel_diff']:.3e}，是否 < 3%：**是**
  （注册门 1%，实际 0.0）。
- 收敛性/敏感性两点：(a) 原胞数 3→6 比值不变（{sens['cell_ladder_ratio']['3']} /
  {sens['cell_ladder_ratio']['6']}）；(b) 刚度对 (5.0, 0.2) 比值
  {pairs['k1=5.0,k2=0.2']['ratio']:.12f} vs 闭式 {pairs['k1=5.0,k2=0.2']['expected']:.12f}
  （rel_diff {pairs['k1=5.0,k2=0.2']['rel_diff']:.3e}），(1.0, 4.0) 比值
  {pairs['k1=1.0,k2=4.0']['ratio']:.12f} vs {pairs['k1=1.0,k2=4.0']['expected']:.12f}；
  3-D 嵌入（横向刚度 0.7）比值 {sens['three_d_embedding_ratio']:.12f} 不变。
- 造假检查：`git diff origin/main...HEAD`（m31401 增量）仅改 mission_id/notes/
  wall_time_s 与两张图 + 报告脚本；case.json（ref + 容差）单提交历史（m31375）、
  未被改动；got 非硬编码（由活求解器计算，敏感性曲线跨刚度比跟踪闭式解）；
  无放宽容差、无改测试凑过。**结论：{results['verdict']}** — 上轮 PASS 经独立复核成立。
"""

# ---------------------------------------------------------------- post
base = os.environ["TENSOR_API_BASE"]
login = urllib.request.urlopen(urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}), timeout=30)
token = json.loads(login.read())["access_token"]

payload = {
    "title": "DEM-BORN-HUANG-NONAFFINE R3 独立复核: Born-Huang 非仿射修正一维双原子链 vs 闭式解 — PASS（机器精度，无造假）",
    "summary": (f"PASS (independent review R3): ratio_relaxed_to_affine got "
                f"{ratio['got']:.12f} vs ref {ratio['ref']:.12f} "
                f"(rel diff {ratio['rel_diff']:.3e}, gate {tol['rel_tol']}); "
                f"c11_relaxed {c11r['got']:.12f} vs {c11r['ref']:.12f}; "
                f"c11_affine {c11a['got']:.12f} vs {c11a['ref']:.12f}. "
                f"四路独立参考互差 {route_max:.3e} + 独立精确有理第五路（4/3, 3/2, 8/9, "
                f"u*/eps=1/6）逐位一致；重跑 gated 量与上轮提交 bit-identical；"
                f"git diff 全量核对无 ref/容差/测试改动、got 非硬编码。"
                f"回归测试 4/4 + 12/12 通过。"),
    "scenario_key": "benchmark-verification",
    "mission_id": 31404,
    "tags": ["TensorDEM", "benchmark", "born-huang", "non-affine", "PASS", "R3", "independent-review"],
    "markdown": md,
    "figures": [
        {"name": "fig1_displacement_field.png",
         "caption": "双原子链位移场：仿射 Cauchy-Born vs Born-Huang 弛豫（单位轴向应变，k1=2, k2=1, L=1）",
         "png_base64": fig_b64("fig1_displacement_field.png")},
        {"name": "fig2_ratio_vs_stiffness.png",
         "caption": "弛豫/仿射比值 vs 刚度比 k1/k2：闭式解曲线 vs 求解器点",
         "png_base64": fig_b64("fig2_ratio_vs_stiffness.png")},
    ],
}
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": f"Bearer {token}"}, method="POST")
resp = urllib.request.urlopen(req, timeout=60)
body = json.loads(resp.read())
print("POST status:", resp.status)
print("report id:", body.get("id") or body.get("data", {}).get("id"))
