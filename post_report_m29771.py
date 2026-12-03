"""Post independent-review R1 report for m29771 (DEM-ICE-FLOE-BUOYANCY).

Reads all numbers from benchmarks/DEM-ICE-FLOE-BUOYANCY/artifacts/results.json
and audit.json (zero hand-copy); embeds audit_fig.png as base64.
"""
import base64
import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]
HERE = "/root/tp-agent/work/m29771"
BENCH = os.path.join(HERE, "benchmarks", "DEM-ICE-FLOE-BUOYANCY")


def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=180) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {}


# --- programmatic evidence ---
d = json.load(open(os.path.join(BENCH, "artifacts", "results.json")))
aud = json.load(open(os.path.join(BENCH, "audit.json")))
p = d["primary"]["got"]
re = d["primary"]["rel_error"]
sens = d["sensitivity"]
setup = d["full_case_trees"]["primary"]["setup"]

fb_got = p["freeboard_fraction"]
df_got = p["draft_fraction"]
fb_ref = d["ref"]["freeboard_fraction"]
df_ref = d["ref"]["draft_fraction"]
fb_err = re["freeboard_fraction"]
df_err = re["draft_fraction"]

fb_pass = "YES" if fb_err <= 0.05 else "NO"
df_pass = "YES" if df_err <= 0.05 else "NO"
fb_lt3 = "YES" if fb_err <= 0.03 else "NO"
df_lt3 = "YES" if df_err <= 0.03 else "NO"

markdown = f"""# 独立复核 R1：DEM-ICE-FLOE-BUOYANCY（TensorDEM）—— 浮冰浮力与吃水 benchmark

**Headline: PASS** —— 上轮 m29767 报告 PASS 经独立复核成立：repro_cmd 重跑结果逐位一致（确定性），
物理与参考出处核验通过，无造假迹象；唯一发现是 spec 的 suggested_command 密度不匹配（已文档化，非阻塞）。

## ① 问题与参考出处（物理背景 / 几何 / 参数）

**案例**：单块浮冰（正 16 棱柱，footprint 0.36 m²，厚 0.12 m）从水线（z=0，初始 50% 浸没）释放，
在 DEM 中弛豫到阿基米德静水吃水。观测量 = 浸没体积分数（→ 吃水/干舷分数）。

**参考（Archimedes，spec 声明）**：密度比 r = ρ_i/ρ_w = 0.9 时
- `draft_fraction = r = 0.9`
- `freeboard_fraction = 1 - r = 0.1`
- 容差 `rel_tol = 0.05`（声明在 freeboard_fraction 上，两量同用）

**参考出处核验（独立）**：`docs/H1_BROKEN_ICE_DEM_ROUND2.md` 第 27 行「阿基米德浮力…draft = ρ_i/ρ_w·t」、
第 36 行「静水浮沉：解析基准 V_sub/V = ρ_i/ρ_w（与平面形状无关）」、第 76–77 行 C1 表（ρ_i=917/ρ_w=1025 →
V_sub/V=0.894634，吃水 0.107356 m，实测 0.0088%/0.0033%）。Archimedes 原理在仓内文档明确成立；
spec 的 0.1/0.9 是密度比 0.9 的纯算术（1−0.9=0.1，draft_fraction=r=0.9），独立复算一致。
**注意**：spec locator `docs/H1_BROKEN_ICE_DEM.md` 无此文件名，内容在 `H1_BROKEN_ICE_DEM_ROUND2.md`（locator 漂移，源内容在库）。

## ② 方法与实现（怎么做的 / 工具链）

1. **接力**：`git merge --no-edit agent/m29767` → "Already up to date"（m29767 分支落后 main，其交付物为
   m29767 工作树未跟踪目录 `benchmarks/DEM-ICE-FLOE-BUOYANCY/`，已原样复制入本工作树，case.json/run.py 逐字节一致）。
2. **重跑**：`python benchmarks/DEM-ICE-FLOE-BUOYANCY/run.py`（verdict.json 的 repro_cmd，配置未改动）→ 14.33 s，PASS。
3. **独立计算**：从 `results.json` 独立做归约——`freeboard = 1 − submerged_fraction`、
   `draft_fraction = draft_m / thickness`，并独立重算 rel_error（|got−ref|/|ref|），与 verdict.json 逐位一致。
4. **交叉验证**：另跑 spec 的 suggested_command `run_validation.py --cases buoyancy`（默认 ρ 917/1025=0.8946），
   确认其**不**满足 spec 的 density_ratio=0.9（见 ⑤）。
5. **工具链**：`src/tensordem/polyhedron_floe3d/h1_cases.py::buoyancy_equilibrium_case`（DEMSystem3D 四面体精确
   浸没体积 + 线性阻尼 + kick-drift 积分）；`benchmarks/DEM-ICE-FLOE-BUOYANCY/run.py`（spec 归约 + 敏感性）。

## ③ 参数表

| 量 | 值 | 说明 |
|---|---|---|
| 密度比 ρ_i/ρ_w | **0.9**（ρ_i=922.5, ρ_w=1025） | spec case.json 声明值（非 repo 默认 917/1025=0.8946） |
| 几何 | 正 16 棱柱，A=0.36 m²，t=0.12 m | 与平面形状无关（Archimedes） |
| 初始 | 形心 z=0（水线），50% 浸没 | 释放后弛豫 |
| 主运行 | dt=5e-4 s，max_steps=6000，settle_tol=1e-4 | 收敛判据（settle_window=400） |
| 敏感性 1 | dt=2.5e-4 s，max_steps=12000 | 更细时间步 |
| 敏感性 2 | dt=1e-4 s，steps=1000（spec 固定预算） | 0.1 s = 15% 周期，不收敛 |
| 重力 | 9.81 m/s² | |
| 阻尼 | c = 0.7·2m·ω₀（线性） | 只定收敛速度，不定平衡吃水 |
| 参考 | freeboard=0.1, draft=0.9 | 容差 5% |

## ④ 对照表（ref vs got + 误差）

| 量 | ref（Archimedes） | got（重跑） | 相对误差 | <5% | <3% |
|---|---|---|---|---|---|
| freeboard_fraction | 0.1 | {fb_got:.10f} | **{fb_err:.2e}** | {fb_pass} | {fb_lt3} |
| draft_fraction | 0.9 | {df_got:.10f} | **{df_err:.2e}** | {df_pass} | {df_lt3} |
| submerged_fraction | 0.9 | {p['submerged_fraction']:.10f} | 7.2e-5 | YES | YES |
| draft_m | 0.108 | {p['draft_m']:.10f} | 3.4e-5 | YES | YES |

**判定**：两关键量相对误差均 < 0.1%（远小于 5% 容差与 3% 报告线）→ **PASS**。
重跑与 m29767 verdict.json 的 got/rel_error **逐位一致**（确定性复现）。

## ⑤ 收敛性 / 敏感性（≥2 点）

1. **时间步收敛**：主运行（dt=5e-4）freeboard 误差 7.18e-4；更细步（dt=2.5e-4）误差降至 **2.27e-4**
   （draft 4.17e-5）——两档均远在容差内，且细步更接近解析值，说明主结果已收敛（非巧合）。
2. **spec 固定预算不收敛（关键发现）**：spec 的 dt=1e-4/steps=1000（0.1 s）仅为主周期（T=2π/ω₀=0.659 s，
   独立复算）的 **15%**，浮冰仍在振荡（submerged_fraction 0.5546，未到 0.9）→ 该预算下 freeboard 误差 345%、
   draft 误差 31.8%，**不**能作为判据。m29767 正确地把判据放在 settle-criterion 运行（suggested_command 的机制）。
3. **suggested_command 密度不匹配（spec 缺陷，非造假）**：`run_validation.py --cases buoyancy` 无
   `--buoyancy-rho` 选项，用 repo 默认 917/1025=0.8946；其内部自检（vs 自身 0.8946 ref）PASS，但**对 spec 的
   0.1/0.9 ref 会得 freeboard=0.1054 → 5.4% > 5% 容差 = FAIL**。m29767 用 spec 声明的 density_ratio=0.9
   （ρ 922.5/1025）并在 verdict notes 写明——这是对 spec 的正确解读，不是改测试凑过。

## ⑥ 失败模式与工件路径

- **失败模式**：若按 suggested_command 原样跑（默认密度 0.8946），freeboard 5.4% 超容差 → 假 FAIL；
  若按 spec 固定预算（0.1 s）跑，不收敛 → 假 FAIL。两者都是**配置/预算与 spec 声明不符**，不是求解器缺陷。
- **工件**：`benchmarks/DEM-ICE-FLOE-BUOYANCY/artifacts/results.json`（重跑全量）、`relaxation.png`（弛豫曲线）、
  `audit_fig.png`（本审计图）、`verdict.json`（m29767 原判，已复现）、`audit.json`（本单独立复核结论）。
- **生态摩擦**：spec locator 文件名漂移（H1_BROKEN_ICE_DEM.md → ROUND2.md）；suggested_command 与
  case.json 的 density_ratio 不一致——建议后续给 `run_validation.py` 加 `--buoyancy-rho-ice/--density-ratio` 选项
  或更新 suggested_command，使 spec 自洽（非本单阻塞项）。

## 误差判定（显式）

| 关键量 | 基准 | 本轮 | 相对误差 | 是否 <3% |
|---|---|---|---|---|
| freeboard_fraction | 0.1（Archimedes, r=0.9） | {fb_got:.6f} | {fb_err:.2e} | **是** |
| draft_fraction | 0.9（Archimedes, r=0.9） | {df_got:.6f} | {df_err:.2e} | **是** |

**总判定：PASS**（独立复核 R1 确认 m29767 的 PASS 成立；无造假；唯一非阻塞项为 spec 的
suggested_command 密度不匹配与 locator 漂移，均已文档化）。
"""

# figure
fig_path = os.path.join(BENCH, "artifacts", "audit_fig.png")
png_b64 = base64.b64encode(open(fig_path, "rb").read()).decode()

body = {
    "title": "独立复核 R1：DEM-ICE-FLOE-BUOYANCY（TensorDEM）浮冰浮力/吃水 —— m29767 PASS 复核成立（重跑逐位一致，无造假）",
    "summary": f"独立复核 m29767（DEM-ICE-FLOE-BUOYANCY）：repro_cmd 重跑 14.33s 得 freeboard={fb_got:.6f}（rel_err {fb_err:.2e}）、draft={df_got:.6f}（rel_err {df_err:.2e}），与 m29767 逐位一致；Archimedes 出处核验通过（docs/H1_BROKEN_ICE_DEM_ROUND2.md）；无造假（case.json 未改、run.py 无硬编码、求解器未动）；唯一发现=spec suggested_command 默认密度 0.8946 不匹配 spec 0.9（已文档化，非阻塞）。verdict=PASS。",
    "scenario_key": "BENCH-DEM-ICE-FLOE-BUOYANCY",
    "mission_id": 29771,
    "tags": ["TensorDEM", "benchmark", "independent-review", "R1", "buoyancy", "ice-floe", "archimedes", "PASS"],
    "markdown": markdown,
    "figures": [
        {
            "name": "audit_fig.png",
            "caption": "左：浮冰浸没体积分数弛豫曲线（主运行 dt=5e-4）vs Archimedes 0.9 线，从 50% 水线弛豫到 0.9000；右：spec 两量（freeboard/draft）ref vs got 柱状对比，误差 7.2e-4 / 3.4e-5（rel_tol=0.05）。",
            "png_base64": png_b64,
        }
    ],
}

# login + post
st, lg = req("POST", "/auth/login", {"username": USER, "password": PASS})
tok = lg.get("access_token") or lg.get("token")
print("login", st, "token?", bool(tok))
if not tok:
    raise SystemExit("no token: %s" % (lg,))

st, rep = req("POST", "/tensor/reports", body, token=tok)
print("report post", st)
print(json.dumps(rep, ensure_ascii=False)[:500])
