#!/usr/bin/env python3
"""Build and post the m30493 R2 audit report (paper-level, six sections)."""
import base64, json, os, urllib.request

CFG = {}
for line in open("/root/tp-agent/agent.env"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1); CFG[k] = v
API = CFG["TENSOR_API_BASE"]
USER, PASS = CFG["TENSOR_AGENT_USER"], CFG["TENSOR_AGENT_PASS"]

def login():
    body = json.dumps({"username": USER, "password": PASS}).encode()
    req = urllib.request.Request(f"{API}/auth/login", data=body,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))["access_token"]

def fig(name, caption, path):
    with open(path, "rb") as f:
        return {"name": name, "caption": caption,
                "png_base64": base64.b64encode(f.read()).decode()}

FIGDIR = "/root/tp-agent/work/m30493/benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/figures"
figures = [
    fig("m30493_ladder_official_vs_rerun",
        "3x3 ladder mu_macro vs mu_p per sigma_n: official m30448 (blue) vs independent rerun cj8252 (orange); "
        "ref=0.38 dashed, 0.36-0.40 band shaded. The rerun's headline (mu_p=0.5, sigma=4000) lands on the "
        "interface-slip branch (mu=0.5) instead of the bulk-mobilised branch (mu=0.384).",
        os.path.join(FIGDIR, "m30493_ladder_official_vs_rerun.png")),
    fig("m30493_headline_mu_vs_sigma",
        "Headline mu_p=0.5: mu_macro vs sigma_n for official and rerun. The two runs diverge by ~30% at "
        "sigma=4000 Pa; the rerun's sigma=8000 point (mu=0.365) is the only one inside the 10% tolerance.",
        os.path.join(FIGDIR, "m30493_headline_mu_vs_sigma.png")),
    fig("m30493_bed_packing_divergence",
        "Bed packing_fraction per ladder point: official (steps=11000) vs rerun (steps=12800). The ~1.2e-5 "
        "packing delta from the non-bit-deterministic gravity-settle is the root cause of the mu_macro swing.",
        os.path.join(FIGDIR, "m30493_bed_packing_divergence.png")),
]

markdown = """# DEM-DIRECT-SHEAR-MU-CALIB 独立复核 R2（m30493）：m30448 PASS 不可复现 → FAIL

## ① 问题与参考值出处
本单为 benchmark 专项独立复核（R2），锚点 `BENCH-DEM-DIRECT-SHEAR-MU-CALIB`。上轮验证单 m30448 报告 PASS（headline mu_p=0.5, sigma_n=4000 Pa 处 mu_macro=0.3840，rel_error=1.06%），本单不信任上轮报告，独立重跑并复核。

**参考值**：mu_macro=0.38（无量纲），带 0.36–0.40，来源为稠密球床准静态有效摩擦——GDR MiDi, Eur. Phys. J. E 14, 341 (2004)；Jop, Forterre & Pouliquen, Nature 441, 727 (2006)。**独立出处核验（PASS）**：仓内 `docs/GAP_DEM_FRICTION_M15159.md`（锚 ref=0.38, 带 0.36–0.40）、`scripts/m15159/study.py`（REF_MU=0.38, REF_BAND=(0.36,0.40)）、`src/tensordem/granular_collapse.py`（JOP_MU_S=0.36）、`src/tensordem/brash_ice_rheology/coefficients.py`（mu_s=0.36, LITERATURE）四处独立文档一致；0.38 为文献带中点。

## ② 方法与实现
- **接力**：`git merge --no-edit agent/m30448`（fast-forward），上轮工作树只读。
- **重跑**：按 m30448 verdict.json 的 repro_cmd 原样执行（配置零改动），经计算递交门提交集群（job cj8252，stage_dir=本工作树，9 核，节点 n315）：`PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run.py --out-dir .../audit_rerun_m30493`。
- **代码一致性**：重跑节点与工作树的 `shear_cell.py`/`case.json`/`run.py` md5 全同（955d6264…/e6122537…/e94ceb44…），确认是同一代码同一配置的独立复现。
- **独立计算**：got 与 rel_error 从重跑 verdict.json 的 got 块程序化注入（零手抄）：`rel_error = |0.49999691857098316/0.38 − 1| = 0.3158`。
- **造假排查**：`git show a3b9e6b9`（m30448 轮次提交）仅改 verdict.json 的 mission_id/rel_error 末位/工件路径/notes，ref 与 tolerance 逐字节未动；`git show 594a51c2`（m30408 修正）只改协议 knot（墙自旋关、剪切上限 1.5）与 run.py 健壮性，未碰 ref/tolerance；`shear_cell.py:823` mu_macro 由实时仿真输出 `tau_s.mean/sig_s.mean` 计算，无硬编码。

## ③ 参数表
| 参数 | 值 | 说明 |
|---|---|---|
| 颗粒 | 球，n=390，r=0.005 m，ρ=2500 kg/m³ | 规格 390 |
| 接触 | kn=1e5 N/m，kt/kn=0.5，e=0.3，μ_p∈{0.3,0.5,0.7} | Cundall-Strack 切向 dashpot |
| 床 | HCP+重力沉降，seed=6107，packing≈0.508–0.509 | 规格 0.508 |
| 剪切 | v=0.05 m/s，σ_n∈{2000,4000,8000} Pa，γ_target=0.4（下限） | 自适应续剪至平稳 |
| 门 | G1 压板接触 / G2 平稳 \|drift\|≤0.15 / G3 非退化 μ/μ_p∉[0.98,1.02] | 规格 |
| 参考 | mu_macro=0.38，rel_tol=10% | 文献锚 |

## ④ 对照表（ref vs got，误差打勾叉）
| 点 | 官方 m30448 got | 独立重跑 cj8252 got | 官方 rel_err | 重跑 rel_err | 官方判定 | 重跑判定 |
|---|---|---|---|---|---|---|
| μ_p=0.5, σ=4000（headline） | **0.3840** | **0.5000** | 1.06% ✅ | **31.6% ❌** | PASS | **FAIL（G3 界面滑移）** |
| μ_p=0.5, σ=8000 | 0.5000 | 0.3654 | 31.6% ❌ | 3.84% ✅ | 退化 | PASS |
| μ_p=0.7, σ=8000 | 0.3630 | 0.3115 | 4.46% ✅ | 18.0% ❌ | PASS | FAIL |
| 其余 6 点 | — | — | 均 >10% 或退化 | 均 >10% 或退化 | — | — |

**关键结论**：官方 PASS 的 headline 点（μ_p=0.5, σ=4000）在独立重跑中给出 mu_macro=0.5000（=μ_p，界面滑移退化，G3 机器拒绝），rel_error=31.6%，**不满足** 10% 容差。两跑在 9 点阶梯上只有 1 点（重跑为 σ=8000）落在容差内，且该点与官方通过点不同——标定面跨平台不稳定。

## ⑤ 收敛性/敏感性（至少两点）
1. **床沉降非位确定性**：`prepare_bed` 的静默判据（v_max<settle_v_tol 连续 5 次）在官方跑停在 steps=11000、重跑停在 steps=12800，packing 差 ~1.2e-5（0.5085253384611398 vs 0.5085375890115003）。该 ~1e-5 初始床差异经非线性接触动力学放大为 headline 处 ~30% 的 mu_macro 摆幅（0.384↔0.5）——headline 落在「体相动员（μ≈0.38）」与「界面滑移（μ=0.5）」两支的锐利分岔上。
2. **平稳性门边缘**：官方 headline 在 γ=0.559 停住（drift=0.1052，恰在 0.15 容差内）；重跑续剪至 γ=0.718（drift=−0.0002，完全平稳）但牵引已跨入界面滑移支。自适应「续剪至平稳」协议不保护界面滑移支，且两跑停点不同。
3. **阶梯级敏感性**：两跑均 5/9 点「可用」，但重跑仅 1/9 点过 10% 容差（官方 2/9），通过点从 (0.5,4000) 移到 (0.5,8000)。

## ⑥ 误差判定与失败模式
- **关键量**：headline mu_macro。官方 0.3840 vs 重跑 0.5000，**跨平台相对差 30.2%**，远大于 3% 判据；重跑 rel_error=31.6% 亦远超 10% 容差。**显式回答：否，不 <3%，且不 <10%**。
- **失败模式**：`fail_stage=reproducibility`，`failure_reason=床沉降非位确定性导致 headline 落入界面滑移退化支（G3），m30448 PASS 不可独立复现`。
- **工件路径**：`benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/audit.json`（本单判定）、`.../audit_rerun_m30493/verdict.json` + `artifacts/mu*.json`（重跑 9 点）、`.../artifacts/mu*.json`（官方 9 点）、`.../figures/m30493_*.png`（3 图）。
- **生态摩擦**：首次提交（cj8247）因未带 stage_dir 在 GitHub main 检出上空跑（rc=0 但无产物），已用 stage_dir 重提（cj8252）修正；run.py 的 MISSION_ID 硬编码为 m30408，重跑 verdict 的 mission_id 字段未随本单更新（不影响判定，但建议后续改为参数注入）。

**结论**：独立复核 **FAIL**。ref_check 与 tamper_check 均 PASS（参考值与完整性无缺陷），FAIL 是**可复现性/稳健性**缺陷：m30448 的 PASS 是官方单次运行的规则内结果，不是跨平台的稳健稳态声明。修复方向：将床沉降步数钉死（或对床 packing 设容差带并在 ≥2 独立平台复验 headline）。
"""

report = {
    "title": "DEM-DIRECT-SHEAR-MU-CALIB 独立复核 R2（m30493）：m30448 PASS 不可复现 → FAIL",
    "summary": "独立重跑（cj8252，同代码同配置）未复现 m30448 的 PASS：headline μ_p=0.5/σ=4000 处 mu_macro=0.5000（界面滑移退化 G3，rel_error=31.6%）vs 官方 0.3840（1.06%）。根因=床重力沉降非位确定性（steps 11000 vs 12800，packing 差 1.2e-5）被非线性动力学放大为 30% 摆幅。ref_check/tamper_check 均 PASS，FAIL 为可复现性缺陷。",
    "scenario_key": "BENCH-DEM-DIRECT-SHEAR-MU-CALIB",
    "mission_id": 30493,
    "tags": ["TensorDEM", "benchmark", "independent-review", "direct-shear", "mu-calibration", "FAIL"],
    "markdown": markdown,
    "figures": figures,
}

tok = login()
body = json.dumps(report).encode()
print("report payload KB:", len(body) / 1024)
req = urllib.request.Request(f"{API}/tensor/reports", data=body,
                             headers={"Authorization": f"Bearer {tok}",
                                      "Content-Type": "application/json"})
try:
    r = urllib.request.urlopen(req, timeout=60)
    print("status", r.status, json.load(r))
except urllib.error.HTTPError as e:
    print("HTTPError", e.code, e.read()[:500])
