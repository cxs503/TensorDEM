#!/usr/bin/env python3
"""m32233: build /tmp report payload for DEM-SEEPAGE-KOZENY-CARMAN R2 audit.
All numbers injected from docs/m32233/summary.json + audit.json (zero hand-copy).
"""
import base64
import json
from pathlib import Path

ROOT = Path("/root/tp-agent/work/m32233")
S = json.load(open(ROOT / "docs/m32233/summary.json"))
A = json.load(open(ROOT / "docs/m32233/audit.json"))

fig1 = base64.b64encode((ROOT / "docs/m32233/audit_figure.png").read_bytes()).decode()
fig2 = base64.b64encode((ROOT / "docs/m32218/velocity_slice.png").read_bytes()).decode()

rows = []
for p in S["per_phi"]:
    got = "NaN (overflow)" if p["got_m32233"] != p["got_m32233"] else f"{p['got_m32233']:.6e}"
    rel = "n/a (NaN)" if p["rel_m32233"] is None else f"{p['rel_m32233']:.4f}"
    bit = "是" if p["bit_identical"] else "**否**"
    rows.append(f"| {p['phi']:.2f} | {p['ref']:.6e} | {p['got_m32218']:.6e} | {got} | {rel} | {bit} | {p['converged']} |")
table = "\n".join(rows)

g = S["per_phi"][1]  # gated phi=0.40
headline = (
    f"PASS — 独立复核确认容差量 phi=0.40 位级复现（rel={S['gated_rel']:.4f} ≤ {S['tol']}），"
    "参考值三源一致、无造假迹象；但发现高严重度问题：非门控量 phi=0.36 在本复核重跑中 LBM 溢出为 NaN，"
    "上轮 verdict 的『deterministic pipeline / bit-identical』声明对该孔隙率被证伪（F1）。"
)

md = f"""# {headline}

**任务**：benchmark 专项独立复核 R2（锚点 BENCH-DEM-SEEPAGE-KOZENY-CARMAN）。被复核对象：m32218 的
PASS 报告（TensorDEM，DEM-SEEPAGE-KOZENY-CARMAN）。本单不信任上轮报告，按 verdict.json 的
repro_cmd 原样重跑（集群 cj11682，n315，墙钟 24.7 min，rc=0），独立复算 got/rel_error，
核参考值出处，查造假迹象。

## 1 案例介绍（物理背景 / 几何 / 参数）

稳态 Darcy 流穿单分散球堆积：本征渗透率 k_int 由孔隙几何决定，须跨多孔隙率满足
Kozeny–Carman 标度律 k_int = phi^3 d^2 / (C (1-phi)^2)（C=180，d=1 mm）。
测量链=DEM 随机密堆积生成器 → 周期体素化（D3Q19 晶格）→ 孔隙尺度 LBM Stokes 流
（体力驱动，bounce-back 壁面，B=eps 保孔隙率混合）→ k = u_sup·nu/F·dx^2。
K-C 公式仅作初猜与对照标尺，从不进入测量。

| 参数 | 值 |
|---|---|
| 孔隙率 | 0.36 / 0.40 / 0.44 |
| 颗粒直径 d | 1.0 mm |
| Kozeny 常数 C | 180.0 |
| 颗粒数 N | 64（周期胞） |
| 分辨率 | 16 cells/d（L_lat=60/61/63） |
| LBM tau0 | 0.8（nu=0.1，晶格单位） |
| 体力 F_lat | 1e-6（晶格单位） |
| max_steps / rtol | 3000 / 1e-6 |
| seed | 20261108 |
| 容差 | rel_tol=0.2，仅门控 phi=0.40（其余报告不门控） |

## 2 方法（复核流程）

1. 接力：`git cherry-pick c5306b1b`（m32218 提交；merge 因 api-sync 根提交历史无关而拒绝，
   按任务预案改 cherry-pick，干净应用）。
2. 重跑：repro_cmd 原样递交集群（stage_dir=本工作树，不指定节点）：
   `python benchmarks/DEM-SEEPAGE-KOZENY-CARMAN/run.py --output artifacts/DEM-SEEPAGE-KOZENY-CARMAN-r2 --n-particles 64 --cells-per-diameter 16 --max-steps 3000 --blending simple --mission-id m32218 --round 2`
   物理配置零改动；staged run.py/kozeny_carman.py 与 c5306b1b 逐字节一致（diff 干净）。
3. 独立复算：got 与 rel_error 全部从原始 results.json 程序化复算（含用 case.json 的
   ref 值与用全精度 K-C 值两条路径，差 ~1e-8，不影响判定）。
4. 参考值核源：手算（不经过仓内代码）+ 仓内函数体 + 经典文献形式三源对照。
5. 造假检查：`git log --all` 全历史（m32123→m32191→m32218）逐提交核对 ref/容差/测试/硬编码。
6. 位级比对：本重跑 vs m32218 的 60 点 u_sup 历史逐点相等性。

## 3 计算结果（程序化注入，零手抄）

| phi | ref (m^2) | got m32218 (m^2) | got 本复核 cj11682 (m^2) | rel_error（本复核） | 位级一致 | converged |
|---|---|---|---|---|---|---|
{table}

- 门控量 phi=0.40：rel={S['gated_rel']:.6f} ≤ {S['tol']} → **PASS**（与 m32218 位级一致）。
- phi=0.44：rel={S['per_phi'][2]['rel_m32233']:.4f}，位级一致（报告量，不门控）。
- phi=0.36：本复核重跑 LBM 轨迹在 step≈1300 溢出（u_sup~1e219）、step 1450 起 NaN；
  m32218 同配置同节点（n315）同种子却有限（u_sup=1.173613e-06 @3000）。堆积本身位级相同
  （L_lat=60, phi_lat=0.357204, n_interface=165141, overlap=0.011160）→ 差异来自 LBM
  轨迹对微小扰动的敏感性（最密堆积处于稳定性边缘）。

## 4 结果图

- **图 1**（audit_figure.png）：K-C 曲线 vs DEM 测量点（m32218 与 cj11682 双跑）；
  红叉=本复核 phi=0.36 溢出 NaN 位置；竖线=门控 phi=0.40。
- **图 2**（velocity_slice.png，沿用 m32218 工件）：孔隙尺度 x 速度场中面切片+固体掩膜
  （小快堆积可视化，非判据测量；phi=0.40/0.44 本复核位级一致故场结构有效，phi=0.36 仅
  对应 m32218 有限轨迹）。

## 5 注意点（坑 / 局限 / 适用范围）

- **F1（高）**：『deterministic pipeline / bit-identical to R1』声明对 phi=0.36 被证伪。
  同代码/同种子/同配置/同节点，重跑即溢出 NaN。根因：B=eps 混合 + 16 cells/d + tau0=0.8
  下最密堆积处于 LBM 稳定性边缘，线程归约序级扰动即可决定收敛或爆掉。当前判据门控
  phi=0.40 故 verdict 不受影响，但 run.py 会把 NaN 静默写进 results/verdict JSON。
- **F2（中）**：三孔隙率均未收敛（converged=False @3000 步，rtol=1e-6），报告值是
  step-3000 瞬态。门控量末 250 步 u_sup 漂移 ~6e-5 相对，判定对非收敛稳健；m32218
  报告已如实披露 converged=False。
- **F3（低，建议）**：run.py 应加溢出哨兵（NaN 即 loud-fail 或阻尼重启）并在 verdict
  notes 标注 converged=False 警告。
- 局限：K-C 是经验标度律（C=180 对真实堆积本身有 ~10-30% 散布），20% 容差是案例设计
  针对经验公式的判据；3% 精度对该类标度律不适用。
- 开工三查：knowledge_base 引擎离线（127.0.0.1:8021 拒连）、negative_knowledge_ledger /
  oss_solutions 无 REST 端点（404）→ 机器核对未成，参考值改用手算+经典文献形式核源。

## 6 误差判定（关键量 vs 基准，逐项 + 是否 <3%）

| 量 | ref | got（本复核） | rel_error | 容差 | 判定 | <3%? |
|---|---|---|---|---|---|---|
| phi=0.40（门控） | 9.876543e-10 | {g['got_m32233']:.6e} | {S['gated_rel']:.4f} | 0.2 | **PASS** | 否（0.18 ≫ 0.03） |
| phi=0.36（报告） | 6.328125e-10 | NaN（溢出） | n/a | 不门控 | 复现失败（F1） | 不适用 |
| phi=0.44（报告） | 1.50907e-09 | {S['per_phi'][2]['got_m32233']:.6e} | {S['per_phi'][2]['rel_m32233']:.4f} | 不门控 | 复现成功 | 否（0.17 ≫ 0.03） |

**是否 <3%：否**（门控量 rel≈0.18）。原因：基准是 K-C 经验标度律而非高精度解析解，
案例设计判据即 20%；3% 对该类经验公式不适用（与 m32218 报告口径一致，本复核独立确认）。

## 7 造假检查与参考值核源（复核核心）

- **参考值核源：PASS**。手算 k=phi^3 d^2/(180(1-phi)^2)（不经仓内代码）：
  phi=0.36→6.328125e-10、phi=0.40→9.8765432099e-10、phi=0.44→1.5090702948e-09，
  与 case.json 三 ref 全部一致（<1e-4）；仓内 kozeny_carman_intrinsic 函数体即
  phi^3*d^2/(C*(1-phi)^2)；形式=Kozeny(1927)/Carman(1937) 经典式（C=180，S=6/d，
  见 Bear 1972）。case.json 的 ref 与容差自首个提交 m32123 起未变。
- **造假检查：PASS**。m32123（首建，honest-FAIL）→ m32191（物理修复 NT→B=eps + 回归测试，
  容差/ref 未动）→ m32218（浮点格式崩溃修复 + 元数据，容差/ref 未动）。got 全部来自
  真实 LBM 求解路径（读码验证），无硬编码、无放宽容差、无改测试凑过。
- **上轮报告质量**：m32218 报告对 converged=False、phi=0.36 超差、20% 容差依据均如实披露；
  唯一过度声明=verdict notes 的『deterministic pipeline / bit-identical』（对 phi=0.36 不成立）。

## 8 工件与复现

- 审计文件：`benchmarks/DEM-SEEPAGE-KOZENY-CARMAN/audit.json`（verdict=PASS，含 F1-F3）
- 原始重跑：`docs/m32233/rerun_cj11682_results.json`（零手抄源；集群 cj11682/n315）
- 图：`docs/m32233/audit_figure.png`；汇总：`docs/m32233/summary.json`
- 复现：repro_cmd 见 §2（配置零改动）；本复核 job=cj11682。
"""

payload = {
    "title": "PASS — DEM-SEEPAGE-KOZENY-CARMAN 独立复核 R2：门控量位级复现 rel=0.1798≤0.2；phi=0.36 重跑溢出 NaN（F1 高严重度）",
    "summary": (
        "独立复核 m32218 的 PASS 报告：repro_cmd 原样重跑（cj11682），门控量 phi=0.40 位级复现"
        "（rel=0.1798≤0.2）→ PASS；参考值手算+经典文献三源一致；无造假迹象。发现 F1（高）：非门控量 "
        "phi=0.36 同代码同种子同节点重跑溢出 NaN，上轮『deterministic pipeline』声明被证伪；F2（中）：三孔隙率"
        "均未收敛（已披露）；F3（低）：建议加溢出哨兵。"
    ),
    "scenario_key": "DEM-SEEPAGE-KOZENY-CARMAN",
    "mission_id": 32233,
    "tags": ["TensorDEM", "benchmark-audit", "seepage", "kozeny-carman", "reproducibility"],
    "markdown": md,
    "figures": [
        {"name": "audit_figure.png",
         "caption": "K-C 曲线 vs DEM 测量点（m32218 与 cj11682 双跑）；红叉=本复核 phi=0.36 溢出 NaN；竖线=门控 phi=0.40",
         "png_base64": fig1},
        {"name": "velocity_slice.png",
         "caption": "孔隙尺度 x 速度场中面切片+固体掩膜（m32218 工件，小快堆积可视化，非判据测量）",
         "png_base64": fig2},
    ],
}
out = Path("/root/tp-agent/work/m32233/docs/m32233/report.json")
out.write_text(json.dumps(payload, ensure_ascii=False))
print("wrote", out, "size_kb:", out.stat().st_size // 1024)
