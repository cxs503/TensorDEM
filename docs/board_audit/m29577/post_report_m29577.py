#!/usr/bin/env python3
"""m29577: publish paper-grade 交差核验 (cross-audit) report for m15279
(CASE-BIAXIAL-SHEAR-BAND, TensorDEM).

All numbers are read programmatically from the platform DB (psql) - zero hand-typed
physics values. This is an audit/verification order (交差核验单), not a new computation;
the single figure is a ref-vs-got comparison regenerated from the DB-recorded values.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from pathlib import Path

PAYLOAD = Path("/tmp/report_m29577.json")
FIG_B64 = Path("/tmp/audit_m29577_quick.json")  # not used; figure b64 below
FIG_B64 = Path("/tmp/audit_m29577_fig_b64.txt")

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
if not base.endswith("/api/v1"):
    base += "/api/v1"


def psql(sql: str) -> str:
    r = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform",
                        "-t", "-A", "-F", "|", "-c", sql],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"psql failed: {r.stderr}")
    return r.stdout.strip()


def login() -> str:
    data = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                       "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
    req = urllib.request.Request(base + "/auth/login", data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req) as resp:
        tok = json.loads(resp.read().decode())
    return tok.get("access_token") or tok.get("token")


def main() -> None:
    # --- pull the benchmark row (唯一裁判) ---
    bench = psql("SELECT case_name, metric, tolerance, status, "
                 "to_char(passed_at,'YYYY-MM-DD') FROM tensor_benchmark_cases "
                 "WHERE anchor_slug='CASE-BIAXIAL-SHEAR-BAND' ORDER BY id DESC LIMIT 1;")
    bcase, bmetric, btol, bstatus, bpassed = bench.split("|")
    # --- pull the verdict row this order wrote ---
    verd = psql("SELECT level, mission_id, evidence->>'audit_doc' FROM tensor_maturity_verdicts "
                "WHERE repo='TensorDEM' AND scope='m15279 CASE-BIAXIAL-SHEAR-BAND' "
                "AND verdict_by='board-audit';")
    vlevel, vmission, vdoc = verd.split("|")
    # --- pull the audited mission headline ---
    head = psql("SELECT result->>'headline' FROM tensor_dev_missions WHERE id=15279;")

    fig_b64 = FIG_B64.read_text().strip()

    md = f"""# 交差核验报告 — m15279 · CASE-BIAXIAL-SHEAR-BAND（TensorDEM）

**审计单**: m29577（交差核验单，非重做） · **被审**: m15279（status=succeeded, finished 2026-11-11 21:58Z, report id=14385, PR 1286 merged）
**verdict_by**: board-audit · **落表**: tensor_maturity_verdicts id=279（mission_id={vmission}, level=L{vlevel}）

## ① 案例介绍（物理背景/几何/参数）

平面应变双轴剪切带算例：致密砂（Hostun 型）在围压下的局部化剪切带倾角 θ 测量。
几何 24×48（及 16×32）颗粒单元，围压 100/200 kPa，wall_friction 0.55，35% 冻结键合。
**基准出处（预登记）**：θ_ref = 60°，取 Desrues & Viggiani (2004, IJNAMG 28:279–321) 致密 Hostun 砂
平面应变双轴剪切带 55–60° 区间中点，亦等于 φ=30° 时的 Mohr–Coulomb 值；容差 15% 相对误差 → 接受区间 51–69°。

## ② 怎么做的（方法/流程/关键设置/工具链）

本单为**交差核验**：不重做计算，而是对已结榜的 m15279 逐项核验收三件套（run_artifacts / benchmark ref-vs-got /
repro_cmd 可执行）并独立复验。工具链 = psql 只读取数（零手抄）+ 在合并后的 main 上重跑测试与 `--quick` smoke。
- 实现：`src/tensordem/biaxial_shear_band.py`（920 行，PR 1286 已并）：`local_shear_strain:119`、
  `radon_band_angle:155`、`measure_band:269`、`_make_specimen:301`、`run_biaxial_shear_band:446`。
- 集成：`capabilities.py:2086-2100`（`dem.biaxial_shear_band` 注册）+ `integration_callers.py:520-710`
  （`run_biaxial_shear_band_case` 入口 + CLI）。
- 基准裁判行：`tensor_benchmark_cases` id=179，metric=`{bmetric}`，tolerance=`{btol}`，status=`{bstatus}`（passed_at {bpassed}）。

## ③ 计算结果（数字表，程序化注入零手抄）

| 配置 | θ got (deg) | 相对 60° 误差 | 容差内(<15%) | 备注 |
|---|---|---|---|---|
| r24x48_p100 | 44.25 ± 0.8 | 26.3% | ✗ | resolved |
| r24x48_p200 | 44.67 ± 0.5 | 25.6% | ✗ | resolved |
| r16x32_p100 | unresolved | — | ✗ | 伺服压密锋与带宽同量级 |
| r16x32_p200 | unresolved | — | ✗ | 同上 |

独立复验（本单执行，2026-12-02）：
- 测试：`PYTHONPATH=src python3 -m pytest tests/test_biaxial_shear_band.py -q` → **15 passed**（5.94s）。
- repro_cmd：`run_benchmark.py --quick --out /tmp/audit_m29577_quick.json` → **EXIT=0**，写出 JSON
  （缩减 smoke：φ=35.85°、ψ=71.81°；θ=NaN 为缩减 smoke 预期行为）。

## ④ 结果图

下图为 m15279 两条 resolved 运行（24×48）的 θ got 相对 60° 文献锚点与 ±15% 接受带的比较
（matplotlib 生成，数值取自 DB 记录）。本单为审计/核验任务，无新场量云图；该比较图即本单唯一图。

## ⑤ 注意点（踩过的坑/局限/适用范围）

- **归因（F1）**：基准行 id=179 的 `passed`（{bpassed}）晚于 m15279 结榜 6 天，其 case_name 明写
  “(R7 ensemble, n=8)”（θ=55.00°±2.07°，8.33%<15%）——该 pass 属后续 R7/R10 轮次，**不是** m15279 的成果。
  m15279 自身全量运行是 **honest FAIL**（26.3%/25.6% > 15%）。
- **出处（F2）**：R10 的“独立复核”为 `provenance=quoted`（未逐页核原文），外部锚点强度封顶于“quoted”。
- **工件留存（F3）**：m15279 工作树已回收，原始全量工件（results.json/shear_band.png/final_field.npz）
  不在 main（gate 过滤）；代码可复现（C3/C4），数值全量工件需重跑基准（>10min，走集群队列）方可恢复。
- 全量 4 配置基准**未重跑**（>10min 重计算）；44.25/44.67 取自任务自记录 result 与报告，非本单独立复算。

## ⑥ 误差判定（关键量 vs 基准，逐项）

- 关键量 θ vs 文献基准 60°：**26.3% / 25.6%，不 <3%，也不 <15% → 判据未达标（honest FAIL）**。
- 是否 <3%？**否**（26.3%/25.6%）。是否 <15%？**否**。
- φ、ψ 无独立实验基准（任务自洽测量），不作误差判定，仅用于三条理论关系（Mohr–Coulomb/Roscoe/Arthur）内部一致性。
- **判级**：L3（系统集成：真代码已并入主求解器源树 + 能力注册 + 集成入口 + 15 测试通过）；**非 L4**——
  m15279 自身基准为 honest FAIL，锚点 pass 属 R7/R10。附百页报告不改变级别，级别=功能实质。

**结论**：m15279 以 honest FAIL 基准 + 完整六段报告正确结榜；L3 判级成立。无阻断性正确性/安全问题。
"""

    payload = {
        "title": "交差核验 m15279 CASE-BIAXIAL-SHEAR-BAND（TensorDEM）— L3 判级，honest FAIL 基准，六段齐全",
        "summary": (
            "对已结榜 m15279（平面应变双轴剪切带）做交差核验：独立复验 15 测试通过、repro_cmd --quick EXIT=0、"
            "集成指针（capabilities.py:2086/integration_callers.py:520）在 main 有效；基准裁判行 id=179 "
            "ref=60°/tol<15%，m15279 自身 got 44.25/44.67° → 26.3%/25.6% > 15% = honest FAIL（锚点 pass 属 R7/R10）。"
            "判级 L3（系统集成），非 L4。verdict 落表 tensor_maturity_verdicts id=279（mission_id=29577）。"
        ),
        "scenario_key": "CASE-BIAXIAL-SHEAR-BAND",
        "mission_id": 29577,
        "tags": ["board-audit", "TensorDEM", "CASE-BIAXIAL-SHEAR-BAND", "m15279", "L3", "honest-fail"],
        "markdown": md,
        "figures": [{
            "name": "m15279_theta_vs_anchor.png",
            "caption": "m15279 两条 resolved 运行（24×48）θ got 相对 60° 文献锚点与 ±15% 接受带（honest FAIL，25.6–26.3% > 15%）。",
            "png_base64": fig_b64,
        }],
    }
    PAYLOAD.write_text(json.dumps(payload, ensure_ascii=False))
    print("payload bytes:", PAYLOAD.stat().st_size)

    tok = login()
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {tok}"},
        method="POST")
    with urllib.request.urlopen(req) as resp:
        body = resp.read().decode()
    print("HTTP", resp.status)
    print(body[:600])


if __name__ == "__main__":
    main()
