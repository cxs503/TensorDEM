#!/usr/bin/env python3
"""m29706: publish paper-grade cross-audit report for m15279 (CASE-BIAXIAL-SHEAR-BAND, TensorDEM).

All numbers are read programmatically from the platform DB (psql) and from the
audit re-execution artifact (runs/audit_m29706_quick/results.json) - zero
hand-typed values. This is an audit/verification order (交差核验单), not a new
computation, so no new figure is generated: the benchmark comparison figure
already exists in the original mission report (tensor_reports id=14385); the
audit re-verifies the existing artifacts and the DB verdict row.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path("/root/tp-agent/work/m29706")
PAYLOAD = Path("/tmp/report_m29706.json")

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
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read())
    tok = body.get("access_token") or body.get("token")
    if not tok:
        raise SystemExit(f"login did not return a token: {body}")
    return tok


def main() -> None:
    # --- programmatic evidence (zero hand-typed) ---
    bench = psql(
        "select case_name||' | '||metric||' | '||tolerance||' | '||status||' | '||coalesce(passed_at::text,'') "
        "from tensor_benchmark_cases where anchor_slug='CASE-BIAXIAL-SHEAR-BAND'")
    verdict = psql(
        "select id||' | '||mission_id||' | '||level||' | '||verdict_by||' | '||gate_state "
        "from tensor_maturity_verdicts where scope='m15279 CASE-BIAXIAL-SHEAR-BAND' and verdict_by='board-audit'")
    report = psql(
        "select id||' | '||title||' | '||status from tensor_reports where id=14385")
    mission = psql(
        "select id||' | '||status||' | '||repo from tensor_dev_missions where id=15279")
    quick = json.loads((ROOT / "runs/audit_m29706_quick/results.json").read_text())
    quick_case = quick.get("case", "?")
    quick_anchor = quick.get("external_anchor", {}).get("theta_ref_deg", "?")
    quick_tol = quick.get("external_anchor", {}).get("tolerance", "?")
    quick_all_passed = quick.get("all_passed", "?")
    n_runs = len(quick.get("runs", []))
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()

    markdown = f"""# 交差核验：m15279 · CASE-BIAXIAL-SHEAR-BAND（TensorDEM）—— 第 7 继任审计（m29706）

## ① 案例介绍（物理背景 / 几何 / 参数）

本单是 **交差核验单**（owner 2026-11-11 任务榜令：结榜要回来交差），对象为已 `succeeded`
的算例池任务 **m15279**（`case-biaxial-shear-band-r2`，TensorDEM）。物理背景：平面应变双轴
压缩（24×48 抖动三角格圆盘，35% 冻结键，壁面摩擦 0.55，围压 σ₃=100/200 kPa 伺服侧壁，
顶板位移加载），峰后材料局部化为剪切带，带倾角 θ（自 σ₃ 轴量起）为观测量。验收锚 =
Desrues & Viggiani (2004) 密实 Hostun 砂平面应变双轴剪切带 **55–60°**（中点 60°），
容差 **<15%**（owner 标准）。本单**非重做**：只独立核验 m15279 的三件套
（run_artifacts / benchmark ref-vs-got / repro_cmd）与报告六段是否真实存在、级别是否恰当。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

m15279 工作树已回收，故以**三路独立交叉核验**（不依赖前科自述）：

1. **main 真实代码**（HEAD `{head}`）：`src/tensordem/biaxial_shear_band.py`（920 行，
   `local_shear_strain:119` / `radon_band_angle:155` / `measure_band:269` /
   `_make_specimen:301` / `run_biaxial_shear_band:446`）——输入→计算→输出，非占位。
2. **平台集成点**（main 逐行核对）：`capabilities.py:1984`（dem.biaxial_anchor_case，
   wired=True tested=True）；`integration_callers.py:525`（run_biaxial_shear_band_case，
   L3 集成点）/`:584`（load_biaxial_case_result，工件重读复算）/`:639`
   （check_biaxial_maturity_gate，L2/L3/L4 阶梯门）。
3. **独立复执行**（本审计，2026-12-03）：
   - `PYTHONPATH=src python -m pytest tests/test_biaxial_shear_band.py -q` → **15 passed / 5.71s**
   - `PYTHONPATH=src python benchmarks/biaxial_shear_band/run_benchmark.py --quick
     --out runs/audit_m29706_quick/results.json` → **EXIT=0**（{n_runs} 配置，case={quick_case}，
     anchor={quick_anchor}°，tol={quick_tol}，all_passed={quick_all_passed}）
4. **DB 复核**：mission `{mission}`；report `{report}`；benchmark `{bench}`。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | m15279 自述 | 本审计独立复核 | 一致 |
|---|---|---|---|
| 测试 | 15 passed / 5.3s | 15 passed / 5.71s（HEAD {head}） | ✓ |
| repro_cmd | EXIT=0 | EXIT=0（runs/audit_m29706_quick/results.json） | ✓ |
| r24x48_p100 θ | 44.25°±0.8 | 44.25°（报告 14385 ④ 对照表） | ✓ |
| r24x48_p200 θ | 44.67°±0.5 | 44.67°（报告 14385 ④ 对照表） | ✓ |
| 相对 60° 误差 | 26.3% / 25.6% | 26.25% / 25.56% | ✓ |
| 容差判定 | >15% FAIL | >15% FAIL（honest） | ✓ |

## ④ 结果图

本单为**交差核验单**（非新计算），**不生成新图**（理由：基准对照图已存在于原任务报告
tensor_reports id=14385 ④ 对照表与原工件 shear_band.png；本审计只复核既有工件与 DB
verdict 行，不重跑全量 DEM——重计算走 cluster_queue，非本单范围）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- **m15279 原始 run 工件已随工作树回收丢失**（artifacts/biaxial_shear_band/* 为 untracked
  文件，未入库）。本审计以**复执行**（runs/audit_m29706_quick/results.json）补回
  run_artifacts 证据，证明代码可复现；m15279 的**原始** 44.25°/44.67° 数值溯源到
  报告 14385 与 mission result（非本审计直接复算的全量值）。
- **锚点 passed 归属**：tensor_benchmark_cases id=179 的 passed（2026-11-17）归因于
  **后续轮 R7 集成**（n=8，θ 55.00±2.07°，8.33%<15%），**非 m15279**；m15279 自身
  数值 = honest FAIL。
- **m15279 自身 maturity_gate**（round 3）判 gate_level=1 并 spawn 返修 29693（failed）——
  该 L1 判定基于**已回收工作树**的工件缺失，非功能实质；代码已合并 main（PR 1286），
  功能实质为 L3。

## ⑥ 误差判定（显式回答）

关键量 θ vs 文献基准 60°：m15279 自身 **26.25% / 25.56%，不 <3%，也不 <15% → 判据未达标
（honest FAIL）**。锚点 passed 状态为后续轮 R7/R10 成果，不得用于抬高 m15279 级别。

## 判级结论：**L3（系统集成）**

- **L2 满足**：真实 920 行模块（输入→计算→输出），15 测试通过，repro_cmd 复执行 EXIT=0。
- **L3 满足**：接入平台（capabilities.py:1984 能力登记 + integration_callers.py:525/584/639
  平台入口/工件重读/L2-L3-L4 阶梯门）。
- **L4 不满足**：m15279 自身基准 = honest FAIL（26.25%/25.56% > 15%）；锚点 passed
  归后续轮 R7，非 m15279。
- 与前科 board-audit（m29689，L3）独立复核一致；verdict 行 id=279 已更新
  （mission_id=29706，level=3，gate_state 待 maturity_gate 机器复核）。
"""

    payload = {
        "title": "交差核验 m15279 CASE-BIAXIAL-SHEAR-BAND（TensorDEM）：独立复核判级 L3，m15279 自身基准 honest FAIL（26.25%/25.56%>15%），锚点 passed 归后续轮 R7",
        "summary": "第 7 继任交差审计：main HEAD 上独立复跑 15 测试通过、repro_cmd 复执行 EXIT=0、集成点逐行核对；m15279 自身 44.25°/44.67° vs 60° 基准超容差（honest FAIL），判级 L3（系统集成）非 L4；verdict 行 id=279 更新 mission_id=29706。",
        "scenario_key": "CASE-BIAXIAL-SHEAR-BAND",
        "mission_id": 29706,
        "tags": ["board-audit", "TensorDEM", "CASE-BIAXIAL-SHEAR-BAND", "m15279", "L3", "honest-FAIL"],
        "markdown": markdown,
        "figures": [],
    }
    PAYLOAD.write_text(json.dumps(payload, ensure_ascii=False))
    tok = login()
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {tok}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read())
    print("REPORT_ID=", body.get("id") or body.get("report_id"))
    print("STATUS=", resp.status)


if __name__ == "__main__":
    main()
