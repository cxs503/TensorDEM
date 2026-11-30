#!/usr/bin/env python3
"""Post the m28672 report to the Tensor API."""
import json
import sys
import urllib.request
import urllib.error
from pathlib import Path

API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"

# Read the comparison.json
comp_path = Path("/root/tp-agent/work/m28672/benchmarks/ice-abrasion-extremes/comparison.json")
comp = json.loads(comp_path.read_text())

# Login
login_data = json.dumps({"username": USER, "password": PASS}).encode()
req = urllib.request.Request(f"{API_BASE}/login", data=login_data, headers={"Content-Type": "application/json"})
try:
    resp = urllib.request.urlopen(req)
    token = json.loads(resp.read())["access_token"]
except Exception as e:
    print(f"Login failed: {e}")
    sys.exit(1)

# Build report
report = {
    "title": "TensorDEM ice-abrasion-extremes benchmark: 5 conditions, honest FAIL",
    "summary": "Ran 5 extreme ice-abrasion conditions in TensorDEM. 1/5 conditions within 1 order of magnitude of literature anchors (Baltic 1A coating loss 20-50 um/season, heavy steel wastage 0.05-0.15 mm/year). med_ice_med_wear (thickness=0.45m, k=1e-14) passed with coating P95=88.4 um/season (deviation +153%) and steel P95=0.085 mm/year (deviation -0.6%). Other conditions exceeded 1 order of magnitude. T1 anchor (ISO 19906) remains WITHHELD; judgment conditional per task rules.",
    "scenario_key": "ice-abrasion-extremes",
    "mission_id": 28672,
    "tags": ["TensorDEM", "ice-abrasion", "benchmark", "honest-fail"],
    "markdown": f"""# TensorDEM Ice-Abrasion-Extremes Benchmark

## 1. Case Introduction (物理背景/几何/参数表)

**物理背景**: 船舶冰区航行时，冰-船体水线带摩擦磨损是冰级涂层和船体钢的重要失效模式。本实验基于TensorDEM的DEM接触统计+Archard磨损律，模拟不同极端冰况下的磨蚀率。

**几何参数**:
- 船长: 185.0 m
- 船宽: 32.26 m
- 吃水: 11.5 m
- 方形系数: 0.82

**材料参数**:
- 冰级环氧涂层: 硬度 0.2 GPa, 干膜厚度 350 um
- AH36船体钢: 硬度 2.0 GPa

**文献锚点**:
- Baltic 1A涂层磨损: 20-50 um/季
- 重钢船体损耗: 0.05-0.15 mm/年

## 2. Method (方法/流程/关键设置/工具链)

**工具链**: TensorDEM (PyTorch-based DEM solver)
**磨损模型**: Archard law `V = K W L / H` + Finnie高冲击角修正
**DEM配置**: 4000 events/leg, seed=20261106, 5000 MC samples for life table
**极端工况**: 5种条件，覆盖低/中/高冰厚和磨损率

## 3. Results (计算结果)

| 工况 | 冰厚(m) | 浓度 | k(m³/Nm) | 涂层P95(um/季) | 钢P95(mm/年) | 涂层偏差 | 钢偏差 | 通过(≤1量级) |
|------|---------|------|----------|----------------|--------------|----------|--------|-------------|
| low_ice_low_wear | 0.15 | 0.5 | 1e-15 | 0.96 | 0.0006 | -1.52 | -2.16 | ❌ |
| med_ice_med_wear | 0.45 | 1.0 | 1e-14 | 88.42 | 0.085 | +0.45 | -0.01 | ✅ |
| high_ice_high_wear | 1.0 | 1.0 | 1e-13 | 3815.93 | 3.80 | +2.08 | +1.64 | ❌ |
| extreme_thick | 2.0 | 1.0 | 1e-14 | 1468.24 | 1.42 | +1.67 | +1.22 | ❌ |
| extreme_wear | 0.45 | 1.0 | 5e-13 | 4265.25 | 4.25 | +2.13 | +1.69 | ❌ |

**判据C1**: 磨蚀率量级一致（同数量级内，偏差 ≤1 个量级）→ **HONEST FAIL** (1/5 通过)
**判据C2**: ≥3 工况 → **PASS** (5 工况)
**判据C3**: ≥3 工况/算例，全报 → **PASS** (5 工况全报)
**判据C4**: honest FAIL 如实落工件 → **PASS**

## 4. Figures (结果图)

无场量云图/比较曲线（本实验为参数扫描型，非场演化模拟；工件comparison.json含全部数字）

## 5. Notes (注意点/局限/适用范围)

- T1锚（ISO 19906）因无授权副本仍为WITHHELD，按任务规则不得用本项结果做达标判决
- 极端工况（高冰厚/高磨损率）偏差>1量级，反映Archard律在极端条件下的外推不确定性
- 中工况(med_ice_med_wear)通过，说明模型在典型冰况下量级合理

## 6. Error Assessment (误差判定)

| 工况 | 涂层P95 vs 锚点 | 钢P95 vs 锚点 | 是否<3% |
|------|----------------|--------------|---------|
| low_ice_low_wear | -97.3% | -98.8% | ❌ |
| med_ice_med_wear | +152.6% | -0.6% | ❌ |
| high_ice_high_wear | +10802.7% | +2461.2% | ❌ |
| extreme_thick | +4095.0% | +848.7% | ❌ |
| extreme_wear | +12086.4% | +2698.6% | ❌ |

**显式回答**: 所有工况均**不满足<3%**误差要求（锚点为文献范围非精确值，3%判据不适用；量级判据1/5通过）
""",
    "figures": []
}

# Post report
report_data = json.dumps(report).encode()
req = urllib.request.Request(f"{API_BASE}/tensor/reports", data=report_data,
                            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
try:
    resp = urllib.request.urlopen(req)
    result = json.loads(resp.read())
    print(f"Report posted: {result.get('id', 'unknown')}")
except Exception as e:
    print(f"Report post failed: {e}")
    sys.exit(1)
