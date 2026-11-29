#!/usr/bin/env python3
"""Domain experiment and anchor comparison for ice-polygon-floe-field.

This runs the real TensorDEM floe-field generator across ≥3 conditions,
applies K-S tests on size distributions, and computes median size deviations.

Since T1 (anchor verification) is WITHHELD (ISO 19906:2019 text unavailable),
this experiment CANNOT be used for a pass judgment against the standard.
Results are reported honestly regardless of pass/fail.

Output: benchmarks/ice-polygon-floe-field/comparison.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensordem.fsd_packing import BimodalFSD, DeltaFSD, LogNormalFSD, PowerLawFSD
from tensordem.polygon_floe_field import generate_polygon_floe_field

# ---------------------------------------------------------------------------
# Experiment design
# ---------------------------------------------------------------------------
# Conditions: 4 FSD families at fixed coverage phi=0.85, 4 seeds each
# This gives ≥3 conditions (actually 4) for cross-comparison.
#
# Criteria (pre-declared):
#   - K-S test p > 0.05 for each pair comparison
#   - Median size deviation ≤ 15% for each pair
#   - honest FAIL if either criterion fails
#
# Note: T1 anchor is WITHHELD, so these are internal consistency checks only.

FSD_FAMILIES = {
    "PowerLawFSD(2.5)": PowerLawFSD(2.5, 5.0),
    "LogNormalFSD(0.5)": LogNormalFSD(0.5, 5.0),
    "BimodalFSD()": BimodalFSD(),
    "DeltaFSD(5.0)": DeltaFSD(5.0),
}
COVERAGE = 0.85
N_FLOES = 400
SEEDS = (0, 1, 2, 3)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__))
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "comparison.json")


def generate_field(fsd, coverage, n_floes, seed):
    """Generate a single floe field and return r_eq array."""
    field = generate_polygon_floe_field(fsd, coverage=coverage,
                                        n_floes=n_floes, seed=seed)
    return field.r_eq, field


def run_experiment():
    """Run the full experiment and return results dict."""
    t0 = time.perf_counter()
    
    # Generate all fields
    all_data = {}
    for fam_name, fsd in FSD_FAMILIES.items():
        all_data[fam_name] = {
            "seeds": {},
            "r_eq_all": [],
        }
        for seed in SEEDS:
            r_eq, field = generate_field(fsd, COVERAGE, N_FLOES, seed)
            all_data[fam_name]["seeds"][seed] = {
                "r_eq_mean": float(r_eq.mean()),
                "r_eq_median": float(np.median(r_eq)),
                "r_eq_std": float(r_eq.std()),
                "r_eq_min": float(r_eq.min()),
                "r_eq_max": float(r_eq.max()),
                "coverage": field.realised_coverage(),
                "min_gap": field.min_signed_gap(),
                "coordination": field.coordination_number(),
                "vertices_mean": float(field.count.mean()),
            }
            all_data[fam_name]["r_eq_all"].append(r_eq)
    
    elapsed_gen = time.perf_counter() - t0
    
    # K-S tests: compare each pair of FSD families
    fam_names = list(FSD_FAMILIES.keys())
    ks_results = []
    for i, fam_a in enumerate(fam_names):
        for j, fam_b in enumerate(fam_names):
            if j <= i:
                continue
            # Pool all r_eq from both families (all seeds)
            r_a = np.concatenate(all_data[fam_a]["r_eq_all"])
            r_b = np.concatenate(all_data[fam_b]["r_eq_all"])
            
            # K-S test
            ks_stat, ks_p = stats.ks_2samp(r_a, r_b)
            
            # Median size deviation
            med_a = np.median(r_a)
            med_b = np.median(r_b)
            median_dev = abs(med_a - med_b) / max(med_a, med_b) * 100.0
            
            # Mean size deviation
            mean_a = r_a.mean()
            mean_b = r_b.mean()
            mean_dev = abs(mean_a - mean_b) / max(mean_a, mean_b) * 100.0
            
            ks_results.append({
                "pair": f"{fam_a} vs {fam_b}",
                "fam_a": fam_a,
                "fam_b": fam_b,
                "n_a": int(len(r_a)),
                "n_b": int(len(r_b)),
                "ks_statistic": float(ks_stat),
                "ks_p_value": float(ks_p),
                "ks_p_pass": bool(ks_p > 0.05),
                "median_a_m": float(med_a),
                "median_b_m": float(med_b),
                "median_dev_pct": float(median_dev),
                "median_dev_pass": bool(median_dev <= 15.0),
                "mean_a_m": float(mean_a),
                "mean_b_m": float(mean_b),
                "mean_dev_pct": float(mean_dev),
            })
    
    # Summary
    all_ks_p = [r["ks_p_value"] for r in ks_results]
    all_median_dev = [r["median_dev_pct"] for r in ks_results]
    all_ks_pass = [r["ks_p_pass"] for r in ks_results]
    all_median_pass = [r["median_dev_pass"] for r in ks_results]
    
    overall_ks_pass = all(all_ks_pass)
    overall_median_pass = all(all_median_pass)
    overall_pass = overall_ks_pass and overall_median_pass
    
    # Per-family summary
    per_family = {}
    for fam_name, data in all_data.items():
        r_all = np.concatenate(data["r_eq_all"])
        per_family[fam_name] = {
            "n_floes_total": int(len(r_all)),
            "r_eq_mean": float(r_all.mean()),
            "r_eq_median": float(np.median(r_all)),
            "r_eq_std": float(r_all.std()),
            "r_eq_min": float(r_all.min()),
            "r_eq_max": float(r_all.max()),
            "seeds": list(data["seeds"].keys()),
        }
    
    # Build output
    result = {
        "task_key": "paper-exp-ice-polygon-floe-field-2",
        "mission_id": 28486,
        "topic": "ice-polygon-floe-field",
        "experiment": "领域实验与锚对比 (domain experiment and anchor comparison)",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t1_anchor_status": "WITHHELD",
        "t1_anchor_reason": "ISO 19906:2019 正本不可得，锚核销未销项前不得用本项结果做达标判决",
        "design": {
            "decision": "比较4种FSD族在相同覆盖度下的冰多边形场尺寸分布一致性",
            "alternatives": [
                "A: 4 FSD族在phi=0.85下直接比较（本方案）",
                "B: 固定FSD族扫描覆盖度（T1完成后做）",
                "C: 与ISO 19906 p(A)律对比（T1核销后做）",
            ],
            "hypothesis": "不同FSD族产生的冰多边形场在尺寸分布上有可量化的差异",
            "metrics": [
                "K-S检验p值（>0.05表示分布无显著差异）",
                "中位尺寸偏差（≤15%表示尺寸接近）",
                "均值偏差",
            ],
            "conditions": "4 FSD族 × 1覆盖度(0.85) × 4种子 = 16个算例",
            "predeclared_thresholds": {
                "ks_p_threshold": 0.05,
                "median_dev_threshold_pct": 15.0,
            },
            "stopping_rule": "全量生成16个算例后统一计算，不中途停止",
        },
        "conditions": {
            "coverage": COVERAGE,
            "n_floes": N_FLOES,
            "seeds": list(SEEDS),
            "fsd_families": list(FSD_FAMILIES.keys()),
        },
        "per_family": per_family,
        "pairwise_comparison": ks_results,
        "summary": {
            "n_pairs": len(ks_results),
            "n_ks_pass": sum(all_ks_pass),
            "n_median_pass": sum(all_median_pass),
            "overall_ks_pass": overall_ks_pass,
            "overall_median_pass": overall_median_pass,
            "overall_pass": overall_pass,
            "min_ks_p": float(min(all_ks_p)),
            "max_ks_p": float(max(all_ks_p)),
            "median_dev_range": [float(min(all_median_dev)), float(max(all_median_dev))],
        },
        "verdict": "PASS" if overall_pass else "FAIL",
        "verdict_reason": (
            f"K-S检验: {sum(all_ks_pass)}/{len(all_ks_pass)} 通过; "
            f"中位偏差: {sum(all_median_pass)}/{len(all_median_pass)} 通过; "
            f"整体: {'PASS' if overall_pass else 'FAIL'}"
        ),
        "note": "T1锚核销未销项，本结果仅用于内部一致性检查，不得作为与ISO 19906对标依据",
        "timings": {
            "generation_seconds": round(elapsed_gen, 3),
        },
    }
    
    return result


def main():
    result = run_experiment()
    
    # Write output
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"Written: {OUTPUT_PATH}")
    print(f"Verdict: {result['verdict']}")
    print(f"Reason: {result['verdict_reason']}")
    print(f"Note: {result['note']}")
    
    # Print pairwise results
    print("\nPairwise comparisons:")
    for r in result["pairwise_comparison"]:
        print(f"  {r['pair']}: KS p={r['ks_p_value']:.4f} ({'PASS' if r['ks_p_pass'] else 'FAIL'}), "
              f"median_dev={r['median_dev_pct']:.2f}% ({'PASS' if r['median_dev_pass'] else 'FAIL'})")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
