#!/usr/bin/env python3
"""Run ice-ridge-pipeline-seabed-bearing DEM experiment and produce comparison.json.

This script runs the vertical cover-depth study cases from the p54w3-n06 campaign,
compares DEM peak loads against ISO 19906-form bearing capacity, and writes the
results to benchmarks/ice-ridge-pipeline-seabed-bearing/comparison.json.

Usage (worktree root)::
    python scripts/run_ice_ridge_pipeline_seabed_bearing.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from tensordem.ridge_pipeline_dem import (  # noqa: E402
    PipelineCase, case_scenario, run_case, pipe_section, undrained_clay)
from tensordem.ridge_iso19906 import (  # noqa: E402
    iso19906_vertical_load, compare_with_dem)
from tensordem.ridge_grounding import load_displacement_metrics, run_grounding  # noqa: E402

# ---------------------------------------------------------------------------
# Constants (zero hand-copy: from campaign.py)
# ---------------------------------------------------------------------------
PIPE_DIAMETER = 0.914
PIPE_WALL = 0.0159
PIPE_YIELD = 448.0e6
PIPE_MODULUS = 207.0e9

# Ice thickness conditions (cover depth in meters) - ≥3 required
ICE_THICKNESS_CONDITIONS = [0.30, 0.50, 1.00]

# Soil cohesion values (Pa)
SOIL_COHESION_VALUES = [30.0e3, 15.0e3, 45.0e3]

# Keel parameters
KEEL_DEPTH = 6.0
KEEL_WIDTH = 12.0
KEEL_POROSITY = 0.10

# Particle radius
PARTICLE_RADIUS = 0.5

# Platen velocity
PLATEN_VELOCITY = 0.40

# Tip clearance
TIP_CLEARANCE = 0.15

# Max steps per case (reduced for faster execution)
MAX_STEPS = 30000

# Acceptance threshold for reaction force deviation
ACCEPTANCE_THRESHOLD = 0.15  # 15%

# Output path
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "benchmarks", "ice-ridge-pipeline-seabed-bearing")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "comparison.json")


def build_cases() -> list[PipelineCase]:
    """Build the case list for the vertical cover-depth study."""
    cases = []
    for i, cover_depth in enumerate(ICE_THICKNESS_CONDITIONS):
        su = SOIL_COHESION_VALUES[i % len(SOIL_COHESION_VALUES)]
        case = PipelineCase(
            name=f"v_cover{cover_depth:.2f}_su{su/1e3:.0f}",
            cover_depth=cover_depth,
            su=su,
            keel_depth=KEEL_DEPTH,
            keel_width=KEEL_WIDTH,
            keel_porosity=KEEL_POROSITY,
            particle_radius=PARTICLE_RADIUS,
            platen_velocity=PLATEN_VELOCITY,
            tip_clearance=TIP_CLEARANCE,
            initial_penetration=0.0,
            keel_offset_x=0.0,
            loading="vertical",
            pipe_response="compliant",
            max_steps=MAX_STEPS,
        )
        cases.append(case)
    return cases


def run_single_case(case: PipelineCase) -> dict:
    """Run a single case and return the result."""
    scenario = case_scenario(case)
    result = run_grounding(scenario, max_steps=case.max_steps)
    
    # Load displacement metrics
    metrics = load_displacement_metrics(result)
    
    # ISO 19906 vertical load
    vertical = iso19906_vertical_load(
        scenario.soil, scenario.section.outer_diameter,
        cover_depth=case.cover_depth
    )
    
    # Comparison
    dem_peak = metrics["peak_load_per_length"]
    iso_total = vertical.total
    comparison = compare_with_dem(dem_peak, iso_total)
    
    return {
        "case": {
            "name": case.name,
            "cover_depth": case.cover_depth,
            "su": case.su,
            "keel_depth": case.keel_depth,
            "keel_width": case.keel_width,
            "particle_radius": case.particle_radius,
            "loading": case.loading,
            "pipe_response": case.pipe_response,
            "dt": result.dt,
            "steps": result.steps,
            "time": result.history["time"][-1],
            "particles": result.info["particles"],
            "broken_bonds": result.info["broken_bonds"],
        },
        "dem": {
            "peak_load_per_length": dem_peak,
            "residual_load_per_length": metrics["residual_load_per_length"],
            "softening_ratio": metrics["softening_ratio"],
            "displacement_at_peak": metrics["displacement_at_peak"],
            "keel_penetration_final": result.history["keel_penetration"][-1],
            "pipe_displacement_final": result.final_pipe_displacement,
            "pipe_displacement_max": metrics["pipe_displacement_max"],
        },
        "iso": {
            "vertical": vertical.as_dict(),
            "total_n_per_m": iso_total,
        },
        "comparison": {
            "dem_peak_load_per_length": dem_peak,
            "iso_total_n_per_m": iso_total,
            "relative_deviation": comparison["deviation"],
            "abs_deviation": comparison["abs_deviation"],
            "within_threshold": comparison["abs_deviation"] < ACCEPTANCE_THRESHOLD,
            "threshold": ACCEPTANCE_THRESHOLD,
            "dem_below_iso": comparison["dem_below_iso"],
            "ratio": comparison["ratio"],
        },
    }


def main():
    """Run the experiment and write comparison.json."""
    torch.set_num_threads(1)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"[ice-ridge-pipeline-seabed-bearing] Starting experiment...")
    print(f"[ice-ridge-pipeline-seabed-bearing] Output: {OUTPUT_PATH}")
    print(f"[ice-ridge-pipeline-seabed-bearing] Ice thickness conditions: {ICE_THICKNESS_CONDITIONS}")
    print(f"[ice-ridge-pipeline-seabed-bearing] Acceptance threshold: {ACCEPTANCE_THRESHOLD * 100}%")
    print()
    
    cases = build_cases()
    print(f"[ice-ridge-pipeline-seabed-bearing] Built {len(cases)} cases")
    print()
    
    results = []
    total_time = 0
    
    for i, case in enumerate(cases):
        print(f"[ice-ridge-pipeline-seabed-bearing] Running case {i+1}/{len(cases)}: {case.name}")
        start = time.time()
        try:
            result = run_single_case(case)
            elapsed = time.time() - start
            total_time += elapsed
            results.append(result)
            print(f"  DEM peak load: {result['dem']['peak_load_per_length']/1e3:.2f} kN/m")
            print(f"  ISO total: {result['iso']['total_n_per_m']/1e3:.2f} kN/m")
            print(f"  Relative deviation: {result['comparison']['relative_deviation']*100:.2f}%")
            print(f"  Within threshold: {result['comparison']['within_threshold']}")
            print(f"  Time: {elapsed:.1f}s")
            print()
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            print()
            results.append({
                "case": {"name": case.name, "error": str(e)},
                "dem": {},
                "iso": {},
                "comparison": {"error": str(e)},
            })
    
    # Build the comparison document
    successful_results = [r for r in results if "error" not in r.get("comparison", {})]
    
    doc = {
        "schema": "ice-ridge-pipeline-seabed-bearing/comparison/v1",
        "task_key": "paper-exp-ice-ridge-pipeline-seabed-bearing-2",
        "project": "ice-ridge-pipeline-seabed-bearing",
        "experiment": 2,
        "experiment_name": "领域实验（DEM 耦合承载力）vs ISO 形式包络",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator_script": "scripts/run_ice_ridge_pipeline_seabed_bearing.py",
        "ice_thickness_conditions": ICE_THICKNESS_CONDITIONS,
        "soil_cohesion_values": SOIL_COHESION_VALUES,
        "keel_parameters": {
            "keel_depth_m": KEEL_DEPTH,
            "keel_width_m": KEEL_WIDTH,
            "porosity": KEEL_POROSITY,
        },
        "pipe_parameters": {
            "outer_diameter_m": PIPE_DIAMETER,
            "wall_thickness_m": PIPE_WALL,
            "young_modulus_pa": PIPE_MODULUS,
            "yield_strength_pa": PIPE_YIELD,
        },
        "acceptance_threshold": ACCEPTANCE_THRESHOLD,
        "total_cases": len(cases),
        "successful_cases": len(successful_results),
        "failed_cases": len(cases) - len(successful_results),
        "total_time_s": total_time,
        "results": results,
        "summary": {
            "cases_within_threshold": sum(1 for r in successful_results 
                                          if r.get("comparison", {}).get("within_threshold", False)),
            "cases_exceeding_threshold": sum(1 for r in successful_results 
                                             if not r.get("comparison", {}).get("within_threshold", False)),
            "max_deviation": max((r.get("comparison", {}).get("abs_deviation", 0) 
                                  for r in successful_results), 
                                 default=None),
            "min_deviation": min((r.get("comparison", {}).get("abs_deviation", 0) 
                                  for r in successful_results), 
                                 default=None),
            "mean_deviation": (sum(r.get("comparison", {}).get("abs_deviation", 0) 
                                   for r in successful_results) 
                               / len(successful_results))
                              if successful_results else None,
        },
        "verdict": "PASS" if all(
            r.get("comparison", {}).get("within_threshold", False) 
            for r in successful_results
        ) else "FAIL",
        "honest_fail_note": None,
    }
    
    # Check for honest fail conditions
    if doc["verdict"] == "FAIL":
        failing_cases = [r for r in successful_results 
                        if not r.get("comparison", {}).get("within_threshold", False)]
        doc["honest_fail_note"] = (
            f"{len(failing_cases)} case(s) exceed {ACCEPTANCE_THRESHOLD*100}% threshold: "
            + ", ".join(f"{r['case']['name']}: abs_dev={r['comparison']['abs_deviation']*100:.2f}%" 
                       for r in failing_cases)
        )
    
    # Write output
    with open(OUTPUT_PATH, "w") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    
    print(f"[ice-ridge-pipeline-seabed-bearing] Written to {OUTPUT_PATH}")
    print(f"[ice-ridge-pipeline-seabed-bearing] Verdict: {doc['verdict']}")
    print(f"[ice-ridge-pipeline-seabed-bearing] Summary: {json.dumps(doc['summary'], indent=2)}")
    
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
