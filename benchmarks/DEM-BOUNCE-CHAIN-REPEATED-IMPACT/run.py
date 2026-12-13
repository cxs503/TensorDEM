#!/usr/bin/env python3
"""Benchmark runner for DEM-BOUNCE-CHAIN-REPEATED-IMPACT.

Usage:
    python benchmarks/DEM-BOUNCE-CHAIN-REPEATED-IMPACT/run.py [--output DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

# Add workspace src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensordem.bounce_chain import BounceChainConfig, run_bounce_chain, chain_prediction
from tensordem.restitution import unilateral_restitution


def main():
    parser = argparse.ArgumentParser(description="Run DEM-BOUNCE-CHAIN-REPEATED-IMPACT benchmark")
    parser.add_argument("--output", type=str, default="artifacts/DEM-BOUNCE-CHAIN-REPEATED-IMPACT",
                        help="Output directory for results")
    parser.add_argument("--mission-id", type=str, default="m31962",
                        help="Mission ID recorded in the verdict")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load case spec
    case_path = Path(__file__).parent / "case.json"
    with open(case_path) as f:
        case = json.load(f)

    params = case["params"]
    ref = case["ref"]
    tol = case["tolerance"]["rel_tol"]

    # Build config
    cfg = BounceChainConfig(
        radius=params["radius_m"],
        density=params["density_kg_per_m3"],
        stiffness=params["stiffness_N_per_m"],
        damping=params["damping_Ns_per_m"],
        travel=params["travel_m"],
        impact_speed=params["impact_speed_m_per_s"],
        bounces=params["bounces"],
    )

    # Run simulation
    print(f"Running bounce chain: {cfg.bounces} bounces, v0={cfg.impact_speed} m/s")
    result = run_bounce_chain(cfg)

    # Extract results
    events = result.events
    measured_restitutions = [e.restitution for e in events if e.restitution is not None]
    measured_impact_speeds = [e.impact_speed for e in events]
    measured_rebound_speeds = [e.rebound_speed for e in events]

    # Reference restitution
    e_ref = ref["restitution_per_episode_clipped"]
    e_classical_ref = ref["restitution_classical_reference"]

    # Chain prediction
    v0 = cfg.impact_speed
    predicted_chain = chain_prediction(v0, e_ref, cfg.bounces)
    v6_ref = predicted_chain[-1]  # velocity after 6 bounces

    # Get measured velocity after 6 bounces (rebound speed of the 6th event)
    if len(events) >= cfg.bounces:
        v6_got = events[-1].rebound_speed
    else:
        v6_got = None

    # Calculate errors
    per_episode_errors = []
    for i, e in enumerate(events):
        if e.restitution is not None:
            err = abs(e.restitution - e_ref) / abs(e_ref)
            per_episode_errors.append(err)

    chain_error = None
    if v6_got is not None:
        chain_error = abs(v6_got - v6_ref) / abs(v6_ref)

    # Verdict
    pass_per_episode = all(err <= tol for err in per_episode_errors) if per_episode_errors else False
    pass_chain = chain_error is not None and chain_error <= tol

    verdict = "PASS" if (pass_per_episode and pass_chain) else "FAIL"

    results = {
        "config": {
            "radius_m": cfg.radius,
            "density_kg_per_m3": cfg.density,
            "stiffness_N_per_m": cfg.stiffness,
            "damping_Ns_per_m": cfg.damping,
            "travel_m": cfg.travel,
            "impact_speed_m_per_s": cfg.impact_speed,
            "bounces": cfg.bounces,
            "dt": result.dt,
            "recommended_dt": result.recommended_dt,
            "total_steps": result.steps,
            "total_time": result.total_time,
        },
        "reference": {
            "restitution_per_episode_clipped": e_ref,
            "restitution_classical_reference": e_classical_ref,
            "velocity_after_6_bounces": v6_ref,
        },
        "measured": {
            "per_episode_restitutions": measured_restitutions,
            "velocity_after_6_bounces": v6_got,
            "free_flight_velocity_leak": result.free_flight_velocity_leak,
        },
        "errors": {
            "per_episode_relative_errors": per_episode_errors,
            "chain_relative_error": chain_error,
        },
        "tolerance": tol,
        "verdict": verdict,
    }

    # Write results
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {results_path}")

    # Write verdict
    verdict_data = {
        "mission_id": args.mission_id,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "restitution_per_episode_clipped": e_ref,
            "velocity_after_6_bounces": v6_ref,
            "restitution_classical_reference": e_classical_ref,
        },
        "got": {
            "per_episode_restitutions": measured_restitutions,
            "velocity_after_6_bounces": v6_got,
        },
        "rel_error": {
            "per_episode": per_episode_errors,
            "chain": chain_error,
        },
        "tolerance": {"rel_tol": tol, "quantity": "velocity_after_6_bounces"},
        "repro_cmd": f"python benchmarks/DEM-BOUNCE-CHAIN-REPEATED-IMPACT/run.py --output {args.output}",
        "artifacts": [str(results_path)],
        "notes": f"Verdict: {verdict}. Chain error: {chain_error:.6f} vs tol {tol}. Per-episode max error: {max(per_episode_errors) if per_episode_errors else 'N/A':.6f}."
    }

    verdict_path = output_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict_data, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    # Print summary
    print(f"\n=== Benchmark Summary ===")
    print(f"Verdict: {verdict}")
    print(f"Reference e (clipped): {e_ref}")
    print(f"Measured e (avg): {sum(measured_restitutions)/len(measured_restitutions) if measured_restitutions else 'N/A'}")
    print(f"Reference v6: {v6_ref}")
    print(f"Measured v6: {v6_got}")
    print(f"Chain relative error: {chain_error}")
    print(f"Per-episode relative errors: {per_episode_errors}")
    print(f"Free-flight velocity leak: {result.free_flight_velocity_leak}")

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
