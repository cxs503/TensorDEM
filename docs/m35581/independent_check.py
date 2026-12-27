#!/usr/bin/env python3
"""Independent audit probes for m35581 (review of m35565 benchmark).

Run from the worktree root:
    PYTHONPATH=src:. python docs/m35581/independent_check.py --out docs/m35581/independent_check.json

Probes:
  P1  independent Archimedes reference vs re-run `got` (from /tmp rerun json)
  P2  does the benchmark exercise a DEM time integration? (engine step count)
  P3  discrete per-particle submerged-fraction device (`submerged_volume_particles`)
      with (a) the class's own total_mass and (b) an internally consistent mass
  P4  cluster-volume consistency: sum(particle volumes) / exact cylinder volume
  P5  canonical vs nested package: `src/tensordem` (shipping) vs `TensorDEM/`
"""

import argparse
import json
import os
import sys

import numpy as np


def main(out_path):
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    rerun_path = "/tmp/audit_rerun.json"

    report = {"probes": {}}

    # ---- P1: independent reference vs rerun got -------------------------
    with open(os.path.join(root, "TensorDEM/benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/case.json")) as f:
        case = json.load(f)
    ratios = case["params"]["density_ratio_sweep"]
    t = 0.2
    got = {}
    rel = {}
    if os.path.exists(rerun_path):
        with open(rerun_path) as f:
            rr = json.load(f)
        for r in rr["results"]:
            ratio = r["density_ratio"]
            ref_frac = 1.0 - ratio  # Archimedes: freeboard/thickness = 1 - rho_i/rho_w
            got[str(ratio)] = r["got_freeboard_fraction"]
            rel[str(ratio)] = abs(r["got_freeboard_fraction"] - ref_frac) / ref_frac
    report["probes"]["P1_archimedes_vs_rerun"] = {
        "ratios": ratios,
        "ref_freeboard_fraction": {str(r): 1.0 - r for r in ratios},
        "rerun_got_freeboard_fraction": got,
        "independent_rel_error": rel,
        "all_within_5pct": all(v <= 0.05 for v in rel.values()) if rel else None,
    }

    # ---- P2..P4: run the nested-package model used by the benchmark -----
    sys.path.insert(0, root)
    from TensorDEM.core.engine import DEMEngine  # nested legacy copy
    from TensorDEM.models.floe_buoyancy import RigidHeaveFloe

    engine = DEMEngine(dt=1e-5, damping=0.5, gravity=-9.81, k_n_override=1e8, mu=0.5)
    floe = RigidHeaveFloe(
        engine=engine, R=1.0, h=t, density=0.9 * 1025.0,
        water_density=1025.0, water_level=0.0, particle_radius=0.02,
    )
    p2 = {
        "engine_step_called_by_run_py": False,  # static inspection of run.py: no engine.step()
        "engine_time_s": float(getattr(engine, "time", 0.0)),
        "engine_particles_present": len(engine.particles),
    }
    report["probes"]["P2_dem_integration_exercised"] = p2

    v_exact = float(floe.volume)
    v_particles = float(sum(floe._particle_volumes))
    report["probes"]["P4_cluster_volume_consistency"] = {
        "n_particles_declared_in_case_json": case["params"].get("n_particles"),
        "n_particles_actual_cluster": len(floe.particle_indices),
        "exact_cylinder_volume_m3": v_exact,
        "particle_volume_sum_m3": v_particles,
        "ratio": v_particles / v_exact,
    }

    def bisect(net_fn, lo=-0.5, hi=0.5, n=80):
        for _ in range(n):
            mid = 0.5 * (lo + hi)
            if net_fn(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    p3 = {}
    for ratio in ratios:
        name = f"{ratio:.2f}"
        f = RigidHeaveFloe(
            engine=DEMEngine(dt=1e-5, damping=0.5, gravity=-9.81, k_n_override=1e8, mu=0.5),
            R=1.0, h=t, density=ratio * 1025.0, water_density=1025.0,
            water_level=0.0, particle_radius=0.02,
        )
        # (a) class's own total_mass (density * exact cylinder volume)
        y_a = bisect(lambda y: 1025.0 * 9.81 * f.submerged_volume_particles(y) - f.total_mass * 9.81)
        fb_a = (y_a + t / 2.0) / t
        # (b) internally consistent mass = density * sum(particle volumes)
        m_b = ratio * 1025.0 * v_particles
        y_b = bisect(lambda y: 1025.0 * 9.81 * f.submerged_volume_particles(y) - m_b * 9.81)
        fb_b = (y_b + t / 2.0) / t
        ref_frac = 1.0 - ratio
        p3[name] = {
            "ref_freeboard_fraction": ref_frac,
            "a_class_mass_freeboard_fraction": fb_a,
            "a_rel_error": abs(fb_a - ref_frac) / ref_frac,
            "b_consistent_mass_freeboard_fraction": fb_b,
            "b_rel_error": abs(fb_b - ref_frac) / ref_frac,
        }
    report["probes"]["P3_discrete_particle_device"] = p3

    # ---- P5: canonical vs nested package --------------------------------
    src_path = os.path.join(root, "src/tensordem/floe_buoyancy.py")
    nested_path = os.path.join(root, "TensorDEM/models/floe_buoyancy.py")
    report["probes"]["P5_package_identity"] = {
        "canonical_module_exists": os.path.exists(src_path),
        "nested_module_exists": os.path.exists(nested_path),
        "imported_by_run_py": "TensorDEM.models.floe_buoyancy (nested legacy copy)",
        "benchmark_dir_checked": "TensorDEM/benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP",
        "root_benchmark_dir_exists": os.path.exists(
            os.path.join(root, "benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP")),
    }

    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "independent_check.json"))
    main(ap.parse_args().out)
