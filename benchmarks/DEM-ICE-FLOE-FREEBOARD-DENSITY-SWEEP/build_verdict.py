#!/usr/bin/env python3
"""Build verdict.json (mission 35609, round 3) from results.json. Zero hand-copy."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "artifacts", "DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP",
                   "results.json")
res = json.load(open(RES))

ratios = ["0.7", "0.8", "0.9", "0.95"]
keys = [f"ratio_{r}" for r in ratios]
ref = {k: res["ref"]["freeboard_fraction"][k] for k in keys}
got = {k: res["got"][k]["freeboard_fraction_discrete"] for k in keys}
rel = {k: res["rel_error"][k]["discrete"] for k in keys}
max_rel = max(rel.values())
conv = res["convergence_ratio_0.9"]
sc = conv["sphere_cap"]
sc_max = max(r["rel_error"] for r in sc)

verdict = {
    "mission_id": 35609,
    "round": 3,
    "code": res["code"],
    "verdict": res["verdict"],
    "headline": (
        "PASS: the per-particle submerged-volume device (RigidHeaveFloe "
        "finite-volume 'cell' device, 608 locked prismatic material cells for "
        "n_particles=500) meets the 5% freeboard gate at all four density "
        f"ratios, max rel error {max_rel:.2e}. Root cause of the R2 failure "
        "was the legacy sphere-cap cluster: touching-sphere packing fills only "
        "52-56% of the cylinder, the uniform volume correction leaves the "
        "waterplane stiffness wrong, and the layer grid was offset by 8 mm "
        "(40-80% of the freeboard). The cell device partitions the disk "
        "exactly (sum of clipped cell areas = pi R^2) and is exact for a "
        "prismatic body by construction; the sphere-cap device is retained "
        "and reported in the convergence table (its freeboard error is "
        f"layer-alignment dominated: up to {100*sc_max:.1f}% at n=500..20000)."
    ),
    "ref": {
        "freeboard_fraction": ref,
        "unit": "dimensionless (fraction of thickness)",
        "source": res["ref"]["source"],
        "locator": res["ref"]["locator"],
    },
    "got": {"freeboard_fraction_discrete": got},
    "rel_error": {"freeboard_fraction_discrete": rel},
    "tolerance": res["tolerance"],
    "gate": res["gate"],
    "cross_checks": {
        "continuum_closed_form_rel_error": {
            k: res["rel_error"][k]["continuum"] for k in keys},
        "production_time_integrated_rel_error": {
            k: res["rel_error"][k]["production"] for k in keys},
        "discrete_waterplane_stiffness": res["waterplane_stiffness_check"],
        "note": ("Continuum and production cross-checks are tautological for a "
                 "flat disk (their force law is algebraically identical to "
                 "the Archimedes reference). The waterplane stiffness check "
                 "probes dV_sub_particles/dy directly (independent of the "
                 "equilibrium bisection): |dV/dy|/piR^2 = "
                 f"{res['waterplane_stiffness_check']['max_abs_dev']:.1e} +- "
                 "deviation at 5 heights."),
    },
    "convergence_ratio_0.9": conv,
    "implementation": {
        "solver_change": "TensorDEM/models/floe_buoyancy.py: RigidHeaveFloe "
                         "gains volume_model='cell' (default when the layout "
                         "is driven by n_particles): planform grid cells of "
                         "side d = (pi R^2 h / n)^(1/3) clipped exactly to the "
                         "disk (16-pt Gauss-Legendre per breakpoint interval) "
                         "x n_layers horizontal layers partitioning the "
                         "thickness. submerged_volume_particles = sum_i A_i * "
                         "clamp(wl - bottom_i, 0, dy), no volume correction "
                         "(sum A_i dy = V_cyl). Legacy sphere-cap path kept "
                         "as volume_model='sphere_cap' (default when "
                         "particle_radius is passed) with its layer grid "
                         "re-centred on y=0.",
        "regression_test": "tests/test_floe_freeboard_discrete.py (7 cases: "
                           "freeboard at 4 ratios, cell volume/area "
                           "conservation, waterplane stiffness, cell beats "
                           "sphere-cap); all 7 fail on the pre-fix solver and "
                           "pass after.",
        "docs": "docs/m35609/",
    },
    "repro_cmd": ("python benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/"
                  "run.py --out artifacts/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/"
                  "results.json"),
    "artifacts": [
        "benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/case.json",
        "benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/run.py",
        "benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/build_verdict.py",
        "benchmarks/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/verdict.json",
        "artifacts/DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP/results.json",
        "TensorDEM/models/floe_buoyancy.py",
        "tests/test_floe_freeboard_discrete.py",
        "docs/m35609/",
    ],
    "notes": (
        "Interpretation limit: the cell device is exact for a prismatic disk by "
        "construction (every particle cell is a prism and the partition "
        "covers the disk), so the ~1e-9 residual measures the disk-clipped "
        "area quadrature + bisection precision, not a generic 3-D "
        "discretisation error. What it does verify is that the discrete DEM "
        "per-particle submerged-volume path now uses the correct cell geometry "
        "and waterplane, consistent with the mass rho_i * pi R^2 t used by the "
        "rigid-body dynamics. For non-prismatic bodies (e.g. the horizontal "
        "cylinder / sphere floe shapes) the same cell device has a genuine "
        "O(d) shape error and the sphere-cap device remains available. "
        "Reference unchanged (Archimedes, anchored in-repo by "
        "DEM-ICE-FLOE-ARCHIMEDES-SWEEP, m31684 R3); tolerance unchanged "
        "(rel_tol=0.05)."
    ),
}

out = os.path.join(HERE, "verdict.json")
with open(out, "w") as fh:
    json.dump(verdict, fh, indent=2)
print("wrote", out, "verdict=", verdict["verdict"], "max_rel=", max_rel)
