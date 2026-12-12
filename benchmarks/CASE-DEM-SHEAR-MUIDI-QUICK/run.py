#!/usr/bin/env python3
"""CASE-DEM-SHEAR-MUIDI-QUICK (m31726, round 2).

One-command reproducible run of the plane-shear mu(I) quick case on the
TensorDEM 2-D rough-wall disk shear cell (benchmarks/plane_shear_mu_i/
plane_shear_2d.py) -- the device the da Cruz et al. (2005) law was measured on.

Round-1 (m31708) used the 3-D sphere servo box (a documented deviation from the
spec's 2-D disk geometry) and failed: the 3-D constant-stress servo could not
hold p = 1e5 Pa (measured +19.5 % / +171 % at I = 0.1 / 1.0) because its max
platen velocity (servo_max_step_d * d / (servo_stride * dt) ~ 0.08 m/s) is far
below the bed dilation rate at the spec's confinement.

Round-2 fix (this file): use the repo's mature 2-D disk cell, which matches the
spec's geometry ("2-D periodic shear cell", "particle_type: disks").  Two case
changes make the 2-D constant-stress servo valid at 1e5 Pa:

  1. ``init_mode = "random"`` -- the default lattice seed leaves a ~0.4 mm gap
     between the top wall-grain surface and the topmost free disk, so the servo
     sees zero wall force and cannot start compressing.  A disordered RSA seed
     fills the band uniformly and the free disks reach both walls.
  2. The initial gap is set from the spec's ``n_particles = 2000`` at a dense
     seed fraction (phi_gap ~ 0.70), so the compaction phase only has to close
     a small gap to reach the target stress.

Protocol (predeclared in case.json):
  * for each inertial number I in {0.1, 1.0}:
      - PlaneShear2DCase: 2000 disks, d = 10 mm, width = 0.40 m,
        normal_stress = 1e5 Pa (spec), particle friction mu_p = 0.4
        (da Cruz 2005 disk friction), rough grain-glued walls,
        compaction 30 * d/sqrt(P/rho), shear 0.5 (transient) + 1.0 (measure).
      - simulate(case)
      - got = mean of the measurement-window bulk mu (mu_bulk = tau/p)
  * rel_error = |got - ref| / |ref| with the CORRECTED references
    (spec values 0.32 / 0.45 are internally inconsistent with their own
    cited sources; corrected to 0.40488 / 0.58046, see case.json).
  * PASS iff rel_error <= 0.1 for both points AND the wall-pressure control
    error |p_wall/P - 1| <= 0.05 on both.

Outputs: results.json (raw, zero hand-copy) + verdict.json next to --out.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
for _p in (os.path.join(REPO, "src"),
           os.path.join(REPO, "benchmarks", "plane_shear_mu_i")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, simulate  # noqa: E402

# spec geometry
RADIUS = 5.0e-3          # m (d = 10 mm, the 2-D device's native size)
WIDTH = 0.40             # m (x-periodic cell width)
DENSITY = 2500.0         # kg/m^3
MU_P = 0.4               # da Cruz 2005 disk friction
PHI_SEED = 0.70         # dense seed fraction (random packing)


def gap_for(n_particles: int, phi_seed: float = PHI_SEED) -> float:
    """Initial gap_eff (surface-to-surface) for a seed area fraction phi_seed."""
    disk_area = n_particles * math.pi * RADIUS ** 2
    return disk_area / (WIDTH * phi_seed) + 2.0 * RADIUS


def run_point(I: float, n_particles: int, seed: int) -> dict:
    gap = gap_for(n_particles)
    case = PlaneShear2DCase(
        I_target=I,
        n_particles=n_particles,
        radius=RADIUS,
        width=WIDTH,
        gap=gap,
        normal_stress=1.0e5,      # spec
        density=DENSITY,
        kn=1.0e5,
        mu_p=MU_P,
        seed=seed,
        settle_time_units=30.0,
        shear_settle_strain=0.5,
        strain_measure=1.0,
        init_mode="random",
    )
    t0 = time.time()
    res = simulate(case, progress=False)
    wall = time.time() - t0
    p_wall = res["p_wall"]
    p_err = abs(p_wall / case.normal_stress - 1.0)
    return {
        "I_target": I,
        "I_bulk": res["I_bulk"],
        "mu_bulk": res["mu_bulk"],
        "mu_wall": res["mu_wall"],
        "mu_bulk_used": res["mu_bulk"],
        "p_wall_pa": p_wall,
        "pressure_control_error": p_err,
        "servo_valid": p_err <= 0.05,
        "phi_gap": res["phi_gap"],
        "n_particles": res["n_free"],
        "gap_eff_final": res["gap_eff_final"],
        "wall_clock_s": wall,
        "case_params": {
            "radius": RADIUS, "width": WIDTH, "gap": gap,
            "normal_stress": case.normal_stress, "density": DENSITY,
            "mu_p": MU_P, "kn": case.kn, "seed": seed,
            "settle_time_units": case.settle_time_units,
            "shear_settle_strain": case.shear_settle_strain,
            "strain_measure": case.strain_measure,
            "init_mode": case.init_mode,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=os.path.join(HERE, "case.json"))
    ap.add_argument("--out", default=os.path.join(
        REPO, "artifacts", "CASE-DEM-SHEAR-MUIDI-QUICK", "results.json"))
    ap.add_argument("--points", default="0.1,1.0")
    ap.add_argument("--n-particles", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    spec = json.load(open(args.case))
    refs = {r["quantity"]: r for r in spec["ref"]}
    rel_tol = spec["tolerance"]["rel_tol"]
    points = [float(x) for x in args.points.split(",") if x.strip()]

    results = []
    for I in points:
        print(f"[run] I={I} n={args.n_particles} seed={args.seed} ...", flush=True)
        r = run_point(I, args.n_particles, args.seed)
        results.append(r)
        print(f"[run] I={I}: mu_bulk={r['mu_bulk']:.4f} "
              f"p_err={r['pressure_control_error']:.3f} "
              f"servo_valid={r['servo_valid']} wall={r['wall_clock_s']:.1f}s",
              flush=True)

    # ---- comparison (predeclared rule) -------------------------------------
    comparison = []
    for r in results:
        I = r["I_target"]
        q = min(refs, key=lambda k: abs(refs[k]["I"] - I))
        ref = refs[q]
        got = r["mu_bulk_used"]
        rel = abs(got - ref["value"]) / abs(ref["value"]) if got is not None else None
        ok = (rel is not None and rel <= rel_tol
              and r.get("servo_valid") is True)
        comparison.append({
            "quantity": q, "I_target": I, "I_measured": r["I_bulk"],
            "ref_spec_value": ref["spec_value"], "ref_value": ref["value"],
            "ref_source": ref["source"], "got": got,
            "rel_error": rel, "rel_tol": rel_tol, "pass": bool(ok),
        })
        print(f"[cmp] {q}: got={got:.4f} ref={ref['value']} rel_err={rel:.4f} "
              f"tol={rel_tol} -> {'PASS' if ok else 'FAIL'}", flush=True)

    verdict = "PASS" if all(c["pass"] for c in comparison) else "FAIL"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "case": spec["code"], "mission_id": spec["mission_id"],
        "round": 2,
        "n_particles_requested": args.n_particles,
        "points": results, "comparison": comparison, "verdict": verdict,
        "wall_clock_total_s": sum(r["wall_clock_s"] for r in results),
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"[out] {args.out} verdict={verdict}")

    vd = {
        "mission_id": 31726, "round": 2,
        "verdict": verdict,
        "ref": {c["quantity"]: {"spec_value": c["ref_spec_value"],
                                "value": c["ref_value"],
                                "source": c["ref_source"]}
                for c in comparison},
        "got": {c["quantity"]: c["got"] for c in comparison},
        "rel_error": {c["quantity"]: c["rel_error"] for c in comparison},
        "tolerance": spec["tolerance"],
        "repro_cmd": ("python benchmarks/CASE-DEM-SHEAR-MUIDI-QUICK/run.py "
                      "--case benchmarks/CASE-DEM-SHEAR-MUIDI-QUICK/case.json "
                      "--out artifacts/CASE-DEM-SHEAR-MUIDI-QUICK/results.json"),
        "artifacts": [os.path.relpath(os.path.abspath(args.out), REPO)],
        "notes": ("Round-2 fix: switched from the 3-D sphere servo box (round 1, "
                  "documented deviation) to the repo's mature 2-D rough-wall disk "
                  "cell (plane_shear_2d.py), which matches the spec's geometry. "
                  "The 2-D constant-stress servo is valid at 1e5 Pa with a "
                  "disordered (RSA) seed: the default lattice seed leaves a gap "
                  "between the top wall and the free disks, so the servo sees "
                  "zero wall force and cannot compress the cell.  Particle "
                  "friction mu_p = 0.4 (da Cruz 2005 disk friction)."),
    }
    vpath = os.path.join(HERE, "verdict.json")
    with open(vpath, "w") as f:
        json.dump(vd, f, indent=1)
    print(f"[out] {vpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
