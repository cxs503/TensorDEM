#!/usr/bin/env python3
"""Quick diagnostic: does the 2-D disk servo hold 1e5 Pa at I=0.1 and I=1.0?

Runs the repo's mature 2-D rough-wall shear cell (plane_shear_2d) at the spec's
confinement (1e5 Pa) with a reduced particle count and short protocol, and
reports the wall-pressure control error and the bulk mu.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "benchmarks", "plane_shear_mu_i")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, simulate  # noqa: E402


def run_point(I: float, n_particles: int, normal_stress: float, seed: int) -> dict:
    case = PlaneShear2DCase(
        I_target=I,
        n_particles=n_particles,
        radius=5.0e-3,
        width=0.40,
        gap=0.30,
        normal_stress=normal_stress,
        density=2500.0,
        kn=1.0e5,
        mu_p=0.4,
        seed=seed,
        settle_time_units=30.0,   # shorter for the diagnostic
        shear_settle_strain=0.5,
        strain_measure=1.0,
    )
    t0 = time.time()
    res = simulate(case, progress=False)
    wall = time.time() - t0
    p_wall = res["p_wall"]
    p_err = abs(p_wall / normal_stress - 1.0)
    return {
        "I_target": I,
        "n_particles": n_particles,
        "normal_stress": normal_stress,
        "p_wall": p_wall,
        "p_err": p_err,
        "mu_bulk": res["mu_bulk"],
        "mu_wall": res["mu_wall"],
        "I_bulk": res["I_bulk"],
        "phi_gap": res["phi_gap"],
        "wall_clock_s": wall,
        "servo_ok": p_err <= 0.05,
    }


def main() -> int:
    out = []
    for I in (0.1, 1.0):
        print(f"[diag] I={I} n=400 P=1e5 ...", flush=True)
        r = run_point(I, 400, 1.0e5, seed=0)
        out.append(r)
        print(f"[diag] I={I}: p_wall={r['p_wall']:.3e} p_err={r['p_err']:.3f} "
              f"mu_bulk={r['mu_bulk']:.4f} I_bulk={r['I_bulk']:.4f} "
              f"servo_ok={r['servo_ok']} wall={r['wall_clock_s']:.1f}s", flush=True)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
