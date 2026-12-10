#!/usr/bin/env python
"""DEM-COULOMB-INCIPIENT-SLIDE: Coulomb friction cone on an inclined plane.

One sphere (R = 1 mm, rho = 2500 kg/m^3) rests on a rough inclined plane
(wall friction mu = 0.5).  For plane angle theta < theta_c = arctan(mu) the
static (Mindlin) friction holds the sphere at rest; for theta > theta_c the
sphere accelerates downslope.  The benchmark sweeps five inclinations and
classifies each as rest/slide; the measured transition must bracket the
Coulomb value theta_c = arctan(0.5) = 26.565 deg within rel_tol = 5 %.

Reproduce::

    PYTHONPATH=src python benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/run.py \
        --out artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json

Every number in results.json / verdict.json is written by this script
(zero hand-copying).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import numpy as np  # noqa: E402

from tensordem.sphere_pack_dem import (  # noqa: E402
    SpherePack,
    SpherePackConfig,
    SphereWall,
)
from tensordem.superquadric_kernel import ContactMaterial  # noqa: E402


def run_angle(theta_deg: float, radius: float, density: float,
              gravity: np.ndarray, mu_wall: float, material: ContactMaterial,
              settle_time: float, window: float, threshold: float,
              safety_factor: float) -> dict:
    """Simulate one inclination; return the rest/slide classification.

    Wall convention (SphereWall): the particle-free half-space is
    ``n . x >= offset``; the sphere sits on that side with its centre at
    ``n . x = offset + R`` (exactly in contact at t = 0).  The plane normal
    points up-slope-out of the solid, so gravity presses the sphere onto the
    plane and its tangential component drives it downslope.
    """
    th = math.radians(theta_deg)
    nrm = np.array([math.sin(th), 0.0, math.cos(th)])       # plane normal
    downslope = np.array([math.cos(th), 0.0, -math.sin(th)])  # in-plane drive dir
    center = radius * nrm                                    # n . x = +R (contact)

    wall = SphereWall(normal=nrm, offset=0.0, mu=mu_wall, label="inclined_plane")
    config = SpherePackConfig(material=material, gravity=gravity,
                              safety_factor=safety_factor)
    # The benchmark isolates the Coulomb *sliding* cone (reference = arctan(mu)).
    # A free DEM sphere on an incline does NOT stay put below arctan(mu): the
    # contact friction spins it up and it *rolls* (repose set by rolling
    # resistance, not the sliding law -- measured a = (5/7) g sin(theta), the
    # pure-rolling limit).  To test the sliding friction cone the particle must
    # be non-rotating, so we override the moment of inertia to a very large
    # value (omega stays ~ 0; the only tangential mode is sliding).  This is the
    # standard "block on an incline" idealisation behind the Coulomb angle of
    # repose; it does not alter the normal contact or the friction law.
    pack = SpherePack(positions=center[None, :], radii=radius, density=density,
                      walls=[wall], config=config, inertia=1.0)
    dt = pack.dt
    n_total = int(round(settle_time / dt))
    n_win = int(round(window / dt))

    s0 = float(pack.pos[0] @ downslope)
    pack.run(n_total - n_win)
    s_mid = float(pack.pos[0] @ downslope)
    q_mid = float(pack.pos[0] @ nrm)
    pack.run(n_win)
    s_end = float(pack.pos[0] @ downslope)
    q_end = float(pack.pos[0] @ nrm)

    slide_disp = s_end - s_mid          # late-window downslope travel
    total_disp = s_end - s0             # full-settle downslope travel
    sliding = bool(slide_disp > threshold)
    return {
        "theta_deg": theta_deg,
        "dt_s": dt,
        "n_steps": pack.n_steps,
        "s0_m": s0,
        "s_mid_m": s_mid,
        "s_end_m": s_end,
        "slide_disp_m": slide_disp,
        "total_disp_m": total_disp,
        "q_mid_m": q_mid,               # normal coord (contact at +R)
        "q_end_m": q_end,
        "in_contact_end": bool(q_end > radius - 1e-3 * radius),
        "max_penetration_ratio": pack.max_penetration_ratio,
        "sliding": sliding,
        "state": "sliding" if sliding else "rest",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=os.path.join(HERE, "case.json"))
    ap.add_argument("--out", default=os.path.join(
        HERE, "..", "..", "artifacts", "DEM-COULOMB-INCIPIENT-SLIDE",
        "results.json"))
    ap.add_argument("--angles", default=None,
                    help="comma-separated subset of inclinations to run "
                         "(e.g. '20,24'); default = all in case.json")
    args = ap.parse_args()

    with open(args.case) as fh:
        case = json.load(fh)
    p = case["params"]
    mat = case["material"]
    radius = float(p["radius"])
    density = float(p["density"])
    gravity = np.asarray(p["gravity"], dtype=float)
    mu_wall = float(p["wall_friction_mu"])
    settle_time = float(p["settle_time_s"])
    window = float(case["measurement_protocol"]["window_s"])
    threshold = float(p["slide_threshold_m"])
    safety_factor = float(p.get("safety_factor", 0.05))
    if args.angles:
        angles = [float(x) for x in args.angles.split(",") if x.strip()]
    else:
        angles = [float(a) for a in p["inclination_angles_deg"]]
    ref_spec = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])

    material = ContactMaterial(
        e_star=float(mat["e_star"]), g_star=float(mat["g_star"]),
        mu=float(mat["mu"]), mu_rolling=float(mat["mu_rolling"]),
        restitution=float(mat["restitution"]), normal_law=mat["normal_law"])

    # --- reference value, independently re-derived (zero hand-copy) --------
    ref = math.atan(mu_wall) * 180.0 / math.pi
    ref_check = abs(ref - ref_spec) < 5e-3   # spec value 26.565 deg

    t_wall = time.time()
    per_angle = []
    for a in angles:
        r = run_angle(a, radius, density, gravity, mu_wall, material,
                      settle_time, window, threshold, safety_factor)
        r["wall_s"] = round(time.time() - t_wall, 2)
        per_angle.append(r)
        print(json.dumps({k: r[k] for k in
                          ("theta_deg", "state", "slide_disp_m", "total_disp_m",
                           "in_contact_end", "wall_s")}, indent=1), flush=True)

    rest = [r["theta_deg"] for r in per_angle if r["state"] == "rest"]
    slide = [r["theta_deg"] for r in per_angle if r["state"] == "sliding"]
    bracketed = bool(rest and slide and max(rest) < ref < min(slide))
    if rest and slide:
        got = 0.5 * (max(rest) + min(slide))     # midpoint of the bracket
    else:
        got = None
    rel_error = None if got is None else abs(got - ref) / abs(ref)
    verdict = "PASS" if (bracketed and rel_error is not None
                         and rel_error <= rel_tol) else "FAIL"

    results = {
        "code": case["code"],
        "title": case["title"],
        "solver": case["solver"],
        "params": p,
        "material": mat,
        "ref": {
            "quantity": "critical_sliding_angle_deg",
            "value_spec": ref_spec,
            "value_rederived": ref,
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
            "spec_matches_rederived": bool(ref_check),
        },
        "per_angle": per_angle,
        "classification": {
            "rest_angles_deg": rest,
            "sliding_angles_deg": slide,
            "largest_resting_deg": max(rest) if rest else None,
            "smallest_sliding_deg": min(slide) if slide else None,
            "brackets_ref": bracketed,
        },
        "got": {"critical_sliding_angle_deg": got},
        "rel_error": {"critical_sliding_angle_deg": rel_error},
        "tolerance": case["tolerance"],
        "verdict": verdict,
        "provenance": {
            "script": os.path.abspath(__file__),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "wall_s_total": round(time.time() - t_wall, 2),
        },
    }
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    print(json.dumps({"verdict": verdict, "got": got, "ref": ref,
                      "rel_error": rel_error, "bracketed": bracketed,
                      "out": out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
