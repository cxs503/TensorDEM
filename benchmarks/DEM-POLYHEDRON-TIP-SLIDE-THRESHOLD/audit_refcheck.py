#!/usr/bin/env python3
"""m30649 independent reference verification for DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD.

Three independent arms, none of which reuses the benchmark's analytic arm:

A. ANALYTIC (from scratch, static equilibrium of a rigid block on an incline):
   - sliding onset:  tan(theta_c)  = mu
   - tipping onset:  tan(theta_tip) = a/h   (centre of pressure reaches the
     downhill edge: s = h*tan(theta) = a)
   Derived by force + moment balance about the centre of mass; written out
   explicitly below and evaluated for every (shape, mu) of the case.

B. NUMERIC (from-scratch 2D rigid-body simulation, independent of
   tensordem): rectangle on an incline with vertex contacts whose centre of
   pressure is free to shift along the bottom face (the physically correct
   limit that the multi-point wall law approximates) + Coulomb friction.
   Measures the sliding onset (tall block, a/h = 2) and the tipping onset
   (flat block, a/h = 0.5) by angle sweep.

C. CONE (solver-level, independent instrumentation): wraps the repository's
   wall contact force call during a short free-block run and checks
   |F_t| <= mu*|F_n| at every step (the tangential_force_cone_ratio reference
   is asserted, not measured, by run.py -- this arm measures it).

Output: /tmp/audit_refcheck.json
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys

import numpy as np

sys.path.insert(0, "src")

G = 9.81
OUT = "/tmp/audit_refcheck.json"


# ---------------------------------------------------------------------------
# A. analytic arm
# ---------------------------------------------------------------------------
def analytic_arm() -> dict:
    shapes = {"cube": (0.005, 0.005), "block_2x1": (0.006, 0.003)}
    mus = [0.4, 0.6]
    rows = []
    for name, (a, h) in shapes.items():
        for mu in mus:
            theta_slide = math.degrees(math.atan(mu))
            theta_tip = math.degrees(math.atan(a / h))
            rows.append({
                "shape": name, "mu": mu,
                "theta_slide_analytic_deg": theta_slide,
                "theta_tip_analytic_deg": theta_tip,
                "mode_at_tip": "tipping precedes sliding"
                if theta_tip < theta_slide else "sliding precedes tipping",
            })
    mu_tip = 2.5
    theta_slide_tip = math.degrees(math.atan(mu_tip))
    g4 = []
    for name, (a, h) in shapes.items():
        theta_tip = math.degrees(math.atan(a / h))
        g4.append({"shape": name, "theta_tip_analytic_deg": theta_tip,
                   "theta_slide_at_mu_tip_deg": theta_slide_tip,
                   "tipping_first": theta_tip < theta_slide_tip})
    return {"rows": rows, "g4_mu_tip": g4,
            "derivation": ("static equilibrium: N = m g cos(t), F_t = m g sin(t); "
                            "moment about CoM: s*N = h*F_t -> s = h tan(t); "
                            "slide when F_t > mu N -> tan(t) = mu; "
                            "tip when s = a -> tan(t) = a/h")}


# ---------------------------------------------------------------------------
# B. independent 2D rigid-body numeric arm
# ---------------------------------------------------------------------------
def _rect_verts(a: float, h: float, x: float, y: float, phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    R = np.array([[c, -s], [s, c]])
    local = np.array([[-a, -h], [a, -h], [a, h], [-a, h]])
    return local @ R.T + np.array([x, y])


def sim2d(a: float, h: float, theta_deg: float, mu: float,
          t_end: float = 0.2, dt: float = 5.0e-6,
          slide_tol: float = 1.0e-5, tip_tol_deg: float = 2.0,
          jitter: float = 1.0e-9) -> dict:
    """From-scratch 2D rigid block on an incline.

    Plane coordinates: x along the plane (downhill +), y normal (up +).
    Gravity = (g sin t, -g cos t).  Vertex contacts: each vertex below the
    plane (y < 0) gets a normal spring-dashpot force at that vertex (the
    centre of pressure is therefore free to shift along the bottom face) and
    a Coulomb friction force opposing the tangential relative velocity.
    """
    th = math.radians(theta_deg)
    gx, gy = G * math.sin(th), -G * math.cos(th)
    m = 1.0
    I = m * ((2 * a) ** 2 + (2 * h) ** 2) / 12.0
    k_n, c_n = 2.0e5, 40.0
    k_t, c_t = 2.0e5, 40.0
    x, y = jitter, h + 1.0e-9
    vx, vy, phi, w = 0.0, 0.0, 0.0, 0.0
    ft_hist = np.zeros(4)
    n_steps = int(round(t_end / dt))
    x0 = x
    max_phi = 0.0
    max_slide = 0.0
    for _ in range(n_steps):
        verts = _rect_verts(a, h, x, y, phi)
        F = np.array([gx, gy]) * m
        tau = 0.0
        for i in range(4):
            if verts[i, 1] < 0.0:
                pen = -verts[i, 1]
                r = verts[i] - np.array([x, y])
                vr = np.array([vx - w * r[1], vy + w * r[0]])
                fn = k_n * pen - c_n * vr[1]
                if fn < 0.0:
                    fn = 0.0
                ft = k_t * ft_hist[i] - c_t * vr[0]
                limit = mu * fn
                if abs(ft) > limit:
                    ft = math.copysign(limit, ft)
                ft_hist[i] = ft / k_t
                F += np.array([ft, fn])
                tau += r[0] * fn - r[1] * ft
            else:
                ft_hist[i] = 0.0
        x += vx * dt
        y += vy * dt
        phi += w * dt
        vx += F[0] / m * dt
        vy += F[1] / m * dt
        w += tau / I * dt
        max_phi = max(max_phi, abs(phi))
        max_slide = max(max_slide, x - x0)
    slide = x - x0
    return {"slide_m": float(slide), "phi_deg": float(math.degrees(phi)),
            "max_phi_deg": float(math.degrees(max_phi)),
            "max_slide_m": float(max_slide),
            "slid": bool(max_slide > slide_tol),
            "tipped": bool(math.degrees(max_phi) > tip_tol_deg)}


def numeric_arm() -> dict:
    a, h, mu = 0.010, 0.005, 0.4          # tall: slide first, atan(0.4)=21.8
    theta_at = math.degrees(math.atan(mu))
    af, hf, mu_f = 0.003, 0.006, 2.5       # flat: tip first, atan(0.5)=26.57
    theta_tip_at = math.degrees(math.atan(af / hf))

    def onset(shape, mu, kind, lo, hi, step=1.0):
        a_, h_ = shape
        prev = False
        bracket = None
        for th in np.arange(lo, hi + 0.5 * step, step):
            r = sim2d(a_, h_, float(th), mu)
            hit = r["slid"] if kind == "slide" else r["tipped"]
            if hit and not prev:
                bracket = (float(th - step), float(th))
            prev = hit
        if bracket is None:
            return None
        b_lo, b_hi = bracket
        for _ in range(4):
            mid = 0.5 * (b_lo + b_hi)
            r = sim2d(a_, h_, mid, mu)
            hit = r["slid"] if kind == "slide" else r["tipped"]
            if hit:
                b_hi = mid
            else:
                b_lo = mid
        return 0.5 * (b_lo + b_hi)

    slide_onset = onset((a, h), mu, "slide", 10.0, 40.0)
    tip_onset = onset((af, hf), mu_f, "tip", 10.0, 60.0)
    return {
        "slide": {"a": a, "h": h, "mu": mu,
                  "analytic_deg": theta_at, "measured_deg": slide_onset,
                  "rel_err": (abs(slide_onset - theta_at) / theta_at
                              if slide_onset else None)},
        "tip": {"a": af, "h": hf, "mu": mu_f,
                "analytic_deg": theta_tip_at, "measured_deg": tip_onset,
                "rel_err": (abs(tip_onset - theta_tip_at) / theta_tip_at
                            if tip_onset else None)},
        "note": ("independent from-scratch 2D rigid body, vertex contacts with "
                 "free centre of pressure + Coulomb cone; dt=5e-6, t=0.2 s"),
    }


# ---------------------------------------------------------------------------
# C. solver cone check (independent instrumentation of the repo solver)
# ---------------------------------------------------------------------------
def cone_arm() -> dict:
    import tensordem.friction_polyhedron as fp
    from tensordem.friction_polyhedron_real_verification import incline_basis

    spec = importlib.util.spec_from_file_location(
        "bench_run", "benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    theta_deg, mu = 30.0, 0.4
    shape = {"name": "cube", "half_width_m": 0.005, "half_height_m": 0.005}
    system, particle, normal = bench.build_case(shape, mu, "multi", False, 0,
                                                theta_deg)
    rec = []
    orig = fp.compute_wall_contact_force

    def wrapper(*args, **kwargs):
        res, contacting = orig(*args, **kwargs)
        if contacting:
            fn = abs(float(res["f_n"]))
            ft = abs(float(res["f_t"]))
            if fn > 1e-12:
                rec.append(ft / (mu * fn))
        return res, contacting

    fp.compute_wall_contact_force = wrapper
    try:
        dt = 1.0e-5
        n_steps = 2000
        for _ in range(n_steps):
            system.step(dt)
    finally:
        fp.compute_wall_contact_force = orig
    worst = max(rec) if rec else None
    return {"ok": bool(worst is not None and worst <= 1.0 + 1e-9),
            "theta_deg": theta_deg, "mu": mu, "n_steps": n_steps,
            "n_contact_steps": len(rec),
            "max_ft_over_mu_fn": worst,
            "cone_ratio_measured": worst}


def main() -> None:
    out = {"analytic": analytic_arm(), "numeric": numeric_arm()}
    try:
        out["cone"] = cone_arm()
    except Exception as e:  # noqa: BLE001
        out["cone"] = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2)[:2500])


if __name__ == "__main__":
    main()
