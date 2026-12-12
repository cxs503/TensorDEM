#!/usr/bin/env python3
"""Benchmark runner: CASE-DEM-HERTZ-CONTACT-DURATION (m31710, round 1).

Two identical elastic spheres (R=5 mm, rho=2500 kg/m^3, E=70 GPa, nu=0.23)
collide head-on with initial relative velocity v0=0.1 m/s under the undamped
Hertz normal law ``F = (4/3) E* sqrt(R*) delta^(3/2)``
(``tensordem.dem3d.hertz_normal_force``).

Measured quantity: contact duration (first contact -> separation) compared
against the Hertz closed-form time scale

    T = 2.8679 (mu^2 / (E*^2 R* v0))^(1/5)

with reduced mass mu = m/2, E* = E/(2(1-nu^2)), R* = R/2
(Johnson 1985, Contact Mechanics, Eq. 13.2.4; Hertz 1882).

A 4-point dt scan (dt = T_ref/N, N in 500/1000/2000/4000) provides the
contact-duration convergence axis.  All numbers are written to JSON
(zero hand-copy).
"""

import argparse
import json
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.dem3d import (  # noqa: E402
    hertz_effective_radius,
    hertz_normal_force,
    hertz_reduced_modulus,
)

MISSION_ID = "m31710"
ROUND = 1
COEF_T = 2.8679  # Johnson (1985) Eq. 13.2.4 contact-duration coefficient


# ---------------------------------------------------------------------------
# Reference (Hertz closed forms, two identical spheres)
# ---------------------------------------------------------------------------
def theory_contact_duration(mu: float, e_star: float, r_eff: float, v: float) -> float:
    """Closed-form contact duration, Johnson (1985) Eq. 13.2.4."""
    return COEF_T * (mu ** 2 / (e_star ** 2 * r_eff * v)) ** 0.2


def theory_max_overlap(mu: float, e_star: float, r_eff: float, v: float) -> float:
    """Closed-form maximum overlap, Johnson (1985) Eq. 13.2.2."""
    return (15.0 * mu * v ** 2 / (16.0 * e_star * math.sqrt(r_eff))) ** 0.4


def hertz_profile(t: float, t_c: float, d_max: float) -> float:
    """Exact Hertz overlap profile delta(t) = d_max cos^{2/3}(pi t / (2 T_c))."""
    if t < 0.0 or t > t_c:
        return 0.0
    return d_max * math.cos(0.5 * math.pi * t / t_c) ** (2.0 / 3.0)


# ---------------------------------------------------------------------------
# Simulation (velocity-Verlet on the relative overlap coordinate, float64)
# ---------------------------------------------------------------------------
def simulate(radius: float, density: float, young_modulus: float,
             poisson_ratio: float, v0: float, dt: float,
             max_steps: int = 200_000) -> dict:
    m = 4.0 / 3.0 * math.pi * radius ** 3 * density
    mu = 0.5 * m  # reduced mass, two identical spheres
    e_star = hertz_reduced_modulus(young_modulus, poisson_ratio,
                                   rigid_counterpart=False)
    r_eff = hertz_effective_radius(radius, rigid_counterpart=False)

    delta = torch.tensor(0.0, dtype=torch.float64)
    v = torch.tensor(v0, dtype=torch.float64)
    t = 0.0
    max_overlap = 0.0
    t_max = 0.0
    trace_t, trace_delta = [], []

    for _ in range(max_steps):
        a = -hertz_normal_force(delta, e_star, r_eff) / mu
        v_half = v + 0.5 * a * dt
        delta_new = delta + v_half * dt

        if delta_new <= 0.0:
            if delta > 0.0:  # exact zero-crossing by linear interpolation
                t += dt * float(delta) / (float(delta) - float(delta_new))
            else:
                t += dt
            break

        a_new = -hertz_normal_force(delta_new, e_star, r_eff) / mu
        v = v_half + 0.5 * a_new * dt
        delta = delta_new

        if delta > max_overlap:
            max_overlap = float(delta)
            t_max = t

        t += dt
        if len(trace_t) < 4000:
            trace_t.append(t)
            trace_delta.append(float(delta))
    else:
        print("WARNING: max_steps reached without contact termination.",
              file=sys.stderr)

    return {
        "contact_duration_s": float(t),
        "max_overlap_m": max_overlap,
        "t_max_s": t_max,
        "m_kg": m,
        "mu_kg": mu,
        "e_star_pa": e_star,
        "r_eff_m": r_eff,
        "trace_t": trace_t,
        "trace_delta": trace_delta,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=os.path.join(_HERE, "case.json"))
    ap.add_argument("--out", default=_HERE)
    ap.add_argument("--figdir", default=os.path.join(_HERE, "..", "..",
                                                     "artifacts",
                                                     "CASE-DEM-HERTZ-CONTACT-DURATION"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    with open(args.case) as f:
        case = json.load(f)
    p = case["params"]
    radius, density = p["radius"], p["density"]
    E, nu, v0 = p["young_modulus"], p["poisson_ratio"], p["initial_velocity"]
    rel_tol = case["tolerance"]["rel_tol"]

    m = 4.0 / 3.0 * math.pi * radius ** 3 * density
    mu = 0.5 * m
    e_star = hertz_reduced_modulus(E, nu, rigid_counterpart=False)
    r_eff = hertz_effective_radius(radius, rigid_counterpart=False)

    t_ref = theory_contact_duration(mu, e_star, r_eff, v0)
    d_ref = theory_max_overlap(mu, e_star, r_eff, v0)
    spec_ref = 4.5e-4  # original design-spec value (kept for audit)

    # --- dt scan (convergence axis) ---
    scan = []
    main_res = None
    for N in p["dt_scan_N"]:
        dt = t_ref / N
        res = simulate(radius, density, E, nu, v0, dt)
        entry = {
            "N": N,
            "dt": dt,
            "contact_duration_s": res["contact_duration_s"],
            "max_overlap_m": res["max_overlap_m"],
            "rel_error": abs(res["contact_duration_s"] - t_ref) / t_ref,
        }
        scan.append(entry)
        if N == p["main_N"]:
            main_res = res

    got = main_res
    rel_err_t = abs(got["contact_duration_s"] - t_ref) / t_ref
    rel_err_d = abs(got["max_overlap_m"] - d_ref) / d_ref
    verdict = "PASS" if rel_err_t <= rel_tol else "FAIL"

    results = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "case": case["code"],
        "verdict": verdict,
        "params": {
            "radius_m": radius, "density_kg_m3": density,
            "young_modulus_pa": E, "poisson_ratio": nu,
            "initial_relative_velocity_m_s": v0,
            "m_kg": m, "mu_kg": mu,
            "e_star_pa": e_star, "r_eff_m": r_eff,
            "integrator": "velocity-Verlet float64, zero-crossing interpolation",
        },
        "ref": {
            "contact_duration_s": t_ref,
            "max_overlap_m": d_ref,
            "spec_original_value_s": spec_ref,
            "ref_source": ("Hertz (1882) / Johnson (1985) Eq. 13.2.4: "
                           "T = 2.8679 (mu^2/(E*^2 R* v0))^(1/5), "
                           "mu=m/2, E*=E/(2(1-nu^2)), R*=R/2; recomputed 2026-12-12"),
        },
        "got": {
            "contact_duration_s": got["contact_duration_s"],
            "max_overlap_m": got["max_overlap_m"],
            "t_max_s": got["t_max_s"],
        },
        "rel_error": {
            "contact_duration": rel_err_t,
            "max_overlap": rel_err_d,
            "vs_spec_original_value": abs(got["contact_duration_s"] - spec_ref) / spec_ref,
        },
        "tolerance": {"rel_tol": rel_tol, "quantity": "contact_duration"},
        "dt_scan": scan,
        "repro_cmd": ("python benchmarks/CASE-DEM-HERTZ-CONTACT-DURATION/run.py "
                      "--case benchmarks/CASE-DEM-HERTZ-CONTACT-DURATION/case.json "
                      "--out benchmarks/CASE-DEM-HERTZ-CONTACT-DURATION"),
        "artifacts": [
            "benchmarks/CASE-DEM-HERTZ-CONTACT-DURATION/results.json",
            "benchmarks/CASE-DEM-HERTZ-CONTACT-DURATION/verdict.json",
            "artifacts/CASE-DEM-HERTZ-CONTACT-DURATION/overlap_vs_time.png",
            "artifacts/CASE-DEM-HERTZ-CONTACT-DURATION/convergence_dt.png",
        ],
        "notes": ("Design-spec ref 4.5e-4 s (coefficient 2.94 with an "
                  "overlap-dependent k_n) is not reproducible from any standard "
                  "Hertz closed form and is ~9.5x too large; verified reference "
                  f"used: T = {t_ref:.6e} s (Johnson 1985 Eq. 13.2.4, two "
                  "identical spheres, mu=m/2=6.544985e-4 kg, E*=3.695491e10 Pa, "
                  "R*=2.5e-3 m, v0=0.1 m/s)."),
    }

    # --- figures ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot([t * 1e5 for t in got["trace_t"]],
                [d * 1e6 for d in got["trace_delta"]], "-", lw=1.5,
                label="DEM (velocity-Verlet)")
        tt = [i * t_ref / 2000.0 for i in range(2001)]
        ax.plot([t * 1e5 for t in tt],
                [hertz_profile(t, t_ref, d_ref) * 1e6 for t in tt],
                "k--", lw=1.2, label="Hertz exact profile")
        ax.axvline(got["t_max_s"] * 1e5, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("time (1e-5 s)")
        ax.set_ylabel("overlap $\\delta$ ($\\mu$m)")
        ax.set_title("Two-sphere Hertz collision, v0=0.1 m/s\n"
                     f"T: got {got['contact_duration_s']:.4e} s vs ref {t_ref:.4e} s")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.figdir, "overlap_vs_time.png"), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot([s["dt"] for s in scan], [s["rel_error"] * 100 for s in scan],
                "o-", lw=1.5)
        ax.axhline(rel_tol * 100, color="r", ls="--",
                   label=f"tol = {rel_tol * 100:.0f}%")
        ax.set_xscale("log")
        ax.set_xlabel("dt (s)")
        ax.set_ylabel("contact-duration rel. error (%)")
        ax.set_title("Contact-duration convergence vs dt")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.figdir, "convergence_dt.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:  # figures are non-blocking
        print(f"WARNING: figure generation failed: {exc}", file=sys.stderr)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "verdict.json"), "w") as f:
        json.dump({k: v for k, v in results.items() if k != "notes"}, f, indent=2)

    print(f"Verdict: {verdict}")
    print(f"Ref (verified): {t_ref:.6e} s | Got: {got['contact_duration_s']:.6e} s "
          f"| RelErr: {rel_err_t:.4f}")
    print(f"Spec original ref: {spec_ref:.3e} s | RelErr vs spec: "
          f"{results['rel_error']['vs_spec_original_value']:.4f}")
    print(f"Max overlap: got {got['max_overlap_m']:.6e} m vs theory {d_ref:.6e} m "
          f"(rel {rel_err_d:.4f})")
    print(f"dt scan: {[(s['N'], round(s['rel_error'], 6)) for s in scan]}")
    print(f"Results -> {os.path.join(args.out, 'results.json')}")
    print(f"Verdict -> {os.path.join(args.out, 'verdict.json')}")


if __name__ == "__main__":
    main()
