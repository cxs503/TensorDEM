#!/usr/bin/env python3
"""Benchmark runner for DEM-HERTZ-CONTACT-DURATION (round 3, m30960).

Simulates a single steel sphere (R = 0.01 m, rho = 7800 kg/m^3) colliding
with a rigid wall at v = 1 m/s under the *undamped* Hertz normal law
``F = (4/3) E* sqrt(R*) delta^(3/2)`` (``tensordem.dem3d.hertz_normal_force``).

Measured quantity: contact duration (overlap 0 -> max -> 0) compared against
the Hertz closed-form time scale ``T_c = 2.87 (m^2 / (E*^2 R v))^(1/5)``
(Johnson 1985, Contact Mechanics; Landau & Lifshitz, Theory of Elasticity).

A 3-point dt scan (5e-7 / 1e-6 / 2e-6 s) is included as the contact-duration
convergence axis.  All numbers are written to JSON (zero hand-copy).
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

from tensordem.dem3d import (
    hertz_effective_radius,
    hertz_normal_force,
    hertz_reduced_modulus,
)

MISSION_ID = "m30960"
ROUND = 3


# ---------------------------------------------------------------------------
# Reference (Hertz closed form)
# ---------------------------------------------------------------------------
def hertz_contact_duration_theory(m: float, e_star: float, r_eff: float, v: float) -> float:
    """Closed-form contact duration, Johnson (1985) Eq. 13.2.4."""
    return 2.87 * (m ** 2 / (e_star ** 2 * r_eff * v)) ** 0.2


def hertz_max_overlap_theory(m: float, e_star: float, r_eff: float, v: float) -> float:
    """Closed-form maximum overlap ``delta_max = (15 m v^2 / (16 E* sqrt(R*)))^(2/5)``."""
    return (15.0 / 16.0 * m * v ** 2 / (e_star * math.sqrt(r_eff))) ** 0.4


# ---------------------------------------------------------------------------
# Simulation (Velocity-Verlet, undamped Hertz)
# ---------------------------------------------------------------------------
def simulate_hertz_collision(
    radius: float,
    density: float,
    young_modulus: float,
    poisson_ratio: float,
    impact_velocity: float,
    dt: float,
    max_steps: int = 200_000,
) -> dict:
    m = 4.0 / 3.0 * math.pi * radius ** 3 * density
    e_star = hertz_reduced_modulus(young_modulus, poisson_ratio, rigid_counterpart=True)
    r_eff = hertz_effective_radius(radius, rigid_counterpart=True)

    delta = torch.tensor(0.0, dtype=torch.float64)  # overlap
    v = torch.tensor(impact_velocity, dtype=torch.float64)  # approach velocity
    t = 0.0
    max_overlap = 0.0
    t_max = 0.0
    trace_t = []
    trace_delta = []

    for _ in range(max_steps):
        F = hertz_normal_force(delta, e_star, r_eff)
        a = -F / m  # repulsive acceleration

        # Velocity-Verlet half-step velocity
        v_half = v + 0.5 * a * dt
        # Full-step position
        delta_new = delta + v_half * dt

        if delta_new <= 0.0:
            # Contact ended — linear interpolation for exact zero-crossing
            if delta > 0.0:
                t += -delta * dt / (delta_new - delta)
            else:
                t += dt
            break

        F_new = hertz_normal_force(delta_new, e_star, r_eff)
        a_new = -F_new / m
        v = v_half + 0.5 * a_new * dt
        delta = delta_new

        if delta > max_overlap:
            max_overlap = delta
            t_max = t

        t += dt
        if len(trace_t) < 2000:
            trace_t.append(t)
            trace_delta.append(float(delta))
    else:
        print("WARNING: max_steps reached without contact termination.", file=sys.stderr)

    return {
        "contact_duration_s": float(t),
        "max_overlap_m": float(max_overlap),
        "t_max_s": t_max,
        "m_eff": m,
        "e_star": e_star,
        "r_eff": r_eff,
        "trace_t": trace_t,
        "trace_delta": trace_delta,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default=os.path.join(_HERE, "case.json"))
    ap.add_argument("--out", default=_HERE,
                    help="output dir for results.json / verdict.json (default: benchmark dir)")
    ap.add_argument("--figdir", default=os.path.join(_HERE, "..", "..", "artifacts",
                                                     "DEM-HERTZ-CONTACT-DURATION"),
                    help="output dir for figures (default: artifacts/)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    with open(args.case) as f:
        case = json.load(f)

    params = case["params"]
    ref = case["ref"][0]
    rel_tol = case["tolerance"]["rel_tol"]

    # --- main run at the spec dt ---
    got = simulate_hertz_collision(
        radius=params["radius"], density=params["density"],
        young_modulus=params["young_modulus"], poisson_ratio=params["poisson_ratio"],
        impact_velocity=params["impact_velocity"], dt=params["dt"],
    )
    ref_theory = hertz_contact_duration_theory(got["m_eff"], got["e_star"], got["r_eff"],
                                               params["impact_velocity"])
    ref_max = hertz_max_overlap_theory(got["m_eff"], got["e_star"], got["r_eff"],
                                       params["impact_velocity"])
    rel_error = abs(got["contact_duration_s"] - ref["value"]) / ref["value"]
    rel_error_max = abs(got["max_overlap_m"] - ref_max) / ref_max
    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    # --- 3-pt dt scan (convergence axis) ---
    dt_scan = [5e-7, 1e-6, 2e-6]
    scan = []
    for d in dt_scan:
        r = simulate_hertz_collision(
            radius=params["radius"], density=params["density"],
            young_modulus=params["young_modulus"], poisson_ratio=params["poisson_ratio"],
            impact_velocity=params["impact_velocity"], dt=d,
        )
        scan.append({"dt": d, "contact_duration_s": r["contact_duration_s"],
                     "max_overlap_m": r["max_overlap_m"],
                     "rel_error": abs(r["contact_duration_s"] - ref["value"]) / ref["value"]})

    results = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "hertz_contact_duration_s": ref["value"],
            "hertz_contact_duration_theory_s": ref_theory,
            "hertz_max_overlap_theory_m": ref_max,
            "ref_source": ref["source"],
        },
        "got": {
            "contact_duration_s": got["contact_duration_s"],
            "max_overlap_m": got["max_overlap_m"],
            "t_max_s": got["t_max_s"],
        },
        "rel_error": {
            "hertz_contact_duration_s": rel_error,
            "hertz_max_overlap_m": rel_error_max,
        },
        "tolerance": case["tolerance"],
        "dt_scan": scan,
        "repro_cmd": f"python {os.path.join(_HERE, 'run.py')} --case {args.case} --out {args.out}",
        "artifacts": [
            os.path.join(args.out, "results.json"),
            os.path.join(args.out, "verdict.json"),
            os.path.join(args.figdir, "overlap_vs_time.png"),
            os.path.join(args.figdir, "convergence_dt.png"),
        ],
        "notes": (
            f"round={ROUND}; rel_error={rel_error:.4f} vs tol={rel_tol}; "
            f"theory={ref_theory:.6e} s; max_overlap rel_err={rel_error_max:.4f}; "
            "dt-scan monotone: " + str([round(s["rel_error"], 4) for s in scan])
        ),
    }

    # --- figures ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # overlap vs time (main run)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(got["trace_t"], [d * 1e6 for d in got["trace_delta"]], "-", lw=1.5)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("overlap $\\delta$ ($\\mu$m)")
        ax.set_title("Hertz sphere-wall collision (undamped, v=1 m/s)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.figdir, "overlap_vs_time.png"), dpi=150)
        plt.close(fig)

        # convergence vs dt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([s["dt"] for s in scan], [s["rel_error"] * 100 for s in scan],
                "o-", lw=1.5)
        ax.axhline(rel_tol * 100, color="r", ls="--", label=f"tol = {rel_tol*100:.0f}%")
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

    # --- write JSON ---
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "verdict.json"), "w") as f:
        json.dump({k: v for k, v in results.items() if k != "notes"}, f, indent=2)

    print(f"Verdict: {verdict}")
    print(f"Ref: {ref['value']:.6e} s | Got: {got['contact_duration_s']:.6e} s | RelErr: {rel_error:.4f}")
    print(f"Max overlap: got {got['max_overlap_m']:.6e} m vs theory {ref_max:.6e} m (rel {rel_error_max:.4f})")
    print(f"dt scan: {[(s['dt'], s['rel_error']) for s in scan]}")
    print(f"Results -> {os.path.join(args.out, 'results.json')}")
    print(f"Verdict -> {os.path.join(args.out, 'verdict.json')}")


if __name__ == "__main__":
    main()
