#!/usr/bin/env python3
"""Benchmark runner for DEM-HERTZ-CONTACT-DURATION.

Simulates a single steel sphere colliding with a rigid wall using the
undamped Hertz normal law implemented in ``tensordem.dem3d``.  The measured
contact duration is compared against the Hertz closed-form expression
``T_c = 2.87 (m^2 / (E*^2 R v))^(1/5)`` (Johnson 1985).
"""

import json
import math
import os
import sys

import torch

# Ensure the local ``src`` directory is importable regardless of cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.dem3d import (
    hertz_effective_radius,
    hertz_normal_force,
    hertz_reduced_modulus,
)


# ---------------------------------------------------------------------------
# Reference value (Hertz closed form)
# ---------------------------------------------------------------------------
def hertz_contact_duration_theory(m: float, e_star: float, r_eff: float, v: float) -> float:
    """Closed-form contact duration from Johnson (1985) Eq. 13.2.4."""
    return 2.87 * (m ** 2 / (e_star ** 2 * r_eff * v)) ** 0.2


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
    max_steps: int = 100_000,
) -> dict:
    m = 4.0 / 3.0 * math.pi * radius ** 3 * density
    e_star = hertz_reduced_modulus(young_modulus, poisson_ratio, rigid_counterpart=True)
    r_eff = hertz_effective_radius(radius, rigid_counterpart=True)

    # State variables (float64 for precision)
    delta = torch.tensor(0.0, dtype=torch.float64)  # overlap
    v = torch.tensor(impact_velocity, dtype=torch.float64)  # approach velocity
    t = 0.0
    max_overlap = 0.0

    for _ in range(max_steps):
        F = hertz_normal_force(delta, e_star, r_eff)
        a = -F / m  # acceleration (negative = repulsive)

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

        # Full-step velocity
        v = v_half + 0.5 * a_new * dt
        delta = delta_new

        if delta > max_overlap:
            max_overlap = delta

        t += dt
    else:
        print("WARNING: max_steps reached without contact termination.", file=sys.stderr)

    return {
        "contact_duration_s": float(t),
        "max_overlap_m": float(max_overlap),
        "m_eff": m,
        "e_star": e_star,
        "r_eff": r_eff,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    case_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, "case.json")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "..", "..", "artifacts", "DEM-HERTZ-CONTACT-DURATION")
    os.makedirs(out_dir, exist_ok=True)

    with open(case_path) as f:
        case = json.load(f)

    params = case["params"]
    ref = case["ref"][0]

    # Run simulation
    got = simulate_hertz_collision(
        radius=params["radius"],
        density=params["density"],
        young_modulus=params["young_modulus"],
        poisson_ratio=params["poisson_ratio"],
        impact_velocity=params["impact_velocity"],
        dt=params["dt"],
    )

    # Compute reference
    ref_val = ref["value"]
    ref_theory = hertz_contact_duration_theory(got["m_eff"], got["e_star"], got["r_eff"], params["impact_velocity"])

    # Error
    rel_error = abs(got["contact_duration_s"] - ref_val) / ref_val

    # Verdict
    rel_tol = case["tolerance"]["rel_tol"]
    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    results = {
        "mission_id": "m30922",
        "round": 2,
        "verdict": verdict,
        "ref": {
            "hertz_contact_duration_s": ref_val,
            "hertz_contact_duration_theory_s": ref_theory,
        },
        "got": {
            "contact_duration_s": got["contact_duration_s"],
            "max_overlap_m": got["max_overlap_m"],
        },
        "rel_error": {
            "hertz_contact_duration_s": rel_error,
        },
        "tolerance": case["tolerance"],
        "repro_cmd": f"python {os.path.join(_HERE, 'run.py')} {case_path} {out_dir}",
        "artifacts": [
            os.path.join(out_dir, "results.json"),
            os.path.join(out_dir, "verdict.json"),
        ],
        "notes": f"rel_error={rel_error:.4f} vs tol={rel_tol}; theory={ref_theory:.6e} s",
    }

    # Write results
    results_path = os.path.join(out_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Write verdict
    verdict_path = os.path.join(out_dir, "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump({k: v for k, v in results.items() if k != "notes"}, f, indent=2)

    print(f"Verdict: {verdict}")
    print(f"Ref: {ref_val:.6e} s | Got: {got['contact_duration_s']:.6e} s | RelErr: {rel_error:.4f}")
    print(f"Results written to {results_path}")


if __name__ == "__main__":
    main()
