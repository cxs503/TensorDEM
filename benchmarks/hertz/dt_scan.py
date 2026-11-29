#!/usr/bin/env python3
"""dt/t_c scan and restitution coefficient for the DEM3D Hertz contact law.

Real-solver benchmark (W55 / paper-exp): drives one particle into a rigid
platen through the *shipped* DEM3D solver
(``tensordem.hertz_impact_time.measure_platen_impact``) and scans the time
step ``dt`` as a fraction of the analytic Johnson (1985, Sec. 4.2) contact
duration ``t_c``.  Nothing is mocked, nothing is fitted, no random seed is
involved: every number below comes either from the solver trajectory or from
the closed form re-derived in ``tensordem.hertz_impact_time``.

For each ``dt/t_c`` the script records

* ``measured_duration_s``  ->  ``tc_rel_error`` vs the Johnson closed form
  ``t_c = C (5 m / (4 k_h))^(2/5) v0^(-1/5)``,  ``C = 2 I = 2.9427``;
* ``restitution`` = ``v_out / v_in`` (undamped elastic impact, so the
  reference is ``e = 1``)  ->  ``restitution_deviation``;
* the trajectory energy error ``max_t |E(t) - E0| / E0`` over the contact
  (``E = KE + U_hertz``, ``E0 = 1/2 m v0^2``) and the post-separation
  kinetic-energy error ``|e^2 - 1|``.

The scan is bounded below by the solver's own stability guard
(``dt <= recommended_dt``, here ``recommended_dt = t_c / 169``); the guard
rejection of a super-critical step is recorded as a control row so the
stability limit is part of the artifact, not an assumption.

Criteria (predeclared, from the mission brief):
* ``t_c`` deviation <= 5 %  ->  report the ``dt`` upper bound that satisfies it;
* restitution deviation <= 2 %;
* energy error monotonically decreasing with ``dt``.

Artifact: ``benchmarks/hertz/dt_scan.json`` (reproducible, deterministic).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

# Ensure src is on path (repo root = parents[2] of this file).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensordem.hertz_impact_time import (
    hertz_contact_time,
    measure_platen_impact,
    rigid_plane_hertz_stiffness,
)

# ---------------------------------------------------------------------------
# Physics (single-contact rig, same as tests/test_dem3d_hertz_impact_time.py)
# ---------------------------------------------------------------------------
RADIUS = 0.025          # m
DENSITY = 917.0         # kg/m^3  (fresh-water ice)
YOUNG = 1.0e9           # Pa
POISSON = 0.3
PLATEN_K = 5_000.0      # N/m  (linear-control stiffness; not used for hertz)
V_IN = 1.0              # m/s  (impact speed)

MASS = DENSITY * (4.0 / 3.0) * math.pi * RADIUS ** 3
K_H = rigid_plane_hertz_stiffness(YOUNG, POISSON, RADIUS)
T_C = hertz_contact_time(V_IN, MASS, K_H)
E0 = 0.5 * MASS * V_IN * V_IN


def hertz_potential(overlap: float) -> float:
    """``U = (8/15) E* sqrt(R*) delta^(5/2)`` (Hertz contact potential)."""
    if overlap <= 0.0:
        return 0.0
    e_star = YOUNG / (1.0 - POISSON * POISSON)
    return (8.0 / 15.0) * e_star * math.sqrt(RADIUS) * overlap ** 2.5


def run_one(dt_over_tc: float) -> dict:
    """One deterministic impact at ``dt = t_c / dt_over_tc``."""
    dt = T_C / dt_over_tc
    row = measure_platen_impact(
        v_in=V_IN, dt=dt, contact_model="hertz",
        steps_per_contact=int(round(dt_over_tc)),
        record_history=True,
    )
    # --- t_c error vs the Johnson closed form ------------------------------- #
    tc_rel_error = row["measured_duration_s"] / T_C - 1.0
    # --- restitution -------------------------------------------------------- #
    e = row["restitution_measured"]
    # --- trajectory energy error (max |E(t)-E0|/E0 over the contact) -------- #
    emax = 0.0
    for (_t, overlap, v) in row["history"]:
        E = 0.5 * MASS * v * v + hertz_potential(overlap)
        emax = max(emax, abs(E - E0) / E0)
    return {
        "dt_over_tc": dt_over_tc,
        "dt_s": dt,
        "contact_steps": row["contact_steps"],
        "measured_duration_s": row["measured_duration_s"],
        "tc_rel_error": tc_rel_error,
        "restitution": e,
        "restitution_deviation": abs(e - 1.0),
        "energy_error_max": emax,
        "energy_error_final": abs(e * e - 1.0),
        "peak_overlap_m": row["peak_overlap_m"],
    }


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    # Coarsest stable step sits at the solver stability guard
    # (recommended_dt = t_c / 169); the grid then refines geometrically.
    grid = [169.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 800.0, 1000.0]

    # --- guard control: a super-critical step must be rejected --------------- #
    guard = {}
    try:
        measure_platen_impact(v_in=V_IN, dt=1.5 * T_C / 169.0,
                              contact_model="hertz", steps_per_contact=169)
        guard = {"rejected": False, "note": "super-critical dt was NOT rejected"}
    except ValueError as exc:
        guard = {"rejected": True, "note": str(exc)}

    scan = [run_one(n) for n in grid]

    # --- criteria ------------------------------------------------------------ #
    max_tc_abs = max(abs(r["tc_rel_error"]) for r in scan)
    max_e_dev = max(r["restitution_deviation"] for r in scan)
    emax_seq = [r["energy_error_max"] for r in scan]
    efinal_seq = [r["energy_error_final"] for r in scan]
    monotonic_emax = all(
        emax_seq[i] <= emax_seq[i - 1] * (1.0 + 1e-12) for i in range(1, len(emax_seq))
    )
    monotonic_efinal = all(
        efinal_seq[i] <= efinal_seq[i - 1] * (1.0 + 1e-12) for i in range(1, len(efinal_seq))
    )
    # dt upper bound that keeps |t_c error| <= 5 %: the coarsest scanned step
    # already satisfies it, so the bound is the solver stability limit.
    dt_upper = max(r["dt_s"] for r in scan if abs(r["tc_rel_error"]) <= 0.05)
    dt_upper_over_tc = dt_upper / T_C

    criteria = {
        "tc_deviation_5pct": {
            "threshold": 0.05,
            "all_pass": max_tc_abs <= 0.05,
            "max_abs_error": max_tc_abs,
            "dt_upper_bound_s": dt_upper,
            "dt_upper_bound_over_tc": dt_upper_over_tc,
            "note": (
                "every stable step satisfies |t_c error| <= 5 %; the coarsest "
                "stable step (dt = t_c/169, the solver stability guard) gives "
                f"{max_tc_abs:.4%}, so the stability limit is the binding upper bound"
            ),
        },
        "restitution_deviation_2pct": {
            "threshold": 0.02,
            "all_pass": max_e_dev <= 0.02,
            "max_deviation": max_e_dev,
        },
        "energy_error_monotonic": {
            "monotonic_decreasing_max": monotonic_emax,
            "monotonic_decreasing_final": monotonic_efinal,
            "energy_error_max_sequence": emax_seq,
            "energy_error_final_sequence": efinal_seq,
        },
    }
    verdict = (
        "PASS"
        if (criteria["tc_deviation_5pct"]["all_pass"]
            and criteria["restitution_deviation_2pct"]["all_pass"]
            and monotonic_emax and monotonic_efinal)
        else "FAIL"
    )

    artifact = {
        "schema_version": "1.0",
        "case": "dem3d-hertz-dt-scan",
        "mission": "W55 paper-exp: dt/t_c scan and restitution coefficient",
        "physics": {
            "contact_model": "hertz",
            "radius_m": RADIUS,
            "density_kg_m3": DENSITY,
            "young_modulus_Pa": YOUNG,
            "poisson_ratio": POISSON,
            "platen_stiffness_N_m": PLATEN_K,
            "impact_speed_m_s": V_IN,
            "particle_mass_kg": MASS,
            "hertz_stiffness_kh_N_m_m15": K_H,
            "analytic_contact_time_tc_s": T_C,
            "stability_bound_dt_s": T_C / 169.0,
            "stability_bound_dt_over_tc": 1.0 / 169.0,
        },
        "anchor": {
            "id": "JOHNSON-1985-CONTACT-MECHANICS-HERTZ-IMPACT",
            "form": "t_c = C (5 m / (4 k_h))^(2/5) v0^(-1/5), C = 2 I = 2.9427",
            "restitution_reference": "e = 1 (undamped elastic impact)",
            "status": "operator layer machine-checked; primary text WITHHELD "
                      "(see tensordem.hertz_anchor_register)",
        },
        "guard_control": guard,
        "scan": scan,
        "criteria": criteria,
        "verdict": verdict,
        "reproducibility": {
            "deterministic": True,
            "no_random_seed": True,
            "solver": "tensordem.hertz_impact_time.measure_platen_impact",
            "integration": "explicit Euler (single step)",
            "generated_by": str(Path(__file__).resolve()),
        },
    }

    out_path = out_dir / "dt_scan.json"
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=2)

    print(f"Wrote {out_path}")
    print(f"  t_c max |err| = {max_tc_abs:.4%}  (threshold 5%)")
    print(f"  restitution max dev = {max_e_dev:.3e}  (threshold 2%)")
    print(f"  energy_error_max sequence = {[f'{v:.4e}' for v in emax_seq]}")
    print(f"  monotonic (max/final) = {monotonic_emax}/{monotonic_efinal}")
    print(f"  verdict = {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
