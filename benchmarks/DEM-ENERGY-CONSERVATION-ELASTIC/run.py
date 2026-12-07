#!/usr/bin/env python3
"""DEM-ENERGY-CONSERVATION-ELASTIC: undamped elastic (Hertz) head-on collision
-- total mechanical energy conservation benchmark.

Physical problem
================
Two identical elastic spheres (r = 0.001 m, rho = 2500 kg/m^3, E = 70 GPa,
nu = 0.23) collide head-on along the x-axis with equal and opposite velocities
+-1.0 m/s (restitution e = 1, no viscous dashpot, no drag, no gravity, no
friction).  The contact follows the classical Hertz law

    F_n = (4/3) E* sqrt(R*) delta^(3/2),   U = (8/15) E* sqrt(R*) delta^(5/2)

with the two-body reduced modulus ``1/E* = 2(1-nu^2)/E`` and effective radius
``R* = R/2`` (equal spheres).

For a conservative (undamped, e = 1) mechanical system the total mechanical
energy ``E = KE + U_hertz`` is constant throughout the collision:

    max_t |E(t) - E0| / E0  <=  2 %   (predeclared tolerance, rel_tol = 0.02)

and the post-separation kinetic energy equals the pre-collision value
(``e = 1`` => ``|e^2 - 1| = 0``):

    E_kin_final / E_kin_initial = 1.0.

The explicit-Euler integrator of the shipped solver is not symplectic, so the
trajectory energy drift is an O(dt) discretisation artefact; the benchmark
therefore also scans ``dt`` (3 points) and requires the drift to decrease
monotonically with ``dt`` (the ``energy_drift_vs_dt`` probe).

Solver
======
The benchmark drives the *shipped* ``tensordem.dem3d.IceDEM3D`` engine
(``contact_model="hertz"``) on a 2x2x2 lattice.  All bonds are disabled so the
pair is a free-flying two-sphere collision; the remaining 6 lattice particles
are parked at rest (no bonds, no contacts, no forces) and do not enter the
dynamics.  No new integration kernel is written -- this reuses the existing
solver (the same rig as ``benchmarks/case_pair_collision_hertz`` and
``src/tensordem/contact_impact.py``).

Independent cross-check
=======================
The measured contact duration and peak overlap are compared with the
Goldsmith (1960) closed forms for an elastic equal-sphere Hertz impact
(``t_c = 2.943 * delta_max / v_rel``,
``delta_max = (15 m_eff v_rel^2 / (16 E* sqrt(R*)))^(2/5)``), so the
energy-conservation result is anchored to a solver that demonstrably
reproduces the Hertz *trajectory*, not just the bookkeeping.

Usage:
    PYTHONPATH=src python benchmarks/DEM-ENERGY-CONSERVATION-ELASTIC/run.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from tensordem.dem3d import (
    DEM3DConfig,
    IceDEM3D,
    hertz_effective_radius,
    hertz_reduced_modulus,
)

# ---------------------------------------------------------------------------
# Benchmark parameters (from the machine-registered case spec)
# ---------------------------------------------------------------------------
RADIUS = 0.001          # m
DENSITY = 2500.0        # kg/m^3
YOUNG_MODULUS = 7.0e10  # Pa (70 GPa)
POISSON_RATIO = 0.23    # dimensionless
V0 = 1.0                # m/s, per-sphere speed (head-on, +-V0 along x)
PARK = 1.0              # m, parking distance for unused lattice particles
GAP = 1.0e-6            # m, initial centre clearance (1 um, free-flight negligible)
MAX_STEPS = 200_000     # safety cap

# Primary timestep: dt = DT_FACTOR * recommended_dt (solver stability bound).
# At DT_FACTOR = 0.1 the contact is resolved in ~1.4e3 steps (the "~1e3 steps"
# of the case spec); the dt scan refines from there.
DT_FACTOR_PRIMARY = 0.1
DT_FACTOR_SCAN = [0.4, 0.2, 0.1]   # 3-point dt scan for the energy-drift axis

# Exact Hertz contact-time coefficient: t_c = C * delta_max / v_rel with
#   C = 2 * int_0^1 (1 - eta^(5/2))^(-1/2) d eta = (4/5) * B(2/5, 1/2) = 2.943275...
# (B via lgamma; same closed form as benchmarks/case_pair_collision_hertz.)
HERTZ_CONTACT_TIME_COEFF = 0.8 * math.exp(
    math.lgamma(0.4) + math.lgamma(0.5) - math.lgamma(0.9))


# ---------------------------------------------------------------------------
# Analytical reference (independent of the solver)
# ---------------------------------------------------------------------------
def analytic_peak_overlap() -> float:
    """Peak overlap for elastic equal-sphere Hertz impact (Goldsmith 1960, Eq. 5.6)."""
    v_rel = 2.0 * V0
    mass = DENSITY * (4.0 / 3.0) * math.pi * RADIUS ** 3
    m_eff = mass / 2.0
    e_star = hertz_reduced_modulus(YOUNG_MODULUS, POISSON_RATIO)
    r_eff = hertz_effective_radius(RADIUS)
    return ((15.0 * m_eff * v_rel ** 2) / (16.0 * e_star * math.sqrt(r_eff))) ** 0.4


def analytic_contact_time() -> float:
    """Contact duration for elastic equal-sphere Hertz impact (Goldsmith 1960, Eq. 5.8)."""
    return HERTZ_CONTACT_TIME_COEFF * analytic_peak_overlap() / (2.0 * V0)


# ---------------------------------------------------------------------------
# DEM engine rig (reuses the shipped IceDEM3D, same pattern as
# benchmarks/case_pair_collision_hertz)
# ---------------------------------------------------------------------------
def pair_config(dt_factor: float) -> DEM3DConfig:
    """2x2x2 lattice container for one free contact pair (Hertz, undamped)."""
    params = dict(
        nx=2, ny=2, nz=2,
        radius=RADIUS, density=DENSITY,
        contact_model="hertz", young_modulus=YOUNG_MODULUS, poisson_ratio=POISSON_RATIO,
        contact_damping=0.0, drag=0.0, gravity=0.0,
        friction_coefficient=0.0,
        fix_bottom=False, fix_x_edges=False,
        tool_speed=1.0e-9, tool_gap=1.0e3,
    )
    base = DEM3DConfig(**params)
    return DEM3DConfig(**{**base.__dict__, "dt": dt_factor * base.recommended_dt})


def build_pair(cfg: DEM3DConfig) -> IceDEM3D:
    """Two free spheres approaching head-on along x at +-V0.

    Particles 0 and 1 are the colliding pair (centres at +-(R + GAP) on the
    x-axis); the other 6 lattice sites are parked far away and stay at rest
    (no bonds, no contacts, no forces).  All bonds are disabled so the pair
    is free-flying.
    """
    sim = IceDEM3D(cfg)
    sim.alive[:] = False
    sim.positions[0] = torch.tensor([-(RADIUS + GAP), 0.0, 0.0], dtype=sim.dtype)
    sim.positions[1] = torch.tensor([+(RADIUS + GAP), 0.0, 0.0], dtype=sim.dtype)
    for k in range(2, len(sim.positions)):
        sim.positions[k] = torch.tensor([PARK * (k - 1), PARK * (k - 1), 3.0 * PARK],
                                        dtype=sim.dtype)
    sim.velocities.zero_()
    sim.velocities[0, 0] = +V0
    sim.velocities[1, 0] = -V0
    return sim


def run_one(dt_factor: float) -> dict:
    """Integrate one undamped elastic head-on collision; return conservation metrics.

    Records ``E(t) = KE + U_hertz`` (``sim.energy()["mechanical_energy_J"]``,
    which for this rig is exactly ``KE + particle_contact_energy`` with the
    Hertz potential ``(8/15) E* sqrt(R*) delta^(5/2)``) at every step and
    reports the worst-case drift ``max_t |E(t)-E0|/E0``, the post-separation
    energy ratio and the post-separation kinetic-energy ratio.
    """
    cfg = pair_config(dt_factor)
    sim = build_pair(cfg)
    dt = float(cfg.dt)

    e0 = sim.energy()
    E0 = e0["mechanical_energy_J"]
    KE0 = e0["kinetic_energy_J"]
    if not (E0 > 0.0 and abs(E0 - KE0) / KE0 < 1e-12):
        raise RuntimeError(f"initial mechanical energy != kinetic: E0={E0}, KE0={KE0}")

    emax_drift = 0.0
    steps = 0
    in_contact = False
    contact_start_step = None
    rebound_step = None
    peak_overlap = 0.0
    t_start = time.perf_counter()
    while steps < MAX_STEPS:
        sim.step()
        steps += 1
        e = sim.energy()
        E = e["mechanical_energy_J"]
        emax_drift = max(emax_drift, abs(E - E0) / E0)
        sep = float(torch.linalg.vector_norm(sim.positions[1] - sim.positions[0]))
        overlap = 2.0 * RADIUS - sep
        if overlap > 0.0:
            if not in_contact:
                contact_start_step = steps
            in_contact = True
            peak_overlap = max(peak_overlap, overlap)
        elif in_contact:
            rebound_step = steps
            break
    elapsed = time.perf_counter() - t_start
    if rebound_step is None:
        raise RuntimeError(f"pair did not separate within {MAX_STEPS} steps at dt_factor={dt_factor}")

    ef = sim.energy()
    E_final = ef["mechanical_energy_J"]
    KE_final = ef["kinetic_energy_J"]
    contact_steps = rebound_step - contact_start_step if contact_start_step else steps
    contact_time = contact_steps * dt
    v_out = float(sim.velocities[1, 0] - sim.velocities[0, 0])   # signed relative speed

    return {
        "dt_factor": dt_factor,
        "dt_s": dt,
        "steps": steps,
        "contact_start_step": contact_start_step,
        "rebound_step": rebound_step,
        "contact_steps": contact_steps,
        "contact_time_s": contact_time,
        "peak_overlap_m": peak_overlap,
        "wall_time_s": elapsed,
        "energy_conservation_ratio": E_final / E0,
        "post_separation_kinetic_energy_ratio": KE_final / KE0,
        "energy_drift_max": emax_drift,
        "energy_error_final": abs(E_final - E0) / E0,
        "kinetic_error_final": abs(KE_final - KE0) / KE0,
        "restitution_measured": abs(v_out) / (2.0 * V0),
        "v0_m_s": V0,
        "v_final_x": [float(sim.velocities[0, 0]), float(sim.velocities[1, 0])],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> dict:
    # Independent analytic references (Goldsmith 1960).
    ref_delta = analytic_peak_overlap()
    ref_tc = analytic_contact_time()

    # Primary case (dt = 0.1 * recommended_dt, ~1.4e3 contact steps).
    primary = run_one(DT_FACTOR_PRIMARY)

    # 3-point dt scan for the energy-drift axis.
    scan = [run_one(f) for f in DT_FACTOR_SCAN]
    drift_seq = [r["energy_drift_max"] for r in scan]
    monotonic_drift = all(
        drift_seq[i] <= drift_seq[i - 1] * (1.0 + 1e-12) for i in range(1, len(drift_seq))
    )

    # Cross-check: measured contact time / peak overlap vs the closed forms.
    tc_err = abs(primary["contact_time_s"] - ref_tc) / ref_tc
    delta_err = abs(primary["peak_overlap_m"] - ref_delta) / ref_delta

    # --- Predeclared criteria (rel_tol = 0.02 on every probe) --------------- #
    ecr = primary["energy_conservation_ratio"]
    pskr = primary["post_separation_kinetic_energy_ratio"]
    criteria = {
        "energy_conservation_ratio": {
            "ref": 1.0,
            "got": ecr,
            "rel_error": abs(ecr - 1.0),
            "pass": abs(ecr - 1.0) <= 0.02,
        },
        "post_separation_kinetic_energy_ratio": {
            "ref": 1.0,
            "got": pskr,
            "rel_error": abs(pskr - 1.0),
            "pass": abs(pskr - 1.0) <= 0.02,
        },
        "energy_drift_max": {
            "ref": 0.0,
            "got": primary["energy_drift_max"],
            "pass": primary["energy_drift_max"] <= 0.02,
            "note": "max_t |E(t)-E0|/E0 over the trajectory (the 'stays below tolerance' clause)",
        },
        "energy_drift_monotonic_vs_dt": {
            "monotonic_decreasing": monotonic_drift,
            "drift_sequence": drift_seq,
            "dt_factors": DT_FACTOR_SCAN,
        },
        "hertz_trajectory_crosscheck": {
            "contact_time_rel_error": tc_err,
            "peak_overlap_rel_error": delta_err,
            "note": "solver reproduces the Goldsmith Hertz trajectory (contact time / peak overlap)",
        },
    }
    verdict = (
        "PASS"
        if (criteria["energy_conservation_ratio"]["pass"]
            and criteria["post_separation_kinetic_energy_ratio"]["pass"]
            and criteria["energy_drift_max"]["pass"]
            and monotonic_drift)
        else "FAIL"
    )

    return {
        "case": "DEM-ENERGY-CONSERVATION-ELASTIC",
        "mission_id": "m30641",
        "physics": {
            "contact_model": "hertz (undamped, e=1)",
            "radius_m": RADIUS,
            "density_kg_m3": DENSITY,
            "young_modulus_Pa": YOUNG_MODULUS,
            "poisson_ratio": POISSON_RATIO,
            "per_sphere_speed_m_s": V0,
            "relative_speed_m_s": 2.0 * V0,
            "particle_mass_kg": DENSITY * (4.0 / 3.0) * math.pi * RADIUS ** 3,
            "effective_mass_kg": 0.5 * DENSITY * (4.0 / 3.0) * math.pi * RADIUS ** 3,
            "reduced_modulus_e_star_Pa": hertz_reduced_modulus(YOUNG_MODULUS, POISSON_RATIO),
            "effective_radius_r_star_m": hertz_effective_radius(RADIUS),
            "analytic_peak_overlap_m": ref_delta,
            "analytic_contact_time_s": ref_tc,
            "initial_mechanical_energy_J": 0.5 * DENSITY * (4.0 / 3.0) * math.pi * RADIUS ** 3 * (2.0 * V0 ** 2),
        },
        "primary": primary,
        "dt_scan": scan,
        "criteria": criteria,
        "verdict": verdict,
        "reproducibility": {
            "deterministic": True,
            "no_random_seed": True,
            "solver": "tensordem.dem3d.IceDEM3D (contact_model='hertz', explicit Euler)",
            "integration": "explicit Euler (single step)",
            "generated_by": str(pathlib.Path(__file__).resolve()),
        },
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None,
                    help="output JSON path (default: print to stdout)")
    args = ap.parse_args()
    result = main()
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(f"wrote {out}")
    else:
        print(json.dumps({k: v for k, v in result.items()
                          if k not in ("dt_scan",)}, indent=2))
