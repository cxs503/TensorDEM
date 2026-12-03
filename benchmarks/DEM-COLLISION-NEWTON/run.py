#!/usr/bin/env python3
"""DEM-COLLISION-NEWTON: 1D Newton's Cradle collision chain conservation benchmark.

Physical problem
================
Five identical elastic spheres (mass m = 0.001 kg, radius r = 0.001 m) are
arranged in a 1D chain along the x-axis, touching (spacing = 2r).  Sphere 0
strikes the stationary chain at v0 = 1.0 m/s in +x.  With restitution = 1.0
(perfectly elastic: the pair dashpot gamma_n = 0, so the contact law is the
clipped linear spring F = max(0, k*delta)) and no drag / no gravity / no
external loads, the collision is a Newton's cradle: the impulse propagates
through the chain and the total momentum and total mechanical energy must be
conserved.

Conservation laws (the benchmark references)
============================================
1. Total momentum  P = sum(m_i v_i):
   conserved *exactly* -- every pair contact force is applied equal-and-
   opposite (Newton's third law), so the net force on the 5-ball system is
   zero at every step.  The residual is round-off only.
   -> momentum_conservation = P_final / P_initial = 1.0

2. Total mechanical energy  E = KE + contact_elastic:
   conserved for a perfectly elastic collision -- the contact spring stores
   and releases energy reversibly; with no dashpot, no drag and no gravity
   there is no dissipation channel.  The explicit-Euler integrator is not
   symplectic, so the residual is O(dt) discretisation error, which must be
   < 1% at the benchmark resolution.
   -> energy_conservation = E_final / E_initial = 1.0

   (At the completion of the collision -- all contacts separated -- the
   contact-elastic term is zero, so E_final = KE_final and the "total kinetic
   energy" statement of the reference is recovered exactly.)

Solver
======
The benchmark drives the shipped ``tensordem.dem3d.IceDEM3D`` engine (the
production DEM3D solver) on a 5x2x2 lattice.  All bonds are disabled
(``alive[:] = False``) so the 5 cradle balls are a free-particle chain; the
remaining 15 lattice particles are parked at rest (no bonds, no contacts, no
forces) and do not enter the dynamics.  This reuses the existing solver --
no new integration kernel is written.

Usage:
    PYTHONPATH=src python benchmarks/DEM-COLLISION-NEWTON/run.py [--out PATH]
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

from tensordem.dem3d import DEM3DConfig, IceDEM3D

# ---------------------------------------------------------------------------
# Benchmark parameters (from the machine-registered case spec)
# ---------------------------------------------------------------------------
RADIUS = 0.001          # m
MASS = 0.001            # kg
DENSITY = MASS / (4.0 / 3.0 * math.pi * RADIUS ** 3)   # kg/m^3
V0 = 1.0                # m/s, initial velocity of ball 0
N_BALLS = 5             # cradle length
RESTITUTION = 1.0       # perfectly elastic
DT = 1.0e-6             # s, benchmark timestep
K_DEFAULT = 5.0e5       # N/m, contact stiffness (primary case)
MAX_STEPS = 20_000      # safety cap for the completion loop

# Sensitivity study (report requirement: at least two points)
K_SWEEP = [1.0e5, 3.0e5, 5.0e5]     # N/m, contact-stiffness sensitivity
DT_SWEEP = [1.0e-6, 5.0e-7]         # s, timestep-refinement check


# ---------------------------------------------------------------------------
# Cradle setup
# ---------------------------------------------------------------------------
def build_cradle(k_n: float, dt: float) -> IceDEM3D:
    """Five free spheres in a 1D chain (x-axis), ball 0 moving at +v0.

    Uses the 5x2x2 lattice; the first 5 particles (already in a line along x
    at y = -r, z = 0) are the cradle.  All bonds are disabled so the chain is
    a free-particle collision.  The 15 parked lattice particles have no bonds,
    no contacts and no forces (drag = 0), so they stay at rest and do not
    enter the dynamics.
    """
    cfg = DEM3DConfig(
        nx=N_BALLS, ny=2, nz=2,
        radius=RADIUS, density=DENSITY,
        contact_stiffness=k_n,
        contact_damping=0.0,
        drag=0.0,
        restitution_coefficient=RESTITUTION,
        contact_damping_model="restitution",
        fix_x_edges=False, fix_bottom=False,
        tool_gap=1.0e3, tool_speed=1.0e-9,
        dt=dt,
    )
    sim = IceDEM3D(cfg)
    # Free-particle chain: disable every bond.
    sim.alive[:] = False
    sim.bonded[:] = False
    # Ball 0 -> +x at v0; all others at rest.
    sim.velocities.zero_()
    sim.velocities[0, 0] = V0
    return sim


def cradle_state(sim: IceDEM3D) -> dict:
    """Momentum / energy / separation snapshot of the cradle."""
    m = sim.config.mass
    P = float((sim.velocities * m).sum(dim=0)[0])          # x-momentum (1D)
    KE = float(0.5 * m * (sim.velocities ** 2).sum())      # total kinetic
    E = sim.energy()
    E_mech = float(E["mechanical_energy_J"])
    PE = float(E["particle_contact_energy_J"])
    # Adjacent-pair separations (cradle balls 0..4).
    seps = [float(sim.positions[i + 1, 0] - sim.positions[i, 0])
            for i in range(N_BALLS - 1)]
    return {
        "momentum_x_kg_m_s": P,
        "kinetic_energy_J": KE,
        "mechanical_energy_J": E_mech,
        "contact_energy_J": PE,
        "separations_m": seps,
        "all_separated": all(s > 2.0 * RADIUS for s in seps),
        "velocities_x": [float(v) for v in sim.velocities[:N_BALLS, 0]],
    }


def run_cradle(k_n: float, dt: float, *, max_steps: int = MAX_STEPS,
               stop_at_separation: bool = True) -> dict:
    """Run one cradle; return conservation metrics at the completion point.

    ``stop_at_separation``: stop as soon as all adjacent pairs have separated
    (gap > 2r) -- the physically meaningful endpoint of a Newton's cradle
    (contact-elastic energy has returned to zero, so KE = E_mech).  When
    False, run the full ``max_steps`` and report the state at the end.
    """
    sim = build_cradle(k_n, dt)
    s0 = cradle_state(sim)
    P0, KE0, E0 = s0["momentum_x_kg_m_s"], s0["kinetic_energy_J"], s0["mechanical_energy_J"]

    t_start = time.perf_counter()
    steps = 0
    separated_at = None
    while steps < max_steps:
        sim.step()
        steps += 1
        if stop_at_separation and steps > 10:
            s = cradle_state(sim)
            if s["all_separated"] and s["contact_energy_J"] == 0.0:
                separated_at = steps
                break
    elapsed = time.perf_counter() - t_start

    s_final = cradle_state(sim)
    P1, KE1, E1 = (s_final["momentum_x_kg_m_s"], s_final["kinetic_energy_J"],
                   s_final["mechanical_energy_J"])
    return {
        "k_n_N_m": k_n,
        "dt_s": dt,
        "steps": steps,
        "separated_at_step": separated_at,
        "wall_time_s": elapsed,
        "momentum_conservation": P1 / P0,
        "energy_conservation": E1 / E0,
        "kinetic_energy_ratio": KE1 / KE0,
        "momentum_error_abs": abs(P1 - P0),
        "energy_error_abs": abs(E1 - E0),
        "contact_energy_final_J": s_final["contact_energy_J"],
        "velocities_final": s_final["velocities_x"],
        "separations_final": s_final["separations_m"],
        "all_separated": s_final["all_separated"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> dict:
    # Primary case (benchmark spec: dt = 1e-6, k = 5e5).
    primary = run_cradle(K_DEFAULT, DT)

    # Sensitivity study.
    k_sweep = [run_cradle(k, DT) for k in K_SWEEP]
    dt_sweep = [run_cradle(K_DEFAULT, dt) for dt in DT_SWEEP]

    # Nominal 100-step snapshot (the machine-registered "steps" parameter):
    # report the conservation state at step 100 for reference -- the collision
    # is mid-flight there, so KE < E0 (stored in the contact spring) while the
    # total mechanical energy is already conserved.
    sim = build_cradle(K_DEFAULT, DT)
    s0 = cradle_state(sim)
    for _ in range(100):
        sim.step()
    s100 = cradle_state(sim)
    nominal_100 = {
        "momentum_conservation": s100["momentum_x_kg_m_s"] / s0["momentum_x_kg_m_s"],
        "mechanical_energy_conservation": (s100["mechanical_energy_J"]
                                           / s0["mechanical_energy_J"]),
        "kinetic_energy_ratio": s100["kinetic_energy_J"] / s0["kinetic_energy_J"],
        "contact_energy_J": s100["contact_energy_J"],
        "all_separated": s100["all_separated"],
    }

    return {
        "case": "DEM-COLLISION-NEWTON",
        "params": {
            "radius_m": RADIUS, "mass_kg": MASS, "n_balls": N_BALLS,
            "restitution": RESTITUTION, "v0_m_s": V0,
            "dt_s": DT, "contact_stiffness_N_m": K_DEFAULT,
        },
        "primary": primary,
        "sensitivity_k_sweep": k_sweep,
        "sensitivity_dt_sweep": dt_sweep,
        "nominal_100_step": nominal_100,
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
                          if k not in ("sensitivity_k_sweep", "sensitivity_dt_sweep")},
                         indent=2))
