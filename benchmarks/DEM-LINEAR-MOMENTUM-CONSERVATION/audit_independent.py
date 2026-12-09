#!/usr/bin/env python3
"""Independent audit for DEM-LINEAR-MOMENTUM-CONSERVATION (m31075).

Re-runs the same physical setup but tracks:
  1. total linear momentum at EVERY step (not just t=0 and t=end),
  2. the actual number of pairwise contact events (collisions),
  3. per-step momentum drift (max |dP| over any single step),
  4. whether the contact force sum is exactly zero (Newton's 3rd law check).

This is an independent reconstruction: it does not call run.py's main(),
it re-instantiates the solver and instruments the step loop directly.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensordem.sphere_pack_dem import SpherePack, SpherePackConfig, ContactMaterial


def generate_particles(n, radius, box_size, seed):
    """Same initial-condition generator as run.py (seed 42, |v| ~ 0.1 m/s)."""
    rng = np.random.default_rng(seed)
    positions = []
    while len(positions) < n:
        pos = rng.uniform(radius, box_size - radius, size=(n - len(positions), 3))
        valid = True
        for p in pos:
            for existing in positions:
                if np.linalg.norm(p - existing) < 2.0 * radius + 1e-9:
                    valid = False
                    break
            if not valid:
                break
        if valid:
            positions.extend(pos.tolist())
    positions = np.array(positions[:n])
    velocities = rng.normal(0, 0.1 / np.sqrt(3), size=(n, 3))
    speeds = np.linalg.norm(velocities, axis=1)
    velocities = velocities * (0.1 / speeds)[:, None]
    return positions, velocities


def main():
    n_particles = 16
    radius = 0.001
    density = 2500.0
    steps = 2000
    restitution = 1.0
    seed = 42
    box_size = 0.02

    mat = ContactMaterial(e_star=1.0e9, g_star=4.0e8, restitution=restitution)
    config = SpherePackConfig(material=mat, gravity=np.array([0.0, 0.0, 0.0]))
    positions, velocities = generate_particles(n_particles, radius, box_size, seed)
    radii = np.full(n_particles, radius)

    system = SpherePack(positions, radii, density, [], config=config)
    system.vel = velocities.copy()

    P0 = np.sum(system.mass[:, None] * system.vel, axis=0)
    P0_mag = float(np.linalg.norm(P0))
    dt = system.dt

    # instrumented step loop
    P_traj = [P0.copy()]
    contact_events = 0          # total pairwise contact evaluations
    contact_steps = 0           # steps on which >=1 contact was active
    max_step_dP = 0.0           # largest |dP| over a single step
    max_abs_P = 0.0
    for _ in range(steps):
        # force sum before integration (Newton 3rd-law check)
        f0, _ = system.contact_forces()
        net_force = float(np.linalg.norm(np.sum(f0, axis=0)))
        system.step()
        P = np.sum(system.mass[:, None] * system.vel, axis=0)
        dP = float(np.linalg.norm(P - P_traj[-1]))
        max_step_dP = max(max_step_dP, dP)
        max_abs_P = max(max_abs_P, float(np.linalg.norm(P)))
        P_traj.append(P.copy())
        contact_events += int(system.n_contacts)
        if system.n_contacts > 0:
            contact_steps += 1
        if net_force > 1e-12:
            print(f"WARN: net force at step {_}: {net_force:.3e}")

    P_final = P_traj[-1]
    rel_change = float(np.linalg.norm(P_final - P0) / P0_mag)

    # per-step drift relative to |P0|
    max_rel_step_drift = max_step_dP / P0_mag

    # momentum trajectory: max deviation from P0 along the whole run
    devs = [float(np.linalg.norm(p - P0)) for p in P_traj]
    max_abs_dev = max(devs)

    out = {
        "mission_id": "m31075",
        "benchmark": "DEM-LINEAR-MOMENTUM-CONSERVATION",
        "audit_type": "independent_reconstruction",
        "params": {
            "n_particles": n_particles, "radius": radius, "density": density,
            "steps": steps, "restitution": restitution,
            "gravity": [0.0, 0.0, 0.0], "seed": seed, "box_size": box_size,
            "dt": float(dt),
        },
        "results": {
            "P_initial": P0.tolist(),
            "P_initial_mag": P0_mag,
            "P_final": P_final.tolist(),
            "P_final_mag": float(np.linalg.norm(P_final)),
            "total_linear_momentum_rel_change": rel_change,
            "max_abs_deviation_from_P0": max_abs_dev,
            "max_rel_step_drift": max_rel_step_drift,
            "contact_events_total": contact_events,
            "contact_steps": contact_steps,
            "sim_time": float(steps * dt),
            "total_displacement": float(np.sum(np.linalg.norm(system.pos - positions, axis=1))),
        },
        "tolerance": {"rel_tol": 1e-6, "quantity": "total_linear_momentum_rel_change"},
        "verdict": "PASS" if rel_change <= 1e-6 else "FAIL",
    }
    print(json.dumps(out, indent=2))
    out_path = Path(__file__).parent / "artifacts" / "audit_independent.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
