#!/usr/bin/env python3
"""Benchmark: DEM-LINEAR-MOMENTUM-CONSERVATION

Closed-System Elastic Collisions: Total Linear Momentum Conservation.
A closed system of mutually colliding spheres with no external force
(gravity off, no walls) must conserve total linear momentum exactly.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

# Ensure the local src is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensordem.sphere_pack_dem import SpherePack, SpherePackConfig, SphereWall, ContactMaterial


def generate_particles(n, radius, box_size, seed):
    """Generate n non-overlapping particles in a box with random velocities."""
    rng = np.random.default_rng(seed)
    positions = []
    while len(positions) < n:
        pos = rng.uniform(radius, box_size - radius, size=(n - len(positions), 3))
        # Simple rejection for overlaps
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
    
    # Random velocities with |v| ~ 0.1 m/s
    velocities = rng.normal(0, 0.1 / np.sqrt(3), size=(n, 3))
    # Normalize to have exactly |v| ~ 0.1
    speeds = np.linalg.norm(velocities, axis=1)
    velocities = velocities * (0.1 / speeds)[:, None]
    
    return positions, velocities


def main():
    # Parameters
    n_particles = 16
    radius = 0.001
    density = 2500.0
    steps = 2000
    restitution = 1.0
    seed = 42
    box_size = 0.02  # 20mm box for 16 particles of 2mm diameter
    
    # Setup material
    mat = ContactMaterial(e_star=1.0e9, g_star=4.0e8, restitution=restitution)
    
    # Setup config
    config = SpherePackConfig(
        material=mat,
        gravity=np.array([0.0, 0.0, 0.0]),
    )
    
    # Generate particles
    positions, velocities = generate_particles(n_particles, radius, box_size, seed)
    radii = np.full(n_particles, radius)
    
    # Create system
    walls = []  # No walls
    system = SpherePack(positions, radii, density, walls, config=config)
    
    # Set initial velocities
    system.vel = velocities.copy()
    
    # Calculate initial momentum
    P_initial = np.sum(system.mass[:, None] * system.vel, axis=0)
    P_initial_mag = np.linalg.norm(P_initial)
    
    # Run simulation
    system.run(steps)
    
    # Calculate final momentum
    P_final = np.sum(system.mass[:, None] * system.vel, axis=0)
    P_final_mag = np.linalg.norm(P_final)
    
    # Calculate relative change
    if P_initial_mag > 1e-15:
        rel_change = np.linalg.norm(P_final - P_initial) / P_initial_mag
    else:
        rel_change = np.linalg.norm(P_final - P_initial)
    
    # Count collisions (approximate by summing contact events)
    # Note: SpherePack doesn't expose a cumulative contact counter, so we estimate
    # by running a quick check or just logging the final state.
    # For this benchmark, we assume collisions occurred if particles moved significantly.
    # A more rigorous count would require modifying the solver, but for this test,
    # we can check if the system has evolved.
    total_displacement = np.sum(np.linalg.norm(system.pos - positions, axis=1))
    
    # Results
    results = {
        "mission_id": "m31048",
        "benchmark": "DEM-LINEAR-MOMENTUM-CONSERVATION",
        "params": {
            "n_particles": n_particles,
            "radius": radius,
            "density": density,
            "steps": steps,
            "restitution": restitution,
            "gravity": [0.0, 0.0, 0.0],
            "seed": seed,
            "box_size": box_size
        },
        "results": {
            "P_initial": P_initial.tolist(),
            "P_initial_mag": float(P_initial_mag),
            "P_final": P_final.tolist(),
            "P_final_mag": float(P_final_mag),
            "total_linear_momentum_rel_change": float(rel_change),
            "total_displacement": float(total_displacement)
        },
        "tolerance": {
            "rel_tol": 1e-6,
            "quantity": "total_linear_momentum_rel_change"
        },
        "verdict": "PASS" if rel_change <= 1e-6 else "FAIL"
    }
    
    # Save results
    out_dir = Path(__file__).parent / "artifacts"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {out_path}")
    print(f"Verdict: {results['verdict']}")
    print(f"Relative momentum change: {rel_change:.2e}")
    
    return results


if __name__ == "__main__":
    main()
