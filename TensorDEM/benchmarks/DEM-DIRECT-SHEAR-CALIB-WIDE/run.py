"""
TensorDEM: Direct Shear Calibration Benchmark
Calibrates mu_p to match target mu_macro = 0.38 (GDR MiDi).

Fixes applied (R1):
1. Fixed packing function: grid spacing >= 2*radius to avoid massive overlaps
2. Increased contact stiffness via k_n_override for quasi-static DEM
3. Body force support added to engine for compression
4. Force-based compression using body forces (no walls needed)
"""
import numpy as np
import json
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle


def pack_spheres(n_particles, box_size, radius, seed=20261112):
    """Pack spheres in a box using simple cubic grid with proper spacing."""
    np.random.seed(seed)
    particles = []
    
    n_per_side = int(np.ceil(n_particles ** (1.0/3.0)))
    spacing = max(2.0 * radius, box_size[0] / n_per_side)
    
    x_coords = np.linspace(radius + spacing/2, box_size[0] - radius - spacing/2, n_per_side)
    y_coords = np.linspace(radius + spacing/2, box_size[1] - radius - spacing/2, n_per_side)
    z_coords = np.linspace(radius + spacing/2, box_size[2] - radius - spacing/2, n_per_side)
    
    grid_points = []
    for x in x_coords:
        for y in y_coords:
            for z in z_coords:
                grid_points.append((x, y, z))
    
    np.random.shuffle(grid_points)
    selected_points = grid_points[:n_particles]
    
    jitter = spacing * 0.1
    for x, y, z in selected_points:
        x_j = x + np.random.uniform(-jitter, jitter)
        y_j = y + np.random.uniform(-jitter, jitter)
        z_j = z + np.random.uniform(-jitter, jitter)
        x_j = max(radius + 1e-6, min(box_size[0] - radius - 1e-6, x_j))
        y_j = max(radius + 1e-6, min(box_size[1] - radius - 1e-6, y_j))
        z_j = max(radius + 1e-6, min(box_size[2] - radius - 1e-6, z_j))
        
        particles.append(Particle(
            pid=-1, x=x_j, y=y_j, z=z_j,
            radius=radius, density=2500.0, is_ice=False
        ))
    
    return particles


def run_direct_shear(mu_p, sigma_n_target, n_particles, box_size, radius, dt, max_steps, seed=20261112):
    """Run a direct shear simulation with force-based compression."""
    k_n = 5e6  # High stiffness for quasi-static DEM
    
    engine = DEMEngine(dt=dt, damping=0.7, mu=mu_p, k_n_override=k_n)
    
    # Pack particles
    particles = pack_spheres(n_particles, box_size, radius, seed)
    for p in particles:
        engine.add_particle(p)
    
    area = box_size[0] * box_size[2]
    n_particles_actual = len(particles)
    
    # Phase 1: Force-based compression
    # Apply constant downward force to all particles to reach target pressure
    # F_total = sigma_n * area, F_per_particle = F_total / n_particles
    target_force_per_particle = sigma_n_target * area / n_particles_actual
    
    compression_steps = max_steps // 3
    pressure_history = []
    reached_target = False
    
    for step in range(compression_steps):
        # Apply body forces (downward) to all particles
        engine.clear_body_forces()
        for p in particles:
            engine.apply_body_force(p.pid, fy=-target_force_per_particle)
        
        engine.step()
        
        # Calculate current pressure from particle forces
        f_y_total = 0.0
        for p in particles:
            f_y_total += p.fy
        current_pressure = abs(f_y_total) / area
        pressure_history.append(current_pressure)
        
        if current_pressure >= sigma_n_target * 0.95:
            # Reached target, stop applying force
            engine.clear_body_forces()
            for settle in range(200):
                engine.step()
            reached_target = True
            break
    
    # Phase 2: Shear at constant velocity
    # Apply shear force to all particles in x direction
    tau_samples = []
    sigma_n_samples = []
    mu_macro_samples = []
    
    for step in range(compression_steps, max_steps):
        # Apply shear force (small constant force to initiate shear)
        engine.clear_body_forces()
        for p in particles:
            engine.apply_body_force(p.pid, fx=0.01)
        
        engine.step()
        
        # Calculate shear and normal forces
        f_x_total = 0.0
        f_y_total = 0.0
        for p in particles:
            f_x_total += p.fx
            f_y_total += p.fy
        
        tau = abs(f_x_total) / area
        sigma_n = abs(f_y_total) / area
        
        if sigma_n > 10.0:
            mu_macro = tau / sigma_n
            tau_samples.append(tau)
            sigma_n_samples.append(sigma_n)
            mu_macro_samples.append(mu_macro)
    
    # Compute steady-state averages
    if len(tau_samples) > 10:
        n_skip = max(1, len(tau_samples) // 5)
        tau_avg = np.mean(tau_samples[n_skip:])
        sigma_n_avg = np.mean(sigma_n_samples[n_skip:])
        mu_macro_avg = np.mean(mu_macro_samples[n_skip:])
    else:
        tau_avg = np.mean(tau_samples) if tau_samples else 0.0
        sigma_n_avg = np.mean(sigma_n_samples) if sigma_n_samples else 0.0
        mu_macro_avg = np.mean(mu_macro_samples) if mu_macro_samples else 0.0
    
    if not reached_target and sigma_n_avg < sigma_n_target * 0.5:
        return {
            "mu_p": mu_p, "mu_macro": mu_macro_avg, "tau": tau_avg,
            "sigma_n": sigma_n_avg, "steps": max_steps,
            "status": "low_pressure", "pressure_history": pressure_history[:10]
        }
    
    return {
        "mu_p": mu_p, "mu_macro": mu_macro_avg, "tau": tau_avg,
        "sigma_n": sigma_n_avg, "steps": max_steps,
        "status": "ok" if reached_target else "partial_pressure",
        "pressure_history": pressure_history[:10]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default='results.json')
    parser.add_argument('--mu', type=float, default=None)
    parser.add_argument('--ladder', type=str, default='0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0')
    args = parser.parse_args()
    
    sigma_n_target = 4000.0
    n_particles = 1000
    box_size = [0.1, 0.1, 0.1]
    radius = 0.002
    dt = 1e-5
    max_steps = 5000
    
    if args.mu is not None:
        ladder = [args.mu]
    else:
        ladder = [float(x) for x in args.ladder.split(',')]
    
    results = []
    for mu_p in ladder:
        print(f"Running mu_p = {mu_p}...")
        res = run_direct_shear(mu_p, sigma_n_target, n_particles, box_size, radius, dt, max_steps)
        if res:
            results.append(res)
            print(f"  sigma_n = {res['sigma_n']:.1f} Pa, mu_macro = {res['mu_macro']:.4f}, status={res.get('status', 'unknown')}")
        else:
            print(f"  FAILED")
    
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
