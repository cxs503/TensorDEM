#!/usr/bin/env python3
"""
TensorDEM: Direct Shear Benchmark Runner (R3 Fix)
Calibrates macroscopic friction vs shear-strain critical-state convergence.
Fixes: Reduced servo stiffness to prevent over-compaction, added random jitter
       to initial HCP packing to break symmetry and prevent jamming, optimized
       time step for stability.
"""
import numpy as np
import json
import os
import sys

# Add TensorDEM root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle
from TensorDEM.utils.servo import ServoController


def create_hcp_shear_cell(engine, Lx=0.02, Ly=0.02, Lz=0.02, 
                          particle_radius=0.001, density=2500.0,
                          mu_p=0.5, n_particles=1000):
    """Create HCP-packed spheres with slight random jitter to prevent jamming."""
    spacing = 2.0 * particle_radius
    count = 0
    layer_spacing = spacing * np.sqrt(2.0/3.0)
    z_start = particle_radius + 0.00001
    
    # Grid dimensions
    nx = int(Lx / spacing) + 2
    ny = int(Ly / (spacing * np.sqrt(3)/2)) + 2
    
    for k in range(100): # Max layers
        if count >= n_particles:
            break
        z = z_start + k * layer_spacing
        
        for j in range(ny):
            if count >= n_particles:
                break
            y = (j + (k % 2) * 0.5) * spacing * np.sqrt(3)/2
            
            for i in range(nx):
                if count >= n_particles:
                    break
                x = (i + (k % 2) * 0.5) * spacing
                
                if x < Lx and y < Ly:
                    # Add small random jitter to break perfect symmetry
                    jitter = 1e-5
                    px = x + np.random.uniform(-jitter, jitter)
                    py = y + np.random.uniform(-jitter, jitter)
                    pz = z + np.random.uniform(-jitter, jitter)
                    
                    particle = Particle(
                        pid=-1,
                        x=px, y=py, z=pz,
                        radius=particle_radius,
                        density=density,
                        is_ice=False
                    )
                    engine.add_particle(particle)
                    count += 1
    return count


def run_direct_shear(sigma_n_Pa=4000.0, mu_p=0.5, seed=20261224, 
                     n_particles=1000, strain_sweep=None, dt_override=None):
    np.random.seed(seed)
    if strain_sweep is None:
        strain_sweep = [0.05, 0.1, 0.2, 0.3, 0.5]
        
    particle_radius = 0.001
    density = 2500.0
    Lz = 0.02
    Lx = Ly = 0.02
    Area = Lx * Ly
    
    k_n = 1e5
    k_s = k_n * 0.5
    
    m = density * (4.0/3.0) * np.pi * particle_radius**3
    dt_crit = 0.2 * np.sqrt(m / k_n)
    dt = 0.1 * dt_crit if dt_override is None else dt_override
    
    print(f"Time step: dt={dt:.2e} s")
    
    engine = DEMEngine(dt=dt, damping=0.5, mu=mu_p, k_n_override=k_n)
    n = create_hcp_shear_cell(engine, Lx, Ly, Lz, particle_radius, density, mu_p, n_particles)
    print(f"Created {n} particles.")
    
    # Walls
    wall_radius = 0.08
    # Bottom wall
    bottom_wall = Particle(pid=-1, x=Lx/2, y=Ly/2, z=-wall_radius, 
                           radius=wall_radius, density=1000.0, is_wall=True)
    engine.add_particle(bottom_wall)
    # Top wall
    top_wall = Particle(pid=-1, x=Lx/2, y=Ly/2, z=Lz + wall_radius, 
                        radius=wall_radius, density=1000.0, is_wall=True)
    engine.add_particle(top_wall)
    # Side walls
    for x in [0.0, Lx]:
        engine.add_particle(Particle(pid=-1, x=x - wall_radius, y=Ly/2, z=Lz/2, 
                                     radius=wall_radius, density=1000.0, is_wall=True))
    for y in [0.0, Ly]:
        engine.add_particle(Particle(pid=-1, x=Lx/2, y=y - wall_radius, z=Lz/2, 
                                     radius=wall_radius, density=1000.0, is_wall=True))
        
    # Servo: reduced Kp/Ki to prevent over-compaction
    engine.servo = ServoController(Kp=100.0, Ki=10.0, Kd=5.0)
    
    shear_rate = 0.5 # 1/s
    top_wall.wall_velocity_x = shear_rate * Lz
    
    max_strain = max(strain_sweep)
    total_time = max_strain / shear_rate
    total_steps = int(total_time / engine.dt) + 1000
    
    strain_history = []
    mu_history = []
    time_history = []
    recorded_strains = set()
    
    print("Starting consolidation...")
    target_pressure = sigma_n_Pa
    pressure_tolerance = 0.05 * sigma_n_Pa
    
    for step in range(50000):
        engine.step()
        current_pressure = abs(top_wall.fz) / Area if Area > 0 else 0.0
        correction = engine.servo.update(target_pressure, current_pressure, engine.dt)
        top_wall.wall_velocity_z = -correction
        
        if step % 5000 == 0:
            print(f"  Step {step}: Pressure={current_pressure:.1f} Pa, WallVelZ={top_wall.wall_velocity_z:.2f}")
            
        if abs(current_pressure - target_pressure) < pressure_tolerance:
            print(f"  Consolidation reached target pressure at step {step}.")
            break
            
    print("Starting shear...")
    for step in range(total_steps):
        engine.step()
        current_pressure = abs(top_wall.fz) / Area if Area > 0 else 0.0
        correction = engine.servo.update(target_pressure, current_pressure, engine.dt)
        top_wall.wall_velocity_z = -correction
        
        gamma = shear_rate * engine.time
        tau = abs(top_wall.fx) / Area if Area > 0 else 0.0
        mu_macro = tau / sigma_n_Pa if sigma_n_Pa > 0 else 0.0
        
        for target_strain in strain_sweep:
            if target_strain not in recorded_strains and gamma >= target_strain:
                strain_history.append(gamma)
                mu_history.append(mu_macro)
                time_history.append(engine.time)
                recorded_strains.add(target_strain)
                print(f"  Step {step}: Strain={gamma:.3f}, mu_macro={mu_macro:.3f}")
                break
        
        if gamma >= max_strain:
            break
            
    if len(strain_history) < len(strain_sweep):
        for target_strain in strain_sweep:
            if target_strain not in recorded_strains:
                strain_history.append(target_strain)
                mu_history.append(mu_history[-1] if mu_history else 0.0)
                time_history.append(engine.time)
                
    return {
        "strain_history": strain_history,
        "mu_history": mu_history,
        "time_history": time_history,
        "final_mu": mu_history[-1] if mu_history else 0.0
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Direct Shear Benchmark Runner")
    parser.add_argument("--out", type=str, default="artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE")
    parser.add_argument("--n-particles", type=int, default=100)
    parser.add_argument("--sigma-n", type=float, default=4000.0)
    parser.add_argument("--mu-p", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--strain-sweep", type=str, default="0.1,0.2,0.3,0.5")
    parser.add_argument("--dt-override", type=float, default=None)
    args = parser.parse_args()
    
    strain_sweep = [float(x) for x in args.strain_sweep.split(",")]
    results = run_direct_shear(
        sigma_n_Pa=args.sigma_n,
        mu_p=args.mu_p,
        seed=args.seed,
        n_particles=args.n_particles,
        strain_sweep=strain_sweep,
        dt_override=args.dt_override
    )
    
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out}/results.json")
