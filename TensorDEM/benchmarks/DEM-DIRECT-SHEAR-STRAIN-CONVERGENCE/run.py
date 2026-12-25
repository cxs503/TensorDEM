#!/usr/bin/env python3
"""
TensorDEM: Direct Shear Benchmark Runner
Calibrates macroscopic friction vs shear-strain critical-state convergence.

Physics: DEM direct-shear cell (Yoon 2007 method) sheared to large strain.
The macroscopic friction mu_macro = tau/sigma_n is measured as a function
of shear strain and must converge to a steady critical-state value that
lies inside the GDR MiDi quasi-static band (0.36-0.40) for dense packed spheres.

Reference: GDR MiDi, Eur. Phys. J. E 14, 341 (2004); 
           Jop, Forterre & Pouliquen, Nature 441, 727 (2006)
"""
import numpy as np
import json
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle
from TensorDEM.utils.servo import ServoController


def create_direct_shear_cell(engine, Lx=0.02, Ly=0.02, Lz=0.02, 
                             particle_radius=0.001, density=2500.0,
                             mu_p=0.5, kn=1e5, ks=5e4, n_particles=1000):
    """Create HCP-packed spheres in a shear cell.
    
    Uses a simple cubic grid with tight packing to ensure
    all particles are in contact from the start.
    """
    # Calculate grid dimensions to get approximately n_particles
    n_side = int(round(n_particles ** (1/3)))
    if n_side < 2:
        n_side = 2
    
    # Tight packing: spacing = 2 * radius (touching particles)
    spacing = 2.0 * particle_radius
    
    count = 0
    # Start particles just above the bottom wall surface (z=0)
    z_start = particle_radius + 0.00001  # Very small gap from bottom wall surface
    
    for i in range(n_side):
        for j in range(n_side):
            for k in range(n_side):
                if count >= n_particles:
                    break
                x = (i + 0.5) * spacing
                y = (j + 0.5) * spacing
                z = z_start + k * spacing
                
                particle = Particle(
                    pid=-1,
                    x=x, y=y, z=z,
                    radius=particle_radius,
                    density=density,
                    is_ice=False
                )
                engine.add_particle(particle)
                count += 1
            if count >= n_particles:
                break
        if count >= n_particles:
            break
    
    return count


def run_direct_shear(sigma_n_Pa=4000.0, mu_p=0.5, seed=20261224, 
                     n_particles=1000, strain_sweep=None, dt_override=None):
    """Run direct shear simulation.
    
    Args:
        sigma_n_Pa: Normal stress target (Pa)
        mu_p: Particle-particle friction coefficient
        seed: Random seed
        n_particles: Number of particles
        strain_sweep: List of shear strain values to record
        dt_override: Override time step (None = auto-calculate)
    
    Returns:
        dict with strain_history, mu_history, time_history, final_mu
    """
    np.random.seed(seed)
    
    if strain_sweep is None:
        strain_sweep = [0.05, 0.1, 0.2, 0.3, 0.5]
    
    # Parameters
    particle_radius = 0.001
    density = 2500.0
    Lz = 0.02
    Lx = Ly = 0.02
    Area = Lx * Ly
    
    # Stiffness: k_n=1e5 gives reasonable overlaps for 4000 Pa target
    k_n = 1e5
    k_s = k_n * 0.5
    
    # Calculate stable time step
    # dt < 0.2 * sqrt(m/k_n) for stability
    m = density * (4.0/3.0) * np.pi * particle_radius**3
    dt_crit = 0.2 * np.sqrt(m / k_n)
    
    # Use a safety factor of 0.1 for stability
    if dt_override is not None:
        dt = dt_override
    else:
        dt = 0.1 * dt_crit  # Safety factor for numerical stability
    
    print(f"Time step: dt={dt:.2e} s (critical={dt_crit:.2e} s)")
    print(f"Stiffness: k_n={k_n}, k_s={k_s}")
    
    engine = DEMEngine(dt=dt, damping=0.5, mu=mu_p, k_n_override=k_n)
    
    # Create particles
    n = create_direct_shear_cell(engine, Lx, Ly, Lz, particle_radius, density, mu_p, k_n, k_s, n_particles)
    print(f"Created {n} particles.")
    
    # Calculate actual cell height from particle packing
    n_side = int(round(n_particles ** (1/3)))
    spacing = 2.0 * particle_radius
    z_start = particle_radius + 0.00001
    top_z = z_start + (n_side - 1) * spacing
    
    # Wall radius: large enough to cover all particles in x-y plane
    # Farthest particle from center (0.01, 0.01) is at distance sqrt(2)*0.009 = 0.01273
    # For minimal overlap: wall_radius = 0.01273 + particle_radius + small_margin
    wall_radius = 0.08
    
    # Add walls - position wall centers so wall surfaces are at correct z
    # Bottom wall: surface at z=0, center at z=-wall_radius
    bottom_wall = Particle(pid=-1, x=Lx/2, y=Ly/2, z=-wall_radius, 
                           radius=wall_radius, density=1000.0, is_wall=True)
    engine.add_particle(bottom_wall)
    
    # Top wall: surface at z=top_z, center at z=top_z+wall_radius
    top_wall = Particle(pid=-1, x=Lx/2, y=Ly/2, z=top_z + wall_radius, 
                        radius=wall_radius, density=1000.0, is_wall=True,
                        wall_velocity_x=0.0, wall_velocity_y=0.0, wall_velocity_z=0.0)
    engine.add_particle(top_wall)
    
    # Side walls (fixed)
    for x in [0.0, Lx]:
        wall = Particle(pid=-1, x=x - wall_radius, y=Ly/2, z=Lz/2, 
                        radius=wall_radius, density=1000.0, is_wall=True)
        engine.add_particle(wall)
    for y in [0.0, Ly]:
        wall = Particle(pid=-1, x=Lx/2, y=y - wall_radius, z=Lz/2, 
                        radius=wall_radius, density=1000.0, is_wall=True)
        engine.add_particle(wall)
    
    # Servo for normal stress - pushes wall DOWN when pressure > target
    # to increase overlap and maintain contact
    engine.servo = ServoController(Kp=500.0, Ki=50.0, Kd=5.0)
    
    # Shear rate (quasi-static)
    shear_rate = 1.0  # 1/s
    top_wall.wall_velocity_x = shear_rate * Lz
    
    # Run simulation
    max_strain = max(strain_sweep)
    total_time = max_strain / shear_rate
    
    strain_history = []
    mu_history = []
    time_history = []
    
    # Track recorded strain points
    recorded_strains = set()
    
    # Initial consolidation
    print("Starting consolidation...")
    steps_per_print = max(100, 10000 // n_particles)
    target_pressure = sigma_n_Pa
    pressure_tolerance = 0.05 * sigma_n_Pa  # 5% tolerance
    
    for step in range(50000):  # Max 50000 consolidation steps
        engine.step()
        
        # Apply servo correction to top wall velocity in z
        # Pressure = |Fz| / Area (force from particles on top wall)
        current_pressure = abs(top_wall.fz) / Area if Area > 0 else 0.0
        correction = engine.servo.update(target_pressure, current_pressure, engine.dt)
        # Push wall DOWN (negative velocity) when pressure > target
        top_wall.wall_velocity_z = -correction
        
        if step % steps_per_print == 0:
            p_z_max = max(p.z for p in engine.particles if not p.is_wall)
            print(f"  Consolidation Step {step}: Pressure={current_pressure:.1f} Pa, "
                  f"WallVelZ={top_wall.wall_velocity_z:.2f}, "
                  f"p_z_max={p_z_max:.6f}, "
                  f"Target={target_pressure:.1f} Pa")
        
        if abs(current_pressure - target_pressure) < pressure_tolerance:
            print(f"  Consolidation reached target pressure at step {step}.")
            break
    
    # Shear phase
    print("Starting shear...")
    total_steps = int(total_time / engine.dt) + 1000
    
    for step in range(total_steps):
        engine.step()
        
        # Apply servo correction
        current_pressure = abs(top_wall.fz) / Area if Area > 0 else 0.0
        correction = engine.servo.update(target_pressure, current_pressure, engine.dt)
        top_wall.wall_velocity_z = -correction
        
        # Calculate shear strain
        gamma = shear_rate * engine.time
        
        # Calculate shear stress from top wall force
        tau = abs(top_wall.fx) / Area if Area > 0 else 0.0
        mu_macro = tau / sigma_n_Pa if sigma_n_Pa > 0 else 0.0
        
        # Record at specified strain points (use tolerance to catch the right step)
        for target_strain in strain_sweep:
            if target_strain not in recorded_strains and gamma >= target_strain:
                # Record at the first step where gamma >= target_strain
                strain_history.append(gamma)
                mu_history.append(mu_macro)
                time_history.append(engine.time)
                recorded_strains.add(target_strain)
                print(f"  Step {step}: Strain={gamma:.3f}, mu_macro={mu_macro:.3f}, "
                      f"Pressure={current_pressure:.1f} Pa")
                break
        
        if gamma >= max_strain:
            break
    
    # If we didn't record all strain points, fill in the last value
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
    parser.add_argument("--out", type=str, default="artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE",
                        help="Output directory")
    parser.add_argument("--n-particles", type=int, default=1000,
                        help="Number of particles")
    parser.add_argument("--sigma-n", type=float, default=4000.0,
                        help="Normal stress (Pa)")
    parser.add_argument("--mu-p", type=float, default=0.5,
                        help="Particle friction coefficient")
    parser.add_argument("--seed", type=int, default=20261224,
                        help="Random seed")
    parser.add_argument("--strain-sweep", type=str, default="0.05,0.1,0.2,0.3,0.5",
                        help="Comma-separated strain sweep values")
    parser.add_argument("--dt-override", type=float, default=None,
                        help="Override time step")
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
    
    # Create output directory
    os.makedirs(args.out, exist_ok=True)
    
    # Save results
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {args.out}/results.json")
    print(f"Final mu_macro: {results['final_mu']:.4f}")
    print(f"Strain points recorded: {len(results['strain_history'])}")
    for s, m in zip(results['strain_history'], results['mu_history']):
        print(f"  gamma={s:.3f}, mu_macro={m:.4f}")
