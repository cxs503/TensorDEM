#!/usr/bin/env python3
"""
TensorDEM: Simplified 3-Point Bending Test (Fast)
Uses fewer particles for quick validation.
"""
import numpy as np
import json
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle
from TensorDEM.models.cohesive_bond import CohesiveBond
from TensorDEM.models.creep_law import CreepLaw

def create_simplified_bending_specimen(engine, length=0.05, width=0.01, height=0.01, 
                                       particle_radius=0.005, kn=1e6, ks=1e6,
                                       sigma_n_max=1.5e6, sigma_s_max=2.0e6):
    """Create a simplified 3-point bending specimen with fewer particles."""
    spacing = particle_radius * 2.0
    
    # Generate particles in a grid (reduced count)
    nx = int(length / spacing)
    ny = int(width / spacing)
    nz = int(height / spacing)
    
    bond_id = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x = i * spacing
                y = j * spacing
                z = k * spacing
                
                particle = Particle(
                    pid=-1,
                    x=x, y=y, z=z,
                    radius=particle_radius,
                    density=900.0,
                    is_ice=True
                )
                engine.add_particle(particle)
    
    # Create bonds between neighbors
    particles = engine.particles
    n = len(particles)
    
    for i in range(n):
        p1 = particles[i]
        for j in range(i + 1, n):
            p2 = particles[j]
            
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            dz = p2.z - p1.z
            dist = np.sqrt(dx**2 + dy**2 + dz**2)
            
            if dist < spacing * 1.5:
                area = np.pi * particle_radius**2
                bond = CohesiveBond(
                    bond_id=bond_id,
                    pid1=p1.pid,
                    pid2=p2.pid,
                    kn=kn,
                    ks=ks,
                    sigma_n_max=sigma_n_max,
                    sigma_s_max=sigma_s_max,
                    area=area
                )
                engine.add_bond(bond)
                bond_id += 1
    
    return particles

def run_simplified_bending_test():
    """Run simplified 3-point bending simulation."""
    engine = DEMEngine(dt=1e-5, damping=0.5)
    
    # Create specimen
    particles = create_simplified_bending_specimen(
        engine,
        length=0.05,
        width=0.01,
        height=0.01,
        particle_radius=0.005,
        kn=1e6,
        ks=1e6,
        sigma_n_max=1.5e6,
        sigma_s_max=2.0e6
    )
    
    print(f"Created {len(particles)} particles")
    for p in particles:
        print(f"  Particle {p.pid}: x={p.x:.3f}, y={p.y:.3f}, z={p.z:.3f}")
    
    # Add loading plate (wall) - positioned to overlap with top particles
    loading_plate = Particle(
        pid=-1,
        x=0.025, y=0.005, z=0.002,  # Very close to top particles at z=0.0
        radius=0.005,
        density=1000.0,
        is_wall=True,
        wall_velocity_z=-0.1  # Faster velocity
    )
    engine.add_particle(loading_plate)
    print(f"Loading plate: x={loading_plate.x:.3f}, y={loading_plate.y:.3f}, z={loading_plate.z:.3f}")
    
    # Add supports (walls)
    support1 = Particle(
        pid=-1,
        x=0.0125, y=0.005, z=0.0,
        radius=0.0025,
        density=1000.0,
        is_wall=True
    )
    engine.add_particle(support1)
    
    support2 = Particle(
        pid=-1,
        x=0.0375, y=0.005, z=0.0,
        radius=0.0025,
        density=1000.0,
        is_wall=True
    )
    engine.add_particle(support2)
    
    # Run simulation
    max_steps = 5000
    peak_force = 0.0
    
    for step in range(max_steps):
        engine.step()
        
        # Calculate force on loading plate
        force_z = sum(p.fz for p in engine.particles if not p.is_wall and abs(p.z - 0.0) < 0.01)
        peak_force = max(peak_force, abs(force_z))
        
        if step % 500 == 0:
            print(f"Step {step}: Force={abs(force_z):.2f} N, Plate z={loading_plate.z:.4f}")
        
        if peak_force > 50.0:
            break
    
    # Calculate flexural strength
    L = 0.025  # Support span
    b = 0.01   # Width
    h = 0.01   # Height
    sigma_f = 3 * peak_force * L / (2 * b * h**2)
    
    print(f"Peak Force: {peak_force:.2f} N")
    print(f"Flexural Strength: {sigma_f:.2e} Pa")
    
    return {
        "peak_force": peak_force,
        "flexural_strength": sigma_f,
        "steps": step,
        "time": engine.time,
        "num_particles": len(particles)
    }

if __name__ == "__main__":
    results = run_simplified_bending_test()
    print(json.dumps(results, indent=2))
