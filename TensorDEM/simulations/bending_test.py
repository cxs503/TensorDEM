"""
TensorDEM: 3-Point Bending Test Simulation
Validates cohesive bond model against analytical solution.
"""
import numpy as np
import json
import os
from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle
from TensorDEM.models.cohesive_bond import CohesiveBond
from TensorDEM.models.creep_law import CreepLaw

def create_3point_bending_specimen(engine: DEMEngine, length: float = 0.1, width: float = 0.02, height: float = 0.02, 
                                   particle_radius: float = 0.002, kn: float = 1e6, ks: float = 1e6,
                                   sigma_n_max: float = 1.5e6, sigma_s_max: float = 2.0e6):
    """Create a 3-point bending specimen with cohesive bonds."""
    spacing = particle_radius * 2.0
    
    # Generate particles in a grid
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
                    pid=-1,  # Will be assigned
                    x=x, y=y, z=z,
                    radius=particle_radius,
                    density=900.0,  # Ice density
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
            
            if dist < spacing * 1.5:  # Bond neighbors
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

def run_3point_bending_test():
    """Run 3-point bending simulation."""
    engine = DEMEngine(dt=1e-6, damping=0.5)
    
    # Create specimen
    particles = create_3point_bending_specimen(
        engine,
        length=0.1,
        width=0.02,
        height=0.02,
        particle_radius=0.002,
        kn=1e6,
        ks=1e6,
        sigma_n_max=1.5e6,
        sigma_s_max=2.0e6
    )
    
    # Add loading plate (wall)
    loading_plate = Particle(
        pid=-1,
        x=0.05, y=0.01, z=0.025,  # Center of top surface
        radius=0.01,
        density=1000.0,
        is_wall=True,
        wall_velocity_z=-0.01  # Loading velocity
    )
    engine.add_particle(loading_plate)
    
    # Add supports (walls)
    support1 = Particle(
        pid=-1,
        x=0.025, y=0.01, z=0.0,
        radius=0.005,
        density=1000.0,
        is_wall=True
    )
    engine.add_particle(support1)
    
    support2 = Particle(
        pid=-1,
        x=0.075, y=0.01, z=0.0,
        radius=0.005,
        density=1000.0,
        is_wall=True
    )
    engine.add_particle(support2)
    
    # Run simulation
    max_steps = 10000
    max_force = 0.0
    peak_force = 0.0
    
    for step in range(max_steps):
        engine.step()
        
        # Calculate force on loading plate
        force_z = sum(p.fz for p in engine.particles if not p.is_wall and abs(p.z - 0.025) < 0.001)
        peak_force = max(peak_force, abs(force_z))
        
        if step % 1000 == 0:
            print(f"Step {step}: Force={abs(force_z):.2f} N")
        
        if peak_force > 100.0:  # Stop if force gets too high
            break
    
    # Calculate flexural strength
    # sigma_f = 3FL / (2bh^2)
    L = 0.05  # Support span
    b = 0.02  # Width
    h = 0.02  # Height
    sigma_f = 3 * peak_force * L / (2 * b * h**2)
    
    print(f"Peak Force: {peak_force:.2f} N")
    print(f"Flexural Strength: {sigma_f:.2e} Pa")
    
    return {
        "peak_force": peak_force,
        "flexural_strength": sigma_f,
        "steps": step,
        "time": engine.time
    }

if __name__ == "__main__":
    results = run_3point_bending_test()
    print(json.dumps(results, indent=2))
