"""
TensorDEM: Uniaxial Creep Test Simulation
Validates creep constitutive law.
"""
import numpy as np
import json
import os
from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle
from TensorDEM.models.cohesive_bond import CohesiveBond
from TensorDEM.models.creep_law import CreepLaw
from TensorDEM.utils.servo import ServoController

def create_creep_specimen(engine: DEMEngine, length: float = 0.02, width: float = 0.02, height: float = 0.04,
                          particle_radius: float = 0.002, kn: float = 1e6, ks: float = 1e6,
                          sigma_n_max: float = 5e6, sigma_s_max: float = 10e6):
    """Create a cylindrical/cubic specimen for creep testing."""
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

def run_creep_test(stress_level: float, temperature: float, confining_pressure: float = 0.0):
    """Run a single creep test."""
    engine = DEMEngine(dt=1e-6, damping=0.5)
    
    # Create specimen
    particles = create_creep_specimen(
        engine,
        length=0.02,
        width=0.02,
        height=0.04,
        particle_radius=0.002,
        kn=1e6,
        ks=1e6,
        sigma_n_max=5e6,
        sigma_s_max=10e6
    )
    
    # Add loading plates (walls)
    top_plate = Particle(
        pid=-1,
        x=0.01, y=0.01, z=0.04,
        radius=0.01,
        density=1000.0,
        is_wall=True,
        wall_velocity_z=-0.001  # Loading velocity
    )
    engine.add_particle(top_plate)
    
    bottom_plate = Particle(
        pid=-1,
        x=0.01, y=0.01, z=0.0,
        radius=0.01,
        density=1000.0,
        is_wall=True
    )
    engine.add_particle(bottom_plate)
    
    # Add confining walls (if needed)
    if confining_pressure > 0:
        # Left wall
        left_wall = Particle(
            pid=-1,
            x=0.0, y=0.01, z=0.02,
            radius=0.02,
            density=1000.0,
            is_wall=True,
            wall_velocity_x=0.001
        )
        engine.add_particle(left_wall)
        
        # Right wall
        right_wall = Particle(
            pid=-1,
            x=0.02, y=0.01, z=0.02,
            radius=0.02,
            density=1000.0,
            is_wall=True,
            wall_velocity_x=-0.001
        )
        engine.add_particle(right_wall)
        
        # Configure servo
        engine.servo = ServoController(Kp=100.0, Ki=10.0)
        engine.servo.target_pressure = confining_pressure
    
    # Configure creep law
    engine.creep_law = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=3.0)
    
    # Run simulation
    max_steps = 50000
    strain_history = []
    time_history = []
    
    for step in range(max_steps):
        engine.step()
        
        # Calculate strain
        strain = engine.calculate_strain()
        strain_history.append(strain)
        time_history.append(engine.time)
        
        if step % 5000 == 0:
            print(f"Step {step}: Strain={strain:.4e}, Time={engine.time:.4f}")
        
        # Stop if strain gets too large
        if strain > 0.1:
            break
    
    # Calculate steady-state strain rate
    # Use the last 20% of data
    n_data = len(strain_history)
    start_idx = int(n_data * 0.8)
    if n_data > 10:
        dt_strain = (strain_history[-1] - strain_history[start_idx]) / (time_history[-1] - time_history[start_idx])
    else:
        dt_strain = 0.0
    
    print(f"Steady-state strain rate: {dt_strain:.4e} 1/s")
    
    return {
        "stress": stress_level,
        "temperature": temperature,
        "confining_pressure": confining_pressure,
        "strain_rate": dt_strain,
        "final_strain": strain_history[-1] if strain_history else 0.0,
        "steps": step,
        "time": engine.time
    }

def run_creep_series():
    """Run a series of creep tests at different stress levels."""
    stress_levels = [0.3e6, 0.5e6, 1.0e6, 2.0e6, 3.0e6]  # Pa
    temperature = -10.0  # Celsius
    confining_pressure = 0.0
    
    results = []
    for stress in stress_levels:
        print(f"\nRunning creep test at stress={stress/1e6:.1f} MPa")
        result = run_creep_test(stress, temperature, confining_pressure)
        results.append(result)
    
    return results

if __name__ == "__main__":
    results = run_creep_series()
    print(json.dumps(results, indent=2))
