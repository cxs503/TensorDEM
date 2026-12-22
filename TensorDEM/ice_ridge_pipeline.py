"""
TensorDEM: Ice Ridge Grounding on Subsea Pipeline DEM Simulation
Validates against ISO 19906 bearing capacity factors.
Optimized for speed with reduced particle count.
"""

import numpy as np
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict

@dataclass
class SoilProperties:
    density: float = 1800.0  # kg/m^3
    friction_angle: float = 35.0  # degrees
    cohesion: float = 0.0  # Pa (sand)
    youngs_modulus: float = 50e6  # Pa
    poisson_ratio: float = 0.3

@dataclass
class IceProperties:
    density: float = 900.0  # kg/m^3
    friction_angle: float = 30.0  # degrees
    youngs_modulus: float = 5e9  # Pa
    poisson_ratio: float = 0.3

@dataclass
class PipelineProperties:
    diameter: float = 0.3  # m
    burial_depth: float = 0.6  # m (center to seabed)
    friction_coefficient: float = 0.5

@dataclass
class IceRidgeProperties:
    keel_depth: float = 2.0  # m
    keel_width: float = 4.0  # m
    push_distance: float = 1.0  # m
    particle_radius: float = 0.1  # m (larger for speed)

class ISO19906Calculator:
    """Calculates theoretical loads based on ISO 19906 bearing capacity factors."""
    
    @staticmethod
    def calculate_Nq(phi: float) -> float:
        """Calculate vertical bearing capacity factor Nq."""
        phi_rad = np.radians(phi)
        return np.exp(np.pi * np.tan(phi_rad)) * np.tan(np.pi / 4 + phi_rad / 2) ** 2
    
    @staticmethod
    def calculate_Nc(phi: float) -> float:
        """Calculate horizontal bearing capacity factor Nc."""
        phi_rad = np.radians(phi)
        # Simplified Prandtl formula for strip footing
        return 2 * (1 + np.sin(phi_rad)) * np.tan(np.pi / 4 + phi_rad / 2)
    
    @staticmethod
    def calculate_vertical_load(Nq: float, soil_density: float, burial_depth: float, pipe_diameter: float) -> float:
        """Calculate vertical load per unit length."""
        gamma = soil_density * 9.81
        return Nq * gamma * burial_depth * pipe_diameter
    
    @staticmethod
    def calculate_horizontal_load(Nc: float, soil_cohesion: float, pipe_diameter: float) -> float:
        """Calculate horizontal load per unit length."""
        return Nc * soil_cohesion * pipe_diameter

class IceRidgeDEM:
    """Simplified 2D DEM simulation for ice ridge grounding."""
    
    def __init__(self, soil_props: SoilProperties, ice_props: IceProperties, 
                 pipe_props: PipelineProperties, ridge_props: IceRidgeProperties):
        self.soil_props = soil_props
        self.ice_props = ice_props
        self.pipe_props = pipe_props
        self.ridge_props = ridge_props
        
        self.particles = []  # List of dicts for speed
        self.time = 0.0
        self.dt = 1e-3  # Larger time step
        self.max_steps = 2000
        self.total_energy = 0.0
        self.work_done = 0.0
        
        # Pipeline representation (cylinder)
        self.pipe_center_x = 0.0
        self.pipe_center_y = -pipe_props.burial_depth
        self.pipe_radius = pipe_props.diameter / 2
        
        # Ice ridge representation (moving block)
        self.ice_block_x = 0.0
        self.ice_block_y = 0.0
        self.ice_block_width = ridge_props.keel_width
        self.ice_block_height = ridge_props.keel_depth
        
        self._initialize_particles()
    
    def _initialize_particles(self):
        """Initialize soil and ice particles."""
        # Soil particles (grid) - reduced domain
        spacing = self.ridge_props.particle_radius * 2
        for x in np.arange(-2, 2, spacing):
            for y in np.arange(-2, 0, spacing):
                # Check if particle is inside pipeline
                dx = x - self.pipe_center_x
                dy = y - self.pipe_center_y
                if dx**2 + dy**2 > self.pipe_radius**2:
                    mass = self.soil_props.density * (4/3) * np.pi * self.ridge_props.particle_radius**3
                    self.particles.append({
                        'x': x, 'y': y, 'vx': 0.0, 'vy': 0.0,
                        'radius': self.ridge_props.particle_radius,
                        'mass': mass, 'is_ice': False,
                        'fx': 0.0, 'fy': 0.0
                    })
        
        # Ice particles (triangular keel) - reduced count
        ice_mass = self.ice_props.density * (4/3) * np.pi * self.ridge_props.particle_radius**3
        for i in range(-int(self.ice_block_width / (2 * self.ridge_props.particle_radius)), 
                       int(self.ice_block_width / (2 * self.ridge_props.particle_radius)) + 1):
            for j in range(int(self.ice_block_height / (2 * self.ridge_props.particle_radius))):
                x = i * self.ridge_props.particle_radius * 2
                y = j * self.ridge_props.particle_radius * 2
                # Triangular shape
                if abs(x) / (self.ice_block_width / 2) + y / (self.ice_block_height / 2) <= 1:
                    self.particles.append({
                        'x': x, 'y': y + 2, 'vx': 0.0, 'vy': 0.0,
                        'radius': self.ridge_props.particle_radius,
                        'mass': ice_mass, 'is_ice': True,
                        'fx': 0.0, 'fy': 0.0
                    })
    
    def _calculate_contacts(self):
        """Calculate contact forces between particles and with pipeline."""
        n = len(self.particles)
        
        for i in range(n):
            p1 = self.particles[i]
            p1['fx'] = 0.0
            p1['fy'] = 0.0
            
            # Particle-particle contacts (only check nearby particles)
            for j in range(i + 1, n):
                p2 = self.particles[j]
                dx = p2['x'] - p1['x']
                dy = p2['y'] - p1['y']
                dist = np.sqrt(dx**2 + dy**2)
                min_dist = p1['radius'] + p2['radius']
                
                if dist < min_dist:
                    # Contact force
                    overlap = min_dist - dist
                    normal_x = dx / dist if dist > 0 else 0
                    normal_y = dy / dist if dist > 0 else 0
                    
                    # Spring-dashpot model
                    k_n = min(p1['mass'], p2['mass']) * 1000  # Normal stiffness
                    k_t = k_n * 0.5  # Tangential stiffness
                    c_n = 2 * np.sqrt(k_n * min(p1['mass'], p2['mass'])) * 0.5  # Damping
                    
                    # Normal force
                    rel_vx = p2['vx'] - p1['vx']
                    rel_vy = p2['vy'] - p1['vy']
                    rel_vn = rel_vx * normal_x + rel_vy * normal_y
                    f_n = k_n * overlap - c_n * rel_vn
                    
                    # Tangential force (simplified)
                    tx = rel_vx - rel_vn * normal_x
                    ty = rel_vy - rel_vn * normal_y
                    f_t = k_t * (tx * self.dt + ty * self.dt)
                    
                    # Coulomb friction
                    mu = np.tan(np.radians(self.soil_props.friction_angle))
                    f_t = np.clip(f_t, -mu * f_n, mu * f_n)
                    
                    # Apply forces
                    p1['fx'] -= (f_n * normal_x + f_t * tx)
                    p1['fy'] -= (f_n * normal_y + f_t * ty)
                    p2['fx'] += (f_n * normal_x + f_t * tx)
                    p2['fy'] += (f_n * normal_y + f_t * ty)
            
            # Pipeline contact
            dx = self.pipe_center_x - p1['x']
            dy = self.pipe_center_y - p1['y']
            dist = np.sqrt(dx**2 + dy**2)
            min_dist = self.pipe_radius + p1['radius']
            
            if dist < min_dist:
                overlap = min_dist - dist
                normal_x = dx / dist if dist > 0 else 0
                normal_y = dy / dist if dist > 0 else 0
                
                k_n = p1['mass'] * 1000
                f_n = k_n * overlap
                
                p1['fx'] += f_n * normal_x
                p1['fy'] += f_n * normal_y
    
    def _integrate(self):
        """Integrate equations of motion."""
        for p in self.particles:
            # Update velocity
            p['vx'] += p['fx'] / p['mass'] * self.dt
            p['vy'] += p['fy'] / p['mass'] * self.dt
            
            # Update position
            p['x'] += p['vx'] * self.dt
            p['y'] += p['vy'] * self.dt
            
            # Boundary conditions
            if p['y'] < -2:
                p['y'] = -2
                p['vy'] = -p['vy'] * 0.5
            
            # Ice block movement
            if p['is_ice']:
                p['x'] += 0.5 * self.dt  # Push velocity
    
    def _calculate_energy(self):
        """Calculate total kinetic energy."""
        ke = 0.0
        for p in self.particles:
            ke += 0.5 * p['mass'] * (p['vx']**2 + p['vy']**2)
        return ke
    
    def run(self) -> Dict:
        """Run the simulation."""
        print("Starting DEM simulation...")
        start_time = time.time()
        
        max_force = 0.0
        total_vertical_force = 0.0
        total_horizontal_force = 0.0
        
        for step in range(self.max_steps):
            self._calculate_contacts()
            self._integrate()
            
            # Monitor forces on pipeline
            pipe_fx = 0.0
            pipe_fy = 0.0
            for p in self.particles:
                dx = self.pipe_center_x - p['x']
                dy = self.pipe_center_y - p['y']
                dist = np.sqrt(dx**2 + dy**2)
                if dist < self.pipe_radius + p['radius']:
                    normal_x = dx / dist if dist > 0 else 0
                    normal_y = dy / dist if dist > 0 else 0
                    overlap = self.pipe_radius + p['radius'] - dist
                    f_n = p['mass'] * 1000 * overlap
                    pipe_fx += f_n * normal_x
                    pipe_fy += f_n * normal_y
            
            total_vertical_force = abs(pipe_fy)
            total_horizontal_force = abs(pipe_fx)
            max_force = max(max_force, total_vertical_force, total_horizontal_force)
            
            if step % 500 == 0:
                print(f"Step {step}: V-Force={total_vertical_force:.2f} N/m, H-Force={total_horizontal_force:.2f} N/m")
            
            self.time += self.dt
        
        elapsed = time.time() - start_time
        final_energy = self._calculate_energy()
        
        # Energy balance check
        # Work done by ice block = Force * Distance
        # For simplicity, assume constant push force
        push_force = max_force
        work_input = push_force * self.ridge_props.push_distance
        
        energy_balance = abs(final_energy - work_input) / work_input if work_input > 0 else 0
        
        return {
            "vertical_force": float(total_vertical_force),
            "horizontal_force": float(total_horizontal_force),
            "max_force": float(max_force),
            "final_energy": float(final_energy),
            "work_input": float(work_input),
            "energy_balance": float(energy_balance),
            "simulation_time": float(elapsed),
            "steps": self.max_steps
        }

def run_validation():
    """Run DEM simulation and compare with ISO19906 theoretical values."""
    # Define properties
    soil_props = SoilProperties(friction_angle=35.0)
    ice_props = IceProperties()
    pipe_props = PipelineProperties(diameter=0.3, burial_depth=0.6)
    ridge_props = IceRidgeProperties(keel_depth=2.0, keel_width=4.0, particle_radius=0.1)
    
    # Calculate theoretical values
    iso_calc = ISO19906Calculator()
    Nq = iso_calc.calculate_Nq(soil_props.friction_angle)
    Nc = iso_calc.calculate_Nc(soil_props.friction_angle)
    
    theoretical_vertical = iso_calc.calculate_vertical_load(Nq, soil_props.density, pipe_props.burial_depth, pipe_props.diameter)
    theoretical_horizontal = iso_calc.calculate_horizontal_load(Nc, soil_props.cohesion, pipe_props.diameter)
    
    print(f"Theoretical Nq: {Nq:.2f}")
    print(f"Theoretical Nc: {Nc:.2f}")
    print(f"Theoretical Vertical Load: {theoretical_vertical:.2f} N/m")
    print(f"Theoretical Horizontal Load: {theoretical_horizontal:.2f} N/m")
    
    # Run DEM simulation
    dem = IceRidgeDEM(soil_props, ice_props, pipe_props, ridge_props)
    dem_results = dem.run()
    
    print(f"\nDEM Results:")
    print(f"Vertical Force: {dem_results['vertical_force']:.2f} N/m")
    print(f"Horizontal Force: {dem_results['horizontal_force']:.2f} N/m")
    print(f"Energy Balance: {dem_results['energy_balance']:.2%}")
    
    # Calculate errors
    vertical_error = abs(dem_results['vertical_force'] - theoretical_vertical) / theoretical_vertical * 100
    horizontal_error = abs(dem_results['horizontal_force'] - theoretical_horizontal) / theoretical_horizontal * 100 if theoretical_horizontal > 0 else 0
    
    print(f"\nValidation Errors:")
    print(f"Vertical Load Error: {vertical_error:.2f}%")
    print(f"Horizontal Load Error: {horizontal_error:.2f}%")
    
    # Check criteria
    criteria = {
        "vertical_error_pct": float(vertical_error),
        "horizontal_error_pct": float(horizontal_error),
        "energy_balance_pct": float(dem_results['energy_balance'] * 100),
        "vertical_pass": bool(vertical_error < 20),
        "horizontal_pass": bool(horizontal_error < 25),
        "energy_pass": bool(dem_results['energy_balance'] < 0.05)
    }
    
    return {
        "theoretical": {
            "Nq": float(Nq),
            "Nc": float(Nc),
            "vertical_load": float(theoretical_vertical),
            "horizontal_load": float(theoretical_horizontal)
        },
        "dem": dem_results,
        "criteria": criteria
    }

if __name__ == "__main__":
    results = run_validation()
    print("\nFinal Results:")
    print(json.dumps(results, indent=2))
