"""
TensorDEM: Core DEM Engine
Simplified 3D DEM with contact detection, force calculation, and integration.
"""
import numpy as np
from typing import List, Dict, Tuple
from TensorDEM.core.particle import Particle
from TensorDEM.models.cohesive_bond import CohesiveBond
from TensorDEM.models.creep_law import CreepLaw
from TensorDEM.utils.servo import ServoController

class DEMEngine:
    """Core DEM simulation engine."""
    
    def __init__(self, dt: float = 1e-5, damping: float = 0.5):
        self.dt = dt
        self.damping = damping
        self.particles: List[Particle] = []
        self.bonds: Dict[int, CohesiveBond] = {}
        self.creep_law: CreepLaw = None
        self.servo: ServoController = None
        self.time: float = 0.0
        self.step_count: int = 0
        
        # Statistics
        self.total_energy: float = 0.0
        self.work_done: float = 0.0
        self.forces_history: List[float] = []
        self.strains_history: List[float] = []
    
    def add_particle(self, particle: Particle):
        """Add a particle to the simulation."""
        particle.pid = len(self.particles)
        self.particles.append(particle)
    
    def add_bond(self, bond: CohesiveBond):
        """Add a cohesive bond between two particles."""
        self.bonds[bond.bond_id] = bond
        self.particles[bond.pid1].bonds.append(bond.bond_id)
        self.particles[bond.pid2].bonds.append(bond.bond_id)
    
    def detect_contacts(self) -> List[Tuple[int, int]]:
        """Detect contacts between particles (simple distance check)."""
        contacts = []
        n = len(self.particles)
        
        # Spatial hashing for efficiency (simplified: O(n^2) for now)
        for i in range(n):
            p1 = self.particles[i]
            if p1.broken:
                continue
            for j in range(i + 1, n):
                p2 = self.particles[j]
                if p2.broken:
                    continue
                
                dx = p2.x - p1.x
                dy = p2.y - p1.y
                dz = p2.z - p1.z
                dist = np.sqrt(dx**2 + dy**2 + dz**2)
                min_dist = p1.radius + p2.radius
                
                if dist < min_dist:
                    contacts.append((i, j))
        
        return contacts
    
    def calculate_forces(self, contacts: List[Tuple[int, int]]):
        """Calculate contact forces and apply to particles."""
        # Reset forces
        for p in self.particles:
            p.fx = 0.0
            p.fy = 0.0
            p.fz = 0.0
        
        for i, j in contacts:
            p1 = self.particles[i]
            p2 = self.particles[j]
            
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            dz = p2.z - p1.z
            dist = np.sqrt(dx**2 + dy**2 + dz**2)
            min_dist = p1.radius + p2.radius
            
            if dist == 0:
                continue
            
            overlap = min_dist - dist
            normal_x = dx / dist
            normal_y = dy / dist
            normal_z = dz / dist
            
            # Normal force (Hertz-Mindlin simplified)
            k_n = min(p1.mass, p2.mass) * 1000  # Simplified stiffness
            c_n = 2 * np.sqrt(k_n * min(p1.mass, p2.mass)) * self.damping
            
            rel_vx = p2.vx - p1.vx
            rel_vy = p2.vy - p1.vy
            rel_vz = p2.vz - p1.vz
            rel_vn = rel_vx * normal_x + rel_vy * normal_y + rel_vz * normal_z
            
            f_n = k_n * overlap - c_n * rel_vn
            
            # Apply normal force
            p1.fx -= f_n * normal_x
            p1.fy -= f_n * normal_y
            p1.fz -= f_n * normal_z
            p2.fx += f_n * normal_x
            p2.fy += f_n * normal_y
            p2.fz += f_n * normal_z
            
            # Tangential force (simplified)
            tx = rel_vx - rel_vn * normal_x
            ty = rel_vy - rel_vn * normal_y
            tz = rel_vz - rel_vn * normal_z
            f_t_mag = np.sqrt(tx**2 + ty**2 + tz**2)
            
            if f_t_mag > 0:
                tx /= f_t_mag
                ty /= f_t_mag
                tz /= f_t_mag
                
                k_t = k_n * 0.5
                f_t = k_t * f_t_mag * self.dt
                
                # Coulomb friction
                mu = 0.5
                f_t = min(f_t, mu * abs(f_n))
                
                p1.fx -= f_t * tx
                p1.fy -= f_t * ty
                p1.fz -= f_t * tz
                p2.fx += f_t * tx
                p2.fy += f_t * ty
                p2.fz += f_t * tz
            
            # Cohesive bond forces
            bond_id = None
            for bid in p1.bonds:
                if bid in self.bonds:
                    bond = self.bonds[bid]
                    if bond.pid2 == p2.pid:
                        bond_id = bid
                        break
            
            if bond_id is not None and not self.bonds[bond_id].broken:
                bond = self.bonds[bond_id]
                # Update bond
                bond.update(overlap, tx * self.dt, ty * self.dt, tz * self.dt)
                
                if not bond.broken:
                    # Apply bond forces
                    p1.fx -= bond.fn * normal_x + bond.fs_x
                    p1.fy -= bond.fn * normal_y + bond.fs_y
                    p1.fz -= bond.fn * normal_z + bond.fs_z
                    p2.fx += bond.fn * normal_x + bond.fs_x
                    p2.fy += bond.fn * normal_y + bond.fs_y
                    p2.fz += bond.fn * normal_z + bond.fs_z
    
    def integrate(self):
        """Integrate equations of motion (Velocity Verlet)."""
        for p in self.particles:
            if p.is_wall:
                # Update wall position based on velocity
                p.x += p.wall_velocity_x * self.dt
                p.y += p.wall_velocity_y * self.dt
                p.z += p.wall_velocity_z * self.dt
                continue
            
            # Update velocity
            p.vx += p.fx / p.mass * self.dt
            p.vy += p.fy / p.mass * self.dt
            p.vz += p.fz / p.mass * self.dt
            
            # Update position
            p.x += p.vx * self.dt
            p.y += p.vy * self.dt
            p.z += p.vz * self.dt
    
    def calculate_stress(self) -> Tuple[float, float, float]:
        """Calculate macroscopic stress from particle forces (Virial stress)."""
        sigma_xx = 0.0
        sigma_yy = 0.0
        sigma_zz = 0.0
        
        # Simple volume averaging (simplified)
        volume = 1.0  # Placeholder
        for p in self.particles:
            if not p.is_wall:
                sigma_xx += p.fx * p.x
                sigma_yy += p.fy * p.y
                sigma_zz += p.fz * p.z
        
        return sigma_xx / volume, sigma_yy / volume, sigma_zz / volume
    
    def calculate_strain(self) -> float:
        """Calculate macroscopic strain from particle displacements."""
        # Simplified: use center of mass displacement
        if len(self.particles) == 0:
            return 0.0
        
        total_mass = sum(p.mass for p in self.particles if not p.is_wall)
        if total_mass == 0:
            return 0.0
        
        com_x = sum(p.mass * p.x for p in self.particles if not p.is_wall) / total_mass
        com_y = sum(p.mass * p.y for p in self.particles if not p.is_wall) / total_mass
        
        # Reference state (assume initial position was 0,0,0)
        strain = np.sqrt(com_x**2 + com_y**2) / 1.0  # Normalized by reference length
        
        return strain
    
    def step(self):
        """Perform one simulation step."""
        contacts = self.detect_contacts()
        self.calculate_forces(contacts)
        self.integrate()
        
        self.time += self.dt
        self.step_count += 1
        
        # Record statistics
        stress = self.calculate_stress()
        strain = self.calculate_strain()
        self.forces_history.append(stress)
        self.strains_history.append(strain)
        
        # Apply creep if enabled
        if self.creep_law:
            self.apply_creep()
        
        # Apply servo if enabled
        if self.servo:
            self.apply_servo()
    
    def apply_creep(self):
        """Apply creep forces to ice particles."""
        for p in self.particles:
            if p.is_ice and not p.is_wall:
                # Calculate stress on particle (simplified)
                sigma = np.sqrt(p.fx**2 + p.fy**2 + p.fz**2) / (np.pi * p.radius**2)
                
                # Calculate creep strain rate
                if self.creep_law:
                    T_celsius = -10.0  # Default temperature
                    strain_rate = self.creep_law.strain_rate(sigma, T_celsius)
                    
                    # Apply creep force (simplified: proportional to strain rate)
                    creep_force = strain_rate * p.mass * 0.1
                    p.fz -= creep_force  # Apply in z-direction
    
    def apply_servo(self):
        """Apply servo control to walls."""
        if not self.servo:
            return
        
        # Calculate current confining pressure (simplified)
        current_pressure = 0.0
        for p in self.particles:
            if not p.is_wall:
                current_pressure += np.sqrt(p.fx**2 + p.fy**2 + p.fz**2)
        
        # Update servo
        correction = self.servo.update(self.servo.target_pressure, current_pressure, self.dt)
        
        # Apply correction to walls
        for p in self.particles:
            if p.is_wall:
                p.wall_velocity_y += correction * self.dt
