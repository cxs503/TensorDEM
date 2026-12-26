"""
TensorDEM: Core DEM Engine with Thermomechanical Coupling
Extended to support heat transfer, phase change, and friction heating.
"""
import numpy as np
from typing import List, Dict, Tuple, Set
from TensorDEM.core.particle import Particle
from TensorDEM.models.cohesive_bond import CohesiveBond
from TensorDEM.models.creep_law import CreepLaw
from TensorDEM.utils.servo import ServoController
from TensorDEM.models.thermal_contact import ThermalContactModel
from TensorDEM.models.phase_change import PhaseChangeModel


class DEMEngine:
    """Core DEM simulation engine with thermomechanical coupling."""
    
    def __init__(self, dt: float = 1e-5, damping: float = 0.5,
                 thermal_enabled: bool = False, mu: float = 0.5,
                 k_n_override: float = None, gravity: float = -9.81):
        self.dt = dt
        self.damping = damping
        self.mu = mu
        self.k_n_override = k_n_override
        self.gravity = gravity
        self.particles: List[Particle] = []
        self.bonds: Dict[int, CohesiveBond] = {}
        self.creep_law: CreepLaw = None
        self.servo: ServoController = None
        
        # Thermal models
        self.thermal_enabled = thermal_enabled
        self.thermal_contact: ThermalContactModel = None
        self.phase_change: PhaseChangeModel = None
        
        if thermal_enabled:
            self.thermal_contact = ThermalContactModel()
            self.phase_change = PhaseChangeModel()
        
        # Buoyancy model
        self.buoyancy_model = None
        
        self.time: float = 0.0
        self.body_forces: list = []  # [(pid, fx, fy, fz), ...]
        self.step_count: int = 0
        
        # Statistics
        self.total_energy: float = 0.0
        self.work_done: float = 0.0
        self.forces_history: List[float] = []
        self.strains_history: List[float] = []
        self.thermal_history: Dict[str, List[float]] = {
            'heat_flux': [],
            'friction_heat': [],
            'total_heat': [],
            'melted_mass': [],
            'total_energy': []
        }
        
        # Bond pairs for contact detection skip
        self.bond_pairs: Set[Tuple[int, int]] = set()
    
    def add_particle(self, particle: Particle):
        """Add a particle to the simulation."""
        particle.pid = len(self.particles)
        self.particles.append(particle)
    
    def add_bond(self, bond: CohesiveBond):
        """Add a cohesive bond between two particles."""
        self.bonds[bond.bond_id] = bond
        self.particles[bond.pid1].bonds.append(bond.bond_id)
        self.particles[bond.pid2].bonds.append(bond.bond_id)
        self.bond_pairs.add((bond.pid1, bond.pid2))
    
    def detect_contacts(self) -> List[Tuple[int, int]]:
        """Detect contacts between particles (simple distance check)."""
        contacts = []
        n = len(self.particles)
        
        for i in range(n):
            p1 = self.particles[i]
            if p1.broken or p1.melted or p1.radius <= 0:
                continue
            for j in range(i + 1, n):
                p2 = self.particles[j]
                if p2.broken or p2.melted or p2.radius <= 0:
                    continue
                
                # Skip bonded particles
                if (p1.pid, p2.pid) in self.bond_pairs:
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
        """Calculate forces on all particles."""
        # Reset forces
        for p in self.particles:
            p.fx = 0.0
            p.fy = 0.0
            p.fz = 0.0
        
        # Apply gravity (only to non-wall particles)
        for p in self.particles:
            if not p.is_wall and not p.melted and p.radius > 0:
                p.fy += p.mass * self.gravity
        
        # Apply buoyancy
        if self.buoyancy_model is not None:
            self.buoyancy_model.calculate_forces()
        
        # Apply body forces again (after buoyancy)
        for pid, fx, fy, fz in self.body_forces:
            if 0 <= pid < len(self.particles):
                self.particles[pid].fx += fx
                self.particles[pid].fy += fy
                self.particles[pid].fz += fz
        
        for i, j in contacts:
            p1 = self.particles[i]
            p2 = self.particles[j]
            
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            dz = p2.z - p1.z
            dist = np.sqrt(dx**2 + dy**2 + dz**2)
            min_dist = p1.radius + p2.radius
            
            if dist < 1e-10:
                # Particles at same position - use default normal direction (z-axis)
                normal_x, normal_y, normal_z = 0.0, 0.0, 1.0
            else:
                normal_x = dx / dist
                normal_y = dy / dist
                normal_z = dz / dist
            
            overlap = min_dist - dist
            
            # Normal force (Hertz-Mindlin simplified)
            if self.k_n_override is not None:
                k_n = self.k_n_override
            else:
                # Hertz contact stiffness
                E1, nu1 = p1.E, p1.nu
                E2, nu2 = p2.E, p2.nu
                R_eff = p1.radius * p2.radius / (p1.radius + p2.radius)
                E_eff = 2 / ((1 - nu1**2) / E1 + (1 - nu2**2) / E2)
                k_n = (4/3) * E_eff * np.sqrt(R_eff * overlap)
            
            # Damping
            rel_vx = p2.vx - p1.vx
            rel_vy = p2.vy - p1.vy
            rel_vz = p2.vz - p1.vz
            rel_vn = rel_vx * normal_x + rel_vy * normal_y + rel_vz * normal_z
            
            damping_coeff = self.damping * np.sqrt(k_n * p1.mass * p2.mass / (p1.mass + p2.mass))
            f_n = k_n * overlap - damping_coeff * rel_vn
            
            # Tangential force (Coulomb friction)
            rel_vt_x = rel_vx - rel_vn * normal_x
            rel_vt_y = rel_vy - rel_vn * normal_y
            rel_vt_z = rel_vz - rel_vn * normal_z
            rel_vt = np.sqrt(rel_vt_x**2 + rel_vt_y**2 + rel_vt_z**2)
            
            if rel_vt > 1e-10:
                tangent_x = rel_vt_x / rel_vt
                tangent_y = rel_vt_y / rel_vt
                tangent_z = rel_vt_z / rel_vt
                
                # Tangential stiffness
                R_eff = p1.radius * p2.radius / (p1.radius + p2.radius)
                E_eff = 2 / ((1 - nu1**2) / E1 + (1 - nu2**2) / E2)
                k_t = 8 * E_eff * R_eff * overlap / (2 * (1 + nu1) + 2 * (1 + nu2))
                
                f_t = k_t * rel_vt * self.dt
                
                # Coulomb limit
                f_t_max = self.mu * abs(f_n)
                if f_t > f_t_max:
                    f_t = f_t_max
                
                # Apply tangential force
                p1.fx -= f_t * tangent_x
                p1.fy -= f_t * tangent_y
                p1.fz -= f_t * tangent_z
                p2.fx += f_t * tangent_x
                p2.fy += f_t * tangent_y
                p2.fz += f_t * tangent_z
            
            # Apply normal force
            p1.fx -= f_n * normal_x
            p1.fy -= f_n * normal_y
            p1.fz -= f_n * normal_z
            p2.fx += f_n * normal_x
            p2.fy += f_n * normal_y
            p2.fz += f_n * normal_z
        
        # Thermal coupling
        if self.thermal_enabled:
            self._calculate_thermal_forces(contacts)
    
    def _calculate_thermal_forces(self, contacts: List[Tuple[int, int]]):
        """Calculate thermal forces at contacts."""
        for i, j in contacts:
            p1 = self.particles[i]
            p2 = self.particles[j]
            
            # Heat flux through contact
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            dz = p2.z - p1.z
            dist = np.sqrt(dx**2 + dy**2 + dz**2)
            min_dist = p1.radius + p2.radius
            overlap = min_dist - dist
            
            contact_area = np.pi * overlap * min(p1.radius, p2.radius)
            temp_diff = p2.temperature - p1.temperature
            
            # Thermal contact conductance
            h_c = 1000.0  # W/(m²·K) - simplified
            Q = h_c * contact_area * temp_diff
            
            # Apply heat flux
            p1.add_heat(-Q * self.dt)
            p2.add_heat(Q * self.dt)
            
            # Friction heating
            rel_vx = p2.vx - p1.vx
            rel_vy = p2.vy - p1.vy
            rel_vz = p2.vz - p1.vz
            rel_v = np.sqrt(rel_vx**2 + rel_vy**2 + rel_vz**2)
            
            f_friction = self.mu * (4/3) * 1e9 * overlap * np.sqrt(overlap)
            Q_friction = f_friction * rel_v
            
            p1.add_heat(Q_friction * self.dt)
            p2.add_heat(Q_friction * self.dt)
    
    def integrate(self):
        """Integrate equations of motion (Velocity Verlet).
        
        For walls: only update position from wall_velocity_*, do NOT integrate forces.
        For particles: standard velocity Verlet integration.
        """
        for p in self.particles:
            if p.melted or p.radius <= 0:
                continue
            
            if p.is_wall:
                # Walls: only move according to prescribed wall_velocity, ignore forces
                p.x += p.wall_velocity_x * self.dt
                p.y += p.wall_velocity_y * self.dt
                p.z += p.wall_velocity_z * self.dt
                # Reset velocity to wall_velocity (forces should not affect wall motion)
                p.vx = p.wall_velocity_x
                p.vy = p.wall_velocity_y
                p.vz = p.wall_velocity_z
                continue
            
            # Update velocity
            p.vx += p.fx / p.mass * self.dt
            p.vy += p.fy / p.mass * self.dt
            p.vz += p.fz / p.mass * self.dt
            
            # Update position
            p.x += p.vx * self.dt
            p.y += p.vy * self.dt
            p.z += p.vz * self.dt
    
    def step(self):
        """Execute one simulation step: detect contacts, calculate forces, integrate."""
        contacts = self.detect_contacts()
        self.calculate_forces(contacts)
        self.integrate()
        self.time += self.dt
        self.step_count += 1
    
    def calculate_stress(self) -> Tuple[float, float, float]:
        """Calculate macroscopic stress from particle forces (Virial stress)."""
        sigma_xx, sigma_yy, sigma_zz = 0.0, 0.0, 0.0
        volume = 1.0  # Simplified - should be actual volume
        
        for i, p1 in enumerate(self.particles):
            if p1.is_wall or p1.melted or p1.radius <= 0:
                continue
            for j, p2 in enumerate(self.particles):
                if j <= i or p2.is_wall or p2.melted or p2.radius <= 0:
                    continue
                
                dx = p2.x - p1.x
                dy = p2.y - p1.y
                dz = p2.z - p1.z
                dist = np.sqrt(dx**2 + dy**2 + dz**2)
                min_dist = p1.radius + p2.radius
                
                if dist < min_dist:
                    # Normal force
                    normal_x = dx / dist
                    normal_y = dy / dist
                    normal_z = dz / dist
                    
                    overlap = min_dist - dist
                    if self.k_n_override is not None:
                        k_n = self.k_n_override
                    else:
                        E1, nu1 = p1.E, p1.nu
                        E2, nu2 = p2.E, p2.nu
                        R_eff = p1.radius * p2.radius / (p1.radius + p2.radius)
                        E_eff = 2 / ((1 - nu1**2) / E1 + (1 - nu2**2) / E2)
                        k_n = (4/3) * E_eff * np.sqrt(R_eff * overlap)
                    
                    f_n = k_n * overlap
                    
                    # Virial stress contribution
                    sigma_xx += dx * f_n * normal_x / volume
                    sigma_yy += dy * f_n * normal_y / volume
                    sigma_zz += dz * f_n * normal_z / volume
        
        return sigma_xx, sigma_yy, sigma_zz
    
    def get_total_energy(self) -> float:
        """Calculate total kinetic energy."""
        ke = 0.0
        for p in self.particles:
            if p.is_wall or p.melted or p.radius <= 0:
                continue
            ke += 0.5 * p.mass * (p.vx**2 + p.vy**2 + p.vz**2)
        return ke
    
    def get_statistics(self) -> Dict:
        """Get simulation statistics."""
        stats = {
            'time': self.time,
            'step': self.step_count,
            'n_particles': len([p for p in self.particles if not p.is_wall and not p.melted and p.radius > 0]),
            'n_contacts': len(self.detect_contacts()),
            'total_energy': self.get_total_energy(),
        }
        return stats
