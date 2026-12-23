"""
TensorDEM: Core DEM Engine with Thermomechanical Coupling
Extended to support heat transfer, phase change, and friction heating.
"""
import numpy as np
from typing import List, Dict, Tuple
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
                 k_n_override: float = None):
        self.dt = dt
        self.damping = damping
        self.mu = mu
        self.k_n_override = k_n_override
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
        
        for i in range(n):
            p1 = self.particles[i]
            if p1.broken or p1.melted or p1.radius <= 0:
                continue
            for j in range(i + 1, n):
                p2 = self.particles[j]
                if p2.broken or p2.melted or p2.radius <= 0:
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
        
        # Apply body forces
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
            
            if dist == 0:
                continue
            
            overlap = min_dist - dist
            normal_x = dx / dist
            normal_y = dy / dist
            normal_z = dz / dist
            
            # Normal force (Hertz-Mindlin simplified)
            if self.k_n_override is not None:
                k_n = self.k_n_override
            else:
                k_n = min(p1.mass, p2.mass) * 1e8  # Default stiffness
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
            
            friction_force = 0.0
            if f_t_mag > 0:
                tx /= f_t_mag
                ty /= f_t_mag
                tz /= f_t_mag
                
                k_t = k_n * 0.5
                f_t = k_t * f_t_mag * self.dt
                
                # Coulomb friction
                f_t = min(f_t, self.mu * abs(f_n))
                friction_force = f_t
                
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
                bond.update(overlap, tx * self.dt, ty * self.dt, tz * self.dt)
                
                if not bond.broken:
                    p1.fx -= bond.fn * normal_x + bond.fs_x
                    p1.fy -= bond.fn * normal_y + bond.fs_y
                    p1.fz -= bond.fn * normal_z + bond.fs_z
                    p2.fx += bond.fn * normal_x + bond.fs_x
                    p2.fy += bond.fn * normal_y + bond.fs_y
                    p2.fz += bond.fn * normal_z + bond.fs_z
            
            # Thermal contact heat transfer
            if self.thermal_enabled and self.thermal_contact:
                Q_contact = self.thermal_contact.calculate_heat_flux(p1, p2)
                self.thermal_contact.distribute_heat(p1, p2, Q_contact)
                p1.contact_heat_flux += Q_contact
                p2.contact_heat_flux -= Q_contact
                
                # Friction heat
                if friction_force > 0:
                    # Calculate slip velocity
                    slip_v = np.sqrt(tx**2 + ty**2 + tz**2) * f_t_mag
                    Q_friction = self.thermal_contact.calculate_friction_heat(
                        p1, p2, friction_force, slip_v)
                    p1.add_heat(Q_friction * self.dt)
                    p2.add_heat(Q_friction * self.dt)
    
    def integrate(self):
        """Integrate equations of motion (Velocity Verlet)."""
        for p in self.particles:
            if p.is_wall or p.melted or p.radius <= 0:
                if p.is_wall:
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
        
        volume = 1.0
        for p in self.particles:
            if not p.is_wall and not p.melted and p.radius > 0:
                sigma_xx += p.fx * p.x
                sigma_yy += p.fy * p.y
                sigma_zz += p.fz * p.z
        
        return sigma_xx / volume, sigma_yy / volume, sigma_zz / volume
    
    def calculate_strain(self) -> float:
        """Calculate macroscopic strain from particle displacements."""
        if len(self.particles) == 0:
            return 0.0
        
        total_mass = sum(p.mass for p in self.particles if not p.is_wall and not p.melted)
        if total_mass == 0:
            return 0.0
        
        com_x = sum(p.mass * p.x for p in self.particles if not p.is_wall and not p.melted) / total_mass
        com_y = sum(p.mass * p.y for p in self.particles if not p.is_wall and not p.melted) / total_mass
        
        strain = np.sqrt(com_x**2 + com_y**2) / 1.0
        
        return strain
    
    def calculate_total_energy(self) -> float:
        """Calculate total energy (kinetic + elastic + thermal + latent).
        
        Returns:
            Total energy (J)
        """
        E_kinetic = 0.0
        E_thermal = 0.0
        E_elastic = 0.0
        E_latent = 0.0
        
        for p in self.particles:
            if p.is_wall or p.melted or p.radius <= 0:
                continue
            
            # Kinetic energy
            E_kinetic += 0.5 * p.mass * (p.vx**2 + p.vy**2 + p.vz**2)
            
            # Thermal energy (relative to melting point)
            if p.temperature < p.melting_point:
                E_thermal += p.mass * p.specific_heat * (p.temperature - p.melting_point)
            # At melting point, latent heat is stored in heat_content
            # But heat_content is already accounted for in the phase change model
            
            # Latent heat energy (energy stored in melted mass)
            if p.melted_mass > 0:
                E_latent += p.melted_mass * p.latent_heat
        
        # Elastic energy in bonds
        for bond in self.bonds.values():
            if not bond.broken:
                E_elastic += 0.5 * bond.kn * bond.delta_n**2 + 0.5 * bond.ks * (bond.delta_s_x**2 + bond.delta_s_y**2 + bond.delta_s_z**2)
        
        return E_kinetic + E_thermal + E_elastic + E_latent
    

    def apply_body_force(self, pid: int, fx: float = 0.0, fy: float = 0.0, fz: float = 0.0):
        """Apply a body force to a particle (applied after contact forces in each step)."""
        self.body_forces.append((pid, fx, fy, fz))
    
    def clear_body_forces(self):
        """Clear all body forces."""
        self.body_forces.clear()
    def _validate_dt(self):
        """Validate time step for stability.
        
        Raises:
            ValueError: If dt exceeds critical value for any contact.
        """
        if self.dt <= 0:
            raise ValueError(f"Invalid dt: {self.dt} (must be positive)")
        
        # Calculate critical dt based on maximum contact stiffness
        max_k_n = 0
        for i, p1 in enumerate(self.particles):
            if p1.broken or p1.melted or p1.radius <= 0:
                continue
            for j, p2 in enumerate(self.particles):
                if j <= i or p2.broken or p2.melted or p2.radius <= 0:
                    continue
                
                dx = p2.x - p1.x
                dy = p2.y - p1.y
                dz = p2.z - p1.z
                dist = np.sqrt(dx**2 + dy**2 + dz**2)
                min_dist = p1.radius + p2.radius
                
                if dist < min_dist:
                    # Calculate contact stiffness
                    k_n = min(p1.mass, p2.mass) * 1000
                    max_k_n = max(max_k_n, k_n)
        
        if max_k_n > 0:
            m_eff = min(p.mass for p in self.particles if not p.is_wall and not p.melted and p.radius > 0) / 2
            dt_crit = 0.5 * np.sqrt(m_eff / max_k_n)
            
            if self.dt > dt_crit:
                raise ValueError(
                    f"Time step {self.dt:.2e} exceeds critical value {dt_crit:.2e} "
                    f"(dt > 0.5*sqrt(m_eff/k_n)). Simulation unstable. "
                    f"Reduce dt or increase damping."
                )
    
    def step(self):
        """Perform one simulation step."""
        # Validate dt for stability (fail-closed)
        self._validate_dt()
        
        contacts = self.detect_contacts()
        self.calculate_forces(contacts)
        self.integrate()
        
        # Update melting
        if self.thermal_enabled and self.phase_change:
            for p in self.particles:
                if p.is_wall or p.melted or p.radius <= 0:
                    continue
                
                Q_contact = p.contact_heat_flux
                Q_conv = self.phase_change.calculate_convective_heat_transfer(p)
                self.phase_change.update_melting(p, self.dt, Q_contact, Q_conv)
        
        self.time += self.dt
        self.step_count += 1
        
        # Record statistics
        stress = self.calculate_stress()
        strain = self.calculate_strain()
        self.forces_history.append(stress)
        self.strains_history.append(strain)
        
        # Thermal statistics
        if self.thermal_enabled:
            total_heat = sum(p.contact_heat_flux for p in self.particles)
            total_friction = sum(p.friction_heat for p in self.particles)
            melted_mass = self.phase_change.get_melted_mass(self.particles) if self.phase_change else 0
            total_energy = self.calculate_total_energy()
            
            self.thermal_history['heat_flux'].append(total_heat)
            self.thermal_history['friction_heat'].append(total_friction)
            self.thermal_history['total_heat'].append(total_heat + total_friction)
            self.thermal_history['melted_mass'].append(melted_mass)
            self.thermal_history['total_energy'].append(total_energy)
        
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
