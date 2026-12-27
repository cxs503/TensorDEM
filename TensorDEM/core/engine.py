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
                 k_n_override: float = None, gravity: float = -9.81,
                 k_t_ratio: float = 1.0, reproject_t: bool = True,
                 v_t_threshold: float = 1e-6, base_y: float = None):
        self.dt = dt
        self.damping = damping
        self.mu = mu
        self.k_n_override = k_n_override
        self.k_t_ratio = k_t_ratio  # tangential stiffness = k_t_ratio * k_n
        self.reproject_t = reproject_t
        self.v_t_threshold = v_t_threshold  # static/slide threshold (m/s)
        self.base_y = base_y  # flat rigid base (infinite plane) at y=base_y; None=off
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

        # Mindlin tangential-friction state: (pid_a, pid_b) -> accumulated
        # tangential displacement (3-vector). Persisted across steps so a
        # contact can sustain a *static* tangential force (angle of repose).
        self.tangential_state: Dict[Tuple[int, int], np.ndarray] = {}
    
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
    
    def detect_contacts_grid(self, cell_size: float = None) -> List[Tuple[int, int]]:
        """Detect contacts with a uniform spatial-hash grid (O(N) vs O(N^2)).

        Cell size defaults to the largest particle diameter so any contacting
        pair (center distance < r1+r2 <= 2*max_r) lies in the same or adjacent
        cells; the 27 neighbouring cells are tested. Returns the same (i, j)
        index pairs (i < j) as detect_contacts().
        """
        particles = self.particles
        n = len(particles)
        if n == 0:
            return []

        if cell_size is None:
            max_r = 0.0
            for p in particles:
                if p.radius > max_r:
                    max_r = p.radius
            cell_size = 2.0 * max_r
        if cell_size <= 0:
            return []

        inv = 1.0 / cell_size
        grid: Dict[Tuple[int, int, int], List[int]] = {}
        for i, p in enumerate(particles):
            if p.broken or p.melted or p.radius <= 0:
                continue
            cx = int(np.floor(p.x * inv))
            cy = int(np.floor(p.y * inv))
            cz = int(np.floor(p.z * inv))
            grid.setdefault((cx, cy, cz), []).append(i)

        contacts = []
        for i, p1 in enumerate(particles):
            if p1.broken or p1.melted or p1.radius <= 0:
                continue
            cx = int(np.floor(p1.x * inv))
            cy = int(np.floor(p1.y * inv))
            cz = int(np.floor(p1.z * inv))
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    for oz in (-1, 0, 1):
                        cell = grid.get((cx + ox, cy + oy, cz + oz))
                        if not cell:
                            continue
                        for j in cell:
                            if j <= i:
                                continue
                            p2 = particles[j]
                            if p2.broken or p2.melted or p2.radius <= 0:
                                continue
                            if (p1.pid, p2.pid) in self.bond_pairs:
                                continue
                            dx = p2.x - p1.x
                            dy = p2.y - p1.y
                            dz = p2.z - p1.z
                            dist2 = dx*dx + dy*dy + dz*dz
                            min_dist = p1.radius + p2.radius
                            if dist2 < min_dist * min_dist:
                                contacts.append((i, j))
        return contacts
    
    def calculate_forces(self, contacts: List[Tuple[int, int]]):
        """Calculate contact forces and apply to particles."""
        # Reset forces
        for p in self.particles:
            p.fx = 0.0
            p.fy = 0.0
            p.fz = 0.0
        
        # Clear body forces
        self.body_forces.clear()
        
        # Apply body forces
        for pid, fx, fy, fz in self.body_forces:
            if 0 <= pid < len(self.particles):
                self.particles[pid].fx += fx
                self.particles[pid].fy += fy
                self.particles[pid].fz += fz
        
        # Apply gravity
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

            # No adhesion: a cohesionless contact cannot sustain tension.
            if f_n < 0.0:
                f_n = 0.0

            # Apply normal force
            p1.fx -= f_n * normal_x
            p1.fy -= f_n * normal_y
            p1.fz -= f_n * normal_z
            p2.fx += f_n * normal_x
            p2.fy += f_n * normal_y
            p2.fz += f_n * normal_z
            
            # Tangential force (Coulomb friction with static hold, "stiction").
            # The tangential FORCE is tracked per contact (not a displacement
            # spring): below a relative-speed threshold the contact is static
            # and the previous force is held (capped at the Coulomb limit
            # mu*F_n); above it the contact slides and the force opposes the
            # motion at the Coulomb limit. Bounded and dissipative by
            # construction (no energy-creating spring), and it sustains a
            # static pile at the angle of repose.
            tx = rel_vx - rel_vn * normal_x
            ty = rel_vy - rel_vn * normal_y
            tz = rel_vz - rel_vn * normal_z
            v_t_mag = float(np.sqrt(tx**2 + ty**2 + tz**2))

            friction_force = 0.0
            f_t_mag = 0.0
            key = (p1.pid, p2.pid) if p1.pid < p2.pid else (p2.pid, p1.pid)
            if f_n > 0.0:
                f_t_max = self.mu * f_n
                F_prev = self.tangential_state.get(key)
                if F_prev is None:
                    F_prev = np.zeros(3)
                if v_t_mag > self.v_t_threshold:
                    # Sliding: Coulomb friction opposing the relative motion.
                    f_t_vec = np.array([tx, ty, tz]) * (f_t_max / v_t_mag)
                    friction_force = f_t_max
                else:
                    # Static: hold the previous tangential force, capped at
                    # the Coulomb limit (magnitude-wise).
                    f_prev_mag = float(np.sqrt(F_prev[0]**2 + F_prev[1]**2 + F_prev[2]**2))
                    if f_prev_mag > f_t_max and f_prev_mag > 0.0:
                        f_t_vec = F_prev * (f_t_max / f_prev_mag)
                        friction_force = f_t_max
                    else:
                        f_t_vec = F_prev
                        friction_force = f_prev_mag
                self.tangential_state[key] = f_t_vec
                # f_t_vec points along the relative tangential velocity of p2
                # w.r.t. p1; friction must OPPOSE it, so p2 gets -f_t_vec and
                # p1 gets +f_t_vec (Newton's third law).
                p1.fx += f_t_vec[0]
                p1.fy += f_t_vec[1]
                p1.fz += f_t_vec[2]
                p2.fx -= f_t_vec[0]
                p2.fy -= f_t_vec[1]
                p2.fz -= f_t_vec[2]

    def step(self):
        """Perform one time step of the simulation."""
        # Detect contacts
        contacts = self.detect_contacts_grid()
        
        # Calculate forces
        self.calculate_forces(contacts)
        
        # Integrate equations of motion
        for p in self.particles:
            if p.is_wall:
                # Walls move by prescribed velocity
                p.x += p.wall_velocity_x * self.dt
                p.y += p.wall_velocity_y * self.dt
                p.z += p.wall_velocity_z * self.dt
            else:
                # Particles move by Newton's second law
                if p.mass > 0:
                    ax = p.fx / p.mass
                    ay = p.fy / p.mass
                    az = p.fz / p.mass
                    
                    p.vx += ax * self.dt
                    p.vy += ay * self.dt
                    p.vz += az * self.dt
                    
                    p.x += p.vx * self.dt
                    p.y += p.vy * self.dt
                    p.z += p.vz * self.dt
        
        # Update time
        self.time += self.dt
        self.step_count += 1
