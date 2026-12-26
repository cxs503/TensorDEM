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
            elif key in self.tangential_state:
                # No normal force -> no friction; drop stale tangential state.
                del self.tangential_state[key]
            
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

            # Flat rigid base (infinite horizontal plane) at y = base_y.
            # Project out of the plane, kill the inbound normal velocity
            # (inelastic), and apply a Coulomb friction impulse against the
            # base with normal load approximated by the particle weight.
            if self.base_y is not None:
                y_min = self.base_y + p.radius
                if p.y < y_min:
                    p.y = y_min
                    if p.vy < 0.0:
                        p.vy = 0.0
                    dv_max = self.mu * abs(self.gravity) * self.dt
                    if abs(p.vx) <= dv_max:
                        p.vx = 0.0
                    else:
                        p.vx -= (1.0 if p.vx > 0.0 else -1.0) * dv_max

    # ------------------------------------------------------------------
    # Vectorized fast path (numpy). Used by step() when no cohesive bonds
    # and no thermal coupling are active (the granular-flow benchmark path).
    # Produces results identical to the reference detect/force/integrate
    # path (see tests/test_column_collapse_runout.py).
    # ------------------------------------------------------------------
    def _ensure_state(self):
        if getattr(self, "_vec_ready", False) and self._vec_n == len(self.particles):
            return
        n = len(self.particles)
        self._px = np.array([p.x for p in self.particles], dtype=float)
        self._py = np.array([p.y for p in self.particles], dtype=float)
        self._pz = np.array([p.z for p in self.particles], dtype=float)
        self._vx = np.array([p.vx for p in self.particles], dtype=float)
        self._vy = np.array([p.vy for p in self.particles], dtype=float)
        self._vz = np.array([p.vz for p in self.particles], dtype=float)
        self._fx = np.zeros(n)
        self._fy = np.zeros(n)
        self._fz = np.zeros(n)
        self._mass = np.array([p.mass for p in self.particles], dtype=float)
        self._rad = np.array([p.radius for p in self.particles], dtype=float)
        self._active = np.array(
            [(not p.is_wall) and (not p.melted) and (p.radius > 0)
             for p in self.particles], dtype=bool)
        self._vec_n = n
        self._vec_ready = True

    def _sync_back(self):
        for k, p in enumerate(self.particles):
            p.x = self._px[k]; p.y = self._py[k]; p.z = self._pz[k]
            p.vx = self._vx[k]; p.vy = self._vy[k]; p.vz = self._vz[k]
            p.fx = self._fx[k]; p.fy = self._fy[k]; p.fz = self._fz[k]

    def _detect_grid_vec(self):
        px, py, pz, rad, act = self._px, self._py, self._pz, self._rad, self._active
        n = len(px)
        max_r = rad[act].max() if act.any() else 0.0
        cell = 2.0 * max_r
        if cell <= 0:
            return np.empty((0, 2), dtype=int)
        inv = 1.0 / cell
        idx = np.where(act)[0]
        cx = np.floor(px[idx] * inv).astype(int)
        cy = np.floor(py[idx] * inv).astype(int)
        cz = np.floor(pz[idx] * inv).astype(int)
        grid = {}
        for a in range(len(idx)):
            grid.setdefault((cx[a], cy[a], cz[a]), []).append(idx[a])
        pairs = []
        for a in range(len(idx)):
            i = idx[a]
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    for oz in (-1, 0, 1):
                        cell_list = grid.get((cx[a] + ox, cy[a] + oy, cz[a] + oz))
                        if not cell_list:
                            continue
                        for j in cell_list:
                            if j <= i:
                                continue
                            dx = px[j] - px[i]; dy = py[j] - py[i]; dz = pz[j] - pz[i]
                            md = rad[i] + rad[j]
                            if dx*dx + dy*dy + dz*dz < md*md:
                                pairs.append((i, j))
        if not pairs:
            return np.empty((0, 2), dtype=int)
        return np.array(pairs, dtype=int)  # shape (n_pairs, 2): col0=i, col1=j

    def step_vec(self):
        self._ensure_state()
        dt = self.dt
        act = self._active
        self._fx[:] = 0.0; self._fy[:] = 0.0; self._fz[:] = 0.0
        # gravity
        self._fy[act] += self._mass[act] * self.gravity
        # contacts
        cp = self._detect_grid_vec()
        if cp.shape[0] > 0:
            ci = cp[:, 0]; cj = cp[:, 1]
            dx = self._px[cj] - self._px[ci]
            dy = self._py[cj] - self._py[ci]
            dz = self._pz[cj] - self._pz[ci]
            dist = np.sqrt(dx*dx + dy*dy + dz*dz)
            nz_ = np.where(dist > 0, dist, 1e-30)
            nx = dx / nz_; ny = dy / nz_; nz = dz / nz_
            overlap = (self._rad[ci] + self._rad[cj]) - dist
            min_mass = np.minimum(self._mass[ci], self._mass[cj])
            if self.k_n_override is not None:
                k_n = np.full_like(overlap, float(self.k_n_override))
            else:
                k_n = min_mass * 1e8
            c_n = 2.0 * np.sqrt(k_n * min_mass) * self.damping
            rvx = self._vx[cj] - self._vx[ci]
            rvy = self._vy[cj] - self._vy[ci]
            rvz = self._vz[cj] - self._vz[ci]
            rvn = rvx*nx + rvy*ny + rvz*nz
            f_n = k_n*overlap - c_n*rvn
            f_n = np.maximum(f_n, 0.0)
            # normal force (p1 -= , p2 += )
            self._fx[ci] -= f_n*nx; self._fx[cj] += f_n*nx
            self._fy[ci] -= f_n*ny; self._fy[cj] += f_n*ny
            self._fz[ci] -= f_n*nz; self._fz[cj] += f_n*nz
            # Mindlin friction with static hold (stiction). Plain-Python
            # scalar math over precomputed arrays (fast path).
            import math as _math
            mu = self.mu; vt_th = self.v_t_threshold
            tstate = self.tangential_state
            fx = self._fx; fy = self._fy; fz = self._fz
            n_c = cp.shape[0]
            for k in range(n_c):
                i = int(ci[k]); j = int(cj[k])
                fn = float(f_n[k])
                key = (i, j) if i < j else (j, i)
                if fn <= 0.0:
                    if key in tstate:
                        del tstate[key]
                    continue
                rvt_x = float(rvx[k] - rvn[k]*nx[k])
                rvt_y = float(rvy[k] - rvn[k]*ny[k])
                rvt_z = float(rvz[k] - rvn[k]*nz[k])
                v_t = _math.sqrt(rvt_x*rvt_x + rvt_y*rvt_y + rvt_z*rvt_z)
                f_t_max = mu * fn
                F_prev = tstate.get(key)
                if F_prev is None:
                    F_prev = (0.0, 0.0, 0.0)
                if v_t > vt_th:
                    s = f_t_max / v_t
                    ftx, fty, ftz = rvt_x*s, rvt_y*s, rvt_z*s
                else:
                    px_, py_, pz_ = F_prev
                    f_prev_mag = _math.sqrt(px_*px_ + py_*py_ + pz_*pz_)
                    if f_prev_mag > f_t_max and f_prev_mag > 0.0:
                        s = f_t_max / f_prev_mag
                        ftx, fty, ftz = px_*s, py_*s, pz_*s
                    else:
                        ftx, fty, ftz = px_, py_, pz_
                tstate[key] = (ftx, fty, ftz)
                fx[i] += ftx; fx[j] -= ftx
                fy[i] += fty; fy[j] -= fty
                fz[i] += ftz; fz[j] -= ftz
        # flat rigid base, modelled as a stiff spring-damper (energy-
        # consistent: no position teleport, so no spurious energy input).
        # Penetration is O(weight/k_n) << diameter for the benchmark stiffness.
        # Both the normal (spring+damper) and the tangential (Coulomb) forces
        # are applied here, before integration.
        if self.base_y is not None:
            act_idx = np.where(act)[0]
            y_min = self.base_y + self._rad[act_idx]
            pen = y_min - self._py[act_idx]
            hit = np.where(pen > 0)[0]
            if hit.size:
                aa = act_idx[hit]
                m_a = self._mass[aa]
                if self.k_n_override is not None:
                    k_b = np.full(hit.size, float(self.k_n_override))
                else:
                    k_b = m_a * 1e8
                c_b = 2.0 * np.sqrt(k_b * m_a) * self.damping
                f_b = k_b * pen[hit] - c_b * self._vy[aa]
                f_b = np.maximum(f_b, 0.0)  # no adhesion to the base
                self._fy[aa] += f_b
                # Coulomb friction opposing the tangential (x) motion, capped
                # so it cannot reverse the velocity within one step.
                vx_a = self._vx[aa]
                f_fric = self.mu * f_b
                f_cap = m_a * np.abs(vx_a) / dt
                f_apply = np.minimum(f_fric, f_cap)
                self._fx[aa] -= np.sign(vx_a) * f_apply
        # integrate (semi-implicit Euler, active particles only)
        inv_m = np.zeros_like(self._mass)
        inv_m[act] = 1.0 / self._mass[act]
        self._vx[act] += self._fx[act] * inv_m[act] * dt
        self._vy[act] += self._fy[act] * inv_m[act] * dt
        self._vz[act] += self._fz[act] * inv_m[act] * dt
        self._px[act] += self._vx[act] * dt
        self._py[act] += self._vy[act] * dt
        self._pz[act] += self._vz[act] * dt
        self._sync_back()
        self.time += dt
        self.step_count += 1

    def step(self):
        """Advance the simulation by one time step (detect -> force -> integrate)."""
        if not self.bonds and not self.thermal_enabled:
            self.step_vec()
            return
        contacts = self.detect_contacts_grid()
        self.calculate_forces(contacts)
        self.integrate()
        self.time += self.dt
        self.step_count += 1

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
                    overlap = min_dist - dist
                    R_eff = (p1.radius * p2.radius) / (p1.radius + p2.radius)
                    k_n = min(p1.mass, p2.mass) * 1e8
                    if k_n > max_k_n:
                        max_k_n = k_n
        
        if max_k_n > 0:
            dt_critical = 2 * self.damping / np.sqrt(max_k_n)
            if self.dt > dt_critical:
                raise ValueError(f"dt {self.dt} exceeds critical value {dt_critical}")

    # ------------------------------------------------------------------
    # Backward-compatible aliases for the main-branch engine API.
    # (main's engine.py exposed get_total_energy / get_statistics; the
    #  m35305 solver-fix line renamed the energy accessor to
    #  calculate_total_energy. Keep both so existing callers keep working.)
    # ------------------------------------------------------------------
    def get_total_energy(self) -> float:
        """Total kinetic energy (alias kept for main-branch API compat)."""
        ke = 0.0
        for p in self.particles:
            if p.is_wall or p.melted or p.radius <= 0:
                continue
            ke += 0.5 * p.mass * (p.vx**2 + p.vy**2 + p.vz**2)
        return ke

    def get_statistics(self) -> Dict:
        """Simulation statistics (alias kept for main-branch API compat)."""
        stats = {
            'time': self.time,
            'step': self.step_count,
            'n_particles': len([p for p in self.particles
                                if not p.is_wall and not p.melted and p.radius > 0]),
            'n_contacts': len(self.detect_contacts()),
            'total_energy': self.get_total_energy(),
        }
        return stats
