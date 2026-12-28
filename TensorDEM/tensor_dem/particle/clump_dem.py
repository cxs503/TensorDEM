"""
TensorDEM: Clump DEM Engine

A DEM engine for rigid multi-sphere particles (clumps) interacting with
box-shaped obstacles (walls, floor, platen).

Usage:
    sim = ClumpDEM(parts, pos, quats, obstacles=obstacles, params=params, dt=dt)
    sim.step()
    ...
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from TensorDEM.tensor_dem.particle.clump import ClumpParticle, quat_to_matrix
from TensorDEM.tensor_dem.contact.clump_contact import BoxObstacle, ContactParams


class ContactInfo:
    """Contact information for reporting."""
    def __init__(self, i: int, j: int, overlap: float, normal: np.ndarray,
                 fn: float, ft: np.ndarray, contact_type: str):
        self.i = i
        self.j = j
        self.overlap = overlap
        self.normal = normal
        self.fn = fn
        self.ft = ft
        self.contact_type = contact_type  # 'member-obstacle' or 'member-member'


class ClumpDEM:
    """Discrete Element Method engine for clump particles."""
    
    def __init__(self, parts: List[ClumpParticle], pos: np.ndarray,
                 quat: np.ndarray, obstacles: List[BoxObstacle] = None,
                 params: ContactParams = None, dt: float = 1e-5):
        self.parts = parts
        self.n = len(parts)
        self.pos = pos.copy()          # (N, 3)
        self.quat = quat.copy()        # (N, 4)
        self.vel = np.zeros((self.n, 3))  # (N, 3)
        self.omega = np.zeros((self.n, 3))  # (N, 3)
        self.forces = np.zeros((self.n, 3))  # (N, 3)
        self.torques = np.zeros((self.n, 3))  # (N, 3)
        
        self.obstacles = obstacles or []
        self.params = params or ContactParams()
        self.dt = dt
        
        self.step_count = 0
        
        # Contact history
        self.last_contacts: List[ContactInfo] = []
        
        # Tangential state for friction (stiction)
        self._tangential_state: Dict[Tuple[int, int], np.ndarray] = {}
        
        # Precompute member centers in body frame
        self._member_centers_body = np.array([p.centers_body for p in parts])  # (N, M, 3)
        self._member_radii = np.array([p.radii for p in parts])               # (N, M)
        self._member_masses = np.array([[p.mass / p.n_members] * p.n_members for p in parts])  # (N, M)
        
        # Spatial hash grid for contact detection
        self._grid: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
        self._cell_size = 2.0 * max(np.max(self._member_radii), 1e-6)
        
    def member_centers(self) -> np.ndarray:
        """Compute world-frame centers of all member spheres.
        
        Returns:
            (N*M, 3) array of member centers.
        """
        centers = []
        for i in range(self.n):
            rot = quat_to_matrix(self.quat[i])
            mc = self._member_centers_body[i] @ rot.T + self.pos[i]
            centers.append(mc)
        return np.concatenate(centers, axis=0)
    
    def _build_grid(self):
        """Build spatial hash grid for member spheres."""
        self._grid.clear()
        inv = 1.0 / self._cell_size
        for i in range(self.n):
            for j in range(self.parts[i].n_members):
                mc = self.member_centers()[i * self.parts[i].n_members + j]
                cx = int(np.floor(mc[0] * inv))
                cy = int(np.floor(mc[1] * inv))
                cz = int(np.floor(mc[2] * inv))
                self._grid.setdefault((cx, cy, cz), []).append((i, j))
    
    def _detect_member_obstacle_contacts(self) -> List[Tuple[int, int, int, float, np.ndarray]]:
        """Detect contacts between member spheres and obstacles.
        
        Returns:
            List of (clump_i, member_j, obstacle_idx, overlap, normal).
        """
        contacts = []
        for i in range(self.n):
            for j in range(self.parts[i].n_members):
                mc = self.member_centers()[i * self.parts[i].n_members + j]
                r = self._member_radii[i, j]
                for k, obs in enumerate(self.obstacles):
                    overlap, normal = obs.intersect_sphere(mc, r)
                    if overlap > 0:
                        contacts.append((i, j, k, overlap, normal))
        return contacts
    
    def _detect_member_member_contacts(self) -> List[Tuple[int, int, int, int, float, np.ndarray]]:
        """Detect contacts between member spheres of different clumps.
        
        Returns:
            List of (i, mi, j, mj, overlap, normal).
        """
        contacts = []
        self._build_grid()
        inv = 1.0 / self._cell_size
        
        for i in range(self.n):
            for mi in range(self.parts[i].n_members):
                mc_i = self.member_centers()[i * self.parts[i].n_members + mi]
                r_i = self._member_radii[i, mi]
                cx = int(np.floor(mc_i[0] * inv))
                cy = int(np.floor(mc_i[1] * inv))
                cz = int(np.floor(mc_i[2] * inv))
                
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        for oz in (-1, 0, 1):
                            cell = self._grid.get((cx + ox, cy + oy, cz + oz))
                            if not cell:
                                continue
                            for j, mj in cell:
                                if j <= i:
                                    continue
                                if i == j:
                                    continue
                                mc_j = self.member_centers()[j * self.parts[j].n_members + mj]
                                r_j = self._member_radii[j, mj]
                                dx = mc_j[0] - mc_i[0]
                                dy = mc_j[1] - mc_i[1]
                                dz = mc_j[2] - mc_i[2]
                                dist_sq = dx*dx + dy*dy + dz*dz
                                min_dist = r_i + r_j
                                if dist_sq < min_dist * min_dist:
                                    dist = np.sqrt(dist_sq)
                                    if dist > 0:
                                        normal = np.array([dx, dy, dz]) / dist
                                    else:
                                        normal = np.zeros(3)
                                    overlap = min_dist - dist
                                    contacts.append((i, mi, j, mj, overlap, normal))
        return contacts
    
    def _compute_contact_forces(self, contacts):
        """Compute contact forces and apply to particles."""
        self.forces.fill(0.0)
        self.torques.fill(0.0)
        
        # Apply gravity
        for i in range(self.n):
            self.forces[i, 1] -= self.parts[i].mass * 9.81
        
        self.last_contacts = []
        
        for contact in contacts:
            if len(contact) == 5:
                # Member-obstacle contact: (i, member_j, obs_idx, overlap, normal)
                i, mj, obs_idx, overlap, normal = contact
                obs = self.obstacles[obs_idx]
                mu = obs.mu
                contact_type = 'member-obstacle'
                j = -1
            else:
                # Member-member contact: (i, mi, j, mj, overlap, normal)
                i, mi, j, mj, overlap, normal = contact
                mu = self.params.mu
                contact_type = 'member-member'
            
            if overlap <= 0:
                continue
            
            # Normal force
            kn = self.params.kn
            mass_i = self.parts[i].mass / self.parts[i].n_members
            if contact_type == 'member-member':
                mass_j = self.parts[j].mass / self.parts[j].n_members
                c_n = 2 * np.sqrt(kn * min(mass_i, mass_j)) * self.params.zeta
            else:
                c_n = 2 * np.sqrt(kn * mass_i) * self.params.zeta
            
            # Relative velocity at contact point
            # v_c = v + omega x r, where r is the vector from COM to contact point (in world frame)
            rot_i = quat_to_matrix(self.quat[i])
            r_i = self._member_centers_body[i, mj] @ rot_i.T  # FIXED: use actual member index mj
            v_c_i = self.vel[i] + np.cross(self.omega[i], r_i)
            
            if contact_type == 'member-obstacle':
                # Obstacle is stationary
                rel_vn = np.dot(v_c_i, normal)
                f_n = kn * overlap - c_n * rel_vn
                if f_n < 0:
                    f_n = 0.0
                # Apply force to particle i
                self.forces[i] += f_n * normal
                self.torques[i] += np.cross(r_i, f_n * normal)
                
                # Tangential force (Coulomb friction)
                kt = self.params.kt_ratio * kn
                rel_vt = v_c_i - rel_vn * normal
                v_t_mag = np.linalg.norm(rel_vt)
                key = (i, obs_idx)
                f_t_prev = self._tangential_state.get(key, np.zeros(3))
                f_t_max = self.params.mu * f_n
                
                if v_t_mag > 1e-8:
                    # Sliding
                    f_t = -kt * rel_vt * self.dt + f_t_prev
                    f_t_mag = np.linalg.norm(f_t)
                    if f_t_mag > f_t_max:
                        f_t = f_t * (f_t_max / f_t_mag)
                else:
                    # Static
                    f_t = f_t_prev
                    f_t_mag = np.linalg.norm(f_t)
                    if f_t_mag > f_t_max:
                        f_t = f_t * (f_t_max / f_t_mag)
                
                self._tangential_state[key] = f_t
                self.forces[i] += f_t
                self.torques[i] += np.cross(r_i, f_t)
                
                self.last_contacts.append(ContactInfo(i, obs_idx, overlap, normal, f_n, f_t, contact_type))
            else:
                # Member-member contact
                rot_j = quat_to_matrix(self.quat[j])
                r_j = self._member_centers_body[j, mj] @ rot_j.T
                v_c_j = self.vel[j] + np.cross(self.omega[j], r_j)
                rel_v = v_c_j - v_c_i
                rel_vn = np.dot(rel_v, normal)
                f_n = kn * overlap - c_n * rel_vn
                if f_n < 0:
                    f_n = 0.0
                # Apply forces
                self.forces[i] -= f_n * normal
                self.forces[j] += f_n * normal
                self.torques[i] -= np.cross(r_i, f_n * normal)
                self.torques[j] += np.cross(r_j, f_n * normal)
                
                # Tangential force (Coulomb friction)
                kt = self.params.kt_ratio * kn
                rel_vt = rel_v - rel_vn * normal
                v_t_mag = np.linalg.norm(rel_vt)
                key = (min(i, j), max(i, j))
                f_t_prev = self._tangential_state.get(key, np.zeros(3))
                f_t_max = self.params.mu * f_n
                
                if v_t_mag > 1e-8:
                    # Sliding
                    f_t = -kt * rel_vt * self.dt + f_t_prev
                    f_t_mag = np.linalg.norm(f_t)
                    if f_t_mag > f_t_max:
                        f_t = f_t * (f_t_max / f_t_mag)
                else:
                    # Static
                    f_t = f_t_prev
                    f_t_mag = np.linalg.norm(f_t)
                    if f_t_mag > f_t_max:
                        f_t = f_t * (f_t_max / f_t_mag)
                
                self._tangential_state[key] = f_t
                self.forces[i] += f_t
                self.forces[j] -= f_t
                self.torques[i] += np.cross(r_i, f_t)
                self.torques[j] -= np.cross(r_j, f_t)
                
                self.last_contacts.append(ContactInfo(i, j, overlap, normal, f_n, f_t, contact_type))
    
    def step(self):
        """Advance simulation by one time step."""
        # Detect contacts
        contacts = self._detect_member_obstacle_contacts()
        contacts += self._detect_member_member_contacts()
        
        # Compute forces
        self._compute_contact_forces(contacts)
        
        # Integrate
        for i in range(self.n):
            p = self.pos[i]
            v = self.vel[i]
            mass = self.parts[i].mass
            inv_mass = 1.0 / mass if mass > 0 else 0.0
            
            # Linear integration
            self.vel[i] += self.dt * (self.forces[i] * inv_mass)
            
            # Update position
            self.pos[i] += self.dt * v
            
            # Angular integration
            omega = self.omega[i]
            torque = self.torques[i]
            inv_inertia = self.parts[i].inv_inertia
            alpha = inv_inertia @ torque
            self.omega[i] += self.dt * alpha
            
            # Update quaternion
            q = self.quat[i]
            dq = 0.5 * np.array([
                -omega[0]*q[1] - omega[1]*q[2] - omega[2]*q[3],
                omega[0]*q[0] + omega[1]*q[3] - omega[2]*q[2],
                -omega[0]*q[3] + omega[1]*q[0] + omega[2]*q[1],
                omega[0]*q[2] - omega[1]*q[1] + omega[2]*q[0],
            ])
            self.quat[i] += self.dt * dq
            # Normalize quaternion
            self.quat[i] /= np.linalg.norm(self.quat[i])
        
        self.step_count += 1
    
    def apply_platen_force(self, platen_idx: int, force: float):
        """Apply a vertical force to the platen (obstacle).
        
        Note: This is a simplified model. In a full implementation, the platen
        would be a dynamic body or controlled by a servo.
        """
        # For now, we just store the force; the platen is static in this implementation.
        # A full implementation would integrate the platen's motion.
        pass
