"""
TensorDEM: Clump Particle Definition

A clump is a rigid assembly of overlapping or disjoint spheres.
The clump has a single position, orientation (quaternion), velocity, and angular velocity.
The member spheres are defined in the body frame and transformed to the world frame
using the clump's orientation.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class SphereMember:
    """A spherical member of a clump, defined in the body frame."""
    center_body: np.ndarray  # (3,) center in body frame
    radius: float            # radius


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a quaternion (w, x, y, z) to a 3x3 rotation matrix.
    
    Args:
        q: Quaternion (4,) with w first.
        
    Returns:
        Rotation matrix (3, 3).
    """
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class ClumpParticle:
    """A rigid multi-sphere particle (clump).
    
    Attributes:
        members: List of SphereMember in body frame.
        density: Material density (kg/m^3).
        name: Optional name for debugging.
    """
    def __init__(self, members: Tuple[SphereMember, ...], density: float, name: str = ""):
        self.members = members
        self.density = density
        self.name = name
        
        # Precompute body-frame properties
        self._n_members = len(members)
        self._centers_body = np.array([m.center_body for m in members])  # (N, 3)
        self._radii = np.array([m.radius for m in members])              # (N,)
        
        # Compute mass and inertia (assuming uniform density spheres)
        self._volume = sum((4/3) * np.pi * r**3 for r in self._radii)
        
        # Inertia tensor about COM (body frame)
        # For a sphere of mass m_i and radius r_i, I = (2/5) m_i r_i^2 I_3
        # Sum over members, assuming members are rigidly attached.
        # Note: This is an approximation; exact inertia for overlapping spheres is complex.
        # We use the parallel axis theorem if needed, but for simplicity, we sum the
        # diagonal terms assuming members are centered at origin or use a simplified model.
        # For a dumbbell, we can compute exactly.
        # Here we use a simplified sum of member inertias about their own centers,
        # then shift to COM if necessary. For now, we assume members are small or
        # the error is acceptable for DEM calibration.
        I_body = np.zeros((3, 3))
        com_body = np.zeros(3)
        total_mass = 0.0
        for m in members:
            m_vol = (4/3) * np.pi * m.radius**3
            m_mass = self.density * m_vol
            total_mass += m_mass
            com_body += m_mass * m.center_body
            # Inertia of sphere about its own center
            I_sphere = (2/5) * m_mass * m.radius**2 * np.eye(3)
            I_body += I_sphere
        
        if total_mass > 0:
            com_body /= total_mass
        else:
            com_body = np.zeros(3)
            
        self._com_body = com_body
        self._mass = total_mass
        
        # Shift inertia to COM using parallel axis theorem
        # I_com = I_center - m * (d^2 * I_3 - d d^T)
        # For each member, shift from its center to COM
        I_com = np.zeros((3, 3))
        for i, m in enumerate(members):
            m_vol = (4/3) * np.pi * m.radius**3
            m_mass = self.density * m_vol
            d = m.center_body - com_body
            # I_member_about_com = I_member_about_center + m * (|d|^2 * I - d d^T)
            I_shift = m_mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
            I_com += (2/5) * m_mass * m.radius**2 * np.eye(3) + I_shift
            
        self._inertia_body = I_com
        self._inv_inertia_body = np.linalg.inv(I_com)
        
    @property
    def volume(self) -> float:
        return self._volume
    
    @property
    def mass(self) -> float:
        return self._mass
    
    @property
    def inertia(self) -> np.ndarray:
        return self._inertia_body
    
    @property
    def inv_inertia(self) -> np.ndarray:
        return self._inv_inertia_body
    
    @property
    def n_members(self) -> int:
        return self._n_members
    
    @property
    def centers_body(self) -> np.ndarray:
        return self._centers_body
    
    @property
    def radii(self) -> np.ndarray:
        return self._radii
    
    @property
    def com_body(self) -> np.ndarray:
        return self._com_body
