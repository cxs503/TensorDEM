"""
TensorDEM: Contact Parameters and Box Obstacle for Clump DEM

ContactParams: Stores contact model parameters (stiffness, damping, friction).
BoxObstacle: A box-shaped obstacle (wall, floor, platen) for clump interactions.
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ContactParams:
    """Contact model parameters."""
    kn: float = 1e5          # Normal stiffness (N/m)
    kt_ratio: float = 0.5    # Tangential stiffness ratio (kt/kn)
    zeta: float = 0.1        # Damping ratio
    mu: float = 0.5          # Friction coefficient
    mu_roll: float = 0.0     # Rolling friction coefficient


class BoxObstacle:
    """A box-shaped obstacle (wall, floor, platen).
    
    The box is defined by its center and half-extents in the world frame.
    It has a friction coefficient mu.
    """
    def __init__(self, center: Tuple[float, float, float],
                 half: Tuple[float, float, float],
                 mu: float = 0.0, name: str = ""):
        self.center = np.array(center, dtype=float)
        self.half = np.array(half, dtype=float)
        self.mu = mu
        self.name = name
        
        # Precompute box corners and faces for collision detection
        # Box spans [cx-hx, cx+hx] x [cy-hy, cy+hy] x [cz-hz, cz+hz]
        self.lo = self.center - self.half
        self.hi = self.center + self.half
        
    def contains_point(self, p: np.ndarray) -> bool:
        """Check if a point is inside the box."""
        return np.all((p >= self.lo) & (p <= self.hi))
    
    def distance_to_point(self, p: np.ndarray) -> Tuple[float, np.ndarray]:
        """Compute signed distance from point to box surface.
        
        Returns:
            (distance, normal): distance is negative if inside, normal points outward.
        """
        dx = np.maximum(self.lo - p, p - self.hi)
        dist_sq = np.sum(dx**2)
        dist = np.sqrt(dist_sq)
        
        # Normal points outward from box surface to point
        if dist > 0:
            normal = (p - self.center) / dist
            # Ensure normal points outward
            if np.dot(normal, p - self.center) < 0:
                normal = -normal
        else:
            # Inside box: normal is undefined, return zero
            normal = np.zeros(3)
            
        return dist, normal
    
    def intersect_sphere(self, center: np.ndarray, radius: float) -> Tuple[float, np.ndarray]:
        """Check intersection between box and sphere.
        
        Returns:
            (overlap, normal): overlap is positive if intersecting, normal points from box to sphere center.
        """
        # Find closest point on box to sphere center
        closest = np.clip(center, self.lo, self.hi)
        dx = center - closest
        dist_sq = np.sum(dx**2)
        dist = np.sqrt(dist_sq)
        
        if dist < radius:
            if dist > 1e-12:
                normal = dx / dist
            else:
                # Sphere center inside box: compute normal based on closest face
                # Find which face is closest and use its outward normal
                dists = np.zeros(6)
                dists[0] = center[0] - self.lo[0]  # -x face
                dists[1] = self.hi[0] - center[0]  # +x face
                dists[2] = center[1] - self.lo[1]  # -y face
                dists[3] = self.hi[1] - center[1]  # +y face
                dists[4] = center[2] - self.lo[2]  # -z face
                dists[5] = self.hi[2] - center[2]  # +z face
                min_idx = np.argmin(dists)
                # Normal points from box surface toward sphere center (outward from box)
                normals = np.array([
                    [-1, 0, 0],  # -x face
                    [1, 0, 0],   # +x face
                    [0, -1, 0],  # -y face
                    [0, 1, 0],   # +y face
                    [0, 0, -1],  # -z face
                    [0, 0, 1],   # +z face
                ])
                normal = normals[min_idx]
            overlap = radius - dist
            return overlap, normal
        else:
            return 0.0, np.zeros(3)
