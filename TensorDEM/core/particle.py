"""
TensorDEM: Core Particle Class
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional

@dataclass
class Particle:
    """Discrete element particle."""
    pid: int
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    radius: float = 1.0
    density: float = 1000.0
    mass: float = 0.0
    inertia: float = 0.0
    is_ice: bool = False
    is_wall: bool = False
    wall_velocity_x: float = 0.0
    wall_velocity_y: float = 0.0
    wall_velocity_z: float = 0.0
    bonds: List[int] = field(default_factory=list)  # List of bond IDs
    broken: bool = False
    
    def __post_init__(self):
        if self.mass == 0:
            self.mass = self.density * (4/3) * np.pi * self.radius**3
        if self.inertia == 0:
            self.inertia = 0.4 * self.mass * self.radius**2  # Sphere
