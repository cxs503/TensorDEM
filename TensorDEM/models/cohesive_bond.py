"""
TensorDEM: Cohesive Bond Model (BPM/PBM)
Implements normal/tangential bonds with failure thresholds.
"""
import numpy as np
from dataclasses import dataclass

@dataclass
class CohesiveBond:
    """Cohesive bond between two particles."""
    bond_id: int
    pid1: int
    pid2: int
    kn: float  # Normal stiffness (N/m)
    ks: float  # Shear stiffness (N/m)
    sigma_n_max: float  # Normal strength (Pa)
    sigma_s_max: float  # Shear strength (Pa)
    area: float  # Contact area (m^2)
    
    # Current state
    fn: float = 0.0  # Normal force
    fs: float = 0.0  # Shear force magnitude
    fs_x: float = 0.0
    fs_y: float = 0.0
    fs_z: float = 0.0
    
    # Displacement history (for integration)
    delta_n: float = 0.0
    delta_s_x: float = 0.0
    delta_s_y: float = 0.0
    delta_s_z: float = 0.0
    
    broken: bool = False
    
    def update(self, delta_n, delta_s_x, delta_s_y, delta_s_z):
        """Update bond forces based on displacement increments."""
        if self.broken:
            return
        
        # Update displacements
        self.delta_n += delta_n
        self.delta_s_x += delta_s_x
        self.delta_s_y += delta_s_y
        self.delta_s_z += delta_s_z
        
        # Calculate forces
        self.fn = self.kn * self.delta_n
        self.fs_x = self.ks * self.delta_s_x
        self.fs_y = self.ks * self.delta_s_y
        self.fs_z = self.ks * self.delta_s_z
        self.fs = np.sqrt(self.fs_x**2 + self.fs_y**2 + self.fs_z**2)
        
        # Check failure
        sigma_n = self.fn / self.area
        sigma_s = self.fs / self.area
        
        if abs(sigma_n) > self.sigma_n_max or sigma_s > self.sigma_s_max:
            self.broken = True
    
    def reset(self):
        """Reset bond state (for re-bonding or testing)."""
        self.fn = 0.0
        self.fs = 0.0
        self.fs_x = 0.0
        self.fs_y = 0.0
        self.fs_z = 0.0
        self.delta_n = 0.0
        self.delta_s_x = 0.0
        self.delta_s_y = 0.0
        self.delta_s_z = 0.0
        self.broken = False
