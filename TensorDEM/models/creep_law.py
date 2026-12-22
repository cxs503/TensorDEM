"""
TensorDEM: Creep Constitutive Law
Implements 3-parameter creep model:
  strain_rate = A(T) * sigma^n
where A(T) = A0 * exp(-Q / (R * T_K))
"""
import numpy as np

class CreepLaw:
    """Ice creep constitutive law."""
    
    def __init__(self, A0: float = 1.0e13, Q: float = 60.0e3, R: float = 8.314, n: float = 3.0):
        """
        Args:
            A0: Pre-exponential factor (1/s)
            Q: Activation energy (J/mol)
            R: Gas constant (J/(mol K))
            n: Stress exponent
        """
        self.A0 = A0
        self.Q = Q
        self.R = R
        self.n = n
    
    def get_A(self, T_celsius: float) -> float:
        """Calculate temperature-dependent factor A(T)."""
        T_K = T_celsius + 273.15
        return self.A0 * np.exp(-self.Q / (self.R * T_K))
    
    def strain_rate(self, sigma: float, T_celsius: float) -> float:
        """Calculate steady-state creep strain rate."""
        A = self.get_A(T_celsius)
        return A * (sigma ** self.n)
    
    def get_stress_from_rate(self, strain_rate: float, T_celsius: float) -> float:
        """Invert to get stress from strain rate."""
        A = self.get_A(T_celsius)
        if A == 0:
            return 0.0
        return (strain_rate / A) ** (1.0 / self.n)
