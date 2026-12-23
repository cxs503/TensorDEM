"""
TensorDEM: Core Particle Class with Thermal Properties
Extended to support thermomechanical coupling for ice melting simulations.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class Particle:
    """Discrete element particle with thermal properties."""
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
    
    # Thermal properties (for thermomechanical coupling)
    temperature: float = 0.0  # Current temperature (K)
    specific_heat: float = 2100.0  # Specific heat capacity (J/(kg·K)) for ice
    thermal_conductivity: float = 2.22  # Thermal conductivity (W/(m·K)) for ice
    melting_point: float = 273.15  # Melting point (K)
    latent_heat: float = 334000.0  # Latent heat of fusion (J/kg) for ice
    initial_temperature: float = 0.0  # Initial temperature for tracking
    melted: bool = False  # Whether particle has completely melted
    melted_mass: float = 0.0  # Mass that has melted
    heat_content: float = 0.0  # Total heat content (J) relative to melting point
    contact_heat_flux: float = 0.0  # Heat flux from contacts (W)
    friction_heat: float = 0.0  # Heat from friction (J)
    
    def __post_init__(self):
        if self.mass == 0:
            self.mass = self.density * (4/3) * np.pi * self.radius**3
        if self.inertia == 0:
            self.inertia = 0.4 * self.mass * self.radius**2  # Sphere
        if self.initial_temperature == 0.0:
            self.initial_temperature = self.temperature
        # Update heat content (relative to melting point)
        self.heat_content = self.mass * self.specific_heat * (self.temperature - self.melting_point)
    
    def get_volume(self) -> float:
        """Get particle volume."""
        return (4/3) * np.pi * self.radius**3
    
    def get_surface_area(self) -> float:
        """Get particle surface area."""
        return 4 * np.pi * self.radius**2
    
    def update_radius_from_mass(self, new_mass: float):
        """Update radius based on new mass (for melting)."""
        if new_mass <= 0:
            self.radius = 0
            self.melted = True
            self.mass = 0
        else:
            self.mass = new_mass
            self.radius = (3 * self.mass / (4 * np.pi * self.density)) ** (1/3)
    
    def add_heat(self, Q: float):
        """Add heat energy to particle.
        
        Args:
            Q: Heat energy to add (J). Positive Q means heating, negative means cooling.
        """
        if self.melted or self.radius <= 0:
            return
        
        if self.temperature < self.melting_point:
            # Below melting point: temperature rises (or falls if Q < 0)
            delta_T = Q / (self.mass * self.specific_heat)
            self.temperature += delta_T
            if self.temperature > self.melting_point:
                self.temperature = self.melting_point
            # Update heat_content to reflect new temperature
            self.heat_content = self.mass * self.specific_heat * (self.temperature - self.melting_point)
        elif self.temperature >= self.melting_point:
            # At or above melting point: phase change or cooling
            if Q > 0:
                # Heating: melt ice
                self.heat_content += Q
                melted_mass = self.heat_content / self.latent_heat
                if melted_mass >= self.mass:
                    # Completely melted
                    self.melted = True
                    self.melted_mass = self.mass
                    self.radius = 0
                    self.mass = 0
                    self.heat_content = 0
                else:
                    # Partially melted
                    self.melted_mass += melted_mass
                    self.update_radius_from_mass(self.mass - melted_mass)
                    self.heat_content = 0  # All heat used for phase change
            elif Q <= 0:
                # Cooling: temperature decreases
                delta_T = Q / (self.mass * self.specific_heat)
                self.temperature += delta_T
                if self.temperature < self.melting_point:
                    self.temperature = self.melting_point
                # Update heat_content to reflect new temperature
                self.heat_content = self.mass * self.specific_heat * (self.temperature - self.melting_point)
    
    def get_contact_area_hertz(self, other: 'Particle') -> float:
        """Calculate Hertz contact area with another particle.
        
        Args:
            other: Contacting particle
            
        Returns:
            Contact area (m^2)
        """
        dx = other.x - self.x
        dy = other.y - self.y
        dz = other.z - self.z
        dist = np.sqrt(dx**2 + dy**2 + dz**2)
        min_dist = self.radius + other.radius
        
        if dist >= min_dist:
            return 0.0
        
        overlap = min_dist - dist
        # Hertz contact radius: a = sqrt(R*delta)
        R_eff = (self.radius * other.radius) / (self.radius + other.radius)
        a = np.sqrt(R_eff * overlap)
        return np.pi * a**2
    
    def get_contact_area_linear(self, other: 'Particle') -> float:
        """Calculate linear spring contact area.
        
        Args:
            other: Contacting particle
            
        Returns:
            Contact area (m^2)
        """
        dx = other.x - self.x
        dy = other.y - self.y
        dz = other.z - self.z
        dist = np.sqrt(dx**2 + dy**2 + dz**2)
        min_dist = self.radius + other.radius
        
        if dist >= min_dist:
            return 0.0
        
        overlap = min_dist - dist
        # Linear contact area approximation
        R_eff = (self.radius * other.radius) / (self.radius + other.radius)
        a = np.sqrt(2 * R_eff * overlap)
        return np.pi * a**2
