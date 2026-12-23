"""
TensorDEM: Phase Change Model for Ice Melting
Implements melting physics with latent heat and size evolution.

Physics:
- Melting rate: dR/dt = -Q_contact / (4πR²ρL)
- When T >= T_m, latent heat is absorbed
- Particle shrinks as it melts
- Particle disappears when completely melted
"""
import numpy as np
from typing import List, Tuple
from TensorDEM.core.particle import Particle


class PhaseChangeModel:
    """Phase change model for ice melting in DEM."""
    
    def __init__(self, enable_melting: bool = True, 
                 ambient_temperature: float = 273.15,
                 convective_coefficient: float = 100.0):
        """
        Args:
            enable_melting: Whether to enable melting physics
            ambient_temperature: Ambient/environment temperature (K)
            convective_coefficient: Convective heat transfer coefficient (W/(m²·K))
        """
        self.enable_melting = enable_melting
        self.ambient_temperature = ambient_temperature
        self.convective_coefficient = convective_coefficient
    
    def check_melting_condition(self, particle: Particle) -> bool:
        """Check if particle is melting.
        
        Args:
            particle: Particle to check
            
        Returns:
            True if particle is melting (T >= T_m and not fully melted)
        """
        if not self.enable_melting:
            return False
        if particle.melted or particle.radius <= 0:
            return False
        return particle.temperature >= particle.melting_point
    
    def calculate_convective_heat_transfer(self, particle: Particle) -> float:
        """Calculate convective heat transfer from environment.
        
        Q_conv = h * A_surface * (T_env - T_particle)
        
        Args:
            particle: Particle to calculate for
            
        Returns:
            Heat transfer rate (W), positive if heating
        """
        if particle.melted or particle.radius <= 0:
            return 0.0
        
        A_surface = particle.get_surface_area()
        delta_T = self.ambient_temperature - particle.temperature
        
        # Only heat transfer if environment is warmer
        if delta_T <= 0:
            return 0.0
        
        Q_conv = self.convective_coefficient * A_surface * delta_T
        return Q_conv
    
    def calculate_melting_rate(self, particle: Particle, Q_total: float) -> float:
        """Calculate melting rate (radius change rate).
        
        dR/dt = -Q / (4πR²ρL)
        
        Args:
            particle: Melting particle
            Q_total: Total heat input for melting (W)
            
        Returns:
            Radius change rate (m/s), negative for melting
        """
        if particle.melted or particle.radius <= 0:
            return 0.0
        
        if Q_total <= 0:
            return 0.0
        
        R = particle.radius
        rho = particle.density
        L = particle.latent_heat
        
        # dR/dt = -Q / (4πR²ρL)
        dR_dt = -Q_total / (4 * np.pi * R**2 * rho * L)
        
        return dR_dt
    
    def update_melting(self, particle: Particle, dt: float, 
                       Q_contact: float = 0.0, Q_conv: float = 0.0):
        """Update particle melting state.
        
        Note: Contact heat (Q_contact) is already distributed to particles
        by ThermalContactModel.distribute_heat() in the engine.
        This method only handles convection heat and phase change.
        
        Args:
            particle: Particle to update
            dt: Time step (s)
            Q_contact: Heat from contact conduction (W) - already distributed
            Q_conv: Heat from convection (W)
        """
        if not self.enable_melting:
            return
        
        if particle.melted or particle.radius <= 0:
            return
        
        # Add convection heat to particle
        if Q_conv > 0:
            particle.add_heat(Q_conv * dt)
        
        # If melting, update radius based on heat content
        if self.check_melting_condition(particle) and particle.heat_content > 0:
            # Calculate how much mass has melted
            melted_mass = particle.heat_content / particle.latent_heat
            
            if melted_mass >= particle.mass:
                # Completely melted
                particle.melted = True
                particle.melted_mass = particle.mass
                particle.radius = 0
                particle.mass = 0
                particle.heat_content = 0
            else:
                # Partially melted - update radius
                new_mass = particle.mass - melted_mass
                particle.update_radius_from_mass(new_mass)
                particle.heat_content = 0
    
    def get_melted_mass(self, particles: List[Particle]) -> float:
        """Get total melted mass from all particles.
        
        Args:
            particles: List of particles
            
        Returns:
            Total melted mass (kg)
        """
        total_melted = 0.0
        for p in particles:
            if p.melted:
                total_melted += p.melted_mass
            elif p.mass < p.density * (4/3) * np.pi * p.radius**3:
                # Partially melted (shouldn't happen with current implementation)
                pass
        return total_melted
    
    def get_total_mass(self, particles: List[Particle]) -> float:
        """Get total mass of all particles.
        
        Args:
            particles: List of particles
            
        Returns:
            Total mass (kg)
        """
        return sum(p.mass for p in particles if not p.is_wall)
    
    def get_melting_rate(self, particles: List[Particle]) -> float:
        """Get overall melting rate (mass loss rate).
        
        Args:
            particles: List of particles
            
        Returns:
            Mass loss rate (kg/s)
        """
        total_mass = self.get_total_mass(particles)
        if total_mass <= 0:
            return 0.0
        
        melted_mass = self.get_melted_mass(particles)
        # This is cumulative, need time derivative
        return melted_mass  # Return cumulative for now
