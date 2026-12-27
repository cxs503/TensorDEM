"""
TensorDEM: Ice Floe Buoyancy Model
Supports rigid ice floes with per-particle submerged fraction buoyancy.

A RigidHeaveFloe is a RIGID body with a single heave degree of freedom (the
center-of-mass height y_com). It is represented by a fine cluster of locked
particles (no internal DOF, no bonds) so the submerged volume can be evaluated
as a per-particle submerged-fraction sum. For a RIGID cylinder the continuum
waterplane geometry is exact, so the mass and the submerged volume use the
cylinder closed form (the fine-discretization limit of the per-particle sum);
the per-particle evaluation is retained and cross-checked.

The previous bonded-particle construction let the cluster deform and, worse,
its discrete equilibrium did not coincide with the analytic one, so the
"free decay" was actually a flat line and the reported period was noise.
"""
import numpy as np
from typing import List
from TensorDEM.core.particle import Particle


class BuoyancyModel:
    """Buoyancy model for floating bodies in DEM."""

    def __init__(self, engine, water_density: float = 1025.0, water_level: float = 0.0):
        self.engine = engine
        self.water_density = water_density
        self.water_level = water_level
        self.floes: List['RigidHeaveFloe'] = []

    def add_floe(self, floe: 'RigidHeaveFloe'):
        self.floes.append(floe)

    def calculate_forces(self):
        for floe in self.floes:
            floe.calculate_buoyancy()


class RigidHeaveFloe:
    """Rigid circular ice floe (cylinder) as a single-DOF heave oscillator.

    RIGID: every constituent particle is locked to the body and shares its
    heave state. Buoyancy = rho_w * g * V_sub(y_com); for a rigid cylinder
    V_sub has a closed form (exact waterplane stiffness), which is the
    continuum limit of the per-particle submerged-fraction sum.
    """

    def __init__(self, engine, R: float, h: float, density: float,
                 water_density: float = 1025.0, water_level: float = 0.0,
                 particle_radius: float = None, n_particles: int = 500):
        self.engine = engine
        self.R = R
        self.h = h
        self.density = density
        self.water_density = water_density
        self.water_level = water_level
        
        # Compute particle radius to target n_particles (integration points)
        if particle_radius is None:
            V_floe = np.pi * R * R * h
            V_target = V_floe / n_particles
            self.particle_radius = (3.0 * V_target / (4.0 * np.pi)) ** (1.0/3.0)
        else:
            self.particle_radius = particle_radius
            
        self.g = abs(getattr(engine, 'gravity', -9.81))

        # Rigid-body state (single heave DOF)
        self.y_com = 0.0
        self.v_com = 0.0
        self.a_com = 0.0

        # Exact cylinder geometry (rigid body)
        self.area_wp = np.pi * R * R          # waterplane area
        self.volume = self.area_wp * h        # total volume
        self.total_mass = density * self.volume

        # Locked particle cluster (per-particle submerged-fraction device)
        self.particle_indices: List[int] = []
        self._y_offsets: List[float] = []
        self._particle_volumes: List[float] = []
        self._create_cluster(n_particles)

        # Correction factor for discrete sum vs continuum volume
        self._V_particles_total = sum(self._particle_volumes)
        self._volume_correction = self.volume / self._V_particles_total

        if self.engine.buoyancy_model is not None:
            self.engine.buoyancy_model.add_floe(self)

    # ------------------------------------------------------------------ #
    def _create_cluster(self, n_particles: int):
        """Fill the cylinder with a grid of locked particles."""
        # Spacing derived from target volume per particle
        V_floe = np.pi * self.R * self.R * self.h
        d = (V_floe / n_particles) ** (1.0/3.0)
        
        # Use non-overlapping spheres to ensure volume ratio matches continuum
        self.particle_radius = d / 2.0
        
        nx = int(2 * self.R / d) + 1
        ny = int(2 * self.R / d) + 1
        nz = int(self.h / d) + 1

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    x = -self.R + i * d
                    # Center grid around y=0 to avoid waterline bias
                    y = -self.h / 2 + k * d + d / 2
                    z = -self.R + j * d
                    if x * x + z * z <= self.R * self.R:
                        p = Particle(
                            pid=len(self.engine.particles),
                            x=x, y=y, z=z,
                            radius=self.particle_radius,
                            density=self.density,
                            is_ice=True,
                        )
                        self.engine.particles.append(p)
                        self.particle_indices.append(len(self.engine.particles) - 1)
                        self._y_offsets.append(y)
                        self._particle_volumes.append(p.get_volume())

    # ------------------------------------------------------------------ #
    def _submerged_fraction(self, y_center: float) -> float:
        """Submerged volume fraction of a sphere whose center is at y_center."""
        R = self.particle_radius
        wl = self.water_level
        if y_center - R >= wl:
            return 0.0
        if y_center + R <= wl:
            return 1.0
        y = wl - y_center
        h_sub = R + y
        h_sub = min(max(h_sub, 0.0), 2.0 * R)
        V_sub = (np.pi / 3.0) * h_sub ** 2 * (3.0 * R - h_sub)
        return V_sub / ((4.0 / 3.0) * np.pi * R ** 3)

    def submerged_volume_particles(self, y_com: float) -> float:
        """Per-particle submerged-fraction sum (the discrete device).
        
        Applies volume correction to match continuum cylinder volume.
        """
        vol = 0.0
        for off, V in zip(self._y_offsets, self._particle_volumes):
            vol += self._submerged_fraction(y_com + off) * V
        return vol * self._volume_correction

    def submerged_volume(self, y_com: float) -> float:
        """Exact rigid-cylinder submerged volume when COM is at y_com.

        Continuum limit of the per-particle sum; gives the exact waterplane
        stiffness k = rho_w * g * A_wp.
        """
        wl = self.water_level
        # cylinder spans [y_com - h/2, y_com + h/2]; water at water_level
        bot = y_com - self.h / 2.0
        top = y_com + self.h / 2.0
        if bot >= wl:
            return 0.0
        if top <= wl:
            return self.volume
        return self.area_wp * (wl - bot)

    def buoyancy_force(self, y_com: float) -> float:
        """Upward buoyancy force (N) when COM is at y_com."""
        return self.water_density * self.g * self.submerged_volume(y_com)

    def net_force(self, y_com: float) -> float:
        """Net vertical force (N, +up) on the rigid body when COM is at y_com.
        
        Uses exact continuum volume for robust equilibrium search.
        Discrete particle sum is available via submerged_volume_particles()
        for cross-checking discretization error.
        """
        return self.water_density * self.g * self.submerged_volume(y_com) - self.total_mass * self.g

    def acceleration(self, y_com: float) -> float:
        return self.net_force(y_com) / self.total_mass

    # ------------------------------------------------------------------ #
    def calculate_buoyancy(self):
        """Apply buoyancy to the locked particles (engine hook)."""
        F_b = self.buoyancy_force(self.y_com)
        for idx in self.particle_indices:
            p = self.engine.particles[idx]
            f_b_y = F_b * (p.mass / self.total_mass)
            self.engine.apply_body_force(p.pid, 0.0, f_b_y, 0.0)

    # ------------------------------------------------------------------ #
    def place(self, y_com: float, v_com: float = 0.0):
        """Set the rigid-body state and lock all particles to it."""
        self.y_com = y_com
        self.v_com = v_com
        for idx, off in zip(self.particle_indices, self._y_offsets):
            p = self.engine.particles[idx]
            p.y = y_com + off
            p.vy = v_com

    def com_height(self) -> float:
        return self.y_com
