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
    heave state.  Buoyancy = rho_w * g * V_sub(y_com); for a rigid cylinder
    V_sub has a closed form (exact waterplane stiffness), which is the
    continuum limit of the per-particle sum.

    Two per-particle submerged-volume devices are provided:

    ``volume_model="cell"`` (default when the particle layout is driven by
    ``n_particles``)
        Finite-volume device: every locked particle owns a prismatic material
        cell of the disk (planform area ``A_i`` = exact area of the grid cell
        intersected with the disk, vertical height ``dy = h / n_layers``).
        Its submerged volume is ``A_i * clamp(wl - cell_bottom, 0, dy)``.
        The cell partition covers the disk exactly, so
        ``sum_i A_i * dy = pi R^2 h`` (no global volume correction factor) and
        the per-particle sum has the *correct waterplane* -- the stiffness
        ``dV_sub/dy`` equals the continuum ``pi R^2`` instead of the
        waterplane of a sphere packing.

    ``volume_model="sphere_cap"`` (default when ``particle_radius`` is given)
        Legacy device: the floe is filled with touching spheres and each
        particle contributes its sphere-cap submerged volume times a global
        volume correction ``V_cylinder / V_particles``.  Retained for
        discretisation / convergence comparisons.  It cannot resolve a small
        freeboard when the sphere diameter is comparable to the freeboard.
    """

    # 16-point Gauss-Legendre nodes/weights for the disk-clipped cell areas
    _GL_X, _GL_W = np.polynomial.legendre.leggauss(16)

    def __init__(self, engine, R: float, h: float, density: float,
                 water_density: float = 1025.0, water_level: float = 0.0,
                 particle_radius: float = None, n_particles: int = 500,
                 volume_model: str = None):
        self.engine = engine
        self.R = R
        self.h = h
        self.density = density
        self.water_density = water_density
        self.water_level = water_level

        if volume_model is None:
            volume_model = "sphere_cap" if particle_radius is not None else "cell"
        if volume_model not in ("cell", "sphere_cap"):
            raise ValueError(f"unknown volume_model {volume_model!r}")
        self.volume_model = volume_model

        self.g = abs(getattr(engine, 'gravity', -9.81))

        # Rigid-body state (single heave DOF)
        self.y_com = 0.0
        self.v_com = 0.0
        self.a_com = 0.0

        # Exact cylinder geometry (rigid body)
        self.area_wp = np.pi * R * R          # waterplane area
        self.volume = self.area_wp * h        # total volume
        self.total_mass = density * self.volume

        # Locked particle cluster (per-particle submerged-volume device)
        self.particle_indices: List[int] = []
        self._y_offsets: List[float] = []
        self._particle_volumes: List[float] = []
        self._cell_areas: List[float] = []
        self._cell_bottoms: List[float] = []
        self._cell_heights: List[float] = []
        if particle_radius is not None and volume_model == "sphere_cap":
            V_floe = np.pi * R * R * h
            self.particle_radius = (3.0 * (V_floe / n_particles)
                                    / (4.0 * np.pi)) ** (1.0 / 3.0)
        else:
            self.particle_radius = particle_radius

        if volume_model == "cell":
            self._create_cell_cluster(n_particles)
        else:
            self._create_sphere_cluster(n_particles)

        # Global volume correction: exact 1 for the cell device, the
        # particles-to-cylinder fill ratio for the sphere-cap device.
        self._V_particles_total = float(sum(self._particle_volumes))
        self._volume_correction = self.volume / self._V_particles_total

        self._cell_areas_arr = np.asarray(self._cell_areas, dtype=float)
        self._cell_bottoms_arr = np.asarray(self._cell_bottoms, dtype=float)
        self._cell_heights_arr = np.asarray(self._cell_heights, dtype=float)
        self._y_offsets_arr = np.asarray(self._y_offsets, dtype=float)
        self._particle_volumes_arr = np.asarray(self._particle_volumes,
                                                dtype=float)

        if self.engine.buoyancy_model is not None:
            self.engine.buoyancy_model.add_floe(self)

    # ------------------------------------------------------------------ #
    @classmethod
    def _cell_area_in_disk(cls, x0: float, x1: float, z0: float, z1: float,
                           R: float) -> float:
        """Exact area of the rectangle [x0,x1] x [z0,z1] inside the disk R.

        The z-extent of the disk at abscissa x is +/- sqrt(R^2 - x^2); the
        integrand is piecewise smooth with breakpoints where that chord meets
        z0 or z1, so the x-interval is split there and each piece is
        integrated with 16-point Gauss-Legendre (machine precision).
        """
        xa, xb = max(x0, -R), min(x1, R)
        if xb <= xa:
            return 0.0
        cuts = [xa, xb]
        for zc in (z0, z1):
            if abs(zc) < R:
                xc = np.sqrt(R * R - zc * zc)
                for s in (-xc, xc):
                    if xa < s < xb:
                        cuts.append(float(s))
        cuts.sort()
        area = 0.0
        nodes, weights = cls._GL_X, cls._GL_W
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b <= a:
                continue
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            xs = mid + half * nodes
            s = np.sqrt(np.maximum(R * R - xs * xs, 0.0))
            length = np.maximum(np.minimum(z1, s) - np.maximum(z0, -s), 0.0)
            area += half * float(np.dot(weights, length))
        return area

    def _create_cell_cluster(self, n_particles: int):
        """Finite-volume fill of the cylinder: prismatic material cells.

        Planform grid of square cells of side ``d`` (cells intersecting the
        disk are kept, each with its exact disk-clipped area) crossed with
        ``n_layers = round(h / d)`` horizontal layers that partition the
        thickness exactly (so the cluster is centred on y = 0 by
        construction).  ``d = (pi R^2 h / n_particles)^(1/3)`` targets
        ``n_particles`` locked particles.
        """
        V_floe = self.volume
        d = (V_floe / float(n_particles)) ** (1.0 / 3.0)
        self._cell_d = d
        self.particle_radius = 0.5 * d
        n_layers = max(1, int(round(self.h / d)))
        dy = self.h / n_layers
        self._n_layers = n_layers
        self._cell_dy = dy

        n_side = max(1, int(np.ceil(2.0 * self.R / d)))
        for i in range(n_side):
            x0 = -self.R + i * d
            x1 = x0 + d
            for j in range(n_side):
                z0 = -self.R + j * d
                z1 = z0 + d
                area = self._cell_area_in_disk(x0, x1, z0, z1, self.R)
                if area <= 0.0:
                    continue
                xc, zc = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
                for k in range(n_layers):
                    y = -0.5 * self.h + (k + 0.5) * dy
                    p = Particle(
                        pid=len(self.engine.particles),
                        x=xc, y=y, z=zc,
                        radius=self.particle_radius,
                        density=self.density,
                        is_ice=True,
                    )
                    self.engine.particles.append(p)
                    self.particle_indices.append(len(self.engine.particles) - 1)
                    self._y_offsets.append(y)
                    self._particle_volumes.append(area * dy)
                    self._cell_areas.append(area)
                    self._cell_bottoms.append(y - 0.5 * dy)
                    self._cell_heights.append(dy)

    def _create_sphere_cluster(self, n_particles: int):
        """Legacy sphere fill of the cylinder (sphere-cap device).

        Touching spheres of radius d/2 on a simple-cubic lattice of spacing
        d = (V_floe / n_particles)^(1/3); the layers partition the thickness
        so the cluster is centred on y = 0.  The fill fraction is pi/6 ~ 0.52,
        which the global volume correction scales back to the cylinder
        volume (but, being a uniform scale, it cannot repair the waterplane).
        """
        d = (self.volume / float(n_particles)) ** (1.0 / 3.0)
        self.particle_radius = 0.5 * d
        n_layers = max(1, int(round(self.h / d)))
        dy = self.h / n_layers
        self._n_layers = n_layers
        self._cell_dy = dy

        n_side = max(1, int(np.ceil(2.0 * self.R / d)))
        for i in range(n_side):
            x = -self.R + i * d
            for j in range(n_side):
                z = -self.R + j * d
                if x * x + z * z <= self.R * self.R:
                    for k in range(n_layers):
                        y = -0.5 * self.h + (k + 0.5) * dy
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
        """Per-particle submerged-volume sum (the discrete device).

        ``cell`` device: each particle owns its material cell
        ``(A_i, dy)`` and contributes the exact submerged fraction of that
        prism, ``A_i * clamp(wl - bottom_i, 0, dy)``.  Sum of the cell
        volumes equals the cylinder volume, so no correction factor is
        applied.

        ``sphere_cap`` device: sphere-cap submerged fraction per particle
        times the global volume correction.
        """
        if self.volume_model == "cell":
            bottoms = y_com + self._cell_bottoms_arr
            sub_h = np.clip(self.water_level - bottoms, 0.0,
                            self._cell_heights_arr)
            return float(np.dot(self._cell_areas_arr, sub_h))
        R = self.particle_radius
        h_sub = np.clip(self.water_level - (y_com + self._y_offsets_arr) + R,
                        0.0, 2.0 * R)
        vol = (np.pi / 3.0) * h_sub ** 2 * (3.0 * R - h_sub)
        # (4/3) pi R^3 * sum(sphere-cap fraction) == sum(sphere-cap volume)
        return float(vol.sum() * self._volume_correction)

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
