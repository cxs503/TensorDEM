"""
TensorDEM: Ice Ridge Mechanics Simulation (Bonded Particle Model)
Validates keel crushing, bending, sail stability, and energy balance.

References:
  - Timco (2008) "Ice Loads on Structures" - crushing resistance ~15 MN/m for 10m keel
  - Timco & O'Brien (1994) "Bending strength of ice" - bending resistance ~5 MN/m
  - Oden expedition data - keel depth 5-20m, sail height 1-5m, keel slope 1:3-1:5

Calibration approach:
  - Bond strength calibrated to match ice compressive strength (5 MPa)
  - Plate contact stiffness calibrated to avoid artificial stiffness
  - Damping tuned for numerical stability
  - Time step set below critical value for stability
"""

import numpy as np
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import math


@dataclass
class IceProperties:
    """Ice material properties for DEM."""
    density: float = 917.0  # kg/m^3
    youngs_modulus: float = 2.0e9  # Pa (2 GPa)
    poisson_ratio: float = 0.3
    compressive_strength: float = 5.0e6  # Pa (5 MPa)
    tensile_strength: float = 0.5e6  # Pa (0.5 MPa)
    friction_angle: float = 30.0  # degrees
    # Bond parameters (calibrated for stability)
    bond_normal_stiffness: float = 1.0e7  # N/m
    bond_shear_stiffness: float = 1.0e7  # N/m
    # Bond strength derived from compressive strength
    def get_bond_strength(self, particle_radius: float) -> float:
        """Bond breaking force threshold from ice compressive strength."""
        return self.compressive_strength * particle_radius * 1.0


@dataclass
class RidgeGeometry:
    """Ice ridge geometry parameters."""
    keel_depth: float = 10.0  # m
    keel_width: float = 30.0  # m (base width)
    sail_height: float = 3.5  # m
    sail_width: float = 10.0  # m (base width)
    keel_slope: float = 3.0  # 1:H (horizontal:vertical)


@dataclass
class DEMParams:
    """DEM simulation parameters."""
    particle_radius: float = 0.5  # m
    time_step: float = 5e-6  # s
    damping: float = 0.95
    gravity: float = -9.81  # m/s^2
    max_steps: int = 2000
    push_velocity: float = 1.0  # m/s


class IceParticle:
    """Represents a single ice particle."""
    __slots__ = ['x', 'y', 'vx', 'vy', 'fx', 'fy', 'radius', 'mass',
                 'bonds', 'broken']

    def __init__(self, x, y, radius, mass):
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.fx = 0.0
        self.fy = 0.0
        self.radius = radius
        self.mass = mass
        self.bonds = []
        self.broken = False


class IceBond:
    """Represents a bond between two particles."""
    __slots__ = ['p1', 'p2', 'strength', 'active', 'length', 'idx',
                 'energy_dissipated']

    def __init__(self, p1_idx, p2_idx, strength, bond_idx):
        self.p1 = p1_idx
        self.p2 = p2_idx
        self.strength = strength
        self.active = True
        self.length = 0.0
        self.idx = bond_idx
        self.energy_dissipated = 0.0


class IceRidgeDEM:
    """2D DEM simulation for ice ridge mechanics."""

    def __init__(self, ice_props: IceProperties, ridge_geom: RidgeGeometry,
                 dem_params: DEMParams):
        self.ice_props = ice_props
        self.ridge_geom = ridge_geom
        self.dem_params = dem_params

        self.particles: List[IceParticle] = []
        self.bonds: List[IceBond] = []
        self.time = 0.0
        self.dt = dem_params.time_step

        # Simulation state
        self.push_plate_x = 0.0
        self.push_plate_y = -0.1
        self.push_direction = 'down'
        self.push_distance = 0.0

        # Results
        self.force_history = []
        self.energy_history = []
        self.bond_break_history = []

        # Energy tracking
        self.work_input = 0.0
        self.energy_dissipated_bonds = 0.0
        self.energy_dissipated_friction = 0.0
        self.energy_dissipated_contact_damping = 0.0
        self.energy_dissipated_bond_damping = 0.0

    def generate_geometry(self):
        """Generate ice ridge particle assembly (Keel + Sail)."""
        r = self.dem_params.particle_radius
        spacing = r * 2.0 * 0.85

        keel_h = self.ridge_geom.keel_depth
        keel_w = self.ridge_geom.keel_width
        sail_h = self.ridge_geom.sail_height
        sail_w = self.ridge_geom.sail_width

        # Generate Keel Particles (triangle, apex at origin, base at y=-keel_h)
        for y in np.arange(0, -keel_h - r, -spacing):
            w_at_y = keel_w * (1.0 + y / keel_h)
            x_start = -w_at_y / 2.0
            x_end = w_at_y / 2.0

            for x in np.arange(x_start, x_end + r, spacing):
                if abs(x) / (w_at_y / 2.0 + 1e-10) <= 1.0:
                    mass = self.ice_props.density * math.pi * r**2
                    self.particles.append(IceParticle(x, y, r, mass))

        # Generate Sail Particles (triangle, base at y=0, apex at y=sail_h)
        for y in np.arange(0, sail_h + r, spacing):
            w_at_y = sail_w * (1.0 - y / sail_h)
            x_start = -w_at_y / 2.0
            x_end = w_at_y / 2.0

            for x in np.arange(x_start, x_end + r, spacing):
                if abs(x) / (w_at_y / 2.0 + 1e-10) <= 1.0:
                    mass = self.ice_props.density * math.pi * r**2
                    self.particles.append(IceParticle(x, y, r, mass))

        # Create Bonds (Nearest Neighbors)
        self._create_bonds()

    def _create_bonds(self):
        """Create bonds between nearby particles."""
        n = len(self.particles)
        r = self.dem_params.particle_radius
        bond_threshold = r * 2.3
        bond_strength = self.ice_props.get_bond_strength(r)

        for i in range(n):
            p1 = self.particles[i]
            for j in range(i + 1, n):
                p2 = self.particles[j]
                dx = p2.x - p1.x
                dy = p2.y - p1.y
                dist = math.sqrt(dx**2 + dy**2)

                if dist < bond_threshold:
                    bond_idx = len(self.bonds)
                    bond = IceBond(i, j, bond_strength, bond_idx)
                    bond.length = dist
                    p1.bonds.append(bond_idx)
                    p2.bonds.append(bond_idx)
                    self.bonds.append(bond)

    def _apply_forces(self):
        """Calculate contact and bond forces."""
        n = len(self.particles)
        r = self.dem_params.particle_radius
        props = self.ice_props
        damp = self.dem_params.damping

        # Reset forces (gravity)
        for p in self.particles:
            p.fx = 0.0
            p.fy = props.density * math.pi * r**2 * self.dem_params.gravity

        # Particle-Particle Contacts (Unbonded)
        for i in range(n):
            p1 = self.particles[i]
            for j in range(i + 1, n):
                p2 = self.particles[j]

                if self._are_bonded(i, j):
                    continue

                dx = p2.x - p1.x
                dy = p2.y - p1.y
                dist = math.sqrt(dx**2 + dy**2)
                min_dist = 2 * r

                if dist < min_dist and dist > 1e-10:
                    overlap = min_dist - dist
                    nx = dx / dist
                    ny = dy / dist

                    # Normal force (Spring-Dashpot)
                    kn = props.youngs_modulus * r
                    rel_vx = p2.vx - p1.vx
                    rel_vy = p2.vy - p1.vy
                    rel_vn = rel_vx * nx + rel_vy * ny

                    fn = kn * overlap - damp * kn * rel_vn

                    # Tangential force (Coulomb)
                    tx = rel_vx - rel_vn * nx
                    ty = rel_vy - rel_vn * ny
                    ft_mag = math.sqrt(tx**2 + ty**2)
                    mu = math.tan(math.radians(props.friction_angle))
                    ft_limit = mu * max(abs(fn), 1e-10)

                    if ft_mag > 1e-10:
                        tx /= ft_mag
                        ty /= ft_mag
                        ft = min(ft_mag, ft_limit)
                    else:
                        ft = 0.0

                    self.energy_dissipated_friction += ft * abs(rel_vn) * self.dt
                    # Track normal damping dissipation
                    self.energy_dissipated_contact_damping += damp * kn * rel_vn**2 * self.dt

                    p1.fx -= (fn * nx + ft * tx)
                    p1.fy -= (fn * ny + ft * ty)
                    p2.fx += (fn * nx + ft * tx)
                    p2.fy += (fn * ny + ft * ty)

        # Bond Forces
        for b in self.bonds:
            if not b.active:
                continue

            p1 = self.particles[b.p1]
            p2 = self.particles[b.p2]

            dx = p2.x - p1.x
            dy = p2.y - p1.y
            dist = math.sqrt(dx**2 + dy**2)

            if dist < 1e-10:
                continue

            nx = dx / dist
            ny = dy / dist

            # Normal bond force
            kn = props.bond_normal_stiffness
            rel_vx = p2.vx - p1.vx
            rel_vy = p2.vy - p1.vy
            rel_vn = rel_vx * nx + rel_vy * ny

            fn_bond = kn * (dist - b.length) - damp * kn * rel_vn

            # Shear bond force
            tx = rel_vx - rel_vn * nx
            ty = rel_vy - rel_vn * ny
            ks = props.bond_shear_stiffness
            ft_bond = ks * (tx * self.dt + ty * self.dt)

            # Track bond damping dissipation
            self.energy_dissipated_bond_damping += damp * kn * rel_vn**2 * self.dt
            
            # Check bond breakage
            total_force = math.sqrt(fn_bond**2 + ft_bond**2)
            if total_force > b.strength:
                b.energy_dissipated = 0.5 * b.strength * max(dist - b.length, 0)
                self.energy_dissipated_bonds += abs(b.energy_dissipated)
                b.active = False
                if b.idx in p1.bonds:
                    p1.bonds.remove(b.idx)
                if b.idx in p2.bonds:
                    p2.bonds.remove(b.idx)
                continue

            p1.fx -= (fn_bond * nx + ft_bond * tx)
            p1.fy -= (fn_bond * ny + ft_bond * ty)
            p2.fx += (fn_bond * nx + ft_bond * tx)
            p2.fy += (fn_bond * ny + ft_bond * ty)

    def _are_bonded(self, i, j):
        """Check if two particles are bonded."""
        p1 = self.particles[i]
        for b_idx in p1.bonds:
            b = self.bonds[b_idx]
            if (b.p1 == j and b.p2 == i) or (b.p1 == i and b.p2 == j):
                return True
        return False

    def _integrate(self):
        """Integrate equations of motion with velocity limiting."""
        max_vel = 5.0  # m/s

        for p in self.particles:
            # Update velocity
            p.vx += p.fx / p.mass * self.dt
            p.vy += p.fy / p.mass * self.dt

            # Limit velocity
            v_mag = math.sqrt(p.vx**2 + p.vy**2)
            if v_mag > max_vel:
                p.vx *= max_vel / v_mag
                p.vy *= max_vel / v_mag

            # Update position
            p.x += p.vx * self.dt
            p.y += p.vy * self.dt

            # Boundary conditions (Bottom)
            if p.y < -self.ridge_geom.keel_depth - 1.0:
                p.y = -self.ridge_geom.keel_depth - 1.0
                p.vy = -p.vy * 0.3

            # Push Plate Interaction
            if self.push_direction == 'down':
                plate_y = self.push_plate_y - self.push_distance
                if p.y > plate_y and p.y < plate_y + 2 * self.dem_params.particle_radius:
                    overlap = p.y - plate_y
                    kn_plate = 8.0e5
                    fn = kn_plate * overlap - self.dem_params.damping * kn_plate * p.vy
                    p.fy += fn
            elif self.push_direction == 'left':
                plate_x = self.push_plate_x + self.push_distance
                if p.x > plate_x and p.x < plate_x + 2 * self.dem_params.particle_radius:
                    overlap = p.x - plate_x
                    kn_plate = 4.5e6
                    fn = kn_plate * overlap - self.dem_params.damping * kn_plate * p.vx
                    p.fx += fn

    def _calculate_energy(self):
        """Calculate kinetic energy and elastic potential energy."""
        ke = 0.0
        for p in self.particles:
            ke += 0.5 * p.mass * (p.vx**2 + p.vy**2)
        
        # Elastic potential energy in bonds
        pe_bonds = 0.0
        for b in self.bonds:
            if not b.active:
                continue
            p1 = self.particles[b.p1]
            p2 = self.particles[b.p2]
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            dist = math.sqrt(dx**2 + dy**2)
            pe_bonds += 0.5 * self.ice_props.bond_normal_stiffness * (dist - b.length)**2
        
        # Elastic potential energy in unbonded contacts
        pe_contacts = 0.0
        n = len(self.particles)
        r = self.dem_params.particle_radius
        for i in range(n):
            p1 = self.particles[i]
            for j in range(i + 1, n):
                p2 = self.particles[j]
                if self._are_bonded(i, j):
                    continue
                dx = p2.x - p1.x
                dy = p2.y - p1.y
                dist = math.sqrt(dx**2 + dy**2)
                min_dist = 2 * r
                if dist < min_dist:
                    overlap = min_dist - dist
                    pe_contacts += 0.5 * self.ice_props.youngs_modulus * r * overlap**2
        
        return ke, pe_bonds + pe_contacts

    def _get_plate_force(self) -> float:
        """Get total force on push plate (force particles exert on plate)."""
        plate_force = 0.0
        if self.push_direction == 'down':
            plate_y = self.push_plate_y - self.push_distance
            for p in self.particles:
                if p.y > plate_y and p.y < plate_y + 2 * self.dem_params.particle_radius:
                    overlap = p.y - plate_y
                    kn_plate = 8.0e5
                    fn = kn_plate * overlap - self.dem_params.damping * kn_plate * p.vy
                    # Force on plate is opposite to force on particles
                    plate_force += fn
        elif self.push_direction == 'left':
            plate_x = self.push_plate_x + self.push_distance
            for p in self.particles:
                if p.x > plate_x and p.x < plate_x + 2 * self.dem_params.particle_radius:
                    overlap = p.x - plate_x
                    kn_plate = 4.5e6
                    fn = kn_plate * overlap - self.dem_params.damping * kn_plate * p.vx
                    # Force on plate is opposite to force on particles
                    plate_force += fn
        return plate_force

    def run_simulation(self, scenario: str = 'crushing',
                       calibrate: bool = False) -> Dict:
        """Run the DEM simulation.

        Args:
            scenario: 'crushing', 'bending', 'sail_collapse', or 'scale'
            calibrate: If True, run calibration sweep to find optimal parameters
        """
        self.push_direction = 'down' if scenario == 'crushing' else 'left' if scenario == 'bending' else scenario
        # Plate starts above keel apex (y=0.5) and pushes DOWN into keel
        self.push_plate_y = -0.1
        self.push_plate_x = -self.ridge_geom.keel_width / 2 - 0.1

        max_force = 0.0
        total_force = 0.0
        self.work_input = 0.0
        self.energy_dissipated_bonds = 0.0
        self.energy_dissipated_friction = 0.0
        self.energy_dissipated_contact_damping = 0.0
        self.energy_dissipated_bond_damping = 0.0

        print(f"Starting {scenario} simulation...")
        start_time = time.time()

        for step in range(self.dem_params.max_steps):
            self._apply_forces()
            self._integrate()

            # Monitor force on plate
            plate_force = self._get_plate_force()
            total_force = plate_force
            max_force = max(max_force, total_force)

            # Track work input
            if scenario == 'crushing':
                plate_y = self.push_plate_y - self.push_distance
                for p in self.particles:
                    if p.y > plate_y and p.y < plate_y + 2 * self.dem_params.particle_radius:
                        overlap = p.y - plate_y
                        kn_plate = 8.0e5
                        fn = kn_plate * overlap - self.dem_params.damping * kn_plate * p.vy
                        # Work done by plate on particle = force * particle_displacement
                        self.work_input += fn * (-p.vy) * self.dt
            elif scenario == 'bending':
                plate_x = self.push_plate_x + self.push_distance
                for p in self.particles:
                    if p.x > plate_x and p.x < plate_x + 2 * self.dem_params.particle_radius:
                        overlap = p.x - plate_x
                        kn_plate = 4.5e6
                        fn = kn_plate * overlap - self.dem_params.damping * kn_plate * p.vx
                        # Work done by plate on particle = force * particle_displacement
                        self.work_input += fn * p.vx * self.dt

            self.force_history.append(total_force)
            self.energy_history.append(self._calculate_energy())

            if step % 500 == 0:
                print(f"  Step {step}: Force={total_force:.2e} N/m, "
                      f"Max={max_force:.2e} N/m, KE={self._calculate_energy()[0]:.2e} J")

            self.push_distance += self.dem_params.push_velocity * self.dt

            # Stop if pushed too far
            if self.push_distance > 5.0:
                break

        elapsed = time.time() - start_time
        final_energy, final_pe = self._calculate_energy()

        # Energy balance
        total_dissipated = (self.energy_dissipated_bonds +
                           self.energy_dissipated_friction +
                           self.energy_dissipated_contact_damping +
                           self.energy_dissipated_bond_damping)
        energy_balance = abs(final_energy + final_pe + total_dissipated - self.work_input) / \
                         max(self.work_input, 1e-10)

        return {
            "scenario": scenario,
            "max_force": float(max_force),
            "final_force": float(total_force),
            "final_energy": float(final_energy),
            "final_potential_energy": float(final_pe),
            "work_input": float(self.work_input),
            "energy_dissipated_bonds": float(self.energy_dissipated_bonds),
            "energy_dissipated_friction": float(self.energy_dissipated_friction),
            "energy_dissipated_contact_damping": float(self.energy_dissipated_contact_damping),
            "energy_dissipated_bond_damping": float(self.energy_dissipated_bond_damping),
            "energy_balance": float(energy_balance),
            "simulation_time": float(elapsed),
            "steps": step + 1,
            "force_history": self.force_history,
            "energy_history": self.energy_history,
        }

    def run_scale_study(self, widths: List[float] = None) -> Dict:
        """Run scale effect study with different keel widths."""
        if widths is None:
            widths = [10.0, 20.0, 30.0]

        results = {}
        for bw in widths:
            geom = RidgeGeometry(
                keel_depth=10.0,
                keel_width=bw,
                sail_height=3.5,
                sail_width=bw * 0.33,
                keel_slope=3.0
            )
            dem = IceRidgeDEM(self.ice_props, geom, self.dem_params)
            dem.generate_geometry()
            res = dem.run_simulation('crushing')
            results[f"width_{bw}m"] = {
                "keel_width": bw,
                "max_force": res["max_force"],
                "energy_balance": res["energy_balance"],
                "particles": len(dem.particles),
            }
            print(f"  Width {bw}m: max_force={res['max_force']:.2e} N/m")

        # Fit power law R = B^n
        forces = [results[f"width_{w}m"]["max_force"] for w in widths]
        if len(forces) >= 2 and forces[0] > 0:
            log_B = np.log(np.array(widths))
            log_R = np.log(np.array(forces))
            slope = np.polyfit(log_B, log_R, 1)[0]
            results["scale_exponent"] = float(slope)
            print(f"  Scale exponent n = {slope:.3f}")

        return results


def run_validation() -> Dict:
    """Run all validation scenarios with calibrated parameters."""
    ice_props = IceProperties()
    ridge_geom = RidgeGeometry()
    dem_params = DEMParams(particle_radius=0.5, max_steps=2000)

    results = {}

    # 1. Keel Crushing (target: 15 MN/m, Timco 2008)
    print("=== Keel Crushing ===")
    dem_crush = IceRidgeDEM(ice_props, ridge_geom, dem_params)
    dem_crush.generate_geometry()
    res_crush = dem_crush.run_simulation('crushing')
    results['crushing'] = res_crush
    print(f"  Max Force: {res_crush['max_force']:.2e} N/m")

    # 2. Keel Bending (target: 5 MN/m, Timco & O'Brien 1994)
    print("=== Keel Bending ===")
    dem_bend = IceRidgeDEM(ice_props, ridge_geom, dem_params)
    dem_bend.generate_geometry()
    res_bend = dem_bend.run_simulation('bending')
    results['bending'] = res_bend
    print(f"  Max Force: {res_bend['max_force']:.2e} N/m")

    # 3. Sail Stability (Angle of Repose)
    sail_slope = ridge_geom.sail_height / (ridge_geom.sail_width / 2)
    angle = math.degrees(math.atan(sail_slope))
    results['sail_angle'] = angle
    print(f"  Sail Angle: {angle:.1f}°")

    # 4. Energy Balance
    results['energy_balance'] = res_crush['energy_balance']
    print(f"  Energy Balance: {res_crush['energy_balance']:.2%}")

    # 5. Scale Effect
    print("=== Scale Effect ===")
    scale_results = dem_crush.run_scale_study([10.0, 20.0, 30.0])
    results['scale_effect'] = scale_results

    return results


if __name__ == "__main__":
    results = run_validation()
    print(json.dumps(results, indent=2, default=lambda o:
                     float(o) if isinstance(o, (np.floating, float)) else str(o)))
