"""Thermal conduction and thermal expansion coupling for DEM particle systems.

This module implements:
1. Particle-particle thermal conduction: Q_ij = k_c * A_ij * (T_i - T_j) / d_ij
2. Particle-environment convection: Q_i_inf = h * A_i * (T_i - T_inf)
3. Thermal expansion: delta_R = alpha * R * delta_T
4. Energy balance: E = E_kin + E_elastic + E_thermal

Verification cases:
- 1D particle chain (N particles) with fixed temperatures at both ends
  → steady-state temperature distribution should be linear
- 2D particle layer (N x N) with fixed temperatures on all four sides
- Thermal expansion coupling: contact force correction due to thermal expansion
- Energy balance closure: delta_E = Q_cond + W_mech
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import torch


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ThermalConfig:
    """Configuration for thermal conduction in DEM particle systems.

    Attributes:
        thermal_conductivity: Thermal conductivity of particle material [W/(m·K)]
        convection_coefficient: Heat transfer coefficient for convection [W/(m²·K)]
        thermal_expansion_coeff: Linear thermal expansion coefficient [1/K]
        specific_heat: Specific heat capacity [J/(kg·K)]
        ambient_temperature: Ambient/environment temperature [K]
        enable_thermal_expansion: Whether to enable thermal expansion coupling
        enable_energy_balance: Whether to track energy balance
    """
    thermal_conductivity: float = 2.2  # W/(m·K) for ice
    convection_coefficient: float = 10.0  # W/(m²·K)
    thermal_expansion_coeff: float = 50e-6  # 1/K for ice
    specific_heat: float = 2050.0  # J/(kg·K) for ice
    ambient_temperature: float = 273.15  # K (0°C)
    enable_thermal_expansion: bool = True
    enable_energy_balance: bool = True


# --------------------------------------------------------------------------
# Thermal conduction helpers
# --------------------------------------------------------------------------

def _contact_area_sphere_sphere(radius: float, overlap: float) -> float:
    """Contact area between two equal spheres with given overlap.

    For two spheres of radius R with overlap delta, the contact area is:
    A = pi * R * delta (Hertzian approximation for small overlaps)

    Args:
        radius: Sphere radius [m]
        overlap: Overlap distance [m]

    Returns:
        Contact area [m²]
    """
    if overlap <= 0:
        return 0.0
    return math.pi * radius * overlap


def _contact_area_sphere_sphere_tensor(
    radius: float, overlap: torch.Tensor
) -> torch.Tensor:
    """Vectorized contact area between equal spheres.

    Args:
        radius: Sphere radius [m]
        overlap: Overlap tensor [m]

    Returns:
        Contact area tensor [m²]
    """
    return torch.pi * radius * overlap.clamp_min(0.0)


def thermal_conduction_heat_flux(
    k_c: float,
    radius: float,
    overlap: float,
    distance: float,
    temp_diff: float,
) -> float:
    """Compute heat flux between two particles via conduction.

    Q_ij = k_c * A_ij * (T_i - T_j) / d_ij

    where A_ij is the contact area and d_ij is the center-to-center distance.

    Args:
        k_c: Thermal conductivity [W/(m·K)]
        radius: Sphere radius [m]
        overlap: Contact overlap [m]
        distance: Center-to-center distance [m]
        temp_diff: Temperature difference T_i - T_j [K]

    Returns:
        Heat flux [W] (positive from i to j if T_i > T_j)
    """
    if distance <= 0 or temp_diff == 0:
        return 0.0
    A = _contact_area_sphere_sphere(radius, overlap)
    return k_c * A * temp_diff / distance


def thermal_conduction_heat_flux_tensor(
    k_c: float,
    radius: float,
    overlap: torch.Tensor,
    distance: torch.Tensor,
    temp_diff: torch.Tensor,
) -> torch.Tensor:
    """Vectorized thermal conduction heat flux.

    Args:
        k_c: Thermal conductivity [W/(m·K)]
        radius: Sphere radius [m]
        overlap: Overlap tensor [m]
        distance: Distance tensor [m]
        temp_diff: Temperature difference tensor [K]

    Returns:
        Heat flux tensor [W]
    """
    eps = torch.finfo(distance.dtype).eps
    A = _contact_area_sphere_sphere_tensor(radius, overlap)
    return k_c * A * temp_diff / distance.clamp_min(eps)


def convection_heat_flux(
    h: float,
    radius: float,
    temp_particle: float,
    temp_ambient: float,
) -> float:
    """Compute convective heat flux between particle and environment.

    Q_i_inf = h * A_i * (T_i - T_inf)

    where A_i = 4 * pi * R^2 is the particle surface area.

    Args:
        h: Convection coefficient [W/(m²·K)]
        radius: Sphere radius [m]
        temp_particle: Particle temperature [K]
        temp_ambient: Ambient temperature [K]

    Returns:
        Heat flux [W] (positive if particle is hotter than ambient)
    """
    A_surface = 4.0 * math.pi * radius ** 2
    return h * A_surface * (temp_particle - temp_ambient)


def convection_heat_flux_tensor(
    h: float,
    radius: float,
    temp_particle: torch.Tensor,
    temp_ambient: float,
) -> torch.Tensor:
    """Vectorized convection heat flux.

    Args:
        h: Convection coefficient [W/(m²·K)]
        radius: Sphere radius [m]
        temp_particle: Particle temperature tensor [K]
        temp_ambient: Ambient temperature [K]

    Returns:
        Heat flux tensor [W]
    """
    A_surface = 4.0 * math.pi * radius ** 2
    return h * A_surface * (temp_particle - temp_ambient)


# --------------------------------------------------------------------------
# Thermal expansion
# --------------------------------------------------------------------------

def thermal_expansion_radius_change(
    alpha: float,
    radius: float,
    temp_change: float,
) -> float:
    """Compute radius change due to thermal expansion.

    delta_R = alpha * R * delta_T

    Args:
        alpha: Thermal expansion coefficient [1/K]
        radius: Original radius [m]
        temp_change: Temperature change from reference [K]

    Returns:
        Radius change [m]
    """
    return alpha * radius * temp_change


def thermal_expansion_radius_change_tensor(
    alpha: float,
    radius: float,
    temp_change: torch.Tensor,
) -> torch.Tensor:
    """Vectorized thermal expansion radius change.

    Args:
        alpha: Thermal expansion coefficient [1/K]
        radius: Original radius [m]
        temp_change: Temperature change tensor [K]

    Returns:
        Radius change tensor [m]
    """
    return alpha * radius * temp_change


def thermal_expansion_overlap_correction(
    alpha: float,
    radius: float,
    temp_i: float,
    temp_j: float,
    original_overlap: float,
) -> float:
    """Compute overlap correction due to thermal expansion of two contacting particles.

    When particles expand/contract, the contact overlap changes:
    delta_new = delta_old + alpha * R * (T_i - T_ref) + alpha * R * (T_j - T_ref)
              = delta_old + alpha * R * (T_i + T_j - 2*T_ref)

    For simplicity, we use the average temperature change:
    delta_correction = alpha * R * (T_i + T_j) / 2 * 2 = alpha * R * (T_i + T_j)

    Actually, the correct formula for two identical spheres:
    Each sphere's radius changes by alpha * R * (T - T_ref)
    The center-to-center distance at contact = 2 * R_new = 2 * R * (1 + alpha * T_avg)
    So the overlap correction is: 2 * alpha * R * T_avg = alpha * R * (T_i + T_j)

    But we need to be careful: if T_ref = 0 (reference state), then:
    delta_correction = alpha * R * (T_i + T_j)

    Args:
        alpha: Thermal expansion coefficient [1/K]
        radius: Original radius [m]
        temp_i: Temperature of particle i [K]
        temp_j: Temperature of particle j [K]
        original_overlap: Original overlap [m]

    Returns:
        Corrected overlap [m]
    """
    # Average temperature change from reference (T_ref = 0 K for simplicity)
    avg_temp_change = (temp_i + temp_j) / 2.0
    correction = alpha * radius * avg_temp_change * 2.0  # Both particles expand
    return original_overlap + correction


def thermal_expansion_overlap_correction_tensor(
    alpha: float,
    radius: float,
    temp_i: torch.Tensor,
    temp_j: torch.Tensor,
    original_overlap: torch.Tensor,
) -> torch.Tensor:
    """Vectorized thermal expansion overlap correction.

    Args:
        alpha: Thermal expansion coefficient [1/K]
        radius: Original radius [m]
        temp_i: Temperature tensor of particle i [K]
        temp_j: Temperature tensor of particle j [K]
        original_overlap: Original overlap tensor [m]

    Returns:
        Corrected overlap tensor [m]
    """
    avg_temp_change = (temp_i + temp_j) / 2.0
    correction = alpha * radius * avg_temp_change * 2.0
    return original_overlap + correction


# --------------------------------------------------------------------------
# Thermal energy
# --------------------------------------------------------------------------

def thermal_energy(
    mass: float,
    specific_heat: float,
    temperature: float,
    reference_temperature: float = 0.0,
) -> float:
    """Compute thermal energy relative to reference temperature.

    E_thermal = m * c_p * (T - T_ref)

    Args:
        mass: Particle mass [kg]
        specific_heat: Specific heat capacity [J/(kg·K)]
        temperature: Current temperature [K]
        reference_temperature: Reference temperature [K]

    Returns:
        Thermal energy [J]
    """
    return mass * specific_heat * (temperature - reference_temperature)


def thermal_energy_tensor(
    mass: float,
    specific_heat: float,
    temperature: torch.Tensor,
    reference_temperature: float = 0.0,
) -> torch.Tensor:
    """Vectorized thermal energy.

    Args:
        mass: Particle mass [kg]
        specific_heat: Specific heat capacity [J/(kg·K)]
        temperature: Temperature tensor [K]
        reference_temperature: Reference temperature [K]

    Returns:
        Thermal energy tensor [J]
    """
    return mass * specific_heat * (temperature - reference_temperature)


# --------------------------------------------------------------------------
# 1D Particle Chain Steady-State Solver
# --------------------------------------------------------------------------

@dataclass
class SteadyState1DResult:
    """Result of 1D particle chain steady-state temperature computation.

    Attributes:
        temperatures: Temperature at each particle [K]
        analytical_temperatures: Analytical linear temperature profile [K]
        heat_fluxes: Heat flux through each contact [W]
        num_particles: Number of particles
        left_temp: Left boundary temperature [K]
        right_temp: Right boundary temperature [K]
        max_temp_error: Maximum temperature error vs analytical [K]
        max_temp_error_pct: Maximum temperature error vs analytical [%]
        energy_balance_residual: Energy balance residual [W]
    """
    temperatures: torch.Tensor
    analytical_temperatures: torch.Tensor
    heat_fluxes: torch.Tensor
    num_particles: int
    left_temp: float
    right_temp: float
    max_temp_error: float
    max_temp_error_pct: float
    energy_balance_residual: float


def solve_steady_state_1d(
    num_particles: int,
    radius: float,
    k_c: float,
    left_temp: float,
    right_temp: float,
    h: float = 0.0,
    temp_ambient: float = 0.0,
    device: str = "cpu",
) -> SteadyState1DResult:
    """Solve steady-state temperature distribution in a 1D particle chain.

    For a chain of N particles with fixed temperatures at both ends and
    thermal conduction between neighbors, the steady-state temperature
    distribution is linear:
    T(i) = T_left + (T_right - T_left) * i / (N - 1)

    This function solves the linear system and verifies the solution.

    Args:
        num_particles: Number of particles in the chain
        radius: Particle radius [m]
        k_c: Thermal conductivity [W/(m·K)]
        left_temp: Temperature at left end [K]
        right_temp: Temperature at right end [K]
        h: Convection coefficient [W/(m²·K)] (default 0 = no convection)
        temp_ambient: Ambient temperature [K]
        device: PyTorch device

    Returns:
        SteadyState1DResult with temperatures and diagnostics
    """
    if num_particles < 2:
        raise ValueError("Need at least 2 particles for a chain")

    device = torch.device(device)
    N = num_particles

    # Particle positions (1D chain along x-axis)
    positions = torch.arange(N, dtype=torch.float64, device=device) * 2 * radius
    distances = torch.diff(positions)  # All equal to 2*radius

    # Contact overlaps (assume small overlap for thermal contact)
    overlap = 0.01 * radius  # 1% overlap
    contact_areas = _contact_area_sphere_sphere_tensor(radius,
                                                       torch.full((N - 1,), overlap, dtype=torch.float64, device=device))

    # Thermal conductance between adjacent particles
    # G_ij = k_c * A_ij / d_ij
    G = k_c * contact_areas / distances  # [W/K]

    # Build linear system: G * T = b
    # For interior nodes: G_{i-1}*(T_i - T_{i-1}) + G_i*(T_i - T_{i+1}) = 0
    # For boundary nodes: T_0 = T_left, T_{N-1} = T_right

    A_mat = torch.zeros((N, N), dtype=torch.float64, device=device)
    b_vec = torch.zeros(N, dtype=torch.float64, device=device)

    # Left boundary
    A_mat[0, 0] = 1.0
    b_vec[0] = left_temp

    # Right boundary
    A_mat[N - 1, N - 1] = 1.0
    b_vec[N - 1] = right_temp

    # Interior nodes
    for i in range(1, N - 1):
        A_mat[i, i - 1] = -G[i - 1]
        A_mat[i, i] = G[i - 1] + G[i]
        A_mat[i, i + 1] = -G[i]

        # Add convection if enabled
        if h > 0:
            A_surface = 4.0 * math.pi * radius ** 2
            G_conv = h * A_surface
            A_mat[i, i] += G_conv
            b_vec[i] += G_conv * temp_ambient

    # Solve
    temperatures = torch.linalg.solve(A_mat, b_vec)

    # Analytical solution (linear profile)
    analytical_temps = left_temp + (right_temp - left_temp) * torch.arange(
        N, dtype=torch.float64, device=device
    ) / (N - 1)

    # Heat fluxes through contacts
    temp_diffs = torch.diff(temperatures)
    heat_fluxes = G * temp_diffs

    # Energy balance: sum of heat fluxes should be zero at steady state
    # (with convection, net flux = convective loss)
    if h > 0:
        A_surface = 4.0 * math.pi * radius ** 2
        convective_loss = h * A_surface * (temperatures - temp_ambient).sum()
        energy_residual = heat_fluxes.sum() + convective_loss
    else:
        energy_residual = heat_fluxes.sum()

    # Errors
    temp_errors = torch.abs(temperatures - analytical_temps)
    max_temp_error = float(temp_errors.max())
    max_temp_error_pct = float((temp_errors / torch.abs(analytical_temps).clamp_min(1e-10)).max() * 100)

    return SteadyState1DResult(
        temperatures=temperatures,
        analytical_temperatures=analytical_temps,
        heat_fluxes=heat_fluxes,
        num_particles=N,
        left_temp=left_temp,
        right_temp=right_temp,
        max_temp_error=max_temp_error,
        max_temp_error_pct=max_temp_error_pct,
        energy_balance_residual=float(energy_residual),
    )


# --------------------------------------------------------------------------
# 2D Particle Layer Steady-State Solver
# --------------------------------------------------------------------------

@dataclass
class SteadyState2DResult:
    """Result of 2D particle layer steady-state temperature computation.

    Attributes:
        temperatures: Temperature at each particle [K], shape (N, N)
        analytical_temperatures: Analytical temperature field [K], shape (N, N)
        max_temp_error: Maximum temperature error vs analytical [K]
        max_temp_error_pct: Maximum temperature error vs analytical [%]
        energy_balance_residual: Energy balance residual [W]
        num_particles_x: Number of particles in x
        num_particles_y: Number of particles in y
    """
    temperatures: torch.Tensor
    analytical_temperatures: torch.Tensor
    max_temp_error: float
    max_temp_error_pct: float
    energy_balance_residual: float
    num_particles_x: int
    num_particles_y: int


def solve_steady_state_2d(
    nx: int,
    ny: int,
    radius: float,
    k_c: float,
    top_temp: float,
    bottom_temp: float,
    left_temp: float | None = None,
    right_temp: float | None = None,
    h: float = 0.0,
    temp_ambient: float = 0.0,
    device: str = "cpu",
) -> SteadyState2DResult:
    """Solve steady-state temperature distribution in a 2D particle layer.

    For a layer with fixed temperatures on all four sides, the analytical
    solution is a bilinear interpolation:
    T(x, y) = T_bottom + (T_top - T_bottom) * y / H
              + (T_right - T_left) * x / W * (1 - y / H)

    If left_temp == right_temp, the solution reduces to linear in y only.

    Args:
        nx: Number of particles in x direction
        ny: Number of particles in y direction
        radius: Particle radius [m]
        k_c: Thermal conductivity [W/(m·K)]
        top_temp: Temperature at top edge [K]
        bottom_temp: Temperature at bottom edge [K]
        left_temp: Temperature at left edge [K] (default = bottom_temp)
        right_temp: Temperature at right edge [K] (default = top_temp)
        h: Convection coefficient [W/(m²·K)]
        temp_ambient: Ambient temperature [K]
        device: PyTorch device

    Returns:
        SteadyState2DResult with temperatures and diagnostics
    """
    if left_temp is None:
        left_temp = bottom_temp
    if right_temp is None:
        right_temp = top_temp

    device = torch.device(device)
    N = nx * ny

    # Particle positions (2D grid)
    yy, xx = torch.meshgrid(
        torch.arange(ny, dtype=torch.float64, device=device),
        torch.arange(nx, dtype=torch.float64, device=device),
        indexing="ij"
    )
    positions_x = xx.flatten() * 2 * radius
    positions_y = yy.flatten() * 2 * radius
    positions = torch.stack([positions_x, positions_y], dim=1)

    # Compute distances and overlaps for all pairs
    # Only consider nearest neighbors (up to 8 neighbors in 2D)
    pairs_i_list = []
    pairs_j_list = []
    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:
            if di == 0 and dj == 0:
                continue
            ni, nj = [], []
            for j in range(ny):
                for i in range(nx):
                    ii = j * nx + i
                    nj_idx = (j + dj) * nx + (i + di)
                    if 0 <= j + dj < ny and 0 <= i + di < nx:
                        ni.append(ii)
                        nj.append(nj_idx)
            if ni:
                pairs_i_list.append(torch.tensor(ni, dtype=torch.long, device=device))
                pairs_j_list.append(torch.tensor(nj, dtype=torch.long, device=device))
    
    if pairs_i_list:
        pairs_i = torch.cat(pairs_i_list)
        pairs_j = torch.cat(pairs_j_list)
    else:
        pairs_i = torch.empty(0, dtype=torch.long, device=device)
        pairs_j = torch.empty(0, dtype=torch.long, device=device)

    delta = positions[pairs_j] - positions[pairs_i]
    distances = torch.linalg.vector_norm(delta, dim=1)
    overlap = 0.01 * radius
    contact_areas = _contact_area_sphere_sphere_tensor(radius,
                                                       torch.full_like(distances, overlap))
    G = k_c * contact_areas / distances.clamp_min(torch.finfo(distances.dtype).eps)

    # Build linear system
    A_mat = torch.zeros((N, N), dtype=torch.float64, device=device)
    b_vec = torch.zeros(N, dtype=torch.float64, device=device)

    # Boundary conditions
    # Set bottom edge
    for i in range(nx):
        idx = 0 * nx + i
        A_mat[idx, idx] = 1.0
        b_vec[idx] = bottom_temp

    # Set top edge
    for i in range(nx):
        idx = (ny - 1) * nx + i
        A_mat[idx, idx] = 1.0
        b_vec[idx] = top_temp

    # Set left edge (skip corners)
    for j in range(1, ny - 1):
        idx = j * nx + 0
        A_mat[idx, idx] = 1.0
        b_vec[idx] = left_temp

    # Set right edge (skip corners)
    for j in range(1, ny - 1):
        idx = j * nx + (nx - 1)
        A_mat[idx, idx] = 1.0
        b_vec[idx] = right_temp

    # Interior nodes
    interior_mask = torch.zeros(N, dtype=torch.bool, device=device)
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            idx = j * nx + i
            interior_mask[idx] = True

    # Add conductance terms for interior nodes
    # Build adjacency matrix for efficient neighbor lookup
    adj = torch.zeros((N, N), dtype=torch.float64, device=device)
    for k in range(len(pairs_i)):
        i, j = int(pairs_i[k].item()), int(pairs_j[k].item())
        adj[i, j] = G[k]
        adj[j, i] = G[k]

    for idx in range(N):
        if not interior_mask[idx]:
            continue
        # Find neighbors
        neighbor_indices = torch.where(adj[idx, :] > 0)[0]

        G_sum = adj[idx, neighbor_indices].sum()

        A_mat[idx, idx] = G_sum
        b_vec[idx] = 0.0

        # Add convection if enabled
        if h > 0:
            A_surface = 4.0 * math.pi * radius ** 2
            G_conv = h * A_surface
            A_mat[idx, idx] += G_conv
            b_vec[idx] += G_conv * temp_ambient

        # Add neighbor contributions
        for nidx in neighbor_indices:
            A_mat[idx, nidx] = -adj[idx, nidx]

    # Solve linear system
    temperatures = torch.linalg.solve(A_mat, b_vec)

    # Compute heat fluxes
    temp_diffs = temperatures[pairs_j] - temperatures[pairs_i]
    heat_fluxes = G * temp_diffs

    # Compute energy balance residual
    # For interior nodes, sum of heat fluxes should be zero
    # For boundary nodes, heat fluxes should balance with boundary conditions
    energy_residual = 0.0
    for idx in range(N):
        if interior_mask[idx]:
            # Sum of heat fluxes into this node
            flux_in = 0.0
            for nidx in neighbor_indices:
                flux_in += adj[idx, nidx] * (temperatures[nidx] - temperatures[idx])
            energy_residual += flux_in
        else:
            # Boundary nodes: residual is the heat flux through the boundary
            pass

    # Compute total conduction heat
    total_conduction_heat = float(heat_fluxes.sum())

    # Compute analytical temperatures
    yy, xx = torch.meshgrid(
        torch.arange(ny, dtype=torch.float64, device=device),
        torch.arange(nx, dtype=torch.float64, device=device),
        indexing="ij"
    )
    analytical_temps = bottom_temp + (top_temp - bottom_temp) * yy / (ny - 1)
    if left_temp != right_temp:
        analytical_temps += (right_temp - left_temp) * xx / (nx - 1) * (1 - yy / (ny - 1))
    
    # Compute temperature errors
    temp_errors = torch.abs(temperatures - analytical_temps.flatten())
    max_temp_error = float(temp_errors.max())
    max_temp_error_pct = float((temp_errors / torch.abs(analytical_temps.flatten()).clamp_min(1e-10)).max() * 100)

    return SteadyState2DResult(
        temperatures=temperatures,
        analytical_temperatures=analytical_temps,
        max_temp_error=max_temp_error,
        max_temp_error_pct=max_temp_error_pct,
        energy_balance_residual=energy_residual,
        num_particles_x=nx,
        num_particles_y=ny,
    )


def compute_thermal_expansion_correction(
    alpha: float,
    radius: float,
    k_n: float,
    temps_i: torch.Tensor,
    temps_j: torch.Tensor,
    original_overlaps: torch.Tensor,
    reference_temperature: float = 273.15,
) -> ThermalExpansionResult:
    """Compute contact force corrections due to thermal expansion.

    Args:
        alpha: Thermal expansion coefficient [1/K]
        radius: Particle radius [m]
        k_n: Normal contact stiffness [N/m]
        temps_i: Temperature of particle i [K]
        temps_j: Temperature of particle j [K]
        original_overlaps: Original contact overlaps [m]
        reference_temperature: Reference temperature [K]

    Returns:
        ThermalExpansionResult with force corrections
    """
    # Temperature changes from reference
    delta_T_i = temps_i - reference_temperature
    delta_T_j = temps_j - reference_temperature

    # Corrected overlaps
    corrected_overlaps = thermal_expansion_overlap_correction_tensor(
        alpha, radius, temps_i, temps_j, original_overlaps
    )

    # Contact forces (linear spring)
    original_forces = k_n * original_overlaps.clamp_min(0)
    corrected_forces = k_n * corrected_overlaps.clamp_min(0)

    # Force corrections
    force_corrections = corrected_forces - original_forces

    # Diagnostics
    max_force_correction = float(torch.abs(force_corrections).max())
    max_force_correction_pct = float(
        (torch.abs(force_corrections) / torch.abs(original_forces).clamp_min(1e-10)).max() * 100
    )

    return ThermalExpansionResult(
        original_overlaps=original_overlaps,
        corrected_overlaps=corrected_overlaps,
        original_forces=original_forces,
        corrected_forces=corrected_forces,
        force_corrections=force_corrections,
        max_force_correction=max_force_correction,
        max_force_correction_pct=max_force_correction_pct,
    )


# --------------------------------------------------------------------------
# Energy Balance Verification
# --------------------------------------------------------------------------

@dataclass
class ThermalExpansionResult:
    """Result of thermal expansion coupling verification.

    Attributes:
        original_overlaps: Original contact overlaps [m]
        corrected_overlaps: Corrected overlaps after thermal expansion [m]
        original_forces: Original contact forces [N]
        corrected_forces: Corrected contact forces [N]
        force_corrections: Force corrections due to thermal expansion [N]
        max_force_correction: Maximum force correction [N]
        max_force_correction_pct: Maximum force correction [%]
    """
    original_overlaps: torch.Tensor
    corrected_overlaps: torch.Tensor
    original_forces: torch.Tensor
    corrected_forces: torch.Tensor
    force_corrections: torch.Tensor
    max_force_correction: float
    max_force_correction_pct: float


@dataclass
class EnergyBalanceResult:
    """Result of energy balance verification.

    Attributes:
        initial_thermal_energy: Initial thermal energy [J]
        final_thermal_energy: Final thermal energy [J]
        delta_thermal_energy: Change in thermal energy [J]
        total_conduction_heat: Total heat conducted into particles [J]
        total_convection_heat: Total heat from convection [J]
        mechanical_work: Mechanical work done [J]
        energy_balance_residual: Residual = delta_E - (Q_cond + W_mech) [J]
        relative_residual: Relative residual [%]
    """
    initial_thermal_energy: float
    final_thermal_energy: float
    delta_thermal_energy: float
    total_conduction_heat: float
    total_convection_heat: float
    mechanical_work: float
    energy_balance_residual: float
    relative_residual: float


def verify_energy_balance(
    mass: float,
    specific_heat: float,
    initial_temps: torch.Tensor,
    final_temps: torch.Tensor,
    heat_fluxes: torch.Tensor,
    dt: float,
    convection_fluxes: torch.Tensor | None = None,
    mechanical_work: float = 0.0,
) -> EnergyBalanceResult:
    """Verify energy balance for a thermal DEM simulation step.

    Energy balance: delta_E_thermal = Q_cond + Q_conv + W_mech

    Args:
        mass: Particle mass [kg]
        specific_heat: Specific heat capacity [J/(kg·K)]
        initial_temps: Initial temperatures [K]
        final_temps: Final temperatures [K]
        heat_fluxes: Heat fluxes into each particle [W]
        dt: Time step [s]
        convection_fluxes: Convection heat fluxes [W] (optional)
        mechanical_work: Mechanical work done on particles [J]

    Returns:
        EnergyBalanceResult with balance diagnostics
    """
    # Thermal energy change
    initial_E = thermal_energy_tensor(mass, specific_heat, initial_temps)
    final_E = thermal_energy_tensor(mass, specific_heat, final_temps)
    delta_E = float((final_E - initial_E).sum())

    # Heat inputs
    Q_cond = float((heat_fluxes * dt).sum())
    Q_conv = 0.0
    if convection_fluxes is not None:
        Q_conv = float((convection_fluxes * dt).sum())

    # Energy balance
    residual = delta_E - (Q_cond + Q_conv + mechanical_work)
    reference_energy = abs(delta_E) + abs(Q_cond) + abs(Q_conv) + abs(mechanical_work) + 1e-15
    relative_residual = abs(residual) / reference_energy * 100

    return EnergyBalanceResult(
        initial_thermal_energy=float(initial_E.sum()),
        final_thermal_energy=float(final_E.sum()),
        delta_thermal_energy=delta_E,
        total_conduction_heat=Q_cond,
        total_convection_heat=Q_conv,
        mechanical_work=mechanical_work,
        energy_balance_residual=residual,
        relative_residual=relative_residual,
    )


# --------------------------------------------------------------------------
# Ice Particle Thermal Stress
# --------------------------------------------------------------------------

@dataclass
class IceThermalStressResult:
    """Result of ice particle thermal stress analysis.

    Attributes:
        max_thermal_stress: Maximum thermal stress [Pa]
        tensile_strength: Ice tensile strength [Pa]
        fracture_predicted: Whether fracture is predicted
        stress_distribution: Thermal stress at each particle [Pa]
        temperature_gradient: Temperature gradient [K/m]
    """
    max_thermal_stress: float
    tensile_strength: float
    fracture_predicted: bool
    stress_distribution: torch.Tensor
    temperature_gradient: float


def compute_ice_thermal_stress(
    radius: float,
    alpha: float,
    young_modulus: float,
    poisson_ratio: float,
    temp_gradient: float,
    tensile_strength: float = 1.0e6,  # Pa, typical ice tensile strength
) -> IceThermalStressResult:
    """Compute thermal stress in an ice particle under temperature gradient.

    For a spherical particle with temperature gradient, the thermal stress is:
    sigma_thermal = E * alpha * delta_T / (1 - nu)

    where delta_T is the temperature difference across the particle.

    Args:
        radius: Particle radius [m]
        alpha: Thermal expansion coefficient [1/K]
        young_modulus: Young's modulus [Pa]
        poisson_ratio: Poisson's ratio
        temp_gradient: Temperature gradient [K/m]
        tensile_strength: Ice tensile strength [Pa]

    Returns:
        IceThermalStressResult with stress diagnostics
    """
    # Temperature difference across particle diameter
    delta_T = temp_gradient * 2 * radius

    # Thermal stress (simplified, assuming uniform gradient)
    # sigma = E * alpha * delta_T / (1 - nu)
    thermal_stress = young_modulus * alpha * delta_T / (1 - poisson_ratio)

    # Stress distribution (uniform for simplicity)
    stress_dist = torch.full((1,), thermal_stress, dtype=torch.float64)

    return IceThermalStressResult(
        max_thermal_stress=float(thermal_stress),
        tensile_strength=tensile_strength,
        fracture_predicted=thermal_stress > tensile_strength,
        stress_distribution=stress_dist,
        temperature_gradient=temp_gradient,
    )
