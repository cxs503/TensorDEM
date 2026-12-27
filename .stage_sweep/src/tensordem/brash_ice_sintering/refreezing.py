"""Refreezing model for brash-ice pore-water freeze-bond growth.

Physics
-------
When brash ice forms, the pore spaces between ice floes are filled with
seawater (or brine).  If the temperature drops below the freezing point,
the pore water freezes, creating liquid-bridge bonds between particles.
This refreezing process strengthens the rubble over time.

The model combines:
1. **Stefan freezing front**: The frozen layer thickness grows as
   ``delta_f(t) = 2 * lambda * sqrt(alpha * t)`` where ``lambda`` is the
   Stefan number root and ``alpha`` is the thermal diffusivity of ice.
2. **Bond strength**: The freeze-bond shear strength scales with the
   frozen cross-section area and the material strength at the given
   undercooling.
3. **Porosity evolution**: As water freezes and particles sinter, the
   effective porosity decreases.

The refreezing model is coupled to the sintering model: the sintered neck
provides the solid framework, while the refrozen water adds additional
bond strength.

Evidence grading
----------------
* Stefan freezing solution: REAL (exact Neumann solution, verified in
  tensordem.freeze_bond.thermal_profile).
* Bond strength vs undercooling: PARAMETRIC_MODEL (based on the
  Ettema-Schaefer freeze-bond law, tensile strength ~ sigma_0 * (dT/T_ref)^n).
* Porosity evolution: PARAMETRIC_MODEL (empirical relation based on
  Weeks & Ackley 1982 and Timco & Frederking 1990).

All quantities SI (m, kg, s, K, Pa).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

__all__ = [
    "ICE_THERMAL_PROPS",
    "SEAWATER_FREEZING_DEPRESSION",
    "DEFAULT_REFREEZING_PARAMS",
    "RefreezingParams",
    "stefan_lambda",
    "stefan_freezing_front",
    "stefan_temperature_profile",
    "refreeze_bond_strength",
    "refreeze_porosity_evolution",
    "refreeze_effective_porosity",
    "refreeze_time_to_full_freeze",
]

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IceThermalProperties:
    """Thermal properties of pure ice."""
    k_ice: float = 2.18          # W/(m·K)
    cp_ice: float = 2100.0       # J/(kg·K)
    rho_ice: float = 917.0       # kg/m³
    L_fusion: float = 334000.0   # J/kg
    T_melt: float = 273.15       # K

    @property
    def alpha(self) -> float:
        """Thermal diffusivity, m²/s."""
        return self.k_ice / (self.rho_ice * self.cp_ice)


#: Default ice thermal properties.
ICE_THERMAL_PROPS = IceThermalProperties()

#: Linear freezing-point depression of seawater, K per ppt.
SEAWATER_FREEZING_DEPRESSION = 0.054

#: Freeze-bond strength prefactor, Pa.
#: Calibrated to match Timco & Weeks (1982) UCS data for brash ice.
FREEZE_BOND_SIGMA_0 = 6.0e5

#: Reference undercooling for freeze-bond strength, K.
FREEZE_BOND_T_REF = 10.0

#: Exponent for freeze-bond strength vs undercooling.
FREEZE_BOND_EXPONENT = 1.0

#: Porosity reduction coefficient (empirical).
#: This controls how much porosity can decrease due to refreezing.
#: A value of 0.1 means porosity can decrease by up to 0.1 (e.g., from 0.35 to 0.25).
POROSITY_REDUCTION_COEFF = 0.1

#: Minimum achievable porosity for brash ice.
MINIMUM_POROSITY = 0.15


@dataclass(frozen=True)
class RefreezingParams:
    """Parameters for the refreezing model.

    Parameters
    ----------
    temperature_K
        Pore water temperature [K] (must be below freezing point).
    salinity_ppt
        Salinity of pore water [ppt].
    initial_porosity
        Initial porosity of the brash layer (before refreezing).
    particle_radius_m
        Mean particle radius [m].
    thermal_props
        Ice thermal properties.
    freeze_bond_sigma_0
        Freeze-bond strength prefactor [Pa].
    freeze_bond_t_ref
        Reference undercooling [K].
    freeze_bond_exponent
        Strength exponent.
    porosity_reduction_coeff
        Porosity reduction coefficient.
    """

    temperature_K: float
    salinity_ppt: float = 0.0
    initial_porosity: float = 0.3
    particle_radius_m: float = 0.25
    thermal_props: IceThermalProperties = field(default_factory=IceThermalProperties)
    freeze_bond_sigma_0: float = FREEZE_BOND_SIGMA_0
    freeze_bond_t_ref: float = FREEZE_BOND_T_REF
    freeze_bond_exponent: float = FREEZE_BOND_EXPONENT
    porosity_reduction_coeff: float = POROSITY_REDUCTION_COEFF

    def __post_init__(self) -> None:
        if self.temperature_K <= 0.0:
            raise ValueError("temperature_K must be positive")
        # Allow temperature >= freezing point; undercooling will be <= 0
        # and bond strength will be zero (no freezing above freezing point)
        if self.salinity_ppt < 0.0:
            raise ValueError("salinity_ppt must be non-negative")
        if not 0.0 <= self.initial_porosity < 1.0:
            raise ValueError("initial_porosity must be in [0, 1)")
        if self.particle_radius_m <= 0.0:
            raise ValueError("particle_radius_m must be positive")

    @property
    def freezing_point_K(self) -> float:
        """Freezing point of the pore water [K]."""
        return (ICE_THERMAL_PROPS.T_melt
                - SEAWATER_FREEZING_DEPRESSION * self.salinity_ppt)

    @property
    def undercooling_K(self) -> float:
        """Temperature drop below freezing [K]."""
        return self.freezing_point_K - self.temperature_K

    @property
    def stefan_number(self) -> float:
        """Stefan number: cp * dT / L."""
        return (self.thermal_props.cp_ice * self.undercooling_K
                / self.thermal_props.L_fusion)

    @property
    def thermal_diffusivity(self) -> float:
        """Thermal diffusivity of ice [m²/s]."""
        return self.thermal_props.alpha

    @property
    def density_deficit_kg_m3(self) -> float:
        """Buoyant density deficit ``(rho_w - rho_b)`` [kg/m³].
        
        Uses water density 1025 kg/m³ and ice density 917 kg/m³.
        """
        rho_w = 1025.0
        rho_ice = 917.0
        rho_b = (1.0 - self.initial_porosity) * rho_ice + self.initial_porosity * rho_w
        return rho_w - rho_b


# ---------------------------------------------------------------------------
# Stefan solution
# ---------------------------------------------------------------------------

def stefan_lambda(ste: float, tol: float = 1e-12) -> float:
    """Solve λ·exp(λ²)·erf(λ) = Ste/√π for the one-phase Stefan problem.

    Parameters
    ----------
    ste : float
        Stefan number.
    tol : float
        Convergence tolerance.

    Returns
    -------
    λ : float
        Stefan root.
    """
    if ste <= 0.0:
        return 0.0
    target = ste / math.sqrt(math.pi)

    def f(lam):
        return lam * math.exp(lam * lam) * math.erf(lam) - target

    lam_hi = math.sqrt(ste) + 2.0
    while f(lam_hi) < 0:
        lam_hi *= 2.0
    return brentq(f, 1e-14, lam_hi, xtol=tol, maxiter=100)


def stefan_freezing_front(t: float, ste: float, alpha: float) -> float:
    """Freezing front position ``x_f(t) = 2λ√(αt)`` [m].

    Parameters
    ----------
    t : float
        Time [s].
    ste : float
        Stefan number.
    alpha : float
        Thermal diffusivity [m²/s].

    Returns
    -------
    Freezing front position [m].
    """
    if t <= 0.0:
        return 0.0
    lam = stefan_lambda(ste)
    return 2.0 * lam * math.sqrt(alpha * t)


def stefan_temperature_profile(
    z: np.ndarray,
    t: float,
    T_env: float,
    T_melt: float,
    alpha: float,
    ste: float,
) -> np.ndarray:
    """Temperature profile in the frozen region.

    ``T(z,t) = T_env + (T_melt - T_env) * erf(z / (2√(αt))) / erf(λ)``
    for ``z <= x_f(t)``, and ``T = T_melt`` for ``z > x_f(t)``.
    """
    lam = stefan_lambda(ste)
    z = np.asarray(z, dtype=np.float64)
    if t <= 0.0 or lam <= 0.0:
        return np.full_like(z, T_melt)

    xf = 2.0 * lam * math.sqrt(alpha * t)
    eta = z / (2.0 * math.sqrt(alpha * t))
    T_frozen = T_env + (T_melt - T_env) * erf(eta) / erf(lam)
    return np.where(z <= xf, np.clip(T_frozen, T_env, T_melt), T_melt)


# ---------------------------------------------------------------------------
# Bond strength
# ---------------------------------------------------------------------------

def refreeze_bond_strength(
    params: RefreezingParams,
    t: float,
) -> float:
    """Freeze-bond shear strength at time ``t`` [Pa].

    The bond strength is proportional to the frozen cross-section area
    and the material strength at the given undercooling:

    ``sigma_b(t) = sigma_0 * (dT / T_ref)^n * (delta_f(t) / d)``

    where ``delta_f(t)`` is the frozen layer thickness and ``d = 2r`` is
    the particle diameter.
    """
    if t <= 0.0:
        return 0.0

    dT = params.undercooling_K
    if dT <= 0.0:
        return 0.0

    # Material strength at the given undercooling
    sigma_material = (params.freeze_bond_sigma_0
                      * (dT / params.freeze_bond_t_ref) ** params.freeze_bond_exponent)

    # Frozen layer thickness (Stefan solution)
    delta_f = stefan_freezing_front(
        t, params.stefan_number, params.thermal_diffusivity)

    # Bond strength scales with frozen cross-section fraction
    d = 2.0 * params.particle_radius_m
    frozen_fraction = min(delta_f / d, 1.0)

    return sigma_material * frozen_fraction


# ---------------------------------------------------------------------------
# Porosity evolution
# ---------------------------------------------------------------------------

def refreeze_porosity_evolution(
    params: RefreezingParams,
    t: float,
) -> float:
    """Effective porosity at time ``t``.

    The porosity decreases as water freezes and particles sinter:

    ``phi(t) = phi_0 - C_p * (1 - exp(-t / tau_refreeze))``

    where ``C_p`` is the porosity reduction coefficient and ``tau_refreeze``
    is the refreezing time scale (time for the freezing front to traverse
    one particle diameter).
    """
    if t <= 0.0:
        return params.initial_porosity

    # Refreezing time scale: time for freezing front to reach particle diameter
    d = 2.0 * params.particle_radius_m
    tau_refreeze = d ** 2 / (4.0 * params.thermal_diffusivity * stefan_lambda(
        params.stefan_number) ** 2) if params.stefan_number > 0 else 1e6

    # Porosity reduction (saturating exponential)
    delta_phi = params.porosity_reduction_coeff * (1.0 - math.exp(-t / tau_refreeze))
    phi = params.initial_porosity - delta_phi

    # Clamp to minimum
    return max(phi, MINIMUM_POROSITY)


def refreeze_effective_porosity(
    params: RefreezingParams,
    t_array: np.ndarray,
) -> np.ndarray:
    """Vectorised effective porosity for an array of times."""
    t = np.asarray(t_array, dtype=np.float64)
    d = 2.0 * params.particle_radius_m
    ste = params.stefan_number
    lam = stefan_lambda(ste) if ste > 0 else 0.0
    tau = d ** 2 / (4.0 * params.thermal_diffusivity * lam ** 2) if ste > 0 and lam > 0 else 1e6

    delta_phi = params.porosity_reduction_coeff * (1.0 - np.exp(-np.maximum(t, 0.0) / tau))
    phi = params.initial_porosity - delta_phi
    return np.maximum(phi, MINIMUM_POROSITY)


def refreeze_time_to_full_freeze(
    params: RefreezingParams,
    target_porosity: Optional[float] = None,
) -> float:
    """Time to reach a target porosity (or minimum porosity).

    Solves ``phi(t) = target_porosity`` for ``t``.

    ``t = -tau * ln(1 - (phi_0 - phi_target) / C_p)``

    The time scale tau is based on the Stefan freezing front reaching
    the particle diameter: ``tau = d^2 / (4 * alpha * lam^2)``.
    For typical Arctic conditions (dT=5K, d=0.5m), tau ~ 10^5 s (~1 day).
    """
    if target_porosity is None:
        target_porosity = MINIMUM_POROSITY

    if target_porosity >= params.initial_porosity:
        return 0.0

    d = 2.0 * params.particle_radius_m
    ste = params.stefan_number
    lam = stefan_lambda(ste) if ste > 0 else 0.0

    # Time scale for freezing front to traverse particle diameter
    # tau = d^2 / (4 * alpha * lam^2)
    if ste > 0 and lam > 0:
        tau = d ** 2 / (4.0 * params.thermal_diffusivity * lam ** 2)
    else:
        # Fallback: use a reasonable time scale based on thermal diffusion
        tau = d ** 2 / params.thermal_diffusivity

    delta_phi_target = params.initial_porosity - target_porosity
    if delta_phi_target <= 0:
        return 0.0

    fraction = delta_phi_target / params.porosity_reduction_coeff
    if fraction >= 1.0:
        return float("inf")  # Cannot reach this porosity

    return -tau * math.log(1.0 - fraction)
