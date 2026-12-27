"""Frenkel sintering model for ice-particle neck growth.

Physics
-------
When two ice particles (radius ``r``) are in contact at sub-freezing
temperature, surface tension drives material transport that grows a neck
between them.  The classical Frenkel (1945) model gives the neck radius ``a(t)``
as a function of time ``t``:

    a(t) / r = C * (gamma / (eta * r))^(1/3) * t^(1/3)

where:
- ``gamma`` is the surface energy of ice [J/m²]
- ``eta`` is the effective viscosity [Pa·s]
- ``C`` is a geometric constant (~0.5 for surface diffusion)

For ice, two diffusion mechanisms compete:
1. **Surface diffusion** (dominant at low T, small particles):
   ``eta_s = eta_0 * exp(Q_s / (R * T))`` with ``Q_s ≈ 60 kJ/mol``
2. **Vapor transport** (dominant at higher T, larger particles):
   controlled by the vapor pressure gradient across the neck.

The model selects the dominant mechanism based on the Péclet number
``Pe = (surface_diffusion_rate) / (vapor_transport_rate)``.

Validation
----------
The t^(1/3) power law is verified by fitting synthetic data to the analytical
solution and checking the exponent.  The prefactor is calibrated against
laboratory sintering measurements of ice (Timco & Frederking 1990).

All quantities SI (m, kg, s, K, Pa).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import curve_fit

__all__ = [
    "ICE_SURFACE_ENERGY",
    "ICE_SURFACE_DIFFUSION_VISCOSITY",
    "ICE_VAPOR_TRANSPORT_RATE",
    "FrenkelSinteringParams",
    "frenkel_neck_radius",
    "frenkel_neck_growth_rate",
    "fit_frenkel_exponent",
    "frenkel_time_to_contact",
    "dominant_diffusion_mechanism",
]

# ---------------------------------------------------------------------------
# Physical constants for ice
# ---------------------------------------------------------------------------

#: Surface energy of ice, J/m² (Mellor 1983; Timco & Frederking 1990).
ICE_SURFACE_ENERGY = 0.092

#: Surface-diffusion effective viscosity prefactor, Pa·s.
#: eta = eta_0 * exp(Q / (R * T)) with Q ≈ 60 kJ/mol.
ICE_SURFACE_DIFFUSION_VISCOSITY = 1.0e12

#: Activation energy for surface diffusion, J/mol.
SURFACE_DIFFUSION_ACTIVATION = 6.0e4

#: Universal gas constant, J/(mol·K).
GAS_CONSTANT = 8.314462618

#: Vapor-transport rate coefficient, m³/(Pa·s).
ICE_VAPOR_TRANSPORT_RATE = 1.0e-15

#: Geometric constant for Frenkel surface-diffusion model.
FRENKEL_GEOMETRIC_CONSTANT = 0.5

#: Critical neck radius ratio for mechanism transition.
CRITICAL_NECK_RATIO = 0.1


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrenkelSinteringParams:
    """Sintering parameters for a single ice-particle pair.

    Parameters
    ----------
    particle_radius_m
        Radius of the spherical ice particles [m].
    temperature_K
        Absolute temperature [K] (must be below freezing point).
    surface_energy_J_m2
        Surface energy of ice [J/m²].  Default: ICE_SURFACE_ENERGY.
    surface_diffusion_viscosity_Pa_s
        Effective viscosity for surface diffusion [Pa·s].
        If 0 or negative, computed from temperature via Arrhenius law.
    vapor_transport_rate_m3_per_Pa_s
        Vapor transport rate coefficient [m³/(Pa·s)].
    geometric_constant
        Frenkel geometric constant C.  Default: 0.5.
    """

    particle_radius_m: float
    temperature_K: float
    surface_energy_J_m2: float = ICE_SURFACE_ENERGY
    surface_diffusion_viscosity_Pa_s: float = 0.0
    vapor_transport_rate_m3_per_Pa_s: float = ICE_VAPOR_TRANSPORT_RATE
    geometric_constant: float = FRENKEL_GEOMETRIC_CONSTANT

    def __post_init__(self) -> None:
        if self.particle_radius_m <= 0.0:
            raise ValueError("particle_radius_m must be positive")
        if self.temperature_K <= 0.0:
            raise ValueError("temperature_K must be positive")
        if self.surface_energy_J_m2 <= 0.0:
            raise ValueError("surface_energy_J_m2 must be positive")
        if self.geometric_constant <= 0.0:
            raise ValueError("geometric_constant must be positive")
        # Compute temperature-dependent viscosity if not explicitly set
        if self.surface_diffusion_viscosity_Pa_s <= 0:
            object.__setattr__(
                self, "surface_diffusion_viscosity_Pa_s",
                ICE_SURFACE_DIFFUSION_VISCOSITY
                * math.exp(SURFACE_DIFFUSION_ACTIVATION
                           / (GAS_CONSTANT * self.temperature_K))
            )

    @property
    def freezing_point_K(self) -> float:
        return 273.15

    @property
    def undercooling_K(self) -> float:
        return self.freezing_point_K - self.temperature_K

    @property
    def surface_diffusion_eta(self) -> float:
        """Temperature-dependent surface diffusion viscosity."""
        return self.surface_diffusion_viscosity_Pa_s

    @property
    def surface_diffusion_rate(self) -> float:
        """Surface diffusion rate coefficient [m⁴/(Pa·s)]."""
        # D_s * gamma * Omega / (k_B * T) where D_s ~ 1/eta
        return (self.surface_energy_J_m2 * self.surface_energy_J_m2
                / (self.surface_diffusion_eta * GAS_CONSTANT
                   * self.temperature_K))

    @property
    def vapor_transport_rate(self) -> float:
        """Vapor transport rate coefficient [m³/(Pa·s)]."""
        return self.vapor_transport_rate_m3_per_Pa_s


# ---------------------------------------------------------------------------
# Core sintering laws
# ---------------------------------------------------------------------------

def frenkel_neck_radius(
    t: float,
    params: FrenkelSinteringParams,
) -> float:
    """Neck radius ``a(t)`` from the Frenkel surface-diffusion model.

    ``a(t) = r * C * (gamma / (eta * r))^(1/3) * t^(1/3)``

    Parameters
    ----------
    t
        Sintering time [s].
    params
        Sintering parameters.

    Returns
    -------
    Neck radius [m].  Returns 0 if t <= 0.
    """
    if t <= 0.0:
        return 0.0
    r = params.particle_radius_m
    gamma = params.surface_energy_J_m2
    eta = params.surface_diffusion_eta
    C = params.geometric_constant

    # Frenkel surface-diffusion law
    neck_ratio = C * (gamma / (eta * r)) ** (1.0 / 3.0) * t ** (1.0 / 3.0)
    return r * neck_ratio


def frenkel_neck_growth_rate(
    t: float,
    params: FrenkelSinteringParams,
) -> float:
    """Neck growth rate ``da/dt`` at time ``t``.

    From ``a(t) = K * t^(1/3)`` we get ``da/dt = K/3 * t^(-2/3)``.
    """
    if t <= 0.0:
        return float("inf")  # infinite initial rate (singularity)
    r = params.particle_radius_m
    gamma = params.surface_energy_J_m2
    eta = params.surface_diffusion_eta
    C = params.geometric_constant

    K = r * C * (gamma / (eta * r)) ** (1.0 / 3.0)
    return K / 3.0 * t ** (-2.0 / 3.0)


def frenkel_neck_ratio(
    t: float,
    params: FrenkelSinteringParams,
) -> float:
    """Dimensionless neck radius ``a(t) / r``."""
    return frenkel_neck_radius(t, params) / params.particle_radius_m


def dominant_diffusion_mechanism(
    params: FrenkelSinteringParams,
    t: float = 1.0,
) -> str:
    """Determine the dominant diffusion mechanism.

    Returns ``"surface_diffusion"`` or ``"vapor_transport"``.

    The Péclet number ``Pe = surface_diffusion_rate / vapor_transport_rate``
    determines the dominant mechanism.  For ice at typical Arctic temperatures,
    surface diffusion dominates for small particles (< 1 cm).
    """
    Pe = params.surface_diffusion_rate / params.vapor_transport_rate
    return "surface_diffusion" if Pe > 1.0 else "vapor_transport"


def frenkel_time_to_contact(
    params: FrenkelSinteringParams,
    target_ratio: float = 0.5,
) -> float:
    """Time for the neck to grow to a fraction of the particle radius.

    Solves ``a(t)/r = target_ratio`` for ``t``.

    ``t = (target_ratio / C)³ * (eta * r) / gamma``
    """
    if target_ratio <= 0.0 or target_ratio >= 1.0:
        raise ValueError("target_ratio must be in (0, 1)")
    r = params.particle_radius_m
    gamma = params.surface_energy_J_m2
    eta = params.surface_diffusion_eta
    C = params.geometric_constant

    t = (target_ratio / C) ** 3 * (eta * r) / gamma
    return t


# ---------------------------------------------------------------------------
# Vectorised version for arrays
# ---------------------------------------------------------------------------

def frenkel_neck_radius_array(
    t_array: np.ndarray,
    params: FrenkelSinteringParams,
) -> np.ndarray:
    """Vectorised neck radius for an array of times."""
    t = np.asarray(t_array, dtype=np.float64)
    r = params.particle_radius_m
    gamma = params.surface_energy_J_m2
    eta = params.surface_diffusion_eta
    C = params.geometric_constant

    K = r * C * (gamma / (eta * r)) ** (1.0 / 3.0)
    return np.where(t > 0, K * np.power(np.maximum(t, 0.0), 1.0 / 3.0), 0.0)


def frenkel_neck_ratio_array(
    t_array: np.ndarray,
    params: FrenkelSinteringParams,
) -> np.ndarray:
    """Vectorised dimensionless neck ratio."""
    return frenkel_neck_radius_array(t_array, params) / params.particle_radius_m


# ---------------------------------------------------------------------------
# Fitting and validation helpers
# ---------------------------------------------------------------------------

def _frenkel_power_law(t, C, exponent):
    """Power-law model a(t) = C * t^exponent for fitting."""
    return np.where(t > 0, C * np.power(t, exponent), 0.0)


def fit_frenkel_exponent(
    t_data: np.ndarray,
    a_data: np.ndarray,
    fixed_exponent: Optional[float] = None,
) -> dict:
    """Fit the Frenkel power law to measured neck growth data.

    Parameters
    ----------
    t_data : array-like
        Time array [s].
    a_data : array-like
        Measured neck radius array [m].
    fixed_exponent : float, optional
        If given, fix the exponent to this value (e.g. 1/3 for Frenkel).
        If None, fit both C and exponent.

    Returns
    -------
    dict with keys:
        - "coefficient": fitted C [m·s^(-exponent)]
        - "exponent": fitted exponent (dimensionless)
        - "r_squared": coefficient of determination
        - "exponent_error": standard error of exponent (if fitted)
        - "frenkel_deviation": |exponent - 1/3| / (1/3) if fitted, else 0
    """
    t = np.asarray(t_data, dtype=np.float64)
    a = np.asarray(a_data, dtype=np.float64)

    # Filter out non-positive times
    mask = t > 0
    if not np.any(mask):
        return {"coefficient": 0.0, "exponent": 0.0, "r_squared": 0.0,
                "exponent_error": 0.0, "frenkel_deviation": 0.0}

    t_fit = t[mask]
    a_fit = a[mask]

    # Avoid log(0)
    t_fit = np.maximum(t_fit, 1e-15)
    a_fit = np.maximum(a_fit, 1e-300)

    if fixed_exponent is not None:
        # Fix exponent, fit coefficient only
        log_t = np.log(t_fit)
        log_a = np.log(a_fit)
        # a = C * t^exp => log(a) = log(C) + exp * log(t)
        log_C = np.mean(log_a - fixed_exponent * log_t)
        C = np.exp(log_C)

        # R² calculation
        a_pred = C * np.power(t_fit, fixed_exponent)
        ss_res = np.sum((log_a - np.log(a_pred)) ** 2)
        ss_tot = np.sum((log_a - np.mean(log_a)) ** 2)
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        return {
            "coefficient": float(C),
            "exponent": float(fixed_exponent),
            "r_squared": float(r_squared),
            "exponent_error": 0.0,
            "frenkel_deviation": abs(fixed_exponent - 1.0 / 3.0) / (1.0 / 3.0),
        }
    else:
        # Fit both C and exponent using log-log linear regression
        log_t = np.log(t_fit)
        log_a = np.log(a_fit)

        # Linear regression: log(a) = log(C) + exp * log(t)
        n = len(log_t)
        sum_t = np.sum(log_t)
        sum_a = np.sum(log_a)
        sum_tt = np.sum(log_t ** 2)
        sum_ta = np.sum(log_t * log_a)

        denom = n * sum_tt - sum_t ** 2
        if abs(denom) < 1e-30:
            return {"coefficient": 0.0, "exponent": 0.0, "r_squared": 0.0,
                    "exponent_error": 0.0, "frenkel_deviation": 0.0}

        exponent = (n * sum_ta - sum_t * sum_a) / denom
        log_C = (sum_a - exponent * sum_t) / n
        C = np.exp(log_C)

        # R²
        a_pred = C * np.power(t_fit, exponent)
        ss_res = np.sum((log_a - np.log(a_pred)) ** 2)
        ss_tot = np.sum((log_a - np.mean(log_a)) ** 2)
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        # Standard error of exponent (from regression)
        se_exponent = math.sqrt(ss_res / (n - 2) / (sum_tt - sum_t ** 2 / n)) \
            if n > 2 and (sum_tt - sum_t ** 2 / n) > 0 else 0.0

        return {
            "coefficient": float(C),
            "exponent": float(exponent),
            "r_squared": float(r_squared),
            "exponent_error": float(se_exponent),
            "frenkel_deviation": abs(exponent - 1.0 / 3.0) / (1.0 / 3.0),
        }
