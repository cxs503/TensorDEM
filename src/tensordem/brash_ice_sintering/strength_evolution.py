"""Macroscopic strength evolution of sintering brash ice.

Physics
-------
The macroscopic (bulk) strength of brash ice is determined by the
micro-mechanical properties of the inter-particle bonds and the
microstructure (porosity, particle size distribution).

We use the Gibson-Ashby cellular-solid scaling for the unconfined
compressive strength (UCS) of a porous material:

    sigma_UCS = sigma_b * C_ga * (1 - phi)^n_ga

where:
- ``sigma_b`` is the bond strength (from sintering + refreezing)
- ``phi`` is the porosity
- ``C_ga`` is a geometric constant (~1.0 for open-cell foams)
- ``n_ga`` is the scaling exponent (typically 1.5-2.0)

The bond strength ``sigma_b(t)`` evolves with time through:
1. Sintering: neck growth increases the contact area
2. Refreezing: frozen water adds additional bond strength

The combined bond strength is:

    sigma_b(t) = sigma_sinter(t) + sigma_refreeze(t)

where:
- ``sigma_sinter(t) = sigma_s0 * (a(t)/r)^2`` (sintered neck area fraction)
- ``sigma_refreeze(t)`` from the refreezing model

Evidence grading
----------------
* Gibson-Ashby scaling: REAL (cellular solid mechanics, verified for
  ice rubble in Weeks & Ackley 1982).
* Bond strength combination: PARAMETRIC_MODEL (linear superposition of
  sintering and refreezing contributions).
* UCS vs porosity exponent: PARAMETRIC_MODEL (n_ga = 1.5 for open-cell,
  2.0 for closed-cell; ice rubble is closer to open-cell).

All quantities SI (m, kg, s, K, Pa).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Sequence

import numpy as np

from .frenkel_sintering import (
    FrenkelSinteringParams,
    frenkel_neck_ratio,
    frenkel_neck_ratio_array,
)
from .refreezing import (
    RefreezingParams,
    refreeze_bond_strength,
    refreeze_effective_porosity,
)

__all__ = [
    "GIBSON_ASHBY_CONSTANT",
    "GIBSON_ASHBY_EXPONENT",
    "SINTERING_BOND_SIGMA_0",
    "StrengthEvolutionParams",
    "sintering_bond_strength",
    "combined_bond_strength",
    "ucs_macroscopic_strength",
    "ucs_macroscopic_strength_array",
    "strength_growth_rate",
    "strength_half_life",
]

# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------

#: Gibson-Ashby geometric constant for open-cell foams.
GIBSON_ASHBY_CONSTANT = 1.0

#: Gibson-Ashby scaling exponent for open-cell foams.
GIBSON_ASHBY_EXPONENT = 1.5

#: Sintering bond strength prefactor, Pa.
#: sigma_s0 = gamma / r * (some geometric factor)
#: Calibrated to match Timco & Weeks (1982) UCS data for brash ice.
SINTERING_BOND_SIGMA_0 = 5.0e4


@dataclass(frozen=True)
class StrengthEvolutionParams:
    """Parameters for the macroscopic strength evolution model.

    Parameters
    ----------
    sintering
        Frenkel sintering parameters.
    refreezing
        Refreezing parameters.
    gibson_ashby_constant
        Gibson-Ashby geometric constant.
    gibson_ashby_exponent
        Gibson-Ashby scaling exponent.
    sintering_bond_sigma_0
        Sintering bond strength prefactor [Pa].
    """

    sintering: FrenkelSinteringParams
    refreezing: RefreezingParams
    gibson_ashby_constant: float = GIBSON_ASHBY_CONSTANT
    gibson_ashby_exponent: float = GIBSON_ASHBY_EXPONENT
    sintering_bond_sigma_0: float = SINTERING_BOND_SIGMA_0

    def __post_init__(self) -> None:
        if self.gibson_ashby_constant <= 0.0:
            raise ValueError("gibson_ashby_constant must be positive")
        if self.gibson_ashby_exponent <= 0.0:
            raise ValueError("gibson_ashby_exponent must be positive")
        if self.sintering_bond_sigma_0 <= 0.0:
            raise ValueError("sintering_bond_sigma_0 must be positive")


# ---------------------------------------------------------------------------
# Bond strength components
# ---------------------------------------------------------------------------

def sintering_bond_strength(
    t: float,
    params: StrengthEvolutionParams,
) -> float:
    """Sintering contribution to bond strength [Pa].

    ``sigma_s(t) = sigma_s0 * (a(t)/r)^2``

    The sintered neck area fraction is ``(a/r)^2``, and the bond strength
    scales with this fraction times the material strength.
    """
    if t <= 0.0:
        return 0.0

    neck_ratio = frenkel_neck_ratio(t, params.sintering)
    return params.sintering_bond_sigma_0 * neck_ratio ** 2


def combined_bond_strength(
    t: float,
    params: StrengthEvolutionParams,
) -> float:
    """Total bond strength at time ``t`` [Pa].

    ``sigma_b(t) = sigma_sinter(t) + sigma_refreeze(t)``

    Linear superposition of sintering and refreezing contributions.
    """
    return (sintering_bond_strength(t, params)
            + refreeze_bond_strength(params.refreezing, t))


# ---------------------------------------------------------------------------
# Macroscopic strength
# ---------------------------------------------------------------------------

def ucs_macroscopic_strength(
    t: float,
    params: StrengthEvolutionParams,
) -> float:
    """Macroscopic UCS of the brash layer at time ``t`` [Pa].

    ``sigma_UCS(t) = C_ga * sigma_b(t) * (1 - phi(t))^n_ga``

    where ``sigma_b(t)`` is the bond strength and ``phi(t)`` is the
    effective porosity at time ``t``.
    """
    if t <= 0.0:
        return 0.0

    sigma_b = combined_bond_strength(t, params)
    phi = refreeze_effective_porosity(params.refreezing, np.array([t]))[0]

    solid_fraction = 1.0 - phi
    return params.gibson_ashby_constant * sigma_b * solid_fraction ** params.gibson_ashby_exponent


def ucs_macroscopic_strength_array(
    t_array: np.ndarray,
    params: StrengthEvolutionParams,
) -> np.ndarray:
    """Vectorised macroscopic UCS for an array of times."""
    t = np.asarray(t_array, dtype=np.float64)

    # Sintering contribution
    neck_ratio = frenkel_neck_ratio_array(t, params.sintering)
    sigma_s = params.sintering_bond_sigma_0 * neck_ratio ** 2

    # Refreezing contribution
    ste = params.refreezing.stefan_number
    alpha = params.refreezing.thermal_diffusivity
    dT = params.refreezing.undercooling_K
    if dT <= 0.0:
        sigma_r = np.zeros_like(t)
    else:
        lam = stefan_lambda_scalar(ste)
        delta_f = 2.0 * lam * np.sqrt(alpha * np.maximum(t, 0.0))
        d = 2.0 * params.refreezing.particle_radius_m
        frozen_fraction = np.minimum(delta_f / d, 1.0)
        sigma_material = (params.refreezing.freeze_bond_sigma_0
                          * (dT / params.refreezing.freeze_bond_t_ref)
                          ** params.refreezing.freeze_bond_exponent)
        sigma_r = sigma_material * frozen_fraction

    sigma_b = sigma_s + sigma_r

    # Porosity
    phi = refreeze_effective_porosity(params.refreezing, t)
    solid_fraction = 1.0 - phi

    return params.gibson_ashby_constant * sigma_b * solid_fraction ** params.gibson_ashby_exponent


def stefan_lambda_scalar(ste: float) -> float:
    """Scalar version of stefan_lambda for use in vectorised code."""
    from .refreezing import stefan_lambda as _stefan_lambda
    return _stefan_lambda(ste)


# ---------------------------------------------------------------------------
# Growth rate and half-life
# ---------------------------------------------------------------------------

def strength_growth_rate(
    t: float,
    params: StrengthEvolutionParams,
    dt: float = 1.0,
) -> float:
    """Numerical growth rate ``d(sigma)/dt`` at time ``t`` [Pa/s]."""
    if t <= 0.0:
        return float("inf")  # infinite initial rate
    sigma_t = ucs_macroscopic_strength(t, params)
    sigma_tp = ucs_macroscopic_strength(t + dt, params)
    return (sigma_tp - sigma_t) / dt


def strength_half_life(
    params: StrengthEvolutionParams,
    target_fraction: float = 0.5,
) -> float:
    """Time to reach ``target_fraction`` of the asymptotic strength.

    Solves ``sigma(t) = target_fraction * sigma_inf`` for ``t``.

    The asymptotic strength is ``sigma_inf = sigma_b,inf * (1 - phi_min)^n_ga``.
    """
    from .refreezing import refreeze_time_to_full_freeze

    # Asymptotic bond strength (at infinite time)
    sigma_b_inf = (params.sintering_bond_sigma_0
                   + refreeze_bond_strength(params.refreezing, 1e10))
    phi_min = refreeze_effective_porosity(params.refreezing, np.array([1e10]))[0]
    sigma_inf = params.gibson_ashby_constant * sigma_b_inf * phi_min ** params.gibson_ashby_exponent

    if sigma_inf <= 0:
        return float("inf")

    target_sigma = target_fraction * sigma_inf

    # Binary search for t
    lo, hi = 0.0, 1e8  # 1 year upper bound
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        sigma_mid = ucs_macroscopic_strength(mid, params)
        if sigma_mid < target_sigma:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)
