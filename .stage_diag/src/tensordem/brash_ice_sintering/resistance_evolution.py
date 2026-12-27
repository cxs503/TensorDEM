"""Channel resistance evolution for sintering brash ice.

Physics
-------
When a vessel transits a brash-ice channel, the resistance depends on the
mechanical properties of the brash layer.  As the brash ice sinters and
refreezes over time, its strength increases, leading to higher resistance
for subsequent transits.

The resistance model combines:
1. **Crushing resistance**: Force to crush ice floes, scaling with the
   UCS of the brash layer.
2. **Shear resistance**: Frictional resistance from the mu(I) rheology,
   with cohesion from the freeze bonds.
3. **Keel drag**: Drag from the submerged portion of the brash layer.

The time evolution enters through:
- **Porosity**: decreases with refreezing, increasing confinement
- **Cohesion**: increases with sintering + refreezing
- **UCS**: increases with both processes

The compaction parameter ``alpha`` quantifies how much each transit
compacts the layer (reducing porosity).  After ``N`` transits:

    phi_N = phi_0 - alpha * N

The resistance after ``N`` transits is:

    R_N = R(phi_N, sigma_b(t_N))

where ``t_N`` is the sintering time since the last transit.

Evidence grading
----------------
* mu(I) rheology: REAL (from tensordem.brash_ice_rheology).
* Crushing resistance scaling: PARAMETRIC_MODEL (linear in UCS).
* Cohesion contribution to shear: PARAMETRIC_MODEL (linear addition).
* Compaction parameter alpha: PARAMETRIC_MODEL (empirical, range 0.05-0.2).

All quantities SI (m, kg, s, N, Pa).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import brentq

from .strength_evolution import (
    StrengthEvolutionParams,
    ucs_macroscopic_strength,
    ucs_macroscopic_strength_array,
    combined_bond_strength,
    refreeze_effective_porosity,
)

__all__ = [
    "DEFAULT_COMPACTION_ALPHA",
    "MIN_ALPHA",
    "MAX_ALPHA",
    "ResistanceEvolutionParams",
    "channel_resistance",
    "channel_resistance_array",
    "resistance_after_n_transits",
    "resistance_evolution_curve",
    "resistance_evolution_curve_cumulative",
    "compaction_effect",
    "alpha_sensitivity",
]

# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------

#: Default compaction parameter (fractional porosity reduction per transit).
DEFAULT_COMPACTION_ALPHA = 0.1

#: Minimum physically reasonable alpha.
MIN_ALPHA = 0.05

#: Maximum physically reasonable alpha.
MAX_ALPHA = 0.2

#: Water density, kg/m³.
WATER_DENSITY = 1025.0

#: Gravity, m/s².
GRAVITY = 9.81

#: Ice density, kg/m³.
ICE_DENSITY = 917.0

#: Crushing resistance coefficient.
CRUSHING_COEFFICIENT = 1.0

#: Shear cohesion coefficient (fraction of bond strength contributing to shear).
SHEAR_COHESION_FRACTION = 0.5

#: Keel drag coefficient.
KEEL_DRAG_COEFFICIENT = 0.5


@dataclass(frozen=True)
class ResistanceEvolutionParams:
    """Parameters for the channel resistance evolution model.

    Parameters
    ----------
    strength
        Strength evolution parameters.
    channel_beam_m
        Channel width (beam) [m].
    channel_depth_m
        Water depth [m].
    vessel_draft_m
        Vessel draft [m].
    vessel_speed_m_s
        Vessel speed [m/s].
    compaction_alpha
        Compaction parameter (porosity reduction per transit).
    crushing_coefficient
        Crushing resistance coefficient.
    shear_cohesion_fraction
        Fraction of bond strength contributing to shear resistance.
    keel_drag_coefficient
        Keel drag coefficient.
    """

    strength: StrengthEvolutionParams
    channel_beam_m: float = 25.0
    channel_depth_m: float = 5.0
    vessel_draft_m: float = 1.0
    vessel_speed_m_s: float = 3.0
    compaction_alpha: float = DEFAULT_COMPACTION_ALPHA
    crushing_coefficient: float = CRUSHING_COEFFICIENT
    shear_cohesion_fraction: float = SHEAR_COHESION_FRACTION
    keel_drag_coefficient: float = KEEL_DRAG_COEFFICIENT

    def __post_init__(self) -> None:
        if self.channel_beam_m <= 0.0:
            raise ValueError("channel_beam_m must be positive")
        if self.channel_depth_m <= 0.0:
            raise ValueError("channel_depth_m must be positive")
        if self.vessel_draft_m <= 0.0:
            raise ValueError("vessel_draft_m must be positive")
        if self.vessel_speed_m_s < 0.0:
            raise ValueError("vessel_speed_m_s must be non-negative")
        if not MIN_ALPHA <= self.compaction_alpha <= MAX_ALPHA:
            raise ValueError(
                f"compaction_alpha must be in [{MIN_ALPHA}, {MAX_ALPHA}], "
                f"got {self.compaction_alpha}"
            )
        if self.crushing_coefficient <= 0.0:
            raise ValueError("crushing_coefficient must be positive")
        if not 0.0 <= self.shear_cohesion_fraction <= 1.0:
            raise ValueError("shear_cohesion_fraction must be in [0, 1]")
        if self.keel_drag_coefficient <= 0.0:
            raise ValueError("keel_drag_coefficient must be positive")

    @property
    def initial_porosity(self) -> float:
        return self.strength.refreezing.initial_porosity

    @property
    def particle_radius_m(self) -> float:
        return self.strength.refreezing.particle_radius_m


# ---------------------------------------------------------------------------
# Resistance components
# ---------------------------------------------------------------------------

def _crushing_resistance(
    ucs: float,
    beam: float,
    draft: float,
    params: ResistanceEvolutionParams,
) -> float:
    """Crushing resistance [N].

    ``F_crush = C_crush * UCS * beam * draft``
    """
    return params.crushing_coefficient * ucs * beam * draft


def _shear_resistance(
    ucs: float,
    cohesion: float,
    beam: float,
    submerged_depth: float,
    porosity: float,
    params: ResistanceEvolutionParams,
) -> float:
    """Shear resistance [N].

    ``F_shear = (mu * P + c) * beam * submerged_depth``

    where ``c = C_coh * sigma_b`` is the cohesion contribution.
    """
    mu = 0.35  # ice-ice friction coefficient
    rho_b = (1.0 - porosity) * ICE_DENSITY + porosity * WATER_DENSITY
    P = rho_b * GRAVITY * submerged_depth
    c = params.shear_cohesion_fraction * cohesion
    return (mu * P + c) * beam * submerged_depth


def _keel_drag_resistance(
    submerged_depth: float,
    beam: float,
    speed: float,
    porosity: float,
    params: ResistanceEvolutionParams,
) -> float:
    """Keel drag resistance [N].

    ``F_drag = 0.5 * C_D * rho_w * v^2 * (1-phi) * beam * submerged_depth``
    """
    rho_b = (1.0 - porosity) * ICE_DENSITY + porosity * WATER_DENSITY
    return (0.5 * params.keel_drag_coefficient * WATER_DENSITY
            * speed ** 2 * (1.0 - porosity) * beam * submerged_depth)


# ---------------------------------------------------------------------------
# Total resistance
# ---------------------------------------------------------------------------

def channel_resistance(
    t: float,
    porosity: float,
    params: ResistanceEvolutionParams,
) -> dict:
    """Total channel resistance at time ``t`` with given porosity.

    Parameters
    ----------
    t : float
        Sintering time since last transit [s].
    porosity : float
        Current porosity of the brash layer.
    params : ResistanceEvolutionParams
        Model parameters.

    Returns
    -------
    dict with keys:
        - "total_N": total resistance [N]
        - "crushing_N": crushing component [N]
        - "shear_N": shear component [N]
        - "keel_drag_N": keel drag component [N]
        - "ucs_pa": macroscopic UCS [Pa]
        - "cohesion_pa": bond cohesion [Pa]
        - "porosity": current porosity
    """
    beam = params.channel_beam_m
    draft = params.vessel_draft_m
    speed = params.vessel_speed_m_s

    # UCS and cohesion at time t
    ucs = ucs_macroscopic_strength(t, params.strength)
    cohesion = combined_bond_strength(t, params.strength)

    # Submerged depth (brash layer draft)
    rho_b = (1.0 - porosity) * ICE_DENSITY + porosity * WATER_DENSITY
    submerged_depth = min(draft, params.channel_depth_m)

    # Components
    F_crush = _crushing_resistance(ucs, beam, submerged_depth, params)
    F_shear = _shear_resistance(ucs, cohesion, beam, submerged_depth, porosity, params)
    F_drag = _keel_drag_resistance(submerged_depth, beam, speed, porosity, params)

    return {
        "total_N": F_crush + F_shear + F_drag,
        "crushing_N": F_crush,
        "shear_N": F_shear,
        "keel_drag_N": F_drag,
        "ucs_pa": ucs,
        "cohesion_pa": cohesion,
        "porosity": porosity,
    }


def channel_resistance_array(
    t_array: np.ndarray,
    porosity: float,
    params: ResistanceEvolutionParams,
) -> dict:
    """Vectorised channel resistance for an array of times."""
    t = np.asarray(t_array, dtype=np.float64)
    beam = params.channel_beam_m
    draft = params.vessel_draft_m
    speed = params.vessel_speed_m_s

    ucs = ucs_macroscopic_strength_array(t, params.strength)
    ste = params.strength.refreezing.stefan_number
    alpha = params.strength.refreezing.thermal_diffusivity
    dT = params.strength.refreezing.undercooling_K
    lam = 0.0
    if ste > 0:
        from .refreezing import stefan_lambda as _sl
        lam = _sl(ste)

    # Sintering contribution
    from .frenkel_sintering import frenkel_neck_ratio_array
    neck_ratio = frenkel_neck_ratio_array(t, params.strength.sintering)
    sigma_s = params.strength.sintering_bond_sigma_0 * neck_ratio ** 2

    # Refreezing contribution
    if dT > 0.0:
        delta_f = 2.0 * lam * np.sqrt(alpha * np.maximum(t, 0.0))
        d = 2.0 * params.strength.refreezing.particle_radius_m
        frozen_fraction = np.minimum(delta_f / d, 1.0)
        sigma_material = (params.strength.refreezing.freeze_bond_sigma_0
                          * (dT / params.strength.refreezing.freeze_bond_t_ref)
                          ** params.strength.refreezing.freeze_bond_exponent)
        sigma_r = sigma_material * frozen_fraction
    else:
        sigma_r = np.zeros_like(t)

    cohesion = sigma_s + sigma_r

    submerged_depth = min(draft, params.channel_depth_m)

    F_crush = params.crushing_coefficient * ucs * beam * submerged_depth
    mu = 0.35
    rho_b = (1.0 - porosity) * ICE_DENSITY + porosity * WATER_DENSITY
    P = rho_b * GRAVITY * submerged_depth
    c = params.shear_cohesion_fraction * cohesion
    F_shear = (mu * P + c) * beam * submerged_depth
    F_drag = (0.5 * params.keel_drag_coefficient * WATER_DENSITY
              * speed ** 2 * (1.0 - porosity) * beam * submerged_depth)

    return {
        "total_N": F_crush + F_shear + F_drag,
        "crushing_N": F_crush,
        "shear_N": F_shear,
        "keel_drag_N": F_drag,
        "ucs_pa": ucs,
        "cohesion_pa": cohesion,
        "porosity": np.full_like(t, porosity),
    }


# ---------------------------------------------------------------------------
# Evolution over transits
# ---------------------------------------------------------------------------

def resistance_after_n_transits(
    n: int,
    sintering_time_per_transit_s: float,
    params: ResistanceEvolutionParams,
) -> dict:
    """Resistance after ``n`` transits.

    After each transit, the porosity decreases by ``alpha`` and the
    sintering clock resets (new contacts are formed).

    Parameters
    ----------
    n : int
        Number of transits.
    sintering_time_per_transit_s
        Time between transits (sintering duration) [s].
    params : ResistanceEvolutionParams
        Model parameters.

    Returns
    -------
    dict with resistance components and state variables.
    """
    alpha = params.compaction_alpha
    phi = params.initial_porosity - alpha * n
    phi = max(phi, 0.15)  # minimum porosity

    # Sintering time: cumulative since last transit
    t = sintering_time_per_transit_s

    return channel_resistance(t, phi, params)


def resistance_evolution_curve(
    n_max: int,
    sintering_time_per_transit_s: float,
    params: ResistanceEvolutionParams,
) -> dict:
    """Full resistance evolution curve for 0 to ``n_max`` transits.

    Parameters
    ----------
    n_max : int
        Maximum number of transits.
    sintering_time_per_transit_s
        Time between transits [s].
    params : ResistanceEvolutionParams
        Model parameters.

    Returns
    -------
    dict with arrays of resistance values vs transit number.
    """
    n_array = np.arange(n_max + 1)
    total_resistance = np.zeros(n_max + 1)
    crushing_resistance = np.zeros(n_max + 1)
    shear_resistance = np.zeros(n_max + 1)
    keel_drag = np.zeros(n_max + 1)
    porosity_array = np.zeros(n_max + 1)
    ucs_array = np.zeros(n_max + 1)

    for i, n in enumerate(n_array):
        alpha = params.compaction_alpha
        phi = max(params.initial_porosity - alpha * n, 0.15)
        t = sintering_time_per_transit_s
        res = channel_resistance(t, phi, params)
        total_resistance[i] = res["total_N"]
        crushing_resistance[i] = res["crushing_N"]
        shear_resistance[i] = res["shear_N"]
        keel_drag[i] = res["keel_drag_N"]
        porosity_array[i] = phi
        ucs_array[i] = res["ucs_pa"]

    return {
        "n_transits": n_array,
        "total_N": total_resistance,
        "crushing_N": crushing_resistance,
        "shear_N": shear_resistance,
        "keel_drag_N": keel_drag,
        "porosity": porosity_array,
        "ucs_pa": ucs_array,
    }


def compaction_effect(
    alpha_values: Sequence[float],
    n: int,
    sintering_time_per_transit_s: float,
    params: ResistanceEvolutionParams,
) -> dict:
    """Sensitivity of resistance to compaction parameter alpha.

    Parameters
    ----------
    alpha_values : sequence of float
        Values of alpha to test.
    n : int
        Number of transits.
    sintering_time_per_transit_s : float
        Time between transits [s].
    params : ResistanceEvolutionParams
        Model parameters (alpha will be overridden).

    Returns
    -------
    dict with alpha values and corresponding resistances.
    """
    results = []
    for alpha in alpha_values:
        p = ResistanceEvolutionParams(
            strength=params.strength,
            channel_beam_m=params.channel_beam_m,
            channel_depth_m=params.channel_depth_m,
            vessel_draft_m=params.vessel_draft_m,
            vessel_speed_m_s=params.vessel_speed_m_s,
            compaction_alpha=alpha,
            crushing_coefficient=params.crushing_coefficient,
            shear_cohesion_fraction=params.shear_cohesion_fraction,
            keel_drag_coefficient=params.keel_drag_coefficient,
        )
        res = resistance_after_n_transits(n, sintering_time_per_transit_s, p)
        results.append({
            "alpha": alpha,
            "total_N": res["total_N"],
            "crushing_N": res["crushing_N"],
            "shear_N": res["shear_N"],
            "keel_drag_N": res["keel_drag_N"],
            "porosity": res["porosity"],
        })
    return {"results": results}


def alpha_sensitivity(
    n: int,
    sintering_time_per_transit_s: float,
    params: ResistanceEvolutionParams,
    n_points: int = 20,
) -> dict:
    """Alpha sensitivity analysis with evenly spaced values in [0.05, 0.2]."""
    alpha_values = np.linspace(MIN_ALPHA, MAX_ALPHA, n_points)
    return compaction_effect(alpha_values, n, sintering_time_per_transit_s, params)


def resistance_evolution_curve_cumulative(
    n_max: int,
    sintering_time_per_transit_s: float,
    params: ResistanceEvolutionParams,
) -> dict:
    """Full resistance evolution curve with cumulative sintering time.

    Unlike resistance_evolution_curve, this function accumulates the
    sintering time across transits (i.e., total sintering time at transit
    n is n * sintering_time_per_transit_s).

    Parameters
    ----------
    n_max : int
        Maximum number of transits.
    sintering_time_per_transit_s : float
        Time between transits [s].
    params : ResistanceEvolutionParams
        Model parameters.

    Returns
    -------
    dict with arrays of resistance values vs transit number.
    """
    n_array = np.arange(n_max + 1)
    total_resistance = np.zeros(n_max + 1)
    crushing_resistance = np.zeros(n_max + 1)
    shear_resistance = np.zeros(n_max + 1)
    keel_drag = np.zeros(n_max + 1)
    porosity_array = np.zeros(n_max + 1)
    ucs_array = np.zeros(n_max + 1)

    for i, n in enumerate(n_array):
        alpha = params.compaction_alpha
        phi = max(params.initial_porosity - alpha * n, 0.15)
        # Cumulative sintering time
        t = n * sintering_time_per_transit_s
        res = channel_resistance(t, phi, params)
        total_resistance[i] = res["total_N"]
        crushing_resistance[i] = res["crushing_N"]
        shear_resistance[i] = res["shear_N"]
        keel_drag[i] = res["keel_drag_N"]
        porosity_array[i] = phi
        ucs_array[i] = res["ucs_pa"]

    return {
        "n_transits": n_array,
        "total_N": total_resistance,
        "crushing_N": crushing_resistance,
        "shear_N": shear_resistance,
        "keel_drag_N": keel_drag,
        "porosity": porosity_array,
        "ucs_pa": ucs_array,
    }
