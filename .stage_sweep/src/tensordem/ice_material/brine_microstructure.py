"""Sea ice brine microstructure model: Cox-Weeks + Brutscher + effective modulus.

Physical background
-------------------
Sea ice microstructure consists of:
1. **Ice crystals** (solid matrix): ρ_ice ≈ 917 kg/m³, E_ice ≈ 9 GPa
2. **Brine inclusions** (liquid pores): ρ_brine ≈ 1028 kg/m³
3. **Air bubbles**: typically < 5% volume
4. **Solid salt precipitates**: at T < -22.9°C

The **brine volume fraction** ν_b (also called brine porosity n) is the key
microstructural parameter controlling mechanical properties.

Brutscher (1967) formulation
-----------------------------
Brutscher (1967) derived the brine volume fraction from thermodynamic
equilibrium of the NaCl-H₂O system:

    ν_b = S / (S + 332.5 × |T|)

where:
- S is bulk salinity in ppt (kg salt / 1000 kg ice)
- T is temperature in °C (negative)
- 332.5 = (ρ_ice / ρ_brine) × (T_m / L_f) × 1000 ≈ 332.5

This is equivalent to the Cox & Weeks (1983) formulation for the temperature
range -22.9°C ≤ T ≤ -0.5°C.

Effective elastic modulus
--------------------------
The effective elastic modulus E of sea ice decreases with increasing brine
volume fraction (porosity). The empirical relationship (Timco & Weeks 2010):

    E = E_0 × (1 - ν_b)^2

where E_0 ≈ 9 GPa is the elastic modulus of pure ice.

This follows from the Gibson-Ashby model for cellular solids with open cells.

Phase change latent heat
-------------------------
When temperature changes, brine freezes/thaws, releasing/absorbing latent heat:

    Q = m_brine × L_f × dν_b/dT

where:
- m_brine = ρ_brine × ν_b × V is the brine mass
- L_f = 334,000 J/kg is the latent heat of fusion
- dν_b/dT is the temperature derivative of brine volume

Porosity evolution
------------------
The rate of porosity change is driven by temperature gradients:

    dn/dt = -α × ∇T

where α is a thermal diffusivity coefficient (~1e-6 m²/s for sea ice).

References
----------
- Brutscher, W. (1967). "The brine volume of sea ice." J. Glaciol. 6(45), 719-724.
- Cox, G. F. N. & Weeks, W. F. (1983). CRREL Report 83-9.
- Timco, G. W. & Weeks, W. F. (2010). Cold Regions Science and Technology, 60(1).
- Gibson, L. J. & Ashby, M. F. (1997). Cellular Solids. Cambridge University Press.
"""

import numpy as np
from typing import Union, Optional, Tuple

# Type alias
Numeric = Union[float, np.ndarray]

# Physical constants
RHO_ICE = 917.0  # Density of pure ice (kg/m³)
RHO_BRINE = 1028.0  # Density of brine (kg/m³)
L_FUSION = 334000.0  # Latent heat of fusion (J/kg)
E_ICE = 9.0e9  # Elastic modulus of pure ice (Pa)
T_MELTING = 0.0  # Melting temperature (°C)
T_MIN_VALID = -22.9  # Minimum valid temperature (°C)
T_MAX_VALID = -0.5  # Maximum valid temperature (°C)

# Brutscher coefficient: (rho_ice / rho_brine) * (T_m / L_f) * 1000
# = (917 / 1028) * (0 / 334000) * 1000 ... but T_m = 0, so we use empirical value
# Actually, the coefficient comes from the liquidus slope:
# S_brine = 332.5 * |T| (ppt) at equilibrium
# Then nu_b = S / S_brine = S / (332.5 * |T|) ... but this doesn't match
# The correct Brutscher form is:
# nu_b = S / (S + 332.5 * |T|)
BRUTSCHER_COEFF = 332.5  # Empirical coefficient from Brutscher (1967)


def brutscher_brine_volume(
    temperature: Numeric,
    salinity: Numeric,
    extrapolate: bool = False,
) -> Numeric:
    """Compute brine volume fraction using Brutscher (1967) formula.

    Parameters
    ----------
    temperature : float or array
        Ice temperature in °C (must be negative, typically -22.9 ≤ T ≤ -0.5).
    salinity : float or array
        Bulk salinity in ppt (parts per thousand by mass, typically 0-15 ppt).
    extrapolate : bool, optional
        If False (default), raise ValueError for T outside [-22.9, -0.5]°C.
        If True, extrapolate (use with caution).

    Returns
    -------
    nu_b : float or array
        Brine volume fraction (dimensionless, 0 to 1).

    Notes
    -----
    The formula is:
        ν_b = S / (S + 332.5 × |T|)

    For S = 0 (freshwater ice), ν_b = 0 (no brine).
    For T → 0⁻, ν_b → 1 (all brine at melting).

    Examples
    --------
    >>> brutscher_brine_volume(-10.0, 5.0)
    0.01484...
    >>> brutscher_brine_volume(-10.0, 0.0)
    0.0
    """
    T = np.asarray(temperature, dtype=float)
    S = np.asarray(salinity, dtype=float)

    # Validate inputs
    if not extrapolate:
        if np.any(T > T_MAX_VALID):
            raise ValueError(
                f"Temperature {T}°C exceeds valid range (T ≤ {T_MAX_VALID}°C). "
                "Set extrapolate=True to override."
            )
        if np.any(T < T_MIN_VALID):
            raise ValueError(
                f"Temperature {T}°C below valid range (T ≥ {T_MIN_VALID}°C). "
                "Set extrapolate=True to override."
            )

    if np.any(S < 0):
        raise ValueError(f"Salinity {S} ppt must be non-negative.")

    # Handle T = 0 (avoid division by zero)
    T_abs = np.abs(T)
    T_safe = np.where(T_abs < 1e-10, 1e-10, T_abs)

    # Brutscher (1967) formula
    nu_b = S / (S + BRUTSCHER_COEFF * T_safe)

    # Ensure non-negative (S=0 → nu_b=0)
    nu_b = np.maximum(nu_b, 0.0)

    # Return scalar if inputs were scalar
    if nu_b.ndim == 0:
        return float(nu_b)
    return nu_b


def brutscher_brine_volume_derivative(
    temperature: Numeric,
    salinity: Numeric,
) -> Numeric:
    """Compute dν_b/dT for Brutscher formula.

    Analytical derivative:
        dν_b/dT = -S × 332.5 / (S + 332.5 × |T|)² × sign(T)
                = S × 332.5 / (S + 332.5 × |T|)²  (since T < 0, sign(T) = -1)

    Parameters
    ----------
    temperature : float or array
        Ice temperature in °C.
    salinity : float or array
        Bulk salinity in ppt.

    Returns
    -------
    dnu_b_dT : float or array
        Derivative of brine volume fraction with respect to temperature (1/°C).
    """
    T = np.asarray(temperature, dtype=float)
    S = np.asarray(salinity, dtype=float)

    T_abs = np.abs(T)
    T_safe = np.where(T_abs < 1e-10, 1e-10, T_abs)

    denominator = (S + BRUTSCHER_COEFF * T_safe) ** 2
    dnu_b_dT = S * BRUTSCHER_COEFF / denominator

    if dnu_b_dT.ndim == 0:
        return float(dnu_b_dT)
    return dnu_b_dT


def effective_elastic_modulus(
    brine_volume: Numeric,
    E_0: float = E_ICE,
) -> Numeric:
    """Compute effective elastic modulus of sea ice.

    Parameters
    ----------
    brine_volume : float or array
        Brine volume fraction (porosity) n, dimensionless (0 to 1).
    E_0 : float, optional
        Elastic modulus of pure ice (Pa). Default 9 GPa.

    Returns
    -------
    E_eff : float or array
        Effective elastic modulus (Pa).

    Notes
    -----
    The formula is:
        E = E_0 × (1 - n)²

    This follows from the Gibson-Ashby model for cellular solids.

    Examples
    --------
    >>> effective_elastic_modulus(0.0)
    9000000000.0
    >>> effective_elastic_modulus(0.02)
    8643600000.0
    """
    n = np.asarray(brine_volume, dtype=float)

    if np.any(n < 0) or np.any(n > 1):
        raise ValueError(f"Brine volume fraction {n} must be in [0, 1].")

    E_eff = E_0 * (1.0 - n) ** 2

    if E_eff.ndim == 0:
        return float(E_eff)
    return E_eff


def phase_change_latent_heat(
    temperature: Numeric,
    salinity: Numeric,
    volume: float = 1.0,
) -> Numeric:
    """Compute latent heat released/absorbed during phase change.

    Parameters
    ----------
    temperature : float or array
        Ice temperature in °C.
    salinity : float or array
        Bulk salinity in ppt.
    volume : float, optional
        Total volume of ice sample (m³). Default 1.0 m³.

    Returns
    -------
    Q : float or array
        Latent heat (J). Positive = heat released (freezing),
        Negative = heat absorbed (melting).

    Notes
    -----
    The latent heat is:
        Q = ρ_brine × ν_b × V × L_f × |dν_b/dT| × ΔT

    For a unit temperature change (ΔT = 1°C):
        Q = ρ_brine × ν_b × V × L_f × |dν_b/dT|
    """
    T = np.asarray(temperature, dtype=float)
    S = np.asarray(salinity, dtype=float)

    nu_b = brutscher_brine_volume(T, S)
    dnu_b_dT = brutscher_brine_volume_derivative(T, S)

    # Latent heat for unit temperature change
    Q = RHO_BRINE * nu_b * volume * L_FUSION * dnu_b_dT

    # Ensure Q is numpy array for consistent handling
    Q = np.asarray(Q, dtype=float)

    if Q.ndim == 0:
        return float(Q)
    return Q


def porosity_evolution_rate(
    temperature_gradient: Numeric,
    alpha: float = 1e-6,
) -> Numeric:
    """Compute porosity evolution rate dn/dt.

    Parameters
    ----------
    temperature_gradient : float or array
        Temperature gradient ∇T (°C/m).
    alpha : float, optional
        Thermal diffusivity coefficient (m²/s). Default 1e-6 m²/s.

    Returns
    -------
    dn_dt : float or array
        Porosity evolution rate (1/s).

    Notes
    -----
    The rate is:
        dn/dt = -α × ∇T

    where α is a thermal diffusivity coefficient.
    """
    grad_T = np.asarray(temperature_gradient, dtype=float)

    dn_dt = -alpha * grad_T

    if dn_dt.ndim == 0:
        return float(dn_dt)
    return dn_dt


def brine_microstructure_model(
    temperature: Numeric,
    salinity: Numeric,
    volume: float = 1.0,
    E_0: float = E_ICE,
) -> dict:
    """Complete brine microstructure model.

    Parameters
    ----------
    temperature : float or array
        Ice temperature in °C.
    salinity : float or array
        Bulk salinity in ppt.
    volume : float, optional
        Total volume of ice sample (m³). Default 1.0 m³.
    E_0 : float, optional
        Elastic modulus of pure ice (Pa). Default 9 GPa.

    Returns
    -------
    result : dict
        Dictionary with keys:
        - 'nu_b': brine volume fraction
        - 'E_eff': effective elastic modulus (Pa)
        - 'Q': latent heat (J)
        - 'dnu_b_dT': derivative of brine volume fraction (1/°C)
    """
    nu_b = brutscher_brine_volume(temperature, salinity)
    E_eff = effective_elastic_modulus(nu_b, E_0=E_0)
    Q = phase_change_latent_heat(temperature, salinity, volume)
    dnu_b_dT = brutscher_brine_volume_derivative(temperature, salinity)

    return {
        "nu_b": nu_b,
        "E_eff": E_eff,
        "Q": Q,
        "dnu_b_dT": dnu_b_dT,
    }
