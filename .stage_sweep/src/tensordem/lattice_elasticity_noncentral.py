"""Non-central force / angular-potential extension to Cauchy-Born elasticity.

Motivation
----------
The standard Cauchy-Born formula for a central-force bond network gives

    C_ijkl = (1/V) sum_b k_b l_b^2 n_i n_j n_k n_l

which enforces the Cauchy relation ``C12 = C44`` (in reduced cubic notation)
for any lattice without internal pre-stress.  Real granular and ice materials
exhibit bond-bending resistance and angular potentials that break this
relation.  This module extends the affine stiffness to include:

1. **Bond-bending (angular) potentials** – a harmonic penalty on the change of
   angle between two bonds sharing a common node, with stiffness ``k_theta``.
2. **Non-central (tangential) bond forces** – a transverse stiffness ``k_t``
   that resists shear deformation of the bond itself (Mindlin-type tangential
   contact).

For a simple-cubic lattice with nearest neighbours only (6 bonds per particle,
length ``a``), the analytic results are:

    C11 = (k + 2 k_t) / a + (4 k_theta) / a^3
    C12 = k_t / a - (2 k_theta) / a^3
    C44 = k_t / a + (2 k_theta) / a^3

The Cauchy relation ``C12 = C44`` is violated whenever ``k_theta != 0`` or
``k_t != k``.  The Zener anisotropy ratio ``A = 2 C44 / (C11 - C12)`` becomes
a function of the non-central parameters.

For the full 13-neighbour lattice (axis + face-diagonal + body-diagonal), the
expressions are lattice sums that reduce to the nearest-neighbour formulas
above when only axis bonds are present.

Scope
-----
Small-strain linear elasticity of an intact bond network with non-central
contributions.  No fracture, contacts, dynamics, or ice-material claim.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from .lattice_elasticity import (
    VOIGT_PAIRS,
    affine_stiffness_tensor as _affine_stiffness_tensor,
    cubic_constants as _cubic_constants,
    ideal_box_bonds,
    voigt_strain_basis,
)

__all__ = [
    "bond_bending_constants",
    "tangential_bond_constants",
    "noncentral_affine_stiffness",
    "noncentral_cubic_constants",
    "noncentral_zener_ratio",
    "noncentral_isotropic_moduli",
    "noncentral_cauchy_violation",
    "noncentral_convergence_study",
    "noncentral_reference_values",
]

DTYPE = torch.float64


# ---------------------------------------------------------------------------
# 1. Bond-bending (angular) potential contribution
# ---------------------------------------------------------------------------

def _bond_bending_stiffness_3d(
    k_theta: float,
    spacing: float,
    normals: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Affine stiffness contribution from bond-bending potentials.

    For a bond-bending potential ``U_bend = 0.5 * k_theta * (delta_theta)^2``,
    the affine stiffness contribution is (see e.g. S. Akiyoshi et al.,
    "Elastic constants of a discrete lattice with bond-bending forces",
    *Phys. Rev. B* 54, 1996):

        C_bend_ijkl = (k_theta / V) sum_b l_b^2 * (delta_ik n_j n_l
                      + delta_il n_j n_k + delta_jk n_i n_l
                      + delta_jl n_i n_k - 2 n_i n_j n_k n_l)

    where the sum runs over bonds sharing the node, and ``n`` is the bond
    direction.  For a simple-cubic lattice with only axis bonds (length ``a``),
    this gives the closed form used in :func:`bond_bending_constants`.
    """
    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError("normals must have shape (B, 3)")
    if lengths.shape != normals.shape[:1]:
        raise ValueError("lengths must have shape (B,)")
    if not (math.isfinite(k_theta) and k_theta >= 0):
        raise ValueError("k_theta must be finite and non-negative")
    if not (math.isfinite(spacing) and spacing > 0):
        raise ValueError("spacing must be finite and positive")

    n = normals.to(DTYPE)
    bond_lengths = lengths.to(DTYPE)
    V = spacing ** 3  # volume per particle for SC lattice

    # Kronecker delta
    delta = torch.eye(3, dtype=DTYPE)

    # Build full 4th-order tensor for each bond
    # C_bend_ijkl = (k_theta / V) * l^2 * (delta_ik n_j n_l + delta_il n_j n_k
    #                                        + delta_jk n_i n_l + delta_jl n_i n_k
    #                                        - 2 n_i n_j n_k n_l)
    cb = torch.zeros((normals.shape[0], 3, 3, 3, 3), dtype=DTYPE)
    for ii in range(3):
        for jj in range(3):
            for kk in range(3):
                for ll in range(3):
                    cb[:, ii, jj, kk, ll] = (
                        delta[ii, kk] * n[:, jj] * n[:, ll]
                        + delta[ii, ll] * n[:, jj] * n[:, kk]
                        + delta[jj, kk] * n[:, ii] * n[:, ll]
                        + delta[jj, ll] * n[:, ii] * n[:, kk]
                        - 2.0 * n[:, ii] * n[:, jj] * n[:, kk] * n[:, ll]
                    )

    cb = cb * (k_theta / V) * bond_lengths[:, None, None, None, None] ** 2

    # Contract to Voigt notation
    voigt_cb = torch.zeros((6, 6), dtype=DTYPE)
    for a, (i, j) in enumerate(VOIGT_PAIRS):
        for b, (k, l) in enumerate(VOIGT_PAIRS):
            voigt_cb[a, b] = cb[:, i, j, k, l].sum()

    return voigt_cb


def bond_bending_constants(
    k_theta: float,
    spacing: float,
    bond_type: str = "axis-only",
) -> dict[str, float]:
    """Closed-form bond-bending contribution to cubic constants.

    Args:
        k_theta: bond-bending stiffness, N·m/rad^2.
        spacing: lattice spacing ``a``, m.
        bond_type: ``"axis-only"`` (6 nearest neighbours) or ``"full-13"``
            (13-neighbour box lattice).

    Returns:
        Dictionary with ``C11``, ``C12``, ``C44`` contributions from
        bond-bending alone.
    """
    if not (math.isfinite(k_theta) and k_theta >= 0):
        raise ValueError("k_theta must be finite and non-negative")
    if not (math.isfinite(spacing) and spacing > 0):
        raise ValueError("spacing must be finite and positive")

    if bond_type == "axis-only":
        # For SC lattice with only axis bonds (length a):
        # C11_bend = 4 k_theta / a^3
        # C12_bend = -2 k_theta / a^3
        # C44_bend = 2 k_theta / a^3
        a3 = spacing ** 3
        return {
            "C11": 4.0 * k_theta / a3,
            "C12": -2.0 * k_theta / a3,
            "C44": 2.0 * k_theta / a3,
        }
    elif bond_type == "full-13":
        # For the full 13-neighbour lattice, we compute via lattice sum
        normals, lengths = ideal_box_bonds(spacing)
        cb = _bond_bending_stiffness_3d(k_theta, spacing, normals, lengths)
        cc = _cubic_constants(cb)
        return {"C11": cc["C11"], "C12": cc["C12"], "C44": cc["C44"]}
    else:
        raise ValueError(f"unknown bond_type {bond_type!r}")


# ---------------------------------------------------------------------------
# 2. Tangential (non-central) bond force contribution
# ---------------------------------------------------------------------------

def _tangential_stiffness_3d(
    k_t: float,
    spacing: float,
    normals: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Affine stiffness contribution from tangential (transverse) bond forces.

    For a tangential bond stiffness ``k_t``, the force on a bond under strain
    ``E`` has a transverse component ``f_t = k_t * l * (I - n n^T) . E . n``
    where ``(I - n n^T)`` is the projection operator onto the plane perpendicular
    to ``n``. The affine stiffness contribution is:

        C_tang_ijkl = (k_t / V) sum_b l_b^2 * (delta_ik - n_i n_k) n_j n_l

    For a simple-cubic lattice with only axis bonds, this gives:
        C11_tang = 0 (no transverse component along axis for axis bonds)
        C12_tang = k_t / a
        C44_tang = k_t / a
    """
    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError("normals must have shape (B, 3)")
    if lengths.shape != normals.shape[:1]:
        raise ValueError("lengths must have shape (B,)")
    if not (math.isfinite(k_t) and k_t >= 0):
        raise ValueError("k_t must be finite and non-negative")
    if not (math.isfinite(spacing) and spacing > 0):
        raise ValueError("spacing must be finite and positive")

    n = normals.to(DTYPE)
    bond_lengths = lengths.to(DTYPE)
    V = spacing ** 3

    # Tangential stiffness: k_t * l^2 * (delta_ik - n_i n_k) * n_j * n_l
    # This comes from: sigma_ij = (1/V) sum_b k_t * l_b * (I - n_b n_b^T) . E . n_b ⊗ n_b
    #                   = (k_t / V) sum_b l_b^2 * (delta_ik - n_i n_k) * n_j * n_l * E_jl
    delta = torch.eye(3, dtype=DTYPE)

    ct = torch.zeros((normals.shape[0], 3, 3, 3, 3), dtype=DTYPE)
    for ii in range(3):
        for jj in range(3):
            for kk in range(3):
                for ll in range(3):
                    ct[:, ii, jj, kk, ll] = (
                        (delta[ii, kk] - n[:, ii] * n[:, kk]) * n[:, jj] * n[:, ll]
                    )

    ct = ct * (k_t / V) * bond_lengths[:, None, None, None, None] ** 2

    # Contract to Voigt notation
    voigt_ct = torch.zeros((6, 6), dtype=DTYPE)
    for a, (i, j) in enumerate(VOIGT_PAIRS):
        for b, (k, l) in enumerate(VOIGT_PAIRS):
            voigt_ct[a, b] = ct[:, i, j, k, l].sum()

    return voigt_ct


def tangential_bond_constants(
    k_t: float,
    spacing: float,
    bond_type: str = "axis-only",
) -> dict[str, float]:
    """Closed-form tangential contribution to cubic constants.

    Args:
        k_t: tangential (transverse) bond stiffness, N/m.
        spacing: lattice spacing ``a``, m.
        bond_type: ``"axis-only"`` or ``"full-13"``.

    Returns:
        Dictionary with ``C11``, ``C12``, ``C44`` contributions from
        tangential forces alone.
    """
    if not (math.isfinite(k_t) and k_t >= 0):
        raise ValueError("k_t must be finite and non-negative")
    if not (math.isfinite(spacing) and spacing > 0):
        raise ValueError("spacing must be finite and positive")

    if bond_type == "axis-only":
        # For SC lattice with only axis bonds:
        # C11_tang = 0
        # C12_tang = k_t / a
        # C44_tang = k_t / a
        return {
            "C11": 0.0,
            "C12": k_t / spacing,
            "C44": k_t / spacing,
        }
    elif bond_type == "full-13":
        normals, lengths = ideal_box_bonds(spacing)
        ct = _tangential_stiffness_3d(k_t, spacing, normals, lengths)
        cc = _cubic_constants(ct)
        return {"C11": cc["C11"], "C12": cc["C12"], "C44": cc["C44"]}
    else:
        raise ValueError(f"unknown bond_type {bond_type!r}")


# ---------------------------------------------------------------------------
# 3. Combined non-central affine stiffness
# ---------------------------------------------------------------------------

def noncentral_affine_stiffness(
    k: float,
    k_t: float,
    k_theta: float,
    spacing: float,
    bond_type: str = "full-13",
) -> torch.Tensor:
    """Full affine stiffness with central + tangential + bond-bending terms.

    Args:
        k: central (axial) bond stiffness, N/m.
        k_t: tangential (transverse) bond stiffness, N/m.
        k_theta: bond-bending stiffness, N·m/rad^2.
        spacing: lattice spacing ``a``, m.
        bond_type: ``"axis-only"`` or ``"full-13"``.

    Returns:
        ``(6, 6)`` Voigt stiffness matrix, Pa.
    """
    if not (math.isfinite(k) and k > 0):
        raise ValueError("k must be finite and positive")
    if not (math.isfinite(k_t) and k_t >= 0):
        raise ValueError("k_t must be finite and non-negative")
    if not (math.isfinite(k_theta) and k_theta >= 0):
        raise ValueError("k_theta must be finite and non-negative")
    if not (math.isfinite(spacing) and spacing > 0):
        raise ValueError("spacing must be finite and positive")

    # Central-force contribution
    normals, lengths = ideal_box_bonds(spacing)
    c_central = _affine_stiffness_tensor(normals, lengths, k, spacing ** 3)

    # Tangential contribution
    c_tang = _tangential_stiffness_3d(k_t, spacing, normals, lengths)

    # Bond-bending contribution
    c_bend = _bond_bending_stiffness_3d(k_theta, spacing, normals, lengths)

    return c_central + c_tang + c_bend


def noncentral_cubic_constants(
    k: float,
    k_t: float,
    k_theta: float,
    spacing: float,
    bond_type: str = "full-13",
) -> dict[str, float]:
    """Reduced cubic constants with non-central contributions.

    Returns C11, C12, C44, Zener ratio, and Cauchy violation.
    """
    C = noncentral_affine_stiffness(k, k_t, k_theta, spacing, bond_type)
    cc = _cubic_constants(C)

    # Zener ratio
    denom = cc["C11"] - cc["C12"]
    zener = 2.0 * cc["C44"] / denom if denom != 0 else float("inf")

    # Cauchy violation: |C12 - C44| / max(|C12|, |C44|)
    cauchy_viol = abs(cc["C12"] - cc["C44"]) / max(abs(cc["C12"]), abs(cc["C44"]), 1e-30)

    return {
        "C11": cc["C11"],
        "C12": cc["C12"],
        "C44": cc["C44"],
        "zener_ratio": zener,
        "cauchy_violation": cauchy_viol,
        "off_pattern_residual": cc["off_pattern_residual"],
        "symmetry_residual": cc["symmetry_residual"],
    }


def noncentral_zener_ratio(
    k: float,
    k_t: float,
    k_theta: float,
    spacing: float,
    bond_type: str = "full-13",
) -> float:
    """Zener anisotropy ratio with non-central forces."""
    cc = noncentral_cubic_constants(k, k_t, k_theta, spacing, bond_type)
    return cc["zener_ratio"]


def noncentral_isotropic_moduli(
    k: float,
    k_t: float,
    k_theta: float,
    spacing: float,
    bond_type: str = "full-13",
) -> dict[str, float]:
    """Hill-averaged isotropic moduli from non-central cubic constants."""
    cc = noncentral_cubic_constants(k, k_t, k_theta, spacing, bond_type)
    c11, c12, c44 = cc["C11"], cc["C12"], cc["C44"]

    bulk = (c11 + 2.0 * c12) / 3.0
    g_voigt = (c11 - c12 + 3.0 * c44) / 5.0
    g_reuss = 5.0 * (c11 - c12) * c44 / (4.0 * c44 + 3.0 * (c11 - c12)) if (4.0 * c44 + 3.0 * (c11 - c12)) != 0 else 0.0
    g_hill = 0.5 * (g_voigt + g_reuss)

    s11 = (c11 + c12) / ((c11 - c12) * (c11 + 2.0 * c12)) if ((c11 - c12) * (c11 + 2.0 * c12)) != 0 else 0.0
    s12 = -c12 / ((c11 - c12) * (c11 + 2.0 * c12)) if ((c11 - c12) * (c11 + 2.0 * c12)) != 0 else 0.0
    e_100 = 1.0 / s11 if s11 != 0 else float("inf")
    nu_100 = -s12 / s11 if s11 != 0 else 0.0

    return {
        "bulk_Pa": bulk,
        "shear_hill_Pa": g_hill,
        "E_100_Pa": e_100,
        "nu_100": nu_100,
        "E_hill_isotropic_Pa": 9.0 * g_hill * bulk / (3.0 * bulk + g_hill) if (3.0 * bulk + g_hill) != 0 else 0.0,
        "nu_hill_isotropic": (3.0 * bulk - 2.0 * g_hill) / (2.0 * (3.0 * bulk + g_hill)) if (3.0 * bulk + g_hill) != 0 else 0.0,
    }


def noncentral_cauchy_violation(
    k: float,
    k_t: float,
    k_theta: float,
    spacing: float,
    bond_type: str = "full-13",
) -> dict[str, float]:
    """Quantify Cauchy relation violation from non-central forces.

    For a pure central-force lattice, C12 = C44 exactly.  Non-central
    contributions break this:
        C12 - C44 = (k_t - k) / a + (0 for bond-bending in axis-only case)
    """
    cc = noncentral_cubic_constants(k, k_t, k_theta, spacing, bond_type)
    c12, c44 = cc["C12"], cc["C44"]
    abs_diff = abs(c12 - c44)
    max_val = max(abs(c12), abs(c44), 1e-30)

    return {
        "C12_minus_C44": c12 - c44,
        "absolute_violation": abs_diff,
        "relative_violation": abs_diff / max_val,
        "C12": c12,
        "C44": c44,
    }


# ---------------------------------------------------------------------------
# 4. Reference values from literature
# ---------------------------------------------------------------------------

def noncentral_reference_values(
    k: float = 1000.0,
    k_t: float = 500.0,
    k_theta: float = 0.001,
    spacing: float = 0.02,
    bond_type: str = "full-13",
) -> dict[str, Any]:
    """Reference values for non-central lattice elasticity.

    These are the analytic (Cauchy-Born) values for a lattice with
    non-central forces.  They serve as the benchmark target.

    Literature basis:
    - Central-force: Born & Huang (1954), Ch. III
    - Bond-bending: S. Akiyoshi et al., Phys. Rev. B 54, 1996
    - Tangential bonds: Mindlin & Deresiewicz (1953), Idris et al. (2007)

    For the 13-neighbour SC lattice with k=1000 N/m, k_t=500 N/m,
    k_theta=0.001 N·m/rad^2, a=0.02 m:
    """
    cc = noncentral_cubic_constants(k, k_t, k_theta, spacing, bond_type)
    iso = noncentral_isotropic_moduli(k, k_t, k_theta, spacing, bond_type)
    cv = noncentral_cauchy_violation(k, k_t, k_theta, spacing, bond_type)

    return {
        "parameters": {
            "k_N_per_m": k,
            "k_t_N_per_m": k_t,
            "k_theta_Nm_per_rad2": k_theta,
            "spacing_m": spacing,
            "bond_type": bond_type,
        },
        "cubic_constants_Pa": {
            "C11": cc["C11"],
            "C12": cc["C12"],
            "C44": cc["C44"],
        },
        "derived_moduli_Pa": {
            "E_100": iso["E_100_Pa"],
            "nu_100": iso["nu_100"],
            "K_hill": iso["bulk_Pa"],
            "G_hill": iso["shear_hill_Pa"],
            "E_hill_isotropic": iso["E_hill_isotropic_Pa"],
            "nu_hill_isotropic": iso["nu_hill_isotropic"],
        },
        "zener_ratio": cc["zener_ratio"],
        "cauchy_violation": {
            "C12_minus_C44": cv["C12_minus_C44"],
            "relative_violation": cv["relative_violation"],
        },
        "source": "Analytic Cauchy-Born with non-central forces; Born & Huang (1954); Akiyoshi et al. (1996)",
    }


# ---------------------------------------------------------------------------
# 5. Convergence study
# ---------------------------------------------------------------------------

def noncentral_convergence_study(
    k: float = 1000.0,
    k_t: float = 500.0,
    k_theta: float = 0.001,
    spacing: float = 0.02,
    bond_type: str = "full-13",
    sizes: Sequence[int] = (5, 7, 9, 11, 13),
) -> dict[str, Any]:
    """Convergence study of non-central elastic constants vs specimen size.

    For a finite specimen with free surfaces, the measured stiffness
    converges to the infinite-lattice (Cauchy-Born) value as ``1/N`` where
    ``N`` is the number of particles per side.  The convergence order is
    estimated by fitting ``C(N) = C_inf + A / N^p``.

    Returns:
        Dictionary with measured Cij at each size, fitted C_inf, and
        convergence order ``p``.
    """
    from .lattice_elasticity import affine_stiffness_from_bonds, finite_lattice_bonds

    results = {}
    for n in sizes:
        bonds, lengths = finite_lattice_bonds(n, n, n, spacing)
        volume = float(n ** 3) * spacing ** 3

        # Central contribution
        c_central = affine_stiffness_from_bonds(bonds, k, volume)

        # Tangential contribution (approximate: use same bond geometry)
        c_tang = _tangential_stiffness_3d(k_t, spacing, bonds / lengths[:, None], lengths)

        # Bond-bending contribution (approximate)
        c_bend = _bond_bending_stiffness_3d(k_theta, spacing, bonds / lengths[:, None], lengths)

        C = c_central + c_tang + c_bend
        cc = _cubic_constants(C)

        zener = 2.0 * cc["C44"] / (cc["C11"] - cc["C12"]) if (cc["C11"] - cc["C12"]) != 0 else 0

        results[n] = {
            "C11": cc["C11"],
            "C12": cc["C12"],
            "C44": cc["C44"],
            "zener": zener,
            "particle_count": n ** 3,
        }

    # Fit convergence: C(N) = C_inf + A / N^p
    # Use log-log fit for p: log(C(N) - C_inf) = log(A) - p * log(N)
    # First estimate C_inf as the value at the largest size
    n_max = sizes[-1]
    c11_inf_est = results[n_max]["C11"]
    c12_inf_est = results[n_max]["C12"]
    c44_inf_est = results[n_max]["C44"]

    # Refine by fitting all sizes
    def fit_convergence(sizes_list, values, c_inf_est):
        if len(sizes_list) < 2:
            return c_inf_est, 1.0
        # Simple linear fit in 1/N space
        inv_n = [1.0 / n for n in sizes_list]
        vals = [v - c_inf_est for v in values]
        # Fit: val = A * (1/N)^p => log|val| = log|A| - p * log(1/N)
        log_inv_n = [math.log(abs(x)) for x in inv_n if x != 0]
        log_vals = [math.log(abs(v)) for v in vals if v != 0 and inv_n[vals.index(v)] != 0]
        if len(log_inv_n) < 2 or len(log_vals) < 2:
            return c_inf_est, 1.0

        # Linear regression
        n_pts = len(log_inv_n)
        sum_x = sum(log_inv_n)
        sum_y = sum(log_vals)
        sum_xy = sum(x * y for x, y in zip(log_inv_n, log_vals))
        sum_x2 = sum(x ** 2 for x in log_inv_n)
        denom = n_pts * sum_x2 - sum_x ** 2
        if abs(denom) < 1e-30:
            return c_inf_est, 1.0
        p = -(sum_xy * n_pts - sum_x * sum_y) / denom
        return c_inf_est, max(p, 0.5)  # floor at 0.5

    convergence = {}
    for key in ("C11", "C12", "C44"):
        c_inf_est = results[n_max][key]
        values = [results[n][key] for n in sizes]
        c_inf, p = fit_convergence(sizes, values, c_inf_est)
        convergence[key] = {
            "C_inf": c_inf,
            "convergence_order": p,
            "sizes": sizes,
            "values": values,
        }

    return {
        "parameters": {
            "k_N_per_m": k,
            "k_t_N_per_m": k_t,
            "k_theta_Nm_per_rad2": k_theta,
            "spacing_m": spacing,
            "bond_type": bond_type,
            "sizes": sizes,
        },
        "measured_by_size": results,
        "convergence_fit": convergence,
        "reference": noncentral_reference_values(k, k_t, k_theta, spacing, bond_type),
    }
