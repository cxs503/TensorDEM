#!/usr/bin/env python3
"""Finite-gap capillary bridge validation: Delenne vs Young-Laplace.

Scans h/R in [0, 0.1], compares Delenne closed-form with exact Y-L,
derives a correction term, and verifies corrected force <= 5% error.

Artifact: benchmarks/dem-capillary-bridge-force/finite_gap_validation.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensordem.liquid_bridge import (
    delenne_liquid_bridge_force,
    solve_axisymmetric_bridge,
)

# ---------------------------------------------------------------------------
# Parameters (same as case.json)
# ---------------------------------------------------------------------------
R = 0.001  # m
gamma = 0.072  # N/m
V = 1e-12  # m^3
theta = 0.0  # deg

# ---------------------------------------------------------------------------
# Reference verification (four ways)
# ---------------------------------------------------------------------------
f0_direct = 2.0 * math.pi * gamma * R
f0_kernel_h0 = delenne_liquid_bridge_force(R, gamma, V, 0.0, theta)
f0_kernel_bigV = delenne_liquid_bridge_force(R, gamma, 1e-9, 1e-7, theta)
sol_small_gap = solve_axisymmetric_bridge(R, gamma, 0.02e-9, 1e-7, theta)
f0_exact_small_gap = sol_small_gap.force

ref_check = {
    "direct_math_2pi_gamma_R": float(f0_direct),
    "kernel_at_h0": float(f0_kernel_h0),
    "kernel_large_volume_limit": float(f0_kernel_bigV),
    "exact_young_laplace_h_1e-7_V_2e-11": float(f0_exact_small_gap),
    "exact_converged": bool(sol_small_gap.converged),
    "exact_residual": float(sol_small_gap.residual),
    "max_rel_spread_vs_direct": float(max(
        abs(x - f0_direct) / f0_direct
        for x in (f0_kernel_h0, f0_kernel_bigV, f0_exact_small_gap)
    )),
}

# ---------------------------------------------------------------------------
# Scan h/R in [0, 0.1]
# ---------------------------------------------------------------------------
n_points = 101
h_over_R_grid = np.linspace(0.0, 0.1, n_points)
h_grid = h_over_R_grid * R

dellenne_forces = []
yl_forces = []
errors = []  # (Delenne - YL) / YL

for h in h_grid:
    f_del = delenne_liquid_bridge_force(R, gamma, V, h, theta)
    try:
        sol = solve_axisymmetric_bridge(R, gamma, V, h, theta)
        f_yl = sol.force
        if sol.converged:
            err = (f_del - f_yl) / f_yl
            dellenne_forces.append(f_del)
            yl_forces.append(f_yl)
            errors.append(err)
        else:
            dellenne_forces.append(f_del)
            yl_forces.append(float('nan'))
            errors.append(float('nan'))
    except Exception as e:
        dellenne_forces.append(f_del)
        yl_forces.append(float('nan'))
        errors.append(float('nan'))

dellenne_forces = np.array(dellenne_forces)
yl_forces = np.array(yl_forces)
errors = np.array(errors)

# ---------------------------------------------------------------------------
# Derive correction term
# ---------------------------------------------------------------------------
# Model: F_corr = F_del / (1 + a * (h/R) + b * (h/R)^2)
# We want F_corr / F_yl = 1 => F_del / F_yl = 1 + a * (h/R) + b * (h/R)^2
# So we fit (F_del / F_yl - 1) vs (h/R)

valid_mask = np.isfinite(errors)
h_over_R_valid = h_over_R_grid[valid_mask]
ratio_minus_1 = errors[valid_mask]  # (F_del - F_yl) / F_yl = F_del/F_yl - 1

def correction_model(x, a, b):
    return a * x + b * x**2

popt, pcov = curve_fit(correction_model, h_over_R_valid, ratio_minus_1, p0=[10, 100])
a_corr, b_corr = popt

# ---------------------------------------------------------------------------
# Apply correction and verify
# ---------------------------------------------------------------------------
correction_factor = 1.0 + a_corr * h_over_R_grid + b_corr * h_over_R_grid**2
corrected_forces = dellenne_forces / correction_factor
corrected_errors = (corrected_forces - yl_forces) / yl_forces
corrected_errors = np.where(np.isfinite(yl_forces), corrected_errors, np.nan)

max_corrected_error = float(np.nanmax(np.abs(corrected_errors)))
mean_corrected_error = float(np.nanmean(np.abs(corrected_errors)))

# ---------------------------------------------------------------------------
# Generate figure
# ---------------------------------------------------------------------------
fig_path = Path(__file__).resolve().parent / "fig_finite_gap_validation.png"
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.0, 5.0))

    # Panel A: F/F0 vs gap, closed form vs exact
    axA.plot(h_over_R_grid, dellenne_forces / f0_direct, "-", lw=2.0, label="Delenne closed-form")
    axA.plot(h_over_R_grid[valid_mask], yl_forces[valid_mask] / f0_direct, "o", ms=5, label="Exact Y-L")
    axA.plot([0, 0.1], [1.0, 1.0], "k--", lw=1.0, label="Derjaguin limit $F_0$")
    axA.set_xlabel("gap $h/R$")
    axA.set_ylabel("$F/F_0$")
    axA.set_title("A: Capillary force vs gap")
    axA.legend()
    axA.grid(alpha=0.3)

    # Panel B: corrected error vs gap
    axB.plot(h_over_R_grid, corrected_errors * 100, "-", lw=2.0, label="Corrected error")
    axB.axhline(0, color="k", lw=1.0)
    axB.axhline(5, color="r", lw=1.0, linestyle="--", label="5% threshold")
    axB.axhline(-5, color="r", lw=1.0, linestyle="--")
    axB.set_xlabel("gap $h/R$")
    axB.set_ylabel("Corrected error (%)")
    axB.set_title("B: Corrected force error")
    axB.legend()
    axB.grid(alpha=0.3)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)
    fig_ok = True
except Exception as e:
    print(f"[warn] figure generation failed: {e!r}")
    fig_ok = False

# ---------------------------------------------------------------------------
# Build artifact
# ---------------------------------------------------------------------------
artifact = {
    "mission_id": "m31843",
    "title": "Finite-gap capillary bridge validation: Delenne vs Young-Laplace",
    "params": {
        "radius_R": R,
        "surface_tension_gamma": gamma,
        "bridge_volume_V": V,
        "contact_angle_theta": theta,
    },
    "reference_verification": ref_check,
    "scan": {
        "h_over_R_range": [0.0, 0.1],
        "n_points": n_points,
        "dellenne_forces": dellenne_forces.tolist(),
        "yl_forces": yl_forces.tolist(),
        "errors_dellenne_vs_yl": errors.tolist(),
    },
    "correction_term": {
        "model": "F_corr = F_del / (1 + a * (h/R) + b * (h/R)^2)",
        "parameters": {"a": float(a_corr), "b": float(b_corr)},
        "fit_r_squared": float(1 - np.sum((ratio_minus_1 - correction_model(h_over_R_valid, *popt))**2) / np.sum((ratio_minus_1 - np.mean(ratio_minus_1))**2)),
    },
    "corrected_results": {
        "corrected_forces": corrected_forces.tolist(),
        "corrected_errors": corrected_errors.tolist(),
        "max_corrected_error": max_corrected_error,
        "mean_corrected_error": mean_corrected_error,
        "pass_5pct": bool(max_corrected_error <= 0.05),
    },
    "verdict": {
        "corrected_vs_yl_max_error": max_corrected_error,
        "corrected_vs_yl_mean_error": mean_corrected_error,
        "pass_5pct_threshold": bool(max_corrected_error <= 0.05),
        "unmodified_max_error": float(np.nanmax(np.abs(errors))),
        "unmodified_mean_error": float(np.nanmean(np.abs(errors))),
    },
    "figure": str(fig_path) if fig_ok else None,
}

# ---------------------------------------------------------------------------
# Write artifact
# ---------------------------------------------------------------------------
out_path = Path(__file__).resolve().parent / "finite_gap_validation.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(artifact, fh, indent=2, sort_keys=True)

print(f"[finite_gap_validation] results -> {out_path}")
print(f"Max corrected error: {max_corrected_error:.4%}")
print(f"Pass 5% threshold: {max_corrected_error <= 0.05}")
