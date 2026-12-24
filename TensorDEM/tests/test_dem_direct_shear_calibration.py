"""Regression test for DEM direct-shear inverse calibration (m34931).

Verifies that the calibrated macroscopic friction mu_macro matches the
GDR MiDi quasi-static target 0.38 within the pre-declared 10% tolerance,
using the corrected tangential spring parameters (kt_ratio=0.1,
tangential_damping_ratio=0.1).
"""
import json
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.join(_HERE, "..")
_SRC = os.path.join(_ROOT, "src")
if os.path.isdir(_SRC):
    sys.path.insert(0, _SRC)
else:
    _ROOT = os.path.join(_HERE, "..")
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from tensordem.shear_cell import ShearCellCase, simulate_shear_cell, prepare_bed  # noqa: E402

TARGET_MU_MACRO = 0.38
REL_TOL = 0.1
MU_P_TARGET = 0.4  # The ladder point that should hit the target


def build_case(mu_p: float) -> ShearCellCase:
    """Build the direct-shear cell case matching the benchmark run."""
    return ShearCellCase(
        radius=0.003,
        density=2500.0,
        mu=mu_p,
        mu_rolling=0.05,
        restitution=0.3,
        kn=1.5e4,
        kt_ratio=0.1,
        tangential_damping_ratio=0.1,
        dt=3.0e-5,
        gravity=9.81,
        box_width=0.045,
        box_depth=0.045,
        fill_height=0.030,
        packing_gap=0.02,
        jitter=0.01,
        seed=20261112,
        normal_stress=4000.0,
        settle_max_time=0.2,
        shear_strain_target=0.2,
    )


def test_mu_macro_within_tolerance():
    """mu_macro at mu_p=0.4 must be within 10% of the GDR MiDi target 0.38."""
    case = build_case(MU_P_TARGET)
    bed = prepare_bed(case)
    res = simulate_shear_cell(case, bed=bed)

    mu_macro = res["mu_macro"]
    rel_error = abs(mu_macro - TARGET_MU_MACRO) / TARGET_MU_MACRO

    assert res["valid"], f"Run invalid: {res.get('invalid_reason')}"
    assert rel_error <= REL_TOL, (
        f"mu_macro={mu_macro:.4f} at mu_p={MU_P_TARGET} has rel_error "
        f"{rel_error:.1%} > {REL_TOL:.0%} tolerance (target={TARGET_MU_MACRO})"
    )


def test_mu_macro_monotone_increasing_low_mu_p():
    """mu_macro should be non-decreasing for mu_p in [0.2, 0.4]."""
    mus = []
    for mu_p in [0.2, 0.3, 0.4]:
        case = build_case(mu_p)
        bed = prepare_bed(case)
        res = simulate_shear_cell(case, bed=bed)
        mus.append(res["mu_macro"])

    for i in range(len(mus) - 1):
        assert mus[i + 1] >= mus[i] - 1e-3, (
            f"mu_macro dropped from {mus[i]:.4f} (mu_p={[0.2,0.3,0.4][i]}) "
            f"to {mus[i+1]:.4f} (mu_p={[0.2,0.3,0.4][i+1]})"
        )
