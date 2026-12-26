"""Regression test for DEM-CHUTE-FLOW-BAGNOLD (m35364, R3).

Verifies that the Lees-Edwards homogeneous plane-shear apparatus
(tensordem.elastic_limit_shear) reproduces the Bagnold scaling
n = d ln(tau) / d ln(gamma_dot) ~ 2.0 in the inertial (kinetic-dominated)
regime, using the validated configuration from DEM-SHEAR-CAMPBELL-R1-STRICT
(m34899, PASS).

Before the R3 fix (m35364), the case used an inclined chute (25-45 deg) which
only produced gamma_dot = 0.63-2.90 1/s, far below the Bagnold inertial
regime, giving n ~ 0.2 (FAIL).  After the fix, the case uses the Lees-Edwards
apparatus with a dilute configuration (phi=0.05) and a low shear-rate sweep
(1-64 1/s), giving n ~ 1.75 (PASS, within 15% of 2.0).

This test runs a minimal 3-point sweep (gdot = 1, 2, 4) and checks that the
Bagnold exponent is within 15% of 2.0.  It takes ~5 seconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure the local src is on the path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import (  # noqa: E402
    ElasticLimitShearCase,
    build_configuration,
    simulate_plane_shear,
)

# Validated configuration (from DEM-SHEAR-CAMPBELL-R1-STRICT, m34899)
N_PARTICLES = 400
SOLID_FRACTION = 0.05
KN = 10000.0
MU = 0.5
RESTITUTION = 0.7
SEED = 20261112
STRAIN_TOTAL = 1.4
STRAIN_FROM = 0.7
MAX_OVERLAP_GATE = 0.05
REF_N = 2.0
REL_TOL = 0.15


def _run_point(gdot: float) -> dict:
    case = ElasticLimitShearCase(
        n_particles=N_PARTICLES,
        solid_fraction=SOLID_FRACTION,
        size_ratio=1.4,
        kn=KN,
        kt_ratio=0.5,
        restitution=RESTITUTION,
        friction=MU,
        contact_model="linear",
        density=1.0,
        small_diameter=1.0,
        shear_rate=gdot,
        strain_total=STRAIN_TOTAL,
        strain_average_from=STRAIN_FROM,
        dt_factor=0.02,
        seed=SEED,
        allow_dilute=True,
        max_overlap_gate=MAX_OVERLAP_GATE,
    )
    cfg = build_configuration(case)
    out = simulate_plane_shear(case, cfg, verbose=False)
    return {
        "gamma_dot": gdot,
        "tau": out["tau"],
        "gates_all": out["gates"]["all"],
        "kinetic_stress_share": out["kinetic_stress_share"],
        "max_overlap_ratio": out["max_overlap_ratio"],
    }


def test_bagnold_exponent_inertial_regime():
    """The Bagnold exponent n = d ln(tau)/d ln(gdot) must be ~2.0 (within 15%)."""
    points = [_run_point(g) for g in (1.0, 2.0, 4.0)]
    gated = [p for p in points if p["gates_all"]]
    assert len(gated) >= 3, (
        f"expected >= 3 gated points, got {len(gated)}: "
        f"{[(p['gamma_dot'], p['gates_all']) for p in points]}"
    )
    g = np.array([p["gamma_dot"] for p in gated])
    t = np.array([p["tau"] for p in gated])
    n, _ = np.polyfit(np.log(g), np.log(t), 1)
    rel_err = abs(n - REF_N) / REF_N
    assert rel_err <= REL_TOL, (
        f"Bagnold exponent n={n:.4f} is {rel_err:.1%} from ref {REF_N}, "
        f"exceeds tolerance {REL_TOL:.0%}"
    )


def test_kinetic_dominance_in_gated_points():
    """Gated points must be kinetic-dominated (kinetic_share >= 0.5)."""
    points = [_run_point(g) for g in (1.0, 2.0, 4.0)]
    gated = [p for p in points if p["gates_all"]]
    assert len(gated) >= 3, f"expected >= 3 gated points, got {len(gated)}"
    for p in gated:
        assert p["kinetic_stress_share"] >= 0.5, (
            f"gated point gdot={p['gamma_dot']} has kinetic_share="
            f"{p['kinetic_stress_share']:.3f} < 0.5"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
