"""Fast regression tests for the DEM-PLANE-SHEAR-MUI-3D benchmark case.

    PYTHONPATH=src pytest benchmarks/DEM-PLANE-SHEAR-MUI-3D/test_case.py -q

The heavy runs live on the cluster; these tests only check that the driver is
mechanically sound (no NaN, positive pressure, friction in a physical band,
the reference law's closed form) so that a broken driver cannot silently
produce a verdict.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402


def test_reference_law_closed_form():
    """The design sheet's ref 0.407 must follow from its own triple."""
    assert abs(R.mu_law(0.1) - 0.407) < 5e-4
    assert abs(R.mu_law(0.1) - (0.32 + 0.33 / 3.8)) < 1e-12
    # limits of the Jop form
    assert abs(R.mu_law(1e-9) - 0.32) < 1e-6
    assert R.mu_law(1e6) > 0.649


def test_initial_packing_has_no_overlap():
    pos, box = R.fcc_packing(400, 1.0e-3, 3.125e-3, 20261224)
    assert len(pos) == 400
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, 1.0)
    assert d.min() > 2.0e-3, d.min()      # no overlap in the initial state


def test_short_run_is_physical():
    """A tiny run must produce a finite, physical stress state."""
    r = R.simulate_point(0.2, n_particles=200, gamma_pre=0.05, gamma_meas=0.05,
                         spec_steps=50, min_pre_steps=400, log_every=25)
    for key in ("mu_bulk", "P_mean_Pa", "phi_mean", "Z_mean", "I_measured"):
        assert math.isfinite(r[key]), (key, r[key])
    assert r["P_mean_Pa"] > 0.0
    assert 0.0 < r["mu_bulk"] < 1.2          # shear stress has the flow direction
    assert 0.3 < r["phi_mean"] < 0.78
    assert r["n_steps"] == r["n_pre"] + r["n_meas"]
    assert all(math.isfinite(x) for x in r["series"]["mu"])


def test_shear_stress_sign_follows_the_flow():
    """Lees-Edwards v_x = gdot*y must give a positive tau = -sigma_xy."""
    r = R.simulate_point(0.5, n_particles=200, gamma_pre=0.05, gamma_meas=0.05,
                         spec_steps=50, min_pre_steps=300, log_every=25)
    assert r["mu_bulk"] > 0.0
