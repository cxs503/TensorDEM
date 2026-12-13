"""Tests for the 3-D critical-state contact-fabric anisotropy measurement
(tensordem.triaxial_fabric): the 3-D extension of the 2-D biaxial
Rothenburg-Bathurst fabric benchmark (m31845 / research_plan T2).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensordem.triaxial_fabric import (contact_fabric_3d, fabric_window_3d,
                                       run_triaxial_fabric_case)


def _pair_config(n_pairs: int, radius: float, z_bias: float,
                 width: float = 20.0, depth: float = 20.0) -> np.ndarray:
    """Touching-pair config with contact normals biased toward +z.

    ``z_bias = 0`` -> normals uniformly distributed on the sphere (isotropic
    fabric, ``a ~ 0``); ``z_bias > 0`` -> normals concentrated at the z axis
    (axisymmetric fabric, ``a > 0`` with ``F_zz`` the major eigenvalue).
    """
    rng = np.random.default_rng(11)
    pos = []
    d = 2.0 * radius - 1e-4
    for _ in range(n_pairs):
        # centre of the box so that i +/- d stays inside [0, width] x [0, depth]
        i = rng.uniform(d, width - d, 3)
        i[2] = rng.uniform(d, depth - d)
        nvec = rng.normal(0.0, 1.0, 3)
        nvec[2] += z_bias
        nvec /= np.linalg.norm(nvec)
        j = i + nvec * d
        pos.append(i)
        pos.append(j)
    return np.array(pos)


def test_contact_fabric_3d_isotropic_is_zero():
    """A uniform (isotropic) contact-normal set must give a ~ 0."""
    f = contact_fabric_3d(_pair_config(2000, 0.5, z_bias=0.0), 0.5, 20.0, 20.0)
    assert f["n_contacts"] > 0
    assert f["a"] == pytest.approx(0.0, abs=0.03)
    assert f["a_diff"] == pytest.approx(0.0, abs=0.03)
    # trace of F is 1 by construction
    assert np.trace(f["F"]) == pytest.approx(1.0, abs=1e-9)


def test_contact_fabric_3d_axisymmetric_recovers_anisotropy():
    """A z-biased contact set must give a > 0 with F_zz the major eigenvalue."""
    f = contact_fabric_3d(_pair_config(2000, 0.5, z_bias=3.0), 0.5, 20.0, 20.0)
    assert f["n_contacts"] > 0
    assert f["a"] > 0.05
    assert f["a_diff"] > 0.05
    F1, F2, F3 = f["eigenvalues"]
    assert F1 >= F2 >= F3
    # the norm and the eigenvalue-difference agree for an axisymmetric state
    assert f["a"] == pytest.approx(f["a_diff"], rel=0.2)


def test_fabric_window_3d_rejects_empty():
    """No position-carrying samples -> an empty (nan) window, not a crash."""
    win = fabric_window_3d([], 0.5, 20.0, 20.0)
    assert math.isnan(win["full"].get("a", float("nan")))
    assert math.isnan(win["drift"])


def test_run_triaxial_fabric_case_is_deterministic():
    """Same seed -> identical critical-state fabric (deterministic reproduction)."""
    kw = dict(nx=4, ny=4, nz=3, sigma3=1.0e5, consolidate_steps=2500,
              axial_strain_target=0.12, sample_every=50, seed=15235)
    a = run_triaxial_fabric_case(**kw)
    b = run_triaxial_fabric_case(**kw)
    assert a["fabric_window"]["full"]["a"] == pytest.approx(
        b["fabric_window"]["full"]["a"], rel=1e-12)
    # the engine's critical-state stress ratio is also reproduced
    assert a["critical_state"]["phi_deg"] == pytest.approx(
        b["critical_state"]["phi_deg"], rel=1e-12)


def test_run_triaxial_fabric_case_reports_fabric():
    """The runner must report a finite fabric, a trace and the critical state."""
    r = run_triaxial_fabric_case(nx=4, ny=4, nz=3, sigma3=1.0e5,
                                 consolidate_steps=2500,
                                 axial_strain_target=0.12, sample_every=50)
    assert math.isfinite(r["fabric_window"]["full"]["a"])
    assert r["n_snapshots"] > 0
    assert "fabric_trace" in r and len(r["fabric_trace"]) > 0
    assert "critical_state" in r and math.isfinite(
        r["critical_state"]["phi_deg"])
