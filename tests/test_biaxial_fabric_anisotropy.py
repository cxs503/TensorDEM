"""Regression tests for the critical-state contact-fabric anisotropy benchmark.

These tests pin down the round-2 (m31325) fix of DEM-FABRIC-ANISOTROPY-CRIT:
the round-1 (m31291) plane-shear apparatus measured the fabric anisotropy in
the *shear* axes, where the steady-state fabric principal axes are rotated
~45 deg away, so the shear-axis anisotropy cancels to ~0 (a = -0.0128) and
even the frame-invariant principal-axis anisotropy (0.16) sat below the
Rothenburg-Bathurst band.  The fix switches to a biaxial compression cell in
which the loading axes coincide with the principal stress axes, so the
loading-frame anisotropy *is* the frame-invariant quantity R&B report.

The tests therefore assert the two properties that distinguish the fixed
apparatus from the broken one:

1. **frame consistency** -- in the biaxial loading frame the off-diagonal
   fabric component is negligible, so the loading-frame anisotropy equals the
   frame-invariant principal-axis anisotropy (``a == a_principal``);
2. **critical-state level** -- a biaxial specimen driven to the critical state
   carries a deviatoric fabric anisotropy inside the R&B 2-D band 0.2-0.3.

The synthetic tests (1) are fast and deterministic; the DEM test (2) runs a
small biaxial cell and is the direct before/after regression (it fails against
the round-1 shear measurement, which returned a ~ 0).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensordem.biaxial_fabric import contact_fabric, run_biaxial_fabric_case


# ---------------------------------------------------------------------------
# synthetic operator tests (fast, deterministic)
# ---------------------------------------------------------------------------
def _chain(n_axial: int, n_lateral: int) -> np.ndarray:
    """Two orthogonal contact chains: n_axial along y (direction 1), n_lateral
    along x (direction 2).  No coincident points, unit spacing, radius 0.5 so
    consecutive discs touch exactly."""
    pos = [[0.0, k * 1.0] for k in range(n_axial)]
    pos += [[k * 1.0, 0.0] for k in range(1, n_lateral + 1)]
    return np.array(pos)


def test_contact_fabric_anisotropy_recovery():
    """A 5:3 axial:lateral contact mix must give a = (5-3)/(5+3) = 0.25."""
    f = contact_fabric(_chain(500, 300), 0.5)
    assert f["n_contacts"] > 0
    assert abs(f["a"] - 0.25) < 0.02
    assert abs(f["F_12"]) < 1e-9          # axes aligned -> no off-diagonal
    assert f["F_11"] > f["F_22"]          # major axis = axial (direction 1)


def test_contact_fabric_isotropic():
    """An 8-fold symmetric contact set is isotropic: a = 0."""
    ang = np.deg2rad(np.arange(0, 360, 45))
    pos = np.vstack([np.array([0.0, 0.0]),
                     np.column_stack([np.cos(ang), np.sin(ang)])])
    f = contact_fabric(pos, 0.5)
    assert abs(f["a"]) < 1e-9
    assert abs(f["F_11"] - 0.5) < 1e-9
    assert abs(f["F_22"] - 0.5) < 1e-9


def test_biaxial_frame_consistency():
    """In the biaxial loading frame (contacts aligned with the axes) the
    loading-frame anisotropy equals the frame-invariant principal-axis
    anisotropy -- the property the round-1 shear apparatus violated."""
    f = contact_fabric(_chain(500, 300), 0.5)
    tr = f["F_11"] + f["F_22"]
    a_principal = math.hypot(f["F_11"] - f["F_22"], 2.0 * f["F_12"]) / tr
    assert abs(f["a"] - a_principal) < 1e-9


def test_shear_frame_mismatch_is_the_round1_defect():
    """A fabric whose principal axes are rotated 45 deg from the loading axes
    (the steady state of plane shear) has a_loading ~ 0 while a_principal > 0:
    this is exactly the round-1 defect, and it is what the biaxial apparatus
    removes.  Guards against regressing to a shear-axis measurement."""
    ang = np.deg2rad(45.0)
    c, s = math.cos(ang), math.sin(ang)
    # anisotropic fabric (5:3) rotated by 45 deg about the loading frame
    base = _chain(500, 300)
    rot = np.array([[c, -s], [s, c]])
    pos = base @ rot.T
    f = contact_fabric(pos, 0.5)
    tr = f["F_11"] + f["F_22"]
    a_principal = math.hypot(f["F_11"] - f["F_22"], 2.0 * f["F_12"]) / tr
    # loading-frame anisotropy cancels (|a| small) but the invariant is large
    assert abs(f["a"]) < 0.05
    assert a_principal > 0.15
    # and the two disagree -- the frame mismatch signature
    assert abs(f["a"] - a_principal) > 0.10


# ---------------------------------------------------------------------------
# DEM regression test (the direct before/after)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_biaxial_critical_state_anisotropy_in_band():
    """A small biaxial (isochoric) specimen driven to the critical state must
    carry a loading-frame fabric anisotropy inside the R&B 2-D band and be
    frame-consistent.  Against the round-1 shear measurement this returned
    a ~ 0 (FAIL); against the fixed biaxial apparatus it is in-band (PASS)."""
    res = run_biaxial_fabric_case(
        columns=12, rows=12, radius=0.75,
        confining_stress=100.0e3, strain_rate=0.05, strain_target=0.25,
        consolidation_steps=1500, snapshot_strain=0.02,
        servo_gain=3.0e-4, servo_velocity_limit=2.0, wall_friction=0.0,
        friction_coefficient=0.5, seed=20261210, min_strain=0.15,
        lateral_control="isochoric", lattice_spacing_factor=1.10,
    )
    full = res["fabric_window"]["full"]
    a = full["a"]
    a_principal = full["a_principal"]
    assert np.isfinite(a)
    # in the R&B band (with a small margin for the reduced specimen size)
    assert 0.15 <= a <= 0.35, f"a={a} outside [0.15, 0.35]"
    # frame consistent: loading axes are the principal axes
    assert abs(a - a_principal) / max(abs(a_principal), 1e-12) < 0.25
