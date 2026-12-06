"""Rigid-body rotation must reach the geometry in ``PolyhedronDEMSystem.step``.

Regression tests for the m30488 solver fix (benchmark
DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD, gate G4).

Defect (recorded in the m30455 round): ``step()`` integrated ``omega`` but
only *translated* the shape vertices, so a free block could spin its state
vector while its geometry stayed frozen.  Consequences:

* tipping was not a representable mode -- a block whose centre of mass left
  the support polygon never rotated, it just slid at ``atan(mu)``;
* the pitch / centre-of-pressure feedback of the multi-point wall law was
  cut off (the G2 creep residual).

The fix applies the exact Rodrigues rotation ``exp([omega]_x dt)`` about the
shape centroid to the vertices (Polytope) / orientation (Box) each step.

These tests measure the block's *height axis* as the largest-eigenvalue
eigenvector of the vertex covariance (robust to vertex ordering, unlike a
face-index axis).  A tall block (``h > a``) has a well-defined height axis.

* ``test_free_block_tips_when_com_leaves_support`` -- FAILS before the fix
  (geometry frozen, tilt stays 0), PASSES after.
* ``test_block_below_tipping_angle_stays_put`` -- control: below the
  analytic tipping angle the height axis must not move (no spurious
  over-rotation introduced by the fix).
* ``test_rotation_locked_control_does_not_rotate`` -- control: a
  rotation-locked particle (huge inertia) keeps its geometry frozen.
* ``test_vertex_distances_preserved`` -- rigidity: the rotation must be an
  isometry (pairwise vertex distances preserved to machine precision).
"""
from __future__ import annotations

import math

import numpy as np

from tensordem.friction_polyhedron import (
    FrictionPolyhedronConfig,
    PolyhedronDEMSystem,
    PolyhedronParticle,
)
from tensordem.friction_polyhedron_real_verification import (
    _rotation_y,
    incline_basis,
)

G = 9.81
# Tall block: half-width a, half-height h (h > a so the height axis is the
# largest-eigenvalue eigenvector of the vertex covariance).
A = 2.0e-3
H = 6.0e-3
# Analytic tipping angle: tan(theta_tip) = a / h.
THETA_TIP_DEG = math.degrees(math.atan(A / H))  # 18.43 deg


def _block_on_incline(theta_deg: float, mu: float, locked: bool,
                      multi: bool = True):
    """Tall block face-parallel to an incline, 100 nm above the plane."""
    normal, _ = incline_basis(theta_deg)
    rot = _rotation_y(theta_deg)
    local = np.array([[sx * A, sy * A, sz * H]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                     dtype=np.float64)
    center = normal * (H + 1.0e-7)
    verts = local @ rot.T + center
    cfg = FrictionPolyhedronConfig(k_n=1.0e5, gamma_n=20.0, k_t=1.0e5,
                                   mu=mu, mu_r=0.0, k_r=1.0e3, density=1500.0,
                                   wall_multi_point=multi)
    particle = PolyhedronParticle.from_polytope(verts, density=1500.0,
                                                position=center)
    if locked:
        particle.inertia = np.eye(3) * 1.0e12
        particle.omega = np.zeros(3)
    system = PolyhedronDEMSystem([particle], cfg,
                                 gravity=np.array([0.0, 0.0, -G]))
    system.add_wall(normal, 0.0)
    return system, particle, verts


def _height_axis(verts: np.ndarray) -> np.ndarray:
    """Height axis = largest-eigenvalue eigenvector of the vertex covariance."""
    c = verts.mean(axis=0)
    cov = (verts - c).T @ (verts - c) / len(verts)
    w, V = np.linalg.eigh(cov)
    axis = V[:, int(np.argmax(w))]
    return axis / np.linalg.norm(axis)


def _tilt_deg(verts0: np.ndarray, verts: np.ndarray) -> float:
    """Angle between the initial and current height axes (deg)."""
    a0 = _height_axis(verts0)
    a1 = _height_axis(verts)
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(a0, a1))))))


def test_free_block_tips_when_com_leaves_support():
    """Above the tipping angle the geometry must actually rotate.

    FAILS before the m30488 fix (vertices only translated -> tilt stays 0).
    """
    theta = 30.0  # > THETA_TIP_DEG = 18.43 deg, mu high enough not to slide first
    system, particle, verts0 = _block_on_incline(theta, mu=2.5, locked=False)
    for _ in range(int(round(0.04 / 1.0e-5))):
        system.step(1.0e-5)
    tilt = _tilt_deg(verts0, np.asarray(particle.shape.vertices))
    assert tilt > 5.0, (
        f"block did not tip: height-axis tilt {tilt:.3f} deg after 0.04 s "
        f"at {theta} deg (tipping angle {THETA_TIP_DEG:.2f} deg) -- the "
        f"integrated omega never reached the geometry (pre-fix the geometry "
        f"was frozen and the tilt stayed 0)")


def test_block_below_tipping_angle_stays_put():
    """Below the tipping angle the height axis must not move (control)."""
    theta = 10.0  # < THETA_TIP_DEG
    system, particle, verts0 = _block_on_incline(theta, mu=2.5, locked=False)
    for _ in range(int(round(0.04 / 1.0e-5))):
        system.step(1.0e-5)
    tilt = _tilt_deg(verts0, np.asarray(particle.shape.vertices))
    assert tilt < 1.0, f"spurious rotation below tipping angle: {tilt:.3f} deg"


def test_rotation_locked_control_does_not_rotate():
    """A rotation-locked particle keeps its geometry frozen (control)."""
    theta = 30.0
    system, particle, verts0 = _block_on_incline(theta, mu=2.5, locked=True)
    for _ in range(int(round(0.04 / 1.0e-5))):
        system.step(1.0e-5)
    tilt = _tilt_deg(verts0, np.asarray(particle.shape.vertices))
    assert tilt < 1.0e-3, f"locked particle rotated: {tilt:.3e} deg"


def test_vertex_distances_preserved():
    """The per-step rotation must be an isometry (rigid body)."""
    theta = 30.0
    system, particle, verts0 = _block_on_incline(theta, mu=2.5, locked=False)
    for _ in range(int(round(0.04 / 1.0e-5))):
        system.step(1.0e-5)
    v0 = np.asarray(verts0, dtype=np.float64)
    v1 = np.asarray(particle.shape.vertices, dtype=np.float64)
    d0 = np.linalg.norm(v0[:, None, :] - v0[None, :, :], axis=2)
    d1 = np.linalg.norm(v1[:, None, :] - v1[None, :, :], axis=2)
    rel = np.abs(d1 - d0) / np.maximum(d0, 1.0e-30)
    assert rel.max() < 1.0e-9, (
        f"vertex distances changed by {rel.max():.3e} (relative) -- the "
        f"per-step map is not a rigid rotation")
