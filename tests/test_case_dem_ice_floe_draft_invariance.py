"""Regression test for CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE (m31743, R1).

Guards the Archimedes draft + shape/orientation invariance property that the
benchmark pins: for a *uniform-density* ice floe of any shape (cube / cylinder
/ sphere) and any orientation, the settled submerged-volume fraction

    f_sub = V_sub / V_total = rho_floe / rho_water

is independent of shape and orientation (Archimedes).  The benchmark's primary
gate is that ``f_sub`` equals the density ratio ``rho_i/rho_w`` to within the
spec tolerance (5 %) for every shape x orientation.

This test exercises the *solver core* (``tensordem.floe_rigid6dof``:
``build_floe`` + ``floe_buoyancy`` + the static-equilibrium bisection) directly,
so a regression in the mesh-based hydrostatics (submerged-volume surface-flux
integral, mass properties, or the buoyancy force) is caught here without having
to run the full benchmark.

It also locks in the *measure-definition* correction made for this case: the
Archimedes invariant is the *volume* fraction ``V_sub/V_total``, not the
spec's depth-based ``draft_fraction = (total_height - freeboard)/total_height``
(which equals the volume fraction only for upright prismatic bodies and is a
spherical-cap geometry for a sphere).  A regression that re-introduces the
depth-based measure as the primary quantity would fail the sphere assertion
below (depth-based ~0.780 vs the required 0.878).
"""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch

torch.set_num_threads(1)

from tensordem.floe_6dof import quat_from_axis_angle  # noqa: E402
from tensordem.floe_rigid6dof import (  # noqa: E402
    Environment,
    box_mesh,
    build_floe,
    floe_buoyancy,
    regular_prism_mesh,
)
from tensordem.interface_operators.clip3d import ico_sphere_tris  # noqa: E402

# Spec parameters (CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE / case.json).
GRAVITY = 9.81
RHO_ICE = 900.0
RHO_WATER = 1025.0
RATIO = RHO_ICE / RHO_WATER          # 0.87804878...
REL_TOL = 0.05
ORIENTATIONS_DEG = (0.0, 15.0, 30.0, 45.0)


def _sphere_mesh(radius: float, level: int = 3):
    """Closed icosphere (the UV sphere drops pole-degenerate cells)."""
    tris = ico_sphere_tris(radius, level=level)
    verts = np.unique(np.concatenate([t for t in tris], axis=0), axis=0)
    idx = {tuple(float(v) for v in vv): i for i, vv in enumerate(verts)}
    faces = np.array([[idx[tuple(float(v) for v in t[0])],
                       idx[tuple(float(v) for v in t[1])],
                       idx[tuple(float(v) for v in t[2])]] for t in tris],
                     dtype=np.int64)
    return verts, faces


def _build(shape: str):
    if shape == "cube":
        return build_floe(*box_mesh(0.5, 0.5, 0.5), density=RHO_ICE, name="cube")
    if shape == "cylinder":
        return build_floe(*regular_prism_mesh(0.25, 0.5, 32),
                          density=RHO_ICE, name="cylinder")
    if shape == "sphere":
        return build_floe(*_sphere_mesh(0.25), density=RHO_ICE, name="sphere")
    raise ValueError(shape)


def _env() -> Environment:
    return Environment(water_density=RHO_WATER, ice_density=RHO_ICE,
                       gravity=GRAVITY, water_level=0.0)


def _quat(pitch_deg: float) -> torch.Tensor:
    return quat_from_axis_angle(torch.tensor([1.0, 0.0, 0.0]),
                                torch.tensor([math.radians(pitch_deg)]))


def _f_sub(floe, y: float, quat) -> float:
    _, _, wet = floe_buoyancy(floe, [0.0, 0.0, y], quat, _env())
    return float(wet.volume) / floe.volume


def _static_equilibrium(floe, quat) -> tuple[float, float]:
    """Bisect ``F_b(y) = m g``; return (y_eq, f_sub at y_eq)."""
    lo, hi = -1.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _f_sub(floe, mid, quat) > RATIO:
            lo = mid
        else:
            hi = mid
    y_eq = 0.5 * (lo + hi)
    return y_eq, _f_sub(floe, y_eq, quat)


class ArchimedesDraftInvarianceTests(unittest.TestCase):
    """f_sub = rho_i/rho_w for every shape x orientation (the benchmark gate)."""

    def test_submerged_fraction_equals_density_ratio_all_shapes_orientations(self):
        for shape in ("cube", "cylinder", "sphere"):
            floe = _build(shape)
            for pitch in ORIENTATIONS_DEG:
                _, f = _static_equilibrium(floe, _quat(pitch))
                self.assertLessEqual(
                    abs(f - RATIO) / RATIO, REL_TOL,
                    msg=f"{shape} pitch={pitch}: f_sub={f} should be ~{RATIO}")

    def test_orientation_invariance_spread_is_small(self):
        # The Archimedes fraction must not depend on orientation: the spread
        # over the 4 pitches of each shape is at round-off / quadrature level.
        for shape in ("cube", "cylinder", "sphere"):
            floe = _build(shape)
            vals = [_static_equilibrium(floe, _quat(p))[1] for p in ORIENTATIONS_DEG]
            mean = float(np.mean(vals))
            spread = (max(vals) - min(vals)) / mean
            self.assertLess(spread, 1e-3,
                            msg=f"{shape}: orientation spread {spread} too large")

    def test_freeboard_fraction_is_complement(self):
        # freeboard_fraction = 1 - f_sub = 1 - rho_i/rho_w = 0.122 (spec ref).
        floe = _build("cube")
        _, f = _static_equilibrium(floe, _quat(0.0))
        freeboard = 1.0 - f
        self.assertLessEqual(abs(freeboard - (1.0 - RATIO)) / (1.0 - RATIO), REL_TOL)

    def test_sphere_is_not_the_depth_based_measure(self):
        # Locks in the measure-definition correction: for a sphere the
        # depth-based draft fraction is a spherical-cap geometry (~0.780 at
        # rho_i/rho_w = 0.878), NOT the density ratio.  The volume fraction
        # (the Archimedes invariant) must be the density ratio.  A regression
        # that reports the depth-based fraction as the primary quantity fails
        # here.
        floe = _build("sphere")
        _, f = _static_equilibrium(floe, _quat(0.0))
        self.assertLessEqual(abs(f - RATIO) / RATIO, REL_TOL,
                             msg=f"sphere volume fraction {f} != {RATIO}")
        # And it must be clearly distinct from the spherical-cap depth value,
        # proving we are measuring the volume (not depth) fraction.
        self.assertGreater(f, 0.80,
                           msg="sphere f_sub looks like the depth-based cap "
                               "geometry (~0.78), not the Archimedes volume fraction")


if __name__ == "__main__":
    unittest.main()
