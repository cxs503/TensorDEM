"""Regression test: per-particle submerged-volume device of RigidHeaveFloe.

The discrete DEM submerged-volume device (``submerged_volume_particles``) must
reproduce the Archimedes freeboard ``f = (1 - rho_i/rho_w) * t`` for a rigid
circular ice disk (R = 1 m, t = 0.2 m) across the density-ratio sweep
[0.7, 0.8, 0.9, 0.95] (benchmark DEM-ICE-FLOE-FREEBOARD-DENSITY-SWEEP).

Before the fix the legacy sphere-cap cluster was used: its touching-sphere
packing fills only ~52-56 % of the cylinder and, after the uniform volume
correction, gives the wrong waterplane stiffness and a layer-aligned
staircase, so the freeboard was 24-47 % too small.  The finite-volume *cell*
device (each locked particle owns a prismatic material cell clipped to the
disk) is tested here.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from TensorDEM.core.engine import DEMEngine  # noqa: E402
from TensorDEM.models.floe_buoyancy import RigidHeaveFloe  # noqa: E402

G = 9.81
RHO_W = 1025.0
R = 1.0
T = 0.2
RATIOS = [0.7, 0.8, 0.9, 0.95]


def _make_floe(ratio, n_particles=500, volume_model="cell"):
    engine = DEMEngine(dt=1e-5, damping=0.5, gravity=-G,
                       k_n_override=1e8, mu=0.5)
    return RigidHeaveFloe(engine=engine, R=R, h=T, density=ratio * RHO_W,
                          water_density=RHO_W, water_level=0.0,
                          n_particles=n_particles,
                          volume_model=volume_model)


def _equilibrium(floe, ratio):
    """Bisection on the discrete net force (m*g = rho_i * V_cyl * g)."""
    target = ratio * floe.volume
    lo, hi = -T, T
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if floe.submerged_volume_particles(mid) - target > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("ratio", RATIOS)
def test_discrete_freeboard_matches_archimedes(ratio):
    floe = _make_floe(ratio)
    y_eq = _equilibrium(floe, ratio)
    fb_frac = (y_eq + 0.5 * T) / T
    fb_ref = 1.0 - ratio
    rel = abs(fb_frac - fb_ref) / fb_ref
    # case gate is 5 %; the cell partition is exact for a prism
    assert rel < 1e-4, (f"ratio={ratio}: freeboard_fraction={fb_frac:.6f} "
                        f"ref={fb_ref:.6f} rel_err={rel:.4f}")


def test_cell_partition_conserves_volume_and_waterplane():
    floe = _make_floe(0.9)
    assert floe.volume_model == "cell"
    # cell volumes add up to the cylinder volume (no correction factor)
    assert floe._V_particles_total == pytest.approx(floe.volume, rel=1e-8)
    assert floe._volume_correction == pytest.approx(1.0, rel=1e-8)
    # per-layer clipped cell areas recover the disk waterplane area
    a_layer = sum(floe._cell_areas) / floe._n_layers
    assert a_layer == pytest.approx(np.pi * R * R, rel=1e-8)
    # layers partition the thickness and the cluster is centred on y = 0
    ys = np.asarray(floe._y_offsets)
    vols = np.asarray(floe._particle_volumes)
    assert ys.min() == pytest.approx(-0.5 * T + 0.5 * floe._cell_dy, rel=1e-12)
    assert ys.max() == pytest.approx(0.5 * T - 0.5 * floe._cell_dy, rel=1e-12)
    assert float(np.dot(ys, vols) / vols.sum()) == pytest.approx(0.0, abs=1e-12)


def test_discrete_waterplane_stiffness_equals_disk_area():
    floe = _make_floe(0.9)
    h = 1e-4
    for y in [-0.085, -0.05, 0.0, 0.05, 0.085]:
        slope = (floe.submerged_volume_particles(y - h)
                 - floe.submerged_volume_particles(y + h)) / (2.0 * h)
        assert slope == pytest.approx(np.pi * R * R, rel=1e-6), (
            f"y={y}: dV_sub/dy={slope:.6f} vs pi R^2={np.pi * R * R:.6f}")


def test_cell_device_beats_sphere_cap_at_n500():
    ratio = 0.9
    fb_ref = (1.0 - ratio) * T
    errs = {}
    for model in ("cell", "sphere_cap"):
        floe = _make_floe(ratio, volume_model=model)
        y_eq = _equilibrium(floe, ratio)
        errs[model] = abs((y_eq + 0.5 * T) - fb_ref) / fb_ref
    assert errs["cell"] < 0.05
    assert errs["cell"] < errs["sphere_cap"]
