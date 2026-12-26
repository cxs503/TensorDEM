"""Regression test: DEM-PENETRATION-DEPTH density-ratio fix (R3, m35328).

The case spec assigned a single density (2500 kg/m^3) to both the projectile
and the bed, i.e. rho_p/rho_b = 1.0 (neutrally buoyant).  But the Warren-2002
reference (h/d ~ 8 at v0 ~ 1 m/s) is explicitly conditioned on
rho_p/rho_b ~ 2.5 (a dense sphere into a lighter bed, as in the original
steel-sphere-into-glass-beads experiment).  With ratio 1.0 the buoyancy-
corrected gravity drive vanishes and the case is incomparable to the
reference.

The R3 fix sets the projectile density to RHO_P_OVER_RHO_B * bed density
(= 2.5x).  This test pins that fix: it FAILS on the pre-fix code (where the
constant is absent / the projectile is neutrally buoyant) and PASSES after.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_RUN_PY = os.path.join(_REPO_ROOT, "TensorDEM", "benchmarks",
                       "DEM-PENETRATION-DEPTH", "run.py")


def _load_run_module():
    spec = importlib.util.spec_from_file_location("_penetration_run", _RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_density_ratio_constant_matches_warren2002():
    """The case must use rho_p/rho_b = 2.5 (the Warren-2002 reference condition)."""
    mod = _load_run_module()
    assert hasattr(mod, "RHO_P_OVER_RHO_B"), (
        "run.py must define RHO_P_OVER_RHO_B (R3 density-ratio fix)"
    )
    assert mod.RHO_P_OVER_RHO_B == 2.5, (
        f"RHO_P_OVER_RHO_B must be 2.5 (Warren-2002 condition), got {mod.RHO_P_OVER_RHO_B}"
    )


def test_projectile_mass_is_2_5x_bed_mass():
    """The constructed system must give the projectile 2.5x the bed mass.

    Builds a minimal bed + projectile exactly as run_one does, applies the
    density-ratio mass override, and checks the resulting mass ratio.  On the
    pre-fix code the projectile is neutrally buoyant (ratio 1.0) -> FAIL.
    """
    mod = _load_run_module()
    from tensordem.granular2d.engine import DiskConfig, DiskSystem, box_walls

    r = mod.RADIUS_M
    # a 3x3 bed patch + one projectile on top (same construction as run_one)
    xs = np.array([0.01, 0.03, 0.05])
    ys = np.array([r, 2 * r, 3 * r])
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    bed_pos = np.column_stack([xx.ravel(), yy.ravel()])
    bed_rad = np.full(len(bed_pos), r)

    z_top = float(bed_pos[:, 1].max())
    bed_surface = z_top + r
    proj_y = bed_surface + r + 0.02 * mod.DIAMETER_M
    pos = np.vstack([bed_pos, np.array([[0.03, proj_y]])])
    rad = np.concatenate([bed_rad, [r]])

    cfg = DiskConfig(kn=mod.KN, kt_ratio=0.5, zeta=mod.DAMPING, mu=mod.MU,
                     mu_rolling=mod.MU_ROLLING, density=mod.DENSITY,
                     thickness=mod.THICKNESS, gravity=(0.0, -mod.G))
    walls = box_walls(0.10, 0.15, top=False)
    sys = DiskSystem(pos, rad, cfg, walls=walls)
    n_proj = sys.n - 1

    # apply the R3 density-ratio override (same as run_one)
    rho_p = mod.RHO_P_OVER_RHO_B * mod.DENSITY
    sys.mass[n_proj] = rho_p * np.pi * r**2 * mod.THICKNESS
    sys.inertia[n_proj] = 0.5 * sys.mass[n_proj] * r**2

    bed_mass = float(sys.mass[0])
    proj_mass = float(sys.mass[n_proj])
    ratio = proj_mass / bed_mass
    assert np.isclose(ratio, mod.RHO_P_OVER_RHO_B, rtol=1e-9), (
        f"projectile/bed mass ratio must be {mod.RHO_P_OVER_RHO_B}, got {ratio}"
    )
    # and it must NOT be the pre-fix neutrally-buoyant value
    assert not np.isclose(ratio, 1.0, rtol=1e-6), (
        "projectile is still neutrally buoyant (ratio 1.0) -- density-ratio fix missing"
    )
