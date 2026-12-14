"""Regression test for the Terzaghi reference orientation in
``tensordem.seepage.dem_measure.measured_effective_stress_profile``.

Bug (found by the m32149 audit of the DEM-SEEPAGE-EFFECTIVE-STRESS benchmark):
the analytic reference profile was built as the cumulative solid weight from
the *base* up to the cut, i.e. the submerged weight of the material **below**
the cut.  That quantity is zero at the free surface and equals the total
submerged weight at the base -- the mirror image of the Terzaghi profile.  The
effective stress carried by a horizontal cut is the submerged weight of the
material **above** the cut (the weight below is carried by the base wall, not
by the cut).  With the wrong orientation the function reported a spurious
~170 % deviation on a column that actually reproduces Terzaghi to a few per
cent.

The tests below are sharp discriminators:

* ``test_reference_is_weight_above_cut`` -- no static solve required: the
  reference must be ~0 at the free surface, ~total submerged weight at the
  base, and monotonically non-increasing with height.  Pre-fix it is the
  mirror image, so every assertion fails.
* ``test_settled_profile_matches_weight_above`` -- a small settled column:
  the contact-measured profile must agree with the weight-above reference
  inside the audit window.  Pre-fix the deviation is O(100 %); post-fix it is
  a few per cent.
"""
from __future__ import annotations

import sys
import pathlib

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.seepage import ColumnDEMConfig, SeepageColumn  # noqa: E402
from tensordem.seepage.dem_measure import measured_effective_stress_profile  # noqa: E402


def _small_column(layers: int = 2, per_layer: int = 500) -> SeepageColumn:
    cfg = ColumnDEMConfig(
        n_particles=per_layer * layers,
        diameter=1.0e-3,
        density=2650.0,
        rho_w=1000.0,
        gravity=9.81,
        seed=20261202,
    )
    return SeepageColumn.from_random_packing(cfg, 0.40, layers=layers)


def test_reference_is_weight_above_cut() -> None:
    """The reference must be the weight ABOVE each cut (Terzaghi 1943)."""
    col = _small_column(layers=2, per_layer=500)
    res = measured_effective_stress_profile(col, n_cuts=9)
    pts = res["points"]
    z = np.array([p["z_m"] for p in pts])
    ref = np.array([p["sigma_reference_pa"] for p in pts])
    top = res["bed_height_m"]

    # total submerged weight per unit area (global-porosity estimate)
    gamma_prime = (col.cfg.density - col.cfg.rho_w) * col.cfg.gravity
    total = gamma_prime * top * (1.0 - col.porosity())

    # NOTE: cuts = linspace(0, top, n+1) with z up and the base at z=0, so
    # pts[0] is the BASE cut and pts[-1] is the FREE-SURFACE cut.
    # free surface carries (almost) nothing; the base carries (almost) everything
    assert ref[-1] < 0.15 * total, (
        f"reference at the free surface must be ~0, got {ref[-1]:.1f} Pa "
        f"vs total {total:.1f} Pa (weight-below orientation?)"
    )
    assert ref[0] > 0.85 * total, (
        f"reference at the base must be ~total submerged weight, got {ref[0]:.1f} Pa "
        f"vs total {total:.1f} Pa"
    )
    # monotonically non-increasing with height (increasing with depth)
    dz = np.diff(z)
    dref = np.diff(ref)
    assert np.all(dz > 0.0)
    assert np.all(dref <= 1e-9 * total + 1e-9), (
        "reference must not increase with height; got "
        f"max increase {float(np.max(dref)):.3f} Pa"
    )


@pytest.mark.slow
def test_settled_profile_matches_weight_above() -> None:
    """A settled column's contact-measured profile matches the weight-above
    reference inside the audit window (pre-fix: O(100 %) deviation)."""
    # 4 layers (~30 particle diameters) so the interior audit window is thick
    # enough for the plane-cut stress to resolve; 2 layers is too thin and noisy.
    col = _small_column(layers=4, per_layer=500)
    col.solve_static(max_iter=2000)
    res = measured_effective_stress_profile(col, n_cuts=9)
    # 25% is a robust bound for this small (~30-diameter) test column; the
    # orientation bug gives ~170%, the full 50-layer benchmark ~6.5%.
    assert res["max_abs_deviation_pct"] <= 25.0, (
        f"settled profile deviates {res['max_abs_deviation_pct']:.1f}% from the "
        "weight-above reference (pre-fix orientation bug gives ~170%)"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
