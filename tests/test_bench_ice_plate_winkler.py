"""Regression guard for the DEM-ICE-PLATE-WINKLER benchmark (mission m35423).

Guards the two facts the benchmark rests on:

* the **reference** is the Kelvin-function solution of the plate on a Winkler
  foundation, verified by four independent routes -- not the design sheet's
  ``P/(4 k D) K0(r/l)``, which is dimensionally not a deflection;
* the **Kirchhoff plate route** of the package reproduces that reference, so a
  future change that breaks the plate-on-foundation path is caught here.

The bonded-particle route is *not* guarded for accuracy: it fails the benchmark
tolerance by construction (see ``benchmarks/DEM-ICE-PLATE-WINKLER/verdict.json``)
and running it costs minutes, so only its reaction balance is checked, on a
small domain.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "benchmarks" / "DEM-ICE-PLATE-WINKLER"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import ref_check  # noqa: E402
import run as bench_run  # noqa: E402


@pytest.fixture(scope="module")
def case():
    return bench_run.load_case(BENCH / "case.json")


@pytest.fixture(scope="module")
def derived(case):
    return bench_run.derived(case["params"])


def test_four_reference_routes_agree(derived):
    """Kelvin closed form, module Hankel route, own quadrature, axisymmetric FD."""
    d = derived
    radii = np.array([0.5 * d["l"], d["l"]])
    mod = ref_check.route_module(radii, d)
    own = ref_check.route_own_hankel(radii, d)
    r_fd, w_fd = ref_check.route_axisymmetric_fd(d, n_per_l=400)
    fd = np.interp(radii, r_fd, w_fd)
    stack = np.vstack([mod["point"], mod["patch"], own, fd])
    spread = (stack.max(axis=0) - stack.min(axis=0)) / np.abs(stack.mean(axis=0))
    assert spread[1] < 2e-3, f"reference routes disagree at r = l: {spread}"
    # the point-load closed form and the patch route differ by the O((a/l)^2) patch
    assert abs(mod["patch"][1] - mod["point"][1]) / mod["point"][1] < 5e-4


def test_design_sheet_reference_is_superseded(case, derived):
    """The claimed w(l) is not a deflection; the verified one is 6.8e4 larger."""
    from scipy.special import k0

    d = derived
    claimed = case["design_sheet_superseded"]["w_at_r_l_claimed"]["value"]
    verified = ref_check.route_module(np.array([d["l"]]), d)["patch"][0]
    assert abs(verified - claimed) / verified > 1e-3, (
        "the design sheet's reference was silently replaced by the wrong value")
    # P/(4 k D) carries m^2/N, so the claimed formula cannot be a length
    prefactor = case["params"]["load_P"] / (4.0 * d["k"] * d["D"])
    assert abs(prefactor * k0(1.0) - claimed) / claimed < 0.01
    ratio = verified / (prefactor * k0(1.0))
    assert 1e4 < ratio < 1e6, f"claimed/verified amplitude ratio {ratio:.3g}"


def test_plate_fem_route_reproduces_reference(case, derived):
    """Coarse Kirchhoff plate run (R = 4 l, 30 cells/l) inside the tolerance."""
    d = derived
    res = bench_run.fem_case(case["params"], d, r_over_l=4.0, cells_per_l=30)
    ref = bench_run.reference(case["params"], d)["adopted"]
    assert abs(res["reaction_over_load"] - 1.0) < 1e-6, "load/reaction mismatch"
    for name in ("w_at_r_l", "w_at_r_half_l", "shape_ratio_w_half_over_w_l"):
        got = res["probes"][name]["value"]
        err = abs(got - ref[name]) / abs(ref[name])
        assert err < 0.10, f"{name}: {got:.6e} vs {ref[name]:.6e} ({err:.1%})"


def test_bonded_sphere_route_closes_equilibrium(derived):
    """Small bonded-sphere run: load and foundation reaction must balance."""
    dem_plate = pytest.importorskip("dem_plate")
    params = {"plate_thickness": 0.1, "E_ice": 9.0e9, "load_P": 10000.0}
    res = dem_plate.run_dem_case(params, derived, quick=True, h_over_d=2.0,
                                 radius=3.0)
    assert abs(res["applied_over_quarter_load"] - 1.0) < 1e-9
    assert abs(res["reaction_over_quarter_load"] - 1.0) < 1e-6
    assert res["relative_residual"] < 1e-6
