"""Regression tests for DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP (round 2).

The round-1 benchmark verdict failed because the case implementation

* fitted ``ln(tau*)`` against ``ln(gdot)`` and compared the slope to the
  Bagnold exponent ``n = 2`` (``tau* = tau / (rho d^2 gdot^2)`` removes
  exactly a factor ``gdot^2``, so that slope is ``n - 2``: an elastic cell
  scored ``n = -2`` instead of ``0``),
* measured a transient of a wall-driven cell with contradictory y-periodicity
  (periodic y *and* top/bottom walls) over 2000 steps (strain <= 2e-4),
* used an instantaneous, sparsely sampled virial stress.

The round-2 implementation uses the homogeneous Lees-Edwards SLLOD shear cell
of :mod:`tensordem.elastic_limit_shear`, fixes the exponent definition, time
averages the stress over a steady strain window, and resolves the impossible
spec geometry (``N=4000`` disks in ``Lx=Ly=20R`` would need ``phi=31.4``) by
honouring the cell with ``N=100`` (``phi=pi/4``).

These tests fail against the round-1 script (missing helpers / wrong
exponent definition) and pass after the fix.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP" / "run.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location(
        "bench_exp_sweep_run", RUN_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load_bench()


# ------------------------------------------------------------------ math ----
def test_bagnold_exponent_is_tau_slope_not_tau_star_slope():
    """Quadratic tau -> n=2; rate-independent tau -> n=0.

    The round-1 code fitted ``ln(tau*)``; for quadratic tau that gives 0,
    not 2, so this pins the -2 offset bug.
    """
    g = [1.0, 10.0, 100.0, 1000.0]
    tau_quad = [3.0 * gi ** 2 for gi in g]
    assert bench.bagnold_exponent(g, tau_quad) == pytest.approx(2.0, abs=1e-9)
    tau_const = [5.0 for _ in g]
    assert bench.bagnold_exponent(g, tau_const) == pytest.approx(0.0, abs=1e-9)
    # tau* of the quadratic stress is constant, so its log-log slope is 0;
    # the exponent is recovered as 2 + slope(tau*), not from slope(tau*) alone
    tau_star = [bench.tau_star_of(t, gi) for t, gi in zip(tau_quad, g)]
    assert bench.bagnold_exponent(g, tau_star) == pytest.approx(0.0, abs=1e-9)
    assert bench.local_exponent(100.0, 1000.0, 3.0 * 100.0 ** 2,
                                3.0 * 1000.0 ** 2) == pytest.approx(2.0, abs=1e-12)


# -------------------------------------------------------------- geometry ----
def test_spec_cell_and_particle_conflict_is_resolved_explicitly():
    """Lx=Ly=20R with 4000 disks is impossible (phi=31.4>1); the implemented
    configuration honours the cell with N=100 disks at phi=pi/4."""
    impossible = bench.area_fraction(4000, bench.RADIUS_M, bench.CELL_L)
    assert impossible > 1.0
    assert bench.area_fraction(bench.N_PARTICLES, bench.RADIUS_M,
                               bench.CELL_L) == pytest.approx(math.pi / 4.0)
    assert bench.PHI == pytest.approx(math.pi / 4.0)
    case = bench.build_case(100.0, strain_total=1.0, strain_average_from=0.5,
                            dt_factor=0.05)
    assert case.lx == pytest.approx(20.0 * bench.RADIUS_M, rel=1e-9)
    assert case.ly == pytest.approx(20.0 * bench.RADIUS_M, rel=1e-9)
    # 2-D areal density mapping: sigma = rho_3D * thickness, thickness = d
    assert bench.SIGMA_AREAL == pytest.approx(2500.0 * 2.0e-3)
    assert case.masses[0] == pytest.approx(bench.SIGMA_AREAL * math.pi
                                           * bench.RADIUS_M ** 2)


def test_stiffness_number_and_contact_time_mapping():
    """At gdot=1000 1/s the cell is in the hard-sphere collision limit."""
    m = bench.SIGMA_AREAL * math.pi * bench.RADIUS_M ** 2
    tc = math.pi * math.sqrt(m / (2.0 * bench.K_N))
    assert tc == pytest.approx(8.804e-6, rel=1e-3)
    assert bench.stiffness_number(1000.0) == pytest.approx(5.0e4, rel=1e-12)
    # gdot * t_c = sqrt(pi^3 / 8 / kappa) << 1 at the top of the sweep
    gamma_tc = 1000.0 * tc
    assert gamma_tc == pytest.approx(math.sqrt(math.pi ** 3 / 8.0)
                                      / math.sqrt(5.0e4), rel=1e-9)
    assert gamma_tc < 0.02


# -------------------------------------------------------------- solver ------
def test_measure_point_contract_fast():
    """Fast end-to-end contract check of one homogeneous-shear point.

    Runs 0.6 strain at gdot=1000 (dt_factor=0.05, ~6 s) and checks that the
    time-averaged stress is finite/positive, overlaps stay in the linear-spring
    validity band, and the fine time average agrees with the apparatus stress
    estimator to within the fluctuation band.
    """
    p = bench.measure_point(1000.0, strain_total=0.6, strain_average_from=0.2,
                            dt_factor=0.05)
    assert p["tau_2d_N_per_m"] > 0.0
    assert math.isfinite(p["tau_2d_N_per_m"])
    assert p["max_overlap_ratio"] < 0.5
    assert p["mean_overlap_ratio"] < 0.12
    # tau* uses the 2-D Bagnold grouping: tau / (sigma d^2 gdot^2)
    assert p["tau_star"] == pytest.approx(
        p["tau_2d_N_per_m"] / (5.0 * (2e-3) ** 2 * 1000.0 ** 2), rel=1e-12)
    ratio = p["tau_2d_N_per_m"] / p["tau_apparatus_sparse_N_per_m"]
    assert 0.5 < ratio < 2.0
    assert set(p["gates"]) >= {"stress_positive", "steady", "overlap",
                               "finite", "all"}
    # contact-borne dense flow: positive stress carried by contacts
    assert p["tau_contact_apparatus"] > 0.0
