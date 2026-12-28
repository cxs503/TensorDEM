"""Regression tests for benchmark DEM-CLUMP-WALL-COLLISION.

The case is a single-point oblique impact of a rigid 2-sphere dumbbell clump
against a flat rigid wall (no gravity).  The conserved reference quantity is the
total angular momentum about the wall contact point P,

    L_P = I_world omega + (x_cm - P) x m v_cm,

with reference value L_before / L_after = 1.0 (rel_tol 5%).

Before the fix the benchmark was wired to the stale shadow module
``TensorDEM/tensor_dem`` (gravity along -y, contact lever arm taken at the
member centre, body-frame inertia applied to world-frame torque) and measured L
about the vertical through the COM rather than the contact point; it reported
77-97 % conservation error at the four incidence angles.  These tests fail on
that implementation (the angular-momentum gate fails) and pass on the shipped
``tensordem`` engine with the corrected measurement.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks" / "DEM-CLUMP-WALL-COLLISION"
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "bench_dem_clump_wall_collision", BENCH_DIR / "run.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _case():
    with open(BENCH_DIR / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def test_angular_momentum_conserved_all_angles():
    """L about the contact point is conserved to within the 5% gate (was 77-97%)."""
    bench = _load_benchmark()
    case = _case()
    rel_tol = float(case["tolerance"]["rel_tol"])
    angles = case["params"]["impact_angle_deg"]
    for theta in angles:
        res = bench.run_collision(theta, case["params"])
        assert res["rel_error"] <= rel_tol, (
            f"theta={theta}: angular momentum rel_error={res['rel_error']:.3e} "
            f"exceeds tolerance {rel_tol}"
        )
        # Conservation is in fact much tighter than the gate (<1% measured).
        assert res["rel_error"] < 0.01
        assert res["collision_over"], f"contact did not separate at theta={theta}"
        assert res["contact_steps"] > 0
        assert res["max_contacts_per_step"] == 1, "expected single-point contact"


def test_angular_impulse_identity_and_planar_motion():
    """Discrete angular impulse-momentum identity holds and motion stays planar."""
    bench = _load_benchmark()
    case = _case()
    res = bench.run_collision(45.0, case["params"])
    assert res["torque_impulse_identity_residual"] < 1e-2
    # gravity-free planar impact: no out-of-plane drift
    assert abs(res["v_final"][1]) < 1e-9
    om = res["omega_final_world"]
    assert abs(om[0]) < 1e-6 and abs(om[2]) < 1e-6
    # analytic impulse-momentum map for the measured impulse
    assert res["analytic_v_map_rel_error"] < 1e-9
    assert res["analytic_omega_map_rel_error"] < 1e-2


def test_geometry_matches_analytic_dumbbell():
    """Exact union mass/inertia equals the closed-form dumbbell reference."""
    bench = _load_benchmark()
    case = _case()
    geom = bench.geometry_validation(case["params"])
    assert geom["mass_rel_error"] < 1e-12
    assert geom["inertia_rel_error"] < 1e-12


def test_dt_insensitive():
    """The conserved ratio is insensitive to time-step refinement."""
    bench = _load_benchmark()
    case = _case()
    coarse = bench.run_collision(45.0, case["params"], dt=2e-6)
    fine = bench.run_collision(45.0, case["params"], dt=5e-7)
    assert coarse["rel_error"] <= 0.05
    assert fine["rel_error"] <= 0.05
    assert abs(coarse["ratio"] - fine["ratio"]) < 5e-3
