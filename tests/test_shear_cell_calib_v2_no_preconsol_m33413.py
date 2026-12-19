"""Regression tests for the m33413 Direct-Shear Calibration V2 fix.

Context
-------
``BENCH-DEM-DIRECT-SHEAR-CALIB-V2`` (m33413, R1) failed the inverse
calibration on the 1928-particle V2 box: no ``mu_p`` on the ladder
{0.2, 0.3, 0.4, 0.5, 0.6} reproduces ``mu_macro = 0.38`` within 10%
for *both* seeds with G1..G4 satisfied (cluster cj14001, FAIL).  Two
defects were fixed in this mission:

1. **Case implementation** -- the V2 case inherited ``pre_consol_stress
   = 8000 Pa`` (2x the 4000 Pa test stress) from the INVERSE benchmark;
   the over-consolidated bed is dilative and its ``mu_macro`` sits above
   the GDR MiDi quasi-static band (0.36-0.40).  The fix sets
   ``pre_consol_stress = None`` (normal consolidation).

2. **Solver robustness** -- the gravity-settle / shear phases produced
   non-finite positions (NaN) on the loong64 architecture for large
   beds (cKDTree rejects non-finite data).  The fix adds a rollback to
   the last finite state in ``prepare_bed`` and ``simulate_shear_cell``
   so the bed prep and shear are robust across architectures.

These tests verify (a) the V2 case is configured without pre-consol and
(b) the solver runs a full bed-prep + shear cycle without crashing.
"""
import json
import pathlib

from tensordem.shear_cell import ShearCellCase, prepare_bed, simulate_shear_cell

BENCH = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "DEM-DIRECT-SHEAR-CALIB-V2"


def _case(seed=6107):
    """Small-but-bulk direct-shear cell (fast regression geometry)."""
    return ShearCellCase(
        mu=0.5, mu_rolling=0.05, seed=seed,
        consol_time=0.01, settle_max_time=0.02, settle_time=0.005,
        shear_strain_target=0.2, shear_strain_max=0.6,
        normal_stress=4000.0, stationarity_tol=0.15, stationarity_stop=True,
        tangential_damping_match_normal=True, wall_spin_friction=True,
        sample_mode="block",
        pre_consol_stress=None, pre_consol_mode="fixed",
        box_width=0.03, box_depth=0.024, fill_height=0.03,
    )


def test_v2_case_is_configured_without_pre_consol():
    """The V2 case must NOT pre-consolidate (the over-consolidation made
    the GDR MiDi target 0.38 unreachable in the pre-fix run)."""
    case = json.loads((BENCH / "case.json").read_text())
    knots = case["protocol"]["protocol_knots_not_in_spec"]
    assert knots["pre_consol_stress"] is None, (
        "V2 case must run without pre-consol; pre_consol_stress=8000 "
        "over-consolidates the bed and pushes mu_macro above the band"
    )


def test_solver_runs_full_cycle_without_crash():
    """The solver (bed prep + shear) must complete without crashing --
    the m33413 NaN rollback keeps the positions finite on all
    architectures (loong64 large-bed instability)."""
    c = _case()
    bed = prepare_bed(c)
    assert bed["n_particles"] > 0, "bed must have particles"
    assert bed["packing_fraction"] == bed["packing_fraction"], (
        "packing_fraction must be finite (NaN rollback failed)"
    )
    out = simulate_shear_cell(c, bed=bed)
    assert out["valid"], "device must stay in contact (G1)"
    assert out["mu_macro"] == out["mu_macro"], (
        "mu_macro must be finite (NaN rollback failed)"
    )
