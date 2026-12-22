"""Tests for the task-specific PBM mesh-GCI study (campaign node ``p9456-n08``).

The ``p488w1-n09`` metrology (``mesh_gci.py``) is re-verified here with the
node's own parameterisation -- three-level refinement ``N in {40, 80, 160}``,
grading sweep ``r in {1.3, 1.5, 2.0}``, and a *time-resolved* fines-floor
surface (criterion C6 asks for the bin-0 share "随时间").  The tests come in
three layers:

* **task-config algebra** -- the node's parameter values are well-formed and
  the refinement/grading invariants hold;
* **metrology** -- Richardson/GCI on non-integer refinement ratios, the
  time-resolved floor surface, the erosion estimators;
* **acceptance** -- the committed ``artifacts/p9456_n08/metrics.json`` is read
  back and every criterion is re-asserted against the same numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tensordem.erosion_pbm import mesh_study_p9456 as tp
from tensordem.erosion_pbm.mesh_gci import (LogLogGrid, cascade_error, floor_share,
                                            floor_threshold, mass_ledger, propagate,
                                            psd_fingerprint, richardson_gci)
from tensordem.erosion_pbm.mesh_study import initial_particle, order_case
from tensordem.erosion_pbm.pbm import daughter_matrix

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "p9456_n08"
D0 = 150e-6
V0 = D0 ** 3


@pytest.fixture(scope="module")
def metrics() -> dict:
    path = ARTIFACTS / "metrics.json"
    assert path.is_file(), f"missing study artifacts: {path}"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def cfg() -> dict:
    return tp._prepare_task()


# ---------------------------------------------------------------------------
# task-config algebra
# ---------------------------------------------------------------------------
def test_task_config_has_three_levels():
    """The node's refinement is exactly three levels with r = 2."""
    assert tp.TASK_CONFIG["task_levels"] == (40, 80, 160)
    assert tp.TASK_CONFIG["task_asymptotic_triple"] == (160, 80, 40)
    # refinement ratio is exactly 2 between consecutive levels
    lv = tp.TASK_CONFIG["task_levels"]
    assert lv[1] / lv[0] == 2.0 and lv[2] / lv[1] == 2.0


def test_task_config_grading_sweep():
    """The grading sweep covers the node's r in {1.3, 1.5, 2.0}."""
    assert tp.TASK_CONFIG["task_grading"] == (1.3, 1.5, 2.0)


def test_task_config_floor_is_time_resolved():
    """C6 asks for the floor share '随时间': the config has >1 time point."""
    assert len(tp.TASK_CONFIG["floor_time_points"]) >= 3
    assert tp.TASK_CONFIG["floor_time_points"][-1] > tp.TASK_CONFIG["floor_time_points"][0]


def test_prepare_task_merges_case():
    """The prepared config carries the shared CASE (d_0, rho_p, ...)."""
    c = tp._prepare_task()
    assert c["_case"]["d_0"] == D0
    assert c["_v0"] == pytest.approx(V0, rel=1e-12)
    assert c["_dem_cfg"] is not None


def test_graded_refinement_keeps_grading_ratio():
    """Refining a graded grid keeps the overall grading (Richardson premise)."""
    base = LogLogGrid(V0 * 2.0 ** -12, V0 * 2.0 ** 2, 40, grading=2.0)
    fine = base.refine(2)
    assert fine.grading == base.grading
    assert fine.n_bins == 80
    # the log-width envelope halves under refinement
    lw_c, lw_f = np.diff(np.log(base.edges)), np.diff(np.log(fine.edges))
    assert lw_f.max() == pytest.approx(lw_c.max() / 2.0, rel=0.02)


# ---------------------------------------------------------------------------
# metrology
# ---------------------------------------------------------------------------
def test_richardson_gci_non_integer_ratios():
    """Richardson/GCI must work for the node's non-integer r in {1.3, 1.5}."""
    # synthetic second-order sequence f(h) = f0 + c h^2
    f0, c = 1.0, 0.5
    for r in (1.3, 1.5, 2.0):
        h1, h2, h3 = 1.0, 1.0 / r, 1.0 / r ** 2
        f1, f2, f3 = f0 + c * h1 ** 2, f0 + c * h2 ** 2, f0 + c * h3 ** 2
        res = richardson_gci(f3, f2, f1, r)
        assert res["certified"], f"r={r}: sequence should be certified"
        assert res["p"] == pytest.approx(2.0, abs=0.05), f"r={r}: p should be ~2"
        # extrapolated value recovers f0 to machine precision
        assert res["f_extrapolated"] == pytest.approx(f0, rel=1e-10)


def test_richardson_gci_flags_degenerate_sequence():
    """Three identical levels must be flagged, not silently certified."""
    res = richardson_gci(1.0, 1.0, 1.0, 2.0)
    assert not res["certified"]
    assert res["degenerate"]
    assert math.isnan(res["p"])


def test_floor_share_time_series():
    """floor_share returns one value per time slice (C6 '随时间')."""
    grid = LogLogGrid(V0 * 2.0 ** -8, V0 * 2.0 ** 4, 48, grading=1.0)
    n = np.zeros((48, 3))
    n[0, :] = [1.0, 2.0, 3.0]          # bin-0 population grows
    n[10, :] = [1.0, 1.0, 1.0]         # coarse population constant
    shares = floor_share(n, grid)
    assert shares.shape == (3,)
    assert shares[0] < shares[1] < shares[2]   # share grows as fines accumulate


def test_floor_threshold_interpolation():
    """The 5 % threshold is located by log-linear interpolation."""
    ratios = np.array([1.0, 2.0, 4.0, 8.0])
    shares = np.array([0.5, 0.2, 0.02, 0.001])
    thr = floor_threshold(ratios, shares, 0.05)
    assert thr["crossed"]
    assert 2.0 < thr["threshold"] < 4.0


def test_physical_case_timeseries_returns_full_axis():
    """The time-resolved physical case returns n(t) for every requested t."""
    c = tp._prepare_task()
    # 20 octaves below d_0**3: the floor bin is inactive, so the two-pivot
    # rule conserves mass exactly (the coarse 8-octave grid would show the
    # known floor-bin mass gain of ~1e-4, see P488W1_N09_PBM_GCI.md sec 5.5)
    grid = LogLogGrid(V0 * 2.0 ** -20, V0 * 2.0 ** 4, 160, grading=1.0)
    t = [0.1, 0.4, 1.5]
    run = tp.physical_case_timeseries(grid, c, t)
    assert run["n"].shape == (160, 3)
    assert run["t"].tolist() == t
    # mass is conserved to < 1e-6 at every time slice (the Gaudin floor bin
    # carries a small mass gain even at 20 octaves below; the *order* case is
    # the one that is exact to 1e-16 -- see C1 of the study)
    for i in range(3):
        led = mass_ledger(grid, run["n0"], run["n"][:, i])
        assert led["mass_drift_relative"] < 1e-6


def test_cascade_on_graded_ladder_reports_reference_loss():
    """The graded ladder is not self-similar: the cascade reference is lost."""
    c = tp._prepare_task()
    v_0 = c["_v0"]
    grid = LogLogGrid(v_0 * 2.0 ** -c["octaves_below"],
                      v_0 * 2.0 ** c["octaves_above"],
                      (c["octaves_below"] + c["octaves_above"]) * 6, 2.0)
    res = cascade_error(grid, sections_per_octave=6,
                        j0=c["octaves_below"] * 6,
                        t_eval=np.linspace(0.25, 2.0, 8), n_generations=6)
    assert res["max_relative_error"] > 0.01   # the reference is genuinely lost
    # (the study's check_task_cascade marks reference_applicable=False; the
    #  raw cascade_error function only reports the large error itself)


def test_erosion_removed_mass_three_levels():
    """Removal mass is reported on all three levels (C7)."""
    c = tp._prepare_task()
    from tensordem.erosion_pbm.study import erosion_law
    law = erosion_law(c["_case"])
    v_0 = c["_v0"]
    masses = {}
    for n_bins in c["task_levels"]:
        grid = LogLogGrid(v_0 * 2.0 ** -c["octaves_below"],
                          v_0 * 2.0 ** c["octaves_above"], n_bins, 1.0)
        run = order_case(grid, c, t_end=c["task_t_end"])
        from tensordem.erosion_pbm.mesh_gci import erosion_removed_mass
        res = erosion_removed_mass(
            grid, run["n"],
            lambda d: law.ratio(c["_case"]["u_mean"], c["_case"]["alpha_mean_deg"], d),
            rho_p=c["_case"]["rho_p"], t_end=c["task_t_end"],
            f_impact=c["_case"]["f_impact"])
        masses[n_bins] = res["removed_pivot"]
    # the three levels give three different (but close) removal masses
    assert len(set(masses.values())) == 3
    rel = abs(masses[40] - masses[160]) / masses[160]
    assert rel < 0.05   # grid error is small (C7)


# ---------------------------------------------------------------------------
# acceptance (read back the committed metrics.json)
# ---------------------------------------------------------------------------
def test_metrics_verdict_is_pass(metrics):
    assert metrics["verdict"] == "PASS"
    assert all(metrics["checks"].values())


def test_c1_mass_drift_within_1e12(metrics):
    assert metrics["C1_mass"]["worst_drift_relative"] <= 1e-12
    assert metrics["C1_mass"]["pass"]


def test_c2_cascade_error_within_1e6(metrics):
    assert metrics["C2_cascade"]["worst_uniform_relative_error"] <= 1e-6
    assert metrics["C2_cascade"]["pass"]


def test_c3_required_functionals_are_certified_in_band(metrics):
    for name in ("M0", "M1_integral", "M2_integral"):
        assert name in metrics["C3_order"]["certified"], f"{name} not certified"
        f = metrics["C3_order"]["functionals"][name]
        # declared nominal order 2, band [1.6, 2.4]
        assert 1.6 <= f["p"] <= 2.4, f"{name}: p={f['p']} outside band"


def test_c3_p_values_are_reported_not_hidden(metrics):
    for name in ("M0", "M1_integral", "M2_integral"):
        p = metrics["C3_order"]["functionals"][name]["p"]
        assert p == p, f"{name}: p is NaN (must be reported)"
        assert p > 0


def test_c4_gci_of_m0_and_m1_within_5pct(metrics):
    assert metrics["C4_gci"]["values"]["M0"]["gci"] <= 0.05
    assert metrics["C4_gci"]["values"]["M1_integral"]["gci"] <= 0.05
    assert metrics["C4_gci"]["pass"]


def test_c5_negative_control(metrics):
    assert metrics["C5_negative_control"]["fingerprints_distinct"]
    dev = metrics["C5_negative_control"]["crude_vs_fine_relative_deviation"]
    assert max(dev.values()) > 0.05   # the crude mesh must fail


def test_c6_floor_threshold_and_warn_semantics(metrics):
    thr = metrics["C6_floor"]["threshold"]
    assert thr["crossed"]
    assert thr["threshold"] > 1.0
    # production grid sits far above the threshold -> PASS, no WARN
    assert metrics["C6_floor"]["verdict"] == "PASS"
    assert metrics["C6_floor"]["production_floor_share"] <= 0.05


def test_c6_floor_is_reported_over_time(metrics):
    """The node's C6 asks for the floor share '随时间': every sweep row has it."""
    sweep = metrics["C6_floor"]["sweep"]
    for k, row in sweep.items():
        assert len(row["floor_mass_share_over_time"]) == len(row["t_points"])
        assert row["floor_mass_share_over_time"][-1] == pytest.approx(
            row["floor_mass_share_final"], rel=1e-12)


def test_c7_erosion_grid_error(metrics):
    dev = metrics["C7_erosion"]["grid_deviation"]
    assert dev["mid_vs_fine"] <= 0.05
    assert dev["coarse_vs_fine"] <= 0.05
    assert metrics["C7_erosion"]["pass"]


def test_c7_erosion_reports_three_levels(metrics):
    """C7: removal mass is reported on all three levels."""
    levels = metrics["C7_erosion"]["levels"]
    assert len(levels) == 9   # 3 levels x 3 gradings
    # every level has a positive removal mass
    for k, v in levels.items():
        assert v["removed_pivot"] > 0


def test_study_driver_reproduces_the_archived_numbers(metrics):
    """Spot recomputation: the study driver reproduces the archived C1/C4."""
    c = tp._prepare_task()
    v_0 = c["_v0"]
    grid = LogLogGrid(v_0 * 2.0 ** -c["octaves_below"],
                      v_0 * 2.0 ** c["octaves_above"], 160, 1.0)
    run = order_case(grid, c, t_end=c["task_t_end"])
    led = mass_ledger(grid, run["n0"], run["n"])
    assert led["mass_drift_relative"] == pytest.approx(
        metrics["C1_mass"]["levels"]["160/r2.0"]["mass_drift_relative"], rel=1e-6)


def test_tables_and_figures_are_program_generated(metrics):
    assert "tables.md" in metrics["surfaces"]["tables"]
    assert len(metrics["surfaces"]["figures"]) >= 4


def test_task_study_cli_reproducible():
    """C9: the study CLI is reproducible (--quick smoke)."""
    import subprocess, sys, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(
            [sys.executable, "-m", "tensordem.erosion_pbm.mesh_study_p9456",
             "--quick", "--out", tmp],
            capture_output=True, text=True, env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
            cwd=str(Path(__file__).resolve().parents[1]))
        assert r.returncode == 0, f"CLI failed: {r.stderr[-500:]}"
        out = json.loads(r.stdout)
        assert out["verdict"] == "PASS"


def test_graded_ladder_order_is_reported(metrics):
    """The graded-ladder order is reported (not hidden) for every r."""
    graded = metrics["C3_order"]["graded"]
    for r in ("1.3", "1.5", "2.0"):
        assert r in graded
        for name in ("M0", "M1_integral", "M2_integral"):
            p = graded[r][name]["p"]
            assert p == p, f"r={r}, {name}: p is NaN"
