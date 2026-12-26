"""m35188 DEM-ROTATING-DRUM-REGIME: regression guard for the benchmark pipeline.

Fast (mini geometry, ~1 min): validates the frozen config, the classifier rules
and the run_point/analyze pipeline end-to-end without touching the production
artifacts.
"""
from __future__ import annotations

import copy
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "benchmarks", "DEM-ROTATING-DRUM-REGIME"))

from tensordem.drum_flow.regimes import (  # noqa: E402
    MEASURED_REGIME_THRESHOLDS,
    classify_measured,
)

CASE = os.path.join(REPO, "benchmarks", "DEM-ROTATING-DRUM-REGIME", "case.json")


def _mini_case() -> dict:
    case = json.load(open(CASE))
    mini = copy.deepcopy(case)
    mini["params"]["diameter_m"] = 0.005          # 10x coarser -> ~110 particles
    mini["execution"]["revolutions_per_point"] = {f"{k:g}": 0.5 for k in (0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5)}
    mini["execution"]["settle_time_s"] = 0.01
    mini["execution"]["sample_every"] = 50
    return mini


def test_case_config_frozen():
    case = json.load(open(CASE))
    ex = case["execution"]
    assert case["params"]["froude_numbers"] == [0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5]
    assert ex["frozen_before_runs"] is True
    assert set(ex["revolutions_per_point"]) == {f"{f:g}" for f in case["params"]["froude_numbers"]}
    assert all(v >= max(1.0, ex["measure_last"]) for v in ex["revolutions_per_point"].values())
    # spec refs present and unchanged
    refs = {r["quantity"]: r["value"] for r in case["ref"]}
    assert refs == {"regime_boundary_Fr_rolling_cataracting": 0.1,
                    "regime_boundary_Fr_ceasing_rolling": 0.01}
    assert case["tolerance"]["rel_tol"] == 0.3


def test_classifier_frozen_rules():
    # synthetic observables -> expected frozen labels (prereg m15649 rule order)
    assert classify_measured({"r_p05_over_R": 0.8, "upper_flight_fraction": 0.0,
                              "wall_velocity_ratio": 0.9}) == "centrifuging"
    assert classify_measured({"r_p05_over_R": 0.3, "upper_flight_fraction": 0.2,
                              "wall_velocity_ratio": 0.9}) == "cataracting"
    assert classify_measured({"r_p05_over_R": 0.3, "upper_flight_fraction": 0.0,
                              "wall_velocity_ratio": 0.2}) == "slipping"
    assert classify_measured({"r_p05_over_R": 0.3, "upper_flight_fraction": 0.0,
                              "wall_velocity_ratio": 0.5}) == "cascading"
    assert classify_measured({"r_p05_over_R": 0.3, "upper_flight_fraction": 0.0,
                              "wall_velocity_ratio": 0.9}) == "rolling"
    assert MEASURED_REGIME_THRESHOLDS["ballistic_upper_fraction"] == 0.05
    assert MEASURED_REGIME_THRESHOLDS["wall_slip_ratio"] == 0.35


def test_run_point_pipeline(tmp_path):
    import run_point

    mini = _mini_case()
    pt = run_point.run_point(mini, 0.5, seed=mini["execution"]["seed"])
    assert pt["regime_measured"] in ("slipping", "rolling", "cascading",
                                     "cataracting", "centrifuging")
    for k in ("wall_velocity_ratio", "upper_flight_fraction", "r_p05_over_R"):
        v = pt["observables"][k]
        assert v == v and -1 < v < 10  # finite, sane range
    assert pt["n_particles"] > 50
    assert pt["fill_realised"] > 0.1
    assert pt["ledger"]["closure_rel"] == pt["ledger"]["closure_rel"]  # finite
    out = tmp_path / "point_test.json"
    with open(out, "w") as f:
        json.dump(pt, f)
    assert out.exists()


def test_analyze_transitions(tmp_path):
    import analyze

    art = tmp_path / "art"
    art.mkdir()
    # synthetic sweep: slipping up to 0.03, cascading at 0.05, cataracting from 0.1
    regimes = {0.005: "slipping", 0.01: "slipping", 0.03: "cascading",
               0.05: "cascading", 0.1: "cataracting", 0.2: "cataracting", 0.5: "centrifuging"}
    for i, (fr, reg) in enumerate(regimes.items()):
        with open(art / f"point_{i}.json", "w") as f:
            json.dump({"fr": fr, "regime_measured": reg, "observables": {}, "ledger": {}}, f)
    got = analyze.transitions([{"fr": fr, "regime_measured": r} for fr, r in regimes.items()])
    assert got["regime_boundary_Fr_ceasing_rolling"] == 0.03
    assert got["regime_boundary_Fr_rolling_cataracting"] == 0.1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
