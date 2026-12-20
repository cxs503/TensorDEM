"""Contract tests for DEM-CLUMP-REPOSE-BAND-V2 (no simulation run)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-BAND-V2"


def _load_runner():
    spec = importlib.util.spec_from_file_location("dem_clump_repose_band_v2", BENCH / "run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_case_contract_and_reference_audit():
    case = json.loads((BENCH / "case.json").read_text())
    assert case["code"] == "DEM-CLUMP-REPOSE-BAND-V2"
    assert case["params"]["n_particles"] >= 2000
    assert case["params"]["kn_N_per_m"] == 1.0e5
    assert case["tolerance"] == {"rel_tol": 0.2, "quantity": "repose_angle_clump"}
    assert all(ref["verification_status"] == "WITHHELD" for ref in case["ref"])
    assert "not" in case["implementation"]["contact_law_fidelity"].lower()


def test_dumbbell_geometry_is_touching_aspect_two():
    runner = _load_runner()
    p = runner.make_dumbbell()
    assert len(p.members) == 2
    assert p.members[0].radius == p.members[1].radius == 1.0e-3
    center_distance = float(abs(p.members[1].center[0] - p.members[0].center[0]))
    assert center_distance == 2.0e-3
    assert p.aspect_ratio == 2.0


def test_release_box_meets_count_gate():
    runner = _load_runner()
    fill = runner.release_box_for(runner.make_dumbbell(), 50)
    assert fill["n_particles"] >= 50
    assert fill["count_margin"] >= 0
    assert fill["release_bottom_m"] < runner.H_POUR


def test_verdict_fails_closed_without_primary_measurement():
    runner = _load_runner()
    verdict = runner.build_verdict([])
    assert verdict["verdict"] == "FAIL"
    assert verdict["fail_stage"] == "quiescence_or_stability"
    assert verdict["got"]["repose_angle_clump"] is None


def test_verdict_pass_and_fail_paths():
    runner = _load_runner()

    def row(shape, angle):
        return {
            "shape": shape,
            "n_particles": 2000,
            "angle_profile_deg": angle,
            "quiesced": True,
            "stable": True,
        }

    passed = runner.build_verdict([row("clump", 30.0), row("sphere", 22.0)])
    assert passed["verdict"] == "PASS"
    assert passed["checks"]["shape_interlocking"]["pass"] is True

    failed = runner.build_verdict([row("clump", 20.0), row("sphere", 22.0)])
    assert failed["verdict"] == "FAIL"
    assert failed["fail_stage"] == "repose_angle_tolerance"
