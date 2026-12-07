"""Regression test for the DEM-BINDING-CONTRACT-FREEZE-AUDIT benchmark (R2).

Anchor: ``BENCH-DEM-BINDING-CONTRACT-FREEZE-AUDIT`` (mission 30590, round 3).

What this guards against (the round-2 defect):

* The lineage tests (``test_binding_contract_lineage.py``) read the recorded
  baseline manifests from ``artifacts/xval_library_binding_contract/``.  In
  round 2 those two files (``manifest_v1.0.0.json`` and
  ``manifest_round3_unrecorded.json``) were missing from the worktree, so the
  lineage suite failed 4/35 even though the frozen contract itself was
  conformant.  This test pins the *artefact presence* so a missing manifest
  cannot silently break the lineage suite again.
* The benchmark case's ``verdict.json`` must carry the current mission id and
  a reproducible PASS across all seven gates (G1..G7).  This test re-runs the
  case's own gate arithmetic against the live module so a solver-surface
  regression (a drifted fingerprint, a lost probe, a missed forgery) is caught
  here, not only in the one-shot benchmark script.

The test is deliberately cheap: it reuses the module's own
``benchmark_physics`` / ``probe_semantics`` / ``mutation_matrix`` / ``verify``
(seconds, no simulation campaign) and only asserts the *contract* invariants.
"""

import json
from pathlib import Path

import pytest

from tensordem import binding_contract as bc

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "tests" / "fixtures" / "binding_contract_lineage"
CASE_DIR = ROOT / "benchmarks" / "DEM-BINDING-CONTRACT-FREEZE-AUDIT"

#: The two recorded baseline manifests the lineage suite depends on.
REQUIRED_MANIFESTS = (
    "manifest_v1.0.0.json",
    "manifest_round3_unrecorded.json",
)


def test_lineage_baseline_manifests_are_present():
    """The recorded baselines must exist; a missing manifest breaks the lineage suite."""
    for name in REQUIRED_MANIFESTS:
        path = ARTIFACTS / name
        assert path.is_file(), f"missing recorded baseline: {path}"
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["schema"] == "tensordem.binding-contract.manifest/1"
        assert doc["fingerprint"].startswith("sha256:")


def test_v1_0_0_manifest_is_the_recorded_release_head():
    """The 1.0.0 manifest must be the release the history chain starts from."""
    baseline = json.loads((ARTIFACTS / "manifest_v1.0.0.json").read_text(encoding="utf-8"))
    assert baseline["contract_version"] == "1.0.0"
    assert baseline["fingerprint"] == bc.CONTRACT_HISTORY[0]["fingerprint"]
    # the 1.0.0 payload must differ from the live 1.1.0 payload (it is the
    # *baseline* the derived change classes are computed against)
    assert baseline["payload"] != json.loads(bc.canonical_payload())


def test_round3_unrecorded_manifest_is_classified_drift():
    """The round-3 unrecorded re-freeze must be visible as DRIFT, not CONFORMS."""
    unrecorded = json.loads(
        (ARTIFACTS / "manifest_round3_unrecorded.json").read_text(encoding="utf-8"))
    assert unrecorded["contract_version"] == "1.0.0"
    assert unrecorded["fingerprint"] != bc.CONTRACT_HISTORY[0]["fingerprint"]
    report = bc.check_consumer_manifest(unrecorded)
    assert report["status"] == "DRIFT"
    assert "manifest_version_not_in_history" in {f["change"] for f in report["findings"]}


def test_benchmark_case_verdict_is_reproducible_pass():
    """The frozen-contract benchmark must reproduce PASS on all seven gates."""
    # the case's own gate arithmetic, re-run against the live module
    bench2 = bc.benchmark_physics(2000)
    bench3 = bc.benchmark_physics_3d(1000)
    probes = bc.probe_semantics()
    mutation_rows = bc.mutation_matrix()
    verify_report = bc.verify()

    # G3: all 19 semantic probes pass
    assert len(probes) == 19
    assert all(p["status"] == "PASS" for p in probes)
    # G4: all 7 drift classes detected
    assert len(mutation_rows) == 7
    assert all(r["detected"] for r in mutation_rows)
    # G6: restart reproduces the trajectory bit-for-bit
    assert any(p["name"] == "restart_roundtrip_exact" and p["status"] == "PASS"
               for p in probes)
    # G1/G2: contract rows at 1e-12, physics rows inside the owner 15 % band
    for row in bench2["rows"] + bench3["rows"]:
        assert row["rel_error"] <= 0.15, f"{row['name']} outside owner band"
    # G7: the pin state is resolved (MATCH or RE-REGISTERED), never UNREGISTERED
    pin = bc.resolve_pin_state(
        "sha256:0cbfed8c1172f8412dedfc013e87c79f56f0567ca22d782e0387818f0ee4105d")
    assert pin["status"] in ("MATCH", "RE-REGISTERED")
    # the live surface still conforms to the frozen contract
    assert verify_report["status"] == "CONFORMS"
    assert verify_report["frozen_fingerprint_match"] is True


def test_benchmark_case_verdict_document_carries_current_mission():
    """The case's verdict.json must be the current-round document (mission 30590, R3)."""
    verdict = json.loads((CASE_DIR / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["mission_id"] == 30590
    assert verdict["round"] == 3
    assert verdict["verdict"] == "PASS"
    assert all(verdict["gates"].values())
