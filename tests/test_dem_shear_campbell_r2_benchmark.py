"""Regression guard for BENCH-DEM-SHEAR-CAMPBELL-R2 (m30208 -> m30224).

The R2 benchmark measures the elastic-inertial -> inertial regime boundary
``kappa_c`` via the kinetic (collision-borne) stress share crossing 0.5.

* R1 (m30208) was an honest FAIL: the 6-point phi ladder (0.60..0.80) only
  probed the dense/elastic branch, where the kinetic share is < 0.1 at every
  kappa -- the order parameter never crossed 0.5 and ``kappa_c`` was not
  located.
* R2 (m30224) fixed the *coverage*: the crossing lives in the dilute
  (granular-gas) branch at ``phi ~ 0.22`` (kappa=5787).  The solver's
  "confined 2-D bed" floor (phi>=0.30) and coordination gate (Z>=1.5) made
  that branch unreachable; the ``allow_dilute`` branch (phi floor 0.20,
  gas-regime gates) + an 11-rung phi ladder now bracket the crossing, and the
  kinetic share crosses 0.5 at ``phi=0.22`` -> ``kappa_c = 5787``, inside the
  pre-declared factor-3 band of the reference ``1e4`` -> **PASS**.

These tests pin the R2 arithmetic and stop a PASS from being *faked*:

1. **The verdict is PASS and the reason is a genuine crossing** -- the ladder
   must contain a rung with ``kinetic_stress_share >= 0.5`` (not a relabelled
   R1 run); ``kappa_c`` must be a number inside the factor-3 band.
2. **The reference is unchanged** -- ``kappa_c_ref = 1e4`` (arXiv:1712.02693,
   anchored in ``reference_anchors.json``) and the factor-3 band are the
   pre-declared values.
3. **The dense branch stays contact-borne** -- the kappa axis at ``phi=0.80``
   (R3/R4 grids) has zero crossings (max share ~0.079), so the PASS is a
   *concentration* effect (dilute branch), not a relabelling of the dense
   branch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

ART = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R2" / "results.json"
VERDICT = REPO / "benchmarks" / "DEM-SHEAR-CAMPBELL-R2" / "verdict.json"
CASE = REPO / "benchmarks" / "DEM-SHEAR-CAMPBELL-R2" / "case.json"
ANCHOR = (REPO / "benchmarks" / "case_dem_shear_campbell_elastic_limit"
          / "reference_anchors.json")

SHARE_CROSS = 0.5
KAPPA_C_REF = 1.0e4


def _load():
    assert ART.exists(), f"missing {ART} -- run benchmarks/DEM-SHEAR-CAMPBELL-R2/run.py"
    return json.loads(ART.read_text())


def test_verdict_is_pass_with_genuine_crossing():
    r = _load()
    assert r["verdict"] == "PASS"
    # kappa_c must be a number (not "not_reached") and inside the factor-3 band
    kc = r["got"]["kappa_c"]
    assert isinstance(kc, float), f"kappa_c={kc!r} is not a located number"
    assert KAPPA_C_REF / 3.0 <= kc <= KAPPA_C_REF * 3.0
    # the ladder must contain a genuine crossing rung
    assert r["order_parameter"]["n_crossed"] >= 1
    assert r["order_parameter"]["max_share"]["share"] >= SHARE_CROSS


def test_reference_is_unchanged():
    r = _load()
    assert r["ref"]["kappa_c"] == KAPPA_C_REF
    tol = r["tolerance"]
    assert tol["rel_tol"] == 3.0
    assert "3.33e3" in tol["factor3_rule"] and "3.0e4" in tol["factor3_rule"]
    # the anchor file carries the arXiv quote
    a = json.loads(ANCHOR.read_text())
    q = a["quotes"]["secondary_kappa_group_attribution"]["quotes"]
    assert any("kappa > 1e4" in s or "κ >10" in s for s in q)


def test_dilute_branch_crosses_on_ladder():
    r = _load()
    # the crossing rung is in the dilute branch (phi < 0.30)
    crossed = [p for p in r["ladder"] if p["kinetic_stress_share"] >= SHARE_CROSS]
    assert crossed, "no ladder rung crosses 0.5"
    assert all(p["phi"] < 0.30 for p in crossed), \
        f"crossing rungs not in the dilute branch: {[p['phi'] for p in crossed]}"


def test_dense_branch_never_crosses_on_kappa_axis():
    r = _load()
    kx = r["kappa_axis_crosscheck"]
    # the dense branch (phi=0.80) has no crossing at any kappa -- the PASS is a
    # concentration effect, not a relabelling of the dense branch
    assert kx["n_crossed"] == 0
    assert kx["max_share"]["share"] < SHARE_CROSS
    # the kappa axis spans well below the reference (deep into the 'inertial' band)
    assert kx["kappa_min"] < 10.0
    assert kx["kappa_max"] > 1.0e5


def test_verdict_json_matches_results():
    r = _load()
    v = json.loads(VERDICT.read_text())
    assert v["verdict"] == r["verdict"] == "PASS"
    assert v["got"]["kappa_c"] == r["got"]["kappa_c"]
    assert abs(v["got"]["kinetic_share_max_ladder"]
               - r["got"]["kinetic_share_max_ladder"]) < 1e-12


def test_case_json_matches_r2_spec():
    c = json.loads(CASE.read_text())
    assert c["code"] == "DEM-SHEAR-CAMPBELL-R2"
    # R2 extends the ladder to bracket the dilute-branch crossing
    assert c["params"]["phi_ladder"][-1] < 0.30
    assert 0.22 in c["params"]["phi_ladder"]
    assert c["params"]["allow_dilute"] is True
    assert c["params"]["k_n"] == 10000.0
    assert c["params"]["kinetic_share_crossing"] == 0.5
    assert c["ref"][0]["value"] == KAPPA_C_REF
