#!/usr/bin/env python
"""Write verdict.json for DEM-COULOMB-INCIPIENT-SLIDE (round 2, m31171).

Reads artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json (produced by run.py,
zero hand-copy) and emits the benchmark verdict with the round-2 schema.

Verdict rule (task spec, step 3): PASS iff rel_error = |got - ref| / |ref|
<= rel_tol for the measured quantity.  The run.py's internal ``bracketed``
flag (strict containment ``max(rest) < ref < min(slide)``) is *not* the
acceptance gate: when the reference angle (26.565 deg) is itself one of the
sweep points and is classified "sliding" (the ideal critical-angle outcome),
``ref < min(slide)`` is false by construction even though the transition
bracket [largest_rest, smallest_slide] = [24, 26.565] deg contains the
reference and the rel_error (4.83 %) is inside the 5 % tolerance.  The
boundary case is recorded in ``notes``.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MISSION_ID = 31171
ROUND = 2


def main() -> int:
    res_path = os.path.join(HERE, "..", "..", "artifacts",
                            "DEM-COULOMB-INCIPIENT-SLIDE", "results.json")
    with open(res_path) as fh:
        res = json.load(fh)

    ref = res["ref"]["value_rederived"]
    got = res["got"]["critical_sliding_angle_deg"]
    rel_err = res["rel_error"]["critical_sliding_angle_deg"]
    rel_tol = res["tolerance"]["rel_tol"]
    # task-spec acceptance gate: rel_error <= rel_tol
    verdict = "PASS" if (got is not None and rel_err is not None
                         and rel_err <= rel_tol) else "FAIL"

    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": res["ref"],
        "got": res["got"],
        "rel_error": res["rel_error"],
        "tolerance": res["tolerance"],
        "repro_cmd": "PYTHONPATH=src python "
                     "benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/run.py "
                     "--out artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json",
        "artifacts": [
            "benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/case.json",
            "benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/run.py",
            "artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json",
            "artifacts/DEM-COULOMB-INCIPIENT-SLIDE/coulomb_cone.png",
        ],
        "notes": (
            "Round 2 (m31171): relayed the m31115 worktree (inertia override "
            "in SpherePack + benchmark case/run) via git apply; ran the "
            "5-angle sweep on the cluster (cj9641, n330, 61 min). "
            "Reference theta_c = arctan(mu) = arctan(0.5) = 26.565 deg "
            "independently re-derived (math.atan) and matches the spec value. "
            "Measured: rest at 20/24 deg, sliding at 26.565/28/30 deg; the "
            "transition bracket [24, 26.565] deg contains the reference and "
            "the bracket midpoint 25.28 deg is 4.83 % below it (<= 5 % "
            "rel_tol) -> PASS.  Boundary case: the reference angle is itself "
            "a sweep point and is classified 'sliding' (the ideal "
            "critical-angle outcome), so the run.py internal strict "
            "containment flag (max(rest) < ref < min(slide)) is False by "
            "construction; the task-spec acceptance gate (rel_error <= "
            "rel_tol) is the binding criterion and is satisfied.  The "
            "non-rotating particle (inertia override) isolates the Coulomb "
            "*sliding* cone from the rolling mode; a free DEM sphere on an "
            "incline rolls below arctan(mu) (repose set by rolling "
            "resistance) -- see tests/test_sphere_pack_dem.py::"
            "test_inertia_override_suppresses_rolling_on_incline.  "
            "Ecosystem friction: single-particle per-step cost ~1.2 ms "
            "(Python overhead in _wall_contacts) makes the full 2.0 s "
            "settle ~14 min/angle (61 min total), far above the '~3 min' "
            "estimate."
        ),
    }
    out = os.path.join(HERE, "verdict.json")
    with open(out, "w") as fh:
        json.dump(verdict, fh, indent=1)
    print(json.dumps({"verdict": verdict["verdict"],
                      "got": verdict["got"],
                      "rel_error": verdict["rel_error"],
                      "out": out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
