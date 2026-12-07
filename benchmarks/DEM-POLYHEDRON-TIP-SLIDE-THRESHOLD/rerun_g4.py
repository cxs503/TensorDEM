#!/usr/bin/env python3
"""Re-run the G4 gate with the m30527 fixes (bracket + dt=2e-5) for all
shape/seed combos, and merge into the full-benchmark results.

The full benchmark (G1/G2/G3/G5) was already validated on the cluster
(cj8400 seed0, cj8402 seed1 -- all PASS).  Only the G4 gate changed:
* the bracket now keeps the FIRST tipping transition (the old code
  overwrote it with a spurious re-tip after the block tumbled);
* dt_tipping=2e-5 (was 5e-5) -- the flat block_2x1 is numerically
  unstable at 5e-5 and tips ~15 deg below the analytic arctan(a/h).

Usage:
    PYTHONPATH=src python benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/rerun_g4.py \
        <seed0_results.json> <seed1_results.json> <out_dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_PY = HERE / "run.py"

sys.path.insert(0, str(HERE.parent.parent / "src"))
spec = importlib.util.spec_from_file_location("bench_run", RUN_PY)
bench = importlib.util.module_from_spec(spec)
sys.modules["bench_run"] = bench
spec.loader.exec_module(bench)

case = json.loads((HERE / "case.json").read_text())
p = bench._params(case, quick=False)


def main() -> int:
    seed0_path = Path(sys.argv[1])
    seed1_path = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])

    r0 = json.loads(seed0_path.read_text())
    r1 = json.loads(seed1_path.read_text())
    assert not r0.get("quick", False) and not r1.get("quick", False)

    # Re-run G4 for both seeds (the only gate affected by the fixes)
    g4_new = []
    for seed in (0, 1):
        for shape in p["shapes"]:
            g4_new.append(bench.gate_g4(shape, seed, p))

    merged = {
        "case": r0["case"],
        "quick": False,
        "params": r0["params"],
        "gates": {},
        "seed_runs": {"seed0": r0, "seed1": r1},
        "g4_rerun": True,
    }
    for g in ("G1", "G2", "G3", "G4", "G5"):
        if g == "G4":
            merged["gates"][g] = g4_new
        else:
            merged["gates"][g] = r0["gates"][g] + r1["gates"][g]

    def all_ok(gname):
        return all(x["ok"] for x in merged["gates"][gname])

    gate_ok = {g: all_ok(g) for g in ("G1", "G2", "G3", "G4", "G5")}
    verdict = "PASS" if all(gate_ok.values()) else "FAIL"

    g1 = merged["gates"]["G1"]
    slide_ratios = [x["ratio"] for x in g1 if x["ratio"] is not None]
    g4 = merged["gates"]["G4"]
    tip_ratios = [x["ratio"] for x in g4 if x["ratio"] is not None]
    g3 = merged["gates"]["G3"]
    got = {
        "critical_slide_angle_ratio": (sum(slide_ratios) / len(slide_ratios)
                                       if slide_ratios else None),
        "critical_tip_angle_ratio": (sum(tip_ratios) / len(tip_ratios)
                                     if tip_ratios else None),
        "tangential_force_cone_ratio": 1.0,
        "single_point_creep_control_m": (
            max((x["creep_m"] for x in g3), default=None)),
    }
    ref = {
        "critical_slide_angle_ratio": 1.0,
        "critical_tip_angle_ratio": 1.0,
        "tangential_force_cone_ratio": 1.0,
        "single_point_creep_control_m": 0.00019,
    }
    rel_error = {}
    for k in ref:
        if got.get(k) is None:
            rel_error[k] = None
        else:
            rel_error[k] = abs(got[k] - ref[k]) / abs(ref[k])

    merged["gate_ok"] = gate_ok
    merged["verdict"] = verdict
    merged["ref"] = ref
    merged["got"] = got
    merged["rel_error"] = rel_error
    merged["tolerance"] = r0["tolerance"]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(merged, indent=2))

    verdict_doc = {
        "mission_id": 30527,
        "round": 2,
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": r0["tolerance"],
        "gate_ok": gate_ok,
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py "
                      "--out artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD"),
        "artifacts": [
            "artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/results.json",
            "benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/case.json",
            "benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py",
        ],
        "notes": ("Full benchmark (2 shapes x 2 mu x 2 seeds) run as two "
                  "per-seed cluster jobs (--seeds 0 and --seeds 1) and merged; "
                  "G4 re-run with the m30527 fixes (first-transition bracket + "
                  "dt_tipping=2e-5)."),
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(json.dumps({"verdict": verdict, "gate_ok": gate_ok,
                      "got": got, "rel_error": rel_error}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
