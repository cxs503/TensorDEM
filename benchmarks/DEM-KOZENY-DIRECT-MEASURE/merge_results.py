#!/usr/bin/env python3
"""Merge the two cluster-job outputs (A: phi 0.32-0.40, B: phi 0.44-0.48)
into the canonical benchmark results.json + verdict.json.

Usage:
    python benchmarks/DEM-KOZENY-DIRECT-MEASURE/merge_results.py \
        <results_A.json> <results_B.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BENCH = Path(__file__).parent


def main() -> None:
    a_path, b_path = Path(sys.argv[1]), Path(sys.argv[2])
    a = json.loads(a_path.read_text())
    b = json.loads(b_path.read_text())

    per = sorted(a["per_porosity"] + b["per_porosity"], key=lambda r: r["porosity"])
    all_pass = all(r["pass"] for r in per)
    verdict = "PASS" if all_pass else "FAIL"
    C = a["params"]["kozeny_constant_C_classical"]
    rel_tol = 0.15

    results = {
        "case": "DEM-KOZENY-DIRECT-MEASURE",
        "mission_id": "m34638",
        "round": 1,
        "params": a["params"],
        "per_porosity": per,
        "wall_time_total_s": a["wall_time_total_s"] + b["wall_time_total_s"],
        "overall_pass": all_pass,
        "verdict": verdict,
        "jobs": {"A": "cj14841", "B": "cj14842"},
    }
    out_dir = BENCH.parent.parent / "artifacts" / "DEM-KOZENY-DIRECT-MEASURE"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    verdict_json = {
        "mission_id": "m34638",
        "round": 1,
        "verdict": verdict,
        "ref": {f"kozeny_constant_C_phi_{r['porosity']}": C for r in per},
        "got": {f"kozeny_constant_C_phi_{r['porosity']}": r["C_measured"] for r in per},
        "rel_error": {f"kozeny_constant_C_phi_{r['porosity']}": r["rel_error"] for r in per},
        "tolerance": {"rel_tol": rel_tol, "quantity": "kozeny_constant_C (all porosities)"},
        "repro_cmd": (
            "python benchmarks/DEM-KOZENY-DIRECT-MEASURE/run.py "
            "--output artifacts/DEM-KOZENY-DIRECT-MEASURE --n-particles 100 "
            "--cells-per-diameter 16 --max-steps 5000 --blending simple "
            "--seed 20261222 --mission-id m34638 --round 1"
        ),
        "artifacts": [str(out_dir / "results.json")],
        "notes": (
            f"Verdict: {verdict} (gate: |C-180|/180 <= {rel_tol} at all porosities). "
            f"Direct measurement of the Kozeny constant C(phi) from pore-scale D3Q19 "
            f"LBM Stokes flow through 100-particle monodisperse DEM packings "
            f"(d_lat=16 cells/d, tau0=0.8, blending=simple). Per-porosity C: "
            + ", ".join(f"phi={r['porosity']:.2f}: C={r['C_measured']:.1f} "
                        f"(err={r['rel_error']:.3f})" for r in per)
            + f". Jobs: cj14841 (phi 0.32-0.40), cj14842 (phi 0.44-0.48)."
        ),
    }
    (BENCH / "verdict.json").write_text(json.dumps(verdict_json, indent=2))
    print(f"merged {len(per)} porosity levels -> {out_dir / 'results.json'}")
    print(f"verdict: {verdict} -> {BENCH / 'verdict.json'}")
    for r in per:
        print(f"  phi={r['porosity']:.2f}: C={r['C_measured']:.1f} "
              f"rel_err={r['rel_error']:.3f} pass={r['pass']} "
              f"steps={r['steps']} conv={r['converged']}")


if __name__ == "__main__":
    main()
