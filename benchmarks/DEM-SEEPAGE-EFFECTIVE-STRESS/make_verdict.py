#!/usr/bin/env python
"""Write verdict.json for DEM-SEEPAGE-EFFECTIVE-STRESS (mission 32149, round 2).

All numbers are injected from results.json (zero-hand-copy).  Round 2 builds the
full spec-height column (0.5 m, 50 stacked 0.01 m close-packed cells, 57,300
particles) and gates the base effective stress on the **spec** reference
(4855.95 Pa at H = 0.5 m) -- not a self-chosen scaled reference as in round 1.
"""
from __future__ import annotations

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

GAMMA_PRIME = 9711.9
GAMMA_W = 9810.0
GAMMA_SAT = 19521.9
SIGMA_PRIME_H_SPEC = 4855.95
SPEC_HEIGHT = 0.5


def main() -> int:
    out_dir = pathlib.Path(__file__).resolve().parent / "artifacts"
    if "--output" in sys.argv:
        out_dir = pathlib.Path(sys.argv[sys.argv.index("--output") + 1])
    results = json.loads((out_dir / "results.json").read_text())
    m = results["measured"]
    c = results["comparison"]
    b = c["base"]

    # gates: the spec's physics requires the column to reproduce BOTH linear
    # profiles, so the verdict requires the base gate (spec reference, rel_tol
    # 10 %) AND the profile gate AND the pore-pressure gate.
    ss = results.get("solve_state", {})
    verdict = "PASS" if (b["pass"] and c["profile"]["pass"]
                         and c["pore_pressure"]["pass"]) else "FAIL"

    out = {
        "mission_id": 32149,
        "round": 2,
        "verdict": verdict,
        "ref": {
            "gamma_sat_n_per_m3": GAMMA_SAT,
            "gamma_prime_n_per_m3": GAMMA_PRIME,
            "gamma_w_n_per_m3": GAMMA_W,
            "effective_stress_at_base_pa": SIGMA_PRIME_H_SPEC,
            "column_height_m": SPEC_HEIGHT,
        },
        "got": {
            "base_effective_stress_pa": m["base_effective_stress_pa"],
            "porosity_measured": m["porosity_measured"],
            "bed_height_m": m["bed_height_m"],
            "gamma_prime_measured_n_per_m3": c["gamma_prime"]["measured_n_per_m3"],
            "profile_max_deviation_pct": c["profile"]["max_deviation_pct"],
            "pore_pressure_max_deviation_pct": c["pore_pressure"]["max_deviation_pct"],
            "n_particles": results["dem_config"]["n_particles"],
            "layers": results["dem_config"]["layers"],
            "settled": ss.get("settled"),
            "relax_steps_done": ss.get("relax_steps_done"),
            "base_over_weight": m["base_over_weight"],
        },
        "rel_error": {
            "effective_stress_at_base": b["rel_error"],
            "effective_stress_at_base_at_measured_height": b["rel_error_at_measured_height"],
            "gamma_prime": c["gamma_prime"]["rel_error"],
            "profile_max_deviation_pct": c["profile"]["max_deviation_pct"],
            "pore_pressure_max_deviation_pct": c["pore_pressure"]["max_deviation_pct"],
        },
        "tolerance": {
            "rel_tol": 0.1,
            "quantity": "effective_stress_at_base",
        },
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/run.py",
        "artifacts": [
            "benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/case.json",
            "benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/run.py",
            "benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/make_figures.py",
            "benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/artifacts/results.json",
            "benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/artifacts/fig_effective_stress.png",
            "benchmarks/DEM-SEEPAGE-EFFECTIVE-STRESS/artifacts/fig_pore_pressure.png",
            "tests/test_seepage_effective_stress_profile.py",
        ],
        "notes": (
            "Round 2 (m32149) fixes the round-1 (m32124) audit finding. Round 1 built a "
            "0.05 m column and scaled the base reference to the measured height "
            "(gamma'*H_dem = 481.77 Pa); the audit rejected that because the spec's "
            "effective_stress_at_base is 4855.95 Pa at H = 0.5 m. Round 2 builds the full "
            "0.5 m column (50 stacked 0.01 m close-packed cells, 57,300 particles) and "
            "gates on the spec reference. Three defects were fixed: (1) the case now "
            "reproduces the spec height instead of a 10x-shorter column with a scaled "
            "reference; (2) the library function "
            "tensordem.seepage.dem_measure.measured_effective_stress_profile built its "
            "Terzaghi reference as the cumulative solid weight from the base (the weight "
            "of material BELOW the cut) -- the mirror image of the correct profile; it "
            "now integrates the submerged weight of the material ABOVE each cut (regression "
            "test tests/test_seepage_effective_stress_profile.py fails pre-fix, passes "
            "post-fix); (3) the 50-layer column does not reach static equilibrium within "
            "one cluster job (L-BFGS stalls at base/weight ~0.80; the overdamped "
            "dynamic-relaxation finisher needs ~1e5 steps ~ 1.7 h), so the settler now "
            "checkpoints the particle positions every 10,000 steps and resumes across "
            "cluster jobs until the base carries >=98 % of the submerged weight and the "
            "profile matches within 10 %. The profile reference is the Terzaghi "
            "self-weight built from the measured local porosity profile (the column "
            "compacts 0.40 -> ~0.36 under self-weight, so the spec's constant gamma' is "
            "not the correct interior yardstick); the base gate remains the spec value "
            "4855.95 Pa, which at equilibrium equals (rho_s - rho_w) g times the "
            "conserved solid height and is porosity-independent."
        ),
    }
    (out_dir / "verdict.json").write_text(json.dumps(out, indent=2))
    print(f"verdict -> {out_dir / 'verdict.json'}  ({verdict})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
