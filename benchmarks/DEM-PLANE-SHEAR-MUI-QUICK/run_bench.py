#!/usr/bin/env python3
"""Run the full DEM-PLANE-SHEAR-MUI-QUICK benchmark (all 4 I values), m30633."""
import json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
for _p in (str(REPO / "src"), str(BENCH.parent / "plane_shear_mu_i")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, simulate
from reference_2d import mu_2d

I_range = [0.01, 0.05, 0.1, 0.2]
seed = 20261112
results = []
for I_target in I_range:
    case = PlaneShear2DCase(
        I_target=I_target, seed=seed, n_particles=200,
        radius=0.005, width=0.20, gap=0.108,
        normal_stress=1000.0, density=2500.0,
        kn=1.0e5, kt_ratio=0.5, zeta=0.2,
        mu_p=0.4, mu_rolling=0.0,
        settle_time_units=5.0, shear_settle_strain=0.1,
        strain_measure=0.2, sample_every=20,
        init_mode='random', polydispersity=0.25,
        wall_translate=True,
    )
    out = simulate(case, progress=False)
    mu_bulk = out.get("mu_bulk"); phi_gap = out.get("phi_gap")
    I_bulk = out.get("I_bulk"); p_bulk = out.get("p_bulk")
    mu_ref = mu_2d(I_target)
    rel = abs(mu_bulk - mu_ref)/mu_ref if mu_ref else float('nan')
    results.append({"I_target": I_target, "mu_bulk": mu_bulk,
                    "phi_gap": phi_gap, "I_bulk": I_bulk, "p_bulk": p_bulk,
                    "mu_ref": mu_ref, "rel_error_mu": rel,
                    "pass": rel <= 0.1})
    print(f"I={I_target}: mu={mu_bulk:.4f} ref={mu_ref:.4f} rel={rel:.4f} "
          f"I_bulk={I_bulk:.4f} p_bulk={p_bulk:.1f} pass={rel<=0.1}", flush=True)

out_path = BENCH / "results.json"
out_path.write_text(json.dumps(results, indent=2))
all_pass = all(r["pass"] for r in results)
verdict = "PASS" if all_pass else "FAIL"
verdict_data = {
    "mission_id": "m30633", "round": 2, "verdict": verdict,
    "ref": {"mu_min_2d": 0.22, "b_2d": 1.0, "nu_max_2d": 0.81, "a_dilatancy_2d": 0.3,
            "source": "da Cruz et al. 2005 Phys. Rev. E 72:021309 Eqs. (13)-(14)"},
    "got": {r["I_target"]: {"mu_bulk": r["mu_bulk"], "phi_gap": r["phi_gap"],
                            "I_bulk": r["I_bulk"], "p_bulk": r["p_bulk"]} for r in results},
    "rel_error": {r["I_target"]: r["rel_error_mu"] for r in results},
    "tolerance": {"rel_tol": 0.1, "quantity": "mu_bulk"},
    "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-QUICK/run.py",
    "artifacts": [str(out_path)],
    "notes": "m30633 round-2: lattice-seed fix + spec-parameter runner"
}
vp = BENCH / "verdict.json"
vp.write_text(json.dumps(verdict_data, indent=2))
print(f"Verdict: {verdict}")
