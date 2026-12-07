#!/usr/bin/env python3
"""DEM-PLANE-SHEAR-MUI-QUICK benchmark run for m30633.

2-D disk plane-shear cell: bulk friction mu_bulk vs the da Cruz et al. 2005
linear law mu*(I) = 0.22 + 1.0*I (Eq. 14) and nu(I) = 0.81 - 0.3*I (Eq. 13).

Round-35 fix (m30633): the round-1 runner used n_particles=100 in a cell that
needs ~270 grains at the target density, so the seeded lattice was ~3x
under-filled and the constant-P servo could never build up P (p_bulk ~ 70 Pa
vs 1000 Pa).  The runner now uses the spec n_particles=200, a cell sized for
that count, the default contact stiffness/damping (kn=1e5, zeta=0.2) and a
moderate polydispersity (w=0.25) so the packing is disordered (the da Cruz
law is stated for polydisperse disks, up to 50 %).
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
SHEAR_SCRIPT = BENCH_DIR.parent / "plane_shear_mu_i" / "plane_shear_2d.py"

for _p in (str(REPO / "src"), str(SHEAR_SCRIPT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, simulate
from reference_2d import mu_2d, verify_provenance

prov = verify_provenance()
print(f"Provenance: {prov.digest}")

I_range = [0.01, 0.05, 0.1, 0.2]
seed = 20261112
results = []

for I_target in I_range:
    print(f"\nRunning I={I_target}...")
    case = PlaneShear2DCase(
        I_target=I_target, seed=seed, n_particles=200,
        radius=0.005, width=0.20, gap=0.108,
        normal_stress=1000.0, density=2500.0,
        kn=1.0e5, kt_ratio=0.5, zeta=0.2,
        mu_p=0.4, mu_rolling=0.0,
        settle_time_units=5.0, shear_settle_strain=0.2,
        strain_measure=0.3, sample_every=20,
        init_mode="random", polydispersity=0.25,
        wall_translate=True,
    )
    out = simulate(case, progress=True)
    mu_bulk = out.get("mu_bulk")
    phi_gap = out.get("phi_gap")
    I_bulk = out.get("I_bulk")
    p_bulk = out.get("p_bulk")
    mu_ref = mu_2d(I_target)
    rel_error_mu = abs(mu_bulk - mu_ref) / mu_ref if mu_ref else float("nan")
    results.append({
        "I_target": I_target, "mu_bulk": mu_bulk, "phi_gap": phi_gap,
        "I_bulk": I_bulk, "p_bulk": p_bulk, "mu_ref": mu_ref,
        "rel_error_mu": rel_error_mu, "pass": rel_error_mu <= 0.1
    })
    print(f"  mu_bulk={mu_bulk:.4f}, mu_ref={mu_ref:.4f}, "
          f"rel_err={rel_error_mu:.4f}, I_bulk={I_bulk:.4f}, "
          f"p_bulk={p_bulk:.1f}, pass={rel_error_mu <= 0.1}")

out_path = BENCH_DIR / "results.json"
out_path.write_text(json.dumps(results, indent=2))
print(f"\nResults: {out_path}")

all_pass = all(r["pass"] for r in results)
verdict = "PASS" if all_pass else "FAIL"
print(f"Verdict: {verdict}")

verdict_path = BENCH_DIR / "verdict.json"
verdict_data = {
    "mission_id": "m30633", "round": 2, "verdict": verdict,
    "ref": {"mu_min_2d": 0.22, "b_2d": 1.0, "nu_max_2d": 0.81, "a_dilatancy_2d": 0.3,
            "source": "da Cruz et al. 2005 Phys. Rev. E 72:021309 Eqs. (13)-(14)"},
    "got": {r["I_target"]: {"mu_bulk": r["mu_bulk"], "phi_gap": r["phi_gap"],
                            "I_bulk": r["I_bulk"], "p_bulk": r["p_bulk"]}
            for r in results},
    "rel_error": {r["I_target"]: r["rel_error_mu"] for r in results},
    "tolerance": {"rel_tol": 0.1, "quantity": "mu_bulk"},
    "repro_cmd": f"PYTHONPATH=src python {BENCH_DIR}/run.py",
    "artifacts": [str(out_path), str(verdict_path)],
    "notes": f"Provenance: {prov.as_dict()['source']}"
}
verdict_path.write_text(json.dumps(verdict_data, indent=2))
print(f"Verdict: {verdict_path}")
