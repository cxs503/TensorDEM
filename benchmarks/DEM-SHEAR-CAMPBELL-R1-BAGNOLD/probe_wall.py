#!/usr/bin/env python3
"""Probe: runtime per point at N=4000 + where the overlap-validity wall sits.

Runs a few (kn, gdot) points at fixed kn=1e4 with increasing gdot (decreasing
kappa) and reports kappa, tau, tau*, mean/max overlap, and the gate verdicts.
Used to size the full sweep and locate the inertial-branch wall.
"""
import sys, time, json
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from tensordem.elastic_limit_shear import ElasticLimitShearCase, simulate_plane_shear

N = 400
PHI = 0.80
DTF = 0.004
STRAIN = 1.4
FROM = 0.7
SEED = 20261112

def run(kn, gdot, seed=SEED):
    case = ElasticLimitShearCase(n_particles=N, solid_fraction=PHI, kn=kn,
                                 shear_rate=gdot, strain_total=STRAIN,
                                 strain_average_from=FROM, dt_factor=DTF,
                                 restitution=0.9, friction=0.0, seed=seed)
    t0 = time.time()
    out = simulate_plane_shear(case, verbose=False)
    dt = time.time() - t0
    return {
        "kn": kn, "gdot": gdot, "kappa": out["kappa"], "tau": out["tau"],
        "tau_star": out["tau_star"], "I": out["I"],
        "mean_overlap": out["mean_overlap_ratio"], "max_overlap": out["max_overlap_ratio"],
        "kinetic_share": out["kinetic_stress_share"],
        "gates": out["gates"], "runtime_s": dt,
    }

if __name__ == "__main__":
    rows = []
    for gdot in [50.0, 100.0, 200.0]:
        r = run(1.0e4, gdot)
        rows.append(r)
        print(json.dumps(r), flush=True)
    Path(__file__).with_name("probe_wall.json").write_text(json.dumps(rows, indent=1))
