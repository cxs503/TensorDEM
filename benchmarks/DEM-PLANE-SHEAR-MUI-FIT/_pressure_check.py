#!/usr/bin/env python3
"""Single-point pressure check for DEM-PLANE-SHEAR-MUI-FIT (m31369)."""
import sys, json
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO/'src'), str(REPO/'benchmarks'/'plane_shear_mu_i')):
    if _p not in sys.path: sys.path.insert(0, _p)
from plane_shear_2d import PlaneShear2DCase, simulate

settle = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
I = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
case = PlaneShear2DCase(
    I_target=I, seed=20261112, n_particles=800,
    radius=0.005, width=0.40, gap=0.21,
    normal_stress=1000.0, density=2500.0,
    kn=1.0e5, kt_ratio=0.5, zeta=0.2,
    mu_p=0.4, mu_rolling=0.0,
    settle_time_units=settle, shear_settle_strain=0.2,
    strain_measure=0.3, sample_every=20,
    init_mode="random", polydispersity=0.25,
    wall_translate=True,
)
out = simulate(case, progress=True)
print(json.dumps({
    "settle": settle, "I_target": I,
    "I_bulk": out["I_bulk"], "mu_bulk": out["mu_bulk"],
    "p_bulk": out["p_bulk"], "p_wall": out["p_wall"],
    "phi_gap": out["phi_gap"], "sigma_yy_over_P": out["sigma_yy_over_P"],
    "duration_s": out["duration_s"], "settle_steps": out["settle_steps"],
    "measure_samples": out["measure_samples"],
    "n_free": out["n_free"], "n_wall_per_row": out["n_wall_per_row"],
    "dt": out["dt"], "drift_z_mu_bulk": out.get("drift_z_mu_bulk"),
}, indent=2))
