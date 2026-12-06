"""Shear-cell diagnostic: velocity profile + traction balance (m30408).

Run:  PYTHONPATH=src python3 probe_profile.py <variant> [gamma]
"""
import json, sys, time

import numpy as np

from tensordem.shear_cell import ShearCellCase, prepare_bed, simulate_shear_cell

GEOM = dict(box_width=0.080, box_depth=0.064, fill_height=0.080)
VARIANTS = {
    "v0_baseline": dict(sample_mode="point", tangential_damping_ratio=0.0, wall_spin_friction=False),
    "v1_block":    dict(sample_mode="block", tangential_damping_ratio=0.0, wall_spin_friction=False),
    "v2_dash":     dict(sample_mode="block", tangential_damping_ratio=0.37674, wall_spin_friction=False),
    "v4_spinfix":  dict(sample_mode="block", tangential_damping_ratio=0.37674, wall_spin_friction=True),
}


def main():
    variant = sys.argv[1]
    gamma = float(sys.argv[2]) if len(sys.argv) > 2 else 0.40
    opts = VARIANTS[variant]
    case = ShearCellCase(mu=0.5, mu_rolling=0.05, seed=6107, consol_time=0.04,
                         shear_strain_target=gamma, normal_stress=4000.0,
                         stationarity_tol=0.15, diagnostics=False,
                         profile_every=1000, profile_bins=12, **opts, **GEOM)
    t0 = time.time()
    bed = prepare_bed(case)
    out = simulate_shear_cell(case, bed=bed)
    tau = np.asarray(out["shear_stress_history"])
    floor = np.asarray(out["floor_shear_history"])
    n = len(tau)
    rec = {
        "variant": variant, "gamma": gamma,
        "mu_macro": out["mu_macro"], "sigma_pa": out["normal_stress_measured"],
        "tau_pa": out["shear_stress"], "drift_rel": out["shear_stress_drift_rel"],
        "valid": out["valid"], "invalid_reason": out["invalid_reason"],
        "tau_floor_pa": out["floor_shear_stress"],
        "tau_platen_vs_floor_rel": out["tau_platen_vs_floor_rel"],
        "secs": time.time() - t0,
        "profiles": out["velocity_profiles"],
        "tau_hist": tau.tolist(), "floor_hist": floor.tolist(),
        "sigma_hist": out["normal_stress_history"],
        "disp_hist": out["shear_strain_history"],
    }
    with open("probe_profile_%s_g%03d.json" % (variant, int(round(gamma * 100))), "w") as fh:
        json.dump(rec, fh)
    # console summary
    print("variant=%s gamma=%.2f mu_macro=%.5f tau=%.1f sigma=%.1f drift=%.4f valid=%s"
          % (variant, gamma, out["mu_macro"], out["shear_stress"],
             out["normal_stress_measured"], out["shear_stress_drift_rel"], out["valid"]))
    print("tau_floor(last half)=%.1f  tau_platen(last half)=%.1f"
          % (floor[n // 2:].mean(), tau[n // 2:].mean()))
    for pr in out["velocity_profiles"][::max(1, len(out["velocity_profiles"]) // 8)]:
        print("  gamma=%.3f  vx profile (bottom->top): %s"
              % (pr["gamma"], " ".join("%+.3f" % v for v in pr["vx_mean"])))


if __name__ == "__main__":
    main()