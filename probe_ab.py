"""A/B probe for the direct-shear macro-friction measurement (m30408).

Usage:  PYTHONPATH=src python3 probe_ab.py <variant> [gamma]

Variants
  v0_baseline    historical model, point sampling
  v1_block       + block (anti-aliased) traction sampling
  v2_dash        + tangential dashpot (zeta_t = zeta_n) on pair and wall contacts
  v3_spin        + wall contact-point kinematics include the particle spin
"""
import json, math, sys, time

import numpy as np

from tensordem.shear_cell import ShearCellCase, prepare_bed, simulate_shear_cell

GEOM = dict(box_width=0.080, box_depth=0.064, fill_height=0.080)
VARIANTS = {
    "v0_baseline": dict(sample_mode="point", tangential_damping_ratio=0.0, wall_spin_friction=False),
    "v1_block":    dict(sample_mode="block", tangential_damping_ratio=0.0, wall_spin_friction=False),
    "v2_dash":     dict(sample_mode="block", tangential_damping_ratio=0.37674, wall_spin_friction=False),
    "v3_spin":     dict(sample_mode="block", tangential_damping_ratio=0.37674, wall_spin_friction=True),
    "v4_spinfix":  dict(sample_mode="block", tangential_damping_ratio=0.37674, wall_spin_friction=True),
    # exact normal-mode damping ratio zeta = |ln e|/sqrt(pi^2+ln^2 e), e = 0.3
    "v5_dashnorm": dict(sample_mode="block", tangential_damping_ratio=0.357857, wall_spin_friction=False),
    "v6_dashnorm_spin": dict(sample_mode="block", tangential_damping_ratio=0.357857, wall_spin_friction=True),
    # the DECLARED benchmark configuration (case.json protocol_knots_not_in_spec)
    "v7_final": dict(sample_mode="block", tangential_damping_ratio=0.357857, wall_spin_friction=True),
}


def spectrum(tau_hist, dt_sample):
    """Dominant fluctuation frequency + relative RMS of the sampled traction."""
    a = np.asarray(tau_hist, dtype=float)
    if a.size < 32:
        return {"n": int(a.size)}
    a = a - a.mean()
    win = np.hanning(a.size)
    spec = np.abs(np.fft.rfft(a * win)) ** 2
    freqs = np.fft.rfftfreq(a.size, d=dt_sample)
    k = int(np.argmax(spec[1:])) + 1
    return {
        "n": int(a.size),
        "dt_sample_s": dt_sample,
        "tau_mean": float(np.mean(a)),
        "tau_rms_fluct_rel": float(np.std(a) / abs(np.mean(np.asarray(tau_hist))) if np.mean(np.asarray(tau_hist)) else float("nan")),
        "dom_freq_hz": float(freqs[k]),
        "dom_freq_over_sampling": float(freqs[k] / (1.0 / dt_sample)),
        "spec_frac_at_dominant": float(spec[k] / max(spec[1:].sum(), 1e-30)),
    }


def main():
    variant = sys.argv[1]
    gamma = float(sys.argv[2]) if len(sys.argv) > 2 else 0.40
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 6107
    opts = VARIANTS[variant]
    case = ShearCellCase(
        mu=0.5, mu_rolling=0.05, seed=seed, consol_time=0.04,
        shear_strain_target=gamma, normal_stress=4000.0,
        stationarity_tol=0.15, diagnostics=False, **opts, **GEOM)
    t0 = time.time()
    bed = prepare_bed(case)
    t_bed = time.time() - t0
    t0 = time.time()
    out = simulate_shear_cell(case, bed=bed)
    t_shear = time.time() - t0
    dt_s = case.sample_every * case.timestep
    rec = {
        "variant": variant, "gamma": gamma, "seed": seed,
        "mu_macro": out["mu_macro"],
        "sigma_pa": out["normal_stress_measured"],
        "tau_pa": out["shear_stress"],
        "drift_rel": out["shear_stress_drift_rel"],
        "valid": out["valid"], "invalid_reason": out["invalid_reason"],
        "packing_fraction": bed["packing_fraction"],
        "bed_top": bed["bed_top"], "n_particles": bed["n_particles"],
        "bed_steps": bed["steps"], "total_steps": out["total_steps"],
        "secs": {"bed": t_bed, "shear": t_shear},
        "spectrum": spectrum(out["shear_stress_history"], dt_s),
        "tau_first_half_mean": float(np.mean(out["shear_stress_history"][:len(out["shear_stress_history"]) // 2])),
        "tau_second_half_mean": float(np.mean(out["shear_stress_history"][len(out["shear_stress_history"]) // 2:])),
        "sigma_hist_mean": float(np.mean(out["normal_stress_history"])),
    }
    print(json.dumps(rec, indent=1))
    with open("probe_ab_%s_g%03d_s%d.json" % (variant, int(round(gamma * 100)), seed), "w") as fh:
        json.dump(rec, fh, indent=1)
    with open("probe_hist_%s_g%03d_s%d.json" % (variant, int(round(gamma * 100)), seed), "w") as fh:
        json.dump({"tau": out["shear_stress_history"], "sigma": out["normal_stress_history"],
                   "disp": out["shear_strain_history"], "floor": out["floor_shear_history"]}, fh)


if __name__ == "__main__":
    main()