#!/usr/bin/env python
"""m30613 probe: why does _stationary stop the m30559 seed-6107 mu_p=0.5 run?

The m30559 headline point (seed 1, mu_p=0.5, sigma=4000) stopped at
gamma=0.622 with ``traction stationary`` even though the traction is still
rising (window means 0.499/0.489/0.393).  This probe re-runs the point and
prints, at every ``stationarity_check_every`` step, the three _stationary
conditions (drift, two-window dev, post_peak) plus the tau_hist first/second
half maxima, so the premature-stop mechanism is visible on evidence.
"""
import argparse
import json
import os
import sys

BENCHMARK_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BENCHMARK_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from tensordem.shear_cell import ShearCellCase, prepare_bed, simulate_shear_cell
from tensordem.shear_cell import _drift_rel, _stationary

CASE_PATH = os.path.join(BENCHMARK_DIR, "case.json")


def load_case(path=None):
    with open(path or CASE_PATH) as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6107)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--sigma", type=float, default=4000.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    case = load_case()
    p = case["params"]
    p["protocol"] = case["protocol"]
    knots = {k: v for k, v in
             p["protocol"]["protocol_knots_not_in_spec"].items()
             if k in ShearCellCase.__dataclass_fields__}
    for k in ("stationarity_tol", "pre_consol_stress", "pre_consol_time"):
        knots.pop(k, None)

    c = ShearCellCase(
        radius=p["particle_radius_m"], density=p["particle_density_kg_m3"],
        mu=args.mu, restitution=p["restitution"],
        shear_velocity=p["shear_velocity_m_s"],
        shear_strain_target=p["shear_strain_target"],
        normal_stress=float(args.sigma),
        stationarity_tol=p["stationarity_tol"],
        seed=int(args.seed), sample_every=p["sample_every"],
        diagnostics=True, **knots,
    )
    bed = prepare_bed(c)
    out = simulate_shear_cell(c, bed=bed)

    tau = out["shear_stress_history"]
    print("mu_macro=%.4f  strain=%.3f  stop=%s  drift=%.4f"
          % (out["mu_macro"], out["shear_strain_reached"],
             out["shear_stop_reason"], out["shear_stress_drift_rel"]))
    print("n_tau_samples=%d" % len(tau))
    arr = np.asarray(tau, dtype=float)
    half = arr.size // 2
    print("first_half_max=%.1f  second_half_max=%.1f  post_peak=%s"
          % (arr[:half].max(), arr[half:].max() * 1.01,
             bool(arr[:half].max() >= arr[half:].max() * 1.01)))
    print("first_half_mean=%.1f  second_half_mean=%.1f"
          % (arr[:half].mean(), arr[half:].mean()))
    q = max(arr.size // 4, 2)
    print("quarter_means:", [round(float(arr[i*q:(i+1)*q].mean()), 1)
                             for i in range(4)])

    dt = c.timestep
    n_shear = max(int(round(c.shear_strain_target * c.fill_height
                            / c.shear_velocity / dt)), 1)
    check_every = max(int(c.stationarsity_check_every), 1)
    disp_hist = out["shear_strain_history"]
    print("\n_stationary replay (k -> gamma, drift, dev, post_peak, ok):")
    for i in range(len(tau)):
        k = i * c.sample_every
        if k >= n_shear - 1 and (k - (n_shear - 1)) % check_every == 0:
            hist = tau[:i + 1]
            ok, drift = _stationary(hist, c.stationarity_tol or 0.0)
            arr2 = np.asarray(hist, dtype=float)
            h2 = arr2.size // 2
            pp = bool(arr2[:h2].max() >= arr2[h2:].max() * 1.01)
            qq = max(arr2.size // 4, 2)
            dev = abs(float(arr2[-qq:].mean() - arr2[-2*qq:-qq].mean())
                      / max(abs(float(arr2[-qq:].mean())), 1e-30))
            print("  k=%6d gamma=%.3f drift=%+.4f dev=%.4f post_peak=%s ok=%s"
                  % (k, disp_hist[i], drift, dev, pp, ok))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump({"mu_macro": out["mu_macro"],
                       "strain": out["shear_strain_reached"],
                       "stop": out["shear_stop_reason"],
                       "drift": out["shear_stress_drift_rel"],
                       "n_tau": len(tau),
                       "first_half_max": float(arr[:half].max()),
                       "second_half_max": float(arr[half:].max()),
                       "post_peak": bool(arr[:half].max() >= arr[half:].max() * 1.01),
                       "quarter_means": [float(arr[i*q:(i+1)*q].mean()) for i in range(4)]},
                      fh, indent=2)
        print("\nwrote %s" % args.out)


if __name__ == "__main__":
    main()
