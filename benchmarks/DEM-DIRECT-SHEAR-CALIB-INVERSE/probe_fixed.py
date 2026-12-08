#!/usr/bin/env python
"""m30613 probe: fixed-rate pre-consolidation vs servo (determinism + mu).

Runs the headline point (seed 0, mu_p=0.5, sigma_n=4000 Pa) with:
  * ``pre_consol=None``            (historical device)
  * ``pre_consol=8000, mode=servo`` (m30613 servo candidate)
  * ``pre_consol=8000, mode=fixed`` (m30613 deterministic candidate)
and prints mu_macro, the G4 window table and the tau(gamma) quarter means.
"""
import argparse
import json
import os
import sys

BENCHMARK_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BENCHMARK_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tensordem.shear_cell import ShearCellCase, prepare_bed, simulate_shear_cell

CASE_PATH = os.path.join(BENCHMARK_DIR, "case.json")
WINDOWS = (20, 30, 50, 70, 90, 100)


def load_case(path=None):
    with open(path or CASE_PATH) as fh:
        return json.load(fh)


def window_mu(tau_hist, sig_hist, pct):
    n = len(tau_hist)
    if n == 0:
        return float("nan")
    k = max(1, int(round(n * pct / 100.0)))
    tau = tau_hist[-k:]
    sig = sig_hist[-k:]
    m = float(sum(sig) / len(sig))
    if m <= 0.0:
        return float("nan")
    return float(sum(tau) / len(tau)) / m


def run_one(p, mu, sigma, seed, pre_consol, mode="servo", rate=0.05):
    knots = {k: v for k, v in
             p.get("protocol", {}).get("protocol_knots_not_in_spec", {}).items()
             if k in ShearCellCase.__dataclass_fields__}
    for k in ("stationarity_tol", "pre_consol_stress", "pre_consol_time",
              "pre_consol_mode", "pre_consol_rate"):
        knots.pop(k, None)
    case = ShearCellCase(
        radius=p["particle_radius_m"], density=p["particle_density_kg_m3"],
        mu=mu, restitution=p["restitution"],
        shear_velocity=p["shear_velocity_m_s"],
        shear_strain_target=p["shear_strain_target"],
        normal_stress=float(sigma), stationarity_tol=p["stationarity_tol"],
        seed=int(seed), sample_every=p["sample_every"], diagnostics=True,
        pre_consol_stress=pre_consol, pre_consol_mode=mode,
        pre_consol_rate=rate, **knots,
    )
    bed = prepare_bed(case)
    out = simulate_shear_cell(case, bed=bed)
    tau = out["shear_stress_history"]
    sig = out["normal_stress_history"]
    win = {str(w): window_mu(tau, sig, w) for w in WINDOWS}
    return {
        "pre_consol": pre_consol, "mode": mode, "rate": rate,
        "mu_macro": out["mu_macro"], "sigma_pa": out["normal_stress_measured"],
        "tau_pa": out["shear_stress"], "drift_rel": out["shear_stress_drift_rel"],
        "valid": out["valid"], "invalid_reason": out["invalid_reason"],
        "strain_reached": out["shear_strain_reached"],
        "stop_reason": out["shear_stop_reason"], "window_table": win,
        "quarter_means": out["shear_window_quarter_means"],
        "bed_packing": bed["packing_fraction"], "bed_top": bed["bed_top"],
        "n_steps": out["total_steps"],
    }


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

    recs = []
    for pre, mode in ((None, "servo"), (8000.0, "servo"), (8000.0, "fixed")):
        rec = run_one(p, args.mu, args.sigma, args.seed, pre, mode)
        recs.append(rec)
        print("\n=== pre_consol=%s mode=%s ===" % (pre, mode))
        print("  mu_macro=%.4f  sigma=%.1f Pa  tau=%.1f Pa  drift=%.4f  valid=%s"
              % (rec["mu_macro"], rec["sigma_pa"], rec["tau_pa"],
                 rec["drift_rel"], rec["valid"]))
        print("  strain=%.3f  stop=%s" % (rec["strain_reached"], rec["stop_reason"]))
        print("  window:", {k: round(v, 4) for k, v in rec["window_table"].items()})
        print("  quarters:", [round(q, 1) for q in rec["quarter_means"]])
        print("  bed_packing=%.4f  n_steps=%d" % (rec["bed_packing"], rec["n_steps"]))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(recs, fh, indent=2)
        print("\nwrote %s" % args.out)


if __name__ == "__main__":
    main()
