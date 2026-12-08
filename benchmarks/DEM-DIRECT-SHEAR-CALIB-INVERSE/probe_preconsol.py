#!/usr/bin/env python
"""m30613 probe: does the pre-consolidation phase change the measured mu_macro?

Runs the headline point (seed 0, mu_p=0.5, sigma_n=4000 Pa) twice:
  * ``pre_consol_stress=None``  (historical device, bit-identical to m30559)
  * ``pre_consol_stress=8000``  (the m30613 pre-compaction candidate)
and prints mu_macro, the G4 window table and the tau(gamma) quarter means so
the decision (keep / drop / tune the pre-consolidation) is made on evidence.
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


def run_one(p, mu, sigma, seed, pre_consol):
    """One headline point; returns the compact record."""
    knots = {k: v for k, v in
             p.get("protocol", {}).get("protocol_knots_not_in_spec", {}).items()
             if k in ShearCellCase.__dataclass_fields__}
    # These are controlled explicitly by this probe (single source of truth).
    for k in ("stationarity_tol", "pre_consol_stress", "pre_consol_time"):
        knots.pop(k, None)
    case = ShearCellCase(
        radius=p["particle_radius_m"],
        density=p["particle_density_kg_m3"],
        mu=mu,
        restitution=p["restitution"],
        shear_velocity=p["shear_velocity_m_s"],
        shear_strain_target=p["shear_strain_target"],
        normal_stress=float(sigma),
        stationarity_tol=p["stationarity_tol"],
        seed=int(seed),
        sample_every=p["sample_every"],
        diagnostics=True,
        pre_consol_stress=pre_consol,
        **knots,
    )
    bed = prepare_bed(case)
    out = simulate_shear_cell(case, bed=bed)
    tau = out["shear_stress_history"]
    sig = out["normal_stress_history"]
    win = {str(w): window_mu(tau, sig, w) for w in WINDOWS}
    return {
        "pre_consol": pre_consol,
        "mu_macro": out["mu_macro"],
        "sigma_pa": out["normal_stress_measured"],
        "tau_pa": out["shear_stress"],
        "drift_rel": out["shear_stress_drift_rel"],
        "valid": out["valid"],
        "invalid_reason": out["invalid_reason"],
        "strain_reached": out["shear_strain_reached"],
        "stop_reason": out["shear_stop_reason"],
        "window_table": win,
        "quarter_means": out["shear_window_quarter_means"],
        "bed_packing": bed["packing_fraction"],
        "bed_top": bed["bed_top"],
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
    for pre in (None, 8000.0):
        rec = run_one(p, args.mu, args.sigma, args.seed, pre)
        recs.append(rec)
        print("\n=== pre_consol=%s ===" % pre)
        print("  mu_macro=%.4f  sigma=%.1f Pa  tau=%.1f Pa  drift=%.4f  valid=%s"
              % (rec["mu_macro"], rec["sigma_pa"], rec["tau_pa"],
                 rec["drift_rel"], rec["valid"]))
        print("  strain_reached=%.3f  stop=%s" % (rec["strain_reached"],
                                                  rec["stop_reason"]))
        print("  window_table:", {k: round(v, 4) for k, v in rec["window_table"].items()})
        print("  quarter_means:", [round(q, 1) for q in rec["quarter_means"]])
        print("  bed_packing=%.4f  bed_top=%.4f  n_steps=%d"
              % (rec["bed_packing"], rec["bed_top"], rec["n_steps"]))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(recs, fh, indent=2)
        print("\nwrote %s" % args.out)


if __name__ == "__main__":
    main()
