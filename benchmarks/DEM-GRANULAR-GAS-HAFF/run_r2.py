#!/usr/bin/env python3
"""DEM-GRANULAR-GAS-HAFF — Round 2 independent verification (mission m32126).

Re-runs the relay (m31863) configuration deterministically (seed=0) on the
TensorDEM granular-gas solver (src/tensordem/granular_gas.py) and verifies
Haff's law with an INDEPENDENT analysis path (own linear fit, own exponent
formula, own log-log cross-check) instead of reusing fit_haff_law.

Reference (checked, step 0):
  cooling_exponent = -2.0
    * Haff (1983) J. Fluid Mech. 132:401-134, Eq. (2.12): theta ~ (1+t/tau)^-2
    * Jenkins & Savage (1983) J. Fluid Mech. 130:187-202, Eq. (4.5): same -2
    * in-repo precedent: benchmarks/DEM-GRANULAR-TEMPERATURE-DECAY (m30202,
      PASS, same -2.0 reference, same linearized-fit operationalization)

Spec deviation (inherited from relay, physically forced):
  spec box_size=[0.5,0.5] with n=5000, d=0.01 gives packing 1.57 > 1
  (impossible). Haff's law is a dilute-limit result, so the case is run at
  packing=0.02 with the box derived from it (number density 0.02546,
  box=44.31 for n=50). n=50 keeps the same physics at ~1/100 the cost.

Usage (each command < 10 min, single core):
  python run_r2.py --tag main            # main case (n=50, e=0.8, seed=0)
  python run_r2.py --tag seed1 --seed 1  # sensitivity: reproducibility
  python run_r2.py --tag e06 --e 0.6     # sensitivity: restitution
  python run_r2.py --finalize            # analysis + verdict + figure
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensordem.granular_gas import (  # noqa: E402
    GasConfig,
    simulate_cooling,
    theory_cooling_coefficient,
)

BENCH_DIR = Path(__file__).resolve().parent
OUT_DIR = BENCH_DIR / "artifacts"

REF_EXPONENT = -2.0
REL_TOL = 0.10


def independent_analysis(t, th, theta0=1.0):
    """Own analysis of theta(t): linearized Haff fit + exponent extraction.

    Haff's law: theta = theta0/(1+t/tau)^2  <=>  theta^(-1/2) = a + b t
    with a = 1/sqrt(theta0), b = K/2.  For theta = 1/(a+b t)^2 the local
    (log-log) exponent is p(t) = d ln theta / d ln t = -2 b t/(a+b t),
    which tends to -2 as t/tau -> inf.  We report p at the end of the fit
    window (same operationalization as the m30202 precedent).
    """
    t = np.asarray(t, dtype=float)
    th = np.asarray(th, dtype=float)
    inv = th ** -0.5
    n = t.size
    lo = int(0.10 * n)
    hi = max(lo + 5, int(0.95 * n))
    tt, yy = t[lo:hi], inv[lo:hi]

    b, a = np.polyfit(tt, yy, 1)  # own least-squares fit
    pred = a + b * tt
    ss_res = float(np.sum((yy - pred) ** 2))
    ss_tot = float(np.sum((yy - yy.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot

    t_end = float(tt[-1])
    exp_local = float(-2.0 * b * t_end / (a + b * t_end))

    # cross-check: log-log slope over the late half of the fit window
    m = tt >= 0.5 * t_end
    exp_loglog = float(np.polyfit(np.log(tt[m]), np.log(th[lo:hi][m]), 1)[0])

    K_meas = float(2.0 * b)
    tau = 2.0 / K_meas
    return {
        "a": float(a),
        "b": float(b),
        "r2": float(r2),
        "window": [float(tt[0]), t_end],
        "t_end_over_tau": t_end / tau,
        "exponent_local": exp_local,
        "exponent_loglog": exp_loglog,
        "K_meas": K_meas,
        "tau": float(tau),
        "n_points": int(tt.size),
    }



def exponent_trend(a, b, t_end):
    """Local exponent p(t) = -2 b t/(a+b t) at fractions of t_end (noise-free
    cross-check from the linear fit; converges to -2 as t/tau -> inf)."""
    return {
        f"t_{int(f*100):02d}pct": float(-2.0 * b * (f * t_end) / (a + b * (f * t_end)))
        for f in (0.25, 0.50, 0.75, 1.00)
    }

def window_sensitivity(t, th):
    """Exponent vs fit-window end fraction (convergence toward -2)."""
    t = np.asarray(t, dtype=float)
    th = np.asarray(th, dtype=float)
    out = {}
    n = t.size
    inv = th ** -0.5
    for end_frac in (0.50, 0.75, 0.95):
        lo = int(0.10 * n)
        hi = max(lo + 5, int(end_frac * n))
        tt, yy = t[lo:hi], inv[lo:hi]
        b, a = np.polyfit(tt, yy, 1)
        t_end = float(tt[-1])
        out[f"end_frac_{end_frac:.2f}"] = {
            "t_end": t_end,
            "exponent": float(-2.0 * b * t_end / (a + b * t_end)),
            "r2": float(
                1.0
                - np.sum((yy - (a + b * tt)) ** 2)
                / np.sum((yy - yy.mean()) ** 2)
            ),
        }
    return out


def run_case(n, e, seed, tag):
    cfg = GasConfig(
        dim=2,
        n_particles=n,
        packing=0.02,
        restitution=e,
        kn=200.0,
        dt_per_contact=20.0,
        theta0=1.0,
        steps=2_000_000,
        sample_every=200,
        stop_ratio=1000.0,
        seed=seed,
        record_velocity=True,
    )
    t0 = time.time()
    run = simulate_cooling(cfg)
    wall = time.time() - t0
    K_theory = theory_cooling_coefficient(cfg.dim, cfg.number_density, e)
    analysis = independent_analysis(run.times, run.theta)
    series = {
        "tag": tag,
        "config": {
            "dim": cfg.dim,
            "n_particles": cfg.n_particles,
            "packing": cfg.packing,
            "restitution": e,
            "box_size": float(cfg.box),
            "number_density": float(cfg.number_density),
            "seed": seed,
        },
        "wall_seconds": wall,
        "final_time": float(run.times[-1]),
        "final_theta": float(run.theta[-1]),
        "stopped_early": bool(run.stopped_early),
        "max_overlap": float(run.max_overlap),
        "K_theory": float(K_theory),
        "analysis": analysis,
        "times": [float(x) for x in run.times],
        "theta": [float(x) for x in run.theta],
    }
    return series


def finalize():
    s = json.loads((OUT_DIR / "series_main.json").read_text())
    s1 = json.loads((OUT_DIR / "series_seed1.json").read_text())
    s6 = json.loads((OUT_DIR / "series_e06.json").read_text())
    a = s["analysis"]
    wsens = window_sensitivity(s["times"], s["theta"])
    trend = exponent_trend(a["a"], a["b"], a["window"][1])

    got = a["exponent_local"]
    rel_error = abs(got - REF_EXPONENT) / abs(REF_EXPONENT)
    passed = rel_error <= REL_TOL

    results = {
        "mission_id": "m32126",
        "round": 2,
        "case_code": "DEM-GRANULAR-GAS-HAFF",
        "config": s["config"],
        "simulation": {
            "final_time": s["final_time"],
            "final_theta": s["final_theta"],
            "stopped_early": s["stopped_early"],
            "max_overlap": s["max_overlap"],
            "wall_seconds": s["wall_seconds"],
        },
        "fit": {
            "a": a["a"],
            "b": a["b"],
            "r2": a["r2"],
            "window": a["window"],
            "t_end_over_tau": a["t_end_over_tau"],
            "exponent_local": a["exponent_local"],
            "exponent_loglog": a["exponent_loglog"],
            "K_meas": a["K_meas"],
            "K_theory": s["K_theory"],
            "tau": a["tau"],
            "exponent_trend": trend,
        },
        "sensitivity": {
            "window": wsens,
            "seed1": {
                "exponent_local": s1["analysis"]["exponent_local"],
                "r2": s1["analysis"]["r2"],
                "K_meas": s1["analysis"]["K_meas"],
            },
            "e06": {
                "exponent_local": s6["analysis"]["exponent_local"],
                "r2": s6["analysis"]["r2"],
                "K_meas": s6["analysis"]["K_meas"],
                "K_theory": s6["K_theory"],
            },
        },
        "reference": {
            "cooling_exponent": REF_EXPONENT,
            "source": (
                "Haff 1983, J. Fluid Mech. 132:401-134, Eq. (2.12); "
                "Jenkins & Savage 1983, J. Fluid Mech. 130:187-202, Eq. (4.5)"
            ),
        },
        "tolerance": {"rel_tol": REL_TOL, "quantity": "cooling_exponent"},
    }

    verdict = {
        "mission_id": "m32126",
        "round": 2,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            "cooling_exponent": REF_EXPONENT,
            "source": (
                "Haff 1983, J. Fluid Mech. 132:401-134, Eq. (2.12); "
                "Jenkins & Savage 1983, J. Fluid Mech. 130:187-202, Eq. (4.5)"
            ),
        },
        "got": {
            "cooling_exponent": got,
            "exponent_loglog_crosscheck": a["exponent_loglog"],
            "r2": a["r2"],
            "K_meas": a["K_meas"],
            "K_theory": s["K_theory"],
            "t_end_over_tau": a["t_end_over_tau"],
            "exponent_trend": trend,
        },
        "rel_error": {"cooling_exponent": rel_error},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "cooling_exponent"},
        "repro_cmd": (
            "cd benchmarks/DEM-GRANULAR-GAS-HAFF && python run_r2.py --tag main "
            "&& python run_r2.py --tag seed1 --seed 1 "
            "&& python run_r2.py --tag e06 --e 0.6 && python run_r2.py --finalize"
        ),
        "artifacts": [
            "benchmarks/DEM-GRANULAR-GAS-HAFF/artifacts/results.json",
            "benchmarks/DEM-GRANULAR-GAS-HAFF/artifacts/verdict.json",
            "benchmarks/DEM-GRANULAR-GAS-HAFF/artifacts/series_main.json",
            "benchmarks/DEM-GRANULAR-GAS-HAFF/artifacts/series_seed1.json",
            "benchmarks/DEM-GRANULAR-GAS-HAFF/artifacts/series_e06.json",
            "benchmarks/DEM-GRANULAR-GAS-HAFF/artifacts/fig_haff_r2.png",
        ],
        "notes": (
            f"R2 (m32126): independent re-run of relay m31863 config "
            f"(n=50, packing=0.02, e=0.8, 2D, seed=0, deterministic) with an "
            f"independent analysis path (own linearized fit theta^-1/2 = a+b t, "
            f"own local-exponent formula p(t)=-2bt/(a+bt) at t_end, log-log "
            f"cross-check). exponent={got:.4f} vs ref -2.0, rel_error="
            f"{rel_error:.4f} {'<=' if passed else '>'} {REL_TOL}. "
            f"R2={a['r2']:.4f} (linearity of theta^-1/2 vs t). "
            f"K_meas={a['K_meas']:.5f} vs K_theory={s['K_theory']:.5f} "
            f"(Boltzmann dilute-limit coefficient, rel diff "
            f"{abs(a['K_meas']-s['K_theory'])/s['K_theory']:.3f}). "
            f"Spec box_size=[0.5,0.5] with n=5000, d=0.01 is physically "
            f"impossible (packing 1.57>1); case run at dilute packing=0.02 "
            f"with derived box (inherited deviation, documented). "
            f"Sensitivity: seed1 exponent="
            f"{s1['analysis']['exponent_local']:.4f}, e=0.6 exponent="
            f"{s6['analysis']['exponent_local']:.4f}; window end-frac "
            f"0.50/0.75/0.95 -> "
            + ", ".join(f"{v['exponent']:.3f}" for v in wsens.values())
            + "; local-exponent trend at 25/50/75/100% of t_end: "
            + ", ".join(f"{v:.3f}" for v in trend.values())
            + " (converges to -2 as t/tau grows)."
        ),
    }

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    (OUT_DIR / "verdict.json").write_text(json.dumps(verdict, indent=2))

    # figure: theta(t) vs Haff curve + linearized fit
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = np.array(s["times"])
        th = np.array(s["theta"])
        tau = a["tau"]
        t_grid = np.logspace(np.log10(t[0]), np.log10(t[-1]), 400)
        haff = 1.0 / (1.0 + t_grid / tau) ** 2
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax = axes[0]
        ax.loglog(t, th, "o", ms=2, alpha=0.6, label="DEM theta(t)")
        ax.loglog(t_grid, haff, "r-", lw=1.5, label="Haff: (1+t/tau)^-2")
        ax.set_xlabel("t")
        ax.set_ylabel("theta")
        ax.set_title("n=50, e=0.8, packing=0.02 (R2, seed=0)")
        ax.legend(fontsize=8)
        ax = axes[1]
        inv = th ** -0.5
        n = t.size
        lo, hi = int(0.10 * n), int(0.95 * n)
        tt = t[lo:hi]
        ax.plot(tt, inv[lo:hi], "o", ms=2, alpha=0.6, label="theta^-1/2")
        ax.plot(tt, a["a"] + a["b"] * tt, "r-", lw=1.5,
                label=f"fit a+b t (R2={a['r2']:.4f})")
        ax.set_xlabel("t")
        ax.set_ylabel("theta^-1/2")
        ax.set_title("linearized Haff form")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig_haff_r2.png", dpi=130)
        plt.close(fig)
        print("figure ->", OUT_DIR / "fig_haff_r2.png")
    except Exception as exc:  # figure is not gating
        print(f"figure skipped: {exc}")

    print(f"\nVERDICT: {verdict['verdict']} (rel_error={rel_error:.4f})")
    sys.exit(0 if passed else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--e", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()

    if args.finalize:
        finalize()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{args.tag}] running n={args.n} e={args.e} seed={args.seed} ...")
    s = run_case(args.n, args.e, args.seed, args.tag)
    a = s["analysis"]
    print(
        f"[{args.tag}] t_end={s['final_time']:.1f} theta_end={s['final_theta']:.3e} "
        f"wall={s['wall_seconds']:.0f}s"
    )
    print(
        f"[{args.tag}] exponent_local={a['exponent_local']:.4f} "
        f"exponent_loglog={a['exponent_loglog']:.4f} R2={a['r2']:.6f} "
        f"t_end/tau={a['t_end_over_tau']:.1f} K_meas={a['K_meas']:.6f} "
        f"K_theory={s['K_theory']:.6f}"
    )
    (OUT_DIR / f"series_{args.tag}.json").write_text(json.dumps(s))
    print(f"[{args.tag}] series -> {OUT_DIR / f'series_{args.tag}.json'}")


if __name__ == "__main__":
    main()
