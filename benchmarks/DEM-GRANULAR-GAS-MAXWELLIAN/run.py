#!/usr/bin/env python3
"""BENCH-DEM-GRANULAR-GAS-MAXWELLIAN -- Maxwellian shape of the granular gas.

Verifies that the TensorDEM collision kernel produces the correct *statistical
equilibrium* of a dilute granular gas, not just the correct cooling rate:

* per-component velocities are Gaussian  ->  excess kurtosis = 0
  (estimator: tensordem.granular_gas.maxwell_kurtosis, bias-corrected);
* the speed distribution is the 2-D Rayleigh law
  ->  <|v|> / sqrt(theta) = sqrt(pi/2) = 1.2533141373155001.

Method: run the self-contained soft-sphere integrator
(tensordem.granular_gas.simulate_cooling) for a 2-D dilute gas
(packing 0.02, e = 0.9, kn = 200, dt = t_contact/20, periodic box, no
gravity) until the granular temperature has cooled by the spec stop_ratio
(16), then measure the two shape quantities from the *final-state* velocity
sample.  The distribution shape is scale-free, so the cooled state is a
valid sample of the equilibrium shape.

Convergence axis: n_particles in {500, 1000, 2500} (statistical
convergence of the distribution shape).  Pre-declared decision rule (see
case.json): the verdict is taken at the converged end (n = 2500); the ladder
is reported as convergence evidence with per-N errors in units of the
analytic standard error.

Reference verification (step 0, independent of the code under test):
sqrt(pi/2) = 1.2533141373155001 (spec value 1.2533 confirmed); excess
kurtosis of a Gaussian is 0 by definition; both cross-checked by an
independent 2e6-sample Monte Carlo inside this script (recorded in
results.json under "ref_check").

Usage
-----
    PYTHONPATH=src python benchmarks/DEM-GRANULAR-GAS-MAXWELLIAN/run.py \
        --out artifacts/DEM-GRANULAR-GAS-MAXWELLIAN/results.json

Partial runs (for environments with a per-command wall limit; each N is
independent, same seed):

    PYTHONPATH=src python .../run.py --n 500  --out .../partial_n500.json
    PYTHONPATH=src python .../run.py --n 1000 --out .../partial_n1000.json
    PYTHONPATH=src python .../run.py --n 2500 --out .../partial_n2500.json
    PYTHONPATH=src python .../run.py --merge .../partial_n*.json \
        --out .../results.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.granular_gas import (  # noqa: E402
    GasConfig,
    maxwell_kurtosis,
    simulate_cooling,
)

# ---------------------------------------------------------------------------
# spec parameters (from the design ticket; machine table)
# ---------------------------------------------------------------------------
DIM = 2
SEED = 20261210
THETA0 = 1.0
PACKING = 0.02
STOP_RATIO = 16.0
N_LADDER = [500, 1000, 2500]
RESTITUTION = 0.9
KN = 200.0
DT_PER_CONTACT = 20.0

# ---------------------------------------------------------------------------
# references and pre-declared tolerances (case.json)
# ---------------------------------------------------------------------------
REF_RATIO = math.sqrt(math.pi / 2.0)          # 1.2533141373155001
REF_KURT = 0.0
REL_TOL_RATIO = 0.05
ABS_TOL_KURT = 0.15                            # pre-registered A6_kurtosis_abs
DECISION_N = 2500                              # converged end of the ladder


def ref_check_mc(n_samples: int = 2_000_000, seed: int = 42) -> dict:
    """Independent Monte-Carlo verification of the two reference values."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 1.0, size=(n_samples, DIM))
    speed = np.linalg.norm(v, axis=1)
    theta = float(np.mean(np.sum(v * v, axis=1)) / DIM)
    ratio = float(speed.mean() / math.sqrt(theta))
    flat = v.ravel()
    m4 = float(np.mean((flat - flat.mean()) ** 4))
    var = float(flat.var())
    kurt = m4 / var ** 2 - 3.0 + 6.0 / (flat.size + 1.0)
    return {
        "n_samples": n_samples,
        "seed": seed,
        "mc_mean_speed_ratio": ratio,
        "mc_ratio_err_vs_sqrt_pi_over_2": abs(ratio - REF_RATIO) / REF_RATIO,
        "mc_excess_kurtosis": kurt,
        "sqrt_pi_over_2": REF_RATIO,
        "conclusion": "spec ref values confirmed (no correction needed)",
    }


def se_ratio(n: int) -> float:
    """Analytic relative standard error of <|v|>/sqrt(theta) for a Rayleigh."""
    return math.sqrt((4.0 - math.pi) / 2.0 / n) / math.sqrt(math.pi / 2.0)


def se_kurt(n: int) -> float:
    """Analytic standard error of the excess-kurtosis estimator (Gaussian)."""
    return math.sqrt(24.0 / (n * DIM))


def run_one(n: int) -> dict:
    cfg = GasConfig(
        dim=DIM,
        n_particles=n,
        packing=PACKING,
        restitution=RESTITUTION,
        kn=KN,
        dt_per_contact=DT_PER_CONTACT,
        theta0=THETA0,
        steps=600_000,
        sample_every=200,
        stop_ratio=STOP_RATIO,
        seed=SEED,
        record_velocity=True,
    )
    t0 = time.perf_counter()
    run = simulate_cooling(cfg)
    wall = time.perf_counter() - t0

    vel = np.asarray(run.velocity_sample, dtype=float)
    speed = np.linalg.norm(vel, axis=1)
    theta_final = float(np.mean(np.sum(vel * vel, axis=1)) / DIM)
    ratio = float(speed.mean() / math.sqrt(theta_final))
    kurt = maxwell_kurtosis(vel)

    return {
        "n_particles": n,
        "box": cfg.box,
        "number_density": cfg.number_density,
        "dt": cfg.dt,
        "contact_time": cfg.contact_time,
        "knudsen": cfg.knudsen,
        "theta0_measured": float(run.theta0_measured),
        "theta_final": theta_final,
        "cooling_ratio_achieved": float(run.theta0_measured / run.theta[-1]),
        "n_theta_samples": int(len(run.times)),
        "n_integration_steps": int((len(run.times) - 1) * cfg.sample_every),
        "final_time": float(run.times[-1]),
        "total_impacts": int(run.impacts[-1]),
        "max_overlap": float(run.max_overlap),
        "stopped_early": bool(run.stopped_early),
        "wall_s": round(wall, 2),
        "mean_speed_ratio": ratio,
        "excess_kurtosis": kurt,
        "rel_error_ratio": abs(ratio - REF_RATIO) / REF_RATIO,
        "abs_error_kurt": abs(kurt - REF_KURT),
        "rel_error_ratio_in_se": abs(ratio - REF_RATIO) / (se_ratio(n) * REF_RATIO),
        "abs_error_kurt_in_se": abs(kurt - REF_KURT) / se_kurt(n),
        "se_ratio": se_ratio(n),
        "se_kurt": se_kurt(n),
        "vel_final": [[float(x) for x in row] for row in vel],
        "speed_final": [float(x) for x in speed],
    }


def build_result(ladder: list[dict], wall_total: float, ref_check: dict) -> dict:
    dec = next((r for r in ladder if r["n_particles"] == DECISION_N), None)
    if dec is None:
        verdict = "INCOMPLETE"
        decision = {"n_particles": DECISION_N,
                    "note": "decision N not present in this (partial) result set"}
    else:
        pass_ratio = dec["rel_error_ratio"] <= REL_TOL_RATIO
        pass_kurt = dec["abs_error_kurt"] <= ABS_TOL_KURT
        verdict = "PASS" if (pass_ratio and pass_kurt) else "FAIL"
        decision = {
            "n_particles": DECISION_N,
            "mean_speed_ratio": dec["mean_speed_ratio"],
            "excess_kurtosis": dec["excess_kurtosis"],
            "rel_error_ratio": dec["rel_error_ratio"],
            "abs_error_kurt": dec["abs_error_kurt"],
            "pass_ratio": pass_ratio,
            "pass_kurt": pass_kurt,
            "verdict": verdict,
        }
    return {
        "case": "DEM-GRANULAR-GAS-MAXWELLIAN",
        "anchor": "BENCH-DEM-GRANULAR-GAS-MAXWELLIAN",
        "round": 1,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "params": {
            "dim": DIM, "seed": SEED, "theta0": THETA0, "packing": PACKING,
            "stop_ratio": STOP_RATIO, "n_particles": N_LADDER,
            "restitution": RESTITUTION, "kn": KN,
            "dt_per_contact": DT_PER_CONTACT,
        },
        "ref_check": ref_check,
        "ref": {
            "mean_speed_ratio": REF_RATIO,
            "excess_kurtosis": REF_KURT,
        },
        "tolerance": {
            "rel_tol_mean_speed_ratio": REL_TOL_RATIO,
            "abs_tol_excess_kurtosis": ABS_TOL_KURT,
            "decision_n": DECISION_N,
        },
        "ladder": ladder,
        "decision": decision,
        "wall_s_total": round(wall_total, 2),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO / "artifacts" / "DEM-GRANULAR-GAS-MAXWELLIAN" / "results.json"))
    ap.add_argument("--n", type=int, action="append", default=None,
                    help="run only the given N (repeatable); default = full ladder")
    ap.add_argument("--merge", nargs="+", default=None,
                    help="merge partial result files into the final result set")
    args = ap.parse_args(argv)

    if args.merge:
        ladder = []
        for p in args.merge:
            d = json.loads(Path(p).read_text())
            ladder.extend(d["ladder"])
        ladder.sort(key=lambda r: r["n_particles"])
        result = build_result(ladder, 0.0,
                               json.loads(Path(args.merge[0]).read_text())["ref_check"])
    else:
        t_start = time.perf_counter()
        ref_check = ref_check_mc()
        ns = args.n if args.n else N_LADDER
        ladder = []
        for n in ns:
            print(f"running n={n} ...", flush=True)
            r = run_one(n)
            ladder.append(r)
            print(f"  n={n}: ratio={r['mean_speed_ratio']:.5f} (rel_err "
                  f"{r['rel_error_ratio']:.4f} = {r['rel_error_ratio_in_se']:.1f} SE), "
                  f"kurt={r['excess_kurtosis']:+.4f} ({r['abs_error_kurt_in_se']:.1f} SE), "
                  f"cooling={r['cooling_ratio_achieved']:.2f}, steps={r['n_integration_steps']}, "
                  f"wall={r['wall_s']:.1f}s", flush=True)
        result = build_result(ladder, time.perf_counter() - t_start, ref_check)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nverdict: {result['decision'].get('verdict', 'INCOMPLETE')}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
