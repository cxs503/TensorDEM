"""
TensorDEM: Direct-Shear Inverse Calibration Benchmark (R2)
===========================================================
CASE: DEM-DIRECT-SHEAR-CALIB-WIDE

Inverse calibration of a DEM direct-shear cell (Yoon 2007 method):
given a pre-declared target macroscopic friction mu_macro = 0.38
(GDR MiDi quasi-static band 0.36-0.40 for dense packed spheres), find
the contact friction mu_p that reproduces it, using a wider calibration
ladder (mu_p = 0.2-1.0 in 0.1 steps) with a pre-declared
monotonicity/saturation gate.

This R2 implementation reuses the *existing* TensorDEM capability
``tensordem.shear_cell`` (stress-servo platen + rough floor + HCP fill),
which is the proper direct-shear measurement device in the ``src/``
package.  R1 (m34869) used the toy ``TensorDEM/core/engine.py`` which
lacks flat-wall boundaries and a stress servo; that is the recorded
ecosystem gap.

Protocol (per ``tensordem.shear_cell``):
  1. HCP fill of the box, gravity collapse + strongly-damped settle
     (deterministic bed, seed 20261112).
  2. Consolidation under a load-controlled stress servo (platen holds
     sigma_n = 4000 Pa).
  3. Shear: platen advances at shear_velocity while the servo keeps
     sigma_n on target; tau and sigma_n are sampled.
  4. mu_macro = tau / sigma_n (steady-state mean over the shear window).

Gate (pre-declared):
  - mu_macro(mu_p) must be monotone non-decreasing.
  - Must saturate (plateau) at high mu_p.
  - A ladder point is accepted only if |mu_macro - 0.38| <= 0.1*0.38.

All quantities SI (m, kg, s, N, Pa).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Import the existing TensorDEM capability (src/tensordem)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "..", "..", "src")
if os.path.isdir(_SRC):
    sys.path.insert(0, _SRC)
else:
    # fallback: repo root/src
    _ROOT = os.path.join(_HERE, "..", "..", "..")
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from tensordem.shear_cell import (  # noqa: E402
    ShearCellCase,
    simulate_shear_cell,
    prepare_bed,
)

# ---------------------------------------------------------------------------
# Pre-declared configuration (from the case spec, machine-entered)
# ---------------------------------------------------------------------------
TARGET_MU_MACRO = 0.38          # GDR MiDi / Jop 2006 quasi-static band
REL_TOL = 0.1                   # |got - ref| / |ref| <= 0.1
SIGMA_N_PA = 4000.0             # servo target normal stress
SEED = 20261112
LADDER = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# Geometry: HCP fill in a box that yields ~1000 spheres (r = 2 mm).
# box 0.045 x 0.045 x 0.030 -> 940 particles (measured, seed 20261112).
RADIUS = 0.002
BOX_WIDTH = 0.045
BOX_DEPTH = 0.045
FILL_HEIGHT = 0.030


def build_case(mu_p: float) -> ShearCellCase:
    """Build the direct-shear cell case for one ladder point."""
    return ShearCellCase(
        radius=0.003,
        density=2500.0,
        mu=mu_p,
        mu_rolling=0.05,
        restitution=0.3,
        kn=1.5e4,
        kt_ratio=0.1,
        tangential_damping_ratio=0.1,
        dt=3.0e-5,
        gravity=9.81,
        box_width=BOX_WIDTH,
        box_depth=BOX_DEPTH,
        fill_height=FILL_HEIGHT,
        packing_gap=0.02,
        jitter=0.01,
        seed=SEED,
        normal_stress=SIGMA_N_PA,
        settle_max_time=0.2,
        shear_strain_target=0.2,
        # default protocol: settle_max_time=0.2 s, shear_strain_target=0.2
    )


def run_one(mu_p: float, *, quiet: bool = False) -> dict:
    """Run one direct-shear calibration point; return the result dict."""
    case = build_case(mu_p)
    t0 = time.time()
    bed = prepare_bed(case)
    t_bed = time.time() - t0
    t0 = time.time()
    res = simulate_shear_cell(case, bed=bed)
    t_shear = time.time() - t0

    mu_macro = float(res.get("mu_macro"))
    sigma = float(res.get("normal_stress_measured"))
    tau = float(res.get("shear_stress"))
    valid = bool(res.get("valid"))

    if not quiet:
        print(
            f"  mu_p={mu_p:.1f} -> mu_macro={mu_macro:.4f} "
            f"sigma={sigma:.0f} Pa tau={tau:.0f} Pa valid={valid} "
            f"(bed {t_bed:.0f}s + shear {t_shear:.0f}s)"
        )

    return {
        "mu_p": mu_p,
        "mu_macro": mu_macro,
        "sigma_n_pa": sigma,
        "tau_pa": tau,
        "valid": valid,
        "n_particles": int(bed["n_particles"]),
        "packing_fraction": float(bed["packing_fraction"]),
        "bed_steps": int(bed["steps"]),
        "total_steps": int(res.get("total_steps")),
        "wall_clock_s": float(t_bed + t_shear),
        "invalid_reason": str(res.get("invalid_reason") or ""),
    }


def check_gate(results: list[dict]) -> dict:
    """Apply the pre-declared monotonicity/saturation/acceptance gate."""
    mus = [r["mu_macro"] for r in results]
    valid = [r["valid"] for r in results]

    # 1. All ladder points must be valid (platen loaded, positive traction).
    all_valid = all(valid)
    invalid_idx = [i for i, v in enumerate(valid) if not v]

    # 2. Monotone non-decreasing (allow small numerical noise: 1e-3).
    monotone = all(
        mus[i + 1] >= mus[i] - 1e-3 for i in range(len(mus) - 1)
    )
    if not monotone:
        drops = [
            (LADDER[i], LADDER[i + 1], mus[i], mus[i + 1])
            for i in range(len(mus) - 1)
            if mus[i + 1] < mus[i] - 1e-3
        ]
    else:
        drops = []

    # 3. Saturation: the last 3 points form a plateau (relative spread < 5%).
    if len(mus) >= 3:
        tail = mus[-3:]
        saturating = (max(tail) - min(tail)) / max(abs(np.mean(tail)), 1e-12) < 0.05
    else:
        saturating = False

    # 4. Acceptance: |mu_macro - target| <= 0.1 * target.
    accepted = [
        (LADDER[i], mus[i])
        for i in range(len(mus))
        if abs(mus[i] - TARGET_MU_MACRO) <= REL_TOL * TARGET_MU_MACRO
    ]

    # 5. Calibrated mu_p: the ladder point closest to the target
    #    (interpolate between the two bracketing points if available).
    if accepted:
        best_i = min(
            range(len(mus)), key=lambda i: abs(mus[i] - TARGET_MU_MACRO)
        )
        calibrated_mu_p = LADDER[best_i]
        # linear interpolation between bracketing ladder points
        for i in range(len(mus) - 1):
            if mus[i] <= TARGET_MU_MACRO <= mus[i + 1]:
                lo, hi = LADDER[i], LADDER[i + 1]
                mlo, mhi = mus[i], mus[i + 1]
                if mhi > mlo:
                    calibrated_mu_p = lo + (TARGET_MU_MACRO - mlo) / (mhi - mlo) * (hi - lo)
                break
    else:
        calibrated_mu_p = None

    return {
        "all_valid": all_valid,
        "invalid_idx": invalid_idx,
        "monotone": monotone,
        "monotone_drops": drops,
        "saturating": saturating,
        "accepted_points": accepted,
        "calibrated_mu_p": calibrated_mu_p,
        "target_mu_macro": TARGET_MU_MACRO,
        "rel_tol": REL_TOL,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results.json")
    parser.add_argument("--mu", type=float, default=None,
                        help="run a single ladder point")
    parser.add_argument("--ladder", type=str, default=None,
                        help="comma-separated mu_p ladder (overrides default)")
    parser.add_argument("--shard", type=int, default=None,
                        help="shard index i (0-based): runs LADDER[i]")
    args = parser.parse_args()

    if args.shard is not None:
        # accept both 0-based (0..8) and 1-based (1..9) shard indices
        if 0 <= args.shard < len(LADDER):
            idx = args.shard
        elif 1 <= args.shard <= len(LADDER):
            idx = args.shard - 1
        else:
            raise ValueError(f"shard {args.shard} out of range [0, {len(LADDER)})")
        ladder = [LADDER[idx]]
    elif args.mu is not None:
        ladder = [args.mu]
    elif args.ladder is not None:
        ladder = [float(x) for x in args.ladder.split(",")]
    else:
        ladder = LADDER

    print(f"Direct-Shear Inverse Calibration (R2), seed={SEED}, "
          f"sigma_n={SIGMA_N_PA} Pa, target mu_macro={TARGET_MU_MACRO}")
    print(f"Ladder: {ladder}")

    results = []
    for mu_p in ladder:
        results.append(run_one(mu_p))

    gate = check_gate(results)

    out = {
        "case": {
            "code": "DEM-DIRECT-SHEAR-CALIB-WIDE",
            "title": "Direct-Shear Inverse Calibration: Wider Ladder vs GDR MiDi Target",
            "physics": "Inverse calibration of a DEM direct-shear cell (Yoon 2007)",
            "seed": SEED,
            "sigma_n_Pa": SIGMA_N_PA,
            "target_mu_macro": TARGET_MU_MACRO,
            "rel_tol": REL_TOL,
            "ladder": ladder,
            "radius_m": RADIUS,
            "box": [BOX_WIDTH, BOX_DEPTH, FILL_HEIGHT],
        },
        "results": results,
        "gate": gate,
    }

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nResults saved to {args.out}")
    print(f"Gate: all_valid={gate['all_valid']} monotone={gate['monotone']} "
          f"saturating={gate['saturating']} accepted={len(gate['accepted_points'])}")
    print(f"Calibrated mu_p = {gate['calibrated_mu_p']}")


if __name__ == "__main__":
    main()
