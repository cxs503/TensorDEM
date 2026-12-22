#!/usr/bin/env python3
"""Run one level of the m34224 DEM domain-size scan (cluster shard).

Pre-registered scan (P147-W2-N10): the IN99-N08 predecessor failed its
domain-size gate (13.46 % U drift) because the 4-grain-wide oedometer cell
deposits at n = 0.58, outside the Carman-Kozeny calibration window
0.3 <= n <= 0.55 that the applicability gate already treats as the
protocol's validity range.  This scan therefore uses only cells with
n_row >= 5 (as-deposited porosity lands inside the window, n ~ 0.53-0.54):

    level 0: 5x5x5  = 125 particles
    level 1: 6x6x5  = 180 particles
    level 2: 8x8x5  = 320 particles

Same grain (d = 2e-4 m), same seed (20261108), same two-increment load
protocol (5 -> 15 kPa).  Each shard writes
artifacts/m34224/dem_level_<i>.json with the full measured oedometer
result (E_oed, k_hyd, n, Z, stages, config, wall time).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensordem.consolidation import OedometerConfig, run_oedometer  # noqa: E402

ART = REPO / "artifacts" / "m34224"

#: (n_row, n_layer) per level -- width >= 5 grains, fixed 5 layers.
LEVELS = ((5, 5), (6, 5), (8, 5))
SEED = 20261108


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True, choices=range(len(LEVELS)))
    args = ap.parse_args()

    n_row, n_layer = LEVELS[args.level]
    cfg = OedometerConfig(n_row=n_row, n_layer=n_layer, seed=SEED)
    t0 = time.time()
    dem = run_oedometer(
        cfg,
        progress=lambda m: print(f"[level {args.level}] {m}", flush=True),
    )
    dem["wall_time_s"] = time.time() - t0
    dem["scan_spec"] = {"n_row": n_row, "n_layer": n_layer, "seed": SEED,
                        "particle_count": n_row * n_row * n_layer}
    ART.mkdir(parents=True, exist_ok=True)
    out = ART / f"dem_level_{args.level}.json"
    out.write_text(json.dumps(dem, indent=2))
    print(f"[level {args.level}] n_row={n_row} n_layer={n_layer}: "
          f"E_oed={dem['E_oed']:.4g} Pa, k_hyd={dem['k_hyd']:.4g} m/s, "
          f"n={dem['porosity']:.4f}, Z={dem['coordination']:.2f}, "
          f"steps={dem['total_steps']}, wall={dem['wall_time_s']:.1f} s -> {out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
