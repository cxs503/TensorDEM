"""
TensorDEM Benchmark: DEM-COLUMN-COLLAPSE-RUNOUT
================================================
Validates the runout distance of a collapsing granular column
against Lube et al. (2004) reference data.

Physics:
  2-D granular column (H0 x W0, aspect ratio A = H0/W0) of cohesionless
  frictional disks (mu = 0.5) collapses under gravity onto a flat rigid
  base at y = 0. Runout distance L (from the initial centerline to the
  leading edge of the final deposit) vs aspect ratio A.

Reference:
  Lube et al. (2004), JFM 508:61-89.
  A = 1.0 -> L/H0 ~ 1.45 (experiment) / 1.42 (DEM).
  A_crit ~ 0.6 (below this the column does not flow).

Tolerance:
  |L/H0 - 1.45| / 1.45 <= 0.15 (15%) at A = 1.0.

Solver requirements exercised by this case (all fixed in core/engine.py):
  * No adhesion: cohesionless contacts cannot sustain tension (f_n >= 0).
  * Mindlin friction with static hold (stiction): a contact sustains a
    tangential force up to mu*F_n, so a pile can rest at the angle of
    repose arctan(mu) ~ 26.6 deg.
  * Flat rigid base at y = 0 (engine base_y) with Coulomb friction.
  * O(N) spatial-hash contact detection (engine.detect_contacts_grid).

Particle placement:
  Particles are placed with a small overlap (0.1%) to ensure contacts are
  detected. Without overlap, center-to-center distance equals sum of radii,
  and the strict inequality dist < r1+r2 in contact detection yields zero
  horizontal contacts, preventing column collapse entirely.

Usage:
  PYTHONPATH=src python benchmarks/DEM-COLUMN-COLLAPSE-RUNOUT/run.py \
      --out artifacts/DEM-COLUMN-COLLAPSE-RUNOUT/results.json
  # quick local smoke test (reduced resolution / time):
  python run.py --n-x 10 --t-end 1.0 --aspect 1.0 --out /tmp/quick.json
"""
import argparse
import json
import os
import sys

import numpy as np

# package root = worktree root (contains the TensorDEM/ package)
_PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, _PKG_ROOT)

from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle

CASE_FILE = os.path.join(os.path.dirname(__file__), 'case.json')
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'artifacts',
                           'DEM-COLUMN-COLLAPSE-RUNOUT', 'results.json')

# Particle overlap fraction for DEM contact detection.
# Without overlap, center-to-center = r1+r2 and dist < r1+r2 is never true,
# so no contacts are detected and the column cannot collapse.
OVERLAP_FRACTION = 0.001


def load_case():
    with open(CASE_FILE, 'r') as f:
        return json.load(f)


def create_column(engine, aspect_ratio, diameter, n_x, density):
    """Create a square-packed column of disks resting on the base y=0.

    Particles are placed with a small overlap (OVERLAP_FRACTION) to ensure
    contacts are detected. The nominal width W0 = n_x * diameter is preserved
    for reporting; actual spacing is diameter * (1 - OVERLAP_FRACTION).

    The column is centered on x=0; the bottom row touches the base.
    Returns (w0, h0, n_y).
    """
    w0 = n_x * diameter
    h0 = aspect_ratio * w0
    spacing = diameter * (1.0 - OVERLAP_FRACTION)
    n_y = max(1, int(round(h0 / spacing)))

    x_start = -w0 / 2.0 + diameter / 2.0
    y_start = diameter / 2.0

    for i in range(n_x):
        for j in range(n_y):
            p = Particle(
                pid=len(engine.particles),
                x=x_start + i * spacing,
                y=y_start + j * spacing,
                z=0.0,
                radius=diameter / 2.0,
                density=density,
                is_wall=False,
            )
            engine.add_particle(p)

    return w0, h0, n_y


def measure_runout(engine):
    """Runout L: from the initial centerline (x=0) to the leading edge."""
    max_x = max(p.x + p.radius for p in engine.particles
                if not p.is_wall and p.radius > 0)
    return max_x


def run_simulation(aspect_ratio, config, n_x=None, t_end=None, dt=None):
    """Run a single column collapse simulation (spec config by default)."""
    prm = config['params']
    diameter = prm['diameter_m']
    n_x = n_x if n_x is not None else prm['n_particles_x']
    density = prm['density_kg_m3']
    dt = dt if dt is not None else prm['dt_s']
    t_end = t_end if t_end is not None else prm['t_end_s']
    damping = prm['damping']
    mu = prm['mu']
    g = prm['g_m_s2']
    e_pa = prm['E_Pa']

    engine = DEMEngine(
        dt=dt,
        damping=damping,
        mu=mu,
        gravity=-g,
        k_n_override=e_pa * diameter * 0.5,  # reduced stiffness for stability  # linearized contact stiffness
        base_y=0.0,                    # flat rigid base
    )

    w0, h0, n_y = create_column(engine, aspect_ratio, diameter, n_x, density)

    n_steps = int(round(t_end / dt))
    rest_window = 50000  # steps of max|v| < 1e-4 before early stop (0.25 s)
    rest_count = 0
    for step in range(n_steps):
        engine.step()
        if step % 5000 == 0 and step > 0:
            max_vel = max(abs(p.vx) + abs(p.vy) for p in engine.particles
                          if not p.is_wall and p.radius > 0)
            rest_count = rest_count + 1 if max_vel < 1e-4 else 0
            if rest_count * 5000 >= rest_window:
                break

    runout = measure_runout(engine)
    l_over_h0 = runout / h0 if h0 > 0 else 0.0

    return {
        "aspect_ratio": aspect_ratio,
        "w0": w0,
        "h0": h0,
        "n_particles": len(engine.particles),
        "n_steps_run": step + 1,
        "runout": runout,
        "l_over_h0": l_over_h0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--aspect', type=float, default=None,
                    help='run a single aspect ratio (default: all in case.json)')
    ap.add_argument('--n-x', type=int, default=None,
                    help='override n_particles_x (quick local runs)')
    ap.add_argument('--t-end', type=float, default=None,
                    help='override t_end_s (quick local runs)')
    ap.add_argument('--dt', type=float, default=None,
                    help='override dt_s (quick local runs)')
    args = ap.parse_args()

    case = load_case()
    if args.aspect is not None:
        aspect_ratios = [args.aspect]
    else:
        aspect_ratios = case['params']['aspect_ratios']

    results = []
    for ar in aspect_ratios:
        print(f"Running A={ar} ...", flush=True)
        res = run_simulation(ar, case, n_x=args.n_x, t_end=args.t_end, dt=args.dt)
        results.append(res)
        print(f"  L/H0 = {res['l_over_h0']:.4f} "
              f"(n={res['n_particles']}, steps={res['n_steps_run']})", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({
            "benchmark": "DEM-COLUMN-COLLAPSE-RUNOUT",
            "results": results,
            "reference": {
                "source": "Lube et al. 2004, JFM 508:61-89",
                "a_1.0_l_over_h0": 1.45,
                "a_crit": 0.6,
            },
            "tolerance": 0.15,
            "config": {
                "n_particles_x": args.n_x if args.n_x is not None
                                 else case['params']['n_particles_x'],
                "t_end_s": args.t_end if args.t_end is not None
                           else case['params']['t_end_s'],
                "dt_s": args.dt if args.dt is not None else case['params']['dt_s'],
                "overlap_fraction": OVERLAP_FRACTION,
            },
        }, f, indent=2)

    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
