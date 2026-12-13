#!/usr/bin/env python3
"""CASE-DEM-CLUMP-REPOSE: figures for the R1 benchmark report.

Reads ``artifacts/CASE-DEM-CLUMP-REPOSE/results.json`` (written by ``run.py``)
and produces:

* ``fig_pile_profile.png``  -- (|x|, z) upper-envelope profile of the settled
  dumbbell pile with the fitted repose slope (re-run of a representative
  realisation, positions saved by ``run.py --save-positions``);
* ``fig_angle_vs_band.png`` -- measured repose angle vs the literature band
  (clump 25-35 deg / ref 30 deg; sphere ~22 deg), with the rel-tol window.

Run::

    PYTHONPATH=src python3 benchmarks/CASE-DEM-CLUMP-REPOSE/make_figures.py \
        --results artifacts/CASE-DEM-CLUMP-REPOSE/results.json \
        --out artifacts/CASE-DEM-CLUMP-REPOSE
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.particle.clump import (  # noqa: E402
    ClumpParticle, SphereMember, single_sphere, random_quaternions,
)
from tensordem.particle.clump_dem import (  # noqa: E402
    ClumpDEM, lattice_packing, measure_repose_angle,
)
from tensordem.contact.clump_contact import (  # noqa: E402
    BoxObstacle, ContactParams,
)

R = 1.0e-3
RHO = 2500.0
H_POUR = 0.1
MU = 0.5
MU_ROLL = 0.3
# R2 (m31746): kn=1e4 N/m (impact penetration ~3% of R), dt ~0.05*T_c
KN = 1.0e4
DT = 7.0e-6
Q_TOL = 0.01


def make_dumbbell() -> ClumpParticle:
    return ClumpParticle(
        (SphereMember(np.array([-R, 0.0, 0.0]), R),
         SphereMember(np.array([+R, 0.0, 0.0]), R)),
        density=RHO, name="dumbbell",
    )


def representative_pile(n: int = 1000, seed: int = 0) -> np.ndarray:
    """Re-run a representative dumbbell pour and return the settled positions."""
    p0 = make_dumbbell()
    iso = 1.02 * 2.0 * p0.bounding_radius
    # release box for ~n particles (same bisection as run.py)
    def count(s):
        rng = np.random.default_rng(seed)
        pos, _ = lattice_packing(
            p0, (-s, -s, H_POUR - s), (s, s, H_POUR + s),
            spacing=(iso,) * 3, jitter=2e-5, rng=rng)
        return len(pos)
    lo, hi = 0.005, 0.12
    s = 0.5 * (lo + hi)
    for _ in range(24):
        s = 0.5 * (lo + hi)
        if abs(count(s) - n) <= 0.05 * n:
            break
        if count(s) < n:
            lo = s
        else:
            hi = s
    rng = np.random.default_rng(seed)
    pos, _ = lattice_packing(
        p0, (-s, -s, H_POUR - s), (s, s, H_POUR + s),
        spacing=(iso,) * 3, jitter=2e-5, rng=rng)
    quats = random_quaternions(len(pos), rng)
    particles = [make_dumbbell() for _ in range(len(pos))]
    floor = BoxObstacle(center=(0, 0, -0.001), half=(0.1, 0.1, 0.001),
                        mu=MU, name="floor")
    params = ContactParams(kn=KN, mu=MU, mu_roll=MU_ROLL,
                           rolling_model="coulomb", rolling_lever="com")
    sim = ClumpDEM(particles, pos, quats, obstacles=[floor], params=params, dt=DT)
    sim.run(int(0.20 / DT))
    while sim.step_count < 40000:
        sim.run(1000)
        if sim.velocity_spread()["mean_speed"] < Q_TOL:
            break
    return sim.pos


def fig_pile_profile(pos: np.ndarray, out: Path) -> None:
    """(|x|, z) upper-envelope profile + fitted repose slope."""
    x = pos[:, 0]
    z = pos[:, 2] - pos[:, 2].min()
    r = np.abs(x)
    r_span = float(r.max())
    z_peak = float(z.max())
    edges = np.linspace(0.0, r_span, 25)
    centres, tops = [], []
    for k in range(24):
        m = (r >= edges[k]) & (r < edges[k + 1])
        if np.any(m):
            centres.append(0.5 * (edges[k] + edges[k + 1]))
            tops.append(z[m].max())
    centres = np.asarray(centres)
    tops = np.asarray(tops)
    sel = (centres >= 0.10 * r_span) & (centres <= 0.92 * r_span) & (tops > 0.08 * z_peak)
    slope = None
    if sel.sum() >= 3:
        coef = np.polyfit(centres[sel], tops[sel], 1)
        slope = -coef[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(r * 1e3, z * 1e3, s=2, alpha=0.35, color="tab:blue",
               label="particles")
    ax.plot(centres * 1e3, tops * 1e3, "o-", color="tab:red", ms=4,
            label="upper envelope")
    if slope is not None:
        xs = np.linspace(0, r_span, 2)
        ax.plot(xs * 1e3, (z_peak - slope * xs) * 1e3, "--", color="k",
                label=f"fit slope {np.degrees(np.arctan(slope)):.1f} deg")
    ax.set_xlabel("|x| [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title("Settled dumbbell pile (|x|, z) profile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_pile_profile.png", dpi=150)
    plt.close(fig)


def fig_angle_vs_band(results: dict, out: Path) -> None:
    """Measured repose angle vs literature band + rel-tol window."""
    rows = results["rows"]
    clump = [r for r in rows if r["shape"] == "dumbbell"
             and r["angle_profile_deg"] is not None]
    sphere = [r for r in rows if r["shape"] == "sphere"
              and r["angle_profile_deg"] is not None]
    got_clump = float(np.mean([r["angle_profile_deg"] for r in clump])) if clump else None
    # sphere: prefer the hull estimator (robust to the pour-pile instability);
    # fall back to the profile only if the run actually quiesced
    sphere_hull = [r["angle_hull_deg"] for r in sphere if r.get("angle_hull_deg") is not None]
    sphere_ok = [r for r in sphere if r["quiesced"]]
    got_sphere = (float(np.mean(sphere_hull)) if sphere_hull
                  else (float(np.mean([r["angle_profile_deg"] for r in sphere_ok]))
                        if sphere_ok else None))

    fig, ax = plt.subplots(figsize=(6, 4))
    # literature bands
    ax.axhspan(25, 35, color="tab:green", alpha=0.15, label="clump band 25-35 deg")
    ax.axhspan(20, 22, color="tab:gray", alpha=0.15, label="sphere band ~20-22 deg")
    # refs
    ax.axhline(30.0, color="tab:green", ls="--", lw=1.2, label="clump ref 30 deg")
    ax.axhline(22.0, color="tab:gray", ls="--", lw=1.2, label="sphere ref 22 deg")
    # rel-tol window on the clump ref
    ax.axhspan(30 * 0.8, 30 * 1.2, color="tab:green", alpha=0.08,
               label="rel-tol 20% window [24,36]")
    # measured
    labels, vals = [], []
    if got_clump is not None:
        labels.append("dumbbell clump")
        vals.append(got_clump)
    if got_sphere is not None:
        labels.append("sphere (hull est.)")
        vals.append(got_sphere)
    ax.bar(labels, vals, color=["tab:blue", "tab:orange"], alpha=0.8, width=0.5)
    for lab, v in zip(labels, vals):
        ax.text(lab, v + 0.5, f"{v:.1f} deg", ha="center")
    ax.set_ylabel("repose angle [deg]")
    ax.set_ylim(0, 40)
    ax.set_title("CASE-DEM-CLUMP-REPOSE: measured vs literature")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_angle_vs_band.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="artifacts/CASE-DEM-CLUMP-REPOSE/results.json")
    ap.add_argument("--out", default="artifacts/CASE-DEM-CLUMP-REPOSE")
    ap.add_argument("--n-rep", type=int, default=1000,
                    help="particle count for the representative pile re-run")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = json.loads(Path(args.results).read_text())
    # representative pile (illustrative field plot)
    pos = representative_pile(n=args.n_rep, seed=0)
    fig_pile_profile(pos, out)
    fig_angle_vs_band(results, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
