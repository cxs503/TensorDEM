#!/usr/bin/env python3
"""Diagnostic: lifted-box pile geometry at mu_p=0.6 for two lift sizes.
Portable (relative src path) so it runs in a cluster checkout."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tensordem.particle.clump import ClumpParticle, SphereMember
from tensordem.particle.clump_dem import lifted_box_repose
from tensordem.contact.clump_contact import ContactParams

R_CENTRAL, R_SAT, D_SAT, RHO = 0.01, 0.005, 0.015, 2650.0
KN, ZETA, MU_ROLL, MU_FLOOR, SEED, DT = 1e6, 0.5, 0.0, 0.5, 20261224, 1e-5
Q_TOL = 0.01

def make_clump():
    return ClumpParticle(
        (SphereMember(np.array([0.0, 0.0, 0.0]), R_CENTRAL),
         SphereMember(np.array([D_SAT, 0.0, 0.0]), R_SAT),
         SphereMember(np.array([0.0, D_SAT, 0.0]), R_SAT),
         SphereMember(np.array([0.0, 0.0, D_SAT]), R_SAT)),
        density=RHO, name="clump-3sat")

def run_one(mu_p, lift_steps, label):
    params = ContactParams(kn=KN, mu=mu_p, mu_roll=MU_ROLL, zeta=ZETA,
                           rolling_model="coulomb", rolling_lever="com")
    t0 = time.time()
    res = lifted_box_repose(
        make_clump, seed=SEED, params=params, dt=DT,
        box_half_x=0.15, slab_half_y=0.0625, fill_height=0.15, wall_height=1.5,
        wall_mu=MU_FLOOR, settle_steps=2000, lift_steps=lift_steps,
        tail_steps=150000, min_tail_steps=1500, max_tail_steps=150000,
        quiescence_mean_speed=Q_TOL, probe_every=500)
    wall = time.time() - t0
    pos = res["positions"]
    meas = res["measurement"]
    x, y, z = pos[:,0], pos[:,1], pos[:,2]
    z = z - z.min()
    r = np.abs(x)
    print(f"[{label}] mu_p={mu_p} lift={lift_steps} wall={wall:.1f}s "
          f"quiesced={res['quiesced']} tail_used={res['tail_steps_used']}", flush=True)
    print(f"  angle_profile={meas['angle_profile_deg']:.3f} "
          f"angle_hull={meas['angle_hull_deg']:.3f}", flush=True)
    print(f"  peak_h={meas['peak_height']:.4f} max_r={meas['max_radius']:.4f} "
          f"n={res['n_particles']}", flush=True)
    edges = np.linspace(0, max(r.max(), 1e-9), 9)
    prof = []
    for k in range(8):
        m = (r >= edges[k]) & (r < edges[k+1])
        if m.any():
            prof.append(f"[{edges[k]:.2f},{edges[k+1]:.2f}):n={m.sum():3d},zmax={z[m].max():.3f}")
    print("  " + " | ".join(prof), flush=True)
    return res

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "base"
    if mode == "base":
        run_one(0.6, 10000, "base-lift10k")
    elif mode == "lift50k":
        run_one(0.6, 50000, "lift50k")
    elif mode == "lift60k":
        run_one(0.6, 60000, "lift60k")
    elif mode == "both":
        run_one(0.6, 10000, "base-lift10k")
        run_one(0.6, 60000, "lift60k")
