#!/usr/bin/env python
"""R2 diagnostic: examine the consolidated pile geometry and the bulk stress.

Questions this answers:
  1. How tall / wide is the consolidated pile?  Does it fill the bulk region?
  2. What is the horizontal vs vertical bulk stress ratio (K)?
  3. Is the R1 anisotropy=0 result a *physical* isotropy or a *vacuous*
     measurement (horizontal stress ~ 0 because the box is mostly empty)?
  4. How many particles are in the bulk region vs in the wall layer?

Read-only w.r.t. the engine; reuses the R1 harness build_case + bulk_virial_stress.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from run import build_case, bulk_virial_stress, floor_pressure  # noqa: E402


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "case.json")) as fh:
        case = json.load(fh)
    params = case["params"]
    pack, L, R, wl = build_case(params)
    dt = pack.dt

    # consolidate a short while (completion criterion is ~50k steps; use 20k
    # for a geometry snapshot -- the pile is already settled by then)
    n = 20000
    for _ in range(n):
        pack.step()

    pos = pack.pos
    z = pos[:, 2]
    print("=== PILE GEOMETRY (after %d steps, dt=%.2e) ===" % (n, dt))
    print("box L=%.3f m, R=%.4f m, wall_layer=%.4f m" % (L, R, wl))
    print("z range: min=%.5f max=%.5f (floor at 0, ceiling at %.3f)"
          % (z.min(), z.max(), L))
    print("x range: min=%.5f max=%.5f" % (pos[:, 0].min(), pos[:, 0].max()))
    print("y range: min=%.5f max=%.5f" % (pos[:, 1].min(), pos[:, 1].max()))
    n_floor = int((z < R).sum())
    print("particles touching floor (z<R): %d / %d" % (n_floor, len(pos)))
    # pile height = max z of any particle (minus R)
    print("pile height (max z - R): %.5f m = %.1f diameters"
          % (z.max() - R, (z.max() - R) / (2 * R)))
    # footprint: x/y extent of particles above the floor
    above = pos[z > R]
    if len(above):
        print("pile footprint x: %.4f..%.4f (%.4f m = %.1f diam)"
              % (above[:, 0].min(), above[:, 0].max(),
                 above[:, 0].max() - above[:, 0].min(),
                 (above[:, 0].max() - above[:, 0].min()) / (2 * R)))
        print("pile footprint y: %.4f..%.4f (%.4f m = %.1f diam)"
              % (above[:, 1].min(), above[:, 1].max(),
                 above[:, 1].max() - above[:, 1].min(),
                 (above[:, 1].max() - above[:, 1].min()) / (2 * R)))

    # bulk region occupancy
    in_bulk = ((pos[:, 0] >= wl) & (pos[:, 0] <= L - wl)
               & (pos[:, 1] >= wl) & (pos[:, 1] <= L - wl)
               & (pos[:, 2] >= wl) & (pos[:, 2] <= L - wl))
    V_bulk = (L - 2 * wl) ** 3
    V_pile = (4.0 / 3.0) * np.pi * R ** 3 * int(in_bulk.sum())
    print("particles in bulk region: %d / %d" % (int(in_bulk.sum()), len(pos)))
    print("bulk volume: %.3e m^3; particle solid vol in bulk: %.3e m^3"
          % (V_bulk, V_pile))
    print("bulk solid fraction: %.4f %% (box is %.1f %% empty)"
          % (100 * V_pile / V_bulk, 100 * (1 - V_pile / V_bulk)))

    # bulk stress over a short window
    sig_xx, sig_yy, sig_zz = [], [], []
    nb = []
    for _ in range(200):
        pack.step()
        sig, n_b = bulk_virial_stress(pack, L, wl)
        sig_xx.append(sig[0, 0]); sig_yy.append(sig[1, 1])
        sig_zz.append(sig[2, 2]); nb.append(n_b)
    Pxx = -np.mean(sig_xx); Pyy = -np.mean(sig_yy); Pzz = -np.mean(sig_zz)
    K = Pzz / (0.5 * (Pxx + Pyy)) if abs(Pxx + Pyy) > 1e-30 else float("nan")
    print("\n=== BULK STRESS (200-step window) ===")
    print("P_xx=%.6e Pa  P_yy=%.6e Pa  P_zz=%.6e Pa" % (Pxx, Pyy, Pzz))
    print("K = P_zz / P_h = %s" % K)
    print("n_bulk_contacts mean = %.1f" % np.mean(nb))
    print("anisotropy A = (Pxx-Pyy)/mean_h = %s"
          % ((Pxx - Pyy) / (0.5 * (Pxx + Pyy)) if abs(Pxx + Pyy) > 1e-30 else "nan"))
    # physical reference: a real granular pile has K0 ~ 0.3-0.6
    print("\nphysical sanity: K0 for a real granular pile is ~0.3-0.6;")
    print("  |K| >> 10 means the horizontal stress is not a real measurement.")


if __name__ == "__main__":
    main()
