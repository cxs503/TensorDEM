#!/usr/bin/env python
"""R2 sanity check: same solver, but a box that is actually FILLED by N=1000
spheres (L = 10 diameters = 0.02 m, 10x10x10 lattice filling the box).

Purpose: isolate whether the R1 degenerate result is a *benchmark-design*
issue (box 0.1 m is 99.6% empty for N=1000 -> bulk stress diluted to ~0)
or a *solver* defect.  A real consolidated cubic packing must have
  - bulk solid fraction ~ 40-60% (box filled),
  - K = P_zz / P_h in the physical range ~ 1-4 (P_h a real fraction of P_v),
  - a non-trivial anisotropy noise level (P_xx != P_yy at the 1e-3..1e-2 level
    for a random consolidation).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensordem.sphere_pack_dem import (
    SpherePack, SpherePackConfig, SphereWall,
)

from tensordem.superquadric_kernel import ContactMaterial as CM
from tensordem.superquadric_kernel import (
    mindlin_tangential_update, normal_force,
)


def bulk_virial_stress(pack, L, wall_layer):
    """Same Love-Weber bulk stress as the R1 harness (read-only)."""
    i = pack._candidate_i
    j = pack._candidate_j
    if len(i) == 0:
        return np.zeros((3, 3)), 0
    pos = pack.pos
    d = pos[j] - pos[i]
    dist = np.sqrt(np.einsum("ij,ij->i", d, d))
    r_sum = pack.rad[i] + pack.rad[j]
    delta = r_sum - dist
    act = np.nonzero(delta > 0.0)[0]
    if len(act) == 0:
        return np.zeros((3, 3)), 0
    ii, jj = i[act], j[act]
    dist_a = dist[act]
    normal = d[act] / dist_a[:, None]
    delta_a = delta[act]
    r_eff = pack.rad[ii] * pack.rad[jj] / r_sum[act]
    v_rel = pack.vel[jj] - pack.vel[ii]
    v_n = np.einsum("ij,ij->i", v_rel, normal)
    m_eff = pack.mass[ii] * pack.mass[jj] / (pack.mass[ii] + pack.mass[jj])
    mat = pack.material
    f_n, k_n, _ = normal_force(
        delta_a, r_eff, np.zeros_like(delta_a), v_n, m_eff, mat)
    xi = pack._xi[act].copy()
    v_t = v_rel - v_n[:, None] * normal
    f_t, _, _ = mindlin_tangential_update(
        f_n, 0.5 * np.maximum(k_n, 1e-12),
        np.full(len(act), mat.mu), xi,
        v_t=v_t, dt=pack.dt, normal=normal)
    f_vec = f_n[:, None] * normal + f_t
    f_on_i = -f_vec
    p = pos
    in_bulk = ((p[:, 0] >= wall_layer) & (p[:, 0] <= L - wall_layer)
               & (p[:, 1] >= wall_layer) & (p[:, 1] <= L - wall_layer)
               & (p[:, 2] >= wall_layer) & (p[:, 2] <= L - wall_layer))
    keep = in_bulk[ii] & in_bulk[jj]
    n_bulk = int(keep.sum())
    if not np.any(keep):
        return np.zeros((3, 3)), 0
    f_keep = f_on_i[keep]
    l_keep = d[act][keep]
    V = (L - 2.0 * wall_layer) ** 3
    sigma = np.einsum("ci,cj->ij", f_keep, l_keep) / V
    return 0.5 * (sigma + sigma.T), n_bulk


def build(L, R, N, seed):
    """10x10x10 lattice filling the box; random (non-symmetric) perturbation."""
    n_side = round(N ** (1.0 / 3.0))
    assert n_side ** 3 == N
    cell = 2.0 * R
    span = n_side * cell
    assert abs(span - L) < 1e-12, "box must be exactly filled by the lattice"
    idx = np.arange(n_side)
    gx, gy, gz = np.meshgrid(idx, idx, idx, indexing="ij")
    pos = np.column_stack([
        (gx.ravel() + 0.5) * cell,
        (gy.ravel() + 0.5) * cell,
        (gz.ravel() + 0.5) * cell,
    ])
    # random perturbation (5% of R), NOT x<->y symmetric -> real noise level
    rng = np.random.default_rng(seed)
    pos += rng.uniform(-0.05 * R, 0.05 * R, size=pos.shape)
    rad = np.full(N, R)
    walls = [
        SphereWall(np.array([0.0, 0.0, 1.0]), 0.0, label="floor"),
        SphereWall(np.array([0.0, 0.0, -1.0]), -L, label="ceiling"),
        SphereWall(np.array([1.0, 0.0, 0.0]), 0.0, label="wall-x-"),
        SphereWall(np.array([-1.0, 0.0, 0.0]), -L, label="wall-x+"),
        SphereWall(np.array([0.0, 1.0, 0.0]), 0.0, label="wall-y-"),
        SphereWall(np.array([0.0, -1.0, 0.0]), -L, label="wall-y+"),
    ]
    mat = CM()
    config = SpherePackConfig(material=mat, gravity=np.array([0.0, 0.0, -9.81]))
    return SpherePack(pos, rad, 2500.0, walls, config)


def main() -> None:
    L = 0.02          # 10 diameters: box filled by N=1000
    R = 0.001
    N = 1000
    wl = 0.002        # 2R wall layer
    pack = build(L, R, N, seed=31242)
    dt = pack.dt
    print("sanity: L=%.3f m (10 diam), N=%d, dt=%.2e" % (L, N, dt))

    # consolidate until floor-pressure std/mean < 5% (cap 200k)
    import time
    t0 = time.time()
    n_steps = 0
    window = 1000
    fp = []
    while n_steps < 200000:
        for _ in range(5000):
            pack.step()
            n_steps += 1
            z = pack.pos[:, 2]
            sel = np.nonzero(z < R)[0]
            if len(sel):
                delta = R - z[sel]
                f_n, _, _ = normal_force(
                    delta, np.full_like(delta, R), np.zeros_like(delta),
                    pack.vel[sel, 2], pack.mass[sel], pack.material)
                fp.append(float(np.sum(f_n)) / (L * L))
            else:
                fp.append(0.0)
        if len(fp) >= window:
            w = np.asarray(fp[-window:])
            if w.mean() > 0 and w.std() < 0.05 * w.mean():
                break
    print("consolidated at %d steps (%.1f s)" % (n_steps, time.time() - t0))

    # measure bulk stress over a window
    sig = []
    nb = []
    for _ in range(500):
        pack.step()
        s, n_b = bulk_virial_stress(pack, L, wl)
        sig.append(s); nb.append(n_b)
    sig = np.mean(sig, axis=0)
    Pxx, Pyy, Pzz = -sig[0, 0], -sig[1, 1], -sig[2, 2]
    Ph = 0.5 * (Pxx + Pyy)
    K = Pzz / Ph if abs(Ph) > 1e-30 else float("nan")
    A = (Pxx - Pyy) / Ph if abs(Ph) > 1e-30 else float("nan")
    pos = pack.pos
    in_bulk = ((pos[:, 0] >= wl) & (pos[:, 0] <= L - wl)
               & (pos[:, 1] >= wl) & (pos[:, 1] <= L - wl)
               & (pos[:, 2] >= wl) & (pos[:, 2] <= L - wl))
    V_bulk = (L - 2 * wl) ** 3
    frac = 100 * (4 / 3) * np.pi * R ** 3 * int(in_bulk.sum()) / V_bulk
    print("P_xx=%.4f Pa  P_yy=%.4f Pa  P_zz=%.4f Pa" % (Pxx, Pyy, Pzz))
    print("K = P_zz/P_h = %.3f   (physical range ~1-4)" % K)
    print("anisotropy A = %.4f   (noise level for random consolidation)" % A)
    print("bulk solid fraction = %.1f %%   (physical packing ~40-60%%)" % frac)
    print("n_bulk_contacts mean = %.1f" % np.mean(nb))


if __name__ == "__main__":
    main()
