#!/usr/bin/env python
"""DEM-PRESSURE-CELL-ISOTROPY benchmark harness.

Gravity-consolidated monodisperse sphere packing in a rigid cubic cell.
The benchmark quantity is the *horizontal stress anisotropy*

    A = (P_xx - P_yy) / ((P_xx + P_yy) / 2)

which must be at the consolidation-noise level (ref = 0) for a
protocol-symmetric cubic consolidation.  A non-zero A beyond noise would
indicate a directional bias in the contact model or the integrator.

Reuses the array-native SpherePack engine (src/tensordem/sphere_pack_dem.py)
and the Love-Weber (contact-virial) stress from src/tensordem/stress_metrics.py.
No solver code is modified; the stress measurement re-reads the engine's
Verlet neighbour list and calls the same kernel functions the engine uses.

R1 fixes (m31142):
  1. Seeding: the lattice cell was L/10 = 10 mm = 10 diameters, so the
     particles fell in vertical columns with no horizontal interaction and
     the bulk stress was degenerate (P_xx = P_yy = 0 exactly, K = nan).
     The lattice cell is now 2R (touching), a dense block at the bottom
     centre of the box, so the particles interact horizontally and
     consolidate into a proper packing.
  2. Harness: the spec's nominal 5000 steps is far too few for settling
     (particles still in free fall), and the old harness treated a
     degenerate measurement (no horizontal stress, 0/0) as anisotropy = 0
     -> PASS.  The harness now runs until the completion criterion is met
     (floor-pressure std/mean < 5% over the last window) with a step cap,
     and FAILs on a degenerate bulk measurement (no bulk contacts or
     |P_xx + P_yy| ~ 0) instead of reporting a vacuous PASS.

One-command reproduction:
    PYTHONPATH=src python benchmarks/DEM-PRESSURE-CELL-ISOTROPY/run.py \
        --out artifacts/DEM-PRESSURE-CELL-ISOTROPY/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from tensordem.sphere_pack_dem import (
    SpherePack,
    SpherePackConfig,
    SphereWall,
)
from tensordem.superquadric_kernel import (
    ContactMaterial,
    mindlin_tangential_update,
    normal_force,
)
from tensordem.stress_metrics import ContactNetwork, love_weber_stress


# ---------------------------------------------------------------------------
# Measurement helpers (read-only w.r.t. the engine state)
# ---------------------------------------------------------------------------

def bulk_virial_stress(pack: SpherePack, L: float, wall_layer: float):
    """Love-Weber contact-virial stress of the *bulk* (wall layer excluded).

    Returns (sigma, n_bulk_contacts).  Re-derives the active particle-particle
    contacts from the engine's Verlet neighbour list (``pack._candidate_i/j``)
    and evaluates the same normal (Hertz + dashpot) and Mindlin tangential
    kernels the engine integrates.  The tangential history ``pack._xi`` is
    read via a copy so the engine state is never mutated.

    Sign convention (matches stress_metrics.make_isotropic_network): the
    returned tensor has *negative* diagonal under compression, i.e. the
    compressive pressure is ``P_ii = -sigma_ii``.
    """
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
    f_vec = f_n[:, None] * normal + f_t          # force on j
    f_on_i = -f_vec                               # force on i

    # bulk filter: both particles at least wall_layer away from every wall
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


def floor_pressure(pack: SpherePack, L: float) -> float:
    """Instantaneous floor wall pressure (N/m^2) from floor contacts.

    Floor = half-space z >= 0 kept free (normal [0,0,1], offset 0).  A particle
    is in contact when z < R; the normal force uses the same Hertz + dashpot
    kernel as the engine (r_eff = R for a flat wall, v_n = v_z exactly).
    """
    R = float(pack.rad[0])
    z = pack.pos[:, 2]
    sel = np.nonzero(z < R)[0]
    if len(sel) == 0:
        return 0.0
    delta = R - z[sel]
    v_n = pack.vel[sel, 2]
    mat = pack.material
    f_n, _, _ = normal_force(
        delta, np.full(len(sel), R), np.zeros(len(sel)), v_n,
        pack.mass[sel], mat)
    return float(np.sum(f_n)) / (L * L)


# ---------------------------------------------------------------------------
# Case construction
# ---------------------------------------------------------------------------

def build_case(params: dict):
    L = float(params["L"])
    R = float(params["radius"])
    N = int(params["n_particles"])
    density = float(params["density"])
    gravity = np.asarray(params["gravity"], dtype=float)
    wl = float(params["wall_layer"])

    # 10 x 10 x 10 ordered lattice, symmetric under x<->y.
    # R1 fix: cell = 2R (touching) instead of L/10 = 10 diameters.  With the
    # old spacing the particles fell in vertical columns with no horizontal
    # interaction (degenerate P_xx = P_yy = 0).  The dense block is placed at
    # the bottom centre of the box so it consolidates in place.
    n_side = round(N ** (1.0 / 3.0))
    if n_side ** 3 != N:
        raise ValueError(f"N={N} is not a perfect cube; expected n^3")
    idx = np.arange(n_side)
    gx, gy, gz = np.meshgrid(idx, idx, idx, indexing="ij")
    # R1 fix: cell = 2.2R (10% gap) instead of L/10 = 10 diameters.  With the
    # old spacing the particles fell in vertical columns with no horizontal
    # interaction (degenerate P_xx = P_yy = 0).  The dense block is placed at
    # the bottom centre of the box so it consolidates in place.
    cell = 2.2 * R
    span = n_side * cell
    x0 = 0.5 * (L - span)
    y0 = 0.5 * (L - span)
    z0 = R - 0.5 * cell            # bottom layer centres at z = R (touch floor)
    pos = np.column_stack([
        x0 + (gx.ravel() + 0.5) * cell,
        y0 + (gy.ravel() + 0.5) * cell,
        z0 + (gz.ravel() + 0.5) * cell,
    ])
    # R1 fix: a small deterministic perturbation (5% of R, fixed seed) breaks
    # the perfect vertical alignment of the lattice so the particles interact
    # horizontally and consolidate into a proper packing.  The perturbation is
    # a quarter of the inter-particle gap (10% of R) even on the diagonal, so no initial overlap.
    # It is applied symmetrically under x<->y: the perturbation for the lattice
    # site (i,j,k) equals that of (j,i,k), so the protocol symmetry the
    # benchmark relies on is preserved.
    rng = np.random.default_rng(31142)
    amp = 0.05 * R
    # draw per-site values on the i<=j upper triangle (for each k), mirror to
    # i>j, so the perturbation depends on (i,j,k) [breaking the vertical
    # columns] yet stays symmetric under x<->y: pert(i,j,k) == pert(j,i,k).
    # draw the x/y and z perturbations on the i<=j upper triangle (for each
    # k), mirror to i>j, so both stay symmetric under x<->y:
    # pert(i,j,k) == pert(j,i,k) for every component.
    px = np.zeros(N)
    pz = np.zeros(N)
    for k in range(n_side):
        for i in range(n_side):
            for j in range(i, n_side):
                vx = rng.uniform(-amp, amp)
                vz = rng.uniform(-amp, amp)
                px[(i * n_side + j) * n_side + k] = vx
                pz[(i * n_side + j) * n_side + k] = vz
                if j != i:
                    px[(j * n_side + i) * n_side + k] = vx
                    pz[(j * n_side + i) * n_side + k] = vz
    pos[:, 0] += px
    pos[:, 1] += px          # same values: x<->y symmetric
    pos[:, 2] += pz          # also x<->y symmetric
    rad = np.full(N, R)

    # six rigid walls; free half-space is n . x >= offset
    walls = [
        SphereWall(np.array([0.0, 0.0, 1.0]), 0.0, label="floor"),
        SphereWall(np.array([0.0, 0.0, -1.0]), -L, label="ceiling"),
        SphereWall(np.array([1.0, 0.0, 0.0]), 0.0, label="wall-x-"),
        SphereWall(np.array([-1.0, 0.0, 0.0]), -L, label="wall-x+"),
        SphereWall(np.array([0.0, 1.0, 0.0]), 0.0, label="wall-y-"),
        SphereWall(np.array([0.0, -1.0, 0.0]), -L, label="wall-y+"),
    ]

    mat = ContactMaterial()  # Hertz + dashpot (restitution 0.4 -> dashpot)
    config = SpherePackConfig(material=mat, gravity=gravity)
    pack = SpherePack(pos, rad, density, walls, config)
    return pack, L, R, wl


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=os.path.join(here, "case.json"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(here), "..", "artifacts",
        "DEM-PRESSURE-CELL-ISOTROPY", "results.json"))
    ap.add_argument("--steps", type=int, default=None,
                    help="override consolidation step cap (pilot runs)")
    ap.add_argument("--window", type=int, default=None,
                    help="override measure_window_steps (pilot runs)")
    args = ap.parse_args()

    with open(args.case) as fh:
        case = json.load(fh)
    params = case["params"]
    max_steps = args.steps or int(params["consolidation_steps"])
    window = args.window or int(params["measure_window_steps"])
    chunk = 25000

    pack, L, R, wl = build_case(params)
    dt = pack.dt

    # ---- phase 1: consolidate, tracking floor pressure until the completion
    # ---- criterion (std/mean < 5% over the last window) is met ------------
    floor_p = []
    t0 = time.time()
    n_steps = 0
    consolidated = False
    while n_steps < max_steps:
        end = min(n_steps + chunk, max_steps)
        for _s in range(n_steps, end):
            pack.step()
            floor_p.append(floor_pressure(pack, L))
        n_steps = end
        if len(floor_p) >= window:
            fp_win = np.asarray(floor_p[-window:])
            if fp_win.mean() > 0.0 and fp_win.std() < 0.05 * fp_win.mean():
                consolidated = True
                break
    wall_time_p1 = time.time() - t0

    # ---- phase 2: measure the bulk virial stress over the final window ----
    sig_xx = np.zeros(window)
    sig_yy = np.zeros(window)
    sig_zz = np.zeros(window)
    n_bulk_contacts = np.zeros(window, dtype=int)
    fp2 = np.zeros(window)
    t1 = time.time()
    for k in range(window):
        pack.step()
        n_steps += 1
        fp2[k] = floor_pressure(pack, L)
        sig, nb = bulk_virial_stress(pack, L, wl)
        sig_xx[k] = sig[0, 0]
        sig_yy[k] = sig[1, 1]
        sig_zz[k] = sig[2, 2]
        n_bulk_contacts[k] = nb
    wall_time = (time.time() - t0)

    # ---- quantities --------------------------------------------------------
    # compressive pressures (positive = compression)
    P_xx = -sig_xx
    P_yy = -sig_yy
    P_zz = -sig_zz
    mean_h = 0.5 * (P_xx + P_yy)
    aniso = np.where(np.abs(mean_h) > 1e-30,
                     (P_xx - P_yy) / np.where(np.abs(mean_h) > 1e-30, mean_h, 1.0),
                     0.0)

    A = float(np.mean(aniso))                 # headline quantity
    A_std = float(np.std(aniso))
    Pxx_m, Pyy_m, Pzz_m = float(np.mean(P_xx)), float(np.mean(P_yy)), float(np.mean(P_zz))
    K = Pzz_m / (0.5 * (Pxx_m + Pyy_m)) if abs(Pxx_m + Pyy_m) > 1e-30 else float("nan")

    fp_win = fp2
    fp_mean = float(np.mean(fp_win))
    fp_std = float(np.std(fp_win))
    consolidated_final = bool(fp_std < 0.05 * fp_mean) if fp_mean > 0 else False

    # reference + tolerance
    ref_val = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])
    got = A
    rel_error = abs(got - ref_val) / rel_tol   # fraction of the allowed band

    # R1 fix: degenerate-measurement guard.  A bulk measurement with no
    # contacts, or with vanishing horizontal stress (|P_xx + P_yy| ~ 0), is
    # not a valid isotropy measurement and must FAIL, not vacuously PASS.
    n_bulk_mean = float(np.mean(n_bulk_contacts))
    horizontal_ok = bool(abs(Pxx_m + Pyy_m) > 1e-6 * max(1.0, abs(Pzz_m)))
    degenerate = bool(n_bulk_mean < 1.0) or (not horizontal_ok)

    passed = bool((not degenerate) and consolidated_final
                  and abs(got - ref_val) <= rel_tol)

    results = {
        "code": case["code"],
        "mission_id": case.get("mission_id"),
        "round": case.get("round"),
        "solver": "SpherePack (array-native velocity-Verlet)",
        "dt": dt,
        "n_steps": n_steps,
        "window": window,
        "sim_time": dt * n_steps,
        "wall_time_s": wall_time,
        "s_per_step": wall_time / max(n_steps, 1),
        "n_particles": int(len(pack.rad)),
        "radius": R,
        "box_L": L,
        "wall_layer": wl,
        "bulk_volume": (L - 2 * wl) ** 3,
        "n_bulk_contacts_mean": n_bulk_mean,
        "max_penetration_ratio": float(pack.max_penetration_ratio),
        "got": {
            "horizontal_pressure_anisotropy": A,
            "P_xx_Pa": Pxx_m,
            "P_yy_Pa": Pyy_m,
            "P_zz_Pa": Pzz_m,
            "K_vertical_over_horizontal": K,
        },
        "got_std": {
            "horizontal_pressure_anisotropy": A_std,
        },
        "ref": {"horizontal_pressure_anisotropy": ref_val},
        "tolerance": {"rel_tol": rel_tol},
        "rel_error_fraction_of_band": rel_error,
        "completion": {
            "floor_pressure_mean_Pa": fp_mean,
            "floor_pressure_std_Pa": fp_std,
            "std_over_mean": fp_std / fp_mean if fp_mean > 0 else float("nan"),
            "criterion": "std/mean < 0.05 over last window",
            "consolidated": consolidated_final,
            "consolidated_in_phase1": consolidated,
        },
        "degenerate": degenerate,
        "degenerate_reason": (
            "no bulk contacts" if n_bulk_mean < 1.0
            else ("vanishing horizontal stress |Pxx+Pyy|~0" if not horizontal_ok
                   else None)),
        "verdict": "PASS" if passed else "FAIL",
        "floor_pressure_series": (floor_p[-window:] if len(floor_p) >= window else list(floor_p)),
        "anisotropy_series": aniso.tolist(),
        "Pxx_series": P_xx.tolist(),
        "Pyy_series": P_yy.tolist(),
        "Pzz_series": P_zz.tolist(),
    }

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps({
        "verdict": results["verdict"],
        "anisotropy": A,
        "anisotropy_std": A_std,
        "P_xx_Pa": Pxx_m, "P_yy_Pa": Pyy_m, "P_zz_Pa": Pzz_m,
        "K": K,
        "n_bulk_contacts_mean": n_bulk_mean,
        "consolidated": consolidated_final,
        "degenerate": degenerate,
        "degenerate_reason": results["degenerate_reason"],
        "fp_std_over_mean": fp_std / fp_mean if fp_mean > 0 else None,
        "n_steps": n_steps,
        "dt": dt, "sim_time": dt * n_steps, "wall_time_s": wall_time,
        "out": out,
    }, indent=2))


if __name__ == "__main__":
    main()
