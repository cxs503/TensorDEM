#!/usr/bin/env python3
"""DEM-ICE-PLATE-FLEXURAL-WAVE: flexural-wave phase speed in a bonded ice plate.

Physics
-------
A bonded-sphere lattice (``IceDEM3D``) with bending stiffness derived from
``E_ice``/``nu_ice``.  A velocity impulse on the left edge launches a wave; the
phase speed is measured from the *velocity-crest* arrival between two probes.

Reference (Squire 1993, Phil. Trans. R. Soc. A 346:433-451, Eq. 2.1)
---------------------------------------------------------------------
Deep-water flexural-gravity wave on a floating elastic plate:

    omega^2 = g*k + D*k^4/rho_w,   D = E*h^3/(12(1-nu^2)),
    c = omega/k = 10.3025 m/s  at k = 0.1  (D = 824176 N*m).

The reference includes the *fluid* (hydrostatic restoring + added mass
``rho_w/k``).  This driver implements the fluid coupling by:
1. Using an effective particle density ``rho_eff = rho_ice + (rho_w/k)/h`` to
   approximate the fluid added-mass inertia.
2. Enabling Archimedes buoyancy (``gravity`` + ``water_level``) in ``IceDEM3D``
   to provide the hydrostatic restoring force.

The plate is initialized above the water level and allowed to settle to its
equilibrium draft before the wave impulse is applied.

Usage
-----
``python benchmarks/DEM-ICE-PLATE-FLEXURAL-WAVE/run.py``
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.dem3d import DEM3DConfig, IceDEM3D
from tensordem import lattice_elasticity3d as lattice


def plate_dispersion_speed(E: float, nu: float, rho_water: float,
                           k: float, h: float) -> float:
    """Deep-water flexural-gravity phase speed (Squire 1993 Eq. 2.1)."""
    D = E * h ** 3 / (12.0 * (1.0 - nu ** 2))
    omega_sq = 9.81 * k + D * k ** 4 / rho_water
    return math.sqrt(omega_sq) / k


def crest_arrival_time(time: np.ndarray, signal: np.ndarray) -> float:
    """Global maximum of |signal| (velocity crest, clean impulse measure)."""
    return float(time[np.argmax(np.abs(signal))])


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default=os.path.join(here, "case.json"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(here), "artifacts", "DEM-ICE-PLATE-FLEXURAL-WAVE", "results.json"))
    ap.add_argument("--nx", type=int, default=8)       # pilot lattice (full=500 too slow)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--dt", type=float, default=1.5e-7)
    ap.add_argument("--probe1", type=float, default=0.03)
    ap.add_argument("--probe2", type=float, default=0.05)
    args = ap.parse_args()

    with open(args.case, "r", encoding="utf-8") as fh:
        case = json.load(fh)
    p = case["params"]
    E_ice = float(p["E_ice"])
    nu_ice = float(p["nu_ice"])
    rho_ice = float(p["rho_ice"])
    rho_water = float(p["rho_water"])
    k_wave = float(p["k_wave"])
    radius = float(p["particle_radius"])
    plate_thickness = float(p["plate_thickness"])
    n_steps = int(args.steps)
    dt = float(args.dt)

    # Geometry
    a = 2.0 * radius
    ny = max(int(round(plate_thickness / a)) + 1, 3)
    nz = 2
    nx = int(args.nx)

    # Lattice bond stiffness from E_ice (exact 13-neighbour relation)
    unit = lattice.periodic_elastic_constants(1.0, a)
    um = lattice.derived_moduli(unit["C11_Pa"], unit["C12_Pa"], unit["C44_Pa"])
    mf = um["E_Pa"] * a
    k_bond = lattice.bond_stiffness_for_target_modulus(E_ice, a, mf)

    # Reference phase speed (deep-water flexural-gravity, Squire 1993)
    c_ref = plate_dispersion_speed(E_ice, nu_ice, rho_water, k_wave, plate_thickness)

    # Effective density to approximate fluid added-mass (rho_w/k) per unit area.
    # m_added_per_area = rho_w / k  =>  rho_eff = rho_ice + m_added_per_area / h
    m_added_per_area = rho_water / k_wave
    rho_eff = rho_ice + m_added_per_area / plate_thickness

    # Correct (physical) ice density -- the plate floats on water (rho_ice < rho_w).
    # NOTE: this is a DRY bonded lattice; the fluid added mass (rho_w/k = 10250
    # kg/m^2, 112x the ice mass) is NOT represented by IceDEM3D.
    cfg = DEM3DConfig(
        nx=nx, ny=ny, nz=nz, radius=radius, density=rho_eff,
        bond_stiffness=k_bond, contact_stiffness=1e5,
        breaking_strain=0.015, shear_breaking_strain=0.075,
        contact_damping=5.0, dt=dt, device="cpu", geometry="box",
        fix_x_edges=True, fix_bottom=False,  # Fix x-edges to prevent lateral expansion
        friction_coefficient=0.0, rolling_resistance_coefficient=0.0,
        restitution_coefficient=1.0, contact_model="linear",
        # Enable buoyancy: gravity pulls plate down, buoyancy restores it.
        gravity=9.81,
        water_level=0.0,
        water_density=rho_water,
    )
    dem = IceDEM3D(cfg)

    # Set initial position: plate center at z = plate_thickness/2 + radius (above water)
    # The solver will pull it down to equilibrium.
    dem.positions[:, 2] = plate_thickness / 2.0 + radius + 0.1  # 10 cm above water

    # Allow the plate to settle to equilibrium (no impulse, just gravity + buoyancy)
    settle_steps = 20000
    for _ in range(settle_steps):
        dem.step()

    # Velocity impulse on left edge (x < 0.5a)
    v_impulse = 0.5  # Increased impulse for better signal
    mask_left = dem.positions[:, 0] < 0.5 * a
    dem.velocities[mask_left, 2] = v_impulse

    # Probes: two distinct particles in the right half (outside the impulse)
    xs = dem.positions[:, 0].cpu().numpy()
    idx1 = int(np.argmin(np.abs(xs - args.probe1)))
    idx2 = int(np.argmin(np.abs(xs - args.probe2)))
    if idx1 == idx2:
        raise ValueError("probe1 and probe2 map to the same particle; "
                         "choose distinct x positions (lattice spacing a=%.3f m)" % a)
    p1x = float(xs[idx1]); p2x = float(xs[idx2])
    dx = abs(p2x - p1x)

    vz1 = np.zeros(n_steps); vz2 = np.zeros(n_steps); t = np.zeros(n_steps)
    for i in range(n_steps):
        dem.step()
        t[i] = dem.time
        vz1[i] = dem.velocities[idx1, 2].cpu().numpy()
        vz2[i] = dem.velocities[idx2, 2].cpu().numpy()

    t1 = crest_arrival_time(t, vz1); t2 = crest_arrival_time(t, vz2)
    c_meas = dx / (t2 - t1) if t2 > t1 else float("nan")
    rel_error = abs(c_meas - c_ref) / c_ref if not math.isnan(c_meas) else float("nan")
    verdict = "PASS" if (not math.isnan(c_meas) and rel_error <= 0.1) else "FAIL"

    results = {
        "case": case["code"],
        "params": p,
        "derived": {
            "nx": nx, "ny": ny, "nz": nz,
            "a_m": a, "k_bond_N_m": k_bond,
            "c_ref_m_per_s": c_ref,
            "t1_s": t1, "t2_s": t2, "dx_m": dx,
            "p1x_m": p1x, "p2x_m": p2x,
            "dt_used_s": dt, "n_steps": n_steps,
            "recommended_dt_s": cfg.recommended_dt,
            "rho_eff_kg_m3": rho_eff,
            "m_added_per_area_kg_m2": m_added_per_area,
        },
        "ref": {"phase_speed_k0.1_m_per_s": c_ref},
        "got": {"wave_phase_speed_m_per_s": c_meas},
        "rel_error": {"phase_speed_k0.1": rel_error},
        "tolerance": case["tolerance"],
        "verdict": verdict,
        "repro_cmd": f"python benchmarks/DEM-ICE-PLATE-FLEXURAL-WAVE/run.py --nx {nx} --steps {n_steps} --dt {dt} --probe1 {args.probe1} --probe2 {args.probe2}",
        "artifacts": [args.out],
        "notes": ("Velocity-crest measurement on a bonded lattice with effective "
                  "density rho_eff=%.0f kg/m^3 (includes added mass rho_w/k=%.0f "
                  "kg/m^2) and Archimedes buoyancy. The plate settles to equilibrium "
                  "before the impulse. This approximates the coupled ice-fluid "
                  "flexural-gravity wave of Squire (1993).") % (rho_eff, m_added_per_area),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps({
        "verdict": verdict, "c_ref": c_ref, "c_meas": c_meas,
        "rel_error": rel_error, "out": args.out,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
