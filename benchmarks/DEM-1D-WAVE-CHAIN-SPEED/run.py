#!/usr/bin/env python3
"""DEM-1D-WAVE-CHAIN-SPEED: 1-D linear-spring chain, elastic wave speed vs exact
monatomic dispersion.

Physics
-------
A 1-D chain of ``N`` identical spheres (radius ``R``, density ``rho``) joined by
linear contact springs of stiffness ``k_n``.  The centre spacing is
``d = 2 R`` and the particle mass is ``m = rho (4/3) pi R^3``.  An initial
velocity impulse on particle 0 launches an elastic pulse that propagates with the
long-wavelength sound speed

    c = d sqrt(k_n / m)

which is the ``q -> 0`` group velocity of the exact monatomic-chain dispersion

    omega(q) = 2 sqrt(k_n / m) |sin(q d / 2)|.

Solver reuse
------------
The chain is integrated with the *same* bond law and the *same* symplectic-Euler
time stepper that ``tensordem.dem3d.IceDEM3D`` uses for its ``bond_model="linear"``
bonds (``tensordem.chain_waves.run_chain_1d``):

* bond force  ``F = k_n * extension``  (``IceDEM3D._bond_force``, linear branch)
* stepper     ``v += (F/m) dt;  x += v dt``  (``IceDEM3D.step``)

``IceDEM3D`` itself cannot express a pure 1-D chain (its ``DEM3DConfig`` requires
``ny, nz >= 2``, which adds off-axis bonds and changes the physics), so the 1-D
chain is assembled here with the identical force law and stepper.  This is the
minimal faithful realisation of the case spec.

Measurement
-----------
* ``crest arrival time`` at particle ``N-1``: the **global maximum** of the
  far-end *velocity* ``|v_{N-1}(t)|`` (parabola-refined).  The velocity is the
  clean measure of a velocity impulse: the displacement carries a ``1/omega``
  weighting that biases the crest toward the slow low-frequency modes, while the
  velocity packet propagates at the group velocity of its wavenumbers.
* ``measured speed``  ``c_meas = (N-1) d / t_arrival``.
* ``predicted arrival time``: the **finite-chain normal-mode** expansion
  ``v_{N-1}(t) = sum_m A_m phi_m(N-1) cos(omega_m t)`` built from the exact
  dispersion ``omega(q_m) = 2 sqrt(k_n/m) |sin(q_m d/2)|`` with
  ``q_m = m pi/(N d)`` (the ``m = 0`` rigid translation is not a wave).  This is
  the correct reference for a finite free-free chain (the previous round's
  plane-wave sum over the full Brillouin zone is the *infinite*-chain solution
  and does not respect the free boundaries).

Outputs ``results.json`` (all numbers programmatic, zero hand-copy) and a
``verdict.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

import numpy as np

# Make sure this checkout's ``src`` is importable even when the package is run
# directly (the installed ``tensordem`` may point at a different worktree).
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.chain_waves import (
    crest_arrival_time,
    far_end_velocity,
    gaussian_velocity_profile,
    long_wavelength_speed,
    particle_mass,
    recommended_dt_1d,
    run_chain_1d,
)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default=os.path.join(here, "case.json"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(here), "artifacts", "DEM-1D-WAVE-CHAIN-SPEED", "results.json"))
    ap.add_argument("--v-imp", type=float, default=1.0,
                    help="initial velocity impulse on particle 0 [m/s]")
    ap.add_argument("--run-frac", type=float, default=1.6,
                    help="run time = run-frac * travel time (to capture the crest)")
    ap.add_argument("--packet-width", type=float, default=3.0,
                    help="Gaussian packet width in particle indices (long-wavelength excitation)")
    args = ap.parse_args()

    with open(args.case, "r", encoding="utf-8") as fh:
        case = json.load(fh)
    p = case["params"]
    radius = float(p["radius"])
    density = float(p["density"])
    k_n = float(p["contact_stiffness_k_n"])
    n_sizes = [16, 32, 64, 128]

    mass = particle_mass(radius, density)
    d = 2.0 * radius
    c_ref = long_wavelength_speed(k_n, mass, d)
    dt = recommended_dt_1d(k_n, mass)

    # Reference values from the case spec.
    ref_speed = None
    ref_disp = None
    for r in case["ref"]:
        if r["quantity"] == "long_wavelength_sound_speed":
            ref_speed = float(r["value"])
        elif r["quantity"] == "dispersion_relation_check":
            ref_disp = float(r["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])

    results: dict[str, Any] = {
        "case": case["code"],
        "params": p,
        "derived": {
            "mass_kg": mass,
            "spacing_m": d,
            "dt_s": dt,
            "v_imp_m_per_s": args.v_imp,
            "packet_width_particles": args.packet_width,
            "c_ref_computed_m_per_s": c_ref,
        },
        "ref": {
            "long_wavelength_sound_speed_m_per_s": ref_speed,
            "dispersion_relation_check": ref_disp,
        },
        "tolerance": case["tolerance"],
        "sizes": {},
    }

    # Long-wavelength excitation: Gaussian velocity packet on particle 0.
    for n in n_sizes:
        travel = (n - 1) * d / c_ref
        t_end = args.run_frac * travel
        v0 = gaussian_velocity_profile(n, centre=0.0, width=args.packet_width,
                                       amplitude=args.v_imp)
        sim = run_chain_1d(
            n, radius=radius, density=density, k_n=k_n,
            v0=v0, dt=dt, t_end=t_end)
        t_arr = crest_arrival_time(sim["time"], sim["v_far"])
        c_meas = (n - 1) * d / t_arr

        # Finite-chain normal-mode prediction (same packet, same measurement).
        t_pred_grid = np.linspace(0.0, t_end, 20000, dtype=np.float64)
        v_pred = far_end_velocity(
            t_pred_grid, n=n, radius=radius, density=density, k_n=k_n, v0=v0)
        t_pred = crest_arrival_time(t_pred_grid, v_pred)
        ratio = t_pred / t_arr if t_arr > 0 else float("nan")

        results["sizes"][str(n)] = {
            "n_particles": n,
            "travel_time_s": travel,
            "t_end_s": t_end,
            "steps": sim["steps"],
            "crest_arrival_s": t_arr,
            "measured_speed_m_per_s": c_meas,
            "rel_error_speed": abs(c_meas - c_ref) / abs(c_ref),
            "predicted_arrival_s": t_pred,
            "arrival_ratio_pred_over_meas": ratio,
            "rel_error_arrival_ratio": abs(ratio - ref_disp) / abs(ref_disp),
        }

    # Headline: use the largest N (most resolved) for the verdict.
    headline_n = str(max(n_sizes))
    h = results["sizes"][headline_n]
    speed_ok = h["rel_error_speed"] <= rel_tol
    disp_ok = h["rel_error_arrival_ratio"] <= rel_tol
    verdict = "PASS" if (speed_ok and disp_ok) else "FAIL"

    results["verdict"] = verdict
    results["headline_size"] = headline_n
    results["pass"] = {
        "long_wavelength_sound_speed": speed_ok,
        "dispersion_relation_check": disp_ok,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps({
        "verdict": verdict,
        "c_ref": c_ref,
        "c_meas_N%d" % int(headline_n): h["measured_speed_m_per_s"],
        "rel_error_speed": h["rel_error_speed"],
        "arrival_ratio": h["arrival_ratio_pred_over_meas"],
        "out": args.out,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
