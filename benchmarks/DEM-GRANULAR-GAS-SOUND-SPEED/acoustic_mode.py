#!/usr/bin/env python3
"""Long-wavelength acoustic response of a 2-D dilute granular gas.

A longitudinal velocity mode ``v_x += A sin(k x)`` with ``k = 2 pi / L`` is
imposed on an equilibrated elastic disk gas (periodic box, frictionless,
no gravity) and the coherent velocity amplitude

    u_k(t) = (2/N) sum_i v_x,i sin(k x_i)

is tracked.  The mode oscillates with ``omega = c_s k`` damped by viscosity /
phase mixing; fitting ``u_k(t) = exp(-gamma t) [a cos(omega t) + b sin(omega t)]``
gives an independent dynamical measurement of the sound speed that is compared
with the three predictions of the companion benchmark:

* ideal-gas             ``c_s = sqrt(2 k_B T / m) = v_rms``
* total-pressure gamma=2 ``sqrt(2 P_total / rho) = v_rms sqrt(Z)``
* adiabatic hard-disk   ``sqrt((k_B T/m)(Z^2 + Z + phi Z'))``

Usage:
    python benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/acoustic_mode.py \
        --n 1000 --phi 0.0785 --kn 1e3 --t-total 1.5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensordem.granular2d.engine import DiskConfig, DiskSystem  # noqa: E402
from tensordem.granular2d.stress import pressure_tensor  # noqa: E402

sys.path.insert(0, str(_HERE.parent))
try:
    from run import (  # noqa: E402
        THICKNESS_M,
        adiabatic_c_s,
        henderson_z,
        ideal_c_s,
        maxwellian_velocities,
        non_overlapping_positions,
    )
except ImportError:  # pragma: no cover - direct execution fallback
    raise


def damped_cos(t, a, b, omega, gamma, c0):
    return np.exp(-gamma * t) * (a * np.cos(omega * t) + b * np.sin(omega * t)) + c0


def fit_mode(t: np.ndarray, u: np.ndarray, omega_guess: float) -> dict:
    # coarse scan to seed the non-linear fit (avoids local minima in omega)
    best = None
    for omega in np.linspace(0.4 * omega_guess, 1.8 * omega_guess, 141):
        for gamma in np.linspace(0.0, 6.0, 25):
            env = np.exp(-gamma * t)
            X = np.column_stack([env * np.cos(omega * t), env * np.sin(omega * t), np.ones_like(t)])
            coef, *_ = np.linalg.lstsq(X, u, rcond=None)
            resid = float(np.sum((u - X @ coef) ** 2))
            if best is None or resid < best[0]:
                best = (resid, omega, gamma, coef)
    _, om0, g0, coef = best
    p0 = [coef[0], coef[1], om0, g0, coef[2]]
    popt, pcov = curve_fit(damped_cos, t, u, p0=p0, maxfev=20000)
    perr = np.sqrt(np.maximum(np.diag(pcov), 0.0))
    a, b, omega, gamma, c0 = popt
    pred = damped_cos(t, *popt)
    return {
        "omega_rad_per_s": float(omega),
        "omega_stderr": float(perr[2]),
        "gamma_damping_per_s": float(gamma),
        "gamma_stderr": float(perr[3]),
        "amplitude_ms": float(math.hypot(a, b)),
        "offset_ms": float(c0),
        "residual_rms_ms": float(np.sqrt(np.mean((u - pred) ** 2))),
        "signal_rms_ms": float(np.sqrt(np.mean((u - u.mean()) ** 2))),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--phi", type=float, default=0.0785)
    p.add_argument("--box", type=float, default=1.0)
    p.add_argument("--kT", type=float, default=1e-6)
    p.add_argument("--mass", type=float, default=1e-6)
    p.add_argument("--kn", type=float, default=1e3)
    p.add_argument("--amplitude", type=float, default=0.15)
    p.add_argument("--t-equil", type=float, default=0.0)
    p.add_argument("--t-total", type=float, default=1.5)
    p.add_argument("--sample-dt", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str,
                   default="artifacts/DEM-GRANULAR-GAS-SOUND-SPEED/acoustic.json")
    args = p.parse_args(argv)

    n = args.n
    lx = ly = args.box
    area = lx * ly
    diameter = math.sqrt(4.0 * args.phi * area / (math.pi * n))
    radius = 0.5 * diameter
    density = args.mass / (math.pi * radius ** 2 * THICKNESS_M)
    cfg = DiskConfig(kn=args.kn, kt_ratio=0.5, zeta=0.0, mu=0.0, mu_rolling=0.0,
                     density=density, thickness=THICKNESS_M, gravity=(0.0, 0.0), dt=None)
    pos = non_overlapping_positions(n, lx, ly, diameter, seed=args.seed)
    system = DiskSystem(pos, np.full(n, radius), cfg, periodic_x=lx, periodic_y=ly)
    v = maxwellian_velocities(n, args.kT, args.mass, seed=args.seed + 1)
    k = 2.0 * math.pi / lx
    v[:, 0] += args.amplitude * np.sin(k * system.pos[:, 0])
    v[:, 0] -= v[:, 0].mean()
    system.vel = v
    dt = system.dt
    ke0 = system.kinetic_energy()
    T0 = ke0 / n
    n_eq = int(round(args.t_equil / dt))
    n_tot = int(round(args.t_total / dt))
    sample_every = max(1, int(round(args.sample_dt / dt)))
    n_samp = n_tot // sample_every
    print(f"N={n} d={diameter:.6g} phi={args.phi} kn={args.kn:g} dt={dt:.3e} "
          f"A={args.amplitude} n_samp={n_samp}", flush=True)

    if n_eq:
        system.step(n_eq)
    t_list, u_sin, u_cos, rho_sin, rho_cos, ke_list = [], [], [], [], [], []
    t0 = time.time()
    for i in range(n_samp):
        system.step(sample_every)
        x = system.pos[:, 0]
        vx = system.vel[:, 0]
        t_list.append(system.time)
        u_sin.append(2.0 / n * float(np.sum(vx * np.sin(k * x))))
        u_cos.append(2.0 / n * float(np.sum(vx * np.cos(k * x))))
        rho_sin.append(2.0 / n * float(np.sum(np.sin(k * x))))
        rho_cos.append(2.0 / n * float(np.sum(np.cos(k * x))))
        ke_list.append(system.kinetic_energy())
        if (i + 1) % 50 == 0:
            print(f"  t={system.time:.3f} u_sin={u_sin[-1]:+.4f} u_cos={u_cos[-1]:+.4f} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
    t = np.asarray(t_list)
    u_sin = np.asarray(u_sin)
    u_cos = np.asarray(u_cos)

    omega_guess = ideal_c_s(args.kT, args.mass) * k
    fit = fit_mode(t, u_sin, omega_guess)
    c_s_ac = fit["omega_rad_per_s"] / k
    c_s_ac_err = fit["omega_stderr"] / k

    T_meas = float(np.mean(ke_list)) / n
    phi = n * math.pi * radius ** 2 / area
    z_h = henderson_z(phi)
    c_s_ideal = ideal_c_s(T_meas, args.mass)
    c_s_total_naive = c_s_ideal * math.sqrt(z_h)
    c_s_adiab = adiabatic_c_s(T_meas, args.mass, phi)

    out = {
        "mission_id": 33406,
        "benchmark_code": "DEM-GRANULAR-GAS-SOUND-SPEED",
        "kind": "long_wavelength_acoustic_mode",
        "params": {
            "n_particles": n, "phi": phi, "diameter_m": diameter, "kn_N_per_m": args.kn,
            "dt_s": dt, "amplitude_ms": args.amplitude, "t_total_s": args.t_total,
            "sample_dt_s": args.sample_dt, "k_rad_per_m": k, "wavelength_m": lx,
            "steps": n_tot,
        },
        "measurement": {
            "fit": fit,
            "c_s_acoustic_ms": c_s_ac,
            "c_s_acoustic_stderr_ms": c_s_ac_err,
            "u_sin_trace": [float(x) for x in u_sin],
            "u_cos_trace": [float(x) for x in u_cos],
            "time_trace": [float(x) for x in t],
            "mode_energy_fraction": float(0.5 * args.mass * n * (args.amplitude ** 2 / 2.0) / ke0),
        },
        "predictions": {
            "c_s_ideal_gas_ms": c_s_ideal,
            "c_s_total_pressure_gamma2_henderson_ms": c_s_total_naive,
            "c_s_adiabatic_hard_disk_ms": c_s_adiab,
        },
        "comparison": {
            "rel_diff_vs_ideal": (c_s_ac - c_s_ideal) / c_s_ideal,
            "rel_diff_vs_total_pressure": (c_s_ac - c_s_total_naive) / c_s_total_naive,
            "rel_diff_vs_adiabatic_hard_disk": (c_s_ac - c_s_adiab) / c_s_adiab,
        },
        "conservation": {
            "temperature_J": T_meas,
            "kinetic_energy_rel_drift": float(abs(float(np.mean(ke_list)) - ke0) / ke0),
            "kinetic_energy_min_over_max": float(np.min(ke_list) / np.max(ke_list)),
        },
        "wall_clock_s": time.time() - t0,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"omega={fit['omega_rad_per_s']:.4f}±{fit['omega_stderr']:.4f} rad/s -> "
          f"c_s={c_s_ac:.4f}±{c_s_ac_err:.4f} m/s "
          f"(ideal {c_s_ideal:.4f}, sqrt(Z) gamma2 {c_s_total_naive:.4f}, "
          f"adiabatic hard-disk {c_s_adiab:.4f})", flush=True)
    print(f"gamma={fit['gamma_damping_per_s']:.3f} 1/s  residual rms={fit['residual_rms_ms']:.4f}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
