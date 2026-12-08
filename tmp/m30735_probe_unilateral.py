#!/usr/bin/env python3
"""Probe: unilateral linear chain + restitution. Check the impedance-based
peak force and the e-independence of the initial wave."""
import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.chain_waves import (
    crest_arrival_time,
    gaussian_velocity_profile,
    long_wavelength_speed,
    particle_mass,
    recommended_dt_1d,
)

radius = 0.001
density = 2500.0
k_n = 1.0e5
v0 = 1.0
n = 128

mass = particle_mass(radius, density)
d = 2.0 * radius
c = long_wavelength_speed(k_n, mass, d)
Z = np.sqrt(mass * k_n)
dt = recommended_dt_1d(k_n, mass)
travel = (n - 1) * d / c
t_end = 1.6 * travel
v0_prof = gaussian_velocity_profile(n, centre=0.0, width=3.0, amplitude=v0)

print(f"c={c:.4f} m/s  Z={Z:.4f} kg/s  Z*v0={Z * v0:.4f} N  travel={travel:.4e} s")


def run_unilateral(n, radius, density, k_n, v0, dt, t_end, e):
    mass = particle_mass(radius, density)
    d = 2.0 * radius
    x = np.arange(n, dtype=np.float64) * d
    v = np.asarray(v0, dtype=np.float64).copy()
    steps = int(round(t_end / dt))
    t = 0.0
    t_arr = [0.0]
    v_far = [float(v[-1])]
    f_far = [0.0]
    e_tot = [0.5 * mass * float(np.sum(v ** 2))]
    active = np.zeros(n - 1, dtype=bool)
    n_events = 0
    for _ in range(steps):
        ext = np.diff(x) - d
        f = np.where(ext > 0.0, k_n * ext, 0.0)
        acc = np.zeros(n)
        acc[:-1] -= f / mass
        acc[1:] += f / mass
        v_half = v + 0.5 * dt * acc
        x_new = x + dt * v_half
        ext_new = np.diff(x_new) - d
        opened = active & (ext_new <= 0.0)
        if e < 1.0 and opened.any():
            for i in np.nonzero(opened)[0]:
                vn = v_half[i + 1] - v_half[i]
                if vn <= 0.0:
                    continue
                mu = 0.5 * mass
                impulse = (1.0 - e) * vn * mu
                v_half[i] += impulse / mass
                v_half[i + 1] -= impulse / mass
                n_events += 1
        active = ext_new > 0.0
        f_new = np.where(ext_new > 0.0, k_n * ext_new, 0.0)
        acc_new = np.zeros(n)
        acc_new[:-1] -= f_new / mass
        acc_new[1:] += f_new / mass
        v = v_half + 0.5 * dt * acc_new
        x = x_new
        t += dt
        t_arr.append(t)
        v_far.append(float(v[-1]))
        f_far.append(float(f_new[-1]))
        pe = 0.5 * k_n * float(np.sum(np.maximum(ext_new, 0.0) ** 2))
        ke = 0.5 * mass * float(np.sum(v ** 2))
        e_tot.append(ke + pe)
    return {
        "time": np.asarray(t_arr), "v_far": np.asarray(v_far),
        "f_far": np.asarray(f_far), "e_tot": np.asarray(e_tot),
        "n_events": n_events,
    }


for e in (1.0, 0.9, 0.7, 0.5):
    sim = run_unilateral(n, radius, density, k_n, v0_prof, dt, t_end, e)
    t_arr = crest_arrival_time(sim["time"], sim["v_far"])
    f_peak = float(np.max(np.abs(sim["f_far"])))
    e0 = float(sim["e_tot"][0])
    e_loss = (e0 - float(sim["e_tot"].min())) / abs(e0) if e0 > 0 else float("nan")
    c_meas = (n - 1) * d / t_arr
    print(f"e={e:.1f}  t_arr={t_arr:.4e} s (ref {travel:.4e}, "
          f"rel={abs(t_arr - travel) / travel:.2%})  "
          f"c_meas={c_meas:.2f} m/s (ref {c:.2f}, rel={abs(c_meas - c) / c:.2%})  "
          f"F_peak={f_peak:.4f} N  E_loss={e_loss:.2%}  n_events={sim['n_events']}")
