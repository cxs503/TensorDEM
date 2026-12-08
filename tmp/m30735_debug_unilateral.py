#!/usr/bin/env python3
"""Debug: print the far-end velocity trace for the unilateral linear chain."""
import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.chain_waves import (
    gaussian_velocity_profile,
    long_wavelength_speed,
    particle_mass,
    recommended_dt_1d,
)

radius = 0.001
density = 2500.0
k_n = 1.0e5
v0 = 1.0
n = 64

mass = particle_mass(radius, density)
d = 2.0 * radius
c = long_wavelength_speed(k_n, mass, d)
dt = recommended_dt_1d(k_n, mass)
travel = (n - 1) * d / c
t_end = 1.6 * travel
v0_prof = gaussian_velocity_profile(n, centre=0.0, width=3.0, amplitude=v0)

print(f"v0 profile (first 10): {np.round(v0_prof[:10], 3)}")
print(f"v0 at far end (n-1): {v0_prof[-1]:.6e}")
print(f"travel={travel:.4e} s  t_end={t_end:.4e} s")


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
    active = np.zeros(n - 1, dtype=bool)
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
    return {
        "time": np.asarray(t_arr), "v_far": np.asarray(v_far),
        "f_far": np.asarray(f_far),
    }


sim = run_unilateral(n, radius, density, k_n, v0_prof, dt, t_end, 1.0)
t = sim["time"]
v = sim["v_far"]
f = sim["f_far"]
# print the far-end velocity at a few time points around the expected arrival
i_arr = int(travel / dt)
print(f"\nFar-end velocity around expected arrival (t={travel:.4e} s):")
for i in range(max(0, i_arr - 20), min(len(t), i_arr + 20), 4):
    print(f"  t={t[i]:.4e} s  v_far={v[i]:.6e} m/s  f_far={f[i]:.6e} N")
print(f"\nmax |v_far| = {np.max(np.abs(v)):.6e} m/s at t={t[int(np.argmax(np.abs(v)))]:.4e} s")
print(f"max |f_far| = {np.max(np.abs(f)):.6e} N at t={t[int(np.argmax(np.abs(f)))]:.4e} s")
