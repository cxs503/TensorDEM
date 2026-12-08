#!/usr/bin/env python3
"""Quick probe: Hertzian chain impact-point vs far-end peak force, e=1 and e<1."""
import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.chain_waves import particle_mass
from tensordem.granular_chain.chain import ChainConfig, HertzianChain
from tensordem.granular_chain.nlsm import (
    hertz_stiffness,
    impact_peak_force,
    nesterenko_speed,
)

radius = 0.001
density = 2500.0
E = 200.0e9
nu = 0.30
v0 = 1.0
n = 64

e_star = E / (2.0 * (1.0 - nu ** 2))
k = hertz_stiffness(radius, radius, e_star)
a = 2.0 * radius
mass = particle_mass(radius, density)

f_m = impact_peak_force(v0, k, a, mass)
v_s = nesterenko_speed(f_m, k, a, mass)
t_arr_ref = (n - 1) * a / v_s
print(f"Nesterenko ref: F_m={f_m:.4f} N  v_s={v_s:.2f} m/s  t_arr_ref={t_arr_ref:.4e} s")

for e in (1.0, 0.9, 0.7, 0.5):
    cfg = ChainConfig(
        n=n, radius=radius, density=density,
        young_modulus=E, poisson_ratio=nu,
        restitution=e, impact_velocity=v0,
        pin_ends=False, linear_contact=False,
        dt_factor=0.01, seed=0,
    )
    chain = HertzianChain(cfg)
    rec = chain.run(monitor_contacts=[0, n - 2], energy_stride=5)
    f_impact = float(rec["peak_force"][0])
    f_far = float(rec["peak_force"][n - 2])
    t_impact = float(rec["peak_time"][0])
    t_far = float(rec["peak_time"][n - 2])
    e_hist = np.asarray(rec["energy"]["total"], dtype=float)
    e0 = float(rec["energy"]["e0"])
    e_loss = (e0 - e_hist.min()) / abs(e0) if e0 > 0 else float("nan")
    print(f"e={e:.1f}  F_impact={f_impact:.4f} N (ref {f_m:.4f}, "
          f"rel={abs(f_impact - f_m) / f_m:.2%})  "
          f"F_far={f_far:.4f} N  "
          f"t_far={t_far:.4e} s (ref {t_arr_ref:.4e}, "
          f"rel={abs(t_far - t_arr_ref) / t_arr_ref:.2%})  "
          f"E_loss={e_loss:.2%}  n_events={rec['n_restitution_events']}")
