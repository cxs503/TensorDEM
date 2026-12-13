#!/usr/bin/env python3
"""Report figure for DEM-3D-LATTICE-WAVE-DISPERSION (m32056, round 2).

Left:  [100] bulk dispersion, assembled 26-bond dynamical matrix vs closed form.
Right: solver station displacement trace vs linear-superposition prediction
       (FFT of the initial packet x exact bar dispersion), crest markers.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

_SRC = str(Path(__file__).resolve().parent.parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensordem.lattice_waves import (
    PulseSpec,
    bulk_dispersion,
    cross_section_bloch,
    dispersion_along_100,
    longitudinal_branch_index,
    peak_time,
    pulse_experiment,
)

R = 0.01
A = 0.02
DENSITY = 917.0
K = 1000.0
MASS = DENSITY * (4.0 / 3.0) * math.pi * R ** 3
NY = NZ = 2
NX = 201
PACKET_CELL = 100
WIDTH_CELLS = 15.0
STATIONS = (120, 140)
AMP = 1e-6
STEPS = 800


def main() -> None:
    here = Path(__file__).resolve().parent
    out = here.parent.parent / "artifacts" / "DEM-3D-LATTICE-WAVE-DISPERSION"
    out.mkdir(parents=True, exist_ok=True)

    # ---- left panel: bulk dispersion along [100] ------------------------- #
    n_k = 61
    ks = np.linspace(1e-4 / A, math.pi / A, n_k)
    om_l_asm, om_t_asm, om_l_cf, om_t_cf = [], [], [], []
    for k in ks:
        d = bulk_dispersion([float(k), 0.0, 0.0], bond_stiffness=K,
                            mass=MASS, spacing=A)
        om_l_asm.append(d["omega_rad_s"][2])
        om_t_asm.append(d["omega_rad_s"][0])
        cf = dispersion_along_100(float(k), bond_stiffness=K, mass=MASS,
                                  spacing=A)
        om_l_cf.append(cf["omega_L_rad_s"])
        om_t_cf.append(cf["omega_T_rad_s"])
    ka = ks * A
    c_l = math.sqrt((13.0 / 3.0) * K / A / (MASS / A ** 3))
    c_t = math.sqrt((7.0 / 3.0) * K / A / (MASS / A ** 3))

    # ---- right panel: solver pulse vs linear superposition ---------------- #
    spec = PulseSpec(nx=NX, ny=NY, nz=NZ, packet_cell=PACKET_CELL,
                    packet_width_cells=WIDTH_CELLS, station_cells=STATIONS,
                    amplitude_m=AMP)
    res = pulse_experiment(spec, bond_stiffness=K, radius=R, density=DENSITY,
                           contact_stiffness=1000.0, contact_damping=0.0,
                           steps=STEPS)
    times = np.array(res["times_s"])
    v = np.array(res["velocity_x_m_per_s"][0])
    u = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(times))])
    t_arr = float(peak_time(times.tolist(), u.tolist()))

    # linear superposition: u(x,t) = Re sum_k A(k) exp(i(kx - omega(k) t))
    prof = res["initial_profile"]
    x = np.array(prof["x_m"])
    ux = np.array(prof["ux_m"])
    dx = float(prof["spacing_m"])
    n = len(x)
    kk = 2.0 * np.pi * np.fft.rfftfreq(n, d=dx)
    Ak = np.fft.rfft(ux)
    branch = longitudinal_branch_index(bond_stiffness=K, mass=MASS, spacing=A,
                                       ny=NY, nz=NZ)
    om = np.array([cross_section_bloch(float(k), bond_stiffness=K, mass=MASS,
                                       spacing=A, ny=NY, nz=NZ)["omega_rad_s"][branch]
                   for k in kk])
    x_st = x[STATIONS[0]]
    t_grid = times
    u_pred = np.array([
        float(np.real(np.sum(Ak * np.exp(1j * (kk * x_st - om * t)))).real)
        for t in t_grid
    ])
    t_pred = float(t_grid[int(np.argmax(np.abs(u_pred)))])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(ka, om_l_asm, "o-", ms=3, lw=1.2, label="assembled 26-bond matrix (L)")
    ax1.plot(ka, om_t_asm, "s-", ms=3, lw=1.2, label="assembled 26-bond matrix (T)")
    ax1.plot(ka, om_l_cf, "--", lw=1.0, color="tab:red", label="closed form (L)")
    ax1.plot(ka, om_t_cf, "--", lw=1.0, color="tab:blue", label="closed form (T)")
    ax1.plot([0, 0.9], [0, c_l * 0.9], ":", color="k", lw=1.0)
    ax1.plot([0, 0.9], [0, c_t * 0.9], ":", color="k", lw=1.0)
    ax1.annotate(f"k->0 slope: c_L={c_l:.3f}, c_T={c_t:.3f} m/s",
                 xy=(0.55, 0.82), fontsize=8)
    ax1.set_xlabel("k a  (-)")
    ax1.set_ylabel(r"$\omega$ (rad/s)")
    ax1.set_title("[100] bulk dispersion: assembled vs closed form")
    ax1.legend(fontsize=7, loc="upper left")
    ax1.grid(alpha=0.3)

    ax2.plot(times * 1e3, u * 1e6, lw=1.2, label="solver station (integrated)")
    ax2.plot(t_grid * 1e3, u_pred * 1e6, "--", lw=1.2,
             label="linear superposition (exact bar dispersion)")
    ax2.axvline(t_arr * 1e3, color="tab:red", ls=":", lw=1.2)
    ax2.axvline(t_pred * 1e3, color="tab:blue", ls=":", lw=1.2)
    ax2.annotate(f"measured crest {t_arr*1e3:.2f} ms", xy=(t_arr * 1e3, 0.92),
                 xytext=(t_arr * 1e3 + 1.2, 0.92), fontsize=8, color="tab:red")
    ax2.annotate(f"predicted {t_pred*1e3:.2f} ms", xy=(t_pred * 1e3, 0.80),
                 xytext=(t_pred * 1e3 + 1.2, 0.80), fontsize=8, color="tab:blue")
    ax2.set_xlabel("t (ms)")
    ax2.set_ylabel("u_x (um)")
    ax2.set_title(f"Station x={x_st:.3f} m, 2x2 bar, {STEPS} steps")
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out / "dispersion_and_arrival.png", dpi=140)
    print("saved", out / "dispersion_and_arrival.png")
    print(f"t_arr={t_arr:.9f}  t_pred={t_pred:.9f}  ratio={t_pred/t_arr:.6f}")


if __name__ == "__main__":
    main()
