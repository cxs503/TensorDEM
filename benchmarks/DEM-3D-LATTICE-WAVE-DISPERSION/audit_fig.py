#!/usr/bin/env python3
"""Audit figures for DEM-3D-LATTICE-WAVE-DISPERSION (m32066, R2 independent audit).

Panel A: [100] bulk dispersion -- assembled 26-bond dynamical matrix vs the
         closed-form branches (omega_L^2 = 26/3 (k/m)(1-cos ka), etc.).
Panel B: solver station-1 displacement trace vs linear-superposition
         prediction (FFT of the initial packet x exact 2x2 bar dispersion),
         crest markers at the measured and predicted arrival times.
Panel C: crest-arrival dt convergence (base, dt/2, dt/4 if present) vs the
         linear-superposition prediction.

All numbers are computed here (no reuse of previous-round artifacts).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

_SRC = str(Path(__file__).resolve().parent.parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensordem.lattice_waves import (  # noqa: E402
    PulseSpec,
    bulk_dispersion,
    dispersion_along_100,
    peak_time,
    predict_packet_arrival,
    pulse_experiment,
)

R = 0.01
A = 0.02
DENSITY = 917.0
K = 1000.0
MASS = DENSITY * (4.0 / 3.0) * math.pi * R ** 3
RHO = MASS / A ** 3
C11 = 13.0 / 3.0 * K / A
C44 = 7.0 / 3.0 * K / A
C12 = C44
E100 = C11 - 2.0 * C12 ** 2 / (C11 + C12)
C_L = math.sqrt(C11 / RHO)
C_T = math.sqrt(C44 / RHO)
C_BAR = math.sqrt(E100 / RHO)


def main() -> None:
    here = Path(__file__).resolve().parent
    out = here.parent.parent / "artifacts" / "DEM-3D-LATTICE-WAVE-DISPERSION"
    out.mkdir(parents=True, exist_ok=True)

    # ---- Panel A: bulk dispersion along [100] ---------------------------- #
    n_k = 61
    ks = np.linspace(1e-4 / A, math.pi / A, n_k)
    om_l_asm, om_t_asm, om_l_cf, om_t_cf = [], [], [], []
    for k in ks:
        d = bulk_dispersion([float(k), 0.0, 0.0], bond_stiffness=K,
                            mass=MASS, spacing=A)
        om_l_asm.append(d["omega_rad_s"][2])
        om_t_asm.append(d["omega_rad_s"][0])
        cf = dispersion_along_100(float(k), bond_stiffness=K, mass=MASS, spacing=A)
        om_l_cf.append(cf["omega_L_rad_s"])
        om_t_cf.append(cf["omega_T_rad_s"])

    # ---- Panel B: solver trace vs superposition prediction --------------- #
    spec = PulseSpec(nx=201, ny=2, nz=2, packet_cell=100,
                    packet_width_cells=15.0, station_cells=(120, 140),
                    amplitude_m=1e-6)
    res = pulse_experiment(spec, bond_stiffness=K, radius=R, density=DENSITY,
                           contact_stiffness=1000.0, contact_damping=0.0,
                           steps=800)
    times = np.asarray(res["times_s"])
    v = np.asarray(res["velocity_x_m_per_s"][0])
    u = np.zeros_like(times)
    for i in range(1, len(times)):
        u[i] = u[i - 1] + 0.5 * (v[i] + v[i - 1]) * (times[i] - times[i - 1])
    t_arr = peak_time(times.tolist(), u.tolist())

    station_offset = (120 - 100) * A
    pred = predict_packet_arrival(
        res["initial_profile"], station_offset_m=station_offset,
        bond_stiffness=K, mass=MASS, ny=2, nz=2)
    t_pred = pred["predicted_arrival_s"]

    # ---- Panel C: dt convergence ------------------------------------------ #
    sens_path = here / "audit_dt_sensitivity.json"
    sens = json.loads(sens_path.read_text()) if sens_path.exists() else {}
    dt_pts = []
    for key, label in (("base", "base"), ("dt_over_2", "dt/2"), ("dt_over_4", "dt/4")):
        if key in sens and sens[key]:
            dt_pts.append((sens[key]["dt_s"], sens[key]["crest_arrival_s"], label))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    ax = axes[0]
    ax.plot(ks, om_l_asm, "o-", ms=3, lw=1.2, label="assembled 26-bond D(q)")
    ax.plot(ks, om_l_cf, "--", lw=1.2, label="closed form (26/3)(k/m)(1-cos ka)")
    ax.plot(ks, om_t_asm, "s-", ms=3, lw=1.2, label="assembled (transverse)")
    ax.plot(ks, om_t_cf, "--", lw=1.2, label="closed form (14/3)(k/m)(1-cos ka)")
    ax.set_xlabel("k (rad/m)")
    ax.set_ylabel("omega (rad/s)")
    ax.set_title(f"[100] bulk dispersion\nc_L={C_L:.4f}, c_T={C_T:.4f} m/s")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(times * 1e3, u * 1e6, lw=1.2, label="solver (station 1, x=0.4 m)")
    ax.axvline(t_arr * 1e3, color="tab:blue", ls=":", lw=1.5,
               label=f"measured crest t={t_arr * 1e3:.3f} ms")
    ax.axvline(t_pred * 1e3, color="tab:red", ls=":", lw=1.5,
               label=f"predicted crest t={t_pred * 1e3:.3f} ms")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("displacement (um)")
    ax.set_title("Pulse arrival: solver vs linear superposition")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[2]
    if dt_pts:
        dts = [p[0] for p in dt_pts]
        arrs = [p[1] for p in dt_pts]
        ax.semilogx(dts, arrs, "o-", lw=1.2, label="solver crest arrival")
        for dt, arr, label in dt_pts:
            ax.annotate(label, (dt, arr), textcoords="offset points",
                        xytext=(6, 4), fontsize=8)
    ax.axhline(t_pred, color="tab:red", ls="--", lw=1.2,
               label=f"superposition prediction {t_pred * 1e3:.3f} ms")
    ax.set_xlabel("dt (s)")
    ax.set_ylabel("crest arrival (s)")
    ax.set_title("G4 dt convergence")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig_path = out / "audit_dispersion_and_arrival.png"
    fig.savefig(fig_path, dpi=100)
    print(json.dumps({
        "figure": str(fig_path),
        "t_arr_s": t_arr,
        "t_pred_s": t_pred,
        "rel_error": abs(t_pred / t_arr - 1.0),
        "dt_points": dt_pts,
    }, indent=2))


if __name__ == "__main__":
    main()
