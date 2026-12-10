#!/usr/bin/env python3
"""Independent re-verification for DEM-1D-WAVE-CHAIN-SPEED (audit R2, m30730).

This script does NOT import the benchmark's run.py or its measurement helpers
(crest_arrival_time / far_end_velocity / run_chain_1d).  It re-derives every
number from first principles:

1. Reference value  c = d sqrt(k_n/m)  -- recomputed with an independent
   arithmetic path (mass from sphere volume, spacing from radius).
2. Solver measurement -- a *fresh* symplectic-Euler integrator for the 1-D
   linear-spring chain (same bond law F = k_n * extension, same v += a dt;
   x += v dt), written here, measuring the far-end velocity crest by
   parabolic interpolation on the raw trace.
3. Dispersion-relation check -- the finite-chain normal-mode prediction
   v_{N-1}(t) = sum_m A_m phi_m(N-1) cos(omega_m t) with
   omega(q_m) = 2 sqrt(k_n/m) |sin(q_m d/2)|, q_m = m pi/(N d), built here
   from scratch (no reuse of chain_waves.far_end_velocity).

All numbers are written to a JSON file (zero hand-copy).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

# --------------------------------------------------------------------------- #
# 1. Reference value from first principles
# --------------------------------------------------------------------------- #
R = 0.001          # radius [m]
RHO = 2500.0       # density [kg/m^3]
K_N = 100000.0     # contact stiffness [N/m]
D = 2.0 * R        # centre spacing [m]

# Sphere volume -> mass (independent arithmetic path).
VOL = (4.0 / 3.0) * math.pi * R ** 3
MASS = RHO * VOL
C_REF = D * math.sqrt(K_N / MASS)          # long-wavelength sound speed [m/s]

# --------------------------------------------------------------------------- #
# 2. Fresh symplectic-Euler integrator for the 1-D chain
# --------------------------------------------------------------------------- #
def integrate_chain(n: int, v0: np.ndarray, dt: float, t_end: float):
    """Integrate the 1-D linear-spring chain; return (t, v_far).

    Bond i connects particles i and i+1; extension_i = (x_{i+1} - x_i) - d.
    Force on particle i:  +k_n*ext_i  (from bond i-1)  - k_n*ext_i  (bond i).
    Symplectic Euler:  v += (F/m) dt ;  x += v dt.
    """
    x = np.arange(n, dtype=np.float64) * D
    v = np.asarray(v0, dtype=np.float64).copy()
    steps = int(round(t_end / dt))
    t = 0.0
    ts = [0.0]
    vs = [float(v[-1])]
    for _ in range(steps):
        ext = np.diff(x) - D
        f = np.zeros(n, dtype=np.float64)
        f[:-1] += K_N * ext
        f[1:] -= K_N * ext
        v += (f / MASS) * dt
        x += v * dt
        t += dt
        ts.append(t)
        vs.append(float(v[-1]))
    return np.asarray(ts, dtype=np.float64), np.asarray(vs, dtype=np.float64)


def crest_time(t: np.ndarray, sig: np.ndarray) -> float:
    """Global maximum of |sig| with parabolic interpolation (independent impl)."""
    a = np.abs(sig)
    i = int(np.argmax(a))
    if 0 < i < len(a) - 1:
        y0, y1, y2 = a[i - 1], a[i], a[i + 1]
        denom = y0 - 2.0 * y1 + y2
        off = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
        return float(t[i] + off * (t[1] - t[0]))
    return float(t[i])


# --------------------------------------------------------------------------- #
# 3. Finite-chain normal-mode prediction (built from scratch)
# --------------------------------------------------------------------------- #
def normal_mode_prediction(n: int, v0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """v_{N-1}(t) = sum_{m=1}^{N-1} A_m phi_m(N-1) cos(omega_m t).

    q_m = m pi/(N d);  omega_m = 2 sqrt(k_n/m) |sin(q_m d/2)|;
    phi_m(n) = cos(q_m (n + 1/2) d);  A_m = (2/N) sum_n v0(n) phi_m(n).
    """
    m = np.arange(1, n, dtype=np.float64)
    q = m * math.pi / (n * D)
    omega = 2.0 * math.sqrt(K_N / MASS) * np.abs(np.sin(q * D / 2.0))
    idx = np.arange(n, dtype=np.float64)
    phi = np.cos(np.outer(q, (idx + 0.5) * D))          # (n-1, n)
    A = (2.0 / n) * (phi @ np.asarray(v0, dtype=np.float64))  # (n-1,)
    phi_far = phi[:, n - 1]                              # (n-1,)
    return (A * phi_far) @ np.cos(np.outer(omega, np.asarray(t, dtype=np.float64)))


# --------------------------------------------------------------------------- #
# 4. Run the sizes and assemble the audit table
# --------------------------------------------------------------------------- #
def gaussian_v0(n: int, width: float = 3.0, amp: float = 1.0) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    return amp * np.exp(-((i - 0.0) / width) ** 2)


# Stable explicit step (mirror of the recommended_dt_1d bound).
DT = 0.15 * math.sqrt(MASS / ((2 * 2 + 1) * K_N))

sizes = {}
for n in [16, 32, 64, 128]:
    travel = (n - 1) * D / C_REF
    t_end = 1.6 * travel
    v0 = gaussian_v0(n)
    t_sim, v_far = integrate_chain(n, v0, DT, t_end)
    t_arr = crest_time(t_sim, v_far)
    c_meas = (n - 1) * D / t_arr

    # Normal-mode prediction on a fine grid.
    t_pred_grid = np.linspace(0.0, t_end, 20000, dtype=np.float64)
    v_pred = normal_mode_prediction(n, v0, t_pred_grid)
    t_pred = crest_time(t_pred_grid, v_pred)
    ratio = t_pred / t_arr

    sizes[str(n)] = {
        "n": n,
        "crest_arrival_s": t_arr,
        "measured_speed_m_per_s": c_meas,
        "rel_error_speed": abs(c_meas - C_REF) / abs(C_REF),
        "predicted_arrival_s": t_pred,
        "arrival_ratio_pred_over_meas": ratio,
        "rel_error_arrival_ratio": abs(ratio - 1.0) / 1.0,
    }

# Headline = largest N.
h = sizes["128"]
verdict = "PASS" if (h["rel_error_speed"] <= 0.05 and h["rel_error_arrival_ratio"] <= 0.05) else "FAIL"

audit = {
    "mission_id": 30730,
    "independent_rerun": {
        "c_ref_m_per_s": C_REF,
        "mass_kg": MASS,
        "spacing_m": D,
        "dt_s": DT,
        "c_meas_N128_m_per_s": h["measured_speed_m_per_s"],
        "rel_error_speed": h["rel_error_speed"],
        "arrival_ratio": h["arrival_ratio_pred_over_meas"],
        "rel_error_arrival_ratio": h["rel_error_arrival_ratio"],
        "verdict": verdict,
    },
    "sizes": sizes,
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                   "artifacts", "DEM-1D-WAVE-CHAIN-SPEED", "independent_check.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as fh:
    json.dump(audit, fh, indent=2)

print(json.dumps({
    "c_ref": C_REF,
    "c_meas_N128": h["measured_speed_m_per_s"],
    "rel_error_speed": h["rel_error_speed"],
    "arrival_ratio": h["arrival_ratio_pred_over_meas"],
    "rel_error_arrival_ratio": h["rel_error_arrival_ratio"],
    "verdict": verdict,
    "out": out,
}, indent=2))
