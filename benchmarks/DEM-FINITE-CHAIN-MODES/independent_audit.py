#!/usr/bin/env python3
"""Independent re-verification of DEM-FINITE-CHAIN-MODES (audit m32095, R2).

Deliberately does NOT import tensordem.chain_waves. Everything below is
re-implemented from the physics statement in case.json:

  * N identical spheres (radius R, density rho), spacing d = 2R,
    linear springs k_n, free-free ends.
  * Exact normal modes: q_m = m*pi/(N d), omega_m = 2 sqrt(k_n/m) |sin(q_m d/2)|,
    phi_m(n) = cos(q_m (n+1/2) d), m = 1..N-1 (m=0 rigid translation).

Independent checks
------------------
1. ref values recomputed from first principles (own code).
2. ref mode spectrum cross-checked against the *numerical* generalized
   eigenvalue problem  K phi = omega^2 M phi  of the same mass-spring system
   (numpy.linalg.eigh) -- a fully independent source for the analytic formula.
3. chain re-integrated with an *independent* velocity-Verlet stepper
   (the benchmark solver uses symplectic Euler) -> crest arrival time.
4. exact modal expansion recomputed independently and compared against the
   Verlet trace (rel_L2) and against the benchmark's solver trace numbers.
5. omega_2 extracted from the Verlet trace by zero-padded FFT + parabolic
   peak refinement (the benchmark uses a sequential least-squares cosine fit).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = json.load(open(os.path.join(HERE, "case.json")))
P = CASE["params"]
R = float(P["radius_m"])
RHO = float(P["density_kg_per_m3"])
K_N = float(P["k_n_N_per_m"])
N = int(P["n_particles"])
REF = {r["quantity"]: float(r["value"]) for r in CASE["ref"]}
TOL = float(CASE["tolerance"]["rel_tol"])

D = 2.0 * R
M = RHO * (4.0 / 3.0) * math.pi * R ** 3          # particle mass
C = D * math.sqrt(K_N / M)                        # q->0 group velocity


# --------------------------------------------------------------------------- #
# 1. first-principles reference values
# --------------------------------------------------------------------------- #
def omega_exact(m: int) -> float:
    return 2.0 * math.sqrt(K_N / M) * abs(math.sin(m * math.pi / (2.0 * N)))


ref_mine = {
    "c_long_wavelength": C,
    "omega_fundamental": omega_exact(1),
    "crest_arrival_half_period": math.pi / omega_exact(1),
    "omega_mode_2": omega_exact(2),
}

# --------------------------------------------------------------------------- #
# 2. numerical eigenvalue cross-check of the analytic mode spectrum
# --------------------------------------------------------------------------- #
def eigen_spectrum() -> np.ndarray:
    """omega_m from K phi = w^2 M phi, K tridiagonal (free-free ends)."""
    k = np.full(N, 2.0 * K_N)
    k[0] = k[-1] = K_N                      # free ends: one bond each
    off = -K_N * np.ones(N - 1)
    Kmat = np.diag(k) + np.diag(off, 1) + np.diag(off, -1)
    w2 = np.linalg.eigvalsh(Kmat / M)             # M = m I
    return np.sqrt(np.maximum(w2, 0.0))


w_eig = eigen_spectrum()                          # m = 0..N-1
w_ana = np.array([omega_exact(m) for m in range(N)])
eig_max_rel = float(np.max(np.abs(w_eig[1:] - w_ana[1:]) / w_ana[1:]))

# --------------------------------------------------------------------------- #
# 3. independent velocity-Verlet integration
# --------------------------------------------------------------------------- #
def v0_gaussian(width: float = 3.0, amp: float = 1.0) -> np.ndarray:
    i = np.arange(N, dtype=float)
    return amp * np.exp(-((i - 0.0) / width) ** 2)


def verlet_trace(v0: np.ndarray, dt: float, t_end: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(N, dtype=float) * D
    v = v0.copy()
    ext = np.diff(x) - D
    f = np.zeros(N)
    f[:-1] += K_N * ext
    f[1:] -= K_N * ext
    a = f / M
    ts, vs = [0.0], [float(v[-1])]
    steps = int(round(t_end / dt))
    for _ in range(steps):
        x = x + v * dt + 0.5 * a * dt * dt
        ext = np.diff(x) - D
        f_new = np.zeros(N)
        f_new[:-1] += K_N * ext
        f_new[1:] -= K_N * ext
        a_new = f_new / M
        v = v + 0.5 * (a + a_new) * dt
        a = a_new
        ts.append(ts[-1] + dt)
        vs.append(float(v[-1]))
    return np.asarray(ts), np.asarray(vs)


def crest_time(t: np.ndarray, v: np.ndarray) -> float:
    a = np.abs(v)
    i = int(np.argmax(a))
    if 0 < i < len(a) - 1:
        y0, y1, y2 = a[i - 1], a[i], a[i + 1]
        den = y0 - 2.0 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0.0 else 0.0
        return float(t[i] + off * (t[1] - t[0]))
    return float(t[i])


# same dt as the benchmark (0.15*sqrt(m/((2*2+1)k_n))) and same run length
DT = 0.15 * math.sqrt(M / (5.0 * K_N))
TRAVEL = (N - 1) * D / C
T_END = 8.0 * TRAVEL
V0 = v0_gaussian()
t_v, v_v = verlet_trace(V0, DT, T_END)
t_crest_v = crest_time(t_v, v_v)

# --------------------------------------------------------------------------- #
# 4. independent exact modal expansion vs Verlet trace
# --------------------------------------------------------------------------- #
def modal_trace(t: np.ndarray) -> np.ndarray:
    m = np.arange(1, N, dtype=float)
    q = m * math.pi / (N * D)
    om = 2.0 * math.sqrt(K_N / M) * np.abs(np.sin(q * D / 2.0))
    i = np.arange(N, dtype=float)
    phi = np.cos(np.outer(q, (i + 0.5) * D))
    A = (2.0 / N) * (phi @ V0)
    return float(np.mean(V0)) + (A * phi[:, N - 1]) @ np.cos(np.outer(om, t))


v_modal = modal_trace(t_v)
rel_l2_v = float(np.linalg.norm(v_v - v_modal) / np.linalg.norm(v_modal))
t_crest_modal = crest_time(t_v, v_modal)

# --------------------------------------------------------------------------- #
# 5. independent omega_2 via zero-padded FFT of the Verlet trace
# --------------------------------------------------------------------------- #
def fft_peaks(t: np.ndarray, v: np.ndarray, n_peaks: int = 4, n_pad: int = 1 << 17):
    v = v - v.mean()
    dt = float(t[1] - t[0])
    V = np.abs(np.fft.rfft(v, n=n_pad))
    f = np.fft.rfftfreq(n_pad, d=dt)
    out = []
    for i in range(1, len(V) - 1):
        if V[i] > V[i - 1] and V[i] >= V[i + 1] and V[i] > 0.05 * V.max():
            a, b, c = V[i - 1], V[i], V[i + 1]
            den = a - 2.0 * b + c
            off = 0.5 * (a - c) / den if den != 0.0 else 0.0
            out.append((2.0 * math.pi * (f[i] + off * (f[1] - f[0])), float(V[i])))
    out.sort(key=lambda z: -z[1])
    return out[:n_peaks]


peaks = fft_peaks(t_v, v_v)
omega2_fft = peaks[1][0] if len(peaks) > 1 else float("nan")

# --------------------------------------------------------------------------- #
# compare with the benchmark's rerun results.json
# --------------------------------------------------------------------------- #
res = json.load(open(os.path.join(HERE, "..", "..", "artifacts",
                                 "DEM-FINITE-CHAIN-MODES", "results.json")))
got_bench = res["got"]

audit = {
    "params": {"N": N, "R_m": R, "rho_kg_m3": RHO, "k_n_N_m": K_N,
               "mass_kg": M, "d_m": D, "dt_s": DT, "t_end_s": T_END,
               "steps": len(t_v) - 1},
    "ref_first_principles": ref_mine,
    "ref_case_json": REF,
    "ref_mine_vs_case_rel": {k: abs(ref_mine[k] - REF[k]) / abs(REF[k]) for k in REF},
    "eigen_check": {
        "max_rel_dev_analytic_vs_eigh_m1_to_N-1": eig_max_rel,
        "omega1_eigh": float(w_eig[1]), "omega2_eigh": float(w_eig[2]),
    },
    "verlet_independent": {
        "t_crest_s": t_crest_v,
        "omega1_pi_over_tcrest": math.pi / t_crest_v,
        "crest_speed_m_s": (N - 1) * D / t_crest_v,
        "rel_l2_vs_modal": rel_l2_v,
        "t_crest_modal_s": t_crest_modal,
        "omega2_fft_rad_s": omega2_fft,
        "fft_peaks_rad_s": [float(p[0]) for p in peaks],
    },
    "benchmark_rerun_got": got_bench,
    "cross": {
        "t_crest_verlet_vs_bench_rel": abs(t_crest_v - got_bench["crest_arrival_half_period"])
        / got_bench["crest_arrival_half_period"],
        "omega1_verlet_vs_bench_rel": abs(math.pi / t_crest_v - got_bench["omega_fundamental"])
        / got_bench["omega_fundamental"],
        "omega2_fft_vs_bench_rel": abs(omega2_fft - got_bench["omega_mode_2"])
        / got_bench["omega_mode_2"],
    },
}

# per-quantity verdict using the *benchmark's* got vs case ref (the audited claim)
audit["per_quantity"] = {}
for k in REF:
    re_ = abs(got_bench[k] - REF[k]) / abs(REF[k])
    audit["per_quantity"][k] = {
        "got": got_bench[k], "ref": REF[k], "rel_error": re_,
        "pass": re_ <= TOL,
        "verlet_crosscheck": {
            "c_long_wavelength": abs(C - got_bench["c_long_wavelength"]) / C,
            "omega_fundamental": abs(math.pi / t_crest_v - got_bench["omega_fundamental"])
            / got_bench["omega_fundamental"],
            "crest_arrival_half_period": abs(t_crest_v - got_bench["crest_arrival_half_period"])
            / got_bench["crest_arrival_half_period"],
            "omega_mode_2": abs(omega2_fft - got_bench["omega_mode_2"])
            / got_bench["omega_mode_2"],
        }[k],
    }
audit["verdict"] = "PASS" if all(v["pass"] for v in audit["per_quantity"].values()) else "FAIL"

out = os.path.join(HERE, "independent_audit.json")
with open(out, "w") as fh:
    json.dump(audit, fh, indent=2)
print(json.dumps(audit, indent=1))
print("wrote", out)
