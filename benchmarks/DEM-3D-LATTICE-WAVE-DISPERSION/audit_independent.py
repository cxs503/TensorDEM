#!/usr/bin/env python3
"""Independent re-derivation for DEM-3D-LATTICE-WAVE-DISPERSION (m32066, R2 audit).

Pure Python + numpy only.  No repo code, no torch.  Re-derives, from the case
parameters alone:

  A. Closed-form cubic constants by direct Voigt summation over the 13
     half-space bond classes (Cauchy-Born, Born & Huang 1954):
         C_ijkl = (1/V) sum_b k l_b^2 n_i n_j n_k n_l,  V = a^3
     which reduces to C_ijkl = (k/a) sum_b d_i d_j d_k d_l / |d|^2.
  B. Long-wavelength speeds c_L = sqrt(C11/rho), c_T = sqrt(C44/rho),
     c_bar = sqrt(E_100/rho) with rho = m/a^3, m = density (4/3) pi R^3,
     E_100 = C11 - 2 C12^2/(C11+C12), C12 = C44 (Cauchy relation).
  C. G1/G2: group velocities of the *assembled* 26-bond bulk dynamical matrix
     D(q) = (1/m) sum_b k (1-cos q.r_b) n n^T at ka = 1e-4, central
     difference with dk = 1e-6/a (same finite-difference setup as run.py,
     independent matrix assembly).
  D. G4 prediction: 2x2 cross-section bar Bloch matrix (12 dof, periodic in
     x, free laterally), longitudinal branch, linear superposition of the
     Gaussian displacement packet, crest arrival at the 0.4 m station offset.
     The 804-point profile array is reconstructed with the solver's particle
     ordering (x fastest, then y, then z) so the rfft amplitude extraction is
     reproduced exactly.

Output: audit_independent_results.json next to this file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# case parameters (from case.json)
# --------------------------------------------------------------------------- #
R = 0.01                 # radius_m
A = 0.02                 # spacing_m (= 2R)
RHO_MAT = 917.0          # density_kg_per_m3
K = 1000.0               # bond_stiffness_N_per_m
AMPLITUDE = 1e-6         # packet amplitude_m
NX, NY, NZ = 201, 2, 2   # pulse grid
PACKET_CELL = 100
PACKET_WIDTH_CELLS = 15.0
STATION_OFFSET_M = (120 - 100) * A   # packet -> first station

MASS = RHO_MAT * (4.0 / 3.0) * math.pi * R ** 3
RHO = MASS / A ** 3

# 13 half-space bond classes of the DEM3D box lattice (lattice offsets)
OFFS = (
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
    (1, 1, 1), (-1, 1, 1), (1, -1, 1), (-1, -1, 1),
)
FULL = OFFS + tuple((-o[0], -o[1], -o[2]) for o in OFFS)


def one_minus_cos(t: float) -> float:
    return 2.0 * math.sin(0.5 * t) ** 2


# --------------------------------------------------------------------------- #
# A. direct Voigt summation -> cubic constants
# --------------------------------------------------------------------------- #
def voigt_constants() -> dict:
    C = np.zeros((3, 3, 3, 3))
    for d in OFFS:
        dv = np.asarray(d, dtype=float)
        w = (K / A) / float(dv @ dv)
        C += w * np.einsum("i,j,k,l->ijkl", dv, dv, dv, dv)
    c11 = float(C[0, 0, 0, 0])
    c12 = float(C[0, 0, 1, 1])
    c44 = float(C[0, 1, 0, 1])
    # cubic-pattern sanity: all C11 equal, all C12 equal, all C44 equal
    c11s = [float(C[i, i, i, i]) for i in range(3)]
    c12s = [float(C[i, i, j, j]) for i in range(3) for j in range(3) if i != j]
    c44s = [float(C[i, j, i, j]) for i in range(3) for j in range(3) if i < j]
    return {
        "C11_Pa": c11, "C12_Pa": c12, "C44_Pa": c44,
        "C11_over_k_over_a": c11 / (K / A),
        "C12_over_k_over_a": c12 / (K / A),
        "C44_over_k_over_a": c44 / (K / A),
        "cubic_pattern_residual": max(
            max(abs(v - c11) for v in c11s),
            max(abs(v - c12) for v in c12s),
            max(abs(v - c44) for v in c44s),
        ) / c11,
        "cauchy_residual": abs(c12 - c44) / c44,
    }


# --------------------------------------------------------------------------- #
# B. long-wavelength speeds
# --------------------------------------------------------------------------- #
def speeds(c11: float, c12: float, c44: float) -> dict:
    e100 = c11 - 2.0 * c12 * c12 / (c11 + c12)
    return {
        "rho_lattice_kg_per_m3": RHO,
        "E100_Pa": e100,
        "c_longitudinal_bulk_m_per_s": math.sqrt(c11 / RHO),
        "c_transverse_m_per_s": math.sqrt(c44 / RHO),
        "c_bar_slender_m_per_s": math.sqrt(e100 / RHO),
    }


# --------------------------------------------------------------------------- #
# C. assembled bulk dynamical matrix, group velocities at ka = 1e-4
# --------------------------------------------------------------------------- #
def bulk_dyn(q: np.ndarray) -> np.ndarray:
    M = np.zeros((3, 3))
    for d in FULL:
        r = np.asarray(d, dtype=float) * A
        n = r / np.linalg.norm(r)
        M += K * one_minus_cos(float(q @ r)) * np.outer(n, n)
    return M / MASS


def bulk_group_velocities() -> dict:
    k0 = 1e-4 / A
    dk = 1e-6 / A
    om = lambda kk: np.sqrt(np.clip(np.linalg.eigvalsh(bulk_dyn(np.array([kk, 0.0, 0.0]))), 0.0, None))
    w0, wp, wm = om(k0), om(k0 + dk), om(k0 - dk)
    return {
        "ka": 1e-4,
        "omega_L_rad_s": float(w0[2]),
        "omega_T_rad_s": float(w0[0]),
        "vg_longitudinal_m_per_s": float((wp[2] - wm[2]) / (2.0 * dk)),
        "vg_transverse_m_per_s": float((wp[0] - wm[0]) / (2.0 * dk)),
    }


# --------------------------------------------------------------------------- #
# D. 2x2 bar Bloch matrix + linear-superposition arrival prediction
# --------------------------------------------------------------------------- #
def bar_matrix(kx: float) -> np.ndarray:
    cells = [(y, z) for z in range(NZ) for y in range(NY)]
    idx = {c: i for i, c in enumerate(cells)}
    M = np.zeros((3 * len(cells), 3 * len(cells)), dtype=complex)
    for d in FULL:
        dx, dy, dz = d
        r = np.asarray(d, dtype=float) * A
        n = r / np.linalg.norm(r)
        block = K * np.outer(n, n)
        phase = complex(math.cos(kx * dx * A), math.sin(kx * dx * A))
        for (y, z) in cells:
            y2, z2 = y + dy, z + dz
            if not (0 <= y2 < NY and 0 <= z2 < NZ):
                continue
            i = 3 * idx[(y, z)]
            j = 3 * idx[(y2, z2)]
            M[i:i + 3, i:i + 3] -= block
            M[i:i + 3, j:j + 3] += block * phase
    return -0.5 * (M + M.conj().T)


def bar_branch(kx: float) -> tuple[float, int]:
    """(omega, branch_index) of the x-polarised acoustic branch at kx."""
    M = bar_matrix(kx) / MASS
    vals, vecs = np.linalg.eigh(M)
    vals = np.clip(vals, 0.0, None)
    best, best_score = 0, -1.0
    for i, w in enumerate(vals):
        if w > 1e-3:
            continue
        xw = float(np.sum(np.abs(vecs[0::3, i]) ** 2))
        if xw > best_score:
            best, best_score = i, xw
    return float(math.sqrt(vals[best])), best


def bar_omega(kx: float, branch: int) -> float:
    if abs(kx) < 1e-4 * (math.pi / A):
        kx = 1e-4 * (math.pi / A)
    M = bar_matrix(kx) / MASS
    vals = np.clip(np.linalg.eigvalsh(M), 0.0, None)
    return float(math.sqrt(vals[branch]))


def predict_arrival() -> dict:
    # Reconstruct the 804-point profile with the solver's ordering
    # (x fastest, then y, then z): 4 blocks of the 201-point Gaussian.
    xs = np.arange(NX, dtype=float) * A
    x0 = PACKET_CELL * A
    width = PACKET_WIDTH_CELLS * A
    p = AMPLITUDE * np.exp(-((xs - x0) / width) ** 2)
    v = np.tile(p, NY * NZ)          # x fastest
    n = v.size
    spec = np.abs(np.fft.rfft(v))
    zone_edge = math.pi / A
    kmax = 0.45 * zone_edge
    n_k = 160
    ks = np.linspace(0.0, kmax, n_k)
    branch = bar_branch(1e-6 / A)[1]
    omegas = np.array([bar_omega(k, branch) for k in ks])
    amps = np.array([
        float(spec[int(round(k * n * A / (2.0 * math.pi)))])
        if k * n * A / (2.0 * math.pi) < spec.size - 1 else 0.0
        for k in ks
    ])
    times = np.arange(0.0, 2.5, 1e-4)
    u = np.zeros_like(times)
    for kk, ww, aa in zip(ks, omegas, amps):
        if aa == 0.0:
            continue
        u += aa * np.cos(kk * STATION_OFFSET_M - ww * times) / n
    ipk = int(np.argmax(np.abs(u)))
    y0, y1, y2 = np.abs(u[ipk - 1]), np.abs(u[ipk]), np.abs(u[ipk + 1])
    denom = y0 - 2.0 * y1 + y2
    offset = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
    arrival = float(times[ipk] + offset * 1e-4)
    # long-wave group velocity of the same branch (central difference)
    dk = 1e-4 * zone_edge
    k0 = 2.0 * dk
    vg = (bar_omega(k0 + dk, branch) - bar_omega(k0 - dk, branch)) / (2.0 * dk)
    return {
        "branch_index": branch,
        "predicted_arrival_s": arrival,
        "predicted_speed_m_per_s": STATION_OFFSET_M / arrival,
        "group_velocity_long_wave_m_per_s": float(vg),
        "station_offset_m": STATION_OFFSET_M,
    }


def main() -> int:
    out: dict = {
        "params": {"R_m": R, "a_m": A, "density_kg_per_m3": RHO_MAT,
                   "bond_stiffness_N_per_m": K, "mass_kg": MASS,
                   "rho_lattice_kg_per_m3": RHO},
    }
    const = voigt_constants()
    out["voigt_sum"] = const
    sp = speeds(const["C11_Pa"], const["C12_Pa"], const["C44_Pa"])
    out["speeds"] = sp

    # spec reference values (case.json)
    spec_ref = {
        "c_longitudinal_bulk": 21.242815246719218,
        "c_transverse": 15.587964778694651,
        "c_bar_slender": 16.768063318313445,
        "C11": 216666.66666666666,
        "C44": 116666.66666666667,
    }
    mine = {
        "c_longitudinal_bulk": sp["c_longitudinal_bulk_m_per_s"],
        "c_transverse": sp["c_transverse_m_per_s"],
        "c_bar_slender": sp["c_bar_slender_m_per_s"],
        "C11": const["C11_Pa"],
        "C44": const["C44_Pa"],
    }
    out["ref_check"] = {
        q: {"spec": spec_ref[q], "independent": mine[q],
           "rel_diff": abs(mine[q] - spec_ref[q]) / abs(spec_ref[q])}
        for q in spec_ref
    }

    gv = bulk_group_velocities()
    out["bulk_group_velocities"] = gv
    got = {
        "G1_c_longitudinal_bulk": 21.242815220164776,
        "G2_c_transverse": 15.587964759209012,
    }
    out["got_check"] = {
        "G1": {"run_got": got["G1_c_longitudinal_bulk"],
               "independent": gv["vg_longitudinal_m_per_s"],
               "rel_diff": abs(gv["vg_longitudinal_m_per_s"] - got["G1_c_longitudinal_bulk"])
               / got["G1_c_longitudinal_bulk"]},
        "G2": {"run_got": got["G2_c_transverse"],
               "independent": gv["vg_transverse_m_per_s"],
               "rel_diff": abs(gv["vg_transverse_m_per_s"] - got["G2_c_transverse"])
               / got["G2_c_transverse"]},
    }

    pred = predict_arrival()
    out["g4_prediction"] = pred
    out["got_check"]["G4"] = {
        "run_ref": 0.030185317496522146,
        "independent": pred["predicted_arrival_s"],
        "rel_diff": abs(pred["predicted_arrival_s"] - 0.030185317496522146)
        / 0.030185317496522146,
    }

    here = Path(__file__).resolve().parent
    with open(here / "audit_independent_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
