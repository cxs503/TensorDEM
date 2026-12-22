"""Acceptance tests for the Terzaghi consolidation anchor + saturated DEM bed.

Campaign P147-W2-N10, mission m34224.  Gates (all must pass):

G1  U(t) vs Terzaghi analytic at 5 points in T_v in [0.05, 2], dev <= 5 %.
G2  Backed-out C_v vs input (k_d, E_oed) consistency <= 10 %.
G3  s_f (numerical final settlement) vs 1-D analytic <= 5 %.
G4  Particle-count / domain-size scan (>= 3 levels), U drift <= 5 %.
G5  r_u(T_v) export JSON read by the downstream gate (end-to-end).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tensordem.consolidation import (
    SaturatedBed,
    LiquefactionGate,
    backout_Cv,
    export_ru_table,
    load_ru_table,
    U_terzaghi,
    Tv,
    s_final,
)

# ---------------------------------------------------------------- reference
H = 2.0            # m
A = 1.0            # m^2
E_oed = 2.0e6      # Pa
k_d = 1.0e-5       # m/s
gamma_w = 9810.0   # N/m^3
d_sigma = 1.0e4    # Pa
N_REF = 40
CV_REF = k_d * E_oed / gamma_w          # ~2.039e-3 m^2/s
H_DR = H / 2.0                          # double drainage
SF_REF = d_sigma * H / E_oed            # 0.01 m
T_END = 2.0 * H_DR ** 2 / CV_REF        # T_v = 2 at t_end


def _run_bed(N: int = N_REF, H_: float = H, t_end: float = T_END, n_out: int = 400):
    bed = SaturatedBed(
        H=H_, N=N, A=A, E_oed=E_oed, k_d=k_d, gamma_w=gamma_w,
        d_sigma=d_sigma, double_drainage=True, t_end=t_end, n_out=n_out,
    )
    return bed.run()


# ---------------------------------------------------------------------- G1
def test_g1_U_vs_terzaghi_five_points():
    """G1: U_num vs U_analytic at 5 T_v points in [0.05, 2], dev <= 5 %."""
    res = _run_bed()
    Tv_targets = np.array([0.05, 0.5, 1.0, 1.5, 2.0])
    t_targets = Tv_targets * H_DR ** 2 / CV_REF
    # interpolate U_num at t_targets
    U_num = np.interp(t_targets, res.t, res.U)
    U_ana = U_terzaghi(Tv_targets)
    dev = np.abs(U_num - U_ana) / np.maximum(U_ana, 1e-12)
    assert dev.max() <= 0.05, f"G1 FAIL: max dev {dev.max():.3%} > 5%; dev={dev}"


# ---------------------------------------------------------------------- G2
def test_g2_Cv_backout_consistency():
    """G2: back out C_v from the numerical curve; consistency <= 10 %."""
    res = _run_bed()
    fit = backout_Cv(res.t, res.U, H_dr=H_DR, Cv0=CV_REF)
    rel = abs(fit.Cv - CV_REF) / CV_REF
    assert rel <= 0.10, f"G2 FAIL: C_v rel dev {rel:.3%} > 10%"
    # CI must contain the true value
    lo, hi = fit.Cv_ci
    assert lo <= CV_REF <= hi, f"G2 FAIL: true C_v outside CI [{lo}, {hi}]"


# ---------------------------------------------------------------------- G3
def test_g3_final_settlement():
    """G3: numerical final settlement vs analytic s_f, dev <= 5 %."""
    res = _run_bed()
    s_num = float(res.settlement[-1])
    dev = abs(s_num - SF_REF) / SF_REF
    assert dev <= 0.05, f"G3 FAIL: s_f dev {dev:.3%} > 5%"


# ---------------------------------------------------------------------- G4
def test_g4_particle_count_scan():
    """G4: N in {20, 40, 80} -> U drift <= 5 % at T_v = 1."""
    Tv_probe = 1.0
    t_probe = Tv_probe * H_DR ** 2 / CV_REF
    U_vals = []
    for N in (20, 40, 80):
        res = _run_bed(N=N, n_out=200)
        U_vals.append(float(np.interp(t_probe, res.t, res.U)))
    U_ref = U_terzaghi(Tv_probe)
    drift = max(abs(u - U_ref) / U_ref for u in U_vals)
    assert drift <= 0.05, f"G4 FAIL: U drift {drift:.3%} > 5%; U={U_vals}"


# ---------------------------------------------------------------------- G5
def test_g5_ru_table_end_to_end(tmp_path: Path):
    """G5: export r_u(T_v) table, downstream gate reads it and issues verdict."""
    table_path = tmp_path / "ru_table.json"
    payload = export_ru_table(table_path, n_points=61)
    # schema + monotonicity
    loaded = load_ru_table(table_path)
    assert loaded["schema"] == "tensordem.consolidation.ru_table/v1"
    assert len(loaded["Tv"]) == 61
    # gate reads the table and applies the criterion
    gate = LiquefactionGate(table_path, ru_crit=1.0)
    # T_v = 0.005 -> r_u ~ 0.92 >= 0.9 -> "near"
    v1 = gate.assess(Tv=0.005)
    assert v1.state == "near", f"G5 FAIL: v1={v1}"
    # T_v = 2.0 -> r_u ~ 3e-4 -> "stable"
    v2 = gate.assess(Tv=2.0)
    assert v2.state == "stable", f"G5 FAIL: v2={v2}"
    # fail-closed: outside the declared regime -> PermissionError
    with pytest.raises(PermissionError):
        gate.assess(Tv=0.5, regime="freeze_bonded_brash_ice")
    # ru_at must be consistent with the analytic anchor (log-linear interp)
    ru_mid = gate.ru_at(0.5)
    ru_ana = 1.0 - U_terzaghi(0.5)
    assert abs(ru_mid - ru_ana) / max(ru_ana, 1e-12) <= 0.05


# ------------------------------------------------------------- extra sanity
def test_terzaghi_anchor_small_tv():
    """sqrt(4Tv/pi) approximation vs series at the switch (T_v=0.22)."""
    U_sqrt = math.sqrt(4.0 * 0.22 / math.pi)
    U_ser = U_terzaghi(0.22, n_terms=200)
    assert abs(U_sqrt - U_ser) / U_ser <= 0.02


def test_terzaghi_limits():
    assert abs(U_terzaghi(0.0)) < 1e-12
    assert U_terzaghi(10.0) > 0.9999
    # U(0.2) ~ 0.5 (classic: T_v=0.2 -> U~50 %)
    assert abs(U_terzaghi(0.2) - 0.5) < 0.05
