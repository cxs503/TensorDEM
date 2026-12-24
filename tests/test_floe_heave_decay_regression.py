"""Regression test for benchmark DEM-ICE-FLOE-HEAVE-DECAY (mission m35025).

Root cause fixed here
---------------------
The 3-D ``RigidHeaveFloe`` (``TensorDEM/models/floe_buoyancy.py``) was
previously a *bonded-particle cluster*: the constituent particles were joined
by ``CohesiveBond`` springs, so the "rigid" floe could deform, and its discrete
force-balance (equilibrium) did not coincide with the analytic Archimedes
equilibrium.  The consequence was that the "free decay" was actually a flat
line (no real oscillation) and the period reported by the benchmark was noise
that happened to land inside the 10% gate.

The corrected model is a RIGID single-DOF heave oscillator: one centre-of-mass
height ``y_com``, buoyancy from the exact rigid-cylinder submerged volume
(exact waterplane stiffness ``k = rho_w g A_wp``), integrated with velocity
Verlet.  This test pins that corrected behaviour so the bonded-cluster
regression cannot silently return:

  1. the force-balance COM height equals the analytic Archimedes draft;
  2. the rigid-body mass equals the exact cylinder mass;
  3. the free decay genuinely oscillates (not a flat line) with a period
     within the 10% gate of the analytic waterplane-stiffness period;
  4. the peak-amplitude envelope decays monotonically (honest damping).

Run:  pytest tests/test_floe_heave_decay_regression.py -v
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

# The 3-D package lives at the repo root as ``TensorDEM`` (uppercase).  The
# tests/ conftest puts ``src/`` (the 2-D ``tensordem`` torch package) on the
# path; add the repo root too so this test exercises the 3-D model the
# benchmark uses, independent of any installed ``tensordem``.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from TensorDEM.core.engine import DEMEngine  # noqa: E402
from TensorDEM.models.floe_buoyancy import BuoyancyModel, RigidHeaveFloe  # noqa: E402

# ---------------- case parameters (from case.json) ---------------- #
R = 0.5            # m, floe radius
H = 0.1            # m, floe thickness
RHO_I = 900.0      # kg/m^3 (density ratio 0.9)
RHO_W = 1000.0     # kg/m^3
G = 9.81           # m/s^2
WL = 0.0           # m, water level
X0 = 0.02          # m, initial displacement (20% of h)
ZETA = 0.02        # damping ratio (small; reported honestly)
DT = 1e-4          # s
N_CYCLES = 5
REL_TOL = 0.1      # period gate (|T_meas - T_analytic| / T_analytic <= 0.1)


def _analytic_period() -> float:
    """Linear waterplane-stiffness period (no added mass)."""
    return 2.0 * math.pi * math.sqrt(RHO_I * H / (RHO_W * G))


def _analytic_equilibrium() -> float:
    """COM height at rest: submerged depth = (rho_i/rho_w) h."""
    return WL + H * (0.5 - RHO_I / RHO_W)


def _make_floe():
    engine = DEMEngine(dt=DT, damping=0.0, gravity=-G)
    engine.buoyancy_model = BuoyancyModel(engine, water_density=RHO_W, water_level=WL)
    floe = RigidHeaveFloe(engine, R=R, h=H, density=RHO_I,
                          water_density=RHO_W, water_level=WL,
                          particle_radius=0.02)
    return engine, floe


def _find_equilibrium(floe, lo: float = -0.10, hi: float = 0.02, n: int = 400) -> float:
    """Bisection on the (monotone-decreasing) net force for net_force = 0."""
    ys = np.linspace(lo, hi, n)
    fs = np.array([floe.net_force(y) for y in ys])
    for i in range(1, n):
        if fs[i - 1] * fs[i] <= 0:
            a, b, fa = ys[i - 1], ys[i], fs[i - 1]
            for _ in range(60):
                m = 0.5 * (a + b)
                fm = floe.net_force(m)
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            return 0.5 * (a + b)
    raise RuntimeError("equilibrium not bracketed")


def _run_free_decay(floe, y_eq: float, x0: float = X0, zeta: float = ZETA,
                    dt: float = DT, n_cycles: int = N_CYCLES):
    """Integrate m y'' = F_net(y) - c y' (velocity Verlet); return (T, peaks, eta)."""
    m = floe.total_mass
    eps = 1e-4
    k_wp = (floe.net_force(y_eq - eps) - floe.net_force(y_eq + eps)) / (2.0 * eps)
    c = 2.0 * zeta * math.sqrt(m * k_wp)
    y, v = y_eq + x0, 0.0

    def accel(yy, vv):
        return (floe.net_force(yy) - c * vv) / m

    a = accel(y, v)
    total = int(n_cycles * _analytic_period() / dt)
    t_hist, y_hist = [0.0], [y]
    for step in range(total):
        yn = y + v * dt + 0.5 * a * dt * dt
        vh = v + 0.5 * a * dt
        an = (floe.net_force(yn) - c * vh) / m
        vn = v + 0.5 * (a + an) * dt
        y, v, a = yn, vn, an
        t_hist.append((step + 1) * dt)
        y_hist.append(y)

    t = np.array(t_hist)
    eta = np.array(y_hist) - y_eq

    # period from upward zero-crossings (robust)
    cross = []
    for i in range(1, len(eta)):
        if eta[i - 1] < 0 <= eta[i]:
            f0, f1 = eta[i - 1], eta[i]
            cross.append(t[i - 1] + (t[i] - t[i - 1]) * (0.0 - f0) / (f1 - f0))
    T_meas = float(np.mean(np.diff(cross))) if len(cross) >= 2 else float("nan")

    # peak amplitudes (interior local maxima above equilibrium)
    peaks = []
    for i in range(1, len(eta) - 1):
        if eta[i] > eta[i - 1] and eta[i] >= eta[i + 1] and eta[i] > 0:
            peaks.append(float(eta[i]))
    return T_meas, peaks, eta


# ------------------------------------------------------------------ #
# 1. equilibrium
# ------------------------------------------------------------------ #
def test_equilibrium_matches_analytic_archimedes():
    """Force-balance COM height must equal the analytic Archimedes draft.

    The old bonded-cluster model's discrete equilibrium did not coincide with
    the analytic one; this pins the corrected rigid-body equilibrium.
    """
    _, floe = _make_floe()
    y_eq = _find_equilibrium(floe)
    y_eq_analytic = _analytic_equilibrium()
    assert abs(y_eq - y_eq_analytic) < 1e-3, (
        f"equilibrium {y_eq:.5f} m != analytic {y_eq_analytic:.5f} m")


# ------------------------------------------------------------------ #
# 2. mass
# ------------------------------------------------------------------ #
def test_mass_matches_exact_cylinder():
    """Rigid-body mass must equal the exact cylinder mass rho_i pi R^2 h."""
    _, floe = _make_floe()
    m_exact = RHO_I * math.pi * R * R * H
    assert abs(floe.total_mass - m_exact) / m_exact < 1e-6, (
        f"mass {floe.total_mass:.6f} kg != exact {m_exact:.6f} kg")


# ------------------------------------------------------------------ #
# 3. real oscillation + period gate
# ------------------------------------------------------------------ #
def test_free_decay_oscillates_with_correct_period():
    """Free decay must genuinely oscillate with period within the 10% gate.

    The old model produced a flat line (no oscillation) and a noise period;
    this requires multiple real peaks and a period inside the gate.
    """
    _, floe = _make_floe()
    y_eq = _find_equilibrium(floe)
    T_meas, peaks, eta = _run_free_decay(floe, y_eq)
    T0 = _analytic_period()
    assert len(peaks) >= 3, f"expected >=3 peaks (real oscillation), got {len(peaks)}"
    assert float(np.max(eta) - np.min(eta)) > 1e-3, "heave is a flat line (no oscillation)"
    rel_err = abs(T_meas - T0) / T0
    assert rel_err <= REL_TOL, (
        f"period {T_meas:.5f} s off analytic {T0:.5f} s by {rel_err * 100:.2f}% "
        f"(gate {REL_TOL * 100:.0f}%)")


# ------------------------------------------------------------------ #
# 4. monotone decay
# ------------------------------------------------------------------ #
def test_amplitude_envelope_decays_monotonically():
    """Peak-amplitude envelope must decay monotonically (honest damping).

    The old model's envelope was not monotone; this pins the corrected decay.
    """
    _, floe = _make_floe()
    y_eq = _find_equilibrium(floe)
    _, peaks, _ = _run_free_decay(floe, y_eq)
    assert len(peaks) >= 3, f"expected >=3 peaks, got {len(peaks)}"
    for i in range(len(peaks) - 1):
        assert peaks[i] >= peaks[i + 1], (
            f"envelope not monotone: peak[{i}]={peaks[i]:.5f} < "
            f"peak[{i + 1}]={peaks[i + 1]:.5f}")
