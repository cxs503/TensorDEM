"""Regression tests for the direct-shear macro-friction measurement (m30408).

Context
-------
``BENCH-DEM-DIRECT-SHEAR-MU-CALIB`` reports a macroscopic friction coefficient
``mu_macro = tau / sigma_n`` measured on the ``tensordem.shear_cell`` direct-shear
device (rough floor + frictionless side walls + stress-servo platen).  The
independent re-audit (m30377) failed the benchmark because the *same* seed and
the *same* command produced

    mu_macro = 0.3138 / 0.3443 / 0.3509 / 0.4548
    drift_rel = +0.156 / +0.320 / +0.031 / +0.161

on four runs, i.e. the measurement was dominated by numerical noise and by a
non-stationary traction, not by the material.  Three defects in the contact
model / measurement chain explain it (all three are pinned down below):

T1  **Wall contact ignored the particle spin.**  The grain-wall tangential
    velocity was taken from the particle *centre* only, while the grain-grain
    contact (same code family) uses the contact-point surface velocity.  A grain
    that rolls without slipping on the floor was therefore treated as if it were
    *sliding*: the floor applied a full Coulomb friction force to a contact
    that carries no slip at all, and the shear was forced towards the platen
    interface instead of the bulk.

T2  **No viscous tangential dashpot.**  Both the pair and the wall contact used
    a lossless tangential spring (Cundall-Strack without the shear dashpot).
    The tangential contact mode of this material has a period of ~0.72 ms, so
    the assembly kept a permanent elastic store and the traction never became
    stationary (measured drift_rel = +0.385 over the measured window).

T3  **Aliased traction sampling.**  The traction was point-sampled every 25
    steps (25 * 2.542e-5 s = 0.64 ms), i.e. at the period of the contact
    oscillation of T2.  Point samples of such a signal fold the oscillation
    back into the record; the block average over the same interval does not.

Each test below fails on the pre-fix code and passes on the fixed code.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensordem.granular3d_core import ContactState, Material3D, contact_forces
from tensordem.shear_cell import (
    ShearCellCase,
    TractionSampler,
    _plane_contact,
    _sorted_pairs,
    _WallState,
)

R = 0.005
DT = 2.542e-05
KN = 1.0e5
FLOOR_N = np.array([0.0, 0.0, 1.0])
ORIGIN = np.zeros(3)


def _wall_case(**over):
    kw = dict(mu=0.5, mu_rolling=0.05, radius=R, density=2500.0, kn=KN,
              kt_ratio=0.5, restitution=0.3)
    kw.update(over)
    return ShearCellCase(**kw)


def _roll_grain_on_floor(case, n_steps=200, v=0.05):
    """A grain that rolls on the floor *without slipping* (omega = v / r).

    The rolling condition is re-imposed every step (a kinematic drive), so the
    test isolates the contact law: the slip at the contact point is zero.
    """
    pos = np.array([[0.0, 0.0, R - 1.0e-4]])
    vel = np.array([[v, 0.0, 0.0]])
    omega = np.array([[0.0, v / R, 0.0]])
    state = _WallState()
    hist = []
    f_n = 0.0
    for _ in range(n_steps):
        vel[:] = (v, 0.0, 0.0)
        omega[:] = (0.0, v / R, 0.0)
        force, _torque, f_n = _plane_contact(
            case, pos, vel, omega, state, FLOOR_N, ORIGIN, np.zeros(3),
            case.mu, case.mu_rolling, DT)
        hist.append(float(force[0, 0]))
    return np.asarray(hist), float(np.asarray(f_n).ravel()[0])


# ---------------------------------------------------------------------------
# T1 -- wall contact kinematics
# ---------------------------------------------------------------------------
def test_wall_contact_rolling_without_slipping_carries_no_friction():
    """A rolling-without-slipping grain must not be loaded by wall friction.

    Pre-fix (spin ignored) the wall applied a *saturated* Coulomb force to a
    contact that carries no slip at all; post-fix the tangential force stays
    zero.
    """
    legacy, f_n = _roll_grain_on_floor(_wall_case())
    fixed, _ = _roll_grain_on_floor(_wall_case(wall_spin_friction=True))

    mu_f_n = 0.5 * f_n
    assert abs(legacy[-1]) > 0.9 * mu_f_n, (
        "the legacy wall model is expected to load a rolling grain with the "
        "full Coulomb force (the defect this test pins down)")
    assert np.allclose(fixed, 0.0, atol=1e-9 * max(mu_f_n, 1.0)), (
        "a grain that rolls without slipping must feel no tangential wall force")


def test_wall_contact_spin_kinematics_keeps_slipping_grain_friction():
    """A *sliding* grain (no spin) must still feel the Coulomb friction."""
    case = _wall_case(wall_spin_friction=True)
    pos = np.array([[0.0, 0.0, R - 1.0e-4]])
    vel = np.array([[0.05, 0.0, 0.0]])
    omega = np.zeros((1, 3))
    force, _torque, f_n = _plane_contact(
        case, pos, vel, omega, _WallState(), FLOOR_N, ORIGIN, np.zeros(3),
        case.mu, case.mu_rolling, DT)
    assert f_n[0] > 0.0
    assert force[0, 0] < 0.0, "friction must oppose the sliding direction"
    assert abs(force[0, 0]) <= case.mu * f_n[0] * (1.0 + 1e-12)


# ---------------------------------------------------------------------------
# T2 -- viscous tangential dashpot
# ---------------------------------------------------------------------------
def _wall_tangential_oscillation(damping_ratio, n_steps=600):
    """Tangential contact force history of a grain sliding on the floor."""
    case = _wall_case(mu_rolling=0.0, tangential_damping_ratio=damping_ratio,
                      wall_spin_friction=False)
    mass = case.mass
    z_anchor = R - 1.0e-4
    pos = np.array([[0.0, 0.0, z_anchor]])
    vel = np.array([[0.05, 0.0, 0.0]])
    omega = np.zeros((1, 3))
    state = _WallState()
    hist = []
    for _ in range(n_steps):
        force, _torque, _fn = _plane_contact(
            case, pos, vel, omega, state, FLOOR_N, ORIGIN, np.zeros(3),
            case.mu, 0.0, DT)
        hist.append(abs(float(force[0, 0])))
        # the normal motion is pinned: the grain stays in contact with a
        # constant normal load, so the test isolates the tangential mode
        vel[0, 2] = 0.0
        pos[0, 2] = z_anchor
        vel[0, 0] = vel[0, 0] + force[0, 0] / mass * DT
        pos[0, 0] = pos[0, 0] + vel[0, 0] * DT
    return np.asarray(hist)


def test_tangential_dashpot_damps_the_contact_oscillation():
    """Without a shear dashpot the tangential spring oscillates forever."""
    undamped = _wall_tangential_oscillation(0.0)
    damped = _wall_tangential_oscillation(0.357857)

    def tail_ratio(hist):
        head = hist[:hist.size // 4]
        tail = hist[-hist.size // 4:]
        return float(np.max(tail)) / max(float(np.max(head)), 1e-30)

    assert undamped.max() > 0.0
    assert tail_ratio(undamped) > 0.85, (
        "the undamped tangential spring is expected to keep oscillating "
        "(the defect this test pins down)")
    assert tail_ratio(damped) < 0.5, (
        "the viscous tangential dashpot must damp the contact oscillation")


def test_tangential_dashpot_matches_the_normal_mode_by_default_option():
    """``tangential_damping_match_normal`` reuses the restitution's zeta."""
    case = _wall_case(tangential_damping_match_normal=True)
    assert case.zeta == pytest.approx(abs(math.log(0.3))
                                       / math.sqrt(math.pi ** 2 + math.log(0.3) ** 2))
    assert case.gamma_t_wall > 0.0
    mat = Material3D(radius=R, density=2500.0, mu=0.5, restitution=0.3, kn=KN,
                     kt_ratio=0.5, tangential_damping_match_normal=True)
    assert mat.gamma_t_pair > 0.0
    # backwards compatibility: the default kernel is unchanged
    assert ShearCellCase().gamma_t_wall == 0.0
    assert Material3D().gamma_t_pair == 0.0
    assert ShearCellCase().tangential_damping_ratio == 0.0
    assert ShearCellCase().wall_spin_friction is False
    assert ShearCellCase().sample_mode == "point"


# ---------------------------------------------------------------------------
# T3 -- aliased traction sampling
# ---------------------------------------------------------------------------
def test_block_sampler_is_alias_free_for_the_contact_mode():
    """Point sampling at the contact period aliases; the block mean does not.

    The benchmark samples every 25 steps while the contact oscillation of this
    material has a period of ~28 steps, i.e. the sampling interval is of the
    order of the oscillation period.  A point sample of such a signal folds the
    oscillation back into the record (here: every point sample sees the same
    phase, so the recorded series is offset by the full amplitude), while the
    block average over the same interval returns the true mean.
    """
    block = 25
    period = 25                       # oscillation period == sampling interval
    amp = 300.0
    true_mean = 1000.0
    n_blocks = 200

    point, blocks = [], []
    sampler = TractionSampler(block=block)
    for _ in range(n_blocks):
        vals = []
        for s in range(block):
            # phase 0 at the block start -> the point sample sees the crest
            vals.append(true_mean + amp * math.cos(2.0 * math.pi * s / period))
        point.append(vals[0])
        for v in vals:
            sampler.add(v, v, v)
        blocks.append(sampler.mean()[0])
        sampler.reset()

    point_err = abs(float(np.mean(point)) - true_mean)
    block_err = abs(float(np.mean(blocks)) - true_mean)
    assert point_err > 0.9 * amp, (
        "the point sampler is expected to be biased on this aliased signal "
        "(the defect this test pins down)")
    assert block_err < 0.02 * amp, "the block mean must recover the true mean"


def test_traction_sampler_blocks_and_means():
    sampler = TractionSampler(block=4)
    for i in range(4):
        sampler.add(float(i), 2.0 * i, -float(i))
    assert sampler.ready
    tau, sigma, floor = sampler.mean()
    assert tau == pytest.approx(1.5)
    assert sigma == pytest.approx(3.0)
    assert floor == pytest.approx(-1.5)
    sampler.reset()
    assert not sampler.ready
    assert sampler.count == 0


# ---------------------------------------------------------------------------
# determinism -- the force summation order must not depend on the KD-tree
# ---------------------------------------------------------------------------
def test_sorted_pairs_is_canonical():
    iu = np.array([3, 1, 2, 1], dtype=np.int64)
    ju = np.array([5, 7, 4, 2], dtype=np.int64)
    su, sj = _sorted_pairs(iu, ju)
    assert list(zip(su.tolist(), sj.tolist())) == [(1, 2), (1, 7), (2, 4), (3, 5)]
    su2, sj2 = _sorted_pairs(su, sj)
    assert np.array_equal(su, su2) and np.array_equal(sj, sj2)


# ---------------------------------------------------------------------------
# adaptive protocol -- the stationarity gate becomes the convergence criterion
# ---------------------------------------------------------------------------
def test_adaptive_shear_reports_the_stop_reason():
    """``stationarity_stop`` extends the shear and records why it stopped."""
    from tensordem.shear_cell import prepare_bed, simulate_shear_cell

    geom = dict(box_width=0.030, box_depth=0.024, fill_height=0.030)
    case = ShearCellCase(mu=0.5, mu_rolling=0.05, seed=6107, consol_time=0.01,
                         settle_max_time=0.02, settle_time=0.005,
                         shear_strain_target=0.2, shear_strain_max=0.6,
                         normal_stress=4000.0, stationarity_tol=0.15,
                         stationarity_stop=True, stationarity_check_every=200,
                         tangential_damping_match_normal=True,
                         wall_spin_friction=True, sample_mode="block",
                         **geom)
    bed = prepare_bed(case)
    out = simulate_shear_cell(case, bed=bed)
    assert out["shear_strain_reached"] >= 0.2 - 1e-9
    assert out["shear_strain_reached"] <= 0.6 + 1e-9
    assert out["shear_stop_reason"]
    # either the traction became stationary (protocol stopped early) or the
    # declared strain cap was reached -- both are legitimate, and both are
    # reported
    assert ("gamma" in out["shear_stop_reason"]
            or "strain" in out["shear_stop_reason"]), out["shear_stop_reason"]
    assert out["total_steps"] > 0