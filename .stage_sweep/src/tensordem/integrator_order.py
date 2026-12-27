"""Order-of-accuracy verification for the shipped TensorDEM time integrators.

The shipped engines -- ``IceDEM.step`` (:mod:`tensordem.dem`) and
``IceDEM3D.step`` (:mod:`tensordem.dem3d`) -- advance the state with the
semi-implicit (symplectic) Euler scheme

    v_{n+1} = v_n + dt * F(x_n) / m
    x_{n+1} = x_n + dt * v_{n+1}

which is globally first-order accurate for a general ODE (Hairer, Norsett &
Wanner, *Solving Ordinary Differential Equations I*, 2nd ed., Springer 1993,
Sec. II.3; the repository states the same contract in
``binding_contract.py``, entry ``symplectic_euler``).

What this module provides (used by the benchmark case
``benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER`` and by
``tests/test_dem_integrator_convergence_order.py``):

* :func:`build_3d_engine` / :func:`build_2d_engine` -- rigs that realise an
  undamped harmonic oscillator (m = 1 kg, k = 100 N/m, omega = 10 rad/s,
  A = 0.1 m) *inside the shipped engines*: one free particle of mass ``m``,
  loaded by the prescribed linear spring ``F = -k x``; every other particle is
  parked far away and fixed, and all lattice bonds are disabled, so the rig
  carries no contact and no bond force -- the only force is the prescribed
  spring load.  The oscillator is therefore integrated by the engine's own
  time step, not by a private integrator.
* :func:`run_engine_oscillator` -- drives the shipped engine with that load.
* :func:`symplectic_euler_reference` -- the same scheme written out
  explicitly.  It performs the *same operations in the same order* as the
  engine step, which :func:`engine_matches_reference_scheme` verifies
  numerically (the two agree to round-off); it exists so that diagnostics can
  be run at time steps that the engine's conservative, lattice-oriented
  ``recommended_dt`` guard refuses.
* :func:`velocity_verlet_reference` -- a second-order *control* integrator.
  It is **not** a shipped capability: it exists only so the order test can be
  shown to *discriminate* (a second-order method has to be rejected by the
  first-order gate, otherwise the test would be vacuous).
* :func:`fit_log_log_order` -- log-log regression of |error| against dt.

Measurement caveat (this is the trap the benchmark case walks into)
------------------------------------------------------------------
For the linear oscillator the *discrete* solution of symplectic Euler is

    x_n = A * [cos(n*theta) - c * sin(n*theta)],
    theta = 2*asin(h/2) = h + h**3/24 + O(h**5),
    c    = h / (2*sqrt(1 - h**2/4)) = h/2 + O(h**3),
    h    = omega * dt,

so the global position error at the end of the integration reads

    e(t) = -A * [ (h/2) * sin(omega*t) + (omega*t/24) * h**2 * sin(omega*t) ]
           + O(h**3).

Both leading terms carry the factor ``sin(omega*t)``.  At an end time that is
commensurate with the period (``omega*t = 2*pi*n``) that factor vanishes and
the error drops to ``O(h**3)``: symplectic Euler is *superconvergent* at
commensurate end times and the position error alone cannot reveal its order
there.  The end time used by the benchmark case is therefore deliberately
non-commensurate (see the case file).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .dem import DEMConfig, IceDEM
from .dem3d import DEM3DConfig, IceDEM3D

__all__ = [
    "OSCILLATOR_MASS_KG",
    "OSCILLATOR_STIFFNESS_N_M",
    "OSCILLATOR_AMPLITUDE_M",
    "OSCILLATOR_OMEGA_RAD_S",
    "DT_LADDER_N",
    "OrderMeasurement",
    "build_2d_engine",
    "build_3d_engine",
    "engine_matches_reference_scheme",
    "fit_log_log_order",
    "harmonic_oscillator_exact",
    "measure_engine_order",
    "measure_reference_order",
    "run_engine_oscillator",
    "symplectic_euler_reference",
    "velocity_verlet_reference",
]


# --- parameters of the registered benchmark case --------------------------
OSCILLATOR_MASS_KG = 1.0
OSCILLATOR_STIFFNESS_N_M = 100.0
OSCILLATOR_AMPLITUDE_M = 0.1
OSCILLATOR_OMEGA_RAD_S = 10.0
#: number of steps per dt-ladder entry (dt = T / n), as in the case spec.
DT_LADDER_N = (100, 200, 400, 800)

#: Radius/thickness of the rig particles.  They only carry mass here, so the
#: values are arbitrary as long as the mass comes out right.
_RIG_RADIUS_M = 0.05
_RIG_THICKNESS_M = 0.2
#: Nominal stiffness of the engine's *inactive* bond/contact branch.  The rig
#: has no bond (all bonds disabled) and no contact (particles parked far
#: apart), so this parameter does not enter the dynamics; it is kept small so
#: that the engine's conservative, pack-oriented ``recommended_dt`` guard does
#: not reject the isolated-oscillator time-step ladder.  The oscillator
#: stiffness k = 100 N/m enters through the prescribed load F = -k x.
_RIG_INTERNAL_STIFFNESS_N_M = 1.0
#: The oscillator's own stability limit is dt < 2/omega = 0.2 s; the ladder
#: stays far below it (omega*dt_max = 0.025).
_RIG_TOOL_SPEED_M_S = 0.05


def harmonic_oscillator_exact(
    t: float,
    amplitude: float = OSCILLATOR_AMPLITUDE_M,
    omega: float = OSCILLATOR_OMEGA_RAD_S,
) -> float:
    """Exact undamped harmonic-oscillator position for x(0) = amplitude, v(0) = 0."""
    return amplitude * math.cos(omega * t)


def _place_rig(sim, amplitude: float) -> None:
    """Park every particle but the mobile one and set the mobile start state."""
    dtype = sim.positions.dtype
    n = len(sim.positions)
    for i in range(1, n):
        pos = torch.tensor([1.0 + 0.5 * (i - 1), 0.0, 0.0][: sim.positions.shape[1]],
                           dtype=dtype)
        sim.positions[i] = pos
        sim.initial_positions[i] = pos.clone()
        sim.fixed[i] = True
    start = torch.tensor([amplitude, 0.0, 0.0][: sim.positions.shape[1]], dtype=dtype)
    sim.positions[0] = start
    sim.initial_positions[0] = start.clone()
    sim.velocities[0] = 0.0


def build_3d_engine(
    dt: float,
    *,
    mass: float = OSCILLATOR_MASS_KG,
    amplitude: float = OSCILLATOR_AMPLITUDE_M,
    internal_stiffness: float = _RIG_INTERNAL_STIFFNESS_N_M,
) -> IceDEM3D:
    """Build the 3-D shipped engine rigged as an isolated harmonic oscillator."""
    radius = _RIG_RADIUS_M
    density = mass / ((4.0 / 3.0) * math.pi * radius**3)
    cfg = DEM3DConfig(
        nx=2, ny=2, nz=2,
        radius=radius, density=density,
        bond_stiffness=internal_stiffness, contact_stiffness=internal_stiffness,
        contact_damping=0.0, drag=0.0, gravity=0.0,
        friction_coefficient=0.0, restitution_coefficient=1.0,
        tool_gap=10.0, tool_speed=_RIG_TOOL_SPEED_M_S,
        fix_x_edges=False, fix_bottom=False,
        dt=dt,
    )
    sim = IceDEM3D(cfg)
    sim.alive[:] = False          # no lattice bonds -> no bond force at all
    _place_rig(sim, amplitude)
    return sim


def build_2d_engine(
    dt: float,
    *,
    mass: float = OSCILLATOR_MASS_KG,
    amplitude: float = OSCILLATOR_AMPLITUDE_M,
    internal_stiffness: float = _RIG_INTERNAL_STIFFNESS_N_M,
) -> IceDEM:
    """Build the 2-D shipped engine rigged as an isolated harmonic oscillator."""
    radius = _RIG_RADIUS_M
    density = mass / (math.pi * radius**2 * _RIG_THICKNESS_M)
    cfg = DEMConfig(
        nx=2, ny=2,
        radius=radius, thickness=_RIG_THICKNESS_M, density=density,
        bond_stiffness=internal_stiffness, contact_stiffness=internal_stiffness,
        contact_damping=0.0, drag=0.0,
        tool_radius=0.1, tool_speed=_RIG_TOOL_SPEED_M_S, tool_gap=1.0,
        fix_edges=False,
        dt=dt,
    )
    sim = IceDEM(config=cfg)
    sim.alive[:] = False          # no lattice bonds -> no bond force at all
    _place_rig(sim, amplitude)
    return sim


def run_engine_oscillator(
    sim,
    n_steps: int,
    *,
    stiffness: float = OSCILLATOR_STIFFNESS_N_M,
    mobile: int = 0,
) -> list[float]:
    """Advance the shipped engine with the prescribed linear-spring load.

    The load ``F = -k x`` is evaluated on the current state and handed to the
    engine's own time step, so the trajectory is produced by the shipped
    integrator and not by a private one.
    """
    xs: list[float] = []
    for _ in range(n_steps):
        load = torch.zeros_like(sim.positions)
        load[mobile, 0] = -stiffness * sim.positions[mobile, 0]
        sim.step(load)
        xs.append(float(sim.positions[mobile, 0].item()))
    return xs


def symplectic_euler_reference(
    x0: float, v0: float, mass: float, stiffness: float, dt: float, n_steps: int
) -> tuple[float, float]:
    """Semi-implicit (symplectic) Euler -- the scheme the shipped engine runs."""
    x, v = x0, v0
    for _ in range(n_steps):
        v += dt * (-stiffness * x) / mass
        x += dt * v
    return x, v


def velocity_verlet_reference(
    x0: float, v0: float, mass: float, stiffness: float, dt: float, n_steps: int
) -> tuple[float, float]:
    """Second-order control integrator (NOT a shipped capability).

    It exists only to prove that the order test discriminates: a
    second-order method must be rejected by a first-order gate.
    """
    x, v = x0, v0
    for _ in range(n_steps):
        a_old = -stiffness * x / mass
        x += v * dt + 0.5 * a_old * dt * dt
        a_new = -stiffness * x / mass
        v += 0.5 * (a_old + a_new) * dt
    return x, v


def fit_log_log_order(dt_values: Sequence[float], error_values: Sequence[float]) -> float:
    """Slope of the log-log regression of |error| against dt (the order p)."""
    coeffs = np.polyfit(np.log(np.asarray(dt_values, dtype=float)),
                        np.log(np.asarray(error_values, dtype=float)), 1)
    return float(coeffs[0])


@dataclass(frozen=True)
class OrderMeasurement:
    """One measured convergence ladder."""

    label: str
    dt_s: tuple[float, ...]
    errors_m: tuple[float, ...]
    convergence_order_p: float
    finest_error_m: float
    monotone_decreasing: bool
    metric: str = "final_position"

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "metric": self.metric,
            "dt_s": list(self.dt_s),
            "errors_m": list(self.errors_m),
            "convergence_order_p": self.convergence_order_p,
            "finest_error_m": self.finest_error_m,
            "monotone_decreasing": self.monotone_decreasing,
        }


def _summarise(label: str, dt_values, errors, metric: str) -> OrderMeasurement:
    p = fit_log_log_order(dt_values, errors)
    monotone = all(errors[i] > errors[i + 1] for i in range(len(errors) - 1))
    return OrderMeasurement(
        label=label,
        dt_s=tuple(float(d) for d in dt_values),
        errors_m=tuple(float(e) for e in errors),
        convergence_order_p=p,
        finest_error_m=float(errors[-1]),
        monotone_decreasing=bool(monotone),
        metric=metric,
    )


def measure_engine_order(
    engine_kind: str,
    final_time_s: float,
    *,
    n_ladder: Sequence[int] = DT_LADDER_N,
    mass: float = OSCILLATOR_MASS_KG,
    stiffness: float = OSCILLATOR_STIFFNESS_N_M,
    amplitude: float = OSCILLATOR_AMPLITUDE_M,
    omega: float = OSCILLATOR_OMEGA_RAD_S,
    metric: str = "final_position",
) -> OrderMeasurement:
    """Measure the global error order of the *shipped* engine on the oscillator.

    ``metric`` is ``"final_position"`` (error at ``T``) or ``"max_norm"``
    (largest error over the sampled trajectory).
    """
    if metric not in ("final_position", "max_norm"):
        raise ValueError("metric must be 'final_position' or 'max_norm'")
    builder = build_3d_engine if engine_kind == "3d" else build_2d_engine
    if engine_kind not in ("2d", "3d"):
        raise ValueError("engine_kind must be '2d' or '3d'")
    dt_values: list[float] = []
    errors: list[float] = []
    for n in n_ladder:
        dt = final_time_s / n
        sim = builder(dt, mass=mass, amplitude=amplitude)
        xs = run_engine_oscillator(sim, n, stiffness=stiffness)
        if metric == "final_position":
            err = abs(xs[-1] - harmonic_oscillator_exact(final_time_s, amplitude, omega))
        else:
            err = max(
                abs(xs[i] - harmonic_oscillator_exact(i * dt, amplitude, omega))
                for i in range(len(xs))
            )
        dt_values.append(dt)
        errors.append(err)
    return _summarise(f"{engine_kind}-engine/{metric}", dt_values, errors, metric)


def measure_reference_order(
    scheme: str,
    final_time_s: float,
    *,
    n_ladder: Sequence[int] = DT_LADDER_N,
    mass: float = OSCILLATOR_MASS_KG,
    stiffness: float = OSCILLATOR_STIFFNESS_N_M,
    amplitude: float = OSCILLATOR_AMPLITUDE_M,
    omega: float = OSCILLATOR_OMEGA_RAD_S,
) -> OrderMeasurement:
    """Measure the order of a reference scheme (diagnostics / controls)."""
    if scheme == "symplectic_euler":
        fn = symplectic_euler_reference
    elif scheme == "velocity_verlet":
        fn = velocity_verlet_reference
    else:
        raise ValueError("scheme must be 'symplectic_euler' or 'velocity_verlet'")
    dt_values: list[float] = []
    errors: list[float] = []
    for n in n_ladder:
        dt = final_time_s / n
        x_final, _ = fn(amplitude, 0.0, mass, stiffness, dt, n)
        dt_values.append(dt)
        errors.append(abs(x_final - harmonic_oscillator_exact(final_time_s, amplitude, omega)))
    return _summarise(f"reference/{scheme}", dt_values, errors, "final_position")


def engine_matches_reference_scheme(
    engine_kind: str,
    dt: float,
    n_steps: int,
    *,
    mass: float = OSCILLATOR_MASS_KG,
    stiffness: float = OSCILLATOR_STIFFNESS_N_M,
    amplitude: float = OSCILLATOR_AMPLITUDE_M,
) -> dict:
    """Check that the engine step reproduces the explicit symplectic-Euler scheme.

    The engine evaluates ``v += dt * F(x)/m`` with ``F`` the prescribed load
    and then ``x += dt * v``; the reference scheme performs the same two
    operations in the same order, so the two trajectories must agree to
    round-off.  This is what licenses using the reference scheme for the
    diagnostics that the engine's dt guard would refuse.
    """
    builder = build_3d_engine if engine_kind == "3d" else build_2d_engine
    sim = builder(dt, mass=mass, amplitude=amplitude)
    xs = run_engine_oscillator(sim, n_steps, stiffness=stiffness)
    x_ref, _ = symplectic_euler_reference(amplitude, 0.0, mass, stiffness, dt, n_steps)
    return {
        "engine_kind": engine_kind,
        "dt_s": dt,
        "n_steps": n_steps,
        "engine_x_final_m": xs[-1],
        "reference_x_final_m": x_ref,
        "abs_difference_m": abs(xs[-1] - x_ref),
        "relative_difference": abs(xs[-1] - x_ref) / max(abs(x_ref), 1e-300),
    }
