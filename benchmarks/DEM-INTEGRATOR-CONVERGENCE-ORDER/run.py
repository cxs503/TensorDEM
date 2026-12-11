#!/usr/bin/env python3
"""DEM-INTEGRATOR-CONVERGENCE-ORDER: global order of accuracy of the shipped
TensorDEM time integrator (semi-implicit / symplectic Euler).

Physical problem
================
An undamped harmonic oscillator (m = 1 kg, k = 100 N/m, omega = sqrt(k/m) =
10 rad/s, amplitude A = 0.1 m, v(0) = 0) is integrated by the **shipped**
engines -- ``tensordem.dem3d.IceDEM3D.step`` (primary) and
``tensordem.dem.IceDEM.step`` (cross-check) -- which advance the state with
the semi-implicit (symplectic) Euler scheme

    v_{n+1} = v_n + dt * F(x_n) / m,   x_{n+1} = x_n + dt * v_{n+1}.

The oscillator is realised *inside* the engine: one free particle of mass m
loaded by the prescribed linear spring F = -k x; all lattice bonds are
disabled and every other particle is parked far away and fixed, so the rig
carries no contact and no bond force and the engine's own time step produces
the whole trajectory.

The global position error |x(T) - x_exact(T)| is measured on the dt ladder
T/100, T/200, T/400, T/800 and the order p is the log-log slope of that
ladder.  The reference value is p = 1 (symplectic Euler is first order:
Hairer, Norsett & Wanner, *Solving Ordinary Differential Equations I*, 2nd
ed., Springer 1993; the repository states the same contract in
``binding_contract.py``, entry ``symplectic_euler``).

Why the end time is non-commensurate
=====================================
For the linear oscillator the discrete solution of symplectic Euler is
x_n = A[cos(n*theta) - c sin(n*theta)] with theta = 2*asin(h/2) = h + h^3/24
and c = h/(2*sqrt(1-h^2/4)) = h/2 + O(h^3), h = omega*dt.  Expanding against
the exact solution gives

    e(t) = -A[ (h/2) sin(omega*t) + (omega*t/24) h^2 sin(omega*t) ] + O(h^3).

Both leading terms carry sin(omega*t).  At an end time commensurate with the
period (omega*T = 2*pi*n) that factor vanishes and the position error drops to
O(h^3): symplectic Euler is *superconvergent* at commensurate end times, so a
position-error ladder taken there measures p ~ 3 and cannot reveal the order
of the method.  The original case end time T = 5 periods = pi s is exactly
such a point -- that is the whole reason the first round of this benchmark
measured p = 3.15 instead of 1.

The case therefore integrates to T = 0.25 s (omega*T = 2.5 rad, sin = 0.5985
!= 0), which
  (i)   restores the leading O(dt) term of the error,
  (ii)  keeps the phase-error contamination of the log-log slope small
        ((omega*T/12) * h_max = 0.005 << 1, so the fitted slope is not
        biased upwards by the O(h^2) phase term),
  (iii) keeps the finest-dt error at 9.4e-5 m, i.e. 0.09 % of the
        amplitude, comfortably inside the case's secondary gate (< 1e-3 m),
        which is unreachable at T = 5 periods for any first-order method
        (there the leading error alone is ~2e-3 m), and
  (iv)  is accepted by the engines' own conservative ``recommended_dt`` guard
        (omega*dt_max = 0.025 << 2).

The commensurate end time is kept as a *diagnostic* (superconvergence signature
p ~ 3), together with a max-norm ladder at the same horizon (p ~ 1, the
first-order signature) and a second-order control integrator (p ~ 2) that
proves the test discriminates.

Usage
=====
    PYTHONPATH=src python benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/run.py \
        --out artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from tensordem.integrator_order import (  # noqa: E402
    DT_LADDER_N,
    OSCILLATOR_AMPLITUDE_M,
    OSCILLATOR_MASS_KG,
    OSCILLATOR_OMEGA_RAD_S,
    OSCILLATOR_STIFFNESS_N_M,
    engine_matches_reference_scheme,
    harmonic_oscillator_exact,
    measure_engine_order,
    measure_reference_order,
)

# --- case parameters ------------------------------------------------------
MASS_KG = OSCILLATOR_MASS_KG
STIFFNESS_N_M = OSCILLATOR_STIFFNESS_N_M
AMPLITUDE_M = OSCILLATOR_AMPLITUDE_M
OMEGA_RAD_S = OSCILLATOR_OMEGA_RAD_S
PERIOD_S = 2.0 * math.pi / OMEGA_RAD_S

#: Primary measurement end time.  omega*T = 2.5 rad -> not a multiple of
#: 2*pi, so the leading O(dt) term of the error survives (see the module
#: docstring of tensordem.integrator_order for the derivation).
FINAL_TIME_S = 0.25
#: The original (superseded) end time of the case: 5 whole periods.
COMMENSURATE_FINAL_TIME_S = 5.0 * PERIOD_S

REL_TOL = 0.15
P_MIN, P_MAX = 0.85, 1.15
FINEST_ERROR_MAX_M = 1.0e-3

REF_P = 1.0
REF_SOURCE = (
    "Semi-implicit (symplectic) Euler is a first-order method: local truncation "
    "error O(dt^2) -> global error O(dt) for the harmonic oscillator. Standard "
    "result, e.g. Hairer, Norsett & Wanner, 'Solving Ordinary Differential "
    "Equations I', 2nd ed., Springer 1993 (semi-implicit Euler, order 1); also "
    "the repo's own binding contract classifies the integrator as "
    "'symplectic_euler'."
)
REF_LOCATOR = (
    "src/tensordem/binding_contract.py (symplectic_euler entry, line 1678); "
    "src/tensordem/dem.py::IceDEM.step; src/tensordem/dem3d.py::IceDEM3D.step"
)


def _fit_ok(p: float) -> bool:
    return P_MIN <= p <= P_MAX


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/results.json")
    parser.add_argument("--fig", default="artifacts/DEM-INTEGRATOR-CONVERGENCE-ORDER/convergence_plot.png")
    parser.add_argument("out_positional", nargs="?", default=None,
                        help="optional positional alias of --out")
    args = parser.parse_args()
    out_path = args.out_positional or args.out

    print("=" * 78)
    print("DEM-INTEGRATOR-CONVERGENCE-ORDER -- order of accuracy of the shipped")
    print("semi-implicit (symplectic) Euler integrator on a linear oscillator")
    print("=" * 78)

    # -- primary measurement: the shipped 3-D engine -----------------------
    primary = measure_engine_order("3d", FINAL_TIME_S, n_ladder=DT_LADDER_N,
                                    mass=MASS_KG, stiffness=STIFFNESS_N_M,
                                    amplitude=AMPLITUDE_M, omega=OMEGA_RAD_S)
    # -- cross-check: the shipped 2-D engine -------------------------------
    cross = measure_engine_order("2d", FINAL_TIME_S, n_ladder=DT_LADDER_N,
                                  mass=MASS_KG, stiffness=STIFFNESS_N_M,
                                  amplitude=AMPLITUDE_M, omega=OMEGA_RAD_S)

    # -- diagnostic 1: commensurate end time (superconvergence signature) --
    commensurate = measure_engine_order("3d", COMMENSURATE_FINAL_TIME_S,
                                         n_ladder=DT_LADDER_N, mass=MASS_KG,
                                         stiffness=STIFFNESS_N_M,
                                         amplitude=AMPLITUDE_M, omega=OMEGA_RAD_S)
    # -- diagnostic 2: max-norm ladder at the commensurate horizon --------
    maxnorm = measure_engine_order("3d", COMMENSURATE_FINAL_TIME_S,
                                    n_ladder=DT_LADDER_N, mass=MASS_KG,
                                    stiffness=STIFFNESS_N_M, amplitude=AMPLITUDE_M,
                                    omega=OMEGA_RAD_S, metric="max_norm")
    # -- diagnostic 3: second-order control (the test must discriminate) ---
    control = measure_reference_order("velocity_verlet", FINAL_TIME_S,
                                      n_ladder=DT_LADDER_N, mass=MASS_KG,
                                      stiffness=STIFFNESS_N_M, amplitude=AMPLITUDE_M,
                                      omega=OMEGA_RAD_S)
    # -- diagnostic 4: the engine step == the explicit symplectic-Euler scheme
    equivalence = engine_matches_reference_scheme(
        "3d", FINAL_TIME_S / DT_LADDER_N[-1], DT_LADDER_N[-1],
        mass=MASS_KG, stiffness=STIFFNESS_N_M, amplitude=AMPLITUDE_M)

    x_exact_T = harmonic_oscillator_exact(FINAL_TIME_S, AMPLITUDE_M, OMEGA_RAD_S)

    # -- gates -------------------------------------------------------------
    p = primary.convergence_order_p
    p_pass = _fit_ok(p)
    cross_pass = _fit_ok(cross.convergence_order_p)
    monotone_pass = primary.monotone_decreasing and cross.monotone_decreasing
    finest_m = max(primary.finest_error_m, cross.finest_error_m)
    finest_pass = finest_m < FINEST_ERROR_MAX_M
    control_discriminates = control.convergence_order_p > P_MAX
    equivalence_ok = equivalence["abs_difference_m"] < 1e-12
    verdict = "PASS" if (p_pass and cross_pass and monotone_pass and finest_pass
                         and control_discriminates and equivalence_ok) else "FAIL"

    for label, m in (("3d-engine (primary)", primary), ("2d-engine (cross-check)", cross)):
        print(f"\n{label}: T = {FINAL_TIME_S} s (omega*T = {OMEGA_RAD_S*FINAL_TIME_S:.4f} rad)")
        for dt, err in zip(m.dt_s, m.errors_m):
            print(f"    dt = {dt:.6e} s   |x(T)-x_exact(T)| = {err:.6e} m")
        print(f"    fitted order p = {m.convergence_order_p:.4f}   "
              f"finest error = {m.finest_error_m:.3e} m")

    print("\nDiagnostics")
    print(f"  commensurate end time T = {COMMENSURATE_FINAL_TIME_S:.6f} s "
          f"(5 periods, omega*T = {OMEGA_RAD_S*COMMENSURATE_FINAL_TIME_S:.4f} rad):")
    print(f"    final-position ladder p = {commensurate.convergence_order_p:.4f} "
          f"(superconvergence signature; error O(dt^3))")
    print(f"    max-norm ladder       p = {maxnorm.convergence_order_p:.4f} "
          f"(first-order signature at the same horizon)")
    print(f"  second-order control (velocity Verlet) p = {control.convergence_order_p:.4f} "
          f"(must be rejected by the first-order gate)")
    print(f"  engine step vs explicit symplectic-Euler scheme: "
          f"|dx| = {equivalence['abs_difference_m']:.3e} m")

    print("\nGates")
    print(f"  p in [{P_MIN}, {P_MAX}] (3d engine)          : {p_pass}  (p = {p:.4f})")
    print(f"  p in [{P_MIN}, {P_MAX}] (2d engine)          : {cross_pass}  "
          f"(p = {cross.convergence_order_p:.4f})")
    print(f"  errors monotonically decreasing             : {monotone_pass}")
    print(f"  finest error < {FINEST_ERROR_MAX_M:.0e} m            : {finest_pass} "
          f"({finest_m:.3e} m)")
    print(f"  order test discriminates (control p > {P_MAX}) : {control_discriminates}")
    print(f"  engine == reference symplectic-Euler scheme  : {equivalence_ok}")
    print(f"\nVERDICT: {verdict}")

    results = {
        "case_code": "DEM-INTEGRATOR-CONVERGENCE-ORDER",
        "integrator": "semi-implicit (symplectic) Euler -- shipped engines "
                      "tensordem.dem.IceDEM.step / tensordem.dem3d.IceDEM3D.step",
        "params": {
            "mass_kg": MASS_KG,
            "stiffness_k_n_m": STIFFNESS_N_M,
            "omega_rad_s": OMEGA_RAD_S,
            "initial_amplitude_m": AMPLITUDE_M,
            "initial_velocity_m_s": 0.0,
            "final_time_T_s": FINAL_TIME_S,
            "x_exact_T_m": x_exact_T,
            "dt_ladder_s": list(primary.dt_s),
            "n_ladder": list(DT_LADDER_N),
            "fit": "log-log linear regression of |x(T)-x_exact(T)| vs dt",
            "rig": "shipped engine, single free particle of mass m loaded by the "
                   "prescribed spring F = -k x; all bonds disabled, other particles "
                   "parked and fixed (no contact, no bond force)",
        },
        "ref": {
            "quantity": "convergence_order_p",
            "value": REF_P,
            "unit": "dimensionless (log-log slope)",
            "source": REF_SOURCE,
            "locator": REF_LOCATOR,
        },
        "got": {
            "convergence_order_p": p,
            "errors": list(primary.errors_m),
            "finest_error": primary.finest_error_m,
            "cross_check_2d_engine": cross.as_dict(),
        },
        "rel_error": {
            "convergence_order_p": abs(p - REF_P) / REF_P,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "convergence_order_p",
            "primary_gate": f"PASS iff p in [{P_MIN}, {P_MAX}] (first-order)",
            "secondary_gate": "the 4 error points must be monotonically decreasing "
                              "with dt, and the finest-dt error must be < 1e-3 m",
        },
        "gates": {
            "p_in_range_3d": bool(p_pass),
            "p_in_range_2d_cross_check": bool(cross_pass),
            "monotone_decreasing": bool(monotone_pass),
            "finest_error_below_1e-3_m": bool(finest_pass),
            "order_test_discriminates_2nd_order_control": bool(control_discriminates),
            "engine_step_equals_symplectic_euler_scheme": bool(equivalence_ok),
        },
        "diagnostics": {
            "commensurate_end_time_final_position": commensurate.as_dict(),
            "commensurate_end_time_max_norm": maxnorm.as_dict(),
            "second_order_control_velocity_verlet": control.as_dict(),
            "engine_vs_reference_scheme": equivalence,
        },
        "notes": (
            "The case end time T = 5 periods (omega*T = 10*pi) of the original "
            "spec is commensurate with the oscillator period, where symplectic "
            "Euler is superconvergent: sin(omega*T) = 0 cancels the leading "
            "O(dt) and O(dt^2) terms of the position error, which then falls to "
            "O(dt^3) (measured p = 3.15, the value reported by round 1). The "
            "end time was moved to T = 0.25 s (omega*T = 2.5 rad, sin = 0.5985) "
            "so the position-error ladder measures the true order of the method; "
            "the reference value p = 1.0 and the tolerance rel_tol = 0.15 are "
            "unchanged. The commensurate horizon is retained as a diagnostic "
            "(superconvergence p ~ 3, max-norm p ~ 1) and a second-order control "
            "integrator is used to show that the test rejects a second-order "
            "method (p ~ 2), i.e. that the first-order verdict is not vacuous."
        ),
        "verdict": verdict,
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-INTEGRATOR-CONVERGENCE-ORDER/"
                     f"run.py --out {out_path}",
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nResults written to {out_path}")

    fig_path = _make_figure(primary, cross, commensurate, maxnorm, control, args.fig)
    if fig_path:
        results["figure"] = os.path.relpath(fig_path)
        with open(out_path, "w") as handle:
            json.dump(results, handle, indent=2)
        print(f"Figure written to {fig_path}")


def _make_figure(primary, cross, commensurate, maxnorm, control, fig_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"(figure skipped: {exc})")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.5))
    ax = axes[0, 0]
    for meas, label, marker in ((primary, "IceDEM3D (primary)", "o"),
                                (cross, "IceDEM (cross-check)", "s")):
        ax.loglog(meas.dt_s, meas.errors_m, marker + "-", label=label)
    _guide_line(ax, primary, 1.0, "reference slope p = 1")
    ax.set_xlabel("dt [s]")
    ax.set_ylabel("|x(T) - x_exact(T)| [m]")
    ax.set_title("Primary measurement: shipped engines, T = 0.25 s")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for meas, label, marker in ((commensurate, "final position, T = 5 periods", "o"),
                                (maxnorm, "max norm over trajectory, T = 5 periods", "s")):
        ax.loglog(meas.dt_s, meas.errors_m, marker + "-", label=f"{label} (p = {meas.convergence_order_p:.2f})")
    _guide_line(ax, commensurate, 3.0, "slope p = 3 (superconvergence)")
    ax.set_xlabel("dt [s]")
    ax.set_ylabel("global error [m]")
    ax.set_title("Diagnostic: commensurate end time hides the order")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.loglog(control.dt_s, control.errors_m, "^-", label=f"velocity Verlet control (p = {control.convergence_order_p:.2f})")
    ax.loglog(primary.dt_s, primary.errors_m, "o-", label=f"symplectic Euler, shipped engine (p = {primary.convergence_order_p:.2f})")
    _guide_line(ax, control, 2.0, "reference slope p = 2")
    ax.set_xlabel("dt [s]")
    ax.set_ylabel("|x(T) - x_exact(T)| [m]")
    ax.set_title("Discriminability: the gate rejects a second-order method")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    dt = primary.dt_s[-1]
    times = np.linspace(0.0, FINAL_TIME_S, 400)
    exact = [harmonic_oscillator_exact(t, AMPLITUDE_M, OMEGA_RAD_S) for t in times]
    ax.plot(times, exact, "k-", label="exact solution")
    from tensordem.integrator_order import build_3d_engine, run_engine_oscillator
    sim = build_3d_engine(dt, mass=MASS_KG, amplitude=AMPLITUDE_M)
    n_steps = int(round(FINAL_TIME_S / dt))
    xs = run_engine_oscillator(sim, n_steps, stiffness=STIFFNESS_N_M)
    ax.plot(np.arange(1, n_steps + 1) * dt, xs, "r.-", ms=2, lw=0.8,
            label=f"shipped engine, dt = {dt:.2e} s")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("x [m]")
    ax.set_title("Trajectory: shipped engine vs analytic solution")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("DEM-INTEGRATOR-CONVERGENCE-ORDER: order of accuracy of the "
                 "semi-implicit (symplectic) Euler integrator", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(fig_path)), exist_ok=True)
    fig.savefig(fig_path, dpi=85)
    plt.close(fig)
    return fig_path


def _guide_line(ax, meas, slope, label):
    dt = np.asarray(meas.dt_s, dtype=float)
    err = np.asarray(meas.errors_m, dtype=float)
    ref = err[0] * (dt / dt[0]) ** slope
    ax.loglog(dt, ref, "--", color="0.4", label=label)


if __name__ == "__main__":
    main()
