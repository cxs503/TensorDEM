#!/usr/bin/env python3
"""DEM-1D-WAVE-CHAIN-CONVERGENCE: 1-D elastic wave chain convergence study
(R2 close-out) + restitution sweep e = 0.5 / 0.7 / 0.9.

Part 1 -- convergence study (closes out the R2 item of DEM-1D-WAVE-CHAIN-SPEED)
--------------------------------------------------------------------------------
A bilateral linear-spring chain of ``N`` identical spheres (radius ``R``,
density ``rho``, stiffness ``k_n``, spacing ``d = 2R``) is excited by a
long-wavelength Gaussian velocity impulse on particle 0.  The elastic wave
propagates at the long-wavelength sound speed ``c = d sqrt(k_n/m)`` (the
``q -> 0`` group velocity of the exact monatomic dispersion
``omega(q) = 2 sqrt(k_n/m) |sin(q d/2)|``).

Measured (far end, particle ``N-1`` / contact ``N-2``):
* ``t_arr``   -- crest arrival time: global max of ``|v_{N-1}(t)|`` (parabolic
  refinement).  The velocity is the clean observable for a velocity impulse
  (the displacement carries a ``1/omega`` weighting that biases the crest).
* ``F_peak``  -- peak contact force at the far-end contact ``N-2``.
* ``E_rel``   -- max relative drift of the total mechanical energy.

Analytic reference (independent recomputation, zero hand-copy):
* the exact finite free-free chain normal-mode expansion
  ``v_{N-1}(t) = sum_m A_m phi_m(N-1) cos(omega_m t)`` with
  ``q_m = m pi/(N d)``, ``omega_m = 2 sqrt(k_n/m) |sin(q_m d/2)|``,
  ``phi_m(n) = cos(q_m (n+1/2) d)``, ``A_m = (2/N) sum_n v0(n) phi_m(n)``
  (the ``m = 0`` rigid mode is not a wave and is excluded).  The far-end
  contact force follows from the same modes:
  ``F_{N-2}(t) = k_n sum_m A_m (phi_m(N-1) - phi_m(N-2)) sin(omega_m t)/omega_m``.

Convergence axes:
* ``N`` in [32, 64, 128, 256]  -- the finite-size bias ``c_meas ~ c (1 - 1/N)``
  must shrink monotonically (the R1/R2 root cause).
* ``dt`` in {dt, dt/2, dt/4, dt/10} at ``N = 128`` -- the symplectic-Euler
  integrator error must shrink (confirms the integrator is not the limiter).

Part 2 -- restitution sweep (e = 0.5 / 0.7 / 0.9)
--------------------------------------------------
A unilateral Hertzian chain (``F = k delta^{3/2}``, restitution ``e`` applied
as a momentum-conserving impulse at contact opening) of ``N = 64`` beads is
excited by an impact velocity ``v0`` on particle 0.  Peak force and arrival time at the terminal contact are
graded against step-refined numerical integration of the same finite chain
with opening impulses. The single-contact energy bound and solitary-wave
travel-time estimate remain in the results as historical diagnostics.

Writes results.json with numeric measurements, acceptance checks and a digest.
"""
from __future__ import annotations

from verification.check_terminal_run import check as check_terminal_run

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Any

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.chain_waves import (  # noqa: E402
    crest_arrival_time,
    far_end_velocity,
    finite_chain_modes,
    gaussian_velocity_profile,
    long_wavelength_speed,
    mode_amplitudes,
    particle_mass,
    recommended_dt_1d,
)
from tensordem.granular_chain.chain import ChainConfig, HertzianChain  # noqa: E402
from tensordem.granular_chain.nlsm import (  # noqa: E402
    hertz_stiffness,
    impact_peak_force,
    nesterenko_speed,
)


# --------------------------------------------------------------------------- #
# Part 1: linear chain integration with force + energy tracking
# --------------------------------------------------------------------------- #
def run_linear_chain(
    n: int, *, radius: float, density: float, k_n: float,
    v0: np.ndarray, dt: float, t_end: float,
) -> dict[str, Any]:
    """Integrate the bilateral linear chain (symplectic Euler, same as
    ``tensordem.chain_waves.run_chain_1d``) and return the far-end velocity,
    the far-end contact force and the total mechanical energy traces."""
    mass = particle_mass(radius, density)
    d = 2.0 * radius
    x = np.arange(n, dtype=np.float64) * d
    v = np.asarray(v0, dtype=np.float64).copy()

    steps = int(round(t_end / dt))
    t = 0.0
    t_arr = [0.0]
    v_far = [float(v[-1])]
    f_far = [0.0]
    ke0 = 0.5 * mass * float(np.sum(v ** 2))
    e_tot = [ke0]  # PE = 0 at t=0 (no overlap)

    for _ in range(steps):
        ext = np.diff(x) - d
        f = np.zeros(n, dtype=np.float64)
        f[:-1] += k_n * ext
        f[1:] -= k_n * ext
        acc = f / mass
        v += acc * dt
        x += v * dt
        t += dt
        t_arr.append(t)
        v_far.append(float(v[-1]))
        f_far.append(float(k_n * ((x[-1] - x[-2]) - d)))
        pe = 0.5 * k_n * float(np.sum((np.diff(x) - d) ** 2))
        ke = 0.5 * mass * float(np.sum(v ** 2))
        e_tot.append(ke + pe)
    return {
        "n": n, "dt": dt, "steps": steps, "t_end": t,
        "time": np.asarray(t_arr, dtype=np.float64),
        "v_far": np.asarray(v_far, dtype=np.float64),
        "f_far": np.asarray(f_far, dtype=np.float64),
        "e_tot": np.asarray(e_tot, dtype=np.float64),
        "mass": mass, "spacing": d,
    }


def normal_mode_far_end_force(
    t: np.ndarray, *, n: int, radius: float, density: float,
    k_n: float, v0: np.ndarray,
) -> np.ndarray:
    """Analytic far-end contact force ``F_{N-2}(t)`` from the normal modes.

    ``F_{N-2}(t) = k_n sum_m A_m (phi_m(N-1) - phi_m(N-2)) sin(omega_m t)/omega_m``.
    """
    modes = finite_chain_modes(n, radius=radius, density=density, k_n=k_n)
    A = mode_amplitudes(v0, modes)
    phi = modes["phi"]            # (n-1, n)
    omega = modes["omega_rad_s"]  # (n-1,)
    dphi = phi[:, n - 1] - phi[:, n - 2]  # (n-1,)
    coeff = A * dphi / omega      # (n-1,)
    return k_n * (coeff @ np.sin(np.outer(omega, np.asarray(t, dtype=np.float64))))


def energy_rel_drift(e_tot: np.ndarray) -> float:
    """Max relative drift ``max |E(t) - E(0)| / |E(0)|``."""
    e0 = float(e_tot[0])
    if abs(e0) < 1e-30:
        return float("nan")
    return float(np.max(np.abs(e_tot - e0)) / abs(e0))


def first_peak_time(t: np.ndarray, signal: np.ndarray,
                    threshold_frac: float = 0.05) -> float:
    """First local maximum of ``|signal|`` above ``threshold_frac * max``.

    Used for the Hertzian far-end force (the global max can be a later
    reflection; the first significant peak is the initial wave arrival).
    """
    a = np.abs(signal)
    amax = float(a.max())
    if amax <= 0.0:
        return float("nan")
    thr = threshold_frac * amax
    above = np.nonzero(a > thr)[0]
    if above.size == 0:
        return float("nan")
    i0 = int(above[0])
    for i in range(max(i0, 1), len(a) - 1):
        if a[i] >= a[i - 1] and a[i] >= a[i + 1] and a[i] > thr:
            y0, y1, y2 = a[i - 1], a[i], a[i + 1]
            denom = y0 - 2.0 * y1 + y2
            offset = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
            step = float(t[1] - t[0])
            return float(t[i] + offset * step)
    return float(t[int(np.argmax(a))])


# --------------------------------------------------------------------------- #
# Part 1 driver
# --------------------------------------------------------------------------- #
def part1_convergence(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    p = case["params"]
    radius = float(p["radius"])
    density = float(p["density"])
    k_n = float(p["contact_stiffness_k_n"])
    n_sizes = [int(x) for x in p["part1_convergence_axis_n"]]
    dt_factors = [float(x) for x in p["part1_convergence_axis_dt"]]
    v_imp = float(p["impact_velocity"])
    packet_width = 3.0

    mass = particle_mass(radius, density)
    d = 2.0 * radius
    c_ref = long_wavelength_speed(k_n, mass, d)
    dt_base = recommended_dt_1d(k_n, mass)

    out: dict[str, Any] = {
        "c_ref_m_per_s": c_ref,
        "dt_base_s": dt_base,
        "mass_kg": mass,
        "spacing_m": d,
        "n_sweep": {},
        "dt_sweep": {},
    }

    # --- N sweep (dt = dt_base) ---
    for n in n_sizes:
        travel = (n - 1) * d / c_ref
        t_end = 1.6 * travel
        v0 = gaussian_velocity_profile(n, centre=0.0, width=packet_width,
                                       amplitude=v_imp)
        sim = run_linear_chain(n, radius=radius, density=density, k_n=k_n,
                               v0=v0, dt=dt_base, t_end=t_end)
        t_arr = crest_arrival_time(sim["time"], sim["v_far"])
        c_meas = (n - 1) * d / t_arr
        f_peak = float(np.max(np.abs(sim["f_far"])))
        e_rel = energy_rel_drift(sim["e_tot"])

        # analytic reference (normal modes) on a fine grid
        t_grid = np.linspace(0.0, t_end, 40000, dtype=np.float64)
        v_ref = far_end_velocity(t_grid, n=n, radius=radius, density=density,
                                 k_n=k_n, v0=v0)
        t_arr_ref = crest_arrival_time(t_grid, v_ref)
        f_ref = normal_mode_far_end_force(t_grid, n=n, radius=radius,
                                          density=density, k_n=k_n, v0=v0)
        f_peak_ref = float(np.max(np.abs(f_ref)))

        out["n_sweep"][str(n)] = {
            "n_particles": n,
            "travel_time_s": travel,
            "t_end_s": t_end,
            "steps": sim["steps"],
            "t_arrival_s": t_arr,
            "t_arrival_ref_s": t_arr_ref,
            "rel_err_t_arrival": abs(t_arr - t_arr_ref) / abs(t_arr_ref),
            "measured_speed_m_per_s": c_meas,
            "rel_err_speed": abs(c_meas - c_ref) / abs(c_ref),
            "peak_force_N": f_peak,
            "peak_force_ref_N": f_peak_ref,
            "rel_err_peak_force": abs(f_peak - f_peak_ref) / abs(f_peak_ref),
            "energy_rel_drift": e_rel,
            "arrival_ratio_ref_over_meas": t_arr_ref / t_arr if t_arr > 0 else float("nan"),
        }

    # --- dt sweep (N = 128) ---
    n_dt = 128
    travel = (n_dt - 1) * d / c_ref
    t_end = 1.6 * travel
    v0 = gaussian_velocity_profile(n_dt, centre=0.0, width=packet_width,
                                   amplitude=v_imp)
    t_grid = np.linspace(0.0, t_end, 40000, dtype=np.float64)
    v_ref = far_end_velocity(t_grid, n=n_dt, radius=radius, density=density,
                             k_n=k_n, v0=v0)
    t_arr_ref = crest_arrival_time(t_grid, v_ref)
    f_ref = normal_mode_far_end_force(t_grid, n=n_dt, radius=radius,
                                       density=density, k_n=k_n, v0=v0)
    f_peak_ref = float(np.max(np.abs(f_ref)))

    for fac in dt_factors:
        dt = dt_base * fac
        sim = run_linear_chain(n_dt, radius=radius, density=density, k_n=k_n,
                               v0=v0, dt=dt, t_end=t_end)
        t_arr = crest_arrival_time(sim["time"], sim["v_far"])
        c_meas = (n_dt - 1) * d / t_arr
        f_peak = float(np.max(np.abs(sim["f_far"])))
        e_rel = energy_rel_drift(sim["e_tot"])
        out["dt_sweep"][f"dt_x{fac}"] = {
            "dt_s": dt,
            "steps": sim["steps"],
            "t_arrival_s": t_arr,
            "t_arrival_ref_s": t_arr_ref,
            "rel_err_t_arrival": abs(t_arr - t_arr_ref) / abs(t_arr_ref),
            "measured_speed_m_per_s": c_meas,
            "rel_err_speed": abs(c_meas - c_ref) / abs(c_ref),
            "peak_force_N": f_peak,
            "peak_force_ref_N": f_peak_ref,
            "rel_err_peak_force": abs(f_peak - f_peak_ref) / abs(f_peak_ref),
            "energy_rel_drift": e_rel,
        }
    return out


# --------------------------------------------------------------------------- #
# Part 2 driver
# --------------------------------------------------------------------------- #
def part2_restitution(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    p = case["params"]
    radius = float(p["radius"])
    density = float(p["density"])
    e_star = float(p["young_modulus"]) / (2.0 * (1.0 - float(p["poisson_ratio"]) ** 2))
    e_axis = [float(x) for x in p["part2_restitution_axis"]]
    n = int(p["part2_n_particles"])
    v0 = float(p["impact_velocity"])

    k = hertz_stiffness(radius, radius, e_star)
    a = 2.0 * radius
    mass = particle_mass(radius, density)

    # analytic reference (Nesterenko), independent of e
    f_m = impact_peak_force(v0, k, a, mass)
    v_s = nesterenko_speed(f_m, k, a, mass)
    t_arr_ref = (n - 1) * a / v_s

    out: dict[str, Any] = {
        "n_particles": n,
        "hertz_k": k,
        "spacing_m": a,
        "mass_kg": mass,
        "reference_scope": (
            "Assigning all incident kinetic energy to one elastic contact gives "
            "an upper bound on contact force in a passive chain. Terminal force "
            "and arrival time require an independent propagation reference."
        ),
        "nesterenko": {
            "peak_force_N": f_m,
            "wave_speed_m_per_s": v_s,
            "t_arrival_ref_s": t_arr_ref,
        },
        "sweep": {},
    }

    for e in e_axis:
        cfg = ChainConfig(
            n=n, radius=radius, density=density,
            young_modulus=float(p["young_modulus"]),
            poisson_ratio=float(p["poisson_ratio"]),
            restitution=e,
            impact_velocity=v0,
            pin_ends=False,
            linear_contact=False,
            dt_factor=0.01,
            seed=0,
        )
        chain = HertzianChain(cfg)
        rec = chain.run(monitor_contacts=[n - 2], energy_stride=5)
        # far-end contact is index n-2 (between beads n-2 and n-1)
        f_peak = float(rec["peak_force"][n - 2])
        # first significant peak from the monitor history (initial arrival)
        mon = rec["monitor_histories"][n - 2]
        t_mon = np.asarray([row[0] for row in mon], dtype=float)
        f_mon = np.asarray([row[1] for row in mon], dtype=float)
        t_arr = first_peak_time(t_mon, f_mon)
        peak_index = int(np.argmin(np.abs(t_mon - t_arr)))
        first_peak_force = float(f_mon[peak_index])
        # energy loss from the ledger
        e_hist = np.asarray(rec["energy"]["total"], dtype=float)
        e0 = float(rec["energy"]["e0"])
        e_loss = float(e0 - e_hist.min()) if e0 > 0 else float("nan")
        e_loss_frac = e_loss / abs(e0) if abs(e0) > 1e-30 else float("nan")

        out["sweep"][f"e_{e}"] = {
            "restitution": e,
            "dt_s": float(rec["dt"]),
            "n_steps": int(rec["n_steps"]),
            "t_arrival_s": t_arr,
            "t_arrival_ref_s": t_arr_ref,
            "rel_err_t_arrival": abs(t_arr - t_arr_ref) / abs(t_arr_ref),
            "peak_force_N": f_peak,
            "first_peak_force_N": first_peak_force,
            "terminal_contact_index": n - 2,
            "peak_force_ref_N": f_m,
            "peak_contact_energy_over_initial": (f_peak / f_m) ** (5.0 / 3.0),
            "rel_err_peak_force": abs(f_peak - f_m) / abs(f_m),
            "energy_loss_frac": e_loss_frac,
            "n_restitution_events": int(rec["n_restitution_events"]),
        }
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default=os.path.join(here, "case.json"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(here), "..", "papers", "artifacts",
        "tensordem-contact-bench", "results.json"))
    ap.add_argument("--require-pass", action="store_true",
                    help="Return exit status 1 after saving a failed benchmark.")
    args = ap.parse_args()

    with open(args.case, "r", encoding="utf-8") as fh:
        case = json.load(fh)

    print("== Part 1: convergence study (linear chain) ==")
    part1 = part1_convergence(case, args)
    for k, v in part1["n_sweep"].items():
        print(f"  N={k:>4}  c_meas={v['measured_speed_m_per_s']:.3f} m/s  "
              f"rel_err_speed={v['rel_err_speed']:.4%}  "
              f"rel_err_t={v['rel_err_t_arrival']:.4%}  "
              f"rel_err_F={v['rel_err_peak_force']:.4%}  "
              f"E_drift={v['energy_rel_drift']:.2e}")
    for k, v in part1["dt_sweep"].items():
        print(f"  {k:>8}  c_meas={v['measured_speed_m_per_s']:.3f} m/s  "
              f"rel_err_speed={v['rel_err_speed']:.4%}  "
              f"rel_err_t={v['rel_err_t_arrival']:.4%}  "
              f"E_drift={v['energy_rel_drift']:.2e}")

    print("== Part 2: restitution sweep (Hertzian chain) ==")
    part2 = part2_restitution(case, args)
    print(f"  Nesterenko ref: F_m={part2['nesterenko']['peak_force_N']:.4f} N  "
          f"v_s={part2['nesterenko']['wave_speed_m_per_s']:.4f} m/s  "
          f"t_arr_ref={part2['nesterenko']['t_arrival_ref_s']:.4e} s")
    for k, v in part2["sweep"].items():
        print(f"  {k:>6}  t_arr={v['t_arrival_s']:.4e} s  "
              f"rel_err_t={v['rel_err_t_arrival']:.4%}  "
              f"F_peak={v['peak_force_N']:.4f} N  "
              f"rel_err_F={v['rel_err_peak_force']:.4%}  "
              f"E_loss={v['energy_loss_frac']:.4%}")

    # --- verdict ---
    tol = case["tolerance"]
    tol_t = float(tol["wave_arrival_time_rel"])
    tol_f = float(tol["peak_stress_rel"])
    tol_e = float(tol["energy_conservation_rel"])

    # Part 1 headline: largest N (most resolved)
    h1 = part1["n_sweep"][str(max(int(k) for k in part1["n_sweep"]))]
    p1_t_ok = h1["rel_err_t_arrival"] <= tol_t
    p1_f_ok = h1["rel_err_peak_force"] <= tol_f
    p1_e_ok = h1["energy_rel_drift"] <= tol_e
    # convergence monotonicity: rel_err_speed must decrease with N
    speeds = [part1["n_sweep"][str(n)]["rel_err_speed"]
              for n in sorted(int(k) for k in part1["n_sweep"])]
    p1_conv_ok = all(speeds[i] >= speeds[i + 1] for i in range(len(speeds) - 1))
    # dt convergence: the refined dt errors must be <= the base dt error
    dt_errs = [part1["dt_sweep"][f"dt_x{f}"]["rel_err_speed"]
               for f in case["params"]["part1_convergence_axis_dt"]]
    p1_dt_ok = all(err <= dt_errs[0] + 1e-12 for err in dt_errs[1:])

    # Finite-chain observations must match the scope of the independent reference.
    try:
        terminal_checks = check_terminal_run({"params": case["params"], "part2_restitution": part2},
                                             force_limit=tol_f, time_limit=tol_t)
    except ValueError as exc:
        terminal_checks = []
        part2["reference_unavailable"] = str(exc)
    part2["terminal_checks"] = terminal_checks
    p2_ok = bool(terminal_checks) and all(row["passed"] for row in terminal_checks)

    verdict = "PASS" if (p1_t_ok and p1_f_ok and p1_e_ok and p1_conv_ok
                         and p1_dt_ok and p2_ok) else "FAIL"

    results: dict[str, Any] = {
        "case": case["code"],
        "title": case["title"],
        "params": case["params"],
        "tolerance": tol,
        "part1_convergence": part1,
        "part2_restitution": part2,
        "verdict_detail": {
            "part1_headline_N": h1["n_particles"],
            "part1_t_ok": p1_t_ok,
            "part1_f_ok": p1_f_ok,
            "part1_e_ok": p1_e_ok,
            "part1_convergence_monotonic": p1_conv_ok,
            "part1_dt_converged": p1_dt_ok,
            "part2_all_ok": p2_ok,
        },
        "verdict": verdict,
    }

    # sha256 of the numeric payload (everything except the hash field itself)
    payload = {k: v for k, v in results.items() if k != "sha256"}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    results["sha256"] = hashlib.sha256(blob.encode()).hexdigest()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nverdict = {verdict}")
    print(f"out = {args.out}")
    print(f"sha256 = {results['sha256']}")
    return int(args.require_pass and verdict != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
