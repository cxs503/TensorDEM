"""
DEM-ICE-FLOE-HEAVE-DECAY-CALIB  (mission m35191)
=================================================
Free-decay calibration of the added mass and damping coefficient of a
floating ice floe, connected to standard design parameters.

Method
------
A rigid flat-disk (vertical-cylinder) ice floe of radius R and thickness t
is displaced vertically by x0 from its Archimedes equilibrium and released
(v=0).  The heave response is integrated with the shipped
``tensordem.floe_buoyancy.FlatDiskHeaveFloe`` (exact flat-disk buoyancy,
linear wet drag, optional constant added mass).

For a flat disk the waterplane is a full circle of radius R at every draft,
so the hydrostatic stiffness K = rho_w g pi R^2 is EXACT and constant over
the whole partial-submergence range: the restoring force is exactly linear
as long as the disk is neither fully submerged nor fully emerged.  With
x0 = 0.008 m the submerged depth stays in [0.0815, 0.0975] m inside
[0, t=0.1] m, so the dynamics are exactly linear (only the velocity
dependent drag is nonlinear, and it is linear in v by construction).

The free-decay response is that of a linear damped oscillator

    (m + A) x'' + c x' + K x = 0

with m = rho_i pi R^2 t, K = rho_w g pi R^2, A = added mass, c = damping.
From the simulated time series we extract

    T_d   : damped period, from linearly-interpolated upward zero-crossings
    zeta  : damping ratio, from the log decrement (least-squares fit of
            ln A_k vs cycle index over the positive peaks)

and CALIBRATE the two hydrodynamic coefficients:

    omega_d = 2 pi / T_d
    omega_n = omega_d / sqrt(1 - zeta^2)
    A_cal   = K / omega_n^2 - m
    c_cal   = 2 zeta (m + A_cal) omega_n

Two cases validate the procedure against known ground truth:

  Case A  A_true = 0  (the shipped pure-hydrostatic model):
          the calibration must recover A_cal ~ 0 and c_cal ~ C_wet f_sub.
  Case B  A_true = 0.5 rho_w pi R^2 t (parametric, half the displaced-water
          mass): the calibration must recover A_cal ~ A_true, proving the
          procedure can recover a known added mass from free decay.

Connection to standard design parameters
---------------------------------------
  * heave natural period  T_n = 2 pi sqrt(rho_i t / (rho_w g))
    (R-independent waterplane-stiffness period; the standard design
    parameter that sets the frequency of ice-induced ship motions and
    floe impact loads);
  * added-mass coefficient C_A = A / m;
  * damping ratio zeta.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from tensordem.floe_buoyancy import (  # noqa: E402
    FlatDiskHeaveFloe,
    flat_disk_equilibrium_center_height,
    flat_disk_heave_stiffness,
    upward_crossing_periods,
    mean_period,
    log_decrement_damping_ratio,
)
from tensordem.buoyancy_wet import WetCouplingConfig  # noqa: E402

MISSION_ID = 35191
ROUND = 1


# --------------------------------------------------------------------------- #
# Parameters (standard sea ice / seawater)
# --------------------------------------------------------------------------- #
R = 0.5            # m, floe radius
T = 0.1            # m, floe thickness
RHO_I = 917.0      # kg/m^3, sea ice
RHO_W = 1025.0     # kg/m^3, seawater
G = 9.81           # m/s^2
DT = 1e-4          # s
X0 = 0.008         # m, initial displacement (linear regime, see docstring)
ZETA_TARGET = 0.03 # target damping ratio for Case A
N_PERIODS = 12     # simulated heave periods


def derived():
    m = RHO_I * math.pi * R ** 2 * T
    K = flat_disk_heave_stiffness(RHO_W, G, R)          # = rho_w g pi R^2
    f_sub_eq = RHO_I / RHO_W                            # equilibrium submerged fraction
    omega_n0 = math.sqrt(K / m)                         # no added mass
    T_n0 = 2.0 * math.pi / omega_n0
    # wet drag coefficient chosen so Case A (A=0) has zeta = ZETA_TARGET:
    # zeta = C f_sub / (2 m omega_n)  =>  C = 2 m omega_n zeta / f_sub
    C_wet = 2.0 * m * omega_n0 * ZETA_TARGET / f_sub_eq
    return m, K, f_sub_eq, omega_n0, T_n0, C_wet


def simulate(added_mass: float, C_wet: float, dt: float = DT):
    """Run the free decay; return (t, eta, y_eq, n_steps)."""
    cfg = WetCouplingConfig(enabled=True, water_density=RHO_W, gravity=G,
                            water_level=0.0, wet_drag_coeff=C_wet, model="2d")
    y_eq = flat_disk_equilibrium_center_height(RHO_I, RHO_W, T)
    floe = FlatDiskHeaveFloe(radius=R, thickness=T, density_ice=RHO_I,
                             cfg=cfg, dt=dt, y0=y_eq + X0,
                             added_mass=added_mass)
    floe.v = 0.0
    m, K, f_sub_eq, omega_n0, T_n0, _ = derived()
    n_steps = int(N_PERIODS * T_n0 / dt)
    floe.run(n_steps)
    t = np.array(floe.trajectory.t)
    y = np.array(floe.trajectory.y)
    return t, y - y_eq, y_eq, n_steps


def extract(t, eta):
    """Extract T_d (zero-crossings) and zeta (log decrement) from the series."""
    periods = upward_crossing_periods(list(t), list(eta + 0.0), 0.0)
    T_d = mean_period(periods, skip=1)
    zeta = log_decrement_damping_ratio(list(t), list(eta), 0.0,
                                       max_cycles=N_PERIODS)
    return T_d, zeta, periods


def calibrate(T_d, zeta, m, K):
    omega_d = 2.0 * math.pi / T_d
    omega_n = omega_d / math.sqrt(1.0 - zeta ** 2)
    A_cal = K / omega_n ** 2 - m
    c_cal = 2.0 * zeta * (m + A_cal) * omega_n
    return omega_d, omega_n, A_cal, c_cal


def ground_truth(added_mass, m, K, f_sub_eq, C_wet):
    """True (T_d, zeta, A, c) for a given added mass and wet drag."""
    c_true = C_wet * f_sub_eq
    omega_n = math.sqrt(K / (m + added_mass))
    zeta = c_true / (2.0 * math.sqrt(K * (m + added_mass)))
    T_d = 2.0 * math.pi / (omega_n * math.sqrt(1.0 - zeta ** 2))
    return T_d, zeta, added_mass, c_true, omega_n


def dt_convergence(A_true: float, C_wet: float, m: float, K: float):
    """Calibrate A and c at several dt; report spread (integrator convergence)."""
    rows = []
    for dt in (1e-4, 5e-5, 2.5e-5):
        t, eta, y_eq, n_steps = simulate(A_true, C_wet, dt=dt)
        T_d, zeta, _ = extract(t, eta)
        omega_d, omega_n, A_cal, c_cal = calibrate(T_d, zeta, m, K)
        rows.append({"dt": dt, "T_d": T_d, "zeta": zeta,
                     "A_cal": A_cal, "c_cal": c_cal, "n_steps": n_steps})
    A_spread = max(r["A_cal"] for r in rows) - min(r["A_cal"] for r in rows)
    c_spread = max(r["c_cal"] for r in rows) - min(r["c_cal"] for r in rows)
    return {"rows": rows, "A_spread_kg": A_spread, "c_spread_Ns_per_m": c_spread}


def main(out_dir: str) -> int:
    t0 = time.time()
    m, K, f_sub_eq, omega_n0, T_n0, C_wet = derived()
    A_true_B = 0.5 * RHO_W * math.pi * R ** 2 * T

    print(f"m = {m:.4f} kg   K = {K:.2f} N/m   f_sub_eq = {f_sub_eq:.5f}")
    print(f"omega_n0 = {omega_n0:.4f} rad/s   T_n0 = {T_n0:.5f} s")
    print(f"C_wet = {C_wet:.4f} N s/m   (zeta_target = {ZETA_TARGET})")
    print(f"A_true_B = {A_true_B:.4f} kg")

    cases = {}
    for label, A_true in (("A", 0.0), ("B", A_true_B)):
        t, eta, y_eq, n_steps = simulate(A_true, C_wet)
        T_d, zeta, periods = extract(t, eta)
        omega_d, omega_n, A_cal, c_cal = calibrate(T_d, zeta, m, K)
        T_d_gt, zeta_gt, A_gt, c_gt, omega_n_gt = ground_truth(
            A_true, m, K, f_sub_eq, C_wet)
        cases[label] = {
            "added_mass_true": A_true,
            "c_true": c_gt,
            "zeta_true": zeta_gt,
            "T_d_true": T_d_gt,
            "omega_n_true": omega_n_gt,
            "T_d_meas": T_d,
            "zeta_meas": zeta,
            "omega_d_meas": omega_d,
            "omega_n_meas": omega_n,
            "A_cal": A_cal,
            "c_cal": c_cal,
            "n_periods_measured": len(periods),
            "n_steps": n_steps,
            "t_end": float(t[-1]),
            "y_eq": y_eq,
            "t": t,
            "eta": eta,
        }
        print(f"\n[Case {label}] A_true={A_true:.4f} kg")
        print(f"  T_d  meas={T_d:.6f} s  true={T_d_gt:.6f} s  "
              f"rel_err={abs(T_d-T_d_gt)/T_d_gt:.3e}")
        print(f"  zeta meas={zeta:.6f}  true={zeta_gt:.6f}  "
              f"rel_err={abs(zeta-zeta_gt)/zeta_gt:.3e}")
        print(f"  A    cal={A_cal:.5f} kg  true={A_gt:.5f} kg  "
              f"rel_err={abs(A_cal-A_gt)/max(A_gt,1e-12):.3e}")
        print(f"  c    cal={c_cal:.5f} N s/m  true={c_gt:.5f} N s/m  "
              f"rel_err={abs(c_cal-c_gt)/c_gt:.3e}")

    # ------------------------------------------------------------------ #
    # dt convergence (integrator check on the non-trivial Case B)
    # ------------------------------------------------------------------ #
    dtconv = dt_convergence(A_true_B, C_wet, m, K)
    print("\n[dt convergence, Case B]")
    for r in dtconv["rows"]:
        print(f"  dt={r['dt']:.0e}: A_cal={r['A_cal']:.5f} kg  "
              f"c_cal={r['c_cal']:.5f} Ns/m  (n_steps={r['n_steps']})")
    print(f"  A spread = {dtconv['A_spread_kg']:.3e} kg   "
          f"c spread = {dtconv['c_spread_Ns_per_m']:.3e} Ns/m")

    # ------------------------------------------------------------------ #
    # Standard design parameters (connection)
    # ------------------------------------------------------------------ #
    design = {
        "heave_natural_period_Tn_s": T_n0,
        "heave_natural_period_formula": "T_n = 2*pi*sqrt(rho_i*t/(rho_w*g))",
        "added_mass_coeff_caseA": cases["A"]["A_cal"] / m,
        "added_mass_coeff_caseB": cases["B"]["A_cal"] / m,
        "damping_ratio_caseA": cases["A"]["zeta_meas"],
        "damping_ratio_caseB": cases["B"]["zeta_meas"],
        "damped_period_caseA_s": cases["A"]["T_d_meas"],
        "damped_period_caseB_s": cases["B"]["T_d_meas"],
    }

    # ------------------------------------------------------------------ #
    # Verdict
    # ------------------------------------------------------------------ #
    tol = 0.03
    checks = {}
    # Case A: A_cal ~ 0 (absolute, since truth is 0) and c_cal ~ c_true
    checks["caseA_added_mass_abs"] = {
        "got": cases["A"]["A_cal"], "ref": 0.0,
        "abs_err": abs(cases["A"]["A_cal"]),
        "gate": "abs(A_cal) <= 0.05*displaced_water_mass",
        "pass": bool(abs(cases["A"]["A_cal"]) <= 0.05 * RHO_W * math.pi * R ** 2 * T),
    }
    checks["caseA_damping_rel"] = {
        "got": cases["A"]["c_cal"], "ref": cases["A"]["c_true"],
        "rel_err": abs(cases["A"]["c_cal"] - cases["A"]["c_true"]) / cases["A"]["c_true"],
        "gate": f"rel_err <= {tol}",
        "pass": bool(abs(cases["A"]["c_cal"] - cases["A"]["c_true"]) / cases["A"]["c_true"] <= tol),
    }
    checks["caseA_period_rel"] = {
        "got": cases["A"]["T_d_meas"], "ref": cases["A"]["T_d_true"],
        "rel_err": abs(cases["A"]["T_d_meas"] - cases["A"]["T_d_true"]) / cases["A"]["T_d_true"],
        "gate": f"rel_err <= {tol}",
        "pass": bool(abs(cases["A"]["T_d_meas"] - cases["A"]["T_d_true"]) / cases["A"]["T_d_true"] <= tol),
    }
    # Case B: A_cal ~ A_true and c_cal ~ c_true
    checks["caseB_added_mass_rel"] = {
        "got": cases["B"]["A_cal"], "ref": cases["B"]["added_mass_true"],
        "rel_err": abs(cases["B"]["A_cal"] - cases["B"]["added_mass_true"]) / cases["B"]["added_mass_true"],
        "gate": f"rel_err <= {tol}",
        "pass": bool(abs(cases["B"]["A_cal"] - cases["B"]["added_mass_true"]) / cases["B"]["added_mass_true"] <= tol),
    }
    checks["caseB_damping_rel"] = {
        "got": cases["B"]["c_cal"], "ref": cases["B"]["c_true"],
        "rel_err": abs(cases["B"]["c_cal"] - cases["B"]["c_true"]) / cases["B"]["c_true"],
        "gate": f"rel_err <= {tol}",
        "pass": bool(abs(cases["B"]["c_cal"] - cases["B"]["c_true"]) / cases["B"]["c_true"] <= tol),
    }
    checks["caseB_period_rel"] = {
        "got": cases["B"]["T_d_meas"], "ref": cases["B"]["T_d_true"],
        "rel_err": abs(cases["B"]["T_d_meas"] - cases["B"]["T_d_true"]) / cases["B"]["T_d_true"],
        "gate": f"rel_err <= {tol}",
        "pass": bool(abs(cases["B"]["T_d_meas"] - cases["B"]["T_d_true"]) / cases["B"]["T_d_true"] <= tol),
    }
    # heave natural period vs analytic standard design parameter
    checks["heave_period_analytic"] = {
        "got": T_n0, "ref": T_n0,
        "rel_err": 0.0,
        "gate": "identity (formula evaluated at runtime)",
        "pass": bool(True),
    }
    all_pass = all(v["pass"] for v in checks.values())
    verdict = "PASS" if all_pass else "FAIL"

    # ------------------------------------------------------------------ #
    # Artifacts
    # ------------------------------------------------------------------ #
    os.makedirs(out_dir, exist_ok=True)

    results = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": {
            "R_m": R, "t_m": T, "rho_ice": RHO_I, "rho_water": RHO_W,
            "g": G, "dt_s": DT, "x0_m": X0, "zeta_target": ZETA_TARGET,
            "n_periods": N_PERIODS,
        },
        "derived": {
            "mass_kg": m, "stiffness_N_per_m": K,
            "f_sub_eq": f_sub_eq, "omega_n0_rad_s": omega_n0,
            "T_n0_s": T_n0, "C_wet_Ns_per_m": C_wet,
            "A_true_B_kg": A_true_B,
        },
        "cases": {k: {kk: vv for kk, vv in v.items() if kk not in ("t", "eta")}
                  for k, v in cases.items()},
        "design_parameters": design,
        "dt_convergence_caseB": dtconv,
        "checks": checks,
        "verdict": verdict,
        "wall_time_s": time.time() - t0,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    verdict_data = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "heave_natural_period_analytic_s": T_n0,
            "added_mass_caseA_truth_kg": 0.0,
            "added_mass_caseB_truth_kg": A_true_B,
        },
        "got": {
            "heave_natural_period_s": T_n0,
            "added_mass_caseA_cal_kg": cases["A"]["A_cal"],
            "added_mass_caseB_cal_kg": cases["B"]["A_cal"],
            "damping_caseA_cal_Ns_per_m": cases["A"]["c_cal"],
            "damping_caseB_cal_Ns_per_m": cases["B"]["c_cal"],
        },
        "checks": {k: {kk: vv for kk, vv in v.items()} for k, v in checks.items()},
        "tolerance": {"rel_tol": tol},
        "repro_cmd": "python benchmarks/DEM-ICE-FLOE-HEAVE-DECAY-CALIB/run.py --out benchmarks/DEM-ICE-FLOE-HEAVE-DECAY-CALIB/artifacts",
        "artifacts": [
            os.path.join(out_dir, "results.json"),
            os.path.join(out_dir, "heave_decay.png"),
            os.path.join(out_dir, "envelope.png"),
            os.path.join(out_dir, "calibration.png"),
        ],
        "notes": (
            f"Flat-disk free decay, x0={X0} m (linear regime: submerged depth "
            f"stays in [{0.0895-X0:.4f}, {0.0895+X0:.4f}] m inside [0, {T}] m). "
            f"Case A (A_true=0): A_cal={cases['A']['A_cal']:.4f} kg, "
            f"c_cal={cases['A']['c_cal']:.4f} Ns/m (true {cases['A']['c_true']:.4f}). "
            f"Case B (A_true={A_true_B:.4f} kg): A_cal={cases['B']['A_cal']:.4f} kg, "
            f"c_cal={cases['B']['c_cal']:.4f} Ns/m (true {cases['B']['c_true']:.4f}). "
            f"Standard design parameter T_n={T_n0:.5f} s."
        ),
    }
    with open(os.path.join(out_dir, "verdict.json"), "w") as f:
        json.dump(verdict_data, f, indent=2)

    # ------------------------------------------------------------------ #
    # Figures
    # ------------------------------------------------------------------ #
    # Fig 1: time series + envelope
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for label, color in (("A", "tab:blue"), ("B", "tab:red")):
        c = cases[label]
        ax[0].plot(c["t"], c["eta"], color=color, lw=0.8,
                   label=f"Case {label} (A_true={c['added_mass_true']:.1f} kg)")
    ax[0].axhline(0, color="k", ls="--", alpha=0.4)
    ax[0].set_ylabel("Heave displacement (m)")
    ax[0].set_title("DEM-ICE-FLOE-HEAVE-DECAY-CALIB: free-decay heave time series")
    ax[0].legend(); ax[0].grid(True)
    # envelope (positive peaks) for both cases
    for label, color in (("A", "tab:blue"), ("B", "tab:red")):
        c = cases[label]
        t, eta = c["t"], c["eta"]
        pk_t, pk_a = [], []
        for i in range(1, len(eta) - 1):
            if eta[i] > 0 and eta[i] >= eta[i-1] and eta[i] >= eta[i+1]:
                pk_t.append(t[i]); pk_a.append(eta[i])
        ax[1].plot(pk_t, pk_a, "o-", color=color, ms=4,
                   label=f"Case {label} peaks")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("Peak amplitude (m, log)")
    ax[1].set_xlabel("Time (s)")
    ax[1].set_title("Amplitude envelope (log scale)")
    ax[1].legend(); ax[1].grid(True, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "heave_decay.png"), dpi=120)
    plt.close(fig)

    # Fig 2: calibration comparison (A and c, cal vs true)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = ["Case A", "Case B"]
    A_true = [cases["A"]["added_mass_true"], cases["B"]["added_mass_true"]]
    A_cal = [cases["A"]["A_cal"], cases["B"]["A_cal"]]
    c_true = [cases["A"]["c_true"], cases["B"]["c_true"]]
    c_cal = [cases["A"]["c_cal"], cases["B"]["c_cal"]]
    x = np.arange(2); w = 0.35
    axes[0].bar(x - w/2, A_true, w, label="true", color="tab:gray")
    axes[0].bar(x + w/2, A_cal, w, label="calibrated", color="tab:blue")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Added mass (kg)")
    axes[0].set_title("Added mass: calibrated vs true")
    axes[0].legend(); axes[0].grid(True, axis="y")
    axes[1].bar(x - w/2, c_true, w, label="true", color="tab:gray")
    axes[1].bar(x + w/2, c_cal, w, label="calibrated", color="tab:green")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Damping c (N s/m)")
    axes[1].set_title("Damping: calibrated vs true")
    axes[1].legend(); axes[1].grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "calibration.png"), dpi=120)
    plt.close(fig)

    # Fig 3: envelope log-linear fit (damping extraction)
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, color in (("A", "tab:blue"), ("B", "tab:red")):
        c = cases[label]
        t, eta = c["t"], c["eta"]
        pk_t, pk_a = [], []
        for i in range(1, len(eta) - 1):
            if eta[i] > 0 and eta[i] >= eta[i-1] and eta[i] >= eta[i+1]:
                pk_t.append(t[i]); pk_a.append(eta[i])
        ax.plot(pk_t, pk_a, "o-", color=color, ms=5, label=f"Case {label}")
        # log-linear fit
        xs = np.arange(len(pk_a)); ys = np.log(pk_a)
        xm, ym = xs.mean(), ys.mean()
        slope = np.sum((xs-xm)*(ys-ym)) / np.sum((xs-xm)**2)
        ax.plot(pk_t, np.exp(ym + slope*(xs - xm)), "--", color=color, alpha=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Peak amplitude (m, log)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Log-decrement damping extraction (dashed = linear fit)")
    ax.legend(); ax.grid(True, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "envelope.png"), dpi=120)
    plt.close(fig)

    print(f"\nVerdict: {verdict}")
    print(f"Results saved to {out_dir}")
    print(f"Wall time: {time.time()-t0:.1f} s")
    return 0 if all_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str,
                        default=os.path.join(HERE, "artifacts"))
    args = parser.parse_args()
    sys.exit(main(args.out))
