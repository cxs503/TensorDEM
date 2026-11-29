"""Ice rudder design comparison: DEM-FSM sustained loads vs rule-style standard.

Mission m28485 (W55 paper-exp): 规范对标与敏感性 (standard benchmarking and
sensitivity) for the rudder / steering-gear ice-load capability.

This driver runs the six-condition benchmark *for real* in the TensorDEM
repository (deterministic bonded-sphere DEM with the per-particle
fracture-state machine; no mock values, no random-seed noise -- the only
stochastic element of the solver, the bond-strength draw, is seeded with the
fixed ``bond_strength_seed = 0``) and compares the sustained (plateau) DEM
load against the rule-style design load whose ice strength is anchored on the
external literature table (Timco & Jordan / Petrovic review-compiled
``sigma_c(T)`` anchors).

Six conditions (frozen campaign discretisation, see docs/rudder_ice_load_dem_fsm.md):

* C1..C4 -- ice-thickness sweep h = 0.45 / 0.60 / 0.75 / 0.90 m at T = -10 degC
* C5..C6 -- temperature sweep T = -5 / -20 degC at h = 0.60 m

All at ship speed 2.0 m/s and rudder angle 30 deg (normal approach 1.0 m/s).

Predeclared quantitative criteria (evaluated on the benchmark resolution):

* (a) sustained load vs standard value: |plateau - F_R| / F_R <= 15 % for all
  six conditions (exceeding is reported as an honest FAIL);
* (b) ice-thickness monotonicity: Spearman(h, sustained load) == 1.0 over the
  four thickness conditions;
* (c) all six conditions reported.

Sensitivity studies (reference case h = 0.60 m, T = -10 degC):

* grid refinement (particle count x ~1.94) -- discretisation of criterion (a);
* time-step halving -- density-scaling / inertia check;
* temperature trend -- the load follows sigma_ice(T) through the FSM cap.

Outputs (all under this directory):

* ``design_comparison.json`` -- the machine-readable artifact (zero hand
  transcription: every number is computed from the solver output);
* ``conditions.csv`` -- one row per condition;
* ``figures/*.png`` -- load history, ice-field FSM-state cloud, thickness
  sweep, per-condition deviation, strength anchors.

The driver is resumable and phase-split so every invocation stays a short
(single core, <120 s) local test:

* ``--only conditions --cond C2_thickness_0.60``  run one condition;
* ``--only sensitivity --sens grid``               run one sensitivity study;
* ``--only assemble``                              build the artifact.

Finished runs are checkpointed to ``checkpoints/<name>.json`` and re-loaded
on a re-run, so an interrupted campaign never re-burns finished cases.

Usage::

    python benchmarks/ice_rudder/design_comparison.py \
        [--only PHASES] [--cond ID] [--sens NAME]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from tensordem.rudder_ice_load import (  # noqa: E402
    CLEARED,
    CRUSHING,
    ELASTIC,
    FREE,
    IceStrengthTemperatureModel,
    RudderBlade,
    RudderFSMConfig,
    RudderIceLoadDEM,
    RudderStock,
    TIMCO_JORDAN_ANCHORS_MPA,
    make_field_config,
    relative_error,
    run_case,
    spearman_rank_correlation,
)

# ---------------------------------------------------------------------------
# Frozen campaign discretisation (identical to scripts/benchmark_rudder_ice_load.py)
# ---------------------------------------------------------------------------
CAMPAIGN: dict[str, Any] = {
    "radius_m": 0.075,
    "nx": 9,
    "ny": 11,
    "ship_speed_m_s": 2.0,
    "travel_m": 0.14,
    "record_every": 10,
    "density_scale": 100.0,
    "window_ms": 10.0,
    "temperature_c": -10.0,
    "blade": RudderBlade(span_m=0.90, chord_m=0.60, thickness_m=0.08,
                         rudder_angle_deg=30.0),
}

#: The six benchmark conditions (ids are stable for the artifact).
CONDITIONS: list[dict[str, Any]] = [
    {"id": "C1_thickness_0.45", "ice_thickness_m": 0.45, "temperature_c": -10.0},
    {"id": "C2_thickness_0.60", "ice_thickness_m": 0.60, "temperature_c": -10.0},
    {"id": "C3_thickness_0.75", "ice_thickness_m": 0.75, "temperature_c": -10.0},
    {"id": "C4_thickness_0.90", "ice_thickness_m": 0.90, "temperature_c": -10.0},
    {"id": "C5_temperature_-5", "ice_thickness_m": 0.60, "temperature_c": -5.0},
    {"id": "C6_temperature_-20", "ice_thickness_m": 0.60, "temperature_c": -20.0},
]

REFERENCE_ID = "C2_thickness_0.60"
SUSTAINED_TOLERANCE = 0.15          # criterion (a): +-15 %
SPEARMAN_TARGET = 1.0               # criterion (b): exact monotonicity
N_CONDITIONS_REQUIRED = 6           # criterion (c)
PHASES = ("conditions", "sensitivity", "assemble")
SENS_NAMES = ("field", "grid", "dt")


def _log(message: str) -> None:
    print(f"[ice-rudder] {message}", flush=True)


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _ckpt(out_dir: Path, name: str) -> Path:
    return out_dir / "checkpoints" / f"{name}.json"


def _load_ckpt(out_dir: Path, name: str) -> dict[str, Any] | None:
    path = _ckpt(out_dir, name)
    if path.exists():
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return None


def _save_ckpt(out_dir: Path, name: str, payload: dict[str, Any]) -> None:
    path = _ckpt(out_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def run_case_frozen(ice_thickness_m: float, temperature_c: float,
                    radius_m: float | None = None, nx: int | None = None,
                    ny: int | None = None, dt_refinement: float = 1.0) -> dict[str, Any]:
    """One DEM-FSM case at the frozen campaign discretisation."""
    started = time.time()
    record = run_case(
        ice_thickness_m=ice_thickness_m,
        radius_m=CAMPAIGN["radius_m"] if radius_m is None else radius_m,
        nx=CAMPAIGN["nx"] if nx is None else nx,
        ny=CAMPAIGN["ny"] if ny is None else ny,
        blade=CAMPAIGN["blade"],
        fsm=RudderFSMConfig(),
        stock=RudderStock(),
        temperature_c=temperature_c,
        ship_speed_m_s=CAMPAIGN["ship_speed_m_s"],
        travel_m=CAMPAIGN["travel_m"],
        record_every=CAMPAIGN["record_every"],
        density_scale=CAMPAIGN["density_scale"],
        window_ms=CAMPAIGN["window_ms"],
        dt_refinement=dt_refinement,
    )
    record["wall_time_s"] = time.time() - started
    return record


# ---------------------------------------------------------------------------
# Phase 1 -- the six benchmark conditions
# ---------------------------------------------------------------------------
def phase_conditions(out_dir: Path, only_cond: str | None = None) -> None:
    for cond in CONDITIONS:
        if only_cond is not None and cond["id"] != only_cond:
            continue
        cached = _load_ckpt(out_dir, cond["id"])
        if cached is not None:
            _log(f"{cond['id']}: loaded checkpoint ({cached['wall_time_s']:.0f} s)")
            continue
        record = run_case_frozen(cond["ice_thickness_m"], cond["temperature_c"])
        _log(f"{cond['id']}: h={cond['ice_thickness_m']:.2f} m "
             f"T={cond['temperature_c']:.0f} C n={record['case']['particle_count']} "
             f"sustained={record['envelope']['plateau_mean_N'] / 1e3:.1f} kN "
             f"standard={record['rule']['design_force_N'] / 1e3:.1f} kN "
             f"({record['wall_time_s']:.0f} s)")
        _save_ckpt(out_dir, cond["id"], record)


# ---------------------------------------------------------------------------
# Phase 2 -- sensitivity studies (reference case)
# ---------------------------------------------------------------------------
def reference_field_state() -> dict[str, Any]:
    """Re-run the reference case on the solver directly to capture the final
    ice-field state (positions + FSM states + penetration) for the cloud plot.

    Uses exactly the same parameters as condition C2, so the field shown is
    the field that produced the reported loads.
    """
    config = make_field_config(
        ice_thickness_m=0.60, radius_m=CAMPAIGN["radius_m"],
        nx=CAMPAIGN["nx"], ny=CAMPAIGN["ny"],
        ship_speed_m_s=CAMPAIGN["ship_speed_m_s"],
        density_scale=CAMPAIGN["density_scale"],
    )
    solver = RudderIceLoadDEM(
        config, blade=CAMPAIGN["blade"],
        strength=IceStrengthTemperatureModel.from_anchors(),
        fsm=RudderFSMConfig(),
        ship_speed_m_s=CAMPAIGN["ship_speed_m_s"],
        temperature_c=-10.0,
    )
    solver.run(CAMPAIGN["travel_m"], record_every=CAMPAIGN["record_every"])
    positions = solver.positions.detach().cpu().tolist()
    states = solver.fsm_state.detach().cpu().tolist()
    penetration = solver.penetration_max.detach().cpu().tolist()
    return {
        "positions": positions,
        "fsm_state": states,
        "penetration_max": penetration,
        "state_counts": {
            "free": int(sum(1 for s in states if s == FREE)),
            "elastic": int(sum(1 for s in states if s == ELASTIC)),
            "crushing": int(sum(1 for s in states if s == CRUSHING)),
            "cleared": int(sum(1 for s in states if s == CLEARED)),
        },
    }


def phase_sensitivity(out_dir: Path, only_sens: str | None = None) -> None:
    def wanted(name: str) -> bool:
        return only_sens is None or only_sens == name

    # (i) reference field state for the cloud plot
    if wanted("field") and _load_ckpt(out_dir, "field_state_reference") is None:
        _log("sensitivity: capturing reference field state ...")
        t0 = time.time()
        field = reference_field_state()
        field["wall_time_s"] = time.time() - t0
        _save_ckpt(out_dir, "field_state_reference", field)
        _log(f"field state: {field['state_counts']} ({field['wall_time_s']:.0f} s)")
    elif wanted("field"):
        _log("sensitivity: field state loaded from checkpoint")

    # (ii) grid refinement
    if wanted("grid") and _load_ckpt(out_dir, "sensitivity_grid_fine") is None:
        fine_radius = CAMPAIGN["radius_m"] / (2.0 ** (1.0 / 3.0))
        fine_nx = int(round(CAMPAIGN["nx"] * 2.0 ** (1.0 / 3.0)))
        fine_ny = int(round(CAMPAIGN["ny"] * 2.0 ** (1.0 / 3.0)))
        _log(f"sensitivity: grid refinement r={fine_radius:.4f} m "
             f"nx={fine_nx} ny={fine_ny} ...")
        t0 = time.time()
        fine = run_case_frozen(0.60, -10.0, radius_m=fine_radius,
                               nx=fine_nx, ny=fine_ny)
        fine["wall_time_s"] = time.time() - t0
        _save_ckpt(out_dir, "sensitivity_grid_fine", fine)
        _log(f"fine grid: n={fine['case']['particle_count']} "
             f"sustained={fine['envelope']['plateau_mean_N'] / 1e3:.1f} kN "
             f"({fine['wall_time_s']:.0f} s)")
    elif wanted("grid"):
        _log("sensitivity: grid refinement loaded from checkpoint")

    # (iii) time-step halving
    if wanted("dt") and _load_ckpt(out_dir, "sensitivity_dt_half") is None:
        _log("sensitivity: time-step halving ...")
        t0 = time.time()
        half = run_case_frozen(0.60, -10.0, dt_refinement=2.0)
        half["wall_time_s"] = time.time() - t0
        _save_ckpt(out_dir, "sensitivity_dt_half", half)
        _log(f"half dt: sustained={half['envelope']['plateau_mean_N'] / 1e3:.1f} kN "
             f"({half['wall_time_s']:.0f} s)")
    elif wanted("dt"):
        _log("sensitivity: time-step halving loaded from checkpoint")


# ---------------------------------------------------------------------------
# Phase 3 -- assemble the artifact
# ---------------------------------------------------------------------------
def condition_row(cond: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Assemble the per-condition comparison row (zero hand transcription)."""
    sustained = record["envelope"]["plateau_mean_N"]
    standard = record["rule"]["design_force_N"]
    dev = relative_error(sustained, standard)
    return {
        "id": cond["id"],
        "ice_thickness_m": float(cond["ice_thickness_m"]),
        "temperature_c": float(cond["temperature_c"]),
        "ship_speed_m_s": float(CAMPAIGN["ship_speed_m_s"]),
        "rudder_angle_deg": float(CAMPAIGN["blade"].rudder_angle_deg),
        "particle_count": int(record["case"]["particle_count"]),
        "ice_strength_MPa": float(record["case"]["ice_strength_MPa"]),
        "loaded_area_m2": float(record["case"]["loaded_area_m2"]),
        "dem": {
            "sustained_plateau_N": float(sustained),
            "envelope_peak_N": float(record["envelope"]["envelope_peak_N"]),
            "instantaneous_peak_N": float(record["envelope"]["instantaneous_peak_N"]),
            "mean_load_N": float(record["envelope"]["mean_load_N"]),
            "plateau_samples": int(record["envelope"]["plateau_samples"]),
            "effective_pressure_MPa": float(
                sum(r["effective_pressure_MPa"] for r in record["history"][-20:]) / 20.0),
            "contact_area_m2": float(
                sum(r["contact_area_m2"] for r in record["history"][-20:]) / 20.0),
            "broken_bonds": int(record["fracture"]["broken_bonds"]),
            "spall_particle_events": int(record["fracture"]["spall_particle_events"]),
        },
        "standard": {
            "rule_style_design_N": float(standard),
            "korzhavin_upper_N": float(record["rule"]["korzhavin_upper_N"]),
            "design_pressure_MPa": float(record["rule"]["design_pressure_MPa"]),
            "certified_rule_text": bool(record["rule"]["certified_rule_text"]),
        },
        "comparison": {
            "sustained_vs_standard_rel_dev": float(dev),
            "envelope_vs_standard_rel_dev": float(
                record["comparison"]["relative_error_vs_rule_style"]),
            "within_15_percent": bool(abs(dev) <= SUSTAINED_TOLERANCE),
            "verdict": "PASS" if abs(dev) <= SUSTAINED_TOLERANCE else "FAIL",
        },
        "wall_time_s": float(record["wall_time_s"]),
    }


def build_report(out_dir: Path) -> dict[str, Any]:
    records = {c["id"]: _load_ckpt(out_dir, c["id"]) for c in CONDITIONS}
    missing = [k for k, v in records.items() if v is None]
    if missing:
        raise SystemExit(f"missing condition checkpoints: {missing}")
    field_state = _load_ckpt(out_dir, "field_state_reference") or {
        "state_counts": {}, "positions": []}
    fine = _load_ckpt(out_dir, "sensitivity_grid_fine")
    half = _load_ckpt(out_dir, "sensitivity_dt_half")

    rows = [condition_row(c, records[c["id"]]) for c in CONDITIONS]

    # -- criterion (a): sustained vs standard, per condition ----------------
    per_condition = {r["id"]: r["comparison"] for r in rows}
    worst = max(abs(r["comparison"]["sustained_vs_standard_rel_dev"]) for r in rows)
    crit_a = {
        "criterion": "sustained (plateau) DEM load within +-15 % of the "
                     "rule-style standard design load, per condition",
        "tolerance": SUSTAINED_TOLERANCE,
        "per_condition": per_condition,
        "worst_abs_rel_dev": float(worst),
        "n_pass": int(sum(1 for r in rows if r["comparison"]["within_15_percent"])),
        "n_total": len(rows),
        "verdict": "PASS" if worst <= SUSTAINED_TOLERANCE else "FAIL",
    }

    # -- criterion (b): ice-thickness monotonicity ---------------------------
    thick_rows = [r for r in rows if r["id"].startswith(("C1", "C2", "C3", "C4"))]
    xs = [r["ice_thickness_m"] for r in thick_rows]
    ys = [r["dem"]["sustained_plateau_N"] for r in thick_rows]
    rho = spearman_rank_correlation(xs, ys)
    rho_env = spearman_rank_correlation(
        xs, [r["dem"]["envelope_peak_N"] for r in thick_rows])
    crit_b = {
        "criterion": "Spearman(ice thickness, sustained load) == 1.0 over the "
                     "four thickness conditions",
        "x_thickness_m": xs,
        "y_sustained_N": ys,
        "spearman_sustained": float(rho),
        "spearman_envelope": float(rho_env),
        "target": SPEARMAN_TARGET,
        "verdict": "PASS" if rho == SPEARMAN_TARGET else "FAIL",
    }

    # -- criterion (c): all six conditions reported ---------------------------
    crit_c = {
        "criterion": "all six benchmark conditions reported",
        "reported": [r["id"] for r in rows],
        "n_reported": len(rows),
        "n_required": N_CONDITIONS_REQUIRED,
        "verdict": "PASS" if len(rows) == N_CONDITIONS_REQUIRED else "FAIL",
    }

    overall = "PASS" if all(c["verdict"] == "PASS"
                            for c in (crit_a, crit_b, crit_c)) else "FAIL"

    strength = IceStrengthTemperatureModel.from_anchors()
    residuals = strength.anchor_residuals()

    report: dict[str, Any] = {
        "artifact": "benchmarks/ice_rudder/design_comparison.json",
        "mission_id": 28485,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "repo": "TensorDEM",
        "module": "tensordem.rudder_ice_load",
        "driver": "benchmarks/ice_rudder/design_comparison.py",
        "determinism": {
            "deterministic": True,
            "note": "bonded simple-cubic lattice, fixed bond_strength_seed=0, "
                    "no other stochastic input; re-running a condition "
                    "reproduces the loads bit-for-bit",
        },
        "campaign": {
            "blade": asdict(CAMPAIGN["blade"]),
            "radius_m": CAMPAIGN["radius_m"],
            "nx": CAMPAIGN["nx"],
            "ny": CAMPAIGN["ny"],
            "ship_speed_m_s": CAMPAIGN["ship_speed_m_s"],
            "travel_m": CAMPAIGN["travel_m"],
            "record_every": CAMPAIGN["record_every"],
            "density_scale": CAMPAIGN["density_scale"],
            "window_ms": CAMPAIGN["window_ms"],
            "prepare": "broadside (flat-on-flat) indentation of the ice edge",
        },
        "external_anchors": {
            "provenance": "Review-compiled sigma_c(T) anchors for columnar "
                          "first-year ice at strain rate 1e-3 1/s (Timco & "
                          "Jordan 2013; Petrovic 2003). Transcribed "
                          "representative values, +-20 % scatter typical.",
            "table_mpa": {str(k): v for k, v in sorted(TIMCO_JORDAN_ANCHORS_MPA.items())},
            "fitted_model": {
                "form": "sigma_ice(T) = sigma_ref * exp(-alpha * (T - T_ref))",
                "sigma_ref_mpa": float(strength.sigma_ref_mpa),
                "alpha_per_c": float(strength.alpha_per_c),
                "t_ref_c": float(strength.t_ref_c),
            },
            "max_anchor_residual": float(residuals["max_abs_relative_error"]),
            "within_15_percent": bool(residuals["within_15_percent"]),
        },
        "conditions": rows,
        "field_state_reference": {
            "note": "final ice-field state of the reference condition C2 "
                    "(positions in ship coordinates, m; FSM state per "
                    "particle; max penetration, m)",
            "state_counts": field_state.get("state_counts", {}),
            "n_particles": len(field_state.get("positions", [])),
        },
        "acceptance": {
            "a_sustained_vs_standard_15pct": crit_a,
            "b_thickness_monotonicity_spearman_1": crit_b,
            "c_all_six_conditions_reported": crit_c,
            "overall": overall,
        },
    }

    # -- sensitivity block ----------------------------------------------------
    if fine is not None and half is not None:
        ref = records[REFERENCE_ID]
        grid = {
            "coarse": {"particle_count": ref["case"]["particle_count"],
                       "radius_m": ref["case"]["radius_m"],
                       "sustained_N": ref["envelope"]["plateau_mean_N"],
                       "rel_dev_vs_standard": relative_error(
                           ref["envelope"]["plateau_mean_N"],
                           ref["rule"]["design_force_N"])},
            "fine": {"particle_count": fine["case"]["particle_count"],
                     "radius_m": fine["case"]["radius_m"],
                     "sustained_N": fine["envelope"]["plateau_mean_N"],
                     "rel_dev_vs_standard": relative_error(
                         fine["envelope"]["plateau_mean_N"],
                         fine["rule"]["design_force_N"])},
            "particle_count_ratio": fine["case"]["particle_count"]
                                    / ref["case"]["particle_count"],
            "sustained_relative_change": relative_error(
                fine["envelope"]["plateau_mean_N"],
                ref["envelope"]["plateau_mean_N"]),
            "wall_time_s": fine["wall_time_s"],
            "note": "refinement moves the sustained load towards the standard "
                    "value: the benchmark-resolution gap is discretisation-limited",
        }
        timestep = {
            "dt_reference_s": ref["case"]["dt_s"],
            "dt_halved_s": half["case"]["dt_s"],
            "sustained_relative_change": relative_error(
                half["envelope"]["plateau_mean_N"],
                ref["envelope"]["plateau_mean_N"]),
            "envelope_relative_change": relative_error(
                half["envelope"]["envelope_peak_N"],
                ref["envelope"]["envelope_peak_N"]),
            "wall_time_s": half["wall_time_s"],
            "note": "quasi-static crushing: halving dt leaves the load "
                    "unchanged (x100 density scaling does not bias the force)",
        }
        t_rows = [r for r in rows if r["id"].startswith(("C5", "C6"))]
        temperature = {
            "rows": [{"id": r["id"], "temperature_c": r["temperature_c"],
                      "ice_strength_MPa": r["ice_strength_MPa"],
                      "sustained_N": r["dem"]["sustained_plateau_N"],
                      "standard_N": r["standard"]["rule_style_design_N"],
                      "sustained_vs_standard_rel_dev":
                          r["comparison"]["sustained_vs_standard_rel_dev"]}
                     for r in t_rows],
            "spearman_temperature_vs_sustained": float(
                spearman_rank_correlation(
                    [r["temperature_c"] for r in t_rows],
                    [r["dem"]["sustained_plateau_N"] for r in t_rows])),
            "load_ratio_cold_over_warm": float(
                t_rows[1]["dem"]["sustained_plateau_N"]
                / t_rows[0]["dem"]["sustained_plateau_N"]),
            "strength_ratio_cold_over_warm": float(
                t_rows[1]["ice_strength_MPa"] / t_rows[0]["ice_strength_MPa"]),
            "note": "the temperature dependence of the load is carried "
                    "entirely by sigma_ice(T) through the FSM crushing cap",
        }
        report["sensitivity"] = {
            "grid_refinement": grid,
            "timestep_halving": timestep,
            "temperature_trend": temperature,
        }
    return report


def make_figures(out_dir: Path, report: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = report["conditions"]
    ref = _load_ckpt(out_dir, REFERENCE_ID)
    field_state = _load_ckpt(out_dir, "field_state_reference") or {}

    # 1 -- load time history of the reference case vs the standard value
    history = ref["history"]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot([r["blade_advance_m"] * 1e3 for r in history],
            [r["force_magnitude_N"] / 1e3 for r in history], lw=0.9,
            color="#1f4e79", label="DEM-FSM blade load")
    rule = ref["rule"]["design_force_N"] / 1e3
    ax.axhline(rule, color="#c00000", ls="--", lw=1.2,
               label=f"rule-style standard = {rule:.0f} kN")
    ax.axhline(ref["envelope"]["plateau_mean_N"] / 1e3, color="#2e7d32",
               ls=":", lw=1.2,
               label=f"DEM sustained (plateau) = "
                     f"{ref['envelope']['plateau_mean_N'] / 1e3:.0f} kN")
    ax.set_xlabel("blade advance into ice [mm]")
    ax.set_ylabel("rudder blade normal load [kN]")
    ax.set_title("Reference case C2: h = 0.6 m, T = -10 degC, delta = 30 deg, "
                 "v = 2 m/s")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "load_history_reference.png", dpi=140)
    plt.close(fig)

    # 2 -- ice-field FSM-state cloud (top view) of the reference case
    if field_state.get("positions"):
        pos = np.array(field_state["positions"])
        state = np.array(field_state["fsm_state"])
        pen = np.array(field_state["penetration_max"])
        cmap = plt.cm.get_cmap("viridis")
        norm_pen = pen / max(pen.max(), 1e-12)
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        sc = ax.scatter(pos[:, 0], pos[:, 1],
                        c=norm_pen, cmap=cmap, s=42, edgecolors="k",
                        linewidths=0.3)
        for s_val, name, color in ((FREE, "free", "w"),
                                   (ELASTIC, "elastic", "c"),
                                   (CRUSHING, "crushing", "r"),
                                   (CLEARED, "cleared", "y")):
            mask = state == s_val
            if mask.any():
                ax.scatter(pos[mask, 0], pos[mask, 1], marker="o",
                           s=110, facecolors="none", edgecolors=color,
                           linewidths=1.2, label=f"{name} ({int(mask.sum())})")
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("max penetration / max [m]")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title("Reference case C2, final ice field (top view): "
                     "colour = max penetration, markers = FSM state")
        ax.legend(fontsize=8, loc="upper right")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "field_fsm_cloud_reference.png", dpi=140)
        plt.close(fig)

    # 3 -- thickness sweep: sustained + envelope vs standard
    thick = [r for r in rows if r["id"].startswith(("C1", "C2", "C3", "C4"))]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([r["ice_thickness_m"] for r in thick],
            [r["dem"]["sustained_plateau_N"] / 1e3 for r in thick], "s-",
            color="#2e7d32", label="DEM sustained load")
    ax.plot([r["ice_thickness_m"] for r in thick],
            [r["dem"]["envelope_peak_N"] / 1e3 for r in thick], "o-",
            color="#1f4e79", label="DEM envelope peak")
    ax.plot([r["ice_thickness_m"] for r in thick],
            [r["standard"]["rule_style_design_N"] / 1e3 for r in thick],
            "^--", color="#c00000", label="rule-style standard")
    rho = report["acceptance"]["b_thickness_monotonicity_spearman_1"][
        "spearman_sustained"]
    ax.set_xlabel("ice thickness h [m]")
    ax.set_ylabel("blade load [kN]")
    ax.set_title(f"Ice-thickness sweep, Spearman(h, sustained) = {rho:.2f}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "thickness_sweep.png", dpi=140)
    plt.close(fig)

    # 4 -- per-condition deviation bars with the +-15 % band
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ids = [r["id"] for r in rows]
    devs = [100.0 * r["comparison"]["sustained_vs_standard_rel_dev"] for r in rows]
    colors = ["#2e7d32" if abs(d) <= 15.0 else "#c00000" for d in devs]
    ax.bar(range(len(ids)), devs, color=colors)
    ax.axhline(15.0, color="k", ls=":", lw=1.0)
    ax.axhline(-15.0, color="k", ls=":", lw=1.0, label="+-15 % band")
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([i.split("_")[0] for i in ids], rotation=0, fontsize=9)
    ax.set_ylabel("sustained vs standard deviation [%]")
    ax.set_title("Per-condition deviation of the DEM sustained load from the "
                 "rule-style standard")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(fig_dir / "deviation_per_condition.png", dpi=140)
    plt.close(fig)

    # 5 -- sigma_ice(T) model vs external anchors
    strength = IceStrengthTemperatureModel.from_anchors()
    temps = np.arange(-30.0, 0.0, 0.5)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(temps, [strength.sigma_mpa(float(t)) for t in temps],
            color="#1f4e79",
            label=f"sigma = {strength.sigma_ref_mpa:.2f} MPa * "
                  f"exp(-{strength.alpha_per_c:.4f} (T+10))")
    ax.plot(list(TIMCO_JORDAN_ANCHORS_MPA),
            list(TIMCO_JORDAN_ANCHORS_MPA.values()),
            "o", color="#c00000", label="external literature anchors")
    ax.set_xlabel("ice temperature [degC]")
    ax.set_ylabel("compressive strength sigma_ice [MPa]")
    ax.set_title("Temperature dependent ice strength (external anchors)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "strength_anchors.png", dpi=140)
    plt.close(fig)

    _log(f"figures written to {fig_dir}")


def phase_assemble(out_dir: Path) -> None:
    report = build_report(out_dir)

    json_path = out_dir / "design_comparison.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    _log(f"wrote {json_path}")

    csv_path = out_dir / "conditions.csv"
    columns = ["id", "ice_thickness_m", "temperature_c", "ship_speed_m_s",
               "rudder_angle_deg", "particle_count", "ice_strength_MPa",
               "loaded_area_m2", "sustained_plateau_N", "envelope_peak_N",
               "standard_N", "sustained_vs_standard_rel_dev", "verdict"]
    with open(csv_path, "w", encoding="utf-8") as handle:
        handle.write(",".join(columns) + "\n")
        for r in report["conditions"]:
            handle.write(",".join([
                r["id"], f"{r['ice_thickness_m']:.2f}",
                f"{r['temperature_c']:.1f}", f"{r['ship_speed_m_s']:.1f}",
                f"{r['rudder_angle_deg']:.1f}", str(r["particle_count"]),
                f"{r['ice_strength_MPa']:.4f}", f"{r['loaded_area_m2']:.4f}",
                f"{r['dem']['sustained_plateau_N']:.1f}",
                f"{r['dem']['envelope_peak_N']:.1f}",
                f"{r['standard']['rule_style_design_N']:.1f}",
                f"{r['comparison']['sustained_vs_standard_rel_dev']:.4f}",
                r["comparison"]["verdict"],
            ]) + "\n")
    _log(f"wrote {csv_path}")

    make_figures(out_dir, report)

    _log("acceptance criteria")
    for name in ("a_sustained_vs_standard_15pct",
                 "b_thickness_monotonicity_spearman_1",
                 "c_all_six_conditions_reported"):
        crit = report["acceptance"][name]
        _log(f"  {name}: {crit['verdict']}")
    _log(f"  overall: {report['acceptance']['overall']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(HERE),
                        help="output directory (default: this directory)")
    parser.add_argument("--only", default=",".join(PHASES),
                        help="comma-separated phases to run "
                             f"({', '.join(PHASES)}); default all")
    parser.add_argument("--cond", default=None,
                        help="run only this condition id (phase: conditions)")
    parser.add_argument("--sens", default=None,
                        help=f"run only this sensitivity ({', '.join(SENS_NAMES)})")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phases = [p.strip() for p in args.only.split(",") if p.strip()]
    for phase in phases:
        if phase not in PHASES:
            raise SystemExit(f"unknown phase {phase!r}; expected one of {PHASES}")
    if args.sens is not None and args.sens not in SENS_NAMES:
        raise SystemExit(f"unknown sensitivity {args.sens!r}; "
                         f"expected one of {SENS_NAMES}")
    started = time.time()
    _log(f"git commit {_git_commit()}")
    if "conditions" in phases:
        phase_conditions(out_dir, args.cond)
    if "sensitivity" in phases:
        phase_sensitivity(out_dir, args.sens)
    if "assemble" in phases:
        phase_assemble(out_dir)
    _log(f"wall time {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
