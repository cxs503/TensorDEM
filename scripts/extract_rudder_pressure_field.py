#!/usr/bin/env python3
"""Extract the rudder-surface contact pressure spatial field (mission m35092).

Re-runs the W5-N01 campaign reference case (h = 0.6 m, T = -10 degC,
delta = 30 deg, v = 2 m/s, travel 0.14 m -- the case of report #831) with the
frozen campaign discretisation, captures the per-grain blade contact forces at
every recorded step and maps them onto the blade surfaces:

    p_local,i = |F_i| / A_cell,i          [Pa]
    A_cell,i  = (2r)^2 * w_i              (grain cell footprint on the blade)

Grains are classified by the direction of their contact normal (blade-local
frame: a = face normal, b = chord, z = span):

  * FACE  grains press on the ice-facing surface (|n_a| > 0.9);
  * EDGE  grains press on the chord edge faces (|n_b| > 0.9) and carry
    transverse, self-cancelling force (they do not add to the normal load).

The face field is reported (a) instantaneously at the plateau sample with the
largest normal load, (b) instantaneously at the plateau sample with the most
mixed FSM states (crushing build-up), and (c) time-averaged over the
quasi-steady plateau window, binned on the grain-cell grid.

Closure checks (zero hand-copy, all numbers land in the JSON):
  * vector closure   sum_i F_i  ==  -reaction        (exact by construction)
  * area closure     sum_i A_cell,i (active) == contact_area_m2
  * normal load      face-grain force sum == |reaction[:2]|
  * load             plateau vs rule-style design load (report #831: -18.2 %)

Outputs (all under the repo):
  artifacts/rudder_ice_load/pressure_field_reference.json
  artifacts/rudder_ice_load/pressure_field_grains.csv
  artifacts/rudder_ice_load/fig1_pressure_field_instant.png
  artifacts/rudder_ice_load/fig2_pressure_field_timeavg.png
  artifacts/rudder_ice_load/fig3_chord_profile_vs_rule.png
  artifacts/rudder_ice_load/fig4_load_history.png
  artifacts/rudder_ice_load/fig5_pressure_field_mixed.png
  docs/m35092/data/*.{json,csv}   docs/m35092/figures/*.png   (copies)
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from tensordem.rudder_ice_load import (  # noqa: E402
    IACSF12DesignLoad,
    IceStrengthTemperatureModel,
    RudderBlade,
    RudderFSMConfig,
    RudderIceLoadDEM,
    force_envelope,
    make_field_config,
    relative_error,
)

try:  # FSM state constants (module-private names, integer fallback)
    from tensordem.rudder_ice_load import CLEARED, CRUSHING, ELASTIC, FREE  # noqa: E402
except ImportError:  # pragma: no cover
    FREE, ELASTIC, CRUSHING, CLEARED = 0, 1, 2, 3
STATE_NAMES = {FREE: "FREE", ELASTIC: "ELASTIC", CRUSHING: "CRUSHING", CLEARED: "CLEARED"}

# Frozen campaign discretisation (scripts/benchmark_rudder_ice_load.py, W5-N01).
CAMPAIGN = dict(
    radius_m=0.075, nx=9, ny=11, ship_speed_m_s=2.0, travel_m=0.14,
    record_every=10, density_scale=100.0, window_ms=10.0, temperature_c=-10.0,
)
ICE_THICKNESS_M = 0.6
BLADE = RudderBlade(span_m=0.90, chord_m=0.60, thickness_m=0.08, rudder_angle_deg=30.0)


def capture_snapshot(solver: RudderIceLoadDEM) -> dict:
    """Per-grain blade contact field at the current solver state (read-only)."""
    nodal, reaction, info = solver._blade_contact(update_state=False)
    origin = solver.blade_origin
    rel = solver.positions - origin
    b = rel[:, 0] * solver._cx + rel[:, 1] * solver._cy          # chord coord
    z = rel[:, 2]                                                 # span coord
    weight = (solver._edge_fraction(b, solver._half_c, solver.config.radius)
              * solver._edge_fraction(z, solver._half_s, solver.config.radius))
    footprint = solver.cell_area_m2 * weight
    force = torch.linalg.vector_norm(nodal, dim=1)
    active = force > 0.0
    pressure = torch.where(active, force / footprint.clamp_min(1.0e-30),
                           torch.zeros_like(force))
    # Blade-local normal components (a = face normal, b = chord, z = span).
    n_a = nodal[:, 0] * solver._nx + nodal[:, 1] * solver._ny
    n_b = nodal[:, 0] * solver._cx + nodal[:, 1] * solver._cy
    n_z = nodal[:, 2]
    state = solver.fsm_state
    grains = []
    for i in range(len(force)):
        if not bool(active[i]):
            continue
        f = float(force[i].item())
        grains.append({
            "b_m": float(b[i].item()),
            "z_m": float(z[i].item()),
            "state": STATE_NAMES[int(state[i].item())],
            "force_N": f,
            "footprint_m2": float(footprint[i].item()),
            "pressure_MPa": float(pressure[i].item()) / 1.0e6,
            "n_a": float(n_a[i].item()) / f,
            "n_b": float(n_b[i].item()) / f,
            "n_z": float(n_z[i].item()) / f,
        })
    return {
        "time_s": float(solver.time),
        "blade_advance_m": float(solver.blade_advance_m),
        "normal_force_N": float(torch.linalg.vector_norm(reaction[:2]).item()),
        "n_contact": int(info["n_contact"]),
        "contact_area_m2": float(info["contact_area_m2"]),
        "effective_pressure_MPa": float(info["effective_pressure_MPa"]),
        "n_elastic": int(info["n_elastic"]),
        "n_crushing": int(info["n_crushing"]),
        "n_cleared": int(info["n_cleared"]),
        "vector_closure_rel": float(
            torch.linalg.vector_norm(nodal.sum(dim=0) + reaction).item()
            / max(torch.linalg.vector_norm(reaction).item(), 1.0e-30)),
        "sum_force_magnitude_N": float(force.sum().item()),
        "grains": grains,
    }


def classify(grain: dict) -> str:
    if abs(grain["n_a"]) > 0.9:
        return "FACE"
    if abs(grain["n_b"]) > 0.9:
        return "EDGE_B"
    if abs(grain["n_z"]) > 0.9:
        return "EDGE_Z"
    return "MIXED"


def main() -> None:
    started = time.time()
    strength = IceStrengthTemperatureModel()
    design_load = IACSF12DesignLoad(design_temperature_c=CAMPAIGN["temperature_c"])
    config = make_field_config(
        ice_thickness_m=ICE_THICKNESS_M, radius_m=CAMPAIGN["radius_m"],
        nx=CAMPAIGN["nx"], ny=CAMPAIGN["ny"],
        ship_speed_m_s=CAMPAIGN["ship_speed_m_s"],
        density_scale=CAMPAIGN["density_scale"], dt_refinement=1.0,
    )
    solver = RudderIceLoadDEM(
        config, blade=BLADE, strength=strength, fsm=RudderFSMConfig(),
        ship_speed_m_s=CAMPAIGN["ship_speed_m_s"],
        temperature_c=CAMPAIGN["temperature_c"],
    )
    steps = int(math.ceil(CAMPAIGN["travel_m"] / (CAMPAIGN["ship_speed_m_s"] * solver.dt)))
    print(f"[field] steps={steps} dt={solver.dt:.3e} s particles={len(solver.positions)}",
          flush=True)

    history: list[dict] = []
    snapshots: list[dict] = []
    for k in range(steps):
        solver.step()
        if (k + 1) % CAMPAIGN["record_every"] == 0 or k == steps - 1:
            history.append(solver._record())
            snapshots.append(capture_snapshot(solver))

    # Quasi-steady window + envelope (module definitions, as in the campaign).
    min_advance = solver.initial_gap_m + CAMPAIGN["radius_m"]
    quasi = [row for row in history if row["blade_advance_m"] >= min_advance]
    if len(quasi) < 11:
        quasi = history
    envelope = force_envelope(quasi, window=11, window_ms=CAMPAIGN["window_ms"])
    rule_force = design_load.design_force_N(BLADE, ICE_THICKNESS_M,
                                            CAMPAIGN["ship_speed_m_s"], strength,
                                            temperature_c=CAMPAIGN["temperature_c"])
    loaded_area = float(BLADE.loaded_area_m2(ICE_THICKNESS_M))
    # Rule pressure consistent with the design force (normal-approach-speed rate
    # factor, as used by design_force_N).
    rule_pressure_mpa = rule_force / 1.0e6 / loaded_area
    rule_pressure_fullspeed_mpa = design_load.crush_pressure_pa(
        strength, speed_m_s=CAMPAIGN["ship_speed_m_s"],
        temperature_c=CAMPAIGN["temperature_c"]) / 1.0e6

    # Plateau samples: quasi-steady rows at >= 50 % of the envelope peak.
    threshold = 0.5 * envelope["envelope_peak_N"]
    snap_idx = [i for i, s in enumerate(snapshots)
                if s["blade_advance_m"] >= min_advance
                and s["normal_force_N"] >= threshold]
    assert snap_idx, "no plateau snapshots captured"
    peak_snap_i = max(snap_idx, key=lambda i: snapshots[i]["normal_force_N"])
    # Most mixed FSM state over the WHOLE run (the crushing build-up lives
    # in the start-up transient; the plateau is fully CLEARED).
    mixed_snap_i = max(range(len(snapshots)), key=lambda i: (
        snapshots[i]["n_elastic"] + snapshots[i]["n_crushing"]))

    # Face-field grid from the actual face-grain centres (grain-cell resolution).
    face_grains = [g for g in snapshots[peak_snap_i]["grains"] if classify(g) == "FACE"]
    b_centers = sorted({round(g["b_m"], 6) for g in face_grains})
    z_centers = sorted({round(g["z_m"], 6) for g in face_grains})
    cell = 2.0 * CAMPAIGN["radius_m"]

    def cell_index(value: float, centers: list[float]) -> int:
        return min(range(len(centers)), key=lambda j: abs(centers[j] - value))

    p_sum = [[0.0] * len(b_centers) for _ in range(len(z_centers))]
    p_cnt = [[0] * len(b_centers) for _ in range(len(z_centers))]
    for i in snap_idx:
        for g in snapshots[i]["grains"]:
            if classify(g) != "FACE":
                continue
            ib = cell_index(g["b_m"], b_centers)
            iz = cell_index(g["z_m"], z_centers)
            p_sum[iz][ib] += g["pressure_MPa"]
            p_cnt[iz][ib] += 1
    p_mean = [[p_sum[j][i] / p_cnt[j][i] if p_cnt[j][i] else 0.0
               for i in range(len(b_centers))] for j in range(len(z_centers))]
    duty = [[p_cnt[j][i] / len(snap_idx) for i in range(len(b_centers))]
            for j in range(len(z_centers))]

    # Closure checks over all plateau snapshots.
    vec_closure = max(snapshots[i]["vector_closure_rel"] for i in snap_idx)
    area_closure = max(
        abs(sum(g["footprint_m2"] for g in snapshots[i]["grains"])
            - snapshots[i]["contact_area_m2"])
        / max(snapshots[i]["contact_area_m2"], 1.0e-12) for i in snap_idx)
    face_force = [sum(g["force_N"] for g in snapshots[i]["grains"]
                      if classify(g) == "FACE") for i in snap_idx]
    normal_load = [snapshots[i]["normal_force_N"] for i in snap_idx]
    face_closure = max(abs(f - n) / n for f, n in zip(face_force, normal_load))
    mean_p = [snapshots[i]["sum_force_magnitude_N"] / 1.0e6
              / snapshots[i]["contact_area_m2"] for i in snap_idx]
    mod_p = [snapshots[i]["effective_pressure_MPa"] for i in snap_idx]
    edge_effect = max(abs(a - b) / b for a, b in zip(mean_p, mod_p))

    peak_snap = snapshots[peak_snap_i]
    mixed_snap = snapshots[mixed_snap_i]
    face_area = sum(g["footprint_m2"] for g in face_grains)
    edge_grains = [g for g in peak_snap["grains"] if classify(g) != "FACE"]
    edge_area = sum(g["footprint_m2"] for g in edge_grains)
    edge_force = sum(g["force_N"] for g in edge_grains)
    face_pressure = sum(g["force_N"] for g in face_grains) / 1.0e6 / face_area
    f_res = float(solver.fsm.cleared_force_fraction)
    cap_mpa = float(solver.crush_pressure_pa / 1.0e6)

    out = {
        "case": {
            "mission": "m35092",
            "reference": "W5-N01 campaign reference case (report #831)",
            "ice_thickness_m": ICE_THICKNESS_M,
            "radius_m": CAMPAIGN["radius_m"], "nx": CAMPAIGN["nx"],
            "ny": CAMPAIGN["ny"], "nz": int(config.nz),
            "particle_count": int(len(solver.positions)),
            "dt_s": float(solver.dt),
            "density_scale": CAMPAIGN["density_scale"],
            "blade": {"span_m": BLADE.span_m, "chord_m": BLADE.chord_m,
                      "thickness_m": BLADE.thickness_m,
                      "rudder_angle_deg": BLADE.rudder_angle_deg},
            "temperature_c": CAMPAIGN["temperature_c"],
            "ship_speed_m_s": CAMPAIGN["ship_speed_m_s"],
            "normal_approach_speed_m_s": float(solver.normal_approach_speed_m_s),
            "travel_m": CAMPAIGN["travel_m"],
            "record_every": CAMPAIGN["record_every"],
            "ice_strength_MPa": float(strength.sigma_mpa(CAMPAIGN["temperature_c"])),
            "crush_cap_MPa": cap_mpa,
            "cleared_force_fraction": f_res,
            "loaded_area_m2": loaded_area,
            "wall_time_s": time.time() - started,
        },
        "load": {
            "plateau_mean_kN": envelope["plateau_mean_N"] / 1.0e3,
            "envelope_peak_kN": envelope["envelope_peak_N"] / 1.0e3,
            "instantaneous_peak_kN": envelope["instantaneous_peak_N"] / 1.0e3,
            "rule_design_kN": rule_force / 1.0e3,
            "rel_error_plateau_vs_rule": relative_error(envelope["plateau_mean_N"], rule_force),
            "rel_error_envelope_vs_rule": relative_error(envelope["envelope_peak_N"], rule_force),
            "quasi_steady_from_advance_m": float(min_advance),
            "plateau_snapshots": len(snap_idx),
        },
        "closure": {
            "vector_closure_max_rel": vec_closure,
            "area_closure_max_rel": area_closure,
            "face_force_vs_normal_load_max_rel": face_closure,
            "mean_pressure_MPa": sum(mean_p) / len(mean_p),
            "module_effective_pressure_MPa": sum(mod_p) / len(mod_p),
            "edge_normal_effect_rel": edge_effect,
            "contact_area_m2": sum(snapshots[i]["contact_area_m2"] for i in snap_idx) / len(snap_idx),
            "nominal_loaded_area_m2": loaded_area,
        },
        "decomposition": {
            "face_grains": len(face_grains),
            "face_area_m2": face_area,
            "face_pressure_MPa": face_pressure,
            "face_pressure_over_rule": relative_error(face_pressure, rule_pressure_mpa),
            "edge_grains": len(edge_grains),
            "edge_area_m2": edge_area,
            "edge_transverse_force_kN": edge_force / 1.0e3,
            "edge_note": ("chord-edge grains press on the b = +/- half-chord faces; "
                          "their force is transverse and self-cancelling, so it adds "
                          "nothing to the normal load"),
            "expected_cleared_pressure_MPa": f_res * cap_mpa,
        },
        "field": {
            "b_centers_m": b_centers,
            "z_centers_m": z_centers,
            "cell_m": cell,
            "p_mean_MPa": p_mean,
            "duty": duty,
            "n_plateau_snapshots": len(snap_idx),
            "rule_design_pressure_MPa": rule_pressure_mpa,
            "rule_design_pressure_fullspeed_MPa": rule_pressure_fullspeed_mpa,
            "crush_cap_MPa": cap_mpa,
        },
        "snapshot_peak": {
            "time_s": peak_snap["time_s"],
            "blade_advance_m": peak_snap["blade_advance_m"],
            "normal_force_kN": peak_snap["normal_force_N"] / 1.0e3,
            "n_active": len(peak_snap["grains"]),
            "n_elastic": peak_snap["n_elastic"],
            "n_crushing": peak_snap["n_crushing"],
            "n_cleared": peak_snap["n_cleared"],
            "grains": peak_snap["grains"],
        },
        "snapshot_mixed": {
            "time_s": mixed_snap["time_s"],
            "blade_advance_m": mixed_snap["blade_advance_m"],
            "normal_force_kN": mixed_snap["normal_force_N"] / 1.0e3,
            "n_active": len(mixed_snap["grains"]),
            "n_elastic": mixed_snap["n_elastic"],
            "n_crushing": mixed_snap["n_crushing"],
            "n_cleared": mixed_snap["n_cleared"],
            "grains": mixed_snap["grains"],
        },
        "history": [
            {"time_s": row["time_s"], "advance_m": row["blade_advance_m"],
             "normal_force_kN": row["normal_force_N"] / 1.0e3,
             "n_contact": row["n_contact"], "contact_area_m2": row["contact_area_m2"],
             "effective_pressure_MPa": row["effective_pressure_MPa"]}
            for row in history
        ],
    }

    art = ROOT / "artifacts" / "rudder_ice_load"
    art.mkdir(parents=True, exist_ok=True)
    (art / "pressure_field_reference.json").write_text(json.dumps(out, indent=2))
    with (art / "pressure_field_grains.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["b_m", "z_m", "state", "surface", "force_N",
                         "footprint_m2", "pressure_MPa", "n_a", "n_b", "n_z"])
        for g in peak_snap["grains"]:
            writer.writerow([f"{g['b_m']:.6f}", f"{g['z_m']:.6f}", g["state"],
                             classify(g), f"{g['force_N']:.4f}",
                             f"{g['footprint_m2']:.6f}", f"{g['pressure_MPa']:.6f}",
                             f"{g['n_a']:.4f}", f"{g['n_b']:.4f}", f"{g['n_z']:.4f}"])

    make_figures(out, art)

    for sub in ("data", "figures"):
        (ROOT / "docs" / "m35092" / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(art / "pressure_field_reference.json", ROOT / "docs" / "m35092" / "data")
    shutil.copy(art / "pressure_field_grains.csv", ROOT / "docs" / "m35092" / "data")
    for png in art.glob("fig*.png"):
        shutil.copy(png, ROOT / "docs" / "m35092" / "figures")

    print(f"[field] done in {time.time() - started:.0f} s")
    print(f"[field] plateau={out['load']['plateau_mean_kN']:.1f} kN "
          f"rule={out['load']['rule_design_kN']:.1f} kN "
          f"err={out['load']['rel_error_plateau_vs_rule'] * 100:.1f} %")
    print(f"[field] closure vec={vec_closure:.2e} area={area_closure:.2e} "
          f"face={face_closure:.2e} edge_effect={edge_effect * 100:.2f} %")
    print(f"[field] face p={face_pressure:.3f} MPa over {face_area:.3f} m2 "
          f"({len(face_grains)} grains); edge transverse {edge_force / 1e3:.1f} kN "
          f"over {edge_area:.3f} m2 ({len(edge_grains)} grains)")
    print(f"[field] rule p={rule_pressure_mpa:.3f} MPa; "
          f"face/rule={out['decomposition']['face_pressure_over_rule'] * 100:+.1f} %")


def _draw_field(ax, snap: dict, blade: dict, title: str, cap_mpa: float) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    half_c, half_s = 0.5 * blade["chord_m"], 0.5 * blade["span_m"]
    face = [g for g in snap["grains"] if classify(g) == "FACE"]
    edge = [g for g in snap["grains"] if classify(g) != "FACE"]
    if face:
        sc = ax.scatter([g["b_m"] for g in face], [g["z_m"] for g in face],
                        c=[g["pressure_MPa"] for g in face],
                        s=[g["footprint_m2"] * 1.0e4 for g in face],
                        cmap="magma", edgecolors="k", linewidths=0.5,
                        vmin=0.0, vmax=cap_mpa, label="face contact")
        cb = ax.figure.colorbar(sc, ax=ax)
        cb.set_label("local contact pressure [MPa]")
    if edge:
        ax.scatter([g["b_m"] for g in edge], [g["z_m"] for g in edge],
                   marker="^", s=90, facecolors="none", edgecolors="cyan",
                   linewidths=1.4, label="chord-edge (transverse) contact")
    ax.add_patch(plt.Rectangle((-half_c, -half_s), 2 * half_c, 2 * half_s,
                               fill=False, ec="w", lw=1.6))
    ax.set_xlabel("chord coordinate b [m]")
    ax.set_ylabel("span coordinate z [m]")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")


def make_figures(out: dict, art: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    case, field, blade = out["case"], out["field"], out["case"]["blade"]
    half_c, half_s = 0.5 * blade["chord_m"], 0.5 * blade["span_m"]
    b_c = np.array(field["b_centers_m"])
    z_c = np.array(field["z_centers_m"])
    p_mean = np.array(field["p_mean_MPa"])
    duty = np.array(field["duty"])
    cell = field["cell_m"]
    b_edges = np.concatenate([[b_c[0] - cell / 2], b_c + cell / 2])
    z_edges = np.concatenate([[z_c[0] - cell / 2], z_c + cell / 2])

    # fig 1 -- instantaneous field at the plateau peak sample.
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=150)
    snap = out["snapshot_peak"]
    _draw_field(ax, snap, blade,
                f"Instantaneous rudder-surface contact pressure field (plateau peak)\n"
                f"t = {snap['time_s']:.4f} s, advance = {snap['blade_advance_m']:.3f} m, "
                f"load = {snap['normal_force_kN']:.0f} kN, "
                f"{snap['n_active']} grains in contact",
                field["crush_cap_MPa"])
    fig.tight_layout()
    fig.savefig(art / "fig1_pressure_field_instant.png")
    plt.close(fig)

    # fig 2 -- time-averaged face field + duty cycle.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), dpi=150)
    ax = axes[0]
    pcm = ax.pcolormesh(b_edges, z_edges, p_mean, cmap="magma",
                        vmin=0.0, vmax=field["crush_cap_MPa"], shading="auto")
    ax.set_xlabel("chord coordinate b [m]")
    ax.set_ylabel("span coordinate z [m]")
    ax.set_title(f"Time-averaged face pressure\n"
                 f"({field['n_plateau_snapshots']} plateau snapshots, quasi-steady window)")
    fig.colorbar(pcm, ax=ax, label="mean local pressure [MPa]")
    ax.set_aspect("equal")
    ax = axes[1]
    pcm = ax.pcolormesh(b_edges, z_edges, 100.0 * duty, cmap="Blues",
                        vmin=0.0, vmax=100.0, shading="auto")
    ax.set_xlabel("chord coordinate b [m]")
    ax.set_ylabel("span coordinate z [m]")
    ax.set_title("Face-contact duty cycle (fraction of plateau\nsnapshots with a loaded grain)")
    fig.colorbar(pcm, ax=ax, label="duty [%]")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(art / "fig2_pressure_field_timeavg.png")
    plt.close(fig)

    # fig 3 -- chordwise mean pressure profile vs rule-style design pressure.
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=150)
    prof = [p_mean[:, i].mean() for i in range(len(b_c))]
    ax.plot(b_c, prof, "o-", color="tab:red", lw=2,
            label="DEM time-averaged face pressure (chordwise)")
    edge = [g for g in out["snapshot_peak"]["grains"] if classify(g) != "FACE"]
    if edge:
        ax.scatter([g["b_m"] for g in edge], [g["pressure_MPa"] for g in edge],
                   marker="^", s=90, facecolors="none", edgecolors="cyan",
                   linewidths=1.4, label="chord-edge grains (transverse force)")
    ax.axhline(field["rule_design_pressure_MPa"], color="tab:blue", ls="--", lw=1.6,
               label=f"rule-style design pressure "
                     f"({field['rule_design_pressure_MPa']:.2f} MPa)")
    ax.axhline(field["crush_cap_MPa"], color="gray", ls=":", lw=1.2,
               label=f"DEM crushing cap ({field['crush_cap_MPa']:.2f} MPa)")
    ax.set_xlabel("chord coordinate b [m]")
    ax.set_ylabel("local / mean pressure [MPa]")
    ax.set_title("Chordwise pressure distribution vs rule-style design pressure")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(art / "fig3_chord_profile_vs_rule.png")
    plt.close(fig)

    # fig 4 -- load history with quasi-steady window and plateau band.
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    hist = out["history"]
    ts = [row["time_s"] for row in hist]
    fs = [row["normal_force_kN"] for row in hist]
    ax.plot(ts, fs, color="tab:red", lw=1.0, label="DEM blade normal load")
    ax.axhline(out["load"]["rule_design_kN"], color="tab:blue", ls="--", lw=1.6,
               label=f"rule-style design load ({out['load']['rule_design_kN']:.0f} kN)")
    ax.axhline(out["load"]["plateau_mean_kN"], color="tab:green", ls="-.", lw=1.2,
               label=f"sustained (plateau) load ({out['load']['plateau_mean_kN']:.0f} kN)")
    t0 = out["load"]["quasi_steady_from_advance_m"] / case["ship_speed_m_s"]
    ax.axvspan(t0, ts[-1], color="gray", alpha=0.15,
               label="quasi-steady window (field sampled here)")
    ax.axvline(out["snapshot_peak"]["time_s"], color="k", ls=":", lw=1.0,
               label=f"peak snapshot (t = {out['snapshot_peak']['time_s']:.3f} s)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("blade normal load [kN]")
    ax.set_title("Blade load history (sawtooth crushing/spall) with sampling window")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(art / "fig4_load_history.png")
    plt.close(fig)

    # fig 5 -- instantaneous field at the most mixed-state plateau sample.
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=150)
    snap = out["snapshot_mixed"]
    _draw_field(ax, snap, blade,
                f"Instantaneous field at the most mixed FSM state (start-up transient)\n"
                f"t = {snap['time_s']:.4f} s, load = {snap['normal_force_kN']:.0f} kN, "
                f"ELASTIC/CRUSHING/CLEARED = "
                f"{snap['n_elastic']}/{snap['n_crushing']}/{snap['n_cleared']}",
                field["crush_cap_MPa"])
    fig.tight_layout()
    fig.savefig(art / "fig5_pressure_field_mixed.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
