#!/usr/bin/env python3
"""DEM-VIBRATING-BED-CONVECTION-V2: regime-corrected convection benchmark.

This case preserves the failed R3 case unchanged and repairs its experimental
design.  The original ``Gamma=0.204`` bed is below fluidisation; its cited DOI
is also unrelated to granular convection.  V2 uses the independently published
Yamada--Katsuragi (2014) scaling in its measured regime and represents a whole
vertically shaken cell in the exact container frame.

Default one-command reproduction (both bed depths)::

    python3 benchmarks/DEM-VIBRATING-BED-CONVECTION-V2/run.py

Heavy runs may be split by depth and combined without re-running::

    python3 benchmarks/DEM-VIBRATING-BED-CONVECTION-V2/run.py --depth 0.020
    python3 benchmarks/DEM-VIBRATING-BED-CONVECTION-V2/run.py --depth 0.030
    python3 benchmarks/DEM-VIBRATING-BED-CONVECTION-V2/run.py --combine artifacts/DEM-VIBRATING-BED-CONVECTION-V2
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensordem.granular2d.engine import DiskConfig  # noqa: E402
from tensordem.granular_identifiability import restitution_to_zeta  # noqa: E402
from tensordem.segregation.bed2d import BidisperseBed, channel_walls  # noqa: E402

from diagnostics import (  # noqa: E402
    cycle_metrics,
    hex_bed,
    literature_reference,
    period_displacement_velocity,
    sidewall_profile,
    streamfunction,
    velocity_field,
    detect_rolls,
    summarize_series,
)

CASE_CODE = "DEM-VIBRATING-BED-CONVECTION-V2"
MISSION_ID = "m33442"
WIDTH_M = 0.033
RADIUS_M = 0.0004
DIAMETER_M = 2.0 * RADIUS_M
BED_DEPTHS_M = (0.020, 0.030)
N_ROWS = {0.020: 28, 0.030: 43}
FREQUENCY_HZ = 50.0
OMEGA_RAD_PER_S = 2.0 * math.pi * FREQUENCY_HZ
GAMMA = 4.0
GRAVITY_M_PER_S2 = 9.81
DT_S = 2.5e-5
KN_N_PER_M = 100.0
MU = 0.3
MU_ROLLING = 0.0
RESTITUTION = 0.5
DENSITY_KG_PER_M3 = 2500.0
THICKNESS_M = 0.03
SKIN_M = 2.0e-4
SETTLE_S = 0.5
VIBRATION_S = 7.5
WARMUP_CYCLES = 100
MEASURED_CYCLES = 275
REL_TOL = 0.30
SEED = 42
MAX_CV = 0.30
MAX_HALF_CHANGE = 0.20
MIN_ROLL_PERSISTENCE = 0.80


def _build_system(bed_height: float) -> tuple[BidisperseBed, np.ndarray]:
    n_rows = N_ROWS[round(bed_height, 3)]
    pos, radii = hex_bed(WIDTH_M, RADIUS_M, n_rows)
    cfg = DiskConfig(
        kn=KN_N_PER_M,
        kt_ratio=0.5,
        zeta=restitution_to_zeta(RESTITUTION),
        mu=MU,
        mu_rolling=MU_ROLLING,
        density=DENSITY_KG_PER_M3,
        thickness=THICKNESS_M,
        gravity=(0.0, -GRAVITY_M_PER_S2),
        dt=DT_S,
        skin=SKIN_M,
    )
    walls, base, _ = channel_walls(WIDTH_M, 1.30 * bed_height, margin=4.0 * RADIUS_M)
    system = BidisperseBed(pos, radii, np.zeros(len(pos), dtype=bool), cfg, walls=walls, base_index=base)
    rng = np.random.default_rng(SEED)
    system.vel[:, 0] = rng.uniform(-1.0e-5, 1.0e-5, len(pos))
    return system, pos


def _max_particle_overlap(system: BidisperseBed) -> float:
    from scipy.spatial import cKDTree

    tree = cKDTree(system.pos)
    pairs = tree.query_pairs(2.0 * float(system.radii.max()), output_type="ndarray")
    if not len(pairs):
        return 0.0
    i, j = pairs[:, 0], pairs[:, 1]
    distance = np.linalg.norm(system.pos[j] - system.pos[i], axis=1)
    return float(np.max(system.radii[i] + system.radii[j] - distance))


def run_depth(
    bed_height: float,
    output: pathlib.Path,
    *,
    settle_s: float,
    vibration_s: float,
    warmup_cycles: int,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    system, initial_pos = _build_system(bed_height)
    n_initial = len(initial_pos)
    period = 1.0 / FREQUENCY_HZ
    steps_per_cycle = int(round(period / DT_S))
    if not math.isclose(steps_per_cycle * DT_S, period, rel_tol=0.0, abs_tol=1.0e-14):
        raise ValueError("dt must resolve the vibration period to an integer number of steps")
    total_cycles = int(round(vibration_s / period))
    if warmup_cycles < 0 or warmup_cycles >= total_cycles:
        raise ValueError("warmup-cycles must be smaller than the number of vibration cycles")

    started = time.time()
    settle_steps = int(round(settle_s / DT_S))
    if settle_steps:
        system.step(settle_steps)
    settle_wall = time.time() - started
    system.time = 0.0
    system.steps = 0
    amplitude = system.set_vibration_gamma(
        GAMMA,
        FREQUENCY_HZ,
        gravity=GRAVITY_M_PER_S2,
        frame="container",
    )

    measured_pos: list[np.ndarray] = []
    measured_vel: list[np.ndarray] = []
    history: list[dict[str, Any]] = []
    for cycle in range(total_cycles):
        system.step(steps_per_cycle)
        if cycle >= warmup_cycles - 1:
            # Keep one extra boundary snapshot so every measured interval is
            # exactly one vibration period.  Integer-period displacement
            # cancels the periodic vibration and matches the PIV protocol of
            # the reference paper; same-phase instantaneous velocity does not.
            measured_pos.append(system.pos.copy())
            measured_vel.append(system.vel.copy())
        if (cycle + 1) % 50 == 0:
            print(
                f"h={bed_height * 1000:.0f} mm: {cycle + 1}/{total_cycles} cycles, "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    pos_cycles = np.asarray(measured_pos)
    vel_cycles = np.asarray(measured_vel)
    if len(pos_cycles) != total_cycles - warmup_cycles + 1:
        raise RuntimeError("internal error: wrong number of phase-boundary snapshots")
    convection_vel = period_displacement_velocity(pos_cycles, period)
    midpoint_pos = 0.5 * (pos_cycles[:-1] + pos_cycles[1:])
    for interval in range(len(convection_vel)):
        metrics = cycle_metrics(
            midpoint_pos[interval],
            convection_vel[interval],
            width=WIDTH_M,
            bed_height=bed_height,
            diameter=DIAMETER_M,
        )
        metrics["cycle"] = interval
        metrics["time_s"] = float((warmup_cycles + interval + 1) * period)
        history.append(metrics)
    flat_pos = midpoint_pos.reshape(-1, 2)
    flat_vel = convection_vel.reshape(-1, 2)
    profile = sidewall_profile(
        flat_pos,
        flat_vel,
        width=WIDTH_M,
        bed_height=bed_height,
        diameter=DIAMETER_M,
    )
    field = velocity_field(flat_pos, flat_vel, width=WIDTH_M, y_max=bed_height)
    psi, omega = streamfunction(field)
    rolls = detect_rolls(field, psi)

    v_conv = float(profile["v_conv"])
    ref = literature_reference(
        width=WIDTH_M,
        bed_height=bed_height,
        diameter=DIAMETER_M,
        frequency_hz=FREQUENCY_HZ,
        gamma=GAMMA,
        gravity=GRAVITY_M_PER_S2,
    )
    rel_error = abs(v_conv - ref["v_conv_ref_m_per_s"]) / ref["v_conv_ref_m_per_s"]
    metric_pass = rel_error <= REL_TOL

    v_series = np.asarray([h["v_conv"] for h in history])
    circ_series = np.asarray([h["max_abs_circulation"] for h in history])
    vort_series = np.asarray([h["max_abs_vorticity"] for h in history])
    roll_counts = np.asarray([h["roll_count"] for h in history])
    v_stationary = summarize_series(v_series, max_cv=MAX_CV, max_half_change=MAX_HALF_CHANGE)
    circ_stationary = summarize_series(circ_series, max_cv=MAX_CV, max_half_change=MAX_HALF_CHANGE)
    roll_persistence = float(np.mean(roll_counts >= 1))
    dominant_count = int(np.bincount(roll_counts).argmax())
    dominant_fraction = float(np.mean(roll_counts == dominant_count))
    coherent = bool(len(rolls) >= 1 and roll_persistence >= MIN_ROLL_PERSISTENCE and dominant_fraction >= 0.60)
    stationary = bool(v_stationary["stationary"] and circ_stationary["stationary"])
    depth_pass = bool(metric_pass and coherent and stationary)

    wall_time = time.time() - started
    result: dict[str, Any] = {
        "mission_id": MISSION_ID,
        "case": CASE_CODE,
        "bed_height_m": bed_height,
        "params": {
            "width_m": WIDTH_M,
            "radius_m": RADIUS_M,
            "diameter_m": DIAMETER_M,
            "n_particles": n_initial,
            "n_rows": N_ROWS[round(bed_height, 3)],
            "density_kg_per_m3": DENSITY_KG_PER_M3,
            "thickness_m": THICKNESS_M,
            "kn_n_per_m": KN_N_PER_M,
            "mu": MU,
            "mu_rolling": MU_ROLLING,
            "restitution": RESTITUTION,
            "zeta": restitution_to_zeta(RESTITUTION),
            "gravity_m_per_s2": GRAVITY_M_PER_S2,
            "frequency_hz": FREQUENCY_HZ,
            "omega_rad_per_s": OMEGA_RAD_PER_S,
            "gamma": GAMMA,
            "amplitude_m": amplitude,
            "dt_s": DT_S,
            "skin_m": SKIN_M,
            "settle_s": settle_s,
            "vibration_s": vibration_s,
            "warmup_cycles": warmup_cycles,
            "measured_cycles": len(history),
            "steps_per_cycle": steps_per_cycle,
            "seed": SEED,
            "frame": "container",
            "initial_packing": "hexagonal",
        },
        "reference": {
            **ref,
            "source": "Yamada & Katsuragi, Planet. Space Sci. 100 (2014) 79-86, Eq. (7)",
            "doi": "10.1016/j.pss.2014.05.019",
            "quantity": "maximum integer-period-averaged side-wall vertical velocity",
            "rel_tol": REL_TOL,
        },
        "results": {
            "v_conv_got_m_per_s": v_conv,
            "v_conv_ref_m_per_s": ref["v_conv_ref_m_per_s"],
            "rel_error": rel_error,
            "metric_pass": metric_pass,
            "mean_abs_vx_m_per_s": float(np.mean(np.abs(flat_vel[:, 0]))),
            "rms_speed_m_per_s": float(np.sqrt(np.mean(np.sum(flat_vel**2, axis=1)))),
            "roll_count_mean_field": len(rolls),
            "rolls": rolls,
            "roll_persistence": roll_persistence,
            "dominant_roll_count": dominant_count,
            "dominant_roll_fraction": dominant_fraction,
            "coherent": coherent,
            "stationary": stationary,
            "depth_pass": depth_pass,
            "v_conv_stationarity": v_stationary,
            "circulation_stationarity": circ_stationary,
            "max_abs_vorticity_mean_1_per_s": float(np.mean(vort_series)),
            "max_abs_vorticity_std_1_per_s": float(np.std(vort_series)),
            "integrated_abs_vorticity_mean_m2_per_s": float(
                np.mean([h["integrated_abs_vorticity"] for h in history])
            ),
            "max_particle_overlap_final_m": _max_particle_overlap(system),
            "settle_wall_time_s": settle_wall,
            "wall_time_s": wall_time,
            "bed_y_range_final": [float(system.pos[:, 1].min()), float(system.pos[:, 1].max())],
        },
        "history": history,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (output / "results.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        output / "convection_fields.npz",
        cycle_positions=pos_cycles,
        cycle_velocities=vel_cycles,
        convection_velocities=convection_vel,
        x=field["x"],
        y=field["y"],
        u=field["u"],
        v=field["v"],
        streamfunction=psi,
        vorticity=omega,
        sidewall_y=profile["y_centers"],
        sidewall_left_vz=profile["left_vz"],
        sidewall_right_vz=profile["right_vz"],
    )
    print(
        f"h={bed_height * 1000:.0f} mm: v_conv={v_conv:.9g} m/s, "
        f"ref={ref['v_conv_ref_m_per_s']:.9g} m/s, rel_error={rel_error:.3%}, "
        f"rolls={len(rolls)}, depth_pass={depth_pass}",
        flush=True,
    )
    return result


def combine(output: pathlib.Path) -> dict[str, Any]:
    paths = sorted(output.glob("h*/results.json"))
    if not paths:
        raise FileNotFoundError(f"no depth results found under {output}")
    results = [json.loads(path.read_text()) for path in paths]
    expected = sorted(BED_DEPTHS_M)
    got_depths = sorted(round(float(r["bed_height_m"]), 3) for r in results)
    if got_depths != expected:
        raise ValueError(f"need results for depths {expected}, found {got_depths}")
    overall = all(bool(r["results"]["depth_pass"]) for r in results)
    verdict = {
        "mission_id": MISSION_ID,
        "round": "H1",
        "case": CASE_CODE,
        "verdict": "PASS" if overall else "FAIL",
        "tolerance": {"rel_tol": REL_TOL, "quantity": "maximum integer-period-averaged side-wall vertical velocity"},
        "depths": [
            {
                "bed_height_m": r["bed_height_m"],
                "n_particles": r["params"]["n_particles"],
                "got": {"convection_roll_velocity": r["results"]["v_conv_got_m_per_s"]},
                "ref": {"convection_roll_velocity": r["results"]["v_conv_ref_m_per_s"]},
                "rel_error": {"convection_roll_velocity": r["results"]["rel_error"]},
                "metric_pass": r["results"]["metric_pass"],
                "coherent": r["results"]["coherent"],
                "stationary": r["results"]["stationary"],
                "depth_pass": r["results"]["depth_pass"],
                "roll_count_mean_field": r["results"]["roll_count_mean_field"],
                "rolls": r["results"]["rolls"],
            }
            for r in results
        ],
        "repro_cmd": (
            "python3 benchmarks/DEM-VIBRATING-BED-CONVECTION-V2/run.py "
            f"--output {output}"
        ),
        "artifacts": [str(path) for path in paths]
        + [str(path.with_name("convection_fields.npz")) for path in paths],
        "notes": (
            "V2 preserves R3 unchanged. It uses Gamma=4, f=50 Hz, d=0.8 mm, "
            "mu=0.3, e=0.5, and the exact container-frame representation of a "
            "whole vertically shaken cell. The reference is Yamada--Katsuragi "
            "Eq. (7), not the mismatched R3 DOI."
        ),
    }
    if not overall:
        failed = [
            f"H={d['bed_height_m'] * 1000:.0f}mm rel_error={d['rel_error']['convection_roll_velocity']:.3%} "
            f"metric={d['metric_pass']} coherent={d['coherent']} stationary={d['stationary']}"
            for d in verdict["depths"]
            if not d["depth_pass"]
        ]
        verdict["failure_reason"] = (
            "HONEST-FAIL: at least one depth failed the predeclared metric, "
            "coherence, or stationarity gate: " + "; ".join(failed)
        )
        verdict["next_round"] = (
            "Do not retune the reference. Inspect the failed depth's period-averaged "
            "field and cycle history; separate contact-model transfer error from "
            "insufficient steady-state duration before changing the solver."
        )
    benchmark_verdict = ROOT / "benchmarks/DEM-VIBRATING-BED-CONVECTION-V2/verdict.json"
    benchmark_verdict.write_text(json.dumps(verdict, indent=2))
    from gen_figures import generate

    generate(output, results)
    print(f"Verdict: {verdict['verdict']}")
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=ROOT / "artifacts/DEM-VIBRATING-BED-CONVECTION-V2",
    )
    parser.add_argument("--depth", type=float, action="append", choices=BED_DEPTHS_M)
    parser.add_argument("--settle", type=float, default=SETTLE_S)
    parser.add_argument("--vibration-s", type=float, default=VIBRATION_S)
    parser.add_argument("--warmup-cycles", type=int, default=WARMUP_CYCLES)
    parser.add_argument("--combine", type=pathlib.Path)
    args = parser.parse_args()
    if args.combine is not None:
        combine(args.combine)
        return
    depths = args.depth or list(BED_DEPTHS_M)
    for bed_height in depths:
        depth_output = args.output / f"h{bed_height * 1000:.0f}mm"
        run_depth(
            bed_height,
            depth_output,
            settle_s=args.settle,
            vibration_s=args.vibration_s,
            warmup_cycles=args.warmup_cycles,
        )
    if len(depths) == len(BED_DEPTHS_M):
        combine(args.output)


if __name__ == "__main__":
    main()
