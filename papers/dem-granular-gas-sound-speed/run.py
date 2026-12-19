#!/usr/bin/env python3
"""T1 multi-seed calibration of the 2-D granular-gas sound speed/EOS.

The runner uses the TensorDEM ``granular2d`` engine for frictionless elastic
hard disks in a doubly periodic box.  It writes one raw trace per seed, then
independently recomputes c_s, Z, energy drift and momentum drift from those
traces.  A circular moving-block bootstrap is applied within every seed and
the seed estimates are combined with equal weight.

Default one-command reproduction from the repository root::

    python papers/dem-granular-gas-sound-speed/run.py --workers 10

The default output is the mission deliverable::

    papers/dem-granular-gas-sound-speed/data/t1_multiseed.json

Raw traces are intentionally kept under ``runs/`` and are not publication
artifacts.  Their SHA-256 hashes and complete per-seed summaries are recorded
in the deliverable.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensordem.granular2d.engine import DiskConfig, DiskSystem  # noqa: E402
from tensordem.granular2d.stress import pressure_tensor  # noqa: E402

MISSION_ID = 33498
THICKNESS_M = 1e-3
DEFAULT_SEEDS = (101, 202, 303, 404, 505)
CASE_SPECS = {
    "primary": {"phi": 0.0785, "diameter": None},
    "dilute": {"phi": None, "diameter": 0.001},
}
HENDERSON_BIBLIOGRAPHY = (
    "Henderson, D. (1975). A simple equation of state for hard discs. "
    "Molecular Physics, 30(3), 971-972. https://doi.org/10.1080/00268977500102511"
)
HENDERSON_QUOTE = (
    'Original title: "A simple equation of state for hard discs". The hard-disc '
    'equation is "Z = (1 + y^2/8)/(1 - y)^2", where y is the packing fraction. '
    "The equation transcription was cross-checked against a peer-reviewed reprint; "
    "the publisher prose was not accessible in this environment, so no verbatim "
    "prose sentence is claimed."
)
HENDERSON_REPRINT = (
    "T. Boublik, Equation of state of the hard disk and 2D convex bodies, "
    "Molecular Physics (2011), peer-reviewed manuscript, Eq. (2): "
    "Z = (1 + y^2/8)/(1 - y)^2."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def henderson_z(phi: float) -> float:
    """Henderson 2-D hard-disc compressibility factor."""
    return (1.0 + phi * phi / 8.0) / (1.0 - phi) ** 2


def ideal_c_s(kT: float, mass: float) -> float:
    """2-D monatomic ideal gas: c_s = sqrt(2 k_B T / m)."""
    return math.sqrt(2.0 * kT / mass)


def non_overlapping_positions(
    n: int, lx: float, ly: float, diameter: int | float, seed: int, max_tries: int = 5000
) -> np.ndarray:
    """Rejection-sample disk centres with minimum-image separation > diameter."""
    rng = np.random.default_rng(seed)
    pos = np.empty((n, 2), dtype=np.float64)
    for k in range(n):
        for _ in range(max_tries):
            cand = rng.uniform(0.0, 1.0, size=2) * np.array([lx, ly])
            if k == 0:
                pos[0] = cand
                break
            d = pos[:k] - cand[None, :]
            d[:, 0] -= lx * np.round(d[:, 0] / lx)
            d[:, 1] -= ly * np.round(d[:, 1] / ly)
            if float(np.min(np.linalg.norm(d, axis=1))) > diameter:
                pos[k] = cand
                break
        else:
            raise RuntimeError("could not place all particles (box too dense)")
    return pos


def maxwellian_velocities(n: int, kT: float, mass: float, seed: int) -> np.ndarray:
    """Zero-momentum 2-D Maxwellian rescaled to exactly N k_B T."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, math.sqrt(kT / mass), size=(n, 2))
    v -= v.mean(axis=0)
    ke = 0.5 * mass * float(np.sum(v**2))
    return v * math.sqrt(n * kT / ke)


def _case_geometry(case: str, n: int, box: float, phi_override: float | None,
                   diameter_override: float | None) -> tuple[float, float]:
    spec = CASE_SPECS[case]
    if diameter_override is not None:
        diameter = float(diameter_override)
    elif spec["diameter"] is not None:
        diameter = float(spec["diameter"])
    else:
        phi = float(spec["phi"] if phi_override is None else phi_override)
        diameter = math.sqrt(4.0 * phi * box * box / (math.pi * n))
    phi = n * math.pi * (0.5 * diameter) ** 2 / (box * box)
    return diameter, phi


def simulate_seed(case: str, seed: int, args: argparse.Namespace) -> dict[str, Any]:
    """Run one seed and write a raw JSON trace; return its path and summary."""
    n = int(args.n)
    box = float(args.box)
    diameter, phi = _case_geometry(case, n, box, args.phi, args.diameter)
    radius = 0.5 * diameter
    area = box * box
    mass = float(args.mass)
    kT = float(args.kT)
    density = mass / (math.pi * radius**2 * THICKNESS_M)
    cfg = DiskConfig(
        kn=float(args.kn), kt_ratio=0.5, zeta=0.0, mu=0.0, mu_rolling=0.0,
        density=density, thickness=THICKNESS_M, gravity=(0.0, 0.0), dt=None,
    )
    pos = non_overlapping_positions(n, box, box, diameter, seed=seed)
    system = DiskSystem(pos, np.full(n, radius), cfg, periodic_x=box, periodic_y=box)
    system.vel = maxwellian_velocities(n, kT, mass, seed=seed + 1)
    dt = float(system.dt)
    ke0 = float(system.kinetic_energy())
    p0 = np.asarray(system.momentum(), dtype=np.float64)

    n_eq = int(round(float(args.t_equil) / dt))
    n_meas = int(round(float(args.t_meas) / dt))
    stride = max(1, int(args.sample_stride))
    n_samp = n_meas // stride
    if n_samp < 2:
        raise ValueError(f"need at least two samples, got {n_samp}")

    print(f"[{case} seed={seed}] N={n} d={diameter:.9g} phi={phi:.9g} "
          f"dt={dt:.9g} samples={n_samp}", flush=True)
    t0 = time.time()
    if n_eq:
        system.step(n_eq)
    print(f"[{case} seed={seed}] equilibration {time.time() - t0:.1f}s", flush=True)

    p_kin_s = np.empty(n_samp, dtype=np.float64)
    p_c_s = np.empty(n_samp, dtype=np.float64)
    ke_s = np.empty(n_samp, dtype=np.float64)
    contacts_s = np.empty(n_samp, dtype=np.float64)
    overlap_s = np.empty(n_samp, dtype=np.float64)
    px_s = np.empty(n_samp, dtype=np.float64)
    py_s = np.empty(n_samp, dtype=np.float64)
    time_s = np.empty(n_samp, dtype=np.float64)

    t0 = time.time()
    ns = 0
    for step in range(1, n_meas + 1):
        system.step(1)
        if step % stride == 0 and ns < n_samp:
            vel = system.vel
            p_kin = 0.5 * float(np.sum(system.mass * np.sum(vel**2, axis=1))) / area
            ten = pressure_tensor(system, area=area)
            p_tot = 0.5 * float(np.trace(ten))
            p_kin_s[ns] = p_kin
            p_c_s[ns] = p_tot - p_kin
            ke_s[ns] = float(system.kinetic_energy())
            momentum = np.asarray(system.momentum(), dtype=np.float64)
            px_s[ns], py_s[ns] = momentum
            time_s[ns] = float(system.time)
            c = system.contacts
            if len(c["i"]):
                ov = np.asarray(c["overlap"], dtype=np.float64)
                contacts_s[ns] = len(ov)
                overlap_s[ns] = float(np.max(ov)) / diameter
            else:
                contacts_s[ns] = 0.0
                overlap_s[ns] = 0.0
            ns += 1
    print(f"[{case} seed={seed}] measurement {time.time() - t0:.1f}s", flush=True)

    p_kin_s, p_c_s = p_kin_s[:ns], p_c_s[:ns]
    ke_s, contacts_s = ke_s[:ns], contacts_s[:ns]
    overlap_s, px_s, py_s = overlap_s[:ns], px_s[:ns], py_s[:ns]
    time_s = time_s[:ns]

    n_density = n / area
    rho = n * mass / area
    p_kin_mean = float(np.mean(p_kin_s))
    p_c_mean = float(np.mean(p_c_s))
    p_tot_mean = p_kin_mean + p_c_mean
    ke_mean = float(np.mean(ke_s))
    T_meas = ke_mean / n
    nkt = n_density * T_meas
    v_rms = math.sqrt(2.0 * T_meas / mass)
    c_s_kin = math.sqrt(2.0 * p_kin_mean / rho)
    z_total = p_tot_mean / nkt
    z_hend = henderson_z(phi)
    c_s_ref = ideal_c_s(kT, mass)

    n_blocks = max(1, min(8, ns // 8))
    blocks = np.array_split(np.arange(ns), n_blocks)
    p_c_blocks = np.array([float(np.mean(p_c_s[i])) for i in blocks])
    p_c_stderr = (float(p_c_blocks.std(ddof=1) / math.sqrt(n_blocks))
                  if n_blocks > 1 else float("nan"))
    momentum_norm = np.hypot(px_s, py_s)
    momentum_delta = np.hypot(px_s - p0[0], py_s - p0[1])
    p_scale = n * mass * v_rms
    summary = {
        "sample_count": int(ns),
        "P_kinetic_mean_N_per_m": p_kin_mean,
        "P_contact_mean_N_per_m": p_c_mean,
        "P_total_mean_N_per_m": p_tot_mean,
        "P_contact_block_stderr_N_per_m": p_c_stderr,
        "temperature_K_times_kB_J": T_meas,
        "v_rms_ms": v_rms,
        "c_s_kinetic_pressure_ms": c_s_kin,
        "c_s_reference_ideal_gas_ms": c_s_ref,
        "c_s_rel_error": abs(c_s_kin - c_s_ref) / c_s_ref,
        "Z_total": z_total,
        "Z_total_block_stderr": p_c_stderr / nkt,
        "Z_henderson_2d_hard_disc": z_hend,
        "Z_rel_error_vs_henderson": abs(z_total - z_hend) / z_hend,
        "kinetic_energy_initial_J": ke0,
        "kinetic_energy_mean_J": ke_mean,
        "kinetic_energy_rel_drift": abs(ke_mean - ke0) / ke0,
        "kinetic_energy_max_abs_rel_deviation": float(np.max(np.abs(ke_s - ke0)) / ke0),
        "temperature_rel_drift": abs(T_meas - kT) / kT,
        "momentum_initial_kg_m_per_s": [float(p0[0]), float(p0[1])],
        "momentum_final_norm_kg_m_per_s": float(momentum_norm[-1]),
        "momentum_max_norm_kg_m_per_s": float(np.max(momentum_norm)),
        "momentum_final_rel_drift": float(momentum_delta[-1] / p_scale),
        "momentum_max_rel_drift": float(np.max(momentum_delta) / p_scale),
        "contacts_mean": float(np.mean(contacts_s)),
        "overlap_max_over_diameter": float(np.max(overlap_s)),
    }
    raw = {
        "schema_version": "t1-raw-seed/1",
        "mission_id": MISSION_ID,
        "case": case,
        "seed": int(seed),
        "params": {
            "n_particles": n, "box_m": [box, box], "k_B_T_J": kT,
            "mass_kg": mass, "diameter_m": diameter, "area_fraction_phi": phi,
            "kn_N_per_m": float(args.kn), "restitution": 1.0, "friction_mu": 0.0,
            "t_equil_s": float(args.t_equil), "t_meas_s": float(args.t_meas),
            "dt_s": dt, "steps_equil": n_eq, "steps_measure": n_meas,
            "sample_stride": stride, "sample_dt_s": stride * dt,
        },
        "initial": {
            "kinetic_energy_J": ke0,
            "momentum_kg_m_per_s": [float(p0[0]), float(p0[1])],
        },
        "trace": {
            "time_s": time_s.tolist(),
            "P_kinetic_N_per_m": p_kin_s.tolist(),
            "P_contact_N_per_m": p_c_s.tolist(),
            "kinetic_energy_J": ke_s.tolist(),
            "momentum_x_kg_m_per_s": px_s.tolist(),
            "momentum_y_kg_m_per_s": py_s.tolist(),
            "contacts": contacts_s.tolist(),
            "overlap_max_over_diameter": overlap_s.tolist(),
        },
        "final_snapshot": {
            "positions_m": np.asarray(system.pos, dtype=np.float64).tolist(),
            "velocities_m_per_s": np.asarray(system.vel, dtype=np.float64).tolist(),
        },
        "summary": summary,
        "wall_clock_s": float(time.time() - t0),
    }
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{case}_seed{seed}.json"
    path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    print(f"[{case} seed={seed}] wrote {path}", flush=True)
    return {"path": str(path), "summary": summary}


def recompute_from_raw(raw: dict[str, Any]) -> dict[str, Any]:
    """Independent data-path recomputation from raw traces, not summary fields."""
    p = raw["params"]
    tr = raw["trace"]
    n = int(p["n_particles"])
    area = float(p["box_m"][0]) * float(p["box_m"][1])
    mass = float(p["mass_kg"])
    kT = float(p["k_B_T_J"])
    phi = float(p["area_fraction_phi"])
    p_kin = np.asarray(tr["P_kinetic_N_per_m"], dtype=np.float64)
    p_c = np.asarray(tr["P_contact_N_per_m"], dtype=np.float64)
    ke = np.asarray(tr["kinetic_energy_J"], dtype=np.float64)
    px = np.asarray(tr["momentum_x_kg_m_per_s"], dtype=np.float64)
    py = np.asarray(tr["momentum_y_kg_m_per_s"], dtype=np.float64)
    if not (len(p_kin) == len(p_c) == len(ke) == len(px) == len(py)):
        raise ValueError("raw trace arrays have inconsistent lengths")
    if len(p_kin) == 0:
        raise ValueError("raw trace is empty")

    n_density = n / area
    rho = n * mass / area
    p_kin_mean = float(np.mean(p_kin))
    p_c_mean = float(np.mean(p_c))
    p_tot_mean = p_kin_mean + p_c_mean
    ke0 = float(raw["initial"]["kinetic_energy_J"])
    ke_mean = float(np.mean(ke))
    T_meas = ke_mean / n
    nkt = n_density * T_meas
    v_rms = math.sqrt(2.0 * T_meas / mass)
    c_s = math.sqrt(2.0 * p_kin_mean / rho)
    c_s_ref = ideal_c_s(kT, mass)
    z = p_tot_mean / nkt
    z_hend = henderson_z(phi)
    p0 = np.asarray(raw["initial"]["momentum_kg_m_per_s"], dtype=np.float64)
    momentum_delta = np.hypot(px - p0[0], py - p0[1])
    p_scale = n * mass * v_rms
    return {
        "sample_count": int(len(p_kin)),
        "P_kinetic_mean_N_per_m": p_kin_mean,
        "P_contact_mean_N_per_m": p_c_mean,
        "P_total_mean_N_per_m": p_tot_mean,
        "temperature_K_times_kB_J": T_meas,
        "v_rms_ms": v_rms,
        "c_s_kinetic_pressure_ms": c_s,
        "c_s_reference_ideal_gas_ms": c_s_ref,
        "c_s_rel_error": abs(c_s - c_s_ref) / c_s_ref,
        "Z_total": z,
        "Z_henderson_2d_hard_disc": z_hend,
        "Z_rel_error_vs_henderson": abs(z - z_hend) / z_hend,
        "kinetic_energy_initial_J": ke0,
        "kinetic_energy_mean_J": ke_mean,
        "kinetic_energy_rel_drift": abs(ke_mean - ke0) / ke0,
        "kinetic_energy_max_abs_rel_deviation": float(np.max(np.abs(ke - ke0)) / ke0),
        "temperature_rel_drift": abs(T_meas - kT) / kT,
        "momentum_initial_kg_m_per_s": [float(p0[0]), float(p0[1])],
        "momentum_final_norm_kg_m_per_s": float(np.hypot(px[-1], py[-1])),
        "momentum_max_norm_kg_m_per_s": float(np.max(np.hypot(px, py))),
        "momentum_final_rel_drift": float(momentum_delta[-1] / p_scale),
        "momentum_max_rel_drift": float(np.max(momentum_delta) / p_scale),
        "contacts_mean": float(np.mean(tr["contacts"])),
        "overlap_max_over_diameter": float(np.max(tr["overlap_max_over_diameter"])),
    }


def _summary_recompute_deltas(summary: dict[str, Any], recomputed: dict[str, Any]) -> dict[str, float]:
    keys = [
        "P_kinetic_mean_N_per_m", "P_contact_mean_N_per_m", "P_total_mean_N_per_m",
        "temperature_K_times_kB_J", "v_rms_ms", "c_s_kinetic_pressure_ms",
        "Z_total", "kinetic_energy_mean_J", "kinetic_energy_rel_drift",
        "momentum_final_rel_drift", "momentum_max_rel_drift",
    ]
    return {k: abs(float(summary[k]) - float(recomputed[k])) for k in keys}


def moving_block_indices(rng: np.random.Generator, n: int, block_length: int,
                         n_replicates: int) -> np.ndarray:
    """Circular moving-block bootstrap indices, truncated to exactly n samples."""
    block_length = max(1, min(int(block_length), n))
    n_blocks = int(math.ceil(n / block_length))
    starts = rng.integers(0, n, size=(n_replicates, n_blocks))
    offsets = np.arange(block_length, dtype=np.int64)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    return idx.reshape(n_replicates, -1)[:, :n]


def bootstrap_ensemble(raws: list[dict[str, Any]], n_replicates: int,
                       block_length: int, seed: int) -> dict[str, Any]:
    """Hierarchical block bootstrap: blocks within seeds, then equal-seed mean."""
    if not raws:
        raise ValueError("bootstrap requires at least one seed")
    rng = np.random.default_rng(seed)
    cs_draws: list[np.ndarray] = []
    z_draws: list[np.ndarray] = []
    batch = 128
    for start in range(0, n_replicates, batch):
        b = min(batch, n_replicates - start)
        cs_batch = []
        z_batch = []
        for raw in raws:
            p = raw["params"]
            tr = raw["trace"]
            n = int(p["n_particles"])
            area = float(p["box_m"][0]) * float(p["box_m"][1])
            mass = float(p["mass_kg"])
            rho = n * mass / area
            n_density = n / area
            p_kin = np.asarray(tr["P_kinetic_N_per_m"], dtype=np.float64)
            p_c = np.asarray(tr["P_contact_N_per_m"], dtype=np.float64)
            ke = np.asarray(tr["kinetic_energy_J"], dtype=np.float64)
            idx = moving_block_indices(rng, len(p_kin), block_length, b)
            p_kin_b = p_kin[idx].mean(axis=1)
            p_c_b = p_c[idx].mean(axis=1)
            ke_b = ke[idx].mean(axis=1)
            nkt_b = n_density * (ke_b / n)
            cs_batch.append(np.sqrt(2.0 * p_kin_b / rho))
            z_batch.append((p_kin_b + p_c_b) / nkt_b)
        cs_draws.append(np.mean(np.vstack(cs_batch), axis=0))
        z_draws.append(np.mean(np.vstack(z_batch), axis=0))
    cs = np.concatenate(cs_draws)
    z = np.concatenate(z_draws)

    def ci(x: np.ndarray, point: float) -> dict[str, float]:
        lo, hi = np.percentile(x, [2.5, 97.5])
        half = 0.5 * float(hi - lo)
        return {
            "point_estimate": float(point),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "ci95_half_width_absolute": half,
            "ci95_half_width_relative": half / abs(float(point)),
            "bootstrap_mean": float(np.mean(x)),
            "bootstrap_std": float(np.std(x, ddof=1)),
        }

    return {
        "method": "circular moving-block bootstrap within each seed; equal-weight seed mean",
        "n_replicates": int(n_replicates),
        "block_length_samples": int(block_length),
        "bootstrap_seed": int(seed),
        "c_s": ci(cs, float(np.mean([r["_recomputed"]["c_s_kinetic_pressure_ms"] for r in raws]))),
        "Z": ci(z, float(np.mean([r["_recomputed"]["Z_total"] for r in raws]))),
    }


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, timeout=5
        ).strip()
    except Exception:
        return None


def aggregate(raw_dir: Path, cases: list[str], seeds: list[int], out_path: Path,
              n_replicates: int, block_length: int, bootstrap_seed: int,
              simulation_errors: dict[str, str] | None = None) -> dict[str, Any]:
    simulation_errors = simulation_errors or {}
    result: dict[str, Any] = {
        "schema_version": "t1-multiseed/1",
        "mission_id": MISSION_ID,
        "external_task": "T1",
        "title": "2-D granular-gas sound speed/EOS multi-seed statistical calibration",
        "runner": {
            "path": "papers/dem-granular-gas-sound-speed/run.py",
            "sha256": sha256_file(HERE),
            "git_commit": _git_commit(),
        },
        "reference": {
            "ideal_gas": {
                "equation": "c_s = sqrt(2 P/rho) = v_rms = sqrt(2 k_B T/m)",
                "value_ms": ideal_c_s(1e-6, 1e-6),
                "source": "2-D monatomic ideal-gas kinetic theory (exact for the specified kT/m)",
            },
            "henderson_hard_disc": {
                "equation": "Z_H(phi) = (1 + phi^2/8)/(1 - phi)^2",
                "bibliography": HENDERSON_BIBLIOGRAPHY,
                "original_quote": HENDERSON_QUOTE,
                "cross_check_reprint": HENDERSON_REPRINT,
                "doi": "10.1080/00268977500102511",
            },
        },
        "protocol": {
            "cases": cases,
            "seeds": seeds,
            "minimum_seeds_per_case": 5,
            "bootstrap": "circular moving-block within seed, then equal-weight seed mean",
            "bootstrap_replicates": int(n_replicates),
            "bootstrap_seed": int(bootstrap_seed),
            "block_length_samples": int(block_length),
            "criteria": {
                "c_s_rel_error_max": 0.001,
                "Z_rel_error_vs_henderson_max": 0.01,
                "ci95_half_width_relative_max": 0.005,
                "all_seeds_reported": True,
                "runner_sha256_required": True,
            },
        },
        "cases": {},
        "simulation_errors": simulation_errors,
    }

    all_seeds_ok = not simulation_errors
    for case in cases:
        entries: list[dict[str, Any]] = []
        raws: list[dict[str, Any]] = []
        missing: list[int] = []
        for seed in seeds:
            path = raw_dir / f"{case}_seed{seed}.json"
            if not path.exists():
                missing.append(seed)
                continue
            raw = json.loads(path.read_text())
            if raw.get("case") != case or int(raw.get("seed")) != int(seed):
                raise ValueError(f"raw metadata mismatch for {path}")
            if raws and raw["params"] != raws[0]["params"]:
                raise ValueError(f"raw parameter mismatch for {path}")
            recomputed = recompute_from_raw(raw)
            deltas = _summary_recompute_deltas(raw["summary"], recomputed)
            max_delta = max(deltas.values())
            if max_delta > 1e-12:
                raise ValueError(f"summary/recompute mismatch for {path}: {deltas}")
            raw["_recomputed"] = recomputed
            raws.append(raw)
            entries.append({
                "seed": int(seed),
                "raw_path": str(path),
                "raw_sha256": sha256_file(path),
                "sample_count": recomputed["sample_count"],
                "c_s_kinetic_pressure_ms": recomputed["c_s_kinetic_pressure_ms"],
                "c_s_reference_ideal_gas_ms": recomputed["c_s_reference_ideal_gas_ms"],
                "c_s_rel_error": recomputed["c_s_rel_error"],
                "Z_total": recomputed["Z_total"],
                "Z_henderson_2d_hard_disc": recomputed["Z_henderson_2d_hard_disc"],
                "Z_rel_error_vs_henderson": recomputed["Z_rel_error_vs_henderson"],
                "kinetic_energy_rel_drift": recomputed["kinetic_energy_rel_drift"],
                "kinetic_energy_max_abs_rel_deviation": recomputed["kinetic_energy_max_abs_rel_deviation"],
                "momentum_final_rel_drift": recomputed["momentum_final_rel_drift"],
                "momentum_max_rel_drift": recomputed["momentum_max_rel_drift"],
                "overlap_max_over_diameter": recomputed["overlap_max_over_diameter"],
                "independent_recompute_max_abs_summary_delta": max_delta,
            })
        case_ok = len(entries) == len(seeds) and len(seeds) >= 5 and not missing
        all_seeds_ok = all_seeds_ok and case_ok
        if not raws:
            result["cases"][case] = {
                "seeds_expected": seeds, "seeds_reported": [], "missing_seeds": missing,
                "all_seeds_reported": False, "verdict": "FAIL",
            }
            continue
        point_cs = float(np.mean([e["c_s_kinetic_pressure_ms"] for e in entries]))
        point_z = float(np.mean([e["Z_total"] for e in entries]))
        c_s_ref = float(entries[0]["c_s_reference_ideal_gas_ms"])
        z_hend = float(entries[0]["Z_henderson_2d_hard_disc"])
        boot = bootstrap_ensemble(raws, n_replicates, block_length, bootstrap_seed)
        # Use the same point estimates in the CI record and in the gates.
        boot["c_s"]["point_estimate"] = point_cs
        boot["Z"]["point_estimate"] = point_z
        for key, point in (("c_s", point_cs), ("Z", point_z)):
            boot[key]["ci95_half_width_relative"] = (
                boot[key]["ci95_half_width_absolute"] / abs(point)
            )
        cs_err = abs(point_cs - c_s_ref) / c_s_ref
        z_err = abs(point_z - z_hend) / z_hend
        cs_ci = boot["c_s"]["ci95_half_width_relative"]
        z_ci = boot["Z"]["ci95_half_width_relative"]
        gates = {
            "c_s_rel_error_le_0.1pct": bool(cs_err <= 0.001),
            "Z_rel_error_le_1pct": bool(z_err <= 0.01),
            "c_s_ci95_half_width_le_0.5pct": bool(cs_ci <= 0.005),
            "Z_ci95_half_width_le_0.5pct": bool(z_ci <= 0.005),
            "at_least_5_seeds": bool(len(entries) >= 5),
            "all_seeds_reported": bool(case_ok),
        }
        case_verdict = "PASS" if all(gates.values()) else "FAIL"
        result["cases"][case] = {
            "geometry": raws[0]["params"],
            "seeds_expected": seeds,
            "seeds_reported": [e["seed"] for e in entries],
            "missing_seeds": missing,
            "all_seeds_reported": bool(case_ok),
            "point_estimates": {
                "c_s_kinetic_pressure_ms": point_cs,
                "c_s_reference_ideal_gas_ms": c_s_ref,
                "c_s_rel_error": cs_err,
                "Z_total": point_z,
                "Z_henderson_2d_hard_disc": z_hend,
                "Z_rel_error_vs_henderson": z_err,
                "kinetic_energy_rel_drift_mean_across_seeds": float(np.mean(
                    [e["kinetic_energy_rel_drift"] for e in entries])),
                "momentum_max_rel_drift_worst_seed": float(np.max(
                    [e["momentum_max_rel_drift"] for e in entries])),
            },
            "bootstrap": boot,
            "gates": gates,
            "seed_results": entries,
            "verdict": case_verdict,
        }

    runner_hash_ok = len(result["runner"]["sha256"]) == 64
    overall = all_seeds_ok and runner_hash_ok and all(
        result["cases"][c]["verdict"] == "PASS" for c in cases
    )
    result["acceptance"] = {
        "all_seeds_reported": bool(all_seeds_ok),
        "runner_sha256_present": bool(runner_hash_ok),
        "all_case_gates_pass": bool(all(result["cases"][c]["verdict"] == "PASS" for c in cases)),
        "verdict": "PASS" if overall else "FAIL",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _run_job_payload(payload: tuple[str, int, argparse.Namespace]) -> dict[str, Any]:
    """Process-pool entry point (must be top-level for pickling)."""
    case, seed, worker_args = payload
    return simulate_seed(case, seed, worker_args)


def parse_seeds(text: str) -> list[int]:
    seeds = [int(x.strip()) for x in text.split(",") if x.strip()]
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be unique")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["all", "primary", "dilute"], default="all")
    p.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--raw-dir", default="runs/t1_multiseed")
    p.add_argument("--out", default="papers/dem-granular-gas-sound-speed/data/t1_multiseed.json")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--box", type=float, default=1.0)
    p.add_argument("--phi", type=float, default=None,
                   help="primary area fraction override; dilute uses its fixed diameter")
    p.add_argument("--diameter", type=float, default=None,
                   help="diameter override for both cases (mainly for smoke tests)")
    p.add_argument("--kT", type=float, default=1e-6)
    p.add_argument("--mass", type=float, default=1e-6)
    p.add_argument("--kn", type=float, default=1e3)
    p.add_argument("--t-equil", type=float, default=1.0)
    p.add_argument("--t-meas", type=float, default=0.25)
    p.add_argument("--sample-stride", type=int, default=40)
    p.add_argument("--bootstrap-replicates", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=33498)
    p.add_argument("--block-length", type=int, default=128)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = parse_seeds(args.seeds)
    cases = list(CASE_SPECS) if args.case == "all" else [args.case]
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.bootstrap_replicates < 2:
        raise ValueError("--bootstrap-replicates must be >= 2")

    errors: dict[str, str] = {}
    if not args.aggregate_only:
        jobs = [(case, seed) for case in cases for seed in seeds]

        if args.workers == 1 or len(jobs) == 1:
            for job in jobs:
                try:
                    simulate_seed(job[0], job[1], args)
                except Exception as exc:  # preserve honest FAIL and continue other seeds
                    errors[f"{job[0]}_seed{job[1]}"] = f"{type(exc).__name__}: {exc}"
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                future_map = {
                    ex.submit(_run_job_payload, (case, seed, args)): (case, seed)
                    for case, seed in jobs
                }
                for future in concurrent.futures.as_completed(future_map):
                    job = future_map[future]
                    try:
                        future.result()
                    except Exception as exc:
                        errors[f"{job[0]}_seed{job[1]}"] = f"{type(exc).__name__}: {exc}"

    result = aggregate(
        Path(args.raw_dir), cases, seeds, Path(args.out),
        args.bootstrap_replicates, args.block_length, args.bootstrap_seed, errors,
    )
    print(f"wrote {args.out} -> {result['acceptance']['verdict']}", flush=True)
    return 0 if result["acceptance"]["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
