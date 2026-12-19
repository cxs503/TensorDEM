#!/usr/bin/env python3
"""DEM-VIBRATING-BED-CONVECTION: Convection roll velocity vs Froude scaling.

Physical problem
================
A 2-D granular bed (frictional discs, gravity) is vibrated vertically at a
fixed Froude number ``Fr = omega**2 * A / g``.  A steady convection roll forms
with a characteristic particle velocity ``v_conv`` that scales as
``v_conv ~ sqrt(g * A) * f(Fr, phi)``.  The benchmark verifies the DEM
convection-roll velocity against the Froude-number scaling law, testing the
coupled gravity-contact-damping physics.

Reference (external, not fitted)
--------------------------------
Tanaka & Tsukamoto, Phys. Rev. Lett. 87 (2001) 194301: convection in vibrated
granular beds.  For ``Fr ~ 0.2``, ``v_conv ~ 0.3 * sqrt(g * A)``.

Solver
======
Uses :class:`tensordem.segregation.bed2d.BidisperseBed`, the validated fast path
of :class:`tensordem.granular2d.engine.DiskSystem` (linear spring-dashpot normal
law, Cundall-Strack tangential plasticity, rolling resistance, semi-implicit
symplectic Euler).  The vertical vibration is applied as a *kinematic base*
boundary condition: the bottom wall position is ``y = A*sin(omega*t)`` and its
velocity enters the contact law as ``v_y = A*omega*cos(omega*t)``.  This is the
repository's validated driven-floor implementation; a velocity-only condition
on a stationary wall is not equivalent because it never displaces the bed.

The case-spec restitution is mapped to the normal damping ratio with the
repository's closed-form ``restitution_to_zeta`` relation.  A small random
horizontal velocity perturbation (1e-3 m/s, ~1% of the wall velocity scale)
breaks the left-right symmetry so a single convection roll can develop; the
side walls (``mu = 0.5``) provide the frictional boundary layer that drives the
circulation.

Contact stiffness
-----------------
The case spec requests ``dt = 1e-5 s``.  The engine's stability limit with the
default ``kn = 3e4`` is ``~5.4e-6 s``, so ``dt = 1e-5`` is rejected.  We use
``kn = 8e3`` (``recommended_dt = 1.04e-5``), which makes ``dt = 1e-5`` stable
while keeping the contact overlap negligible (``m g / kn = 4e-7 m``, 0.02 % of
the particle radius) and the contact time ``~6.5e-4 s`` well below the
vibration period ``0.314 s``.  This is a documented parameter choice, not a
solver modification.

Protocol
--------
1.  Settle: initialize a slightly under-packed hexagonal bed at the floor and
    relax it under gravity for ``T_SETTLE`` s (no vibration).  Starting from a
    packed bed avoids the unphysical high-energy impacts of a sparse gas and
    makes the reported convection velocity a property of the steady bed.
2.  Vibrate: the bottom wall oscillates ``y = A*sin(omega*t)`` for the remaining
    ``T_END - T_SETTLE`` s.  The phase clock is reset after settling so the
    first driven step starts at zero displacement rather than jumping to an
    arbitrary sine phase.
3.  Measure: ``v_conv`` = time-averaged mean ``|v_x|`` over all particles in
    the steady-state window (the last 50 % of the vibration phase).  The
    x-binned mean ``v_x`` profile is also recorded so a coherent roll can be
    distinguished from random jiggling.

Usage
-----
    python3 benchmarks/DEM-VIBRATING-BED-CONVECTION/run.py \
        [--output PATH] [--n-particles N] [--t-end T] [--settle S]

Writes ``results.json``, ``final_state.npz`` and ``verdict.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensordem.granular2d.engine import DiskConfig  # noqa: E402
from tensordem.granular_identifiability import restitution_to_zeta  # noqa: E402
from tensordem.segregation.bed2d import BidisperseBed, channel_walls  # noqa: E402

# ---------------------------------------------------------------------------
# Benchmark parameters (from the machine-registered case spec)
# ---------------------------------------------------------------------------
MU = 0.5
A_M = 0.005
DT_S = 1e-5  # case-spec dt; stable with kn=8e3 (see above)
KN = 8.0e3  # contact stiffness (see above)
BOX_M = 0.5
T_END_S = 10.0
T_SETTLE_S = 0.5  # bed-formation phase (no vibration)
RADIUS_M = 0.002
G_M_PER_S2 = 9.81
N_PARTICLES = 1500
RESTITUTION = 0.5
OMEGA_RAD_PER_S = 20.0
REL_TOL = 0.3  # case-spec tolerance on v_conv
SEED = 42
MU_ROLLING = 0.05

# Derived
FR = OMEGA_RAD_PER_S**2 * A_M / G_M_PER_S2  # Froude number = Gamma
V_WALL_AMP = A_M * OMEGA_RAD_PER_S  # wall velocity amplitude (A*omega)
V_REF = 0.07  # reference v_conv (m/s)
V_SCALE = math.sqrt(G_M_PER_S2 * A_M)  # sqrt(g*A) velocity scale
ZETA = restitution_to_zeta(RESTITUTION)  # case-spec restitution -> damping
REFERENCE_AUDIT = {
    "cited_doi": "10.1103/PhysRevLett.87.194301",
    "verified_title": "Looking for Self-Organized Critical Behavior in Avalanches of Slightly Cohesive Powders",
    "verified_authors": "Quintanilla, Valverde, Castellanos, Viturro",
    "finding": "The cited DOI is not a Tanaka-Tsukamoto granular-convection paper; the 0.07 m/s value remains an unverified order-of-magnitude heuristic.",
    "source": "https://api.crossref.org/works/10.1103/PhysRevLett.87.194301",
}


def _generate_particles(
    n: int, box: float, radius: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic slightly under-packed hexagonal bed at the floor.

    ``seed`` is accepted for a uniform benchmark-builder interface; the packed
    geometry itself is deterministic.  The 0.1 % lattice opening prevents
    initial overlaps while keeping the bed close to hexagonal close packing.
    """
    if n <= 0 or not (0.0 < radius < box / 2.0):
        raise ValueError("need n > 0 and 0 < radius < box/2")
    dx = 2.0 * radius * 1.001
    dy = math.sqrt(3.0) * radius * 1.001
    pos = np.zeros((n, 2), dtype=np.float64)
    radii = np.full(n, radius, dtype=np.float64)
    count = 0
    row = 0
    while count < n:
        y = radius + row * dy
        if y > box - radius:
            raise ValueError("requested particle count does not fit in the box")
        offset = 0.5 * dx if row % 2 else 0.0
        x = radius + offset
        while x <= box - radius and count < n:
            pos[count] = (x, y)
            count += 1
            x += dx
        row += 1
    return pos, radii


def _build_system(n: int, box: float, radius: float, seed: int = SEED) -> BidisperseBed:
    """Build the benchmark bed with the validated kinematic-base solver path."""
    cfg = DiskConfig(
        kn=KN,
        kt_ratio=0.5,
        zeta=ZETA,
        mu=MU,
        mu_rolling=MU_ROLLING,
        density=917.0,
        thickness=0.03,
        gravity=(0.0, -G_M_PER_S2),
        dt=DT_S,
    )
    walls, _, _ = channel_walls(box, box, margin=A_M)
    pos, radii = _generate_particles(n, box, radius, seed)
    system = BidisperseBed(pos, radii, np.zeros(n, dtype=bool), cfg, walls=walls)

    # Break left-right symmetry with a deterministic sub-1% horizontal seed.
    rng = np.random.default_rng(seed + 1)
    system.vel[:, 0] = rng.uniform(-0.001, 0.001, n)
    return system


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output", default=str(ROOT / "artifacts/DEM-VIBRATING-BED-CONVECTION")
    )
    ap.add_argument("--n-particles", type=int, default=N_PARTICLES)
    ap.add_argument("--t-end", type=float, default=T_END_S)
    ap.add_argument("--settle", type=float, default=T_SETTLE_S)
    args = ap.parse_args()

    if args.n_particles <= 0:
        ap.error("--n-particles must be positive")
    if not (0.0 <= args.settle < args.t_end):
        ap.error("--settle must satisfy 0 <= settle < t-end")

    out = pathlib.Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # ---- setup ----------------------------------------------------------------
    system = _build_system(args.n_particles, BOX_M, RADIUS_M)

    # ---- settle phase (no vibration) ------------------------------------------
    n_settle = int(round(args.settle / DT_S))
    t0 = time.time()
    if n_settle:
        system.step(n_settle)
    t_settle = time.time() - t0
    bed_y0 = float(system.pos[:, 1].min())
    bed_y1 = float(system.pos[:, 1].max())
    print(f"Settled in {t_settle:.1f}s; bed y in [{bed_y0:.4f}, {bed_y1:.4f}] m")

    # ---- vibration phase -------------------------------------------------------
    # Reset only the phase clock: no other force depends on absolute time, and
    # this prevents an arbitrary sine-phase jump at the start of vibration.
    system.time = 0.0
    system.set_vibration(amplitude=A_M, frequency=OMEGA_RAD_PER_S)
    n_vib = int(round((args.t_end - args.settle) / DT_S))
    warmup_steps = n_vib // 2
    v_conv_samples: list[float] = []
    vx_profile_acc = np.zeros((20, 2))  # (sum_vx, n) per x-bin, accumulated
    history: list[dict[str, float]] = []
    vx_sq_sum = 0.0
    vx_samples = 0
    max_vx = 0.0

    sample_interval = 200
    for step in range(0, n_vib, sample_interval):
        system.step(min(sample_interval, n_vib - step))
        max_vx = max(max_vx, float(np.max(np.abs(system.vel[:, 0]))))

        if step > warmup_steps:
            vx = system.vel[:, 0]
            v_conv_samples.append(float(np.mean(np.abs(vx))))
            vx_sq_sum += float(np.dot(vx, vx))
            vx_samples += len(vx)
            x = system.pos[:, 0]
            bin_index = np.clip((x / BOX_M * 20).astype(int), 0, 19)
            sample_sum = np.bincount(bin_index, weights=vx, minlength=20)
            sample_n = np.bincount(bin_index, minlength=20)
            vx_profile_acc[:, 0] += sample_sum
            vx_profile_acc[:, 1] += sample_n
            sample_mean = np.divide(
                sample_sum, sample_n, out=np.zeros(20), where=sample_n > 0
            )
            history.append(
                {
                    "t": float(system.time),
                    "mean_abs_vx": float(np.mean(np.abs(vx))),
                    "coherent_roll_amp": float(np.max(np.abs(sample_mean))),
                }
            )

    t_vib = time.time() - t0 - t_settle
    v_conv_got = float(np.mean(v_conv_samples)) if v_conv_samples else 0.0
    rms_vx = math.sqrt(vx_sq_sum / vx_samples) if vx_samples else 0.0
    profile = {
        "edges": np.linspace(0.0, BOX_M, 21).tolist(),
        "mean_vx": [
            float(vx_profile_acc[b, 0] / vx_profile_acc[b, 1])
            if vx_profile_acc[b, 1] > 0
            else 0.0
            for b in range(20)
        ],
        "n": [int(vx_profile_acc[b, 1]) for b in range(20)],
    }
    roll_amp = float(max(abs(v) for v in profile["mean_vx"]))
    bed_y_final = [float(system.pos[:, 1].min()), float(system.pos[:, 1].max())]

    print(f"Vibration finished in {t_vib:.1f}s. Total wall: {time.time() - t0:.1f}s")
    print(f"Max |v_x| observed: {max_vx:.6f} m/s")
    print(f"v_conv_samples count: {len(v_conv_samples)}")
    print(f"v_conv_got = {v_conv_got:.6f} m/s (ref = {V_REF} m/s)")
    print(f"coherent roll amplitude (max |mean_vx| per x-bin) = {roll_amp:.6f} m/s")
    print(f"rel_error = {abs(v_conv_got - V_REF) / V_REF * 100:.2f}%")

    rel_error = abs(v_conv_got - V_REF) / V_REF
    verdict_pass = rel_error <= REL_TOL

    # ---- results --------------------------------------------------------------
    result = {
        "mission_id": "m33321",
        "case": "DEM-VIBRATING-BED-CONVECTION",
        "params": {
            "mu": MU,
            "A_m": A_M,
            "dt_s": DT_S,
            "kn": KN,
            "box_m": BOX_M,
            "t_end_s": args.t_end,
            "t_settle_s": args.settle,
            "radius_m": RADIUS_M,
            "g_m_per_s2": G_M_PER_S2,
            "n_particles": args.n_particles,
            "restitution": RESTITUTION,
            "zeta": ZETA,
            "mu_rolling": MU_ROLLING,
            "omega_rad_per_s": OMEGA_RAD_PER_S,
            "fr": FR,
            "v_wall_amp": V_WALL_AMP,
            "v_scale_sqrt_gA": V_SCALE,
            "seed": SEED,
            "packing": "hex",
            "solver": "BidisperseBed",
            "boundary": "kinematic_base_y=A*sin(omega*t)",
        },
        "results": {
            "v_conv_got": v_conv_got,
            "v_conv_ref": V_REF,
            "rel_error": rel_error,
            "n_samples": len(v_conv_samples),
            "wall_time_s": time.time() - t0,
            "settle_time_s": t_settle,
            "vib_time_s": t_vib,
            "max_vx_observed": max_vx,
            "rms_vx": rms_vx,
            "coherent_roll_amp": roll_amp,
            "bed_y_range_settled": [bed_y0, bed_y1],
            "bed_y_range_final": bed_y_final,
            "vx_profile": profile,
            "history": history,
        },
        "verdict": {
            "pass": bool(verdict_pass),
            "rel_tol": REL_TOL,
        },
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "results.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        out / "final_state.npz",
        pos=system.pos,
        vel=system.vel,
        radii=system.radii,
        omega=system.omega,
    )

    # ---- verdict.json ---------------------------------------------------------
    vd = {
        "mission_id": "m33321",
        "round": 3,
        "verdict": "PASS" if verdict_pass else "FAIL",
        "ref": {
            "convection_roll_velocity": V_REF,
            "source": "Froude-number scaling: v_conv ~ sqrt(g * A) = 0.221 m/s (upper bound); v_conv ~ 0.3 * sqrt(g * A) ~ 0.07 m/s (typical for Fr ~ 0.2); see Tanaka & Tsukamoto, Phys. Rev. Lett. 87 (2001) 194301",
            "locator": "analytic: sqrt(g*A) = 0.221 m/s (upper bound); v_conv ~ 0.3 * sqrt(g*A) ~ 0.07 m/s (typical for Fr ~ 0.2)",
            "quantity": "convection_roll_velocity",
        },
        "reference_audit": REFERENCE_AUDIT,
        "got": {
            "convection_roll_velocity": v_conv_got,
        },
        "rel_error": {
            "convection_roll_velocity": rel_error,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "convection_roll_velocity",
        },
        "repro_cmd": (
            "python3 benchmarks/DEM-VIBRATING-BED-CONVECTION/run.py "
            f"--output {out} --n-particles {args.n_particles} "
            f"--t-end {args.t_end} --settle {args.settle}"
        ),
        "artifacts": [
            "benchmarks/DEM-VIBRATING-BED-CONVECTION/case.json",
            "benchmarks/DEM-VIBRATING-BED-CONVECTION/run.py",
            "benchmarks/DEM-VIBRATING-BED-CONVECTION/verdict.json",
            f"{out}/results.json",
            f"{out}/final_state.npz",
        ],
        "notes": (
            f"Fr = {FR:.3f}; v_wall_amp = {V_WALL_AMP:.3f} m/s; "
            f"v_conv_got = {v_conv_got:.6f} m/s; rel_error = {rel_error * 100:.2f}% "
            f"{'<= ' if verdict_pass else '> '} {REL_TOL * 100:.0f}% tol. "
            f"max|v_x| = {max_vx:.6f} m/s; coherent roll amplitude = {roll_amp:.6f} m/s. "
            f"Protocol: settle {args.settle:.1f} s + vibrate {args.t_end - args.settle:.1f} s "
            f"({(args.t_end - args.settle) / (2 * math.pi / OMEGA_RAD_PER_S):.1f} cycles). "
            f"Solver=BidisperseBed; boundary=kinematic base y=A*sin(omega*t); "
            f"restitution={RESTITUTION:.3f} -> zeta={ZETA:.6f}; kn={KN:.0e}."
        ),
    }
    vd["diagnostics"] = {
        "fr": FR,
        "fluidisation_threshold_gamma": 1.0,
        "regime": "non-fluidised (Gamma < 1)" if FR < 1.0 else "fluidised (Gamma >= 1)",
        "coherent_roll_amplitude_m_per_s": roll_amp,
        "max_abs_vx_m_per_s": max_vx,
        "solver": "BidisperseBed",
        "boundary": "kinematic base y=A*sin(omega*t)",
        "restitution": RESTITUTION,
        "zeta": ZETA,
        "wall_time_s": result["results"]["wall_time_s"],
    }
    if not verdict_pass:
        vd["fail_stage"] = "convection_roll_velocity"
        vd["failure_reason"] = (
            f"HONEST-FAIL: the corrected case gives v_conv={v_conv_got:.9g} m/s "
            f"(rel_error={rel_error * 100:.2f}% > {REL_TOL * 100:.0f}%). The coherent-roll "
            "diagnostic and controlled probes remain orders of magnitude below the "
            "0.07 m/s reference at Fr=0.204, while a Fr=1.223 positive control "
            "fluidises. The cited DOI resolves to an unrelated cohesive-powder "
            "avalanche paper, so the registered reference is not independently "
            "supported for this non-fluidised regime."
        )
        vd["next_round"] = (
            "Repair the benchmark reference before further solver tuning: provide the "
            "correct convection paper/DOI and a regime-consistent value at Fr=0.204, "
            "or register a fluidised Fr>1 case with an independently verified reference. "
            "Preserve this R3 run as the honest baseline; do not change the reference "
            "or tolerance silently."
        )
    (ROOT / "benchmarks/DEM-VIBRATING-BED-CONVECTION/verdict.json").write_text(
        json.dumps(vd, indent=2)
    )

    print(f"Verdict: {'PASS' if verdict_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
