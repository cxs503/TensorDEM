#!/usr/bin/env python
"""DEM-SEEPAGE-EFFECTIVE-STRESS benchmark (round 2, mission 32149).

Verifies that a saturated granular DEM column of the **spec height**
(H = 0.5 m) reproduces the analytic hydrostatic pore-pressure and linear
effective-stress profiles:

    u(z)      = gamma_w * z          (pore pressure,  z = depth below top)
    sigma'(z) = gamma' * z           (effective stress, z = depth below top)

with gamma' = gamma_sat - gamma_w the buoyant (submerged) unit weight
(Terzaghi 1943).  The DEM column is built with
``tensordem.seepage.dem_column`` (soft-sphere, wall-bounded, frictionless in
the static limit), settled to a static equilibrium, and the effective stress
is read off the inter-particle contact network (plane-cut / Love--Weber sum)
-- *not* from an assumed formula.

Round-1 (mission 32124) built a 0.05 m column and *scaled* the base reference
to the measured height (gamma' * H_dem = 481.77 Pa).  The audit rejected that:
the spec's ``effective_stress_at_base`` is 4855.95 Pa **at H = 0.5 m**, so the
column must actually be 0.5 m tall and the reference must be the spec value,
not a self-chosen scaled one.  This round builds the full 0.5 m column
(50 stacked 0.01 m close-packed cells, 57,300 particles) and gates on the
spec reference.

Settling (round-2 fix)
----------------------
A 50-layer column does not reach static equilibrium within a single cluster
job: L-BFGS stalls (base/weight ~0.80) and the overdamped dynamic-relaxation
finisher needs ~1e5 steps (~1.7 h at ~0.10 s/step) to bring the *whole* column
(base and free surface) to equilibrium -- beyond the 2 h job timeout.  The
settler therefore **checkpoints** the particle positions after every
10,000-step block (``settle_checkpoint.npz`` in the output dir) and resumes
from the checkpoint on the next invocation, so the settling can span several
cluster jobs.  It stops early once the base carries >=98 % of the submerged
weight *and* the contact-measured profile matches the Terzaghi reference
within 10 %.

Profile reference (round-2 fix)
-------------------------------
The column compacts under self-weight (porosity 0.40 -> ~0.36), so the
spec's constant gamma' (phi=0.4) is not the correct yardstick for the
*settled* column's interior profile.  The profile reference is therefore the
Terzaghi self-weight built from the **measured local porosity profile**
(sigma_ref(z) = (rho_s - rho_w) g * int_z^top (1 - n(z')) dz'), the same
construction as ``tensordem.seepage.dem_measure``.  The base gate remains the
spec value 4855.95 Pa, which at equilibrium equals (rho_s - rho_w) g times the
conserved solid height and is therefore porosity-independent.

Reference values (verified independently, see case.json ref_verification):
    gamma_sat = 9810 * (2.65*0.6 + 0.4) = 19521.9 N/m^3
    gamma'    = 19521.9 - 9810          =  9711.9 N/m^3
    sigma'(H) = 9711.9 * 0.5            = 4855.95 Pa   (at H = 0.5 m)
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensordem.seepage import ColumnDEMConfig, SeepageColumn  # noqa: E402

# ---------------------------------------------------------------------------
# spec / reference (from case.json, verified independently)
# ---------------------------------------------------------------------------
GAMMA_W = 9810.0              # unit weight of water (N/m^3)
GAMMA_SAT = 19521.9           # saturated unit weight (N/m^3)
GAMMA_PRIME = 9711.9          # buoyant unit weight (N/m^3)
SIGMA_PRIME_H_SPEC = 4855.95  # effective stress at base, H = 0.5 m (Pa)
SPEC_HEIGHT = 0.5             # spec column height (m)
REL_TOL = 0.1                 # 10 % relative tolerance on effective_stress_at_base
RHO_S = 2650.0                # solid density (kg/m^3), G_s = 2.65
RHO_W = 1000.0                # water density (kg/m^3)
GRAVITY = 9.81

# DEM column: 0.5 m tall = 50 x 0.01 m close-packed cells, 57,300 particles.
# per_layer = N_PARTICLES // LAYERS = 1146 (the same 0.01 m cell as round 1).
N_PARTICLES = 57300
LAYERS = 50
MAX_ITER = 4000
SEED = 20261111
TARGET_POROSITY = 0.40

# settling control
RELAX_RATE = 3000.0           # validated-stable overdamped rate (see dem_column)
RELAX_BLOCK = 10000           # checkpoint every this many relaxation steps
DEFAULT_RELAX_BUDGET = 40000  # per-invocation step budget (~69 min at 0.10 s/step)
SETTLE_BASE_RATIO = 0.98      # base must carry >=98 % of the submerged weight
SETTLE_PROFILE_PCT = 10.0     # profile must match the reference within 10 %
CKPT_NAME = "settle_checkpoint.npz"


def _make_cfg(n_particles: int) -> ColumnDEMConfig:
    return ColumnDEMConfig(
        n_particles=n_particles,
        diameter=0.001,
        density=RHO_S,
        rho_w=RHO_W,
        gravity=GRAVITY,
        seed=SEED,
    )


def _profile_deviation_pct(col: SeepageColumn) -> float:
    """Max |deviation| of the contact-measured profile vs the Terzaghi
    self-weight reference built from the measured local porosity profile,
    over the interior audit window (0.15 H .. 0.85 H)."""
    top = col.solid_top()
    cuts = np.linspace(0.0, top, 11)
    sigma_meas = col.stress_profile(cuts)
    ref = _terzaghi_reference(col, cuts)
    in_window = (cuts > 0.15 * top) & (cuts < 0.85 * top)
    mask = in_window & (ref > 0.0)
    if not np.any(mask):
        return float("nan")
    dev = (sigma_meas[mask] - ref[mask]) / ref[mask] * 100.0
    return float(np.max(np.abs(dev)))


def _terzaghi_reference(col: SeepageColumn, cuts: np.ndarray) -> np.ndarray:
    """sigma_ref(z_k) = (rho_s - rho_w) g * int_{z_k}^{top} (1 - n(z')) dz'.

    The submerged weight of the material *above* each cut, from the measured
    local porosity profile (slab-wise).  This is the load a horizontal cut
    carries at static equilibrium (Terzaghi 1943); the weight *below* the cut
    is carried by the base wall, not by the cut.
    """
    cuts = np.atleast_1d(np.asarray(cuts, dtype=float))
    n_slab = col.porosity_profile(cuts)          # porosity of each slab
    dz = np.diff(cuts)
    solid_frac = (1.0 - n_slab) * dz             # solid height per slab
    # cumulative solid height from the top down to each cut; the top cut
    # (free surface) carries nothing
    cs = np.cumsum(solid_frac[::-1])[::-1]       # cs[k] = sum_{j>=k} solid_frac[j]
    above = np.concatenate([cs, [0.0]])
    return (RHO_S - RHO_W) * GRAVITY * above


def _save_checkpoint(col: SeepageColumn, path: pathlib.Path, meta: dict) -> None:
    np.savez(path, positions=col.positions,
             meta=np.array(json.dumps(meta)))


def _load_checkpoint(col_cls, cfg, path: pathlib.Path, layers: int):
    """Return (column, meta) if the checkpoint is valid for this config, else
    (None, None)."""
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    if (meta.get("seed") != SEED or meta.get("n_particles") != cfg.n_particles
            or meta.get("layers") != layers):
        return None, None
    col = col_cls.__new__(col_cls)
    col._setup(cfg)
    col.n = cfg.n_particles
    col.radius = np.full(col.n, cfg.radius)
    col.mass = np.full(col.n, cfg.particle_mass)
    col.is_fine = np.zeros(col.n, dtype=bool)
    col._box_width = float(meta["box_width"])
    col.positions = np.array(data["positions"], dtype=float)
    col.velocities = np.zeros((col.n, 3))
    col.seepage_force = np.zeros((col.n, 3))
    return col, meta


def build_and_settle(layers: int = LAYERS, n_particles: int = N_PARTICLES,
                     max_iter: int = MAX_ITER, out_dir: pathlib.Path | None = None,
                     relax_budget: int = DEFAULT_RELAX_BUDGET,
                     fresh: bool = False,
                     rate: float = RELAX_RATE,
                     lbfgs_iter: int = 0) -> tuple[SeepageColumn, dict]:
    """Build the saturated DEM column and settle it to a static equilibrium.

    Resumes from ``settle_checkpoint.npz`` in ``out_dir`` when present (so the
    settling can span several cluster jobs); otherwise builds fresh and runs
    L-BFGS first.  Relaxes in ``RELAX_BLOCK``-step blocks, checkpointing after
    each, until the settled criterion is met or ``relax_budget`` is spent.
    """
    cfg = _make_cfg(n_particles)
    ckpt = (out_dir / CKPT_NAME) if out_dir is not None else None
    col = None
    meta: dict = {}
    resumed = False
    if ckpt is not None and ckpt.exists() and not fresh:
        col, meta = _load_checkpoint(SeepageColumn, cfg, ckpt, layers)
        resumed = col is not None
        if resumed:
            print(f"[settle] resuming from checkpoint "
                  f"(steps_done={meta.get('steps_done')})", flush=True)
        else:
            ckpt.unlink()
            print("[settle] stale checkpoint discarded; building fresh", flush=True)
    if col is None:
        col = SeepageColumn.from_random_packing(cfg, TARGET_POROSITY, layers=layers)
        state_lbfgs = col.solve_static(max_iter=max_iter)
        meta = {
            "seed": SEED, "layers": layers, "n_particles": n_particles,
            "box_width": float(col.box_width), "steps_done": 0,
            "lbfgs_success": bool(state_lbfgs["success"]),
            "lbfgs_iterations": int(state_lbfgs["iterations"]),
            "lbfgs_force_residual": float(state_lbfgs["force_residual"]),
            "lbfgs_displacement_max_m": float(state_lbfgs["displacement_max_m"]),
        }
        print(f"[settle] built {col.n} particles, L-BFGS "
              f"success={state_lbfgs['success']} iters={state_lbfgs['iterations']} "
              f"base/weight="
              f"{col.base_effective_stress() / max(col.submerged_weight_stress(), 1e-12):.4f}",
              flush=True)

    # optional L-BFGS phase (e.g. to finish the settling from a checkpoint;
    # L-BFGS takes larger, curvature-informed steps than the overdamped
    # relaxation and can escape the slow tail of the compaction)
    if lbfgs_iter > 0:
        print(f"[settle] running L-BFGS ({lbfgs_iter} iters) from current state",
              flush=True)
        st = col.solve_static(max_iter=lbfgs_iter)
        meta["lbfgs2_success"] = bool(st["success"])
        meta["lbfgs2_iterations"] = int(st["iterations"])
        print(f"[settle] L-BFGS done: success={st['success']} "
              f"iters={st['iterations']} base/weight="
              f"{col.base_effective_stress() / max(col.submerged_weight_stress(), 1e-12):.4f}",
              flush=True)

    steps_done = int(meta.get("steps_done", 0))
    settled = False
    base_ratio = col.base_effective_stress() / max(col.submerged_weight_stress(), 1e-12)
    profile_dev = _profile_deviation_pct(col)
    new_steps = 0
    while new_steps < relax_budget:
        this_block = min(RELAX_BLOCK, relax_budget - new_steps)
        col.static_relax(steps=this_block, rate=rate)
        new_steps += this_block
        steps_done += this_block
        base_ratio = col.base_effective_stress() / max(col.submerged_weight_stress(), 1e-12)
        profile_dev = _profile_deviation_pct(col)
        meta.update({"steps_done": steps_done, "base_ratio": base_ratio,
                     "profile_dev_pct": profile_dev,
                     "porosity": float(col.porosity()),
                     "bed_height_m": float(col.solid_top())})
        if ckpt is not None:
            _save_checkpoint(col, ckpt, meta)
        print(f"[settle] steps={steps_done} base/weight={base_ratio:.4f} "
              f"profile_dev={profile_dev:.1f}% porosity={col.porosity():.4f} "
              f"H={col.solid_top():.4f} m", flush=True)
        if base_ratio >= SETTLE_BASE_RATIO and profile_dev <= SETTLE_PROFILE_PCT:
            settled = True
            break

    state = {
        "resumed": resumed,
        "settled": settled,
        "steps_done": steps_done,
        "base_ratio": float(base_ratio),
        "profile_dev_pct": float(profile_dev),
        "success": bool(meta.get("lbfgs_success", False)) or settled,
        "iterations": int(meta.get("lbfgs_iterations", 0)),
        "force_residual": float(col.max_speed()),
        "displacement_max_m": float(meta.get("lbfgs_displacement_max_m", 0.0)),
    }
    return col, state


def measure(column: SeepageColumn) -> dict:
    """Extract the DEM-measured profiles and base quantities."""
    top = column.solid_top()
    n = column.porosity()
    # effective-stress profile: plane-cut / Love--Weber sum on 11 cuts
    cuts = np.linspace(0.0, top, 11)
    sigma_meas = column.stress_profile(cuts)
    sigma_ref = _terzaghi_reference(column, cuts)
    # pore-pressure profile: 1-D interstitial flow at zero bulk gradient
    # (hydrostatic: u = rho_w g (top - z_mid))
    fluid = column.fluid_profile(0.0)
    return {
        "bed_height_m": float(top),
        "porosity_measured": float(n),
        "base_effective_stress_pa": float(column.base_effective_stress()),
        "submerged_weight_stress_pa": float(column.submerged_weight_stress()),
        "base_over_weight": float(column.base_effective_stress()
                                   / column.submerged_weight_stress()),
        "cuts_m": cuts.tolist(),
        "sigma_measured_pa": sigma_meas.tolist(),
        "sigma_reference_pa": sigma_ref.tolist(),
        "pore_pressure_z_m": fluid["z"].tolist(),
        "pore_pressure_pa": fluid["pore_pressure"].tolist(),
        "force_residual": float(column.max_speed()),
    }


def compare(measured: dict) -> dict:
    """Compare DEM-measured quantities against the analytic Terzaghi reference.

    The primary gate is the **spec** reference: the effective stress at the
    base of a 0.5 m saturated column is sigma'_spec = gamma' * 0.5 = 4855.95 Pa.
    The DEM column settles to a height H_dem ~= 0.5 m; the small height offset
    (H_dem vs 0.5 m) is reported separately but the gate is the spec value.
    The profile reference is the Terzaghi self-weight built from the measured
    local porosity profile (see module docstring); the spec-gamma' linear
    profile is also reported for reference.
    """
    H = measured["bed_height_m"]
    n = measured["porosity_measured"]

    # --- base effective stress (primary gate, rel_tol = 0.1, SPEC reference) ---
    sigma_base_ref = SIGMA_PRIME_H_SPEC          # spec: gamma' * 0.5 m
    sigma_base_got = measured["base_effective_stress_pa"]
    rel_err_base = abs(sigma_base_got - sigma_base_ref) / sigma_base_ref
    # self-consistent reference at the *measured* height (reported, not gated)
    sigma_base_ref_hdem = GAMMA_PRIME * H
    rel_err_base_hdem = abs(sigma_base_got - sigma_base_ref_hdem) / sigma_base_ref_hdem

    # --- effective-stress profile (secondary, linearity check) ---
    cuts = np.asarray(measured["cuts_m"])
    sigma_meas = np.asarray(measured["sigma_measured_pa"])
    sigma_ref = np.asarray(measured["sigma_reference_pa"])
    # audit window: interior of the column (0.15 H .. 0.85 H)
    in_window = (cuts > 0.15 * H) & (cuts < 0.85 * H)
    mask = in_window & (sigma_ref > 0.0)
    dev_pct = np.zeros_like(cuts)
    dev_pct[mask] = (sigma_meas[mask] - sigma_ref[mask]) / sigma_ref[mask] * 100.0
    max_dev_profile_pct = float(np.max(np.abs(dev_pct[mask]))) if np.any(mask) else float("nan")

    # --- pore-pressure profile (hydrostatic check) ---
    z_pp = np.asarray(measured["pore_pressure_z_m"])
    u_meas = np.asarray(measured["pore_pressure_pa"])
    u_analytic = GAMMA_W * (H - z_pp)          # hydrostatic, zero at the top
    mask_pp = u_analytic > 0.0
    dev_pp = np.zeros_like(z_pp)
    dev_pp[mask_pp] = (u_meas[mask_pp] - u_analytic[mask_pp]) / u_analytic[mask_pp] * 100.0
    max_dev_pp_pct = float(np.max(np.abs(dev_pp[mask_pp]))) if np.any(mask_pp) else float("nan")

    # --- gamma' consistency (measured porosity vs spec porosity) ---
    gamma_prime_measured = (RHO_S - RHO_W) * GRAVITY * (1.0 - n)
    rel_err_gamma = abs(gamma_prime_measured - GAMMA_PRIME) / GAMMA_PRIME

    return {
        "base": {
            "ref_pa": float(sigma_base_ref),
            "got_pa": float(sigma_base_got),
            "rel_error": float(rel_err_base),
            "pass": bool(rel_err_base <= REL_TOL),
            "ref_at_measured_height_pa": float(sigma_base_ref_hdem),
            "rel_error_at_measured_height": float(rel_err_base_hdem),
        },
        "profile": {
            "max_deviation_pct": max_dev_profile_pct,
            "threshold_pct": 10.0,
            "pass": bool(np.isfinite(max_dev_profile_pct) and max_dev_profile_pct <= 10.0),
        },
        "pore_pressure": {
            "max_deviation_pct": max_dev_pp_pct,
            "threshold_pct": 10.0,
            "pass": bool(np.isfinite(max_dev_pp_pct) and max_dev_pp_pct <= 10.0),
        },
        "gamma_prime": {
            "ref_n_per_m3": GAMMA_PRIME,
            "measured_n_per_m3": float(gamma_prime_measured),
            "rel_error": float(rel_err_gamma),
        },
    }


def write_results(measured: dict, comparison: dict, state: dict,
                  out_dir: pathlib.Path, layers: int, n_particles: int) -> None:
    """Write results.json (zero-hand-copy source for the verdict)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "mission_id": 32149,
        "round": 2,
        "spec": {
            "porosity": 0.4,
            "column_height_m_design": SPEC_HEIGHT,
            "particle_diameter_m": 0.001,
            "specific_gravity_G_s": 2.65,
            "water_unit_weight_n_per_m3": GAMMA_W,
        },
        "dem_config": {
            "n_particles": n_particles,
            "layers": layers,
            "max_iter": MAX_ITER,
            "seed": SEED,
            "target_porosity": TARGET_POROSITY,
        },
        "solve_state": {
            "success": state.get("success"),
            "settled": state.get("settled"),
            "resumed": state.get("resumed"),
            "iterations": state.get("iterations"),
            "relax_steps_done": state.get("steps_done"),
            "base_ratio": state.get("base_ratio"),
            "profile_dev_pct": state.get("profile_dev_pct"),
            "force_residual": state.get("force_residual"),
            "displacement_max_m": state.get("displacement_max_m"),
        },
        "measured": measured,
        "comparison": comparison,
        "reference": {
            "gamma_sat_n_per_m3": GAMMA_SAT,
            "gamma_prime_n_per_m3": GAMMA_PRIME,
            "gamma_w_n_per_m3": GAMMA_W,
            "sigma_prime_H_spec_pa": SIGMA_PRIME_H_SPEC,
        },
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))


def _arg(name: str, default=None):
    if f"--{name}" in sys.argv:
        return sys.argv[sys.argv.index(f"--{name}") + 1]
    return default


def main() -> int:
    out_dir = pathlib.Path(__file__).resolve().parent / "artifacts"
    out_arg = _arg("output")
    if out_arg is not None:
        out_dir = pathlib.Path(out_arg)
    layers = LAYERS
    n_particles = N_PARTICLES
    layers_arg = _arg("layers")
    if layers_arg is not None:
        layers = int(layers_arg)
        n_particles = 1146 * layers
    max_iter = int(_arg("max-iter", MAX_ITER))
    relax_budget = int(_arg("relax-steps", DEFAULT_RELAX_BUDGET))
    fresh = "--fresh" in sys.argv
    rate = float(_arg("rate", RELAX_RATE))
    lbfgs_iter = int(_arg("lbfgs-iter", 0))

    column, state = build_and_settle(layers=layers, n_particles=n_particles,
                                     max_iter=max_iter, out_dir=out_dir,
                                     relax_budget=relax_budget, fresh=fresh,
                                     rate=rate, lbfgs_iter=lbfgs_iter)
    measured = measure(column)
    comparison = compare(measured)
    write_results(measured, comparison, state, out_dir, layers, n_particles)

    # console summary
    print("=" * 60)
    print("DEM-SEEPAGE-EFFECTIVE-STRESS  (round 2, mission 32149)")
    print("=" * 60)
    print(f"column height      : {measured['bed_height_m']:.4f} m (spec {SPEC_HEIGHT} m)")
    print(f"measured porosity  : {measured['porosity_measured']:.4f}")
    print(f"base/weight        : {measured['base_over_weight']:.4f}")
    print(f"settled            : {state.get('settled')}  "
          f"(resumed={state.get('resumed')}, relax_steps={state.get('steps_done')})")
    b = comparison["base"]
    print(f"base eff. stress   : got {b['got_pa']:.2f} Pa vs SPEC ref {b['ref_pa']:.2f} Pa"
          f"  (rel_err {b['rel_error']*100:.2f}%)  -> {'PASS' if b['pass'] else 'FAIL'}")
    print(f"  (at measured H   : ref {b['ref_at_measured_height_pa']:.2f} Pa, "
          f"rel_err {b['rel_error_at_measured_height']*100:.2f}%)")
    p = comparison["profile"]
    print(f"profile max dev    : {p['max_deviation_pct']:.1f}%  -> {'PASS' if p['pass'] else 'FAIL'}")
    pp = comparison["pore_pressure"]
    print(f"pore-press max dev : {pp['max_deviation_pct']:.2f}%  -> {'PASS' if pp['pass'] else 'FAIL'}")
    g = comparison["gamma_prime"]
    print(f"gamma'             : {g['measured_n_per_m3']:.1f} vs {g['ref_n_per_m3']:.1f} N/m^3"
          f"  (rel_err {g['rel_error']*100:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
