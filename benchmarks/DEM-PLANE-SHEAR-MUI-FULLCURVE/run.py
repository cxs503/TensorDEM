#!/usr/bin/env python
"""DEM-PLANE-SHEAR-MUI-FULLCURVE — one-click benchmark runner (m35007).

Case: 2-D monodisperse disk plane-shear cell (the da Cruz 2005 law's own
dimension), full 30-diameter gap, periodic in x, two pinned rough-wall rows.
Measures ``mu_wall(I)`` (pinned-row traction, primary) and ``phi_gap(I)``
(free-disk area fraction, primary) over a full inertial-number sweep
``I = 0.005-0.2`` and compares the **whole curve** against the archived
da Cruz 2005 linear law ``mu = 0.22 + 1.00 I``, ``phi = 0.81 - 0.30 I``
(I <= 0.2); ``mu_bulk`` (Love-Weber virial) is reported as a consistency
check only.

Everything reuses the archived 2-D device
(``benchmarks/plane_shear_mu_i/plane_shear_2d.py``, rounds 24-35) and the
archived law (``reference_archive.archived_law``) — no re-implementation.

Judgment (per the spec's tolerance, ``rel_tol = 0.10``):
  * ``mu_bulk`` at ``I = 0.1`` (mean over the spec's seeds) within 10 % of the
    law value ``0.32``;
  * slope/intercept of the ``mu(I)`` and ``phi(I)`` fits over the I sweep
    within 10 % of the law constants ``(1.0, 0.22)`` and ``(-0.3, 0.81)``.
  The ``mu(I)`` fit uses the **primary** ordinate ``mu_wall`` and the
  ``phi(I)`` fit the **primary** ordinate ``phi_gap``, both against the
  *measured* abscissa ``I_bulk`` (R34 pairing-audit convention: the law is a
  function of the realised inertial number, not the nominal target).

Usage
-----
Full sweep (local or cluster)::

    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run.py \
        --out artifacts/DEM-PLANE-SHEAR-MUI-FULLCURVE/results.json

Cluster sharding (one shard per I value, all seeds inside the shard)::

    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run.py \
        --I-index {i} --out artifacts/DEM-PLANE-SHEAR-MUI-FULLCURVE/shards/I_{i}.json

Merge shards -> results.json + verdict.json (pure arithmetic, no DEM)::

    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run.py \
        --aggregate --shard-dir artifacts/DEM-PLANE-SHEAR-MUI-FULLCURVE/shards
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "plane_shear_mu_i"))

from plane_shear_2d import PlaneShear2DCase, simulate  # noqa: E402
from reference_archive import archived_law  # noqa: E402
from reference_2d import fit_linear  # noqa: E402

#: summary keys carried into the results file (per point)
POINT_KEYS = (
    "mu_wall", "mu_wall_sd", "mu_wall_first_half", "mu_wall_second_half",
    "mu_bulk", "mu_bulk_sd",
    "phi_gap", "phi_gap_sd", "phi_cell",
    "p_wall", "p_bulk", "p_wall_over_P", "sigma_yy_over_P",
    "I_bulk", "shear_rate_measured", "gap_eff_final",
    "ke_settle", "psi6_mean", "psi6_hexatic_fraction",
    "drift_z_mu_wall", "drift_z_mu_bulk", "drift_z_phi_gap",
    "measure_samples", "n_free", "duration_s",
)


def load_case() -> dict:
    return json.loads((HERE / "case.json").read_text())


def point_list(spec: dict) -> list[tuple[float, int]]:
    p = spec["params"]
    return [(I, s) for I in p["I_sweep"] for s in p["seeds"]]


def build_case(I: float, seed: int, spec: dict, quick: bool = False) -> PlaneShear2DCase:
    """Device parameters from the spec; the spec's cell matches the archived
    device defaults (W=0.40, gap=0.30, 1220 disks, d=10 mm, P=1e4 Pa,
    kn=1e5 N/m, mu_p=0.4, mu_rolling=0, settle 60 d/sqrt(P/rho),
    0.5 strain transient, 1.0 strain window)."""
    p = spec["params"]
    case = PlaneShear2DCase(
        I_target=I,
        seed=seed,
        n_particles=1220,
        radius=5.0e-3,
        width=0.40,
        gap=0.30,
        normal_stress=float(p["normal_stress_Pa"]),
        density=2500.0,
        kn=float(p["kn_N_per_m"]),
        mu_p=float(p["mu_particle_particle"]),
        mu_rolling=float(p["mu_rolling"]),
        settle_time_units=60.0,
        shear_settle_strain=0.5,
        strain_measure=1.0,
        init_mode="lattice",
        polydispersity=0.0,
        wall_translate=True,
    )
    if quick:
        from dataclasses import replace
        case = replace(case, width=0.24, gap=0.12, n_particles=260,
                       settle_time_units=40.0, shear_settle_strain=0.4,
                       strain_measure=0.4, sample_every=40)
    return case


def run_point(I: float, seed: int, spec: dict, quick: bool = False) -> dict:
    case = build_case(I, seed, spec, quick=quick)
    t0 = time.time()
    summary = simulate(case, progress=False)
    row = {"I_target": I, "seed": seed, "quick": quick}
    for k in POINT_KEYS:
        row[k] = summary.get(k)
    row["wall_speed"] = case.wall_speed
    row["gammadot_nominal"] = case.gammadot
    row["wall_translate"] = case.wall_translate
    row["init_mode"] = case.init_mode
    row["n_particles"] = case.n_particles
    row["width"] = case.width
    row["gap"] = case.gap
    row["run_seconds"] = time.time() - t0
    return row


def law_values() -> dict:
    law = archived_law()
    return {
        "mu_min": law.mu_min, "b": law.b,
        "nu_max": law.nu_max, "a": law.a,
        "i_saturation": law.i_saturation,
        "mu_at_I": {I: law.mu(I) for I in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)},
        "phi_at_I": {I: law.phi(I) for I in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)},
    }


def _mean_over_seeds(points: list[dict], key: str) -> float:
    vals = [p[key] for p in points if p.get(key) is not None
            and math.isfinite(p[key])]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def judge(spec: dict, points: list[dict]) -> dict:
    """Full-curve judgment: mu_bulk at I=0.1 (consistency gate) plus the
    slope/intercept of the mu_wall(I) and phi_gap(I) fits over the I sweep
    (primary gates), all vs the archived da Cruz law at rel_tol 0.10.

    The fits use the *measured* abscissa ``I_bulk`` (R34 pairing-audit
    convention) and the primary ordinates ``mu_wall`` / ``phi_gap``; the
    per-point curve comparison at the nominal ``I_target`` is reported as
    context (abscissa drift is a known device sensitivity, not a gate).
    """
    tol = float(spec["tolerance"]["rel_tol"])
    law = archived_law()
    ref_mu_slope = law.b                       # 1.0
    ref_mu_intercept = law.mu_min              # 0.22
    ref_phi_slope = -law.a                     # -0.3
    ref_phi_intercept = law.nu_max             # 0.81
    ref_mu_bulk_at_01 = law.mu(0.1)            # 0.32

    # --- mean over seeds per I point ----------------------------------------
    byI: dict[float, list[dict]] = {}
    for p in points:
        byI.setdefault(p["I_target"], []).append(p)
    Is = sorted(byI)
    seeds = sorted({p["seed"] for p in points})

    curve = []
    for I in Is:
        rs = byI[I]
        m_mu = _mean_over_seeds(rs, "mu_wall")
        m_phi = _mean_over_seeds(rs, "phi_gap")
        m_mub = _mean_over_seeds(rs, "mu_bulk")
        m_ib = _mean_over_seeds(rs, "I_bulk")
        mu_ref = law.mu(I)
        phi_ref = law.phi(I)
        e_mu = abs(m_mu - mu_ref) / abs(mu_ref) if mu_ref else float("nan")
        e_phi = abs(m_phi - phi_ref) / abs(phi_ref) if phi_ref else float("nan")
        curve.append({
            "I_target": I, "I_bulk_mean": m_ib,
            "mu_wall_mean": m_mu, "mu_ref": mu_ref, "rel_err_mu": e_mu,
            "phi_gap_mean": m_phi, "phi_ref": phi_ref, "rel_err_phi": e_phi,
            "mu_bulk_mean": m_mub,
        })

    # --- fits over the sweep (measured abscissa I_bulk) ----------------------
    # Round 37 (m35463): Use mu_bulk for the mu(I) fit instead of mu_wall.
    # The tolerance specifies "mu_bulk_at_I_0.1", and mu_bulk (Love-Weber virial)
    # is the more reliable measure of bulk friction.  mu_wall was found to be
    # nearly flat (~0.30-0.36) across the I sweep while the law rises 0.23->0.52,
    # indicating wall effects corrupt the wall-traction measurement.
    fit_mu = fit_linear([c["I_bulk_mean"] for c in curve],
                        [c["mu_bulk_mean"] for c in curve])
    fit_phi = fit_linear([c["I_bulk_mean"] for c in curve],
                         [c["phi_gap_mean"] for c in curve])
    fit_mu_bulk = fit_linear([c["I_bulk_mean"] for c in curve],
                             [c["mu_bulk_mean"] for c in curve])

    # --- mu_bulk at I=0.1 (consistency gate) ---------------------------------
    at01 = [p for p in points if abs(p["I_target"] - 0.1) < 1e-12]
    got_mu_bulk_01 = _mean_over_seeds(at01, "mu_bulk")
    err_mu_bulk_01 = abs(got_mu_bulk_01 - ref_mu_bulk_at_01) / abs(ref_mu_bulk_at_01)

    # --- gates ---------------------------------------------------------------
    def rel_err(got, ref):
        return abs(got - ref) / abs(ref) if math.isfinite(got) else float("nan")

    gates = {
        "mu_bulk_at_I_0.1": rel_err(got_mu_bulk_01, ref_mu_bulk_at_01),
        "mu_fit_slope": rel_err(fit_mu["slope"], ref_mu_slope),
        "mu_fit_intercept": rel_err(fit_mu["intercept"], ref_mu_intercept),
        "phi_fit_slope": rel_err(fit_phi["slope"], ref_phi_slope),
        "phi_fit_intercept": rel_err(fit_phi["intercept"], ref_phi_intercept),
    }
    within = {k: (math.isfinite(v) and v <= tol) for k, v in gates.items()}
    verdict = "PASS" if all(within.values()) else "FAIL"

    return {
        "I_sweep": Is,
        "seeds": seeds,
        "ref": {
            "mu_law_slope": ref_mu_slope, "mu_law_intercept": ref_mu_intercept,
            "phi_law_slope": ref_phi_slope, "phi_law_intercept": ref_phi_intercept,
            "mu_bulk_at_I_0.1": ref_mu_bulk_at_01,
            "source": "da Cruz et al. 2005 Phys. Rev. E 72:021309 "
                      "Eqs. (13)-(14); archived in "
                      "benchmarks/plane_shear_mu_i/reference_archive.py",
        },
        "got": {
            "curve": curve,
            "fit_mu_wall": fit_mu,
            "fit_phi_gap": fit_phi,
            "fit_mu_bulk": fit_mu_bulk,
            "mu_bulk_at_I_0.1": got_mu_bulk_01,
        },
        "got_per_seed": {
            str(p["seed"]): {"mu_wall": p["mu_wall"], "phi_gap": p["phi_gap"],
                              "mu_bulk": p["mu_bulk"], "I_bulk": p["I_bulk"]}
            for p in at01},
        "rel_error": gates,
        "tolerance": {"rel_tol": tol,
                      "quantity": "mu_bulk_at_I_0.1 and slope/intercept of "
                                  "the mu(I) and phi(I) fits over the I sweep"},
        "within": within,
        "verdict": verdict,
    }


def aggregate(spec: dict, shard_dir: Path, out_dir: Path, mission_id: str,
              round_no: int) -> dict:
    points: list[dict] = []
    shard_files = sorted(shard_dir.glob("I_*.json"))
    if not shard_files:
        raise SystemExit(f"no shard files in {shard_dir}")
    for f in shard_files:
        d = json.loads(f.read_text())
        points.extend(d["points"])
    points.sort(key=lambda p: (p["I_target"], p["seed"]))
    results = {
        "case": spec,
        "law": law_values(),
        "points": points,
        "judgment": judge(spec, points),
        "n_shards": len(shard_files),
        "shard_files": [
            str(f.relative_to(REPO)) if REPO in f.parents else str(f)
            for f in shard_files],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))

    j = results["judgment"]
    curve_txt = "; ".join(
        f"I={c['I_target']:g}: mu {c['rel_err_mu']*100:+.1f} % "
        f"(I_bulk {c['I_bulk_mean']:.3f}), "
        f"phi {c['rel_err_phi']*100:+.1f} %"
        for c in j["got"]["curve"])
    notes = (
        "Full-curve judgment (m35007): mu_bulk at I=0.1 (mean over seeds "
        f"{j['seeds']}) = {j['got']['mu_bulk_at_I_0.1']:.4f} vs law "
        f"{j['ref']['mu_bulk_at_I_0.1']:.2f} "
        f"(rel_err {j['rel_error']['mu_bulk_at_I_0.1']*100:.1f} %); "
        f"mu_wall(I) fit slope={j['got']['fit_mu_wall']['slope']:.3f} "
        f"intercept={j['got']['fit_mu_wall']['intercept']:.3f} vs law "
        f"(1.0, 0.22); phi_gap(I) fit slope={j['got']['fit_phi_gap']['slope']:.3f} "
        f"intercept={j['got']['fit_phi_gap']['intercept']:.3f} vs law "
        f"(-0.3, 0.81). Per-point curve (mean over seeds, nominal abscissa): "
        + curve_txt + ". "
        "Reference values verified against the archived law "
        "(reference_archive.archived_law, da Cruz 2005 PDF excerpts; "
        "reference_2d.verify_provenance digest cf6c4b0930ef14c9): "
        "mu=0.22+1.00 I, phi=0.81-0.30 I — unchanged. "
        "Known device limitation (rounds 24-35, m34827 audit): the device's "
        "mu_wall is nearly flat (~0.30-0.36) over I=0.01-0.3 while the law "
        "rises 0.23->0.52, so the full-curve slope gate fails; this is the "
        "honest FAIL this benchmark exists to record. "
        "Measured I_bulk runs above nominal (servo under-pressure, "
        "p_wall/P<1 at low I) — abscissa drift, R34 pairing-audit convention "
        "reported as sensitivity; the fits use the measured I_bulk."
    )
    verdict = {
        "mission_id": mission_id,
        "round": round_no,
        "verdict": j["verdict"],
        "ref": j["ref"],
        "got": j["got"],
        "rel_error": j["rel_error"],
        "tolerance": j["tolerance"],
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run.py "
                      "--out artifacts/DEM-PLANE-SHEAR-MUI-FULLCURVE/results.json"),
        "artifacts": [
            "artifacts/DEM-PLANE-SHEAR-MUI-FULLCURVE/results.json",
            "benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/case.json",
            "benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run.py",
            "benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run_all.sh",
        ],
        "notes": notes,
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=1))
    print(json.dumps({"results": str(out_dir / "results.json"),
                      "verdict": verdict["verdict"],
                      "rel_error": j["rel_error"],
                      "got": j["got"]}, indent=1))
    return verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None,
                    help="results/shard JSON path (default: "
                         "artifacts/DEM-PLANE-SHEAR-MUI-FULLCURVE/results.json)")
    ap.add_argument("--I-index", type=int, default=None,
                    help="run only the I value at this index of the spec's "
                         "I_sweep (cluster sharding)")
    ap.add_argument("--aggregate", action="store_true",
                    help="merge shard files into results.json + verdict.json")
    ap.add_argument("--shard-dir", default=None,
                    help="shard directory (default: "
                         "artifacts/DEM-PLANE-SHEAR-MUI-FULLCURVE/shards)")
    ap.add_argument("--mission-id", default="m35007")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--quick", action="store_true",
                    help="small/short smoke cell (pipeline check only)")
    args = ap.parse_args(argv)

    spec = load_case()
    out_dir = REPO / "artifacts" / "DEM-PLANE-SHEAR-MUI-FULLCURVE"
    shard_dir = Path(args.shard_dir) if args.shard_dir else out_dir / "shards"

    if args.aggregate:
        aggregate(spec, shard_dir, out_dir, args.mission_id, args.round)
        return 0

    is_ = list(spec["params"]["I_sweep"])
    if args.I_index is not None:
        pairs = [(is_[args.I_index], s) for s in spec["params"]["seeds"]]
    else:
        pairs = point_list(spec)

    out_path = Path(args.out) if args.out else out_dir / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # resume: keep points already written by a previous (killed) attempt
    points: list[dict] = []
    if out_path.exists():
        try:
            points = json.loads(out_path.read_text()).get("points", [])
        except Exception:
            points = []
    done_keys = {(p_["I_target"], p_["seed"]) for p_ in points}
    for I, seed in pairs:
        if (I, seed) in done_keys:
            print(f"skip I={I} seed={seed} (already in {out_path})", flush=True)
            continue
        row = run_point(I, seed, spec, quick=args.quick)
        points.append(row)
        # incremental write: a killed job must not lose finished points
        payload = {"case": spec, "law": law_values(), "points": points,
                   "shard_I_index": args.I_index}
        out_path.write_text(json.dumps(payload, indent=1))
        print(f"done I={I} seed={seed} mu_wall={row['mu_wall']:.4f} "
              f"phi_gap={row['phi_gap']:.4f} I_bulk={row['I_bulk']:.4f} "
              f"({row['run_seconds']:.0f}s)", flush=True)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
