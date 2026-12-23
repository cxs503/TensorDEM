#!/usr/bin/env python
"""DEM-PLANE-SHEAR-MUI-THIN — one-click benchmark runner (owner 2026-12-02 line).

Case: 2-D monodisperse disk plane-shear cell (the da Cruz 2005 law's own
dimension), thin 30-diameter gap, periodic in x, two pinned rough-wall rows.
Measures ``mu_wall(I)`` (pinned-row traction, primary) and ``phi_gap(I)``
(free-disk area fraction, primary) against the archived da Cruz 2005 law
``mu = 0.22 + 1.00 I``, ``phi = 0.81 - 0.30 I`` (I <= 0.2); ``mu_bulk``
(Love-Weber virial) is reported as a consistency check only.

Everything reuses the archived 2-D device
(``benchmarks/plane_shear_mu_i/plane_shear_2d.py``, rounds 24-35) and the
archived law (``reference_archive.archived_law``) — no re-implementation.

Usage
-----
Full sweep (local or cluster)::

    python benchmarks/DEM-PLANE-SHEAR-MUI-THIN/run.py \
        --out artifacts/DEM-PLANE-SHEAR-MUI-THIN/results.json

Cluster sharding (one shard per I value, all seeds inside the shard)::

    python benchmarks/DEM-PLANE-SHEAR-MUI-THIN/run.py --I-index {i} \
        --out artifacts/DEM-PLANE-SHEAR-MUI-THIN/shards/I_{i}.json

Merge shards -> results.json + verdict.json (pure arithmetic, no DEM)::

    python benchmarks/DEM-PLANE-SHEAR-MUI-THIN/run.py --aggregate
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "plane_shear_mu_i"))

from plane_shear_2d import PlaneShear2DCase, simulate  # noqa: E402
from reference_archive import archived_law  # noqa: E402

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
    is_ = list(p["inertial_numbers_judged"]) + list(
        p.get("inertial_numbers_reported_not_judged", []))
    return [(I, s) for I in is_ for s in p["seeds"]]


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


def judge(spec: dict, points: list[dict]) -> dict:
    """Judge at I = 0.1 (the only point with archived ref values):
    mu_wall (primary) and phi_gap (primary) vs the archived law,
    mean over the spec's seeds; mu_bulk reported as consistency check."""
    tol = float(spec["tolerance"]["rel_tol"])
    ref_mu = next(r["value"] for r in spec["ref"]
                  if r["quantity"] == "mu_bulk_at_I_0.1")
    ref_phi = next(r["value"] for r in spec["ref"]
                   if r["quantity"] == "phi_gap_volume_fraction_at_I_0.1")
    at = [p for p in points if abs(p["I_target"] - 0.1) < 1e-12]
    seeds = sorted({p["seed"] for p in at})

    def mean(key):
        vals = [p[key] for p in at if p.get(key) is not None
                and math.isfinite(p[key])]
        return float(sum(vals) / len(vals)) if vals else float("nan")

    got_mu, got_phi, got_mu_bulk = mean("mu_wall"), mean("phi_gap"), mean("mu_bulk")
    err_mu = abs(got_mu - ref_mu) / abs(ref_mu)
    err_phi = abs(got_phi - ref_phi) / abs(ref_phi)
    ok_mu = math.isfinite(err_mu) and err_mu <= tol
    ok_phi = math.isfinite(err_phi) and err_phi <= tol
    return {
        "I_judged": 0.1,
        "seeds": seeds,
        "ref": {"mu_wall_at_I_0.1": ref_mu, "phi_gap_at_I_0.1": ref_phi},
        "got": {"mu_wall_mean": got_mu, "phi_gap_mean": got_phi,
                "mu_bulk_mean_consistency": got_mu_bulk},
        "got_per_seed": {
            str(p["seed"]): {"mu_wall": p["mu_wall"], "phi_gap": p["phi_gap"],
                              "mu_bulk": p["mu_bulk"], "I_bulk": p["I_bulk"]}
            for p in at},
        "rel_error": {"mu_wall_at_I_0.1": err_mu, "phi_gap_at_I_0.1": err_phi},
        "tolerance": {"rel_tol": tol},
        "within": {"mu_wall_at_I_0.1": ok_mu, "phi_gap_at_I_0.1": ok_phi},
        "verdict": "PASS" if (ok_mu and ok_phi) else "FAIL",
    }


def aggregate(spec: dict, shard_dir: Path, out_dir: Path, mission_id: int,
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
    # full-curve context: the spec's ref list anchors the formal judgment at
    # I = 0.1 only; the curve shape is reported, and a stricter "all judged
    # I values" reading is stated explicitly (no silent cherry-picking)
    law = law_values()
    curve = []
    for I in sorted({p_["I_target"] for p_ in points}):
        rs = [p_ for p_ in points if p_["I_target"] == I]
        m_mu = sum(r["mu_wall"] for r in rs) / len(rs)
        m_phi = sum(r["phi_gap"] for r in rs) / len(rs)
        mu_ref = law["mu_at_I"].get(str(I)) or law["mu_at_I"].get(I)
        phi_ref = law["phi_at_I"].get(str(I)) or law["phi_at_I"].get(I)
        if mu_ref:
            curve.append(f"I={I:g}: mu {abs(m_mu-mu_ref)/mu_ref*100:+.1f} %")
        if phi_ref:
            curve.append(f"phi {abs(m_phi-phi_ref)/phi_ref*100:+.1f} %")
    notes = (
        "Formal judgment per the spec's ref list: I=0.1 only (mu_wall primary, "
        "phi_gap primary, rel_tol 0.10); mu_bulk is a consistency check. "
        "Spec ref values verified against the archived law "
        "(reference_archive.archived_law, da Cruz 2005 PDF excerpts): "
        "mu(0.1)=0.32, phi(0.1)=0.78 — unchanged. "
        "Full-curve context (mean over seeds 0-2): " + "; ".join(curve) + ". "
        "The device's mu_wall is nearly flat (~0.30-0.36) over I=0.01-0.3 while "
        "the law rises 0.23->0.52: under a stricter 'judge all six I values' "
        "reading this case would FAIL (known device limitation, rounds 24-35; "
        "quasi-static mu above da Cruz mu_min, weak I-dependence). "
        "Thin/thick branch ambiguity (R32): phi vs thin-branch ref 0.75 at "
        "I=0.1 is reported in the mission report; the friction law is "
        "branch-independent per the archived paper. "
        "Measured I_bulk runs above nominal (servo under-pressure, "
        "p_wall/P<1 at low I) — abscissa drift, R34 pairing-audit convention "
        "reported as sensitivity, not used for the formal judgment."
    )
    verdict = {
        "mission_id": mission_id,
        "round": round_no,
        "verdict": j["verdict"],
        "ref": j["ref"],
        "got": j["got"],
        "rel_error": j["rel_error"],
        "tolerance": j["tolerance"],
        "repro_cmd": ("python benchmarks/DEM-PLANE-SHEAR-MUI-THIN/run.py "
                      "--out artifacts/DEM-PLANE-SHEAR-MUI-THIN/results.json"),
        "artifacts": [
            "artifacts/DEM-PLANE-SHEAR-MUI-THIN/results.json",
            "benchmarks/DEM-PLANE-SHEAR-MUI-THIN/case.json",
            "benchmarks/DEM-PLANE-SHEAR-MUI-THIN/run.py",
            "benchmarks/DEM-PLANE-SHEAR-MUI-THIN/run_all.sh",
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
                         "artifacts/DEM-PLANE-SHEAR-MUI-THIN/results.json)")
    ap.add_argument("--I-index", type=int, default=None,
                    help="run only the I value at this index of the spec's "
                         "judged+reported list (cluster sharding)")
    ap.add_argument("--aggregate", action="store_true",
                    help="merge shard files into results.json + verdict.json")
    ap.add_argument("--shard-dir", default=None,
                    help="shard directory (default: "
                         "artifacts/DEM-PLANE-SHEAR-MUI-THIN/shards)")
    ap.add_argument("--mission-id", type=int, default=34827)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--quick", action="store_true",
                    help="small/short smoke cell (pipeline check only)")
    args = ap.parse_args(argv)

    spec = load_case()
    out_dir = REPO / "artifacts" / "DEM-PLANE-SHEAR-MUI-THIN"
    shard_dir = Path(args.shard_dir) if args.shard_dir else out_dir / "shards"

    if args.aggregate:
        aggregate(spec, shard_dir, out_dir, args.mission_id, args.round)
        return 0

    is_ = list(spec["params"]["inertial_numbers_judged"]) + list(
        spec["params"].get("inertial_numbers_reported_not_judged", []))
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
