#!/usr/bin/env python3
"""Build the evidence-first gate artifact: evidence_pack.md (+ JSON twin).

Every EV row carries a machine-checkable source:
  json:<file>#<dot.path>      numeric value at a JSON dot path
  string:<file>#<dot.path>    display string must occur in the source string
  derived:<formula>           closed-form value, recomputed by the checker

No value in this ledger is typed by hand: all are extracted from the
published data JSONs (or declared closed-form formulas).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPO = HERE.parents[1]

T1 = "t1_multiseed.json"
T1A = "t1_audit.json"
T2 = "t2_phi_sweep.json"


def j(file: str, path: str) -> str:
    return f"json:{file}#{path}"


def s(file: str, path: str) -> str:
    return f"string:{file}#{path}"


def get(doc: dict, path: str):
    cur = doc
    for part in path.split("."):
        if part == "":
            continue
        if part.startswith("[") and part.endswith("]"):
            cur = cur[int(part[1:-1])]
            continue
        if "[" in part:
            name, idx = part.split("[", 1)
            cur = cur[name][int(idx.rstrip("]"))]
        else:
            cur = cur[part]
    return cur



def henderson_2d_z(phi: float) -> float:
    return (1.0 + phi * phi / 8.0) / (1.0 - phi) ** 2


def henderson_2d_cs_ratio(phi: float, delta: float = 1e-6) -> float:
    dz = (henderson_2d_z(phi + delta) - henderson_2d_z(phi - delta)) / (2.0 * delta)
    z = henderson_2d_z(phi)
    term = 1.0 + phi * dz / z
    return term ** 0.5 if term > 0 else 0.0

def main() -> int:
    t1 = json.loads((DATA / T1).read_text())
    t1a = json.loads((DATA / T1A).read_text())
    t2 = json.loads((DATA / T2).read_text())

    evs: list[dict] = []

    def add(claim: str, value, source: str, note: str = "") -> str:
        evs.append({"claim": claim, "value": value, "source": source, "note": note})
        return f"EV-{len(evs):03d}"

    # ------------------------------------------------------------------ T1 setup
    g_p = t1["cases"]["primary"]["geometry"]
    g_d = t1["cases"]["dilute"]["geometry"]
    proto = t1["protocol"]
    ref = t1["reference"]
    run = t1["runner"]

    add("T1 primary particle count N", get(t1, "cases.primary.geometry.n_particles"), j(T1, "cases.primary.geometry.n_particles"))
    add("T1 primary packing fraction phi", get(t1, "cases.primary.geometry.area_fraction_phi"), j(T1, "cases.primary.geometry.area_fraction_phi"))
    add("T1 primary disc diameter d [m]", get(t1, "cases.primary.geometry.diameter_m"), j(T1, "cases.primary.geometry.diameter_m"))
    add("T1 primary thermal energy k_B T [J]", get(t1, "cases.primary.geometry.k_B_T_J"), j(T1, "cases.primary.geometry.k_B_T_J"))
    add("T1 primary particle mass m [kg]", get(t1, "cases.primary.geometry.mass_kg"), j(T1, "cases.primary.geometry.mass_kg"))
    add("T1 primary normal stiffness k_n [N/m]", get(t1, "cases.primary.geometry.kn_N_per_m"), j(T1, "cases.primary.geometry.kn_N_per_m"))
    add("T1 primary restitution e", get(t1, "cases.primary.geometry.restitution"), j(T1, "cases.primary.geometry.restitution"))
    add("T1 primary friction mu", get(t1, "cases.primary.geometry.friction_mu"), j(T1, "cases.primary.geometry.friction_mu"))
    add("T1 primary engine time step dt [s]", get(t1, "cases.primary.geometry.dt_s"), j(T1, "cases.primary.geometry.dt_s"))
    add("T1 primary equilibration time [s]", get(t1, "cases.primary.geometry.t_equil_s"), j(T1, "cases.primary.geometry.t_equil_s"))
    add("T1 primary measurement time [s]", get(t1, "cases.primary.geometry.t_meas_s"), j(T1, "cases.primary.geometry.t_meas_s"))
    add("T1 primary box side [m]", get(t1, "cases.primary.geometry.box_m[0]"), j(T1, "cases.primary.geometry.box_m[0]"))
    add("T1 primary sample stride (engine steps)", get(t1, "cases.primary.geometry.sample_stride"), j(T1, "cases.primary.geometry.sample_stride"))
    add("T1 primary sample interval [s]", get(t1, "cases.primary.geometry.sample_dt_s"), j(T1, "cases.primary.geometry.sample_dt_s"))
    add("T1 primary equilibration steps", get(t1, "cases.primary.geometry.steps_equil"), j(T1, "cases.primary.geometry.steps_equil"))
    add("T1 primary measurement steps", get(t1, "cases.primary.geometry.steps_measure"), j(T1, "cases.primary.geometry.steps_measure"))
    add("T1 dilute particle count N", get(t1, "cases.dilute.geometry.n_particles"), j(T1, "cases.dilute.geometry.n_particles"))
    add("T1 dilute packing fraction phi", get(t1, "cases.dilute.geometry.area_fraction_phi"), j(T1, "cases.dilute.geometry.area_fraction_phi"))
    add("T1 dilute disc diameter d [m]", get(t1, "cases.dilute.geometry.diameter_m"), j(T1, "cases.dilute.geometry.diameter_m"))
    for k, sd in enumerate(proto["seeds"]):
        add(f"T1 seed {k+1} of {len(proto['seeds'])}", sd, j(T1, f"protocol.seeds[{k}]"))
    add("T1 samples per seed (primary)", get(t1, "cases.primary.seed_results[0].sample_count"), j(T1, "cases.primary.seed_results[0].sample_count"))
    add("T1 bootstrap block length [samples]", get(t1, "protocol.block_length_samples"), j(T1, "protocol.block_length_samples"))
    add("T1 bootstrap replicates", get(t1, "protocol.bootstrap_replicates"), j(T1, "protocol.bootstrap_replicates"))
    add("T1 bootstrap seed", get(t1, "protocol.bootstrap_seed"), j(T1, "protocol.bootstrap_seed"))
    add("T1 minimum seeds per case", get(t1, "protocol.minimum_seeds_per_case"), j(T1, "protocol.minimum_seeds_per_case"))
    add("T1 gate threshold c_s rel error", get(t1, "protocol.criteria.c_s_rel_error_max"), j(T1, "protocol.criteria.c_s_rel_error_max"))
    add("T1 gate threshold Z rel error", get(t1, "protocol.criteria.Z_rel_error_vs_henderson_max"), j(T1, "protocol.criteria.Z_rel_error_vs_henderson_max"))
    add("T1 gate threshold CI95 half width (relative)", get(t1, "protocol.criteria.ci95_half_width_relative_max"), j(T1, "protocol.criteria.ci95_half_width_relative_max"))
    add("T1 mission id", get(t1, "mission_id"), j(T1, "mission_id"))
    add("T1 runner SHA-256", get(t1, "runner.sha256"), j(T1, "runner.sha256"))
    add("T1 runner git commit", get(t1, "runner.git_commit"), j(T1, "runner.git_commit"))
    add("T1 ideal-gas reference c_s [m/s]", get(t1, "reference.ideal_gas.value_ms"), j(T1, "reference.ideal_gas.value_ms"))
    add("T1 ideal-gas reference equation", get(t1, "reference.ideal_gas.equation"), s(T1, "reference.ideal_gas.equation"))
    add("T1 Henderson equation (2-D hard disc)", get(t1, "reference.henderson_hard_disc.equation"), s(T1, "reference.henderson_hard_disc.equation"))
    add("T1 Henderson bibliography", get(t1, "reference.henderson_hard_disc.bibliography"), s(T1, "reference.henderson_hard_disc.bibliography"))
    add("T1 Henderson DOI", get(t1, "reference.henderson_hard_disc.doi"), s(T1, "reference.henderson_hard_disc.doi"))
    add("T1 Henderson cross-check reprint", get(t1, "reference.henderson_hard_disc.cross_check_reprint"), s(T1, "reference.henderson_hard_disc.cross_check_reprint"))

    # ------------------------------------------------------------------ T1 results
    for case in ("primary", "dilute"):
        pe = t1["cases"][case]["point_estimates"]
        b = t1["cases"][case]["bootstrap"]
        add(f"T1 {case} c_s point estimate [m/s]", get(t1, f"cases.{case}.point_estimates.c_s_kinetic_pressure_ms"), j(T1, f"cases.{case}.point_estimates.c_s_kinetic_pressure_ms"))
        add(f"T1 {case} c_s rel error vs ideal", get(t1, f"cases.{case}.point_estimates.c_s_rel_error"), j(T1, f"cases.{case}.point_estimates.c_s_rel_error"))
        add(f"T1 {case} Z total point estimate", get(t1, f"cases.{case}.point_estimates.Z_total"), j(T1, f"cases.{case}.point_estimates.Z_total"))
        add(f"T1 {case} Z Henderson reference", get(t1, f"cases.{case}.point_estimates.Z_henderson_2d_hard_disc"), j(T1, f"cases.{case}.point_estimates.Z_henderson_2d_hard_disc"))
        add(f"T1 {case} Z rel error vs Henderson", get(t1, f"cases.{case}.point_estimates.Z_rel_error_vs_henderson"), j(T1, f"cases.{case}.point_estimates.Z_rel_error_vs_henderson"))
        add(f"T1 {case} c_s CI95 low", get(t1, f"cases.{case}.bootstrap.c_s.ci95_low"), j(T1, f"cases.{case}.bootstrap.c_s.ci95_low"))
        add(f"T1 {case} c_s CI95 high", get(t1, f"cases.{case}.bootstrap.c_s.ci95_high"), j(T1, f"cases.{case}.bootstrap.c_s.ci95_high"))
        add(f"T1 {case} c_s CI95 half width (relative)", get(t1, f"cases.{case}.bootstrap.c_s.ci95_half_width_relative"), j(T1, f"cases.{case}.bootstrap.c_s.ci95_half_width_relative"))
        add(f"T1 {case} Z CI95 low", get(t1, f"cases.{case}.bootstrap.Z.ci95_low"), j(T1, f"cases.{case}.bootstrap.Z.ci95_low"))
        add(f"T1 {case} Z CI95 high", get(t1, f"cases.{case}.bootstrap.Z.ci95_high"), j(T1, f"cases.{case}.bootstrap.Z.ci95_high"))
        add(f"T1 {case} Z CI95 half width (relative)", get(t1, f"cases.{case}.bootstrap.Z.ci95_half_width_relative"), j(T1, f"cases.{case}.bootstrap.Z.ci95_half_width_relative"))
        add(f"T1 {case} mean kinetic-energy drift across seeds", get(t1, f"cases.{case}.point_estimates.kinetic_energy_rel_drift_mean_across_seeds"), j(T1, f"cases.{case}.point_estimates.kinetic_energy_rel_drift_mean_across_seeds"))
        add(f"T1 {case} worst-seed max momentum drift", get(t1, f"cases.{case}.point_estimates.momentum_max_rel_drift_worst_seed"), j(T1, f"cases.{case}.point_estimates.momentum_max_rel_drift_worst_seed"))

    # per-seed rows
    for case in ("primary", "dilute"):
        for sr in t1["cases"][case]["seed_results"]:
            seed = sr["seed"]
            add(f"T1 {case} seed {seed} c_s [m/s]", sr["c_s_kinetic_pressure_ms"], j(T1, f"cases.{case}.seed_results[seed={seed}].c_s_kinetic_pressure_ms"))
            add(f"T1 {case} seed {seed} c_s rel error", sr["c_s_rel_error"], j(T1, f"cases.{case}.seed_results[seed={seed}].c_s_rel_error"))
            add(f"T1 {case} seed {seed} Z total", sr["Z_total"], j(T1, f"cases.{case}.seed_results[seed={seed}].Z_total"))
            add(f"T1 {case} seed {seed} Z rel error vs Henderson", sr["Z_rel_error_vs_henderson"], j(T1, f"cases.{case}.seed_results[seed={seed}].Z_rel_error_vs_henderson"))
            add(f"T1 {case} seed {seed} kinetic-energy drift", sr["kinetic_energy_rel_drift"], j(T1, f"cases.{case}.seed_results[seed={seed}].kinetic_energy_rel_drift"))
            add(f"T1 {case} seed {seed} max momentum drift", sr["momentum_max_rel_drift"], j(T1, f"cases.{case}.seed_results[seed={seed}].momentum_max_rel_drift"))

    # ------------------------------------------------------------------ T1 audit
    add("T1 independent audit verdict", get(t1a, "verdict"), j(T1A, "verdict"))
    add("T1 audit seed records checked", get(t1a, "n_seed_records_checked"), j(T1A, "n_seed_records_checked"))
    add("T1 audit max abs recompute delta", get(t1a, "max_abs_recompute_delta"), j(T1A, "max_abs_recompute_delta"))
    add("T1 audit runner hash match", get(t1a, "runner_sha256_matches"), j(T1A, "runner_sha256_matches"))
    add("T1 audit published gates all pass", get(t1a, "published_gates_all_pass"), j(T1A, "published_gates_all_pass"))
    add("T1 acceptance verdict", get(t1, "acceptance.verdict"), j(T1, "acceptance.verdict"))
    add("T1 acceptance all case gates pass", get(t1, "acceptance.all_case_gates_pass"), j(T1, "acceptance.all_case_gates_pass"))
    add("T1 acceptance all seeds reported", get(t1, "acceptance.all_seeds_reported"), j(T1, "acceptance.all_seeds_reported"))

    # ------------------------------------------------------------------ T2 sweep
    md = t2["metadata"]
    add("T2 particle count N", get(t2, "metadata.n_particles"), j(T2, "metadata.n_particles"))
    add("T2 normal stiffness k_n [N/m]", get(t2, "metadata.kn"), j(T2, "metadata.kn"))
    add("T2 restitution e", get(t2, "metadata.restitution"), j(T2, "metadata.restitution"))
    for k, sd in enumerate(md["seeds"]):
        add(f"T2 seed {k+1} of {len(md['seeds'])}", sd, j(T2, f"metadata.seeds[{k}]"))
    for k, ph in enumerate(md["phi_values"]):
        add(f"T2 phi value {k+1} of {len(md['phi_values'])}", ph, j(T2, f"metadata.phi_values[{k}]"))

    stats = [t2["stats"][str(i)] for i in range(len(t2["stats"]))]
    for st in stats:
        phi = st["phi"]
        add(f"T2 phi={phi:g} Z mean (3 seeds)", st["Z_mean"], j(T2, f"stats[phi={phi:g}].Z_mean"))
        add(f"T2 phi={phi:g} Z std", st["Z_std"], j(T2, f"stats[phi={phi:g}].Z_std"))
        add(f"T2 phi={phi:g} Z theory (published in sweep artifact)", st["Z_theory"], j(T2, f"stats[phi={phi:g}].Z_theory"))
        add(f"T2 phi={phi:g} Z error vs published theory", st["Z_error"], j(T2, f"stats[phi={phi:g}].Z_error"))
        z2d = henderson_2d_z(phi)
        add(f"T2 phi={phi:g} 2-D Henderson Z (correct reference, derived)", z2d,
            "derived:henderson_2d_z(phi)", f"Z=(1+phi^2/8)/(1-phi)^2 at phi={phi:g}")
        add(f"T2 phi={phi:g} Z error vs correct 2-D Henderson (derived)",
            abs(st["Z_mean"] - z2d) / z2d,
            "derived:t2_z_err_2d(phi)", f"|Z_mean-Z_H2D|/Z_H2D at phi={phi:g}")
    for c in t2["cs_data"]:
        phi = c["phi"]
        add(f"T2 phi={phi:g} c_s ratio measured", c["cs_ratio_measured"], j(T2, f"cs_data[phi={phi:g}].cs_ratio_measured"))
        add(f"T2 phi={phi:g} c_s ratio theory (published)", c["cs_ratio_theory"], j(T2, f"cs_data[phi={phi:g}].cs_ratio_theory"))
        add(f"T2 phi={phi:g} c_s ratio error (published)", c["cs_error"], j(T2, f"cs_data[phi={phi:g}].cs_error"))
        add(f"T2 phi={phi:g} c_s ratio 2-D Henderson (derived)", henderson_2d_cs_ratio(phi),
            "derived:henderson_2d_cs_ratio(phi)", f"sqrt(1+phi*dZ/dphi/Z), Z=Henderson 2-D, at phi={phi:g}")

    worst = stats[-1]
    add("T2 worst-case phi", worst["phi"], j(T2, "stats[phi=0.1].phi"))
    add("T2 worst-case Z error (published theory) [honest FAIL]", worst["Z_error"], j(T2, "stats[phi=0.1].Z_error"))
    add("T2 worst-case Z mean", worst["Z_mean"], j(T2, "stats[phi=0.1].Z_mean"))
    add("T2 worst-case Z theory (published)", worst["Z_theory"], j(T2, "stats[phi=0.1].Z_theory"))
    add("T2 worst-case c_s ratio error (published)", t2["cs_data"][-1]["cs_error"], j(T2, "cs_data[phi=0.1].cs_error"))
    add("T2 worst-case c_s ratio measured", t2["cs_data"][-1]["cs_ratio_measured"], j(T2, "cs_data[phi=0.1].cs_ratio_measured"))
    add("T2 worst-case c_s ratio theory (published)", t2["cs_data"][-1]["cs_ratio_theory"], j(T2, "cs_data[phi=0.1].cs_ratio_theory"))
    for r in t2["results"]:
        if r["phi"] == 0.1:
            add(f"T2 phi=0.1 seed {r['seed']} sample count", r["n_samples"],
                j(T2, f"results[phi=0.1,seed={r['seed']}].n_samples"))

    # ------------------------------------------------------------------ T2 theta range (disclosure support)
    thetas = [r["theta"] for r in t2["results"]]
    add("T2 min theta across sweep (derived)", min(thetas), "derived:t2_theta_min")
    add("T2 max theta across sweep (derived)", max(thetas), "derived:t2_theta_max")

    # ------------------------------------------------------------------ provenance strings
    readme = (HERE / "README.md").read_text()
    for claim, val in (("T1 cluster job id", "cj14010"), ("T1 paper-grade report id", "34907")):
        if val not in readme:
            raise SystemExit(f"{val} not found in README.md")
        add(claim, val, f"filetext:README.md")
    sweep = (REPO / "run_t2_phi_sweep_final.py").read_text()
    for claim, val in (
        ("T2 sweep script Z numerator (as implemented)", "num = 1.0 + eta + eta**2 - 0.6 * eta**3"),
        ("T2 sweep script Z denominator (as implemented)", "den = (1.0 - eta)**3"),
    ):
        if val not in sweep:
            raise SystemExit(f"{val!r} not found in run_t2_phi_sweep_final.py")
        add(claim, val, "filetext:run_t2_phi_sweep_final.py")
    add("EV ledger row count", None, "derived:ledger_count", "len(evidence_pack.json)")

    # ------------------------------------------------------------------ file hashes
    def fhash(rel: str) -> str:
        h = hashlib.sha256()
        with (HERE / rel).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    for rel in ("data/t1_multiseed.json", "data/t1_audit.json", "data/t2_phi_sweep.json",
                "make_figures.py", "run.py"):
        add(f"SHA-256 of {rel}", fhash(rel), f"filehash:{rel}")

    # ------------------------------------------------------------------ write
    for i, ev in enumerate(evs, 1):
        ev["id"] = f"EV-{i:03d}"
    for ev in evs:
        if ev["source"] == "derived:ledger_count":
            ev["value"] = len(evs)

    lines = [
        "# Evidence pack — dem-granular-gas-sound-speed (evidence-first gate)",
        "",
        f"Mission m33754 (W98 manuscript) · repository TensorDEM · generated by `build_evidence_pack.py`.",
        "",
        "Every value below is extracted programmatically from the published data JSONs",
        f"(`data/{T1}`, `data/{T1A}`, `data/{T2}`) or from a declared closed-form formula",
        "(`derived:` rows, recomputed by `evidence_check.py`).  No value is typed by hand.",
        "The manuscript cites EV ids; `evidence_check.py` re-derives every row and requires",
        "a 100% hit rate (anti-fabrication hard gate).",
        "",
        "| EV id | claim | value | source |",
        "|---|---|---|---|",
    ]
    for ev in evs:
        val = ev["value"]
        if isinstance(val, str):
            val_s = val
        else:
            val_s = f"{val:.12g}"
        lines.append(f"| {ev['id']} | {ev['claim']} | {val_s} | `{ev['source']}` |")
    (HERE / "evidence_pack.md").write_text("\n".join(lines) + "\n")
    (DATA / "evidence_pack.json").write_text(json.dumps(evs, indent=2) + "\n")
    print(f"wrote evidence_pack.md with {len(evs)} EV rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
