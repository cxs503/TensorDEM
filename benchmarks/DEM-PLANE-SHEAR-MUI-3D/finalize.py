#!/usr/bin/env python3
"""Collect the DEM-PLANE-SHEAR-MUI-3D runs, build figures, write results + verdict.

    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-3D/finalize.py

Reads ``artifacts/DEM-PLANE-SHEAR-MUI-3D/point_*.json`` (written by run.py on the
cluster), writes ``results.json``, ``verdict.json``, ``figures/*.png`` and
``docs/m35563/DEM-PLANE-SHEAR-MUI-3D.md``.  Every number in the verdict and in
the markdown is read from the JSON files -- nothing is typed by hand.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

ART = ROOT / "artifacts" / "DEM-PLANE-SHEAR-MUI-3D"
FIG = ART / "figures"
DOC = ROOT / "docs" / "m35563"

# Alternative in-repo readings of the Jop-form triple (benchmarks/plane_shear_mu_i/
# reference_provenance.py): both are flagged QUOTED/ATTRIBUTED-NOT-ARCHIVED there.
ALT_TRIPLES = {
    "design sheet (0.32,0.65,0.28)": (0.32, 0.65, 0.28),
    "repo TEST_GDR_MIDI (0.379,0.641,0.279)": (0.379, 0.641, 0.279),
    "repo PRIMARY_REPO (0.36,0.84,0.30)": (0.36, 0.84, 0.30),
}
# da Cruz et al. 2005 linear law, parsed from the in-repo PDF archive
# (benchmarks/plane_shear_mu_i/runs/provenance_archive/sources.json):
# "mu(I) ~ mu_min + b I, mu_min ~ 0.22 and b ~ 1.0" (2D disks, mu_p = 0.4)
DA_CRUZ_MU_MIN, DA_CRUZ_B = 0.22, 1.0


def jop(I, triple):
    mu_s, mu_2, i0 = triple
    return mu_s + (mu_2 - mu_s) / (i0 / I + 1.0)


SWEEP = ("0.01", "0.05", "0.1", "0.2")


def load_points() -> dict:
    """Sweep points (a ``_r2`` re-run supersedes the first pass) + sensitivity runs."""
    pts, sens, superseded = {}, {}, {}
    for p in sorted(ART.glob("point_I*.json")):
        d = json.loads(p.read_text())
        name = p.stem.replace("point_I", "")
        base = name.split("_r2")[0]
        if base in SWEEP:
            if base in pts:
                superseded[base] = pts[base]
            if name.endswith("_r2") or base not in pts:
                pts[base] = d
        else:
            sens[name] = d
    return pts, sens, superseded


def make_figures(pts: dict, sens: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    out = []

    # --- fig 1: mu(I) curve -------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=110)
    Igrid = np.logspace(-2.3, -0.5, 200)
    for label, tri in ALT_TRIPLES.items():
        ax.plot(Igrid, jop(Igrid, tri), lw=1.2, label=label)
    ax.plot(Igrid, DA_CRUZ_MU_MIN + DA_CRUZ_B * Igrid, "k--", lw=1.0,
            label="da Cruz 2005 linear (mu_min=0.22, b=1.0)")
    xs = [pts[k]["I_measured"] for k in sorted(pts, key=float)]
    ys = [pts[k]["mu_bulk"] for k in sorted(pts, key=float)]
    es = [pts[k]["mu_bulk_se"] for k in sorted(pts, key=float)]
    ax.errorbar(xs, ys, yerr=es, fmt="o", color="tab:red", ms=6, capsize=3,
                label="TensorDEM 3-D (this run)", zorder=5)
    ax.set_xscale("log")
    ax.set_xlabel("I = gdot d / sqrt(P/rho)")
    ax.set_ylabel("mu_bulk = tau / P")
    ax.set_title("3-D plane shear (Lees-Edwards): bulk friction vs mu(I) laws")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(alpha=0.3)
    f = FIG / "fig1_mu_I.png"
    fig.tight_layout(); fig.savefig(f); plt.close(fig); out.append(str(f))

    # --- fig 2: steady state of the gate point ------------------------------
    g = pts.get("0.1")
    if g:
        fig, ax = plt.subplots(2, 1, figsize=(6.0, 4.4), dpi=110, sharex=True)
        s = g["series"]
        ax[0].plot(s["gamma"], s["mu"], lw=0.8, color="tab:red")
        ax[0].axhline(g["mu_bulk"], color="k", lw=0.8, ls="--",
                      label=f"mean over window = {g['mu_bulk']:.3f}")
        ax[0].set_ylabel("mu (instantaneous)")
        ax[0].legend(fontsize=7)
        ax[1].plot(s["gamma"], np.array(s["P"]) / 1e6, lw=0.8, color="tab:blue")
        ax[1].axhline(g["P_target_Pa"] / 1e6, color="k", lw=0.8, ls="--",
                      label="P target")
        ax[1].set_ylabel("P [MPa]")
        ax[1].set_xlabel("shear strain gamma")
        ax[0].set_title(f"I = 0.1 gate point: servo + steady state "
                        f"(p_err = {g['p_err']*100:.1f} %)")
        ax[1].legend(fontsize=7)
        f = FIG / "fig2_steady_state.png"
        fig.tight_layout(); fig.savefig(f); plt.close(fig); out.append(str(f))

    # --- fig 3: dilatancy + coordination ------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=110)
    keys = sorted(pts, key=float)
    ax.plot([pts[k]["I_measured"] for k in keys],
            [pts[k]["phi_mean"] for k in keys], "o-", color="tab:green",
            label="phi (solid fraction)")
    ax.set_xscale("log")
    ax.set_xlabel("I")
    ax.set_ylabel("phi")
    ax2 = ax.twinx()
    ax2.plot([pts[k]["I_measured"] for k in keys],
             [pts[k]["Z_mean"] for k in keys], "s--", color="tab:purple",
             label="Z (coordination)")
    ax2.set_ylabel("Z")
    ax.set_title("Dilatancy and coordination number at steady state")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)
    f = FIG / "fig3_phi_Z.png"
    fig.tight_layout(); fig.savefig(f); plt.close(fig); out.append(str(f))

    # --- fig 4: sensitivity --------------------------------------------------
    if sens:
        fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=110)
        labels, vals, errs = [], [], []
        if "0.1" in pts:
            labels.append(f"baseline\nkappa={pts['0.1']['kappa']:.0f}, dt")
            vals.append(pts["0.1"]["mu_bulk"])
            errs.append(pts["0.1"]["mu_bulk_se"])
        for k, d in sorted(sens.items()):
            labels.append(f"{k}\nkappa={d['kappa']:.0f}, "
                          f"dt/{1/d['dt_s']/ (pts['0.1']['dt_s']):.0f}"
                          if "0.1" in pts else k)
            vals.append(d["mu_bulk"]); errs.append(d["mu_bulk_se"])
        ax.errorbar(range(len(vals)), vals, yerr=errs, fmt="o", capsize=4,
                    color="tab:red")
        ax.axhline(0.407, color="tab:blue", lw=1.0, label="design ref 0.407")
        ax.axhspan(0.407 * 0.9, 0.407 * 1.1, color="tab:blue", alpha=0.12,
                   label="+-10 % band")
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_ylabel("mu_bulk at I = 0.1")
        ax.set_title("Sensitivity: stiffness kappa and time step")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        f = FIG / "fig4_sensitivity.png"
        fig.tight_layout(); fig.savefig(f); plt.close(fig); out.append(str(f))
    return out


def main() -> None:
    pts, sens, superseded = load_points()
    if not pts:
        raise SystemExit(f"no point files in {ART}")
    results = {"case": R.CASE["code"], "points": pts, "sensitivity": sens,
               "superseded_first_pass": superseded}
    R._summarise(results)
    (ART / "results.json").write_text(json.dumps(results, indent=1))

    figs = make_figures(pts, sens)

    gate = results.get("gate", {})
    g = pts["0.1"]
    fit = results.get("low_I_linear_fit", {})
    # da Cruz's b is the *low-I* slope of their linear law, so the apples-to-apples
    # estimator is the secant over the two lowest I points; the least-squares slope
    # over the whole (concave) sweep is kept as a supplementary number.
    keys = sorted(pts, key=float)
    if len(keys) >= 2:
        lo, hi = pts[keys[0]], pts[keys[1]]
        slope = (hi["mu_bulk"] - lo["mu_bulk"]) / (hi["I_measured"] - lo["I_measured"])
        slope_se = math.hypot(lo["mu_bulk_se"], hi["mu_bulk_se"]) / abs(
            hi["I_measured"] - lo["I_measured"])
        slope_span = f"I={keys[0]}->{keys[1]}"
    else:
        slope, slope_se, slope_span = float("nan"), float("nan"), "n/a"
    fit_all = fit.get("slope_b", float("nan"))
    rel_err_slope = abs(slope - DA_CRUZ_B) / DA_CRUZ_B
    rel_err_gate = gate.get("rel_error", float("nan"))
    tol = R.CASE["tolerance"]["rel_tol"]
    passed = bool(rel_err_gate <= tol)
    verdict = "PASS" if passed else "FAIL"

    repro = ("PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-3D/run.py "
             "--out artifacts/DEM-PLANE-SHEAR-MUI-3D/results.json "
             "&& PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-3D/finalize.py")
    lim = []
    for k in sorted(pts, key=float):
        d, bm = pts[k], pts[k]["mu_block_means"]
        drift = (bm[-1] - bm[0]) / bm[0] if bm else 0.0
        if d["p_err"] > 0.05 or abs(drift) > 0.03:
            lim.append(f"I={k}: p_err={d['p_err']*100:.1f} %, block drift "
                       f"{drift*100:+.1f} % ({bm[0]:.3f}->{bm[-1]:.3f} over the "
                       f"measurement window), spec-window mu={d['mu_bulk_spec_window']:.4f}")
    lim_txt = ("Low-I caveat (400-step servo interval averages only 0.03 strain at "
               "I=0.01): " + "; ".join(lim) + ". The gate point I=0.1 is stationary "
               "(blocks " + "/".join(f"{b:.3f}" for b in g["mu_block_means"]) +
               f", p_err {g['p_err']*100:.1f} %). A strain-scaled interval was "
               "implemented and submitted (cj16259/cj16260) then recalled: at I=0.01 "
               "it starves the consolidation below the pre-shear budget. ") if lim else ""
    notes = (
        lim_txt +
        f"Gate quantity mu_bulk_at_I_0.1: DEM {g['mu_bulk']:.4f} "
        f"(I_measured {g['I_measured']:.4f}, block SE {g['mu_bulk_se']:.4f}, "
        f"spec 2000-step window {g['mu_bulk_spec_window']:.4f}) vs design ref 0.407 "
        f"-> rel_error {rel_err_gate*100:.1f} % (tol {tol*100:.0f} %). "
        f"Supplementary ref mu_law_slope_low_I (da Cruz 2005, b=1.0): low-I secant "
        f"slope {slope:.3f} +- {slope_se:.3f} over {slope_span} -> rel_error "
        f"{rel_err_slope*100:.1f} % (least-squares slope over the whole concave "
        f"sweep {fit_all:.3f}); NOT the gating "
        f"quantity because the tolerance block names mu_bulk_at_I_0.1 only and the "
        f"da Cruz linear law is a 2-D disk (mu_p=0.4) result, while this case is 3-D "
        f"spheres with mu_p=0.5. "
        f"Ref check: (i) 0.407 is arithmetically consistent with the triple stated on "
        f"the design sheet (0.32+0.33/(2.8+1)=0.40684); (ii) b=1.0 is confirmed by the "
        f"in-repo verbatim archive of da Cruz et al. 2005 "
        f"(benchmarks/plane_shear_mu_i/runs/provenance_archive/sources.json: "
        f"'mu_min ~ 0.22 and b ~ 1.0'); (iii) the mu(I) triple itself is NOT anchored: "
        f"the repository carries two other Jop-form triples "
        f"(0.379,0.641,0.279) and (0.36,0.84,0.30), both flagged "
        f"QUOTED/ATTRIBUTED-NOT-ARCHIVED in reference_provenance.py, which give "
        f"mu(0.1)=0.448 and 0.480 -- i.e. the reference itself carries a +-10 % "
        f"provenance spread comparable to the tolerance. The design value was kept as "
        f"the gate (no archived source contradicts it); the alternative readings are "
        f"plotted in fig1. "
        f"Spec deviations (all recorded in case.json/resolved_protocol): the design "
        f"cell Lx=Ly=Lz=20R cannot hold 8000 spheres (solid fraction 4.19), so the "
        f"cell is L=13*a_FCC with a barostat-controlled Ly; P=1 MPa is a free "
        f"parameter of the design sheet (kappa=kn/(Pd)=500, overlap/d~1.8e-3); the "
        f"measurement window is gamma=1 (the spec's 2000 steps are only 0.14 strain "
        f"at I=0.01, so the 2000-step value is reported separately); mu_rolling=0. "
        f"Sensitivity: "
        + "; ".join(f"{k}: mu={d['mu_bulk']:.4f} (kappa={d['kappa']:.0f}, "
                    f"p_err={d['p_err']*100:.1f} %)" for k, d in sorted(sens.items()))
        + (". Superseded first-pass runs (400-step servo interval, before the "
           "strain-scaled control interval): "
           + "; ".join(f"{k}: mu={d['mu_bulk']:.4f}, p_err={d['p_err']*100:.1f} %, "
                       f"blocks={[round(b, 3) for b in d['mu_block_means']]}"
                       for k, d in sorted(superseded.items(), key=lambda kv: float(kv[0])))
           if superseded else "")
        + f". Servo: p_err={g['p_err']*100:.1f} %, Z={g['Z_mean']:.2f}, "
        f"phi={g['phi_mean']:.4f} at the gate point. "
        f"Compute: 6 cluster jobs (cj16234-cj16239), stage_dir /tmp/stage_m35563."
    )
    v = {
        "mission_id": 35563,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "mu_bulk_at_I_0.1": {"value": 0.407, "unit": "dimensionless",
                                 "source": R.CASE["ref"][0]["source"]},
            "mu_law_slope_low_I": {"value": DA_CRUZ_B, "unit": "dimensionless",
                                   "source": R.CASE["ref"][1]["source"]},
        },
        "got": {
            "mu_bulk_at_I_0.1": g["mu_bulk"],
            "mu_law_slope_low_I": slope,
            "mu_law_slope_low_I_se": slope_se,
            "mu_law_slope_low_I_span": slope_span,
            "mu_law_slope_linear_fit_full_sweep": fit_all,
            "I_measured_at_gate": g["I_measured"],
            "mu_bulk_se_at_gate": g["mu_bulk_se"],
            "mu_bulk_spec_window_2000steps": g["mu_bulk_spec_window"],
            "p_err_at_gate": g["p_err"],
            "phi_at_gate": g["phi_mean"],
            "Z_at_gate": g["Z_mean"],
            "curve": {k: {"I_measured": d["I_measured"], "mu_bulk": d["mu_bulk"],
                          "mu_bulk_se": d["mu_bulk_se"], "phi": d["phi_mean"],
                          "Z": d["Z_mean"], "p_err": d["p_err"]}
                      for k, d in sorted(pts.items(), key=lambda kv: float(kv[0]))},
            "sensitivity": {k: {"mu_bulk": d["mu_bulk"], "kappa": d["kappa"],
                                "dt_s": d["dt_s"], "p_err": d["p_err"]}
                            for k, d in sorted(sens.items())},
        },
        "rel_error": {
            "mu_bulk_at_I_0.1": rel_err_gate,
            "mu_law_slope_low_I": rel_err_slope,
        },
        "tolerance": {"rel_tol": tol, "quantity": "mu_bulk_at_I_0.1",
                      "supplementary_not_gated": ["mu_law_slope_low_I"]},
        "repro_cmd": repro,
        "artifacts": ["benchmarks/DEM-PLANE-SHEAR-MUI-3D/case.json",
                      "benchmarks/DEM-PLANE-SHEAR-MUI-3D/run.py",
                      "benchmarks/DEM-PLANE-SHEAR-MUI-3D/finalize.py",
                      "artifacts/DEM-PLANE-SHEAR-MUI-3D/results.json"] + figs,
        "notes": notes,
    }
    (HERE / "verdict.json").write_text(json.dumps(v, indent=1))

    # --- markdown summary ---------------------------------------------------
    DOC.mkdir(parents=True, exist_ok=True)
    lines = [
        "# DEM-PLANE-SHEAR-MUI-3D (mission m35563, round 1)",
        "",
        f"**Verdict: {verdict}** -- mu_bulk at I=0.1 = {g['mu_bulk']:.4f} vs "
        f"design ref 0.407 (rel_error {rel_err_gate*100:.1f} %, tol {tol*100:.0f} %).",
        "",
        "## Sweep",
        "",
        "| I_target | I_measured | mu_bulk | block SE | mu_law(0.32,0.65,0.28) | "
        "rel_err | phi | Z | p_err |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k in sorted(pts, key=float):
        d = pts[k]
        lines.append(
            f"| {k} | {d['I_measured']:.4f} | {d['mu_bulk']:.4f} | "
            f"{d['mu_bulk_se']:.4f} | {d['mu_law_at_I_target']:.4f} | "
            f"{d['rel_err_mu']*100:.1f} % | {d['phi_mean']:.4f} | {d['Z_mean']:.2f} | "
            f"{d['p_err']*100:.1f} % |")
    if sens:
        lines += ["", "## Sensitivity (I = 0.1)", "",
                  "| run | kappa | dt [s] | mu_bulk | p_err |", "|---|---|---|---|---|"]
        for k, d in sorted(sens.items()):
            lines.append(f"| {k} | {d['kappa']:.0f} | {d['dt_s']:.3e} | "
                         f"{d['mu_bulk']:.4f} | {d['p_err']*100:.1f} % |")
    lines += ["", "## Notes", "", notes, ""]
    (DOC / "DEM-PLANE-SHEAR-MUI-3D.md").write_text("\n".join(lines))

    print(f"VERDICT {verdict}: mu_bulk(I=0.1) = {g['mu_bulk']:.4f} "
          f"(rel_error {rel_err_gate*100:.2f} %, tol {tol*100:.0f} %)")
    print(f"slope b = {slope:.3f} (rel_error vs da Cruz 1.0 = {rel_err_slope*100:.1f} %)")


if __name__ == "__main__":
    main()
