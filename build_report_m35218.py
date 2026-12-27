#!/usr/bin/env python
"""Build + publish the m35218 R2 report for DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE.

Data source (zero hand-copy): artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE/
results.json (written by run.py on the cluster).  If the return package was
lost, pass --log <cluster/jobs/cjNNNNN.log> to rebuild the headline + points
+ downsampled history from the [RESULT_JSON] line.

Usage:
    python build_report_m35218.py                 # from results.json
    python build_report_m35218.py --log /root/tp-agent/cluster/jobs/cj15662.log
    python build_report_m35218.py --dry-run       # write docs/report_m35218.json only
"""
import argparse
import base64
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.abspath(os.path.dirname(__file__))
ART = os.path.join(ROOT, "artifacts", "DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE")
BENCH = os.path.join(ROOT, "benchmarks", "DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE")
JID = "cj15662"


def load_results() -> dict:
    p = os.path.join(ART, "results.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    raise SystemExit("results.json missing; use --log to rebuild from job log")


def load_from_log(path: str) -> dict:
    line = None
    with open(path) as f:
        for ln in f:
            if ln.startswith("[RESULT_JSON] "):
                line = ln[len("[RESULT_JSON] "):]
    if line is None:
        raise SystemExit("no [RESULT_JSON] line in %s" % path)
    slim = json.loads(line)
    # rebuild the history arrays (downsampled) for figure 2
    h = slim.pop("history_last_run")
    points = slim.pop("points")
    if points:
        points[-1]["strain_hist_m"] = h["strain"]
        points[-1]["tau_hist_pa"] = h["tau_pa"]
        points[-1]["sigma_hist_pa"] = h["sigma_pa"]
    slim["points"] = points
    return slim


def make_figures(results: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(ART, exist_ok=True)
    strains = [p["strain_target"] for p in results["points"]]
    mus = [p["mu_macro"] for p in results["points"]]
    h = results["headline"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
    ax.axhspan(0.36, 0.40, color="seagreen", alpha=0.18,
               label="GDR MiDi quasi-static band 0.36-0.40")
    ax.axhline(0.38, color="seagreen", ls="--", lw=1.2, label="ref 0.38")
    ax.axhspan(0.38 * 0.9, 0.38 * 1.1, color="orange", alpha=0.10,
               label="rel_tol 10% band [0.342, 0.418]")
    ax.plot(strains, mus, "o-", color="navy", lw=1.6, ms=6,
            label="DEM mu_macro (this work, n=%d)" % results["bed"]["n_particles"])
    for s, m in zip(strains, mus):
        ax.annotate("%.3f" % m, (s, m), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)
    ax.set_xlabel("shear strain $\\gamma$ (-)")
    ax.set_ylabel("$\\mu_{macro}=\\tau/\\sigma_n$ (-)")
    ax.set_title("Direct shear: macroscopic friction vs shear strain\n"
                 "(mu_p=0.5, sigma_n=4000 Pa, seed=%d)" % results["seed"])
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    p1 = os.path.join(ART, "fig_mu_vs_strain.png")
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)

    p2 = None
    last = results["points"][-1]
    if "strain_hist_m" in last and last["strain_hist_m"]:
        import numpy as np
        fh = results["geometry"]["fill_height_m"]
        g = np.asarray(last["strain_hist_m"]) / fh
        tau = np.asarray(last["tau_hist_pa"])
        sig = np.asarray(last["sigma_hist_pa"])
        ok = (sig > 0) & np.isfinite(tau) & np.isfinite(sig)
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
        ax.plot(g[ok], tau[ok] / sig[ok], "-", color="navy", lw=0.8, alpha=0.8,
                label="tau/sigma history (block-averaged)")
        ax.axhspan(0.36, 0.40, color="seagreen", alpha=0.18,
                   label="GDR MiDi band 0.36-0.40")
        ax.axhline(0.38, color="seagreen", ls="--", lw=1.2, label="ref 0.38")
        ax.set_xlabel("shear strain $\\gamma$ (-)")
        ax.set_ylabel("$\\tau/\\sigma_n$ (-)")
        ax.set_title("Traction history, run to strain %.2f" % last["strain_target"])
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        p2 = os.path.join(ART, "fig_traction_history.png")
        fig.tight_layout()
        fig.savefig(p2)
        plt.close(fig)
    return {"fig_mu_vs_strain.png": p1, "fig_traction_history.png": p2}


def build_markdown(results: dict, figs: dict) -> str:
    h = results["headline"]
    bed = results["bed"]
    geo = results["geometry"]
    pts = results["points"]
    mu_raw = results["mu_macro_vs_strain"]
    mu = {float(k): v for k, v in mu_raw.items()}
    v = results["verdict"]
    rel = h["rel_error"]
    rel_pct = rel * 100.0 if rel == rel else float("nan")
    mu_cs = h["mu_macro_critical_state"]

    rows = []
    for p in pts:
        rows.append("| %.2f | %.4f | %.1f | %.1f | %s | %.3f | %s |" % (
            p["strain_target"], p["mu_macro"], p["tau_pa"], p["sigma_pa"],
            p["valid"], p["drift_rel"], p["stop_reason"]))
    table = "\n".join(rows)

    md = f"""# {v} DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE R2 (m35218): mu_macro vs shear-strain critical-state convergence

## 1. Case introduction

A DEM direct-shear cell (Yoon 2007 method) is sheared to large strain; the
macroscopic friction `mu_macro = tau/sigma_n` is measured as a function of
shear strain and must converge to a steady critical-state value inside the
GDR MiDi quasi-static band **0.36-0.40** (centre 0.38) for dense packed
spheres.

**Reference** (verified against in-repo precedents m28917/m30408/m30521/m33413,
all citing the same anchor): GDR MiDi, Eur. Phys. J. E 14, 341 (2004);
Jop, Forterre & Pouliquen, Nature 441, 727 (2006) -- quasi-static effective
friction of dense packed spheres, band 0.36-0.40, centre 0.38; calibration
method per Yoon 2007, Int. J. Rock Mech. Min. Sci. 44(1):99-106.
Design value 0.38 confirmed unchanged (no correction needed).

| parameter | value |
|---|---|
| cell | HCP packed spheres, stress-servo platen, rough floor/platen, frictionless side walls |
| mu_p (contact friction) | 0.5 |
| seed | {results['seed']} |
| sigma_n target | 4000 Pa |
| n_particles (target / achieved) | 1000 / {bed['n_particles']} |
| packing fraction (settled bed) | {bed['packing_fraction']:.4f} |
| radius / density | {geo['radius_m']} m / {geo['density_kg_m3']} kg/m3 |
| box (W x D x fill H) | {geo['box_width_m']} x {geo['box_depth_m']} x {geo['fill_height_m']:.5f} m |
| kn / kt:kn / e / mu_roll | {geo['kn_N_m']:.0f} N/m / {geo['kt_over_kn']} / {geo['restitution']} / {geo['mu_rolling']} |
| shear velocity | {geo['shear_velocity_m_s']} m/s |
| strain sweep | 0.05, 0.1, 0.2, 0.3, 0.5 |
| contact damping | Cundall-Strack shear dashpot (tangential_damping_match_normal=true, m30408 model) |
| pre-consolidation | none (gravity-settled bed, per spec) |

## 2. Method and implementation

Device: `tensordem.shear_cell` (plane-wall direct-shear cell: HCP bed +
gravity settle, stress-servo platen, rough floor/platen, frictionless side
walls). This supersedes the R1 (m35195) attempt on the legacy
`TensorDEM/core/engine.py` sphere-wall device, which failed on wall-sphere
contact oscillation; the plane-wall device is the ecosystem's mature
direct-shear capability (m30408/m30521/m33413).

Protocol (controlled variables):
1. bed prepared **once** (deterministic HCP fill + gravity settle, seed
   {results['seed']}) and reused for all 5 strain points;
2. each strain point is an independent shear test stopping **exactly** at
   its target strain (`stationarity_stop=False`);
3. `mu_macro(s)` = the device's steady-window average (last 50% of the path
   to `s`);
4. headline `mu_macro_critical_state = mu_macro(0.5)`.

Gates (predeclared): G1 all runs valid (platen in contact, positive
traction); G2 `|mu_macro(0.5)-0.38|/0.38 <= 0.10`; G3 convergence
`|mu_macro(0.5)-mu_macro(0.3)| < 0.02` AND `mu_macro(0.5) in [0.36, 0.40]`.
PASS = G1 AND G2 AND G3.

Toolchain: Python 3 + numpy + matplotlib, cluster job {JID} (loong64 node,
8-core admission), one-click repro:
`python benchmarks/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE/run.py --out artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE`

## 3. Computed results (from results.json, zero hand-copy)

| strain | mu_macro | tau (Pa) | sigma_n (Pa) | valid | drift_rel | stop reason |
|---|---|---|---|---|---|---|
{table}

Headline: **mu_macro(0.5) = {mu_cs:.4f}** vs ref 0.38 ->
rel_error = {rel_pct:.2f}% (tolerance 10%).
Convergence gate: |mu(0.5)-mu(0.3)| = {abs(mu[0.5]-mu[0.3]):.4f} (gate < 0.02:
{abs(mu[0.5]-mu[0.3]) < 0.02}); mu(0.5) in [0.36, 0.40]: {REF_BAND[0] <= mu_cs <= REF_BAND[1]}.
All runs valid: {h['all_runs_valid']}.

Inertial number (largest-strain run): {pts[-1]['inertial_number']:.2e}
(quasi-static regime, I << 0.01).

## 4. Result figures

(figures embedded below)

## 5. Caveats and limitations

* R1 (m35195) failed on the legacy sphere-wall engine; this round reuses the
  mature plane-wall `tensordem.shear_cell` device instead of patching the
  legacy engine (solver fixes are out of scope for a benchmark round).
* `stationarity_stop=False` was required for sweep semantics (stop exactly
  at the target strain); small-strain points (0.05-0.1) may still be in the
  transient regime -- that is the physical signal this benchmark probes, and
  the per-point `drift_rel` column above quantifies it.
* Bed is gravity-settled (no pre-consolidation), per spec; in-repo precedent
  m33413 shows pre-consolidation to 2x stress would push mu_macro to
  0.45-0.49 (over-consolidated, dilative) -- outside the GDR MiDi band.
* Single seed (20261224) per spec; seed-to-seed scatter of the device is
  documented in m30613 (0.35-0.49 across seeds without pre-consolidation).
* n_particles achieved {bed['n_particles']} (target 1000, HCP fill
  {bed['n_fill_hcp']}); boundary effects at this box size are the same order
  as the in-repo 390-particle precedents.

## 6. Error judgement

| quantity | ref | got | rel_error | tol | <3%? | within tol? |
|---|---|---|---|---|---|---|
| mu_macro_critical_state | 0.38 | {mu_cs:.4f} | {rel_pct:.2f}% | 10% | {"yes" if rel < 0.03 else "no"} | {"yes" if rel <= 0.10 else "no"} |

Explicit answer to "is it < 3%": **{"yes" if rel < 0.03 else "no"}**
({rel_pct:.2f}%). The declared tolerance for this benchmark is 10%
(rel_tol=0.1); the GDR MiDi band 0.36-0.40 is the stricter physical gate.

**Verdict: {v}** -- {VERDICT_LINE}
"""
    return md


REF_BAND = (0.36, 0.40)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    global VERDICT_LINE
    results = load_from_log(args.log) if args.log else load_results()
    figs = make_figures(results)

    h = results["headline"]
    mu = {float(k): v for k, v in results["mu_macro_vs_strain"].items()}
    if results["verdict"] == "PASS":
        VERDICT_LINE = (
            "mu_macro(0.5)=%.4f lies inside the GDR MiDi band 0.36-0.40, "
            "rel_error=%.2f%% <= 10%%, and the strain sweep is converged "
            "(|mu(0.5)-mu(0.3)|=%.4f < 0.02)."
            % (h["mu_macro_critical_state"], h["rel_error"] * 100,
               abs(mu[0.5] - mu[0.3])))
    else:
        reasons = []
        if not h["all_runs_valid"]:
            reasons.append("some runs invalid (platen contact lost)")
        if h["rel_error"] > 0.10:
            reasons.append("rel_error %.2f%% > 10%%" % (h["rel_error"] * 100))
        if not h["gate_convergence"]:
            reasons.append("convergence gate failed")
        VERDICT_LINE = "honest FAIL: " + "; ".join(reasons) + "."

    md = build_markdown(results, figs)

    captions = {
        "fig_mu_vs_strain.png": (
            "mu_macro vs shear strain (5 independent shear tests from the "
            "same bed, n=%d, seed=%d). Green band: GDR MiDi quasi-static "
            "band 0.36-0.40; orange: 10%% rel-tolerance band around 0.38."
            % (results["bed"]["n_particles"], results["seed"])),
        "fig_traction_history.png": (
            "Block-averaged tau/sigma history of the run to strain 0.5: "
            "evolution of the macroscopic friction toward the critical "
            "state."),
    }
    figures = []
    for name, path in figs.items():
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                figures.append({"name": name,
                                 "caption": captions[name],
                                 "png_base64": base64.b64encode(f.read()).decode()})

    title = "%s DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE R2: mu_macro(0.5)=%.4f vs ref 0.38 (rel_err %.2f%%)" % (
        results["verdict"], h["mu_macro_critical_state"], h["rel_error"] * 100)
    report = {
        "title": title,
        "summary": ("Strain-sweep direct shear on the tensordem.shear_cell "
                    "plane-wall device (cluster %s): mu_macro(0.5)=%.4f vs "
                    "GDR MiDi ref 0.38 (band 0.36-0.40), rel_error=%.2f%%, "
                    "convergence gate %s. Verdict: %s."
                    % (JID, h["mu_macro_critical_state"],
                       h["rel_error"] * 100,
                       "pass" if h["gate_convergence"] else "fail",
                       results["verdict"])),
        "scenario_key": "DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE",
        "mission_id": 35218,
        "tags": ["TensorDEM", "benchmark", "direct-shear", "critical-state",
                 "GDR-MiDi", "R2"],
        "markdown": md,
        "figures": figures,
    }
    out = os.path.join(ROOT, "docs", "report_m35218.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False)
    print("report written:", out, "size_kb:", os.path.getsize(out) // 1024)

    if args.dry_run:
        print("dry-run: not posting")
        return

    base = os.environ["TENSOR_API_BASE"].rstrip("/")
    req = urllib.request.Request(
        base + "/auth/login",
        data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                         "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    tok = json.load(urllib.request.urlopen(req))["access_token"]
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=json.dumps(report).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + tok}, method="POST")
    resp = json.load(urllib.request.urlopen(req))
    print("POST /tensor/reports ->", json.dumps(resp, ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
