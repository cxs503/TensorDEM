#!/usr/bin/env python
"""R2 report generator for DEM-PRESSURE-CELL-ISOTROPY (m31241).

Reads the as-specified run (results_r2.json) and the filled-box sanity check
(diag_filled_box.py output), writes:
  - figures/fig_r2_*.png  (R2 evidence: degenerate measurement + solver OK)
  - report_payload_r2.json (for the /tensor/reports POST)
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
MISSION_ID = 31241


def run_filled_box() -> dict:
    """Run the filled-box sanity check and return its key numbers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(HERE, "..", "..", "src")
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "diag_filled_box.py")],
        capture_output=True, text=True, env=env, timeout=600)
    if out.returncode != 0:
        raise RuntimeError("diag_filled_box failed: " + out.stderr[-2000:])
    # parse the printed numbers
    lines = out.stdout.splitlines()
    d = {}
    for ln in lines:
        m = re.search(r"P_xx=([-0-9.eE]+) Pa\s+P_yy=([-0-9.eE]+) Pa\s+P_zz=([-0-9.eE]+) Pa", ln)
        if m:
            d["P_xx="], d["P_yy="], d["P_zz="] = m.group(1), m.group(2), m.group(3)
            continue
        for key in ("K = ", "anisotropy A = ", "bulk solid fraction = ",
                    "n_bulk_contacts mean = ", "consolidated at "):
            if key in ln:
                d[key.strip()] = ln.split(key)[1].strip()
    return d


def main() -> None:
    res_path = os.path.join(HERE, "..", "..", "artifacts",
                            "DEM-PRESSURE-CELL-ISOTROPY", "results_r2.json")
    with open(os.path.abspath(res_path)) as fh:
        r = json.load(fh)

    fp = np.asarray(r["floor_pressure_series"], dtype=float)
    an = np.asarray(r["anisotropy_series"], dtype=float)
    px = np.asarray(r["Pxx_series"], dtype=float)
    py = np.asarray(r["Pyy_series"], dtype=float)
    pz = np.asarray(r["Pzz_series"], dtype=float)
    n = len(fp)
    win = int(r["window"])
    x_win = np.arange(n - win, n) if n >= win else np.arange(n)

    got = r["got"]
    A = got["horizontal_pressure_anisotropy"]
    K = got["K_vertical_over_horizontal"]
    comp = r["completion"]

    # filled-box sanity check (solver exonerated)
    fb = run_filled_box()
    fb_K = float(fb.get("K = ", "nan").replace("(physical range ~1-4)", "").strip())
    fb_A = float(fb.get("anisotropy A = ", "nan").replace(
        "(noise level for random consolidation)", "").strip())
    fb_frac = float(fb.get("bulk solid fraction = ", "nan").replace("%", "").strip())
    fb_Pxx = float(fb.get("P_xx=", "nan").replace(" Pa", "").strip())
    fb_Pyy = float(fb.get("P_yy=", "nan").replace(" Pa", "").strip())
    fb_Pzz = float(fb.get("P_zz=", "nan").replace(" Pa", "").strip())

    # ---- figures -----------------------------------------------------------
    # Fig R2-1: the benchmark quantity (anisotropy) — exactly 0 by construction
    f1 = os.path.join(FIG, "fig_r2_anisotropy.png")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.plot(x_win, an, lw=0.9, color="#1f77b4", label="A = (P_xx-P_yy)/mean_h")
    ax.axhline(0.0, color="k", ls="--", lw=1.2, label="ref = 0 (symmetry limit)")
    ax.axhline(0.1, color="grey", ls=":", lw=1.0, label="+0.1 tolerance")
    ax.axhline(-0.1, color="grey", ls=":", lw=1.0, label="-0.1 tolerance")
    ax.set_xlabel("DEM step (measurement window)")
    ax.set_ylabel("horizontal pressure anisotropy (dimensionless)")
    ax.set_title("R2: anisotropy is EXACTLY 0 (x<->y-symmetric seeding by "
                 "construction) — not a measured isotropy")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f1)
    plt.close(fig)

    # Fig R2-2: stress components — P_h ~ 5 orders below P_v (degenerate)
    f2 = os.path.join(FIG, "fig_r2_stress_components.png")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.plot(x_win, px, lw=0.9, label="P_xx", color="#1f77b4")
    ax.plot(x_win, py, lw=0.9, label="P_yy", color="#2ca02c")
    ax.plot(x_win, pz, lw=0.9, label="P_zz", color="#9467bd")
    ax.set_xlabel("DEM step (measurement window)")
    ax.set_ylabel("compressive pressure (Pa)")
    ax.set_title("R2: P_xx=P_yy~1e-6 Pa vs P_zz~0.5 Pa (K=-1.4e5) — "
                 "bulk stress diluted by the 99.6%-empty box")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f2)
    plt.close(fig)

    # Fig R2-3: floor pressure — still drifting (completion not converged)
    f3 = os.path.join(FIG, "fig_r2_floor_pressure.png")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.plot(x_win, fp, lw=0.8, color="#1f77b4")
    fp_mean = float(np.mean(fp))
    ax.axhline(fp_mean, color="k", ls="--", lw=1.0,
               label=f"window mean = {fp_mean:.3f} Pa")
    ax.set_xlabel("DEM step (measurement window)")
    ax.set_ylabel("floor wall pressure (Pa)")
    ax.set_title("R2: floor pressure still drifting (5.75->5.92 Pa, +3% "
                 "over the window) — 'consolidated' is not converged")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f3)
    plt.close(fig)

    # Fig R2-4: the decisive comparison — as-specified (degenerate) vs
    # filled-box (physical).  Same solver, same N; only the box size differs.
    f4 = os.path.join(FIG, "fig_r2_comparison.png")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=130)
    labels = ["as-specified\n(L=0.10 m, box 99.6% empty)",
              "filled-box\n(L=0.02 m, 52% solid)"]
    # K (vertical/horizontal ratio)
    ax = axes[0]
    vals = [K, fb_K]
    ax.bar(labels, vals, color=["#d62728", "#2ca02c"])
    ax.set_ylabel("K = P_zz / P_h")
    ax.set_title("Vertical/horizontal stress ratio\n(physical range ~1-4)")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.axhline(4.0, color="k", ls="--", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom" if v > 0 else "top",
                fontsize=9)
    # anisotropy
    ax = axes[1]
    vals = [A, fb_A]
    ax.bar(labels, vals, color=["#d62728", "#2ca02c"])
    ax.set_ylabel("A = (P_xx-P_yy)/mean_h")
    ax.set_title("Horizontal anisotropy\n(tolerance band +/-0.1)")
    ax.axhline(0.1, color="grey", ls=":", lw=1.0)
    ax.axhline(-0.1, color="grey", ls=":", lw=1.0)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    # bulk solid fraction
    ax = axes[2]
    vals = [0.4465, fb_frac]
    ax.bar(labels, vals, color=["#d62728", "#2ca02c"])
    ax.set_ylabel("bulk solid fraction (%)")
    ax.set_title("Box filling\n(physical packing ~40-60%)")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.suptitle("R2 verdict: as-specified geometry is degenerate; "
                 "the solver is exonerated (same engine, filled box)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f4)
    plt.close(fig)

    # ---- report payload ----------------------------------------------------
    def b64(p):
        with open(p, "rb") as fh:
            return base64.b64encode(fh.read()).decode()

    payload = {
        "title": ("DEM-PRESSURE-CELL-ISOTROPY R2: the as-registered geometry "
                  "(0.10 m box, N=1000) yields a DEGENERATE bulk-stress "
                  "measurement (K=-1.4e5, box 99.6% empty); the SpherePack "
                  "engine is exonerated by a filled-box control (K=1.05, "
                  "A=-0.0315)"),
        "scenario_key": "DEM-PRESSURE-CELL-ISOTROPY",
        "mission_id": MISSION_ID,
        "tags": ["TensorDEM", "benchmark", "DEM", "stress-tensor", "isotropy",
                 "verification", "R2", "honest-FAIL"],
        "figures": [
            {"name": "fig_r2_anisotropy.png",
             "caption": "R2: the horizontal anisotropy is EXACTLY 0 over the "
                        "whole window because the R1 seeding perturbation is "
                        "x<->y-symmetric by construction (pos[:,0]+=px, "
                        "pos[:,1]+=px) — a symmetry property, not a measured "
                        "isotropy; there is no consolidation-noise level to "
                        "compare against.",
             "png_base64": b64(f1)},
            {"name": "fig_r2_stress_components.png",
             "caption": "R2: bulk contact-virial stress components — "
                        "P_xx=P_yy~1e-6 Pa vs P_zz~0.5 Pa (K=-1.4e5): the "
                        "horizontal pressure is ~5 orders of magnitude below "
                        "the vertical because the 0.10 m box is 99.6% empty "
                        "for N=1000 (bulk solid fraction 0.45%).",
             "png_base64": b64(f2)},
            {"name": "fig_r2_floor_pressure.png",
             "caption": "R2: floor wall pressure is still drifting "
                        "(5.75->5.92 Pa, +3% over the 1000-step window) — the "
                        "completion criterion (std/mean<5%) is met but the "
                        "mean is not converged.",
             "png_base64": b64(f3)},
            {"name": "fig_r2_comparison.png",
             "caption": "R2 decisive comparison (same SpherePack engine, "
                        "N=1000, r=0.001): as-specified L=0.10 m gives "
                        "K=-1.4e5 (unphysical), A=0 (vacuous), 0.45% solid "
                        "fraction; filled-box L=0.02 m gives K=1.05 "
                        "(physical), A=-0.0315 (3% consolidation noise, "
                        "within the 0.1 tolerance), 52% solid fraction. The "
                        "FAIL is a benchmark-design (geometry) issue, not a "
                        "solver defect.",
             "png_base64": b64(f4)},
        ],
        "sensitivity": {
            "anisotropy_first_half": float(np.mean(an[: win // 2])),
            "anisotropy_second_half": float(np.mean(an[win // 2:])),
            "anisotropy_last_quarter": float(np.mean(an[-max(win // 4, 1):])),
            "anisotropy_std": float(np.std(an)),
            "floor_pressure_drift_pct": 100 * (float(np.mean(fp[-100:])) -
                                                float(np.mean(fp[:100]))) /
                                         float(np.mean(fp)),
            "note": "Anisotropy is 0 to machine precision in every sub-window "
                    "(exact x<->y symmetry); the floor pressure drifts +3% "
                    "over the window, so the 'consolidated' state is not "
                    "converged. The filled-box control (L=0.02 m) is the "
                    "sensitivity check that isolates the geometry effect.",
        },
        "markdown": (
            "## DEM-PRESSURE-CELL-ISOTROPY — R2 honest-FAIL\n\n"
            "**Headline: FAIL** — the as-registered geometry (cubic box "
            "0.10 m, N=1000, r=0.001 m) produces a **degenerate** bulk-stress "
            "measurement; the solver is exonerated by a filled-box control.\n\n"
            "### 1. Case & reference\n"
            "Gravity-consolidated monodisperse sphere packing (Hertz+dashpot, "
            "SpherePack velocity-Verlet) in a rigid cubic cell. Reference: "
            "horizontal anisotropy A=(P_xx-P_yy)/mean_h = 0 (x<->y symmetry "
            "limit), tolerance 0.1. Reference verified correct in principle "
            "(symmetry limit, not a literature number).\n\n"
            "### 2. Method\n"
            "R1 harness (dense 10x10x10 seeding, cell=2.2R, x<->y-symmetric "
            "perturbation; Love-Weber bulk virial, wall layer 2R; run to "
            "completion criterion). R2 re-ran it (cj9856, 203 s) and added "
            "two diagnostics: pile-geometry inspection and a filled-box "
            "control (L=0.02 m, same engine).\n\n"
            "### 3. Results (as-specified)\n"
            "| quantity | value |\n|---|---|\n"
            "| A | 0.0 (exact, machine precision) |\n"
            "| P_xx=P_yy | -3.4e-06 Pa |\n"
            "| P_zz | 0.48 Pa |\n"
            "| K=P_zz/P_h | -141410 (unphysical) |\n"
            "| bulk solid fraction | 0.45% (box 99.6% empty) |\n"
            "| n_bulk_contacts | 447 |\n"
            "| floor P std/mean | 0.034 (<0.05, but still drifting +3%) |\n\n"
            "### 4. Filled-box control (same solver)\n"
            "| quantity | value |\n|---|---|\n"
            "| K | 1.05 (physical range ~1-4) |\n"
            "| A | -0.0315 (3% consolidation noise, within 0.1) |\n"
            "| bulk solid fraction | 52.4% |\n"
            "| n_bulk_contacts | 1054 |\n\n"
            "### 5. Failure mode\n"
            "The 0.10 m box is 50 diameters wide but N=1000 fills only 0.45% "
            "of the bulk volume; the contact-virial stress is diluted ~130x, "
            "so P_h~0 and A=0 is a vacuous 0/0. The x<->y-symmetric seeding "
            "makes P_xx=P_yy exact by construction, so the benchmark cannot "
            "detect any directional bias. The R1 'degenerate guard' "
            "(|P_h|>1e-6*max(1,|P_v|)) is too weak.\n\n"
            "### 6. Next steps\n"
            "Fill the box (L=0.02-0.04 m for N=1000) and/or use a random "
            "non-symmetric perturbation; strengthen the degenerate guard to "
            "require K in the physical range. Reference and tolerance were "
            "NOT modified."
        ),
    }
    ppath = os.path.join(HERE, "report_payload_r2.json")
    with open(ppath, "w") as fh:
        json.dump(payload, fh, indent=2)
    print("wrote", ppath)
    print("figures:", [os.path.basename(f) for f in (f1, f2, f3, f4)])


if __name__ == "__main__":
    main()
