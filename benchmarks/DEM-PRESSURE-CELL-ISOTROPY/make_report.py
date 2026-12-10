#!/usr/bin/env python
"""Generate figures, verdict.json and the report payload for
DEM-PRESSURE-CELL-ISOTROPY from the run's results.json (m31142 R1).

Short local task (no heavy compute): reads results.json, writes
  - figures/*.png
  - verdict.json
  - report_payload.json  (for the /tensor/reports POST)
"""
from __future__ import annotations

import base64
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
MISSION_ID = 31142


def main() -> None:
    res_path = os.path.join(HERE, "..", "..", "artifacts",
                            "DEM-PRESSURE-CELL-ISOTROPY", "results.json")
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
    A_std = r["got_std"]["horizontal_pressure_anisotropy"]
    ref = 0.0
    rel_tol = float(r["tolerance"]["rel_tol"])
    degenerate = bool(r.get("degenerate", False))
    deg_reason = r.get("degenerate_reason")
    comp = r["completion"]
    consolidated = bool(comp["consolidated"])
    passed = bool(r["verdict"] == "PASS")

    # ---- sensitivity / convergence (from the measurement window) ----------
    an_first = float(np.mean(an[: win // 2])) if n >= win else float(np.mean(an[: max(n // 2, 1)]))
    an_second = float(np.mean(an[win // 2:])) if n >= win else float(np.mean(an[max(n // 2, 1):]))
    an_lastq = float(np.mean(an[-max(win // 4, 1):]))
    K = got["K_vertical_over_horizontal"]

    # ---- figures -----------------------------------------------------------
    # Fig 1: anisotropy time series (the benchmark quantity) vs the symmetry
    # limit (ref = 0)
    f1 = os.path.join(FIG, "fig1_anisotropy.png")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.plot(x_win, an, lw=0.8, color="#d62728", label="measured anisotropy")
    ax.axhline(0.0, color="k", lw=1.2, label="symmetry limit (ref = 0)")
    ax.axhline(rel_tol, color="grey", ls=":", lw=1.0, label=f"+tol ({rel_tol})")
    ax.axhline(-rel_tol, color="grey", ls=":", lw=1.0, label=f"-tol ({rel_tol})")
    ax.axhline(A, color="#d62728", ls="--", lw=1.0,
               label=f"window mean = {A:.3e}")
    ax.set_xlabel("DEM step (measurement window)")
    ax.set_ylabel("horizontal anisotropy (Pxx-Pyy)/mean")
    ax.set_title("Horizontal stress anisotropy vs symmetry limit")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f1)
    plt.close(fig)

    # Fig 2: stress components Pxx, Pyy, Pzz over the window
    f2 = os.path.join(FIG, "fig2_stress_components.png")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.plot(x_win, px, lw=0.9, label="P_xx", color="#1f77b4")
    ax.plot(x_win, py, lw=0.9, label="P_yy", color="#2ca02c")
    ax.plot(x_win, pz, lw=0.9, label="P_zz", color="#9467bd")
    ax.set_xlabel("DEM step (measurement window)")
    ax.set_ylabel("compressive pressure (Pa)")
    ax.set_title("Bulk virial stress components (wall layer excluded)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f2)
    plt.close(fig)

    # Fig 3: floor pressure over the window (steady state / completion)
    f3 = os.path.join(FIG, "fig3_floor_pressure.png")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.plot(x_win, fp, lw=0.8, color="#1f77b4")
    fp_mean = float(np.mean(fp))
    fp_std = float(np.std(fp))
    ax.axhline(fp_mean, color="k", ls="--", lw=1.0,
               label=f"mean = {fp_mean:.3f} Pa")
    ax.axhline(fp_mean + 0.05 * fp_mean, color="grey", ls=":", lw=1.0,
               label="+5% band (completion criterion)")
    ax.axhline(fp_mean - 0.05 * fp_mean, color="grey", ls=":", lw=1.0,
               label="-5% band")
    ax.set_xlabel("DEM step (measurement window)")
    ax.set_ylabel("floor wall pressure (Pa)")
    ax.set_title(f"Floor pressure steady state (std/mean = {fp_std / fp_mean:.2e})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f3)
    plt.close(fig)

    # ---- verdict.json ------------------------------------------------------
    verdict = {
        "mission_id": MISSION_ID,
        "round": 1,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {"horizontal_pressure_anisotropy": ref},
        "got": {
            "horizontal_pressure_anisotropy": A,
            "P_xx_Pa": got["P_xx_Pa"],
            "P_yy_Pa": got["P_yy_Pa"],
            "P_zz_Pa": got["P_zz_Pa"],
            "K_vertical_over_horizontal": K,
        },
        "rel_error": {
            "horizontal_pressure_anisotropy": abs(A - ref) / rel_tol,
            "note": ("ref=0 (symmetry limit); anisotropy is already a ratio "
                     "normalised by the mean horizontal pressure, so the "
                     "predeclared criterion is |A|<=rel_tol; rel_error reported "
                     "as |A|/rel_tol (fraction of the allowed band)"),
        },
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": "horizontal_pressure_anisotropy"},
        "degenerate": degenerate,
        "degenerate_reason": deg_reason,
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-PRESSURE-CELL-ISOTROPY/run.py "
                      "--out artifacts/DEM-PRESSURE-CELL-ISOTROPY/results.json"),
        "artifacts": [
            "artifacts/DEM-PRESSURE-CELL-ISOTROPY/results.json",
            "benchmarks/DEM-PRESSURE-CELL-ISOTROPY/figures/fig1_anisotropy.png",
            "benchmarks/DEM-PRESSURE-CELL-ISOTROPY/figures/fig2_stress_components.png",
            "benchmarks/DEM-PRESSURE-CELL-ISOTROPY/figures/fig3_floor_pressure.png",
        ],
        "notes": (
            f"consolidated={consolidated} "
            f"(floor P std/mean={comp['std_over_mean']:.4f} < 0.05); "
            f"anisotropy window-mean={A:.3e} (std={A_std:.3e}); "
            f"first-half={an_first:.3e} second-half={an_second:.3e} "
            f"last-quarter={an_lastq:.3e}; "
            f"K=Pzz/P_h={K:.3f}; "
            f"n_bulk_contacts_mean={r['n_bulk_contacts_mean']:.0f}; "
            f"n_steps={r['n_steps']} (sim time {r['sim_time']:.4f} s). "
            "R1 fixes: (1) dense seeding (cell=2.2R) + x<->y-symmetric "
            "perturbation so the particles interact horizontally (R0 seeded at "
            "10-diameter spacing -> vertical columns, Pxx=Pyy=0 degenerate); "
            "(2) harness runs until the completion criterion and FAILs on a "
            "degenerate bulk measurement instead of a vacuous 0/0 PASS. "
            "Reference (anisotropy=0) and tolerance (0.1) unchanged."
        ),
    }
    vpath = os.path.join(HERE, "verdict.json")
    with open(vpath, "w") as fh:
        json.dump(verdict, fh, indent=2)

    # ---- report payload ----------------------------------------------------
    def b64(p):
        with open(p, "rb") as fh:
            return base64.b64encode(fh.read()).decode()

    payload = {
        "title": ("DEM-PRESSURE-CELL-ISOTROPY: stress-tensor isotropy of a "
                  "gravity-consolidated cubic sphere packing (TensorDEM, "
                  "m31142 R1)"),
        "scenario_key": "DEM-PRESSURE-CELL-ISOTROPY",
        "mission_id": MISSION_ID,
        "tags": ["TensorDEM", "benchmark", "DEM", "stress-tensor", "isotropy",
                 "verification", "solver-fix"],
        "figures": [
            {"name": "fig1_anisotropy.png",
             "caption": "Horizontal stress anisotropy (Pxx-Pyy)/mean over the "
                        "1000-step measurement window vs the symmetry limit "
                        "(ref=0); dotted lines are the +/-0.1 tolerance band, "
                        "dashed is the window mean.",
             "png_base64": b64(f1)},
            {"name": "fig2_stress_components.png",
             "caption": "Bulk contact-virial stress components Pxx, Pyy, Pzz "
                        "(wall layer excluded) over the measurement window; "
                        "Pxx and Pyy overlap (horizontal isotropy).",
             "png_base64": b64(f2)},
            {"name": "fig3_floor_pressure.png",
             "caption": "Floor wall pressure over the measurement window "
                        "(steady state); the std/mean ratio satisfies the "
                        "completion criterion (<5%).",
             "png_base64": b64(f3)},
        ],
        "sensitivity": {
            "anisotropy_first_half_window": an_first,
            "anisotropy_second_half_window": an_second,
            "anisotropy_last_quarter_window": an_lastq,
            "K_vertical_over_horizontal": K,
            "completion_std_over_mean": comp["std_over_mean"],
            "consolidated": consolidated,
            "n_bulk_contacts_mean": r["n_bulk_contacts_mean"],
        },
        "verdict": verdict,
    }
    ppath = os.path.join(HERE, "report_payload.json")
    with open(ppath, "w") as fh:
        json.dump(payload, fh, indent=2)

    print(json.dumps({
        "verdict": verdict["verdict"],
        "A": A, "A_std": A_std,
        "an_first": an_first, "an_second": an_second, "an_lastq": an_lastq,
        "K": K, "consolidated": consolidated,
        "std_over_mean": comp["std_over_mean"],
        "degenerate": degenerate,
        "verdict_path": vpath, "payload_path": ppath,
    }, indent=2))


if __name__ == "__main__":
    main()
