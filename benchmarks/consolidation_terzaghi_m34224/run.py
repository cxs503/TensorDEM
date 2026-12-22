#!/usr/bin/env python3
"""P147-W2-N10 (m34224): close the consolidation chain on a real DEM ensemble.

Predecessor IN99-N08 honestly FAILED its domain-size gate (13.46 % U drift,
4-grain-wide cell depositing outside the Carman-Kozeny window).  This node
re-runs the same chain with a pre-registered scan restricted to the
protocol's validity range (n_row >= 5, as-deposited n inside 0.3-0.55):

    G1  C1: column U(T_v) vs Fourier anchor, 5 points in [0.05, 2], <= 5 %
    G2  C2: inverted C_v vs assembled k*E_oed/gamma_w, <= 10 %
    G3  C2: inverted s_f vs d_sigma*H/E_oed, <= 5 %
    G4  C3: column refinement + DEM domain-size scan (125/180/320), <= 5 %
    G5  C4: exported r_u(T_v) table read by the downstream consumer script

Usage:
    PYTHONPATH=src python3 benchmarks/consolidation_terzaghi_m34224/run.py
    (after the three DEM levels have been produced by run_dem_level.py,
    locally or on the cluster)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensordem.consolidation import (  # noqa: E402
    PrototypeBed,
    U_series,
    run_chain,
    table_sha256,
    write_ru_table,
)

ART = REPO / "artifacts" / "m34224"

#: The node's five acceptance time factors (within [0.05, 2]).
TV_POINTS = (0.05, 0.5, 1.0, 1.5, 2.0)
PROTOTYPE = PrototypeBed(height=1.0, stress_step=10.0e3, drainage="double")
LEVELS = ((5, 5), (6, 5), (8, 5))


def load_ensemble() -> list[dict]:
    ensemble = []
    for i, (n_row, n_layer) in enumerate(LEVELS):
        p = ART / f"dem_level_{i}.json"
        if not p.exists():
            raise SystemExit(
                f"missing {p}; run run_dem_level.py --level {i} first "
                "(or the cluster shard)"
            )
        dem = json.loads(p.read_text())
        dem["scan_spec"] = {"n_row": n_row, "n_layer": n_layer,
                            "seed": 20261108,
                            "particle_count": n_row * n_row * n_layer}
        ensemble.append(dem)
    return ensemble


def main() -> int:
    t_start = time.time()
    ensemble = load_ensemble()
    ref = max(ensemble, key=lambda d: d["scan_spec"]["particle_count"])
    print(f"reference realisation: {ref['scan_spec']['particle_count']} particles, "
          f"E_oed={ref['E_oed']:.4g} Pa, k_hyd={ref['k_hyd']:.4g} m/s", flush=True)

    chain = run_chain(
        dem=ref,
        prototype=PROTOTYPE,
        n_cells=40,
        Tv_points=TV_POINTS,
        refinement_cells=(20, 40, 80),
        dem_ensemble=ensemble,
    )

    # ------------------------------------------------------------- gates
    c1, c2, c3 = chain["C1"], chain["C2"], chain["C3"]
    g1 = bool(c1["pass"])
    g2 = bool(c2["C_v_deviation_pct"] <= c2["C_v_threshold_pct"])
    g3 = bool(c2["s_f_deviation_pct"] <= c2["s_f_threshold_pct"])
    g4 = bool(c3["pass"])

    # G5: export the table and run the downstream consumer as a subprocess
    table_path = ART / "ru_table.json"
    info = write_ru_table(table_path, chain["r_u_table"])
    out_path = ART / "consumer_out.json"
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "in99_n08_liquefaction_consumer.py"),
         "--table", str(table_path), "--out", str(out_path)],
        capture_output=True, text=True,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin",
             "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "HOME": "/root"},
    )
    g5 = proc.returncode == 0
    consumer = json.loads(out_path.read_text()) if g5 else {"error": proc.stderr[-500:]}

    # fail-closed witness: an ice-rubble-thaw table must be refused
    from tensordem.consolidation import build_ru_table, check_applicability
    bad = build_ru_table(
        Tv_grid=(0.001, 0.01, 0.1, 0.5, 1.0), drainage="double",
        drainage_path=0.5, C_v=0.2,
        applicability=check_applicability(
            saturation=1.0, pore_reynolds=0.5, porosity=0.5,
            chemical_cementation=False, provenance="ice_rubble_thaw",
            strict=False,
        ).as_dict(),
    )
    bad_path = ART / "ru_table_bad_ice.json"
    write_ru_table(bad_path, bad)
    proc_bad = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "in99_n08_liquefaction_consumer.py"),
         "--table", str(bad_path), "--out", str(ART / "consumer_bad.json")],
        capture_output=True, text=True,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin",
             "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "HOME": "/root"},
    )
    fail_closed_ok = proc_bad.returncode == 3 and "REFUSED" in proc_bad.stderr

    overall = all([g1, g2, g3, g4, g5, fail_closed_ok])

    # ------------------------------------------------------------- results
    results = {
        "mission": "m34224",
        "node": "P147-W2-N10",
        "predecessor": "IN99-N08 (honest FAIL, C3b drift 13.463 %)",
        "fix": ("pre-registered domain-size scan restricted to the protocol "
                "validity range n_row >= 5 (as-deposited porosity inside the "
                "Carman-Kozeny window 0.3-0.55); levels 125/180/320, seed 20261108"),
        "prototype": chain["prototype"],
        "dem_reference": {
            "particle_count": ref["scan_spec"]["particle_count"],
            "E_oed": ref["E_oed"],
            "k_hyd": ref["k_hyd"],
            "porosity": ref["porosity"],
            "coordination": ref["coordination"],
            "wall_time_s": ref.get("wall_time_s"),
        },
        "C_v_assembled": chain["C_v_assembled"],
        "C_v_confidence": chain["C_v_confidence"],
        "reynolds": chain["reynolds"],
        "applicability": chain["applicability"],
        "G1_C1": c1,
        "G2_C2": c2,
        "G4_C3": c3,
        "negative_control": chain["negative_control"],
        "column": {
            "n_cells": chain["column"]["n_cells"],
            "settlement_final": chain["column"]["settlement_final"],
            "samples": chain["column"]["samples"],
            "raw_curves": chain["column"]["raw_curves"],
        },
        "G5_consumer": {
            "table_path": info["path"],
            "sha256": info["sha256"],
            "bytes": info["bytes"],
            "consumer": consumer,
            "fail_closed_refused": fail_closed_ok,
        },
        "wall_time_s": time.time() - t_start,
    }
    (ART / "results.json").write_text(json.dumps(results, indent=2))

    verdict = {
        "mission": "m34224",
        "node": "P147-W2-N10",
        "gates": {
            "G1_U_vs_terzaghi_5pt_le5pct": g1,
            "G2_Cv_backout_le10pct": g2,
            "G3_sf_le5pct": g3,
            "G4_domain_size_scan_U_drift_le5pct": g4,
            "G5_ru_table_end_to_end": g5,
            "G6_fail_closed_ice_rubble": fail_closed_ok,
        },
        "overall": "PASS" if overall else "FAIL",
    }
    (ART / "verdict.json").write_text(json.dumps(verdict, indent=2))

    # ------------------------------------------------------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    Tv = np.asarray([p["T_v"] for p in c1["points"]])
    ax[0].plot(Tv, [p["U_simulated"] for p in c1["points"]], "bo-", ms=5,
               label="two-field column (N=40)")
    ax[0].plot(Tv, [p["U_analytic"] for p in c1["points"]], "r--",
               label="Fourier anchor")
    ax[0].set_xlabel(r"$T_v$"); ax[0].set_ylabel(r"$U$")
    ax[0].set_title(f"G1: 5-point gate, max dev {c1['max_deviation_pct']:.4f} %")
    ax[0].legend(fontsize=8)
    curves = c3["dem_particle_scan"]["curves"]
    for c in curves:
        ax[1].plot(Tv, c["U_at_reference_times"], lw=1.3,
                   label=f"N={c['particle_count']}"
                         + (" (ref)" if c.get("is_reference") else ""))
    ax[1].plot(Tv, [float(U_series(t)) for t in Tv], "k:", lw=1.0, label="anchor")
    ax[1].set_xlabel(r"$T_v$ (reference $C_v$ time axis)")
    ax[1].set_ylabel(r"$U$")
    ax[1].set_title(f"G4: domain-size scan, max drift {c3['max_drift_pct']:.3f} %")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ART / "fig_gates.png", dpi=140)
    plt.close(fig)

    hist = chain["column"]["raw_curves"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    t = np.asarray(hist["t"])
    s = np.asarray(hist["settlement"])
    sf = c2["s_f_analytic"]
    ax[0].plot(t, s, "b-", lw=1.5, label="column settlement")
    ax[0].plot(t, sf * np.asarray(hist["U"]), "r--", lw=1.1,
               label=r"analytic $s_f U(T_v)$")
    ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("s (m)")
    ax[0].set_title(f"G3: $s_f$ dev {c2['s_f_deviation_pct']:.3f} %")
    ax[0].legend(fontsize=8)
    Tv_t = chain["C_v_assembled"] * t / PROTOTYPE.drainage_path ** 2
    ax[1].semilogy(Tv_t, np.clip(1.0 - np.asarray(hist["U"]), 1e-6, None), "b-",
                   lw=1.5, label=r"column $r_u$")
    ax[1].semilogy(Tv_t, np.clip(1.0 - np.asarray(U_series(Tv_t)), 1e-6, None),
                   "r--", lw=1.1, label="anchor $r_u$")
    ax[1].axhline(1.0, color="k", ls=":", lw=1)
    ax[1].set_xlabel(r"$T_v$"); ax[1].set_ylabel(r"$r_u$ (log)")
    ax[1].set_title("excess pore-pressure ratio")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ART / "fig_settlement_ru.png", dpi=140)
    plt.close(fig)

    print(json.dumps(verdict, indent=2), flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
