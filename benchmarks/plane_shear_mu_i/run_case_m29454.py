#!/usr/bin/env python3
"""CASE-DEM-PLANE-SHEAR-MUIDI — rework-round-3 entry (mission m29454).

Single entry point that (a) drives the committed 2-D disk plane-shear device
(``plane_shear_2d.py`` CLI, one subprocess per point so each run is an
independent, re-runnable artifact) and (b) assembles the ledger acceptance
table: measured ``mu`` / ``phi`` / ``I`` vs the dimension-matched 2-D reference
law of da Cruz et al. 2005 (``reference_2d``: ``mu = 0.22 + 1.0 I``,
``nu = 0.81 - 0.30 I``), with per-point error and the 10 % acceptance band.

Nothing here re-implements physics: the device, the contact model and the
reference law are the committed modules.  This driver only orchestrates and
compares, and writes every number it reports straight from the per-point JSON
(zero hand-copy).

Usage
-----
    # default: I in {0.03, 0.10} x seeds {0, 1}, quick (smoke) protocol
    python3 benchmarks/plane_shear_mu_i/run_case_m29454.py

    # full R24 protocol, custom points, custom out dir
    python3 benchmarks/plane_shear_mu_i/run_case_m29454.py \
        --I 0.03 0.10 --seeds 0 1 \
        --np 1220 --width 0.40 --gap 0.30 \
        --settle-units 60 --shear-setup-strain 0.5 --strain-measure 1.0 \
        --out-dir benchmarks/plane_shear_mu_i/outputs/m29454

Outputs (under --out-dir)
-------------------------
    point_I{I}_s{seed}.json   per-point device output (the run artifact)
    m29454_summary.json       machine-readable ref-vs-got ledger
    m29454_tables.md          human-readable ref-vs-got table + band verdict
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reference_2d  # noqa: E402  (committed 2-D law, sentence-bound provenance)

CLI = HERE / "plane_shear_2d.py"
TOL = 0.10  # ledger acceptance band: < 10 %


def run_point(I: float, seed: int, proto: dict, out_dir: Path, timeout: int) -> Path:
    out = out_dir / f"point_I{I:g}_s{seed}.json"
    cmd = [sys.executable, str(CLI), "--I", f"{I:g}", "--seed", str(seed),
           "--np", str(proto["np"]), "--width", f"{proto['width']:g}",
           "--gap", f"{proto['gap']:g}",
           "--settle-units", f"{proto['settle']:g}",
           "--shear-setup-strain", f"{proto['setup']:g}",
           "--strain-measure", f"{proto['measure']:g}",
           "--out", str(out)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    dt = time.time() - t0
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(f"point I={I} seed={seed} failed rc={r.returncode}\n"
                           f"stderr tail: {r.stderr[-800:]}")
    return out


def judge(point: dict) -> dict:
    """ref-vs-got for one point; every number read from the point JSON."""
    I = float(point["I_bulk"])
    mu = float(point["mu_bulk"])
    mu_wall = float(point["mu_wall"])
    phi = float(point["phi_gap"])
    p_ratio = float(point["p_wall_over_P"])
    mu_ref = reference_2d.mu_2d(I)
    phi_ref = reference_2d.nu_2d(I)
    emu = (mu - mu_ref) / mu_ref
    ephi = (phi - phi_ref) / phi_ref
    return {
        "I_target": float(point["I_target"]),
        "seed": int(point["case"]["seed"]),
        "I_measured": I,
        "mu_bulk": mu,
        "mu_wall": mu_wall,
        "phi_gap": phi,
        "p_wall_over_P": p_ratio,
        "mu_ref": mu_ref,
        "phi_ref": phi_ref,
        "err_mu_pct": 100.0 * emu,
        "err_phi_pct": 100.0 * ephi,
        "mu_in_band": abs(emu) < TOL,
        "phi_in_band": abs(ephi) < TOL,
        "I_saturated": I >= reference_2d.SATURATION_I,
        "n_free": int(point["n_free"]),
        "width": float(point["case"]["width"]),
        "gap": float(point["case"]["gap"]),
        "duration_s": float(point["duration_s"]),
        "config_digest": point.get("config_digest"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--I", type=float, nargs="+", default=[0.03, 0.10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--np", dest="np", type=int, default=260)
    ap.add_argument("--width", type=float, default=0.24)
    ap.add_argument("--gap", type=float, default=0.12)
    ap.add_argument("--settle-units", type=float, default=40.0)
    ap.add_argument("--shear-setup-strain", type=float, default=0.4)
    ap.add_argument("--strain-measure", type=float, default=0.4)
    ap.add_argument("--out-dir", default=str(HERE / "outputs" / "m29454"))
    ap.add_argument("--timeout", type=int, default=110,
                    help="per-point wall timeout (s); keep < local cap")
    ap.add_argument("--skip-run", action="store_true",
                    help="assemble only from existing point JSONs")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proto = {"np": args.np, "width": args.width, "gap": args.gap,
             "settle": args.settle_units, "setup": args.shear_setup_strain,
             "measure": args.strain_measure}

    rows = []
    for I in args.I:
        for seed in args.seeds:
            tag = f"I={I:g} seed={seed}"
            if not args.skip_run:
                print(f"[m29454] running {tag} ...", flush=True)
                p = run_point(I, seed, proto, out_dir, args.timeout)
            else:
                p = out_dir / f"point_I{I:g}_s{seed}.json"
                if not p.exists():
                    print(f"[m29454] SKIP {tag}: no artifact {p.name}")
                    continue
            d = json.loads(p.read_text())
            row = judge(d)
            row["artifact"] = str(Path(p).resolve().relative_to(HERE.parent.parent.resolve()))
            rows.append(row)
            print(f"[m29454]   {tag}: I={row['I_measured']:.4f} "
                  f"mu={row['mu_bulk']:.4f} (ref {row['mu_ref']:.4f}, "
                  f"{row['err_mu_pct']:+.1f}%) phi={row['phi_gap']:.4f} "
                  f"(ref {row['phi_ref']:.4f}, {row['err_phi_pct']:+.1f}%) "
                  f"mu_band={row['mu_in_band']}")

    n_mu = sum(r["mu_in_band"] for r in rows)
    n_phi = sum(r["phi_in_band"] for r in rows)
    summary = {
        "case": "CASE-DEM-PLANE-SHEAR-MUIDI",
        "mission": "m29454",
        "reference": "da Cruz et al. 2005 Phys. Rev. E 72:021309 Eqs.(13)-(14); "
                    "GDR MiDi 2004 Eur. Phys. J. E 14:341",
        "law": {"mu": "0.22 + 1.0*I (I<0.2)", "phi": "0.81 - 0.30*I"},
        "tolerance": TOL,
        "protocol": proto,
        "n_points": len(rows),
        "mu_in_band": n_mu,
        "phi_in_band": n_phi,
        "points": rows,
    }
    sp = out_dir / "m29454_summary.json"
    sp.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    # markdown table (zero hand-copy: formatted from `rows`)
    L = ["# CASE-DEM-PLANE-SHEAR-MUIDI — m29454 ref-vs-got (generated, do not hand-edit)",
         "",
         f"reference: da Cruz et al. 2005, Eqs.(13)-(14): mu=0.22+1.0I, phi=0.81-0.30I; "
         f"band <{100*TOL:.0f} %",
         "",
         "| I_target | seed | I_meas | mu | mu_ref | err_mu % | mu<10% | "
         "phi | phi_ref | err_phi % | phi<10% | p_wall/P | n | W | gap |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(
            f"| {r['I_target']:g} | {r['seed']} | {r['I_measured']:.4f} | "
            f"{r['mu_bulk']:.4f} | {r['mu_ref']:.4f} | {r['err_mu_pct']:+.1f} | "
            f"{'Y' if r['mu_in_band'] else 'N'} | {r['phi_gap']:.4f} | "
            f"{r['phi_ref']:.4f} | {r['err_phi_pct']:+.1f} | "
            f"{'Y' if r['phi_in_band'] else 'N'} | {r['p_wall_over_P']:.3f} | "
            f"{r['n_free']} | {r['width']:g} | {r['gap']:g} |")
    L += ["",
          f"**verdict**: mu in band {n_mu}/{len(rows)}; phi in band {n_phi}/{len(rows)} "
          f"(band <{100*TOL:.0f} %).",
          ""]
    (out_dir / "m29454_tables.md").write_text("\n".join(L), encoding="utf-8")

    print(f"[m29454] summary -> {sp}")
    print(f"[m29454] VERDICT mu {n_mu}/{len(rows)} in band; "
          f"phi {n_phi}/{len(rows)} in band")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
