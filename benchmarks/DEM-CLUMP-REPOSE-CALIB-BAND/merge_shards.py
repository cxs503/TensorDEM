#!/usr/bin/env python3
"""Merge the 6 mu_roll shard results into the final CALIB-BAND verdict.

Each shard (run.py --mu-roll-index i) writes
``artifacts/DEM-CLUMP-REPOSE-CALIB-BAND/shard_{i}/results.json`` containing a
single-row ``rows`` list.  This script reads all six, concatenates the rows,
re-runs :func:`build_verdict` and writes the merged ``results.json`` +
``verdict.json`` into the benchmark directory (and the requested out dir).

Usage::

    PYTHONPATH=src python3 benchmarks/DEM-CLUMP-REPOSE-CALIB-BAND/merge_shards.py \
        --shards-dir artifacts/DEM-CLUMP-REPOSE-CALIB-BAND \
        --out artifacts/DEM-CLUMP-REPOSE-CALIB-BAND
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# import the benchmark module (same dir) for build_verdict / constants
sys.path.insert(0, str(BENCH_DIR))
import run as calib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True,
                    help="dir containing shard_0..shard_5 subdirs")
    ap.add_argument("--out", default="artifacts/DEM-CLUMP-REPOSE-CALIB-BAND")
    ap.add_argument("--n-shards", type=int, default=6)
    args = ap.parse_args()

    shards_root = Path(args.shards_dir)
    rows = []
    shard_meta = []
    for i in range(args.n_shards):
        p = shards_root / f"shard_{i}" / "results.json"
        if not p.exists():
            print(f"WARN: {p} missing", flush=True)
            continue
        d = json.loads(p.read_text())
        rows.extend(d["rows"])
        shard_meta.append({
            "shard": i,
            "mu_roll": d["rows"][0]["mu_roll"] if d["rows"] else None,
            "wall_s": d["rows"][0]["wall_seconds"] if d["rows"] else None,
        })

    # sort by mu_roll (build_verdict does this too, but keep the record clean)
    rows = sorted(rows, key=lambda r: r["mu_roll"])
    v = calib.build_verdict(rows)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "mission_id": calib.MISSION_ID,
        "case": "DEM-CLUMP-REPOSE-CALIB-BAND",
        "round": calib.ROUND,
        "protocol": ("narrow tall drop column (height 20 d, width bisection) "
                     "released onto a rough plane; quiescence-gated settle; "
                     "upper-2/3 flank fit; coulomb/com rolling; mu_roll sweep"),
        "params": {
            "member_radius_m": calib.R, "density_kg_m3": calib.RHO,
            "n_target": calib.N_TARGET, "seed": calib.SEED,
            "column_height_m": calib.H_COL, "drop_height_m": calib.Z0,
            "static_friction": calib.MU, "wall_friction": calib.MU_WALL,
            "mu_roll_sweep": calib.MU_ROLL_SWEEP,
            "dt_s": calib.DT, "quiescence_mean_speed_m_s": calib.Q_TOL,
            "max_steps": calib.MAX_STEPS, "floor_half_m": calib.FLOOR_HALF,
            "rolling_model": "coulomb", "rolling_lever": "com",
        },
        "rows": rows,
        "verdict": v,
        "shard_meta": shard_meta,
        "wall_seconds": round(sum(r["wall_seconds"] for r in rows), 1),
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "verdict.json").write_text(json.dumps(v, indent=2))
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
