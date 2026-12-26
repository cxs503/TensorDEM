#!/usr/bin/env python3
"""m35188 DEM-ROTATING-DRUM-REGIME: one-click reproduction.

Runs the full 7-point Froude sweep (sequentially) plus the two predeclared
sensitivity points, then analyses and writes results.json + verdict.json.

  PYTHONPATH=src python benchmarks/DEM-ROTATING-DRUM-REGIME/run.py \
      --out artifacts/DEM-ROTATING-DRUM-REGIME/results.json

On the cluster the same points are sharded across jobs via run_point.py
(--idx i --n 7); run.py is the single-machine fallback and the declared
repro_cmd.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "artifacts", "DEM-ROTATING-DRUM-REGIME", "results.json"))
    ap.add_argument("--skip-run", action="store_true", help="analyse existing artifacts only")
    args = ap.parse_args()

    art = os.path.dirname(args.out)
    os.makedirs(art, exist_ok=True)
    case = json.load(open(os.path.join(HERE, "case.json")))
    n = len(case["params"]["froude_numbers"])

    if not args.skip_run:
        env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
        for i in range(n):
            out = os.path.join(art, f"point_{i}.json")
            if os.path.exists(out):
                print(f"[{i}/{n}] exists, skip", out)
                continue
            cmd = [sys.executable, os.path.join(HERE, "run_point.py"),
                   "--idx", str(i), "--n", str(n), "--out", out]
            print(f"[{i}/{n}] " + " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, env=env, cwd=REPO)
        # predeclared sensitivity points (Fr=0.1 = idx 4)
        for tag, extra in (("dt_half", ["--dt", "5e-6"]), ("seed7", ["--seed", "7"])):
            out = os.path.join(art, f"point_{tag}.json")
            if os.path.exists(out):
                print(f"sens {tag}: exists, skip")
                continue
            cmd = [sys.executable, os.path.join(HERE, "run_point.py"),
                   "--idx", "4", "--n", str(n), "--out", out, "--tag", tag] + extra
            print("sens " + " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, env=env, cwd=REPO)

    subprocess.run([sys.executable, os.path.join(HERE, "analyze.py"),
                    "--art", art, "--out", args.out], check=True)


if __name__ == "__main__":
    main()
