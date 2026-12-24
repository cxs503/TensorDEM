#!/bin/bash
# DEM-PLANE-SHEAR-MUI-FULLCURVE — full sweep driver (run-mode cluster job).
# 6 I-values x 3 seeds = 18 points, 6 parallel single-core processes
# (one per I-value), then pure-arithmetic aggregation.
set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# repo root = the directory containing benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE
# (staged layout: script at repo root; worktree layout: script in the case dir)
if [ -d "$SCRIPT_DIR/benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE" ]; then
  ROOT="$SCRIPT_DIR"
else
  ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi
cd "$ROOT" || exit 1
[ -d benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE ] || { echo "repo root not found: $ROOT"; exit 1; }
OUT=artifacts/DEM-PLANE-SHEAR-MUI-FULLCURVE
mkdir -p $OUT/shards
pids=()
for i in 0 1 2 3 4 5; do
  PYTHONPATH=src python3 benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run.py --I-index $i \
    --out $OUT/shards/I_$i.json > $OUT/shards/I_$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do
  if ! wait $p; then
    echo "SHARD PID $p FAILED"
    fail=1
  fi
done
if [ $fail -ne 0 ]; then
  echo "SOME SHARDS FAILED — see $OUT/shards/*.log"
  exit 1
fi
PYTHONPATH=src python3 benchmarks/DEM-PLANE-SHEAR-MUI-FULLCURVE/run.py --aggregate \
  --shard-dir $OUT/shards --mission-id m35007 --round 1
echo "SWEEP COMPLETE"
