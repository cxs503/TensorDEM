#!/usr/bin/env bash
# One-shot round-2 verification of DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP
# (mission m35625).  Runs the documented repro command and the independent
# replication / supporting checks concurrently, then the analysis stage that
# writes verdict.json.
#
#   PYTHONPATH=src bash benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/run_verify_r2.sh
#
# Environment: REPRO_WORKERS (default 6), EXTRA_WORKERS (default 10).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"

PY="${PYTHON:-python}"
REPRO_WORKERS="${REPRO_WORKERS:-6}"
EXTRA_WORKERS="${EXTRA_WORKERS:-10}"

echo "[VERIFY] repo=$REPO repro_workers=$REPRO_WORKERS extra_workers=$EXTRA_WORKERS"
"$PY" "$HERE/verify_r2.py" --stage repro --workers "$REPRO_WORKERS" &
P_REPRO=$!
"$PY" "$HERE/verify_r2.py" --stage extra --workers "$EXTRA_WORKERS" &
P_EXTRA=$!

RC_REPRO=0; wait "$P_REPRO" || RC_REPRO=$?
RC_EXTRA=0; wait "$P_EXTRA" || RC_EXTRA=$?
echo "[VERIFY] repro exit=$RC_REPRO extra exit=$RC_EXTRA"

"$PY" "$HERE/verify_r2.py" --stage analyse
RC=$?
echo "[VERIFY] analyse exit=$RC"
exit "$RC"
