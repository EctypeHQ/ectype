#!/usr/bin/env bash
# Progress of a remote run.
#
#   bash status.sh remote3    # final pass: lanes, then the job statuses read from the rows
#   bash status.sh smoke3     # its smoke check
#   bash status.sh            # first pass (origin remote)
#   bash status.sh smoke      # its smoke check
#
# Prints, per lane: done/total rows, the current job and the last log lines (from the lane's
# status file). For remote3 and smoke3 it then prints what the result rows themselves say
# (run.py progress): a dataset x method grid of ok / failed / missing seeds, every failed row
# with its error, the engine build and the scoring libraries the rows record, and
# "COMPLETE: yes" only when all 270 rows (smoke3: 6) are there and ok.
# Last: whether the finish marker exists, the shutdown timer, and the load.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPETE="$(dirname "$HERE")"
PY="${PY:-$COMPETE/.venv/bin/python}"
ORIGIN="${1:-remote}"
TAIL="${TAIL:-4}"
SEEDS="${SEEDS:-0 1 2 3 4}"

"$PY" "$COMPETE/run.py" status --origin "$ORIGIN" --tail "$TAIL"

case "$ORIGIN" in
  remote[3-9])
    echo
    # shellcheck disable=SC2086
    "$PY" "$COMPETE/run.py" progress --origin "$ORIGIN" --methods ectype-final --seeds $SEEDS ;;
  smoke[3-9])
    echo
    # shellcheck disable=SC2086
    "$PY" "$COMPETE/run.py" progress --origin "$ORIGIN" --methods ectype-final \
      --datasets ${SMOKE_DATASETS:-adult} --seeds 0 ;;
esac

if [ "$ORIGIN" = remote ]; then MARKER="$COMPETE/results/ALL_DONE"; else MARKER="$COMPETE/results/ALL_DONE.$ORIGIN"; fi
if [ -f "$MARKER" ]; then
  echo "ALL_DONE: yes ($MARKER): every lane has exited"
else
  echo "ALL_DONE: not yet"
fi
if [ -f "$COMPETE/logs/$ORIGIN/shutdown-timer.log" ]; then
  bash "$HERE/shutdown-timer.sh" "$ORIGIN" --show | head -n 2
else
  echo "shutdown timer: none started for origin $ORIGIN"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU: $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader)"
fi
echo "load: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null) on $(nproc 2>/dev/null) CPUs; supervisor: $(pgrep -fc 'run.sh --foreground' 2>/dev/null || echo 0) running"
