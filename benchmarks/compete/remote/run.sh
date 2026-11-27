#!/usr/bin/env bash
# Run the benchmark on the remote box in parallel, resumable lanes.
#
# Final pass: Ectype's six methods on the release engine. CPU only; no GPU, no synthcity venv.
#   bash run.sh --final --smoke     plumbing check: the six methods on a 3,000-row adult sample,
#                                   seed 0, origin smoke3, in the foreground; ends with
#                                   SMOKE CHECK: PASS|FAIL
#   bash run.sh --final             9 datasets x 5 seeds x 6 methods = 270 jobs into origin
#                                   remote3, detached (survives logout); re-run to resume
#   bash run.sh --final --origin remote4   the same pass into another origin (remote3 to
#                                   remote9), for a rerun on a later engine; --smoke then
#                                   writes to the matching smoke origin (smoke4)
#
# First pass: every method. Needs the GPU and both venvs (setup.sh without --ectype-only).
#   bash run.sh --smoke             end-to-end check (adult, 3,000 rows, seed 0, tiny epochs,
#                                   every method), in the foreground; ends with
#                                   SMOKE CHECK: PASS|FAIL
#   bash run.sh                     full run into origin remote, detached; re-run to resume
#   bash run.sh --arf-lanes 3       full run with ARF in three extra lanes (recommended on a
#                                   32-vCPU box, see below)
#   bash run.sh --foreground        full run in the foreground
#
# Lanes (each its own process, lock, log and status file under logs/<origin>/):
#   p3-K     --final: the methods of the group ectype-final (ectype, ectype-fast, ectype-best,
#            ectype-auto, ectype-independent, ectype-forest) on part K of --final-lanes
#            cost-balanced dataset groups; CUDA hidden; --final-threads threads each.
#            Default 3 lanes x 10 threads = 30 of the 32 threads of the box.
#   cpu      every CPU-light method (group ectype-all, sdv-gaussiancopula, cart) plus the real-train
#            reference on all datasets, CUDA hidden, 12 threads; ARF runs last in this lane
#            unless --arf-lanes moves it out
#   gpu-a    deep methods (sdv-ctgan, sdv-tvae, mostlyai, synthcity-ddpm) on covertype,
#            online_news, shoppers; 6 threads; GPU shared with gpu-b
#   gpu-b    deep methods on adult, credit_default, bank_marketing, beijing_pm25,
#            california_housing, magic_gamma; 6 threads; GPU shared with gpu-a
#   arf-K    with --arf-lanes N: ARF only, on part K of N cost-balanced dataset groups.
#            ARF is single-threaded pandas work: 15.6 min for adult on one core (local
#            measurement), roughly 20 h for 9 datasets x 5 seeds in a single lane.
# Every lane evaluates each run right after generating it. No throttling and no time cap by
# default (--timeout-min N sets one). When every lane has finished, a marker is written:
# results/ALL_DONE for origin remote, results/ALL_DONE.<origin> for any other origin.
# The final pass then prints the job statuses read from the result rows (run.py progress).
#
# Options: --timeout-min N          per-run cap in minutes (default 0 = none)
#          --seeds "0 1 2 3 4"      seeds for a full run
#          --final-lanes 3  --final-threads 10
#          --cpu-threads 12  --gpu-threads 6  --arf-threads 2
#          --arf-lanes N            run ARF in N extra lanes (0 = inside the cpu lane, last)
#          --split-arf              same as --arf-lanes 1
#          --smoke-datasets "adult beijing_pm25" | all
#                                   datasets for --smoke (default adult; "all" checks every
#                                   method on every dataset at 3,000 rows)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPETE="$(dirname "$HERE")"
PY="${PY:-$COMPETE/.venv/bin/python}"
ORIG_ARGS=("$@")
PASS=first
SMOKE=0
FOREGROUND=0
TIMEOUT=0
SEEDS="0 1 2 3 4"
FINAL_ORIGIN=remote3
FINAL_LANES=3
FINAL_THREADS=10
CPU_THREADS=12
GPU_THREADS=6
ARF_THREADS=2
ARF_LANES=0
SMOKE_DATASETS="adult"

while [ $# -gt 0 ]; do
  case "$1" in
    --final) PASS=final ;;
    --origin) FINAL_ORIGIN="$2"; shift ;;
    --smoke) SMOKE=1 ;;
    --foreground) FOREGROUND=1 ;;
    --timeout-min) TIMEOUT="$2"; shift ;;
    --seeds) SEEDS="$2"; shift ;;
    --final-lanes) FINAL_LANES="$2"; shift ;;
    --final-threads) FINAL_THREADS="$2"; shift ;;
    --cpu-threads) CPU_THREADS="$2"; shift ;;
    --gpu-threads) GPU_THREADS="$2"; shift ;;
    --arf-threads) ARF_THREADS="$2"; shift ;;
    --arf-lanes) ARF_LANES="$2"; shift ;;
    --split-arf) ARF_LANES=1 ;;
    --smoke-datasets) SMOKE_DATASETS="$2"; shift ;;
    -h|--help) sed -n '2,48p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$ARF_LANES" in ''|*[!0-9]*) echo "--arf-lanes needs a number" >&2; exit 2 ;; esac
case "$FINAL_LANES" in ''|0|*[!0-9]*) echo "--final-lanes needs a number above 0" >&2; exit 2 ;; esac

[ -x "$PY" ] || { echo "compete venv missing; run setup.sh first" >&2; exit 1; }
if [ "$PASS" = final ]; then
  case "$FINAL_ORIGIN" in remote[3-9]) ;; *) echo "--origin must be remote3 to remote9" >&2; exit 2 ;; esac
  if [ "$SMOKE" = 1 ]; then ORIGIN="smoke${FINAL_ORIGIN#remote}"; else ORIGIN="$FINAL_ORIGIN"; fi
else
  if [ "$SMOKE" = 1 ]; then ORIGIN=smoke; else ORIGIN=remote; fi
fi
if [ "$ORIGIN" = remote ]; then MARKER="$COMPETE/results/ALL_DONE"; else MARKER="$COMPETE/results/ALL_DONE.$ORIGIN"; fi
LOGS="$COMPETE/logs/$ORIGIN"
mkdir -p "$LOGS"

if [ "$SMOKE" = 0 ] && [ "$FOREGROUND" = 0 ]; then
  nohup setsid bash "$0" --foreground ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"} >> "$LOGS/run.out" 2>&1 < /dev/null &
  echo "started the $PASS pass in the background (supervisor pid $!), origin $ORIGIN"
  echo "progress:  bash $HERE/status.sh $ORIGIN"
  echo "log:       $LOGS/run.out and $LOGS/lane-*.log"
  echo "resume:    bash $HERE/run.sh ${ORIG_ARGS[*]-}   (finished rows are skipped)"
  exit 0
fi

if [ "$SMOKE" = 1 ]; then
  SHOWN_SEEDS="0 (smoke: $SMOKE_DATASETS, 3,000 rows)"
  [ "$ARF_LANES" -gt 1 ] && ARF_LANES=1          # one small dataset needs one ARF lane at most
  [ "$TIMEOUT" = 0 ] && TIMEOUT=15               # a cap turns a hang into a visible timeout row
else
  SHOWN_SEEDS="$SEEDS"
fi
echo "$(date -u +%FT%TZ) run.sh pass=$PASS smoke=$SMOKE origin=$ORIGIN seeds=$SHOWN_SEEDS timeout=$TIMEOUT final_lanes=$FINAL_LANES final_threads=$FINAL_THREADS arf_lanes=$ARF_LANES cpu_threads=$CPU_THREADS gpu_threads=$GPU_THREADS"
if [ -f "$COMPETE/ENGINE_COMMIT" ]; then echo "engine stamp: $(tr -d '\n' < "$COMPETE/ENGINE_COMMIT")"; fi
if [ "$PASS" = first ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
fi

COMMON=(--origin "$ORIGIN" --priority normal --timeout-min "$TIMEOUT")
if [ "$SMOKE" = 1 ]; then
  COMMON+=(--smoke)
  SEED_ARGS=()
  # shellcheck disable=SC2206
  SMOKE_ARR=($SMOKE_DATASETS)
  DS_CPU=(--datasets "${SMOKE_ARR[@]}"); DS_A=("${DS_CPU[@]}"); DS_B=("${DS_CPU[@]}")
  GPU_A_METHODS=(sdv-ctgan mostlyai)
  GPU_B_METHODS=(sdv-tvae synthcity-ddpm)
else
  # shellcheck disable=SC2206
  SEED_ARR=($SEEDS)
  SEED_ARGS=(--seeds "${SEED_ARR[@]}")
  DS_CPU=(--datasets all); DS_A=(--datasets gpu-a); DS_B=(--datasets gpu-b)
  GPU_A_METHODS=(deep)
  GPU_B_METHODS=(deep)
fi

lane() {
  local name="$1"; shift
  "$PY" "$COMPETE/run.py" run --lane "$name" "${COMMON[@]}" "$@" >> "$LOGS/lane-$name.out" 2>&1
}

LANES=()
PIDS=()
if [ "$PASS" = final ]; then
  # one lane is enough for the smoke sample; the full pass splits the datasets by cost
  if [ "$SMOKE" = 1 ]; then FINAL_LANES=1; fi
  for ((k = 1; k <= FINAL_LANES; k++)); do
    if [ "$SMOKE" = 1 ]; then DS_FINAL=("${DS_CPU[@]}"); else DS_FINAL=(--datasets "part:$k/$FINAL_LANES"); fi
    LANES+=("p3-$k")
    lane "p3-$k" --methods ectype-final "${DS_FINAL[@]}" "${SEED_ARGS[@]}" \
      --threads "$FINAL_THREADS" --no-gpu & PIDS+=($!)
  done
else
  if [ "$ARF_LANES" -gt 0 ]; then
    CPU_METHODS=(reference ectype-all sdv-gaussiancopula cart)
  else
    CPU_METHODS=(light --defer arf)               # ARF last: the slowest light method
  fi
  LANES=(cpu gpu-a gpu-b)
  lane cpu --methods "${CPU_METHODS[@]}" "${DS_CPU[@]}" "${SEED_ARGS[@]}" \
    --threads "$CPU_THREADS" --no-gpu & PIDS+=($!)
  lane gpu-a --methods "${GPU_A_METHODS[@]}" "${DS_A[@]}" "${SEED_ARGS[@]}" \
    --threads "$GPU_THREADS" --allow-gpu --gpu-shared 2 & PIDS+=($!)
  lane gpu-b --methods "${GPU_B_METHODS[@]}" "${DS_B[@]}" "${SEED_ARGS[@]}" \
    --threads "$GPU_THREADS" --allow-gpu --gpu-shared 2 & PIDS+=($!)
  for ((k = 1; k <= ARF_LANES; k++)); do
    if [ "$SMOKE" = 1 ]; then DS_ARF=("${DS_CPU[@]}"); else DS_ARF=(--datasets "part:$k/$ARF_LANES"); fi
    LANES+=("arf-$k")
    lane "arf-$k" --methods arf "${DS_ARF[@]}" "${SEED_ARGS[@]}" \
      --threads "$ARF_THREADS" --no-gpu & PIDS+=($!)
  done
fi
echo "lanes started: ${LANES[*]} (pids ${PIDS[*]})"

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then FAIL=1; fi
done
echo "$(date -u +%FT%TZ) all lanes exited (failure flag $FAIL)"

if [ "$SMOKE" = 1 ]; then
  "$PY" "$COMPETE/run.py" finalize --origin "$ORIGIN" --lanes "${LANES[@]}" --marker "$MARKER" || true
  "$PY" "$COMPETE/run.py" rows --origin "$ORIGIN"
  if [ "$PASS" = final ]; then
    "$PY" "$COMPETE/run.py" rows --origin "$ORIGIN" --check --methods ectype-final
  else
    "$PY" "$COMPETE/run.py" rows --origin "$ORIGIN" --check
  fi
  exit $?
fi
RC=0
"$PY" "$COMPETE/run.py" finalize --origin "$ORIGIN" --lanes "${LANES[@]}" --marker "$MARKER" || RC=$?
if [ "$PASS" = final ]; then
  # the statuses that count: read from the result rows, not from the lane logs
  "$PY" "$COMPETE/run.py" progress --origin "$ORIGIN" --methods ectype-final \
    --seeds "${SEED_ARR[@]}" || RC=$?
fi
exit "$RC"
