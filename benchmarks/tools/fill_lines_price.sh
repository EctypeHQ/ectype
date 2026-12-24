#!/usr/bin/env bash
# The step price of the fill (ADR-0030 section 8.6) on the fabricated panels, for the rented
# machine: fill_lines_price.py once per (fixture, arm), at most <processes> at once, each under
# `timeout`. Fabricated fixtures only (built in the process); nothing is read.
#
#   bash benchmarks/tools/fill_lines_price.sh <processes> <label> [<fixtures>] [<arms>]
#
# Results: out/<label>-<fixture>-<arm>.jsonl, logs out/<label>-<fixture>-<arm>.log, seconds
# in out/<label>-times.txt.
set -u
P="$1"; LABEL="$2"
FIXTURES="${3:-retail,retail_tx,temperature,tickets,branch,promo,two_kind}"
ARMS="${4:-lines,rows}"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}" PYTHONIOENCODING=utf-8 LABEL
mkdir -p out
one() {
  fx="${1%%:*}"; arm="${1##*:}"
  b="out/$LABEL-$fx-$arm"
  rm -f "$b.jsonl"
  t0=$(date -u +%s)
  timeout 2h python -u benchmarks/tools/fill_lines_price.py --fixtures "$fx" --arms "$arm" \
    --label "$LABEL" --json "$b.jsonl" > "$b.log" 2>&1
  rc=$?
  echo "$fx $arm rc $rc seconds $(( $(date -u +%s) - t0 ))" >> "out/$LABEL-times.txt"
}
export -f one
for a in ${ARMS//,/ }; do for f in ${FIXTURES//,/ }; do echo "$f:$a"; done; done |
  xargs -P "$P" -I{} bash -c 'one "$1"' _ {}
exit 0
