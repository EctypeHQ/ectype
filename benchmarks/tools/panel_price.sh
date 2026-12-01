#!/usr/bin/env bash
# The panel benchmark (benchmarks/panels/PROTOCOL.md, unchanged) on the rented machine: each table
# prepared from /data/public-data/business-panels into ./work (never under out/, so no data
# comes back), then run; one process per table, at most <processes> at once.
#
#   bash benchmarks/tools/panel_price.sh <processes> <label> <seeds> <methods> <table> [<table> ...]
#
# Results: out/<label>-<table>.jsonl, logs out/<label>-<table>.log.
set -u
P="$1"; LABEL="$2"; SEEDS="$3"; METHODS="$4"; shift 4
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}" LABEL SEEDS METHODS
mkdir -p out work
one() {
  t="$1"
  python benchmarks/panels/bench_run.py prepare --data /data/public-data/business-panels --table "$t" --work work > "out/$LABEL-$t.log" 2>&1 || { echo "prepare failed" >> "out/$LABEL-$t.log"; return 0; }
  python benchmarks/panels/bench_run.py run --table "$t" --work work --out "out/$LABEL-$t.jsonl" --seeds "$SEEDS" --methods "$METHODS" --label "$LABEL" >> "out/$LABEL-$t.log" 2>&1
  echo "exit $?" >> "out/$LABEL-$t.log"
}
export -f one
printf "%s\n" "$@" | xargs -P "$P" -I{} bash -c 'one "$1"' _ {}
exit 0
