#!/usr/bin/env bash
# The detectors' cost on the development set, one process per table (detect_cost.py).
#
#   bash benchmarks/tools/detect_cost.sh <processes>
#
# Writes out/cost/<index>.jsonl and .log per table, then out/cost.jsonl (all tables, in
# registry order). Each process holds one table in memory: at most 8 processes on the rented
# machine. ECTYPE_DEVSET_ROOT defaults to /data/public-data.
set -u
P="$1"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
export ECTYPE_DEVSET_ROOT="${ECTYPE_DEVSET_ROOT:-/data/public-data}"
mkdir -p out/cost
N="$(grep -c '^\[\[table\]\]' benchmarks/compete/devset/tables.toml)"
seq 0 $((N - 1)) | xargs -P "$P" -I{} sh -c \
    'timeout 3600 python benchmarks/tools/detect_cost.py out/cost/{}.jsonl --index {} > out/cost/{}.log 2>&1; echo "exit $?" >> out/cost/{}.log'
: > out/cost.jsonl
for i in $(seq 0 $((N - 1))); do
    cat "out/cost/$i.jsonl" >> out/cost.jsonl 2>/dev/null
done
grep -h "^exit" out/cost/*.log | sort | uniq -c > out/EXITS.txt
exit 0
