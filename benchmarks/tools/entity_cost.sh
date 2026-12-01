#!/usr/bin/env bash
# The entity detector's cost on the development set, one process per table (entity_cost.py),
# then the few-keys probe (entity_keys_probe.py, one process).
#
#   bash benchmarks/tools/entity_cost.sh <processes>
#
# Writes out/entity/<index>.jsonl and .log per table, out/entity.jsonl (all tables, in
# registry order), out/EXITS.txt and out/probe.txt. Each process holds one table in memory:
# at most 8 processes on the rented machine. ECTYPE_DEVSET_ROOT defaults to /data/public-data.
set -u
P="$1"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
export ECTYPE_DEVSET_ROOT="${ECTYPE_DEVSET_ROOT:-/data/public-data}"
mkdir -p out/entity
N="$(grep -c '^\[\[table\]\]' benchmarks/compete/devset/tables.toml)"
seq 0 $((N - 1)) | xargs -P "$P" -I{} sh -c \
    'timeout 3600 python benchmarks/tools/entity_cost.py out/entity/{}.jsonl --index {} > out/entity/{}.log 2>&1; echo "exit $?" >> out/entity/{}.log'
: > out/entity.jsonl
for i in $(seq 0 $((N - 1))); do
    cat "out/entity/$i.jsonl" >> out/entity.jsonl 2>/dev/null
done
grep -h "^exit" out/entity/*.log | sort | uniq -c > out/EXITS.txt
timeout 3600 python -u benchmarks/tools/entity_keys_probe.py > out/probe.txt 2>&1
echo "probe exit $?" >> out/EXITS.txt
exit 0
