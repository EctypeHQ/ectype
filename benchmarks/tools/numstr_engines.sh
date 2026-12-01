#!/usr/bin/env bash
# The numeric-strings probe (benchmarks/tools/numstr_probe.py) on several engines in one job:
# every directory engines/<label>/src of the commit (a throwaway variant carries them) and the
# commit's own src. Output out/numstr-<label>.txt.
# Usage: bash benchmarks/tools/numstr_engines.sh [limit s]
set -u
L="${1:-900}"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
mkdir -p out
timeout -k 5 "$L" python benchmarks/tools/numstr_probe.py > out/numstr-tree.txt 2>&1 &
for d in engines/*/src; do
    [ -d "$d" ] || continue
    label=$(basename "$(dirname "$d")")
    PYTHONPATH="$PWD/$d" timeout -k 5 "$L" python benchmarks/tools/numstr_probe.py > "out/numstr-$label.txt" 2>&1 &
done
wait
exit 0
