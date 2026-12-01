#!/usr/bin/env bash
# The marginal kinds of every development table's columns, per engine and policy, one process
# per case under `timeout` (benchmarks/tools/selection_kinds.py). Results under out/kinds/.
# Usage: bash benchmarks/tools/selection_kinds.sh <processes> <limit s> <data root> LABEL:SRC [LABEL:SRC ...]
set -u
P="$1"; L="$2"; ROOT="$3"; shift 3
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
T=benchmarks/tools/selection_kinds.py
mkdir -p out/kinds
python "$T" cases "$ROOT" out "$@"
one() {
    timeout -k 5 "$L" python "$T" one "$ROOT" "$1" "$2" "$3" out/kinds > "out/kinds/$1-$2-${3%%:*}.log" 2>&1
    echo "$1 $2 $3 exit $?" >> out/exits.txt
}
export -f one
export T L ROOT
date -u +"start %FT%TZ" >> out/times.txt
xargs -P "$P" -L 1 bash -c 'one "$@"' _ < out/cases.txt
date -u +"end %FT%TZ" >> out/times.txt
for a in "$@"; do for b in "$@"; do
    if [ "${a%%:*}" \< "${b%%:*}" ]; then python "$T" compare out/kinds "${a%%:*}" "${b%%:*}" > "out/compare-${a%%:*}-${b%%:*}.txt"; fi
done; done
exit 0
