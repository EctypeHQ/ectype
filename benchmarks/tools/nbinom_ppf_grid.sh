#!/usr/bin/env bash
# The negative binomial quantile grid and the column cases of benchmarks/tools/nbinom_ppf_grid.py,
# for the rented machine. Every call that can hang runs in its own process under `timeout`.
# Usage: bash benchmarks/tools/nbinom_ppf_grid.sh <processes> <call limit s> <column limit s> <grid|columns|columns2|both>
set -u
P="${1:-12}"; L="${2:-20}"; LC="${3:-300}"; WHAT="${4:-both}"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
T=benchmarks/tools/nbinom_ppf_grid.py
mkdir -p out/grid out/columns
python -c "import platform, sys, numpy, scipy, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, ectype.__file__)" > out/platform.txt 2>&1

grid_one() {
    local idx="$1" r="$2" p="$3" u="$4"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -k 2 "$L" python "$T" call "$idx" "$r" "$p" "$u" out \
        > /dev/null 2> "out/grid/$idx.err"
    local rc=$?
    if [ "$rc" -ne 0 ]; then echo "exit $rc" > "out/grid/$idx.status"; else rm -f "out/grid/$idx.err"; fi
}
column_one() {
    local case="$1" n="$2" pol="$3" f="out/columns/$1-$2-$3.txt"
    timeout -k 5 "$LC" python "$T" column "$case" "$n" "$pol" out > "$f" 2>&1
    echo "exit $?" >> "$f"
}
export -f grid_one column_one
export T L LC

if [ "$WHAT" = grid ] || [ "$WHAT" = both ]; then
    python "$T" cases out
    date -u +"grid start %FT%TZ" >> out/times.txt
    xargs -P "$P" -L 1 bash -c 'grid_one "$@"' _ < out/grid_cases.txt
    date -u +"grid end %FT%TZ" >> out/times.txt
    python "$T" collect out
fi
if [ "$WHAT" = columns ] || [ "$WHAT" = both ] || [ "$WHAT" = columns2 ]; then
    if [ "$WHAT" = columns2 ]; then python "$T" columns2 out; else python "$T" columns out; fi
    date -u +"columns start %FT%TZ" >> out/times.txt
    xargs -P "$P" -L 1 bash -c 'column_one "$@"' _ < out/column_cases.txt
    date -u +"columns end %FT%TZ" >> out/times.txt
fi
exit 0
