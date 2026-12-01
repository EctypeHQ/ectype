#!/usr/bin/env bash
# The calibration-effect test's two quantities over fit seeds, the tag's
# engine (released_src/, present only in a throwaway variant commit) against the tree's (src/).
# Usage: bash benchmarks/tools/calib_seeds.sh <processes> <limit s per case>
set -u
P="${1:-12}"; L="${2:-1200}"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
T=benchmarks/tools/calib_seeds.py
mkdir -p out/cases
test -d released_src/ectype || { echo "no released_src/ectype in this commit" > out/ERROR.txt; exit 1; }
PYTHONPATH="$PWD/released_src" python -c "import ectype; print('tag', ectype.__file__)" > out/engines.txt 2>&1
python -c "import ectype; print('tree', ectype.__file__)" >> out/engines.txt 2>&1
python "$T" --cases out/cases.txt

one() {
    local engine="$1" d="$2" s="$3" f="out/cases/$1-$2-$3.jsonl"
    if [ "$engine" = tag ]; then
        PYTHONPATH="$PWD/released_src" timeout -k 5 "$L" python "$T" "$engine" "$d" "$s" "$f" > "$f.log" 2>&1
    else
        timeout -k 5 "$L" python "$T" "$engine" "$d" "$s" "$f" > "$f.log" 2>&1
    fi
    echo "exit $?" >> "$f.log"
}
export -f one
export T L
date -u +"start %FT%TZ" > out/times.txt
xargs -P "$P" -L 1 bash -c 'one "$@"' _ < out/cases.txt
date -u +"end %FT%TZ" >> out/times.txt
cat out/cases/*.jsonl > out/all.jsonl
python "$T" --summary out/all.jsonl > out/summary.txt 2>&1
exit 0
