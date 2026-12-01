#!/usr/bin/env bash
# One test file on several engines, at 3 and at 8 threads, side by side: NAME:PATH runs it
# with PYTHONPATH=PATH/src (PATH "." is this tree's own src). out/<NAME>-t<N>.txt holds
# pytest's output (-rxXf) and the exit code; its first line names the engine file.
#
#   bash benchmarks/tools/tests_engines_t3_t8.sh <test file> NAME:PATH [NAME:PATH ...]
set -u
F="$1"
shift
ROOT="$(pwd)"
mkdir -p out
run() {
    name="$1"; path="$2"; t="$3"
    o="out/$name-t$t.txt"
    (
        export PYTHONPATH="$ROOT/$path/src"
        export POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t"
        python -c "import sys, polars, ectype; print('engine', ectype.__version__, ectype.__file__, 'python', sys.version.split()[0], 'polars threads', polars.thread_pool_size())" > "$o" 2>&1
        timeout -k 10 1800 python -m pytest "$F" -p no:cacheprovider -o addopts="" -q -rxXf >> "$o" 2>&1
        echo "exit $?" >> "$o"
    )
}
for spec in "$@"; do
    name="${spec%%:*}"
    path="${spec#*:}"
    run "$name" "$path" 3 &
    run "$name" "$path" 8 &
done
wait
exit 0
