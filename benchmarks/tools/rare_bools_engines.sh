#!/usr/bin/env bash
# The bools arrangement of rare_more.py on every engines/<name>/src of the measurement
# commit, two cases (standard, 10 of 1,000 rows; strict, 20 of 20,000 rows), at 3 threads
# (all engines at once) and then at 8 threads (four processes at a time). One job.
#
#   bash benchmarks/tools/rare_bools_engines.sh
#
# Results: out/t<threads>/<name>-<case>.json and .log.
set -u
ROOT="$(pwd)"
mkdir -p out/t3 out/t8
run_one() {
    t="$1"; name="$2"; k="$3"; n="$4"; policy="$5"
    o="out/t$t/$name-bools-$k-$n-$policy"
    PYTHONPATH="$ROOT/engines/$name/src" POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" \
        OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t" timeout -k 10 900 \
        python benchmarks/tools/rare_more.py bools "$k" "$n" "$policy" "$o.json" > "$o.log" 2>&1
    echo "exit $?" >> "$o.log"
}
export -f run_one
export ROOT
: > out/tasks.txt
for e in $(ls engines); do
    [ -d "engines/$e/src" ] || continue
    echo "$e 10 1000 standard" >> out/tasks.txt
    echo "$e 20 20000 strict" >> out/tasks.txt
done
date -u +"start %FT%TZ" > out/times.txt
xargs -P 12 -L 1 bash -c 'run_one 3 "$@"' _ < out/tasks.txt
xargs -P 4 -L 1 bash -c 'run_one 8 "$@"' _ < out/tasks.txt
date -u +"end %FT%TZ" >> out/times.txt
exit 0
