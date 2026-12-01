#!/usr/bin/env bash
# chain_leaf_probe.py on every engines/<name>/src of the measurement commit and on this
# tree's own src ("tip"), two cases (standard 10 of 1,000; strict 20 of 20,000), at 3 threads
# (all at once) and then at 8 threads (four at a time). One job.
#   bash benchmarks/tools/chain_leaf_probe.sh
# Results: out/t<threads>/<name>-<k>-<rows>-<policy>.txt and .log.
set -u
ROOT="$(pwd)"
mkdir -p out/t3 out/t8
run_one() {
    t="$1"; name="$2"; k="$3"; n="$4"; policy="$5"
    if [ "$name" = tip ]; then src="$ROOT/src"; else src="$ROOT/engines/$name/src"; fi
    o="out/t$t/$name-$k-$n-$policy"
    PYTHONPATH="$src" POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" OPENBLAS_NUM_THREADS="$t" \
        MKL_NUM_THREADS="$t" timeout -k 10 900 \
        python benchmarks/tools/chain_leaf_probe.py "$k" "$n" "$policy" "$o.txt" > "$o.log" 2>&1
    echo "exit $?" >> "$o.log"
}
export -f run_one
export ROOT
: > out/tasks.txt
for e in tip $(ls engines); do
    [ "$e" = tip ] || [ -d "engines/$e/src" ] || continue
    echo "$e 10 1000 standard" >> out/tasks.txt
    echo "$e 20 20000 strict" >> out/tasks.txt
done
xargs -P 12 -L 1 bash -c 'run_one 3 "$@"' _ < out/tasks.txt
xargs -P 4 -L 1 bash -c 'run_one 8 "$@"' _ < out/tasks.txt
exit 0
