#!/usr/bin/env bash
# Second round of rare_more.sh (where the trial loses ordinary boolean levels, and research
# with an ordinary boolean feature), at one thread count, on engines/<name>/src. One job.
#
#   bash benchmarks/tools/rare_more2.sh <threads> <processes>
#
# bools (A(ii)'s arrangement), k = m, 2m, 5m, 10m of 1,000 and 20,000 rows, standard and
#   strict, on base (a8643a8d), c2 (eb81a7c5), prek1 (d269a980), tip (ae755eb4);
# lone (A(i)) on tip;
# researchbool, k = 1, 2, 5, 10 of 1,000, on rel030, rel031, c2, tip, t9.
# Results: out/t<threads>/<engine>/<case>.json and .log, out/t<threads>/TABLES.md.
set -u
T="$1"
P="$2"
export POLARS_MAX_THREADS="$T" OMP_NUM_THREADS="$T" OPENBLAS_NUM_THREADS="$T" MKL_NUM_THREADS="$T"
ROOT="$(pwd)"
O="out/t$T"
mkdir -p "$O"
: > "$O/tasks.txt"
for e in rel030 rel031 t9 c2 tip base prek1; do
    mkdir -p "$O/$e"
    PYTHONPATH="$ROOT/engines/$e/src" python -c "import platform, sys, numpy, polars, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'numpy', numpy.__version__, 'polars', polars.__version__, polars.thread_pool_size(), 'threads', 'ectype', ectype.__version__, ectype.__file__)" > "$O/$e/platform.txt" 2>&1
done
for pm in standard:10 strict:20; do
    policy="${pm%%:*}"
    m="${pm#*:}"
    for f in 1 2 5 10; do
        for n in 1000 20000; do
            echo "tip lone $((f * m)) $n $policy" >> "$O/tasks.txt"
            for e in base c2 prek1 tip; do
                echo "$e bools $((f * m)) $n $policy" >> "$O/tasks.txt"
            done
        done
    done
done
for e in rel030 rel031 c2 tip t9; do
    for k in 1 2 5 10; do
        echo "$e researchbool $k" >> "$O/tasks.txt"
    done
done

run_one() {
    e="$1"
    shift
    o="$O/$e/$(echo "$*" | tr ' ' '-')"
    PYTHONPATH="$ROOT/engines/$e/src" timeout -k 10 1800 python benchmarks/tools/rare_more.py \
        "$@" "$o.json" > "$o.log" 2>&1
    echo "exit $?" >> "$o.log"
}
export -f run_one
export ROOT O
date -u +"start %FT%TZ" > "$O/times.txt"
xargs -P "$P" -L 1 bash -c 'run_one "$@"' _ < "$O/tasks.txt"
date -u +"end %FT%TZ" >> "$O/times.txt"
python benchmarks/tools/rare_more_table.py "$O" > "$O/TABLES.md" 2> "$O/table.log"
exit 0
