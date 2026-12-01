#!/usr/bin/env bash
# From how many rows is a rare level generated, on several engines (one job).
#
#   bash benchmarks/tools/rare_level.sh <processes> NAME:PATH [NAME:PATH ...]
#
# Each NAME:PATH is an engine: PYTHONPATH=PATH/src. For every engine, kind (bool, one),
# policy (standard m = 10, strict m = 20), rows held (m, 2m, 5m, 10m) and table size (1,000
# and 20,000 rows) one process runs benchmarks/tools/rare_level.py (three threads, a 30-minute
# timeout) into out/<NAME>/<case>.json; out/TABLE.md is the table (rare_level_table.py).
set -u
P="$1"
shift
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
ROOT="$(pwd)"
mkdir -p out
: > out/tasks.txt
for spec in "$@"; do
    name="${spec%%:*}"
    path="${spec#*:}"
    mkdir -p "out/$name"
    PYTHONPATH="$ROOT/$path/src" python -c "import platform, sys, numpy, polars, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'numpy', numpy.__version__, 'polars', polars.__version__, 'ectype', ectype.__version__, ectype.__file__)" > "out/$name/platform.txt" 2>&1
    for kind in bool one; do
        for pm in standard:10 strict:20; do
            policy="${pm%%:*}"
            m="${pm#*:}"
            for f in 1 2 5 10; do
                for n in 1000 20000; do
                    echo "$name $path $kind $((f * m)) $n $policy" >> out/tasks.txt
                done
            done
        done
    done
done

run_one() {
    name="$1"; path="$2"; kind="$3"; held="$4"; n="$5"; policy="$6"
    o="out/$name/$kind-$held-$n-$policy"
    PYTHONPATH="$ROOT/$path/src" timeout -k 10 1800 python benchmarks/tools/rare_level.py \
        "$kind" "$held" "$n" "$policy" "$o.json" > "$o.log" 2>&1
    echo "exit $?" >> "$o.log"
}
export -f run_one
export ROOT
date -u +"start %FT%TZ" > out/times.txt
xargs -P "$P" -L 1 bash -c 'run_one "$@"' _ < out/tasks.txt
date -u +"end %FT%TZ" >> out/times.txt
python benchmarks/tools/rare_level_table.py out "$@" > out/TABLE.md 2> out/table.log
exit 0
