#!/usr/bin/env bash
# Which commit loses the boolean levels: the bools arrangement of rare_more.py (standard,
# 10 of 1,000 rows, seeds 1-3) on every engine of the measurement commit, in the order of
# engines/ORDER.txt (one line "<name> <commit> <subject>" per engine, oldest first), at 3
# threads; then the first engine that generates no true cell of x_i or x_dt after one that
# does, and that one before it, once more at 8 threads. One job.
#
#   bash benchmarks/tools/rare_bisect.sh <processes>
#
# Results: out/t3/<name>.json, out/t8/<name>.json, out/BISECT.md.
set -u
P="$1"
ROOT="$(pwd)"
mkdir -p out/t3 out/t8

run_one() {
    t="$1"; name="$2"
    PYTHONPATH="$ROOT/engines/$name/src" POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" \
        OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t" timeout -k 10 900 \
        python benchmarks/tools/rare_more.py bools 10 1000 standard "out/t$t/$name.json" \
        > "out/t$t/$name.log" 2>&1
    echo "exit $?" >> "out/t$t/$name.log"
}
export -f run_one
export ROOT
date -u +"t3 start %FT%TZ" > out/times.txt
cut -d' ' -f1 engines/ORDER.txt | xargs -P "$P" -I{} bash -c 'run_one 3 "$1"' _ {}
date -u +"t3 end %FT%TZ" >> out/times.txt
python benchmarks/tools/rare_bisect_read.py engines/ORDER.txt out/t3 > out/pair.txt 2> out/pair.log
if [ -s out/pair.txt ]; then
    # the two engines at 8 threads, side by side (2 x 8 threads)
    for name in $(cat out/pair.txt); do
        run_one 8 "$name" &
    done
    wait
fi
date -u +"t8 end %FT%TZ" >> out/times.txt
python benchmarks/tools/rare_bisect_read.py engines/ORDER.txt out/t3 out/t8 > out/BISECT.md 2>> out/pair.log
exit 0
