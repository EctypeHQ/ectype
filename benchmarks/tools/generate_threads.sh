#!/usr/bin/env bash
# Generation from one fingerprint at 1, 3, 8 and 20 threads (see generate_threads.py), one job
# on the rented machine: fit once at 3 threads, then generate in fresh processes, two per
# thread count, one process at a time (never more than 20 threads). Results under out/gen/.
#   bash benchmarks/tools/generate_threads.sh
set -u
OUT="out/gen"
mkdir -p "$OUT"
python -c "import platform, sys, polars, numpy, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'polars', polars.__version__, 'numpy', numpy.__version__, 'ectype', ectype.__version__, ectype.__file__)" > "$OUT/platform.txt" 2>&1
env POLARS_MAX_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
    timeout 5400 python benchmarks/tools/generate_threads.py fit "$OUT" > "$OUT/fit.log" 2>&1
echo "fit exit $?"
for t in 1 3 8 20; do
    for p in a b; do
        env -u PYTHONHASHSEED POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" \
            OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t" timeout 3600 \
            python benchmarks/tools/generate_threads.py gen "$OUT" "t${t}${p}" > "$OUT/gen-t${t}${p}.log" 2>&1
        echo "gen t${t}${p} exit $?"
    done
done
python benchmarks/tools/generate_threads.py compare "$OUT"
exit 0
