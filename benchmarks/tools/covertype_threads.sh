#!/usr/bin/env bash
# Covertype seed 0 at several thread settings (see covertype_threads.py), one job on the
# rented machine. Settings: polars threads / BLAS-OpenMP threads = 3/3, 8/8, 3/8, 8/3; then
# 3/3 and 8/8 again with the modules of argument 1 traced (comma list; default the chain
# copula). At most two fits at a time (16 threads). Results under out/cov/.
#   bash benchmarks/tools/covertype_threads.sh [modules]
set -u
MODS="${1:-ectype.models.chain}"
OUT="out/cov"
mkdir -p "$OUT"
python -c "import platform, sys, polars, numpy, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'polars', polars.__version__, 'numpy', numpy.__version__, ectype.__file__)" > "$OUT/platform.txt" 2>&1
POLARS_MAX_THREADS=3 timeout 1800 python benchmarks/tools/covertype_threads.py prep "$OUT" > "$OUT/prep.log" 2>&1 || { echo "prep failed"; exit 2; }
fit() {  # tag polars-threads blas-threads [modules]
    env POLARS_MAX_THREADS="$2" OMP_NUM_THREADS="$3" OPENBLAS_NUM_THREADS="$3" \
        MKL_NUM_THREADS="$3" timeout 3600 python benchmarks/tools/covertype_threads.py fit \
        "$OUT" "$1" ${4:-} > "$OUT/$1.log" 2>&1
    echo "fit $1 exit $?"
}
fit p3b3 3 3 & fit p8b8 8 8 & wait
fit p3b8 3 8 & fit p8b3 8 3 & wait
fit p3b3t 3 3 "$MODS" & fit p8b8t 8 8 "$MODS" & wait
for pair in "p3b3 p8b8" "p3b3 p3b8" "p3b3 p8b3" "p8b8 p3b8" "p8b8 p8b3" "p3b3 p3b3t" "p8b8 p8b8t" "p3b3t p8b8t"; do
    set -- $pair
    timeout 900 python benchmarks/tools/covertype_threads.py compare "$OUT" "$1" "$2" >> "$OUT/COMPARE.txt" 2>&1
done
cat "$OUT/COMPARE.txt"
exit 0
