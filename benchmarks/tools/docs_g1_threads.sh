#!/usr/bin/env bash
# Generation from one fingerprint at 1, 3, 8 and 20 threads, per engine (the documentation
# item's gap G1). For each NAME=SRC: put SRC (a folder holding the package `ectype`) first on
# PYTHONPATH, fit each case ONCE at 3 threads with generate_threads.py, then generate from the
# same saved files in fresh processes, two per thread count, one process at a time (never
# more than 20 threads), and compare the frames by hash. Results under out/g1-NAME/.
#   bash benchmarks/tools/docs_g1_threads.sh rel031=g1-engines/rel031/src t10=src
# A few tables of different kinds (fabricated, from the tests' helpers); GT_CASES narrows.
set -u
export GT_CASES="${GT_CASES:-features-chain_copula,features-gaussian_copula,features-forest_copula,plain,panel-retail,series}"
export GT_ROWS="${GT_ROWS:-50000}"
export GT_BIG_ROWS="${GT_BIG_ROWS:-20000}"
TOOL="benchmarks/tools/generate_threads.py"
for spec in "$@"; do
    name="${spec%%=*}"
    src="$(cd "${spec#*=}" && pwd)"
    OUT="out/g1-$name"
    mkdir -p "$OUT"
    export PYTHONPATH="$src"
    python -c "import platform, sys, polars, numpy, scipy, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'polars', polars.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'ectype', ectype.__version__, ectype.__file__)" > "$OUT/platform.txt" 2>&1
    env POLARS_MAX_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
        timeout 3600 python "$TOOL" fit "$OUT" > "$OUT/fit.log" 2>&1
    echo "$name fit exit $?"
    for t in 1 3 8 20; do
        for p in a b; do
            env -u PYTHONHASHSEED POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" \
                OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t" timeout 1800 \
                python "$TOOL" gen "$OUT" "t${t}${p}" > "$OUT/gen-t${t}${p}.log" 2>&1
            echo "$name gen t${t}${p} exit $?"
        done
    done
    python "$TOOL" compare "$OUT" > "$OUT/compare.log" 2>&1
    echo "$name compare exit $?"
done
exit 0
