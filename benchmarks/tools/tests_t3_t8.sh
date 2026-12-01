#!/usr/bin/env bash
# The named test files at 3 and at 8 threads, side by side (one pytest process per thread
# count, each under a one-hour timeout). out/t3.txt and out/t8.txt hold pytest's output with
# the xfail, xpass and failure lines (-rxXf) and the exit code; out/platform-t<N>.txt names
# the machine, the library versions and the thread pool polars uses.
#
#   bash benchmarks/tools/tests_t3_t8.sh <path> [<path> ...]
set -u
mkdir -p out
run() {
    t="$1"
    shift
    (
        export POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t"
        python -c "import platform, sys, numpy, scipy, polars, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'polars', polars.__version__, 'ectype', ectype.__version__, ectype.__file__, 'polars threads', polars.thread_pool_size())" > "out/platform-t$t.txt" 2>&1
        timeout -k 10 3600 python -m pytest "$@" -p no:cacheprovider -o addopts="" -q -rxXf > "out/t$t.txt" 2>&1
        echo "exit $?" >> "out/t$t.txt"
    )
}
run 3 "$@" &
run 8 "$@" &
wait
exit 0
