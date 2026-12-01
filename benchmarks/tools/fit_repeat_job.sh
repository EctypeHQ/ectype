#!/usr/bin/env bash
# One job of the fit-repeatability work on the rented machine. Parts (any of them, in this
# order): `research` (the 0.3.2 development line's three research instruments, out/research*.txt), `time` (the
# fit time of two tables of a million rows at 3 and at 8 threads, out/fit_time_t*.json),
# `repeat` (fit_repeat.py over every case at 1, 3 and 8 threads, out/all), `tests` (the test
# files given after `--`, one pytest process each, at 3 threads and again at 8, under
# out/tests_t3 and out/tests_t8), `t20` (fit_repeat.py over every case at 20 threads, one
# process at a time, out/t20). Times in out/job_times.txt.
#   bash benchmarks/tools/fit_repeat_job.sh <part,part,...> [-- <test file> ...]
set -u
PARTS=",$1,"; shift
[ "${1:-}" = "--" ] && shift
mkdir -p out
python -c "import platform, sys, numpy, polars, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'numpy', numpy.__version__, 'polars', polars.__version__, 'ectype', ectype.__version__, ectype.__file__)" > out/platform.txt 2>&1
stamp() { date -u +"$1 %FT%TZ" >> out/job_times.txt; }

if [[ "$PARTS" == *,research,* ]]; then
    stamp "research start"
    POLARS_MAX_THREADS=3 bash benchmarks/tools/research_three.sh 3000
fi
if [[ "$PARTS" == *,time,* ]]; then
    for t in 3 8; do
        stamp "time t$t start"
        POLARS_MAX_THREADS=$t OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t \
            timeout -k 5 3600 python benchmarks/tools/fit_time_million.py "out/fit_time_t$t.json" 2 \
            > "out/fit_time_t$t.log" 2>&1
    done
fi
if [[ "$PARTS" == *,repeat,* ]]; then
    stamp "repeat start"
    timeout -k 5 10800 python benchmarks/tools/fit_repeat.py run --out out/all --threads 1,3,8 \
        --fits 3 --procs 2 --jobs 12 --jobs-at 8=4 > out/repeat.log 2>&1
fi
if [[ "$PARTS" == *,tests,* ]] && [ "$#" -gt 0 ]; then
    for t in 3 8; do
        stamp "tests t$t start"
        mkdir -p "out/tests_t$t"
        p=12; [ "$t" = 8 ] && p=4
        printf '%s\n' "$@" | POLARS_MAX_THREADS=$t OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t \
            MKL_NUM_THREADS=$t xargs -P "$p" -I{} bash -c \
            'f="$1"; o="out/tests_t'"$t"'/$(echo "$f" | tr "/" "_").txt"; timeout -k 5 3600 python -m pytest "$f" -p no:cacheprovider -o addopts="" -q > "$o" 2>&1; echo "exit $?" >> "$o"' _ {}
        for o in out/tests_t$t/*.txt; do
            echo "$(basename "$o") | $(grep -E 'passed|failed|error|no tests ran' "$o" | tail -1) | $(tail -1 "$o")"
        done > "out/tests_t$t.summary"
    done
fi
if [[ "$PARTS" == *,t20,* ]]; then
    stamp "t20 start"
    timeout -k 5 14400 python benchmarks/tools/fit_repeat.py run --out out/t20 --threads 20 \
        --fits 3 --procs 2 --jobs 1 > out/t20.log 2>&1
fi
stamp "end"
exit 0
