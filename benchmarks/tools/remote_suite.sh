#!/usr/bin/env bash
# Run test files one pytest process each and write one result file per test file under out/.
#
#   bash benchmarks/tools/remote_suite.sh <processes> <all|notslow> <path> [<path> ...]
#
# <path> is a test file or a folder (searched for test_*.py). out/platform.txt names the
# machine and the library versions, out/SUMMARY.txt has one line per test file (its last
# pytest line and exit code), out/TOTAL.txt the counts. Exit code 5 (no test selected) is
# not a failure. Meant for a machine with many cores; three threads per process.
set -u
P="$1"
MARK="$2"
shift 2
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
mkdir -p out
python -c "import platform, sys, numpy, scipy, polars, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'polars', polars.__version__, 'ectype', ectype.__version__, ectype.__file__, 'polars threads', polars.thread_pool_size())" > out/platform.txt 2>&1
find "$@" -name 'test_*.py' | sort > out/files.txt

run_one() {
    f="$1"
    o="out/$(echo "$f" | tr '/' '_').txt"
    if [ "$MARK" = "notslow" ]; then
        python -m pytest "$f" -p no:cacheprovider -o addopts="" -q -m "not slow" > "$o" 2>&1
    else
        python -m pytest "$f" -p no:cacheprovider -o addopts="" -q > "$o" 2>&1
    fi
    echo "exit $?" >> "$o"
}
export -f run_one
export MARK
xargs -P "$P" -I{} bash -c 'run_one "$1"' _ {} < out/files.txt

: > out/SUMMARY.txt
while read -r f; do
    o="out/$(echo "$f" | tr '/' '_').txt"
    last="$(grep -E 'passed|failed|error|no tests ran|deselected' "$o" | tail -1)"
    code="$(tail -1 "$o")"
    echo "$f | $last | $code" >> out/SUMMARY.txt
done < out/files.txt
{
    echo "files $(wc -l < out/files.txt)"
    echo "exit 0: $(grep -c '| exit 0$' out/SUMMARY.txt)"
    echo "exit 5 (nothing selected): $(grep -c '| exit 5$' out/SUMMARY.txt)"
    echo "other exits: $(grep -v -c -E '\| exit (0|5)$' out/SUMMARY.txt)"
    grep -v -E '\| exit (0|5)$' out/SUMMARY.txt
} > out/TOTAL.txt
exit 0
