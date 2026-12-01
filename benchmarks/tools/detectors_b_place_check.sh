#!/usr/bin/env bash
# Detectors part B: the research lines of every probe table, then test files one process each.
#
#   bash benchmarks/tools/detectors_b_place_check.sh <processes> <test path> [<test path> ...]
#
# out/research.txt is benchmarks/tools/detectors_b_research.py's output (all places); the test
# results are benchmarks/tools/remote_suite.sh's (out/SUMMARY.txt, out/TOTAL.txt).
set -u
P="$1"
shift
mkdir -p out
timeout 3600 python benchmarks/tools/detectors_b_research.py out/research.txt > out/research.log 2>&1
echo "research exit $?" >> out/research.log
bash benchmarks/tools/remote_suite.sh "$P" all "$@"
