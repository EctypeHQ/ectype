#!/usr/bin/env bash
# One job of the 0.3.2 development line on the rented machine: the three research instruments,
# the old files' frames, the marginal kinds of the development tables per engine, and a list
# of test files, in that order. Results under out/.
# Usage: bash benchmarks/tools/trunk_job.sh <data root> <engines L:SRC,L:SRC,... or -> <test file> ...
set -u
ROOT="$1"; ENGINES="${2//,/ }"; shift 2
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
mkdir -p out
date -u +"research start %FT%TZ" >> out/job_times.txt
bash benchmarks/tools/research_three.sh 3000
date -u +"frames start %FT%TZ" >> out/job_times.txt
timeout -k 5 900 python benchmarks/tools/old_files_frames.py out/oldframes > out/oldframes.log 2>&1
if [ -n "$ENGINES" ] && [ "$ENGINES" != "-" ]; then
    date -u +"kinds start %FT%TZ" >> out/job_times.txt
    # shellcheck disable=SC2086
    bash benchmarks/tools/selection_kinds.sh 8 1200 "$ROOT" $ENGINES
fi
if [ "$#" -gt 0 ]; then
    date -u +"tests start %FT%TZ" >> out/job_times.txt
    bash benchmarks/tools/remote_suite.sh 12 all "$@"
fi
date -u +"end %FT%TZ" >> out/job_times.txt
exit 0
