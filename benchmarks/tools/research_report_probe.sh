#!/usr/bin/env bash
# research_report_probe.py on several engines at 3 and at 8 threads, side by side (one job,
# one Python: choose it with REMOTE_PYTHON on the run line). NAME:PATH runs with
# PYTHONPATH=PATH/src (PATH "." is this tree's own src). Results: out/<NAME>-t<N>.json,
# out/<NAME>-t<N>.log, out/DIGESTS.txt (one line per run).
#
#   bash benchmarks/tools/research_report_probe.sh NAME:PATH [NAME:PATH ...]
set -u
ROOT="$(pwd)"
mkdir -p out
run() {
    name="$1"; path="$2"; t="$3"
    PYTHONPATH="$ROOT/$path/src" POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" \
        OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t" timeout -k 10 900 \
        python benchmarks/tools/research_report_probe.py "out/$name-t$t.json" \
        > "out/$name-t$t.log" 2>&1
    echo "exit $?" >> "out/$name-t$t.log"
}
for spec in "$@"; do
    run "${spec%%:*}" "${spec#*:}" 3 &
    run "${spec%%:*}" "${spec#*:}" 8 &
done
wait
for f in out/*-t*.json; do
    python -c "import json, sys; r = json.load(open(sys.argv[1])); print(sys.argv[1], r['engine'], r['python'], 'numpy', r['numpy'], 'scipy', r['scipy'], 'threads', r['polars_threads'], 'rows', r['rows_hash'], 'report', r['report_digest'], 'fp030', r.get('content_hash_as_030'))" "$f"
done > out/DIGESTS.txt 2>&1
exit 0
