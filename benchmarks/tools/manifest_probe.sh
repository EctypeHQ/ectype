#!/usr/bin/env bash
# manifest_probe.py on several engines at 3 and at 8 threads (NAME:PATH, PYTHONPATH=PATH/src).
# Results: out/manifest/<NAME>-t<N>.{json,manifest.json,log}.
#   bash benchmarks/tools/manifest_probe.sh NAME:PATH [NAME:PATH ...]
set -u
ROOT="$(pwd)"
mkdir -p out/manifest
for spec in "$@"; do
    name="${spec%%:*}"; path="${spec#*:}"
    for t in 3 8; do
        PYTHONPATH="$ROOT/$path/src" POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" \
            OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t" timeout -k 10 900 \
            python benchmarks/tools/manifest_probe.py "out/manifest/$name-t$t" \
            > "out/manifest/$name-t$t.log" 2>&1
        echo "exit $?" >> "out/manifest/$name-t$t.log"
    done
done
exit 0
