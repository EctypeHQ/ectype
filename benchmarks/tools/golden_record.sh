#!/usr/bin/env bash
# Re-record tests/golden/generation.json in this job's tree (ECTYPE_UPDATE_GOLDEN=1) at 3 and
# at 8 threads, one after the other, and keep each under out/ beside the committed one; then
# diff each against the committed file. The committed file is never changed by this job.
#   bash benchmarks/tools/golden_record.sh
set -u
mkdir -p out
cp tests/golden/generation.json out/golden-committed.json
for t in 3 8; do
    cp out/golden-committed.json tests/golden/generation.json
    POLARS_MAX_THREADS="$t" OMP_NUM_THREADS="$t" OPENBLAS_NUM_THREADS="$t" MKL_NUM_THREADS="$t" \
        ECTYPE_UPDATE_GOLDEN=1 timeout -k 10 900 python -m pytest tests/statistical/test_golden.py \
        -p no:cacheprovider -o addopts="" -q -k test_golden_generation > "out/record-t$t.txt" 2>&1
    echo "exit $?" >> "out/record-t$t.txt"
    cp tests/golden/generation.json "out/golden-t$t.json"
    diff out/golden-committed.json "out/golden-t$t.json" > "out/golden-t$t.diff"
done
cp out/golden-committed.json tests/golden/generation.json
exit 0
