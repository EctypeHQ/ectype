#!/usr/bin/env bash
# The old files' frames and generate_to files per engine, for a
# comparison across platforms. Usage: bash benchmarks/tools/platform_frames.sh L:SRC,L:SRC,...
set -u
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
mkdir -p out
for e in ${1//,/ }; do
    L="${e%%:*}"; S="${e#*:}"
    PYTHONPATH="$S" timeout -k 5 900 python benchmarks/tools/old_files_frames.py "out/frames-$L" > "out/frames-$L.log" 2>&1
    PYTHONPATH="$S" timeout -k 5 900 python benchmarks/tools/old_files_frames.py files "out/files-$L" > "out/files-$L.log" 2>&1
done
exit 0
