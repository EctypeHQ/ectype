#!/usr/bin/env bash
# Run probes of benchmarks/tools/below_minimum_probes.py in parallel, one process each, results
# under out/. Usage: bash benchmarks/tools/below_minimum_measure.sh <probe> [<probe> ...]
set -u
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
mkdir -p out
python -c "import platform, sys, numpy, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'numpy', numpy.__version__, ectype.__file__)" > out/platform.txt 2>&1
for p in "$@"; do
    python benchmarks/tools/below_minimum_probes.py "$p" out > "out/$p.log" 2>&1 &
done
wait
exit 0
