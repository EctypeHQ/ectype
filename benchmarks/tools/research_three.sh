#!/usr/bin/env bash
# The three `research` instruments of the 0.3.2 development line against released-0.3.0, in one job on the
# rented machine: the 22-line probe (out/research.txt), detectors A's tool (out/research_a.txt)
# and, when the commit carries it (a throwaway variant with detectors B's tool and table
# modules), detectors B's tool (out/research_b.txt). Each runs under a hard time limit.
# Usage: bash benchmarks/tools/research_three.sh [limit s]
set -u
L="${1:-3000}"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
mkdir -p out
python -c "import platform, sys, numpy, ectype; print(platform.platform(), 'python', sys.version.split()[0], 'numpy', numpy.__version__, ectype.__file__)" > out/platform.txt 2>&1
timeout -k 5 "$L" python benchmarks/tools/below_minimum_probes.py research out > out/probe.log 2>&1 &
timeout -k 5 "$L" python benchmarks/tools/detect_research.py out/research_a.txt > out/research_a.log 2>&1 &
if [ -f benchmarks/tools/detectors_b_research.py ]; then
    timeout -k 5 "$L" python benchmarks/tools/detectors_b_research.py out/research_b.txt > out/research_b.log 2>&1 &
fi
wait
exit 0
