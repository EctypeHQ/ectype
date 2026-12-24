#!/usr/bin/env bash
# Seconds of the fill's fit and generation on the two tuning panels (ebrp-library, ny-nursing),
# seeds 0 to 2, the addendum's call, from an engine copy of the shipped tree's src; timings
# only (fill_gen_time.py). Pools under work/ (never out/). One process per (table, seed).
#
#   bash benchmarks/tools/fill_gen_time.sh <commit> <processes>
set -u
COMMIT="$1"; P="$2"
ENG="$PWD/work/engine-${COMMIT:0:7}"
mkdir -p out work/cache
rm -rf "$ENG" && mkdir -p "$ENG" && cp -r src "$ENG/src" || exit 2
export PYTHONPATH="$ENG/src" POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}" PYTHONIOENCODING=utf-8 COMMIT
python -c "import ectype; print(ectype.__file__)" | grep -q "$ENG/src/" || { echo "engine not from the copy"; exit 2; }
for t in ebrp-library ny-nursing; do
  python benchmarks/panels/bench_run.py prepare --data /data/public-data/business-panels \
    --table "$t" --work work > "out/prepare-$t.log" 2>&1 || echo "prepare $t failed" >> "out/prepare-$t.log"
done
one() {
  t="${1%%:*}"; s="${1##*:}"
  timeout 2h python -u benchmarks/tools/fill_gen_time.py --table "$t" --work work --seeds "$s" \
    --out "out/gen-time-$t-s$s.jsonl" --engine-source "$COMMIT" > "out/gen-time-$t-s$s.log" 2>&1
  echo "rc $?" >> "out/gen-time-$t-s$s.log"
}
export -f one
for t in ebrp-library ny-nursing; do for s in 0 1 2; do echo "$t:$s"; done; done |
  xargs -P "$P" -I{} bash -c 'one "$1"' _ {}
exit 0
