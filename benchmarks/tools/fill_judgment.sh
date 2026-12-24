#!/usr/bin/env bash
# The fill's judgment run (PROTOCOL-v2-ADDENDUM-FILL.md sections 3 to 5; ADR-0030 10.3), as one
# command for the rented machine, from the unpacked tree of one commit:
#
#   bash benchmarks/tools/fill_judgment.sh <public|fabricated> <commit> <processes>
#
# 1. The engine: a copy of the tree's src (the tool ships `git archive <commit>`, so this is
#    the commit's source) under work/engine-<short>/src, imported first through PYTHONPATH;
#    stops unless `ectype` comes from there. Its source hash goes to out/engine.txt.
# 2. The pools under work/cache (never under out/, so no data comes back): `public` prepares
#    each table from /data/public-data/business-panels with `bench_run.py prepare`;
#    `fabricated` writes fabricated pools of the same columns (fill_fab_pools.py) instead:
#    a rehearsal that reads no table.
# 3. The tuning run on this code: ebrp-library and ny-nursing, seeds 0 to 2, methods table,
#    panel, suggestion, fill, fill_nolag (section 3).
# 4. The variant, read from it (fill_variant.py: section 3's rule with the protocol's own
#    section-7 code). Not a whole tuning run: stop, no judgment table is run.
# 5. The judgment run: co-retail, ct-prison, eurostat-nights, fdic-banks, tx-beverage, seeds 0
#    to 2, the variant and table, panel, suggestion (section 4).
#
# One process per (table, seed), at most <processes> at once (8 at most: panels in memory),
# each under `timeout`. A task's lines go to out/<label>-<table>-s<seed>.jsonl only when it
# exits 0 with one line per method and the reference; otherwise its lines stay in
# out/<label>-<table>-s<seed>.failed. Every line records engine_src_hash, engine_path and
# engine_source (= <commit>) and the hashes of the HASHED files (bench_run.py).
# Resumable: a task whose .jsonl exists is skipped; across jobs, SKIP="<table>:<seed> ..."
# skips tasks whose lines were fetched from an earlier job, and VARIANT=<fill|fill_nolag> with
# PHASE=judgment starts at step 5 with the variant read before (both stated in the record).
# On another machine: DATA=<business-panels folder> (default /data/public-data/business-panels)
# and PY=<python with the engine's and the classifiers' libraries> (default python). On Windows
# run it with Git Bash's own bash.exe (a bare `bash` can be the WSL launcher).
# Labels: fill-tuning-<short> and fill-judgment-<short> (with -fab for fabricated pools).
set -u
SRC="$1"; COMMIT="$2"; P="$3"
PHASE="${PHASE:-all}"; SKIP="${SKIP:-}"; TASK_TIMEOUT="${TASK_TIMEOUT:-4h}"
SHORT="${COMMIT:0:7}"
DATA="${DATA:-/data/public-data/business-panels}"; PY="${PY:-python}"
case "$SRC" in public|fabricated) ;; *) echo "source must be public or fabricated"; exit 2 ;; esac
[ "$P" -ge 1 ] && [ "$P" -le 8 ] || { echo "processes: 1 to 8"; exit 2; }
SUF=""; [ "$SRC" = fabricated ] && SUF="-fab"
TUNING="ebrp-library ny-nursing"
JUDGMENT="co-retail ct-prison eurostat-nights fdic-banks tx-beverage"
mkdir -p out work/cache
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}" PYTHONIOENCODING=utf-8
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

ENG="$PWD/work/engine-$SHORT"
rm -rf "$ENG" && mkdir -p "$ENG" && cp -r src "$ENG/src" || exit 2
export PYTHONPATH="$ENG/src"
"$PY" - > out/engine.txt <<EOF || { echo "engine check failed"; cat out/engine.txt; exit 2; }
import os
import sys
from pathlib import Path
sys.path.insert(1, "benchmarks/compete")
import ectype
from harness.common import ectype_src_hash
f = ectype.__file__
print("ectype", ectype.__version__, f)
print("engine_src_hash", ectype_src_hash())
print("engine_source", "$COMMIT")
if not Path(f).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
    raise SystemExit("ectype is not imported from the engine copy")
EOF
cat out/engine.txt
echo "$(stamp) source $SRC commit $COMMIT processes $P phase $PHASE skip [$SKIP] variant [${VARIANT:-}]" >> out/run.txt

prep() {
  t="$1"
  [ -f "work/cache/$t-pool.parquet" ] && return 0
  if [ "$SRC" = public ]; then
    "$PY" benchmarks/panels/bench_run.py prepare --data "$DATA" \
      --table "$t" --work work > "out/prepare-$t.log" 2>&1
  else
    "$PY" benchmarks/tools/fill_fab_pools.py --table "$t" \
      --out "work/cache/$t-pool.parquet" > "out/prepare-$t.log" 2>&1
  fi
  echo "exit $?" >> "out/prepare-$t.log"
}

task() {  # <label> <methods> <table:seed>
  label="$1"; methods="$2"; t="${3%%:*}"; s="${3##*:}"
  base="out/$label-$t-s$s"
  [ -f "$base.jsonl" ] && return 0
  case " $SKIP " in *" $t:$s "*) echo "$t:$s skipped (SKIP)" >> out/run.txt; return 0 ;; esac
  [ -f "work/cache/$t-pool.parquet" ] || { echo "$(stamp) $t:$s no pool" >> out/run.txt; return 0; }
  rm -f "$base.part"
  t0=$(date -u +%s)
  timeout "$TASK_TIMEOUT" "$PY" benchmarks/panels/bench_run.py run --table "$t" --work work \
    --out "$base.part" --seeds "$s" --methods "$methods" --label "$label" \
    --engine-source "$COMMIT" > "$base.log" 2>&1
  rc=$?
  t1=$(date -u +%s)
  want=$(( $(echo "$methods" | tr ',' '\n' | wc -l) + 1 ))
  got=$(grep -c . "$base.part" 2>/dev/null || true)
  echo "$t $s rc $rc lines ${got:-0}/$want seconds $((t1 - t0))" >> "out/$label-times.txt"
  if [ "$rc" -eq 0 ] && [ "${got:-0}" -eq "$want" ]; then mv "$base.part" "$base.jsonl"
  else mv "$base.part" "$base.failed" 2>/dev/null; fi
}
export -f prep task stamp
export SRC SKIP TASK_TIMEOUT COMMIT DATA PY

if [ "$SRC" = public ]; then  # the files' SHA-256 for the record (PROTOCOL-v2 section 1 names the first 12)
  ( cd "$DATA" && sha256sum \
    co-retail-city-industry-monthly/co_retail_reports_by_industry_and_city.csv \
    ct-prison-daily-population/ct_doc_facility_daily_population.csv \
    ebrp-library-branch-monthly/ebrp_library_circulation.csv \
    ebrp-library-branch-monthly/ebrp_library_gate_counts.csv \
    eurostat-tourism-nights-nuts2-monthly/tour_occ_nin2m.tsv \
    fdic-bank-quarterly/fdic_bank_financials_quarterly.csv \
    ny-nursing-home-weekly-census/ny_nursing_home_weekly_bed_census.csv \
    tx-mixed-beverage-receipts/tx_mixed_beverage_receipts_2021on.csv ) > out/data-sha256.txt 2>&1
fi
if [ "$PHASE" = judgment ]; then TABLES="$JUDGMENT"; else TABLES="$TUNING $JUDGMENT"; fi
echo "$(stamp) prepare $TABLES" >> out/run.txt
printf "%s\n" $TABLES | xargs -P "$P" -I{} bash -c 'prep "$1"' _ {}

if [ "$PHASE" != judgment ]; then
  L="fill-tuning-$SHORT$SUF"
  echo "$(stamp) tuning start" >> out/run.txt
  for t in $TUNING; do for s in 0 1 2; do echo "$t:$s"; done; done |
    xargs -P "$P" -I{} bash -c 'task "$1" table,panel,suggestion,fill,fill_nolag "$2"' _ "$L" {}
  echo "$(stamp) tuning end" >> out/run.txt
  "$PY" benchmarks/tools/fill_variant.py out/"$L"-*.jsonl > out/variant.txt 2>&1
  rc=$?
  cat out/variant.txt
  [ "$rc" -eq 0 ] || { echo "$(stamp) no variant (exit $rc): no judgment table is run" >> out/run.txt; exit 0; }
  VARIANT=$(tail -n 1 out/variant.txt)
  [ "$PHASE" = tuning ] && exit 0
fi
case "${VARIANT:-}" in fill|fill_nolag) ;; *) echo "no variant"; exit 2 ;; esac
L="fill-judgment-$SHORT$SUF"
echo "$(stamp) judgment start, variant $VARIANT" >> out/run.txt
for t in $JUDGMENT; do for s in 0 1 2; do echo "$t:$s"; done; done |
  xargs -P "$P" -I{} bash -c 'task "$1" "table,panel,suggestion,$2" "$3"' _ "$L" "$VARIANT" {}
echo "$(stamp) judgment end" >> out/run.txt
exit 0
