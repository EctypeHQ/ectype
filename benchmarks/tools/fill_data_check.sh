#!/usr/bin/env bash
# What the fill's judgment run needs on this machine, tested by name only (nothing is listed,
# nothing is read): the seven development folders and the files `bench_tables.py` reads in
# them (under /data/public-data/business-panels), and every library `bench_run.py` imports,
# with its version. Writes out/fill-data-check.txt.
#
#   bash benchmarks/tools/fill_data_check.sh
set -u
mkdir -p out
O=out/fill-data-check.txt
: > "$O"
bash benchmarks/tools/panel_data_check.sh
cat out/data-check.txt >> "$O"
R=/data/public-data/business-panels
for f in \
  co-retail-city-industry-monthly/co_retail_reports_by_industry_and_city.csv \
  ct-prison-daily-population/ct_doc_facility_daily_population.csv \
  ebrp-library-branch-monthly/ebrp_library_circulation.csv \
  ebrp-library-branch-monthly/ebrp_library_gate_counts.csv \
  eurostat-tourism-nights-nuts2-monthly/tour_occ_nin2m.tsv \
  fdic-bank-quarterly/fdic_bank_financials_quarterly.csv \
  ny-nursing-home-weekly-census/ny_nursing_home_weekly_bed_census.csv \
  tx-mixed-beverage-receipts/tx_mixed_beverage_receipts_2021on.csv; do
  if test -f "$R/$f"; then echo "file present $f" >> "$O"; else echo "file missing $f" >> "$O"; fi
done
python - >> "$O" 2>&1 <<'EOF'
import importlib, platform, sys
sys.path[:0] = ["benchmarks/panels", "benchmarks/compete"]
print("python", sys.version.split()[0], platform.platform())
for name in ("numpy", "scipy", "polars", "pyarrow", "pandas", "psutil", "lightgbm", "sklearn"):
    try:
        m = importlib.import_module(name)
        print("import ok", name, getattr(m, "__version__", "?"))
    except Exception as exc:  # noqa: BLE001
        print("import FAILED", name, type(exc).__name__, exc)
for name in ("bench_tables", "bench_measures", "bench_measures_v2", "harness.common",
             "harness.metrics", "ectype"):
    try:
        m = importlib.import_module(name)
        print("import ok", name, getattr(m, "__file__", ""))
    except Exception as exc:  # noqa: BLE001
        print("import FAILED", name, type(exc).__name__, exc)
EOF
python benchmarks/panels/bench_run.py run --help > /dev/null 2>> "$O" && echo "bench_run.py starts" >> "$O" || echo "bench_run.py does NOT start" >> "$O"
nproc >> "$O" 2>&1
exit 0
