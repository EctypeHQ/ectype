#!/usr/bin/env bash
# Test, by name only, that the panel benchmark's seven development folders are on this machine
# (no listing), and whether the benchmark's libraries import. Writes out/data-check.txt.
set -u
mkdir -p out
R=/data/public-data/business-panels
: > out/data-check.txt
for p in co-retail-city-industry-monthly ct-prison-daily-population ebrp-library-branch-monthly eurostat-tourism-nights-nuts2-monthly fdic-bank-quarterly ny-nursing-home-weekly-census tx-mixed-beverage-receipts; do
  if test -e "$R/$p"; then echo "present business-panels/$p" >> out/data-check.txt; else echo "missing business-panels/$p" >> out/data-check.txt; fi
done
python -c "import sklearn, lightgbm; print('libraries present')" >> out/data-check.txt 2>&1 || echo "libraries missing" >> out/data-check.txt
exit 0
