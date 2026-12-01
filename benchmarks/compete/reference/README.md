# Outside reference points for the privacy evidence

Ectype's benchmark reports its own attack suite (`ectype.privacy.run_privacy_suite`). This folder
measures the same samples with tools other people already use. It keeps the code, the
commands that build its two tool environments (the tools' own versions pinned) and the
results. The baseline samples it scores (seed 0: CART, SDV Gaussian copula, ARF) were kept on
the machine that made the benchmark and are not in the repository. The findings are in
[RESULTS.md](RESULTS.md).

A clone of the repository can rerun:

- the benchmark's splits (`run.py prep`) and Ectype's samples on them;
- the attack suite's exact-match checks, on fabricated tables and on Ectype's samples;
- Anonymeter and SDNist on Ectype's samples, in environments built with the commands below
  (Anonymeter 1.1.0 and SDNist 2.4 pinned; their dependencies are resolved when installed);
- the tables of RESULTS.md from the result files.

It cannot rerun:

- any measurement of the baseline samples (CART and SDV Gaussian copula on four tables, ARF
  on adult): those samples are not in the repository, only the results measured on them;
- ARF as the benchmark ran it: the synthcity environment that made its rows is not in the
  repository either.

| File | Environment | What it does |
| --- | --- | --- |
| `exact_match_check.py` | engine (`.venv`) | Exact copies of training rows on fabricated tables: chance matches versus injected copies, scored with the attack suite |
| `prepare_samples.py` | engine (`.venv`) | Train, control and reference frames from the benchmark's cached splits; fits Ectype with the defaults and generates as many rows as the training split |
| `anonymeter_eval.py` | `.venv-anonymeter` | Anonymeter's singling-out, linkability and inference risks with confidence intervals |
| `benchmark_exact.py` | engine (`.venv`) | The attack suite's exact-match checks on the samples written by `prepare_samples.py` |
| `sdnist_fit.py` | engine (`.venv`) | Fits Ectype on a NIST Diverse Communities Data Excerpt and writes the CSV SDNist scores; `--split-check` adds the suite's exact-match check on an 80/20 split of the excerpt |
| `sdnist_report.py` | `.venv-sdnist` | Runs SDNist's report (no download, no browser) and keeps the comparable numbers |
| `make_tables.py` | any Python | The Markdown tables of RESULTS.md from the result files |
| `prepare_seeds.py` | engine (`.venv`) | The benchmark's splits for seeds 0, 1, 2 (redrawn from the cached seed-0 files), the control and holdout-reference halves, Ectype for each seed, and the seed-0 baseline samples kept on this machine |
| `anonymeter_seeds.py` | `.venv-anonymeter` | Anonymeter at matched size over three seeds |
| `seeds_tables.py` | any Python | The three-seed tables and the test against the holdout reference |
| `cart_exact_seeds.py` | engine (`.venv`) | The full-frame exact-match check over seeds, and the benchmark's per-seed result records |
| `tests/test_anonymeter_eval.py` | `.venv-anonymeter` | Plumbing tests of `anonymeter_eval.py` on a tiny fabricated table |
| `tests/test_engine_side.py` | engine (`.venv`) | Plumbing tests of the frame preparation, the SDNist CSV conversion and the table comparison |
| `results/*.jsonl` | | Results, one JSON object per line |

Neither tool is a dependency of Ectype. Each lives in its own virtual environment inside the
repository folder (both are ignored by git); nothing is installed into the engine's `.venv` or
the benchmark harness's environment.

Use two threads for every library (`POLARS_MAX_THREADS=2`, `OMP_NUM_THREADS=2`,
`NUMBA_NUM_THREADS=2`) when the machine is shared.

## Exact matches (attack suite)

```bash
.venv/Scripts/python benchmarks/compete/reference/exact_match_check.py --null-reps 25 \
    --out benchmarks/compete/reference/results/exact_match.jsonl \
    --summary benchmarks/compete/reference/results/exact_match_summary.jsonl
```

How often a sample that copies nothing is flagged or suggestive:

```bash
.venv/Scripts/python benchmarks/compete/reference/exact_match_check.py --null-sweep 1000 \
    --out benchmarks/compete/reference/results/exact_match_null_sweep.jsonl
.venv/Scripts/python benchmarks/compete/reference/exact_match_check.py --null-sim 2000 \
    --out benchmarks/compete/reference/results/exact_match_null_sim.jsonl
```

`results/exact_match_p01.jsonl` and `results/exact_match_summary_p01.jsonl` are the earlier run
at the first level of the check (one-sided p < 0.01), without `--null-reps`, kept for
comparison.

## Anonymeter

Anonymeter 1.1.0 (Clear BSD License, Anonos IP LLC; the README notes a pending patent,
US-20230401336-A1). It needs `numpy<1.27`, so it cannot share the engine's environment.

```bash
uv venv .venv-anonymeter --python 3.12
uv pip install --python .venv-anonymeter/Scripts/python.exe anonymeter==1.1.0 pytest
.venv-anonymeter/Scripts/python -m pytest benchmarks/compete/reference/tests -p no:cacheprovider -o addopts="" -q
```

The frames come from the benchmark's cached splits (`<work>/splits/<dataset>/s0/train.parquet`
and `holdout.parquet`, written by `run.py`). Give their folder as an argument or in
`ECTYPE_SPLITS_DIR`; the published benchmark's synthetic samples, if present, are found with
`--synth-dir` or `ECTYPE_SYNTH_DIR` (`<work>/synth/local`). Only the sequential-tree (CART)
samples are copied; no other method is trained here.

```bash
.venv/Scripts/python benchmarks/compete/reference/prepare_samples.py \
    --splits-dir <benchmark work>/splits --synth-dir <benchmark work>/synth/local \
    --work benchmarks/compete/reference/work
.venv-anonymeter/Scripts/python -I benchmarks/compete/reference/anonymeter_eval.py \
    --work benchmarks/compete/reference/work \
    --out benchmarks/compete/reference/results/anonymeter.jsonl
```

`anonymeter_eval.py` appends to its output and skips the dataset and method pairs it already
holds, so an interrupted run can be resumed with the same command. The full run (9 tables, up to
six samples each) took about 70 minutes on two threads. Then:

```bash
.venv/Scripts/python benchmarks/compete/reference/benchmark_exact.py \
    --work benchmarks/compete/reference/work \
    --out benchmarks/compete/reference/results/benchmark_exact.jsonl
python benchmarks/compete/reference/make_tables.py --results benchmarks/compete/reference/results
```

### Three seeds

```bash
.venv/Scripts/python benchmarks/compete/reference/prepare_seeds.py \
    --splits-dir <benchmark work>/splits --synth-dir <benchmark work>/synth/local \
    --published-dir benchmarks/compete/results/remote \
    --work benchmarks/compete/reference/work/seeds
.venv-anonymeter/Scripts/python -I benchmarks/compete/reference/anonymeter_seeds.py \
    --work benchmarks/compete/reference/work/seeds \
    --out benchmarks/compete/reference/results/anonymeter_seeds.jsonl --datasets adult
.venv/Scripts/python benchmarks/compete/reference/cart_exact_seeds.py \
    --work benchmarks/compete/reference/work/seeds \
    --published-dir benchmarks/compete/results/remote \
    --out benchmarks/compete/reference/results/exact_seeds.jsonl \
    --published-out benchmarks/compete/reference/results/exact_published_records.jsonl
python benchmarks/compete/reference/seeds_tables.py \
    --results benchmarks/compete/reference/results/anonymeter_seeds.jsonl \
    --calls benchmarks/compete/reference/results/anonymeter_seeds_tests.jsonl
```

`anonymeter_seeds.py` skips the runs its output already holds; run it one dataset at a time
and commit the output after each.

## NIST SDNist

SDNist 2.4 (NIST software notice: not subject to copyright in the United States, use and
redistribution with the notice kept and NIST acknowledged). PyPI's 2.4 pins `numpy==1.24.2` and
`pandas==2.0.0`, which have no wheels for Python 3.12, so its environment uses Python 3.11.

```bash
uv venv .venv-sdnist --python 3.11
uv pip install --python .venv-sdnist/Scripts/python.exe sdnist==2.4
```

The data are the NIST Diverse Communities Data Excerpts (derived from the 2019 American Community
Survey; NIST data licence: copy, modify and redistribute with NIST acknowledged; cite
DOI 10.18434/mds2-2895). Download them by hand (616 KB) into the ignored `downloads/` folder and
unpack only the data folder:

```bash
mkdir -p benchmarks/compete/reference/downloads/sdnist-data-v2.3.0
cd benchmarks/compete/reference/downloads/sdnist-data-v2.3.0
curl -sSL -o diverse_communities_data_excerpts.zip \
  https://github.com/usnistgov/SDNist/releases/download/v2.3.0/diverse_communities_data_excerpts.zip
sha256sum diverse_communities_data_excerpts.zip   # 2c244e4f7e61b1e15dffc3e6f6bea5ec755f34106253cf5c42bf422f6964d3c9
unzip -q diverse_communities_data_excerpts.zip
rm -rf __MACOSX; find . -name .DS_Store -delete      # macOS metadata in the archive
```

Then fit and generate (engine environment), and score with SDNist's own report function in its
environment. `sdnist_report.py` calls it with downloads switched off and without opening a
browser (the `python -m sdnist.report` command line opens one). Delete a report folder before
rerunning into it: SDNist 2.4 fails when `report.json` already exists.

```bash
D=benchmarks/compete/reference/downloads/sdnist-data-v2.3.0/diverse_communities_data_excerpts
W=benchmarks/compete/reference/work/sdnist
.venv/Scripts/python benchmarks/compete/reference/sdnist_fit.py --data-root $D --target ma2019 \
    --out $W/ectype_ma2019.csv
.venv/Scripts/python benchmarks/compete/reference/sdnist_fit.py --data-root $D --target national2019 \
    --out $W/ectype_national2019.csv \
    --split-check benchmarks/compete/reference/results/sdnist_national2019_split_check.json
MPLBACKEND=Agg .venv-sdnist/Scripts/python -I benchmarks/compete/reference/sdnist_report.py \
    --deid $W/ectype_ma2019.csv --target MA --data-root $D --report-dir $W/report_ma2019 \
    --out benchmarks/compete/reference/results/sdnist.jsonl
MPLBACKEND=Agg .venv-sdnist/Scripts/python -I benchmarks/compete/reference/sdnist_report.py \
    --deid $W/ectype_national2019.csv --target NATIONAL --data-root $D \
    --report-dir $W/report_national2019 --out benchmarks/compete/reference/results/sdnist.jsonl
```

For the three-seed table, the same two commands run per target (`ma2019`, `national2019`,
`tx2019`; SDNist names `MA`, `NATIONAL`, `TX`) and per seed with `--seed 0|1|2`,
`--out $W/ectype_<target>_s<seed>.csv`, `--report-dir $W/report_<target>_s<seed>` and
`--label ectype-s<seed>`, appending to `results/sdnist_seeds.jsonl`. A run takes 1.5 to 2.5
minutes.

The downloaded files are treated as data only: nothing in them is executed, and the Python
that reads them runs with `-I`.
