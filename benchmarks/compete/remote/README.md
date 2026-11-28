# Remote runs

The published head-to-head report is built from passes on a rented Linux box. Each pass writes
its rows into its own origin under `benchmarks/compete/results/`:

| origin | pass | what ran |
|---|---|---|
| `remote` | first pass | every method, 9 datasets × 5 seeds, GPU box |
| `remote2` | second pass | Ectype's methods on engine `307c6ea` (before the default changed) |
| `remote3` | third pass | Ectype's six methods on engine `c778150`, CPU only |
| `remote4` | final pass of 0.1.0 | the same six methods on the 0.1.0 release engine (count-column and verdict fixes), same box |
| `remote5` | **pass of 0.2.0** | the same six methods on the 0.2.0 engine `7252fc9`, on a different CPU (see `RUNLOG.md`) |

The commands below name `remote3`; for the final pass read `remote4` (`run.sh --final --origin remote4`,
`status.sh remote4`, `collect.ps1 -Origin remote4`). `remote3` is the base of the release gate:
`run.py compare --base remote3 --new remote4`.

The release gate of 0.2.0 is `run.py compare --base remote4 --new remote5 --base-method ectype
--new-method ectype`, and the published report is `run.py report --origins remote remote2 remote5`.

`run.py report --origins remote remote2 remote4` takes the other methods' rows from `remote`
and **all** of Ectype's rows from the last origin listed that has any. Ectype rows of two
passes are never merged into one table, and the report states which pass and which engine
build each group of rows comes from. Each model is ranked once: an Ectype method whose every
run fitted the model the default fitted and scored the same (`ectype-best` on tables the work
budget does not limit, `ectype-auto` where it keeps the default) keeps its rows in the tables
and is not ranked a second time; the report names the methods this applies to. What happened
during the first two passes, including every deviation from the protocol, is in
[`RUNLOG.md`](RUNLOG.md).

Part A below is the final pass. Part B is the first pass, kept for reference and for
repeating it.

## A. Final pass: Ectype's methods on the release engine

Six methods, each fitted exactly as named, on all nine datasets with seeds 0–4: 270 jobs.

| method | call | fits |
|---|---|---|
| `ectype` | `Profiler(seed=s)`, nothing else passed | the default: chain copula within the work budget |
| `ectype-fast` | `Profiler(seed=s, effort="fast")` | Gaussian copula |
| `ectype-best` | `Profiler(seed=s, effort="best")` | chain copula in full, no work budget |
| `ectype-auto` | `Profiler(seed=s, joint="auto")` | whichever of five models scores best |
| `ectype-independent` | `Profiler(seed=s, joint="independent")` | independent marginals (baseline) |
| `ectype-forest` | `Profiler(seed=s, joint="forest_copula")` | forest copula |

On the command line a method name means that one method: `--methods ectype` is the default
alone. The six methods above are the group `ectype-final`; `ectype-all` adds `ectype-chain`
(`joint="chain_copula"`, the default model named explicitly), which stays runnable but is not
part of the final pass and is not shown next to the default row.

Every row records what was actually fitted (`joint_kind`, `effort`, `joint_limited` = whether
the work budget limited the fit, and the limits themselves in `joint_limits`), the engine
(`ectype_commit`, `ectype_tree` = git tree id of `src/ectype`, `ectype_src_hash`) and the
versions of the scoring libraries (`eval_versions`). A fit that contradicts the arguments
passed (a named joint that was not the one fitted, an `effort` other than the one asked for,
`effort="best"` that ran with a work budget) is recorded as a failed row, not as a result. The
default row passes nothing, so it records whatever the engine fitted; the report calls it the
default only when that is the chain copula at effort `balanced`.

**Box.** CPU only: 32 threads, 16 GB RAM or more, 40 GB of disk, Ubuntu, SSH as root. No GPU
is used. The run takes 30 of the 32 threads: three lanes of 10 threads each. In the second
pass no Ectype job used more than 1.8 GB of memory.

**Duration.** Not measured yet. The estimate is 1 h 15 min for the run on a Ryzen 9 5950X,
taken from the second pass on that CPU with the same three lanes (225 jobs in 57 min; the
final pass adds `ectype-best` and a `joint="auto"` that also fits the chain copula). Setup
adds 10–15 min, mostly downloads. Plan for two hours of rental and set the timer to five.

### A1. Pack (Windows)

Commit first: the tarball is cut from a commit, not from the working tree.

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks\compete\remote\pack.ps1
```

To see what would be packed without writing anything, add `-ListOnly`: it makes the same
checks and prints the paths, one per line, on standard output.

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks\compete\remote\pack.ps1 -ListOnly > would-pack.txt
```

The real run prints the commit, the git tree id of `src/ectype`, the tarball path
(`benchmarks\compete\remote\dist\ectype-compete-<stamp>-<commit>.tgz`) and its sha256. Check
that the tree id is the release engine's:

```powershell
git rev-parse <release commit>:src/ectype
```

The two ids are equal whenever the packed commit has the same engine source as the release
commit, even if benchmark files changed in between.

What the tarball holds: the tracked files of that commit under `src/`, `benchmarks/`,
`pyproject.toml`, `uv.lock`, `LICENSE`, `NOTICE` and `README.md`, without the result folders,
plus `benchmarks/compete/ENGINE_COMMIT` (the commit and tree id, which the harness copies into
every row). Untracked and ignored files cannot get in. The script refuses to pack when the
working tree differs from the commit, when the selection contains a symbolic link, a path
under `internal/`, a folder named `private*`, `akv.toml` or another secret-like file name, or
when a credential pattern is found. It then lists the finished tarball and fails unless its
entries are exactly the expected set.

### A2. Copy and unpack

```bash
scp -P <port> benchmarks\compete\remote\dist\ectype-compete-<stamp>-<commit>.tgz root@<host>:/workspace/
ssh -p <port> root@<host>
mkdir -p /workspace/ectype && tar xzf /workspace/ectype-compete-<stamp>-<commit>.tgz -C /workspace/ectype
```

### A3. Set up, and start the shutdown timer

```bash
bash /workspace/ectype/benchmarks/compete/remote/shutdown-timer.sh remote3 --grace-min 30 --max-hours 5 --stop-cmd "<the provider's command to stop this instance>"
bash /workspace/ectype/benchmarks/compete/remote/setup.sh --ectype-only
```

The timer stops the box 30 minutes after the pass finishes, or 5 hours after the timer
started, whichever comes first. Start it before anything else so a stalled setup cannot bill
indefinitely. Without `--stop-cmd` it runs `shutdown -h now || poweroff`, which does nothing in
a container without an init system: `shutdown-timer.sh remote3 --test-stop-cmd --stop-cmd "…"`
says whether the command is found. `--show` reports the timer, `--cancel` stops it. A stopped
instance can still bill for storage; destroy it after collecting.

`setup.sh --ectype-only` installs uv and CPython 3.12, builds the main venv from `uv.lock`
(the same locked libraries that scored the first pass; it fails instead of re-resolving if the
lock cannot be honoured), prints the engine commit, tree id and source hash and the scoring
library versions, checks that the engine has the four joints and `effort`, then fetches the
nine datasets (sha256-pinned) and writes the splits for seeds 0–4. It skips the synthcity venv
and the GPU checks.

### A4. Smoke check (about 3 minutes)

```bash
bash /workspace/ectype/benchmarks/compete/remote/run.sh --final --smoke
```

The six methods on a 3,000-row adult sample, seed 0, into origin `smoke3`. It prints one line
per row with what was fitted (for example `chain_copula/balanced`) and ends with
`SMOKE CHECK: PASS` or `FAIL`. Smoke rows are never reported.

### A5. Run (detached, resumable) and watch

```bash
bash /workspace/ectype/benchmarks/compete/remote/run.sh --final          # returns immediately
bash /workspace/ectype/benchmarks/compete/remote/status.sh remote3       # at any time
```

Lanes `p3-1`, `p3-2`, `p3-3` each take a cost-balanced third of the datasets (covertype alone;
shoppers, online_news, california_housing; the other five), 10 threads each, GPU hidden.

`status.sh remote3` prints the lanes (current job, last log lines) and then the job statuses
**read from the result rows**: a dataset × method grid of ok seeds out of 5, every failed row
with its error, the engine build and scoring libraries the rows record, what each method
fitted and how many fits the work budget limited, and `COMPLETE: yes` only when all 270 rows
are there, ok, free of metric errors and from one engine build. `ALL_DONE: yes` only means
every lane has exited.

**Resume** after a reboot or a kill with the same command; finished rows are skipped. To redo
failed rows, wait until the lane has stopped, then run it by hand with `--retry-errors`:

```bash
cd /workspace/ectype/benchmarks/compete
.venv/bin/python run.py run --origin remote3 --lane p3-2 --methods ectype-final --datasets part:2/3 \
  --seeds 0 1 2 3 4 --threads 10 --no-gpu --priority normal --timeout-min 0 --retry-errors
```

### A6. Collect, gate, report (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks\compete\remote\collect.ps1 -HostName <host> -Port <port> -Origin remote3
```

It copies `results/remote3/**/*.parquet`, `results/ALL_DONE.remote3` and `logs/remote3/` into
the local checkout, nothing else, and prints the same row-based statuses. It can run mid-way
and repeatedly. In a checkout without its own `benchmarks\compete\.venv` (a git worktree),
pass `-PythonExe <path to a compete venv's python.exe>` for those statuses. Then, with the
compete venv's python, from `benchmarks\compete`:

```powershell
python run.py progress --origin remote3 --methods ectype-final --seeds 0 1 2 3 4
python run.py compare --base remote2 --new remote3 --base-method ectype-chain --new-method ectype
python run.py compare --base remote2 --new remote3 --base-method ectype --new-method ectype
python run.py report --origins remote remote2 remote3
```

`compare` is the benchmark gate of the release process. For Ectype's rows it prints, per
dataset and overall, classifier (detection) AUC, quality score, utility, membership-inference
AUC, fit time and fingerprint size for the base and the new rows, and whether each difference
exceeds seed noise. It exits 1 when fidelity is worse beyond seed noise or the worst-case
membership AUC rises, 2 when rows are missing or failed, 0 otherwise. The first comparison
above is the like-for-like one, and the one that gates the release: the same model (chain
copula) on the earlier engine, where it ran without the work budget. The second compares the
new default with the old default (Gaussian copula). It describes the change of default and is
expected to exit 1: on the second-pass rows the chain copula against the Gaussian copula
already reads that way (`compare --base remote2 --new remote2 --base-method ectype
--new-method ectype-chain`: every fidelity metric better overall, quality score on
beijing_pm25 0.9909 to 0.9866, worst-case membership AUC 0.5029 to 0.5079). How "beyond seed
noise" is judged is printed with the output and documented in `harness/gate.py`.

`report` rewrites `docs/results/compete.md` and `docs/results/compete-ranks.svg`. Record the
pass (start, finish, box, engine commit, anything that deviated) in `RUNLOG.md`.

## B. First pass: every method (GPU box)

Runs every method (CPU-light and deep) on all nine datasets with seeds 0–4, at library
defaults, with no time cap.

Tested target: 1× RTX 3090 (24 GB), 32 vCPU, 63 GB RAM, stock `pytorch/pytorch` CUDA image
(Ubuntu), SSH as root. Any Ampere, Ada or Hopper GPU works. **Avoid Blackwell (RTX 50xx, B200):**
synthcity pins torch 2.2.2, which has no kernels for it. Give the instance at least 60 GB of
disk: the two venvs hold about 12 GB of CUDA wheels.

### B1. Pack, copy, set up

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks\compete\remote\pack.ps1 -IncludeSynthcityEnv
```

`-IncludeSynthcityEnv` adds `benchmarks/compete/envs/synthcity/pyproject.toml` and `uv.lock`
from the working tree; they are not tracked, and only this pass needs them. Copy and unpack as
in A2, then:

```bash
bash /workspace/ectype/benchmarks/compete/remote/setup.sh
```

Without `--ectype-only`, `setup.sh` also builds the synthcity venv (torch 2.2.2 + CUDA 12.1),
prints whether each venv sees the GPU, and checks every competitor's import. About 10–15 min.

### B2. Smoke test first (about 5–10 min)

```bash
bash /workspace/ectype/benchmarks/compete/remote/run.sh --smoke
```

The smoke test runs every method on a 3,000-row adult subsample, seed 0, with tiny budgets:
2 epochs, 20 diffusion iterations and 1 MOSTLY AI epoch. It runs in parallel lanes like the full
run. It ends with one line per row and `SMOKE CHECK: PASS` or `FAIL`; `FAIL` lists
the failing rows and their errors. Smoke results go to `results/smoke/` and are never reported.

Optionally, run a broader smoke: `run.sh --smoke --smoke-datasets all` checks every method on
all nine datasets at 3,000 rows. It catches dataset-specific failures before the long run, such
as Beijing's missing target, News' 59 columns or covertype's indicator columns. Expect roughly
20–40 minutes, dominated by the CPU lane. Clear the earlier smoke rows first with
`rm -rf benchmarks/compete/results/smoke`, or they are skipped as already done.

### B3. Full run (detached, resumable)

```bash
bash /workspace/ectype/benchmarks/compete/remote/run.sh --arf-lanes 3   # returns immediately
bash /workspace/ectype/benchmarks/compete/remote/status.sh              # progress at any time
```

The full run uses three lanes, plus any ARF lanes (see below). Each lane has its own process,
lock and log:

| lane | methods | datasets | threads | GPU |
|---|---|---|---|---|
| `cpu` | every Ectype method of the harness (group `ectype-all`), sdv-gaussiancopula, cart, real-train reference; plus arf after each seed's other jobs, unless `--arf-lanes` moves it out | all 9 | 12 | hidden |
| `arf-1`…`arf-N` | arf (only with `--arf-lanes N`) | a cost-balanced 1/N of the datasets each | 2 | hidden |
| `gpu-a` | sdv-ctgan, sdv-tvae, mostlyai, synthcity-ddpm | covertype, online_news, shoppers | 6 | shared (`gpu_shared=2`) |
| `gpu-b` | the same four | adult, credit_default, bank_marketing, beijing_pm25, california_housing, magic_gamma | 6 | shared (`gpu_shared=2`) |

**ARF is the long pole.** It is single-threaded pandas work. On full adult it took 15.6 minutes
on one core (local measurement: 844 s fit, 93 s sample), and covertype and online_news are about
five times bigger. Left in the `cpu` lane, ARF runs after each seed's other jobs and adds
roughly 20 hours. **On a 32-vCPU box, use `run.sh --arf-lanes 3`.** That moves ARF into three
extra lanes (`arf-1` to `arf-3`, 2 threads each), each on a cost-balanced third of the datasets.
Threads then total 12 + 2×6 + 3×2 = 30. `--split-arf` is the same as `--arf-lanes 1`. The lane
of every row is recorded either way.

- Every row records its lane, CPU model, logical CPU count, RAM, GPU model, thread cap and
  `gpu_shared`, so the report can label timings by hardware.
- Each run is evaluated inside its lane right after generation.
- There is no time cap; `--timeout-min N` adds one.
- When every lane has finished, `results/ALL_DONE` is written.

Logs are in `/workspace/ectype/benchmarks/compete/logs/<origin>/`:

- `lane-<lane>.log`: one line per row.
- `lane-<lane>.out`: full output.
- `runs/*.gen.log` and `runs/*.eval.log`: per-run worker output.
- `run.out`: the supervisor.

**Resume** after a reboot or a kill by running `run.sh` again with the same options (for example
`run.sh --arf-lanes 3`). Finished rows are skipped, and a
generated-but-unscored run is only re-scored. To redo failed rows, wait until the lane has
stopped (a lane's lock refuses a second copy), then run it by hand with `--retry-errors`, using
the same arguments `run.sh` gives that lane. For example:

```bash
cd /workspace/ectype/benchmarks/compete
.venv/bin/python run.py run --origin remote --lane gpu-b --methods deep --datasets gpu-b \
  --seeds 0 1 2 3 4 --threads 6 --allow-gpu --gpu-shared 2 --priority normal --timeout-min 0 --retry-errors
```

### B4. Collect and report (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks\compete\remote\collect.ps1 -HostName <host> -Port <port>
```

`collect.ps1` copies `results/remote/**/*.parquet`, `results/ALL_DONE` and `logs/remote/` into the
local checkout. It can run mid-way, and repeatedly. `-IncludeSmoke` also pulls the smoke rows;
`-IncludeSynthetic` also pulls the generated samples. Then build the report as in A6.
