#!/usr/bin/env bash
# Prepare a rented Linux box (Ubuntu) for the benchmark.
#
#   bash benchmarks/compete/remote/setup.sh --ectype-only   # final pass: CPU box, Ectype only
#   bash benchmarks/compete/remote/setup.sh                 # first pass: GPU box, every method
#
# Installs uv, a uv-managed CPython 3.12 and the main compete venv from its lockfile (ectype
# editable from this checkout + sdmetrics, LightGBM, scikit-learn, SDV, MOSTLY AI, arfpy, torch
# 2.13 CUDA 12.6 wheels), then fetches the nine datasets through benchmarks/fetch.py
# (sha256-verified) and writes the seeded splits for seeds 0-4. Safe to re-run.
#
# --ectype-only installs the SAME locked main venv, so the libraries that score the rows are
# the versions that scored the first pass; it skips the synthcity venv and the GPU checks,
# which Ectype's methods do not use. Without it, the synthcity venv (torch 2.2.2 CUDA 12.1
# wheels) is built too and both venvs are checked against the GPU.
#
# Both modes refuse to continue when the lockfile cannot be honoured: a re-resolved venv could
# score with other library versions. --allow-relock re-resolves instead (first pass only).
set -euo pipefail

ECTYPE_ONLY=0
ALLOW_RELOCK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --ectype-only) ECTYPE_ONLY=1 ;;
    --allow-relock) ALLOW_RELOCK=1 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPETE="$(dirname "$HERE")"
REPO="$(cd "$COMPETE/../.." && pwd)"
log() { printf '[setup %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

log "repo: $REPO"
[ -f "$REPO/pyproject.toml" ] && [ -d "$REPO/src/ectype" ] || { log "not an ectype checkout"; exit 1; }

log "hardware"
nproc || true
free -g | head -2 || true
if [ "$ECTYPE_ONLY" = 1 ]; then
  log "Ectype-only setup: no GPU needed, synthcity venv skipped"
elif command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  log "WARNING: nvidia-smi not found; deep methods will fall back to CPU"
fi
df -h "$REPO" | tail -1 || true
if [ -f "$COMPETE/ENGINE_COMMIT" ]; then
  log "engine stamp written by pack.ps1: $(tr -d '\n' < "$COMPETE/ENGINE_COMMIT")"
else
  log "no ENGINE_COMMIT stamp: rows will record the engine source hash only, unless this is a git checkout"
fi

# 1. uv ------------------------------------------------------------------------------------
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv"
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  else
    python3 -m pip install --quiet --upgrade uv
  fi
fi
uv --version

# 2. Python 3.12 (uv-managed) ---------------------------------------------------------------
uv python install 3.12

# 3. main compete venv ---------------------------------------------------------------------
log "syncing the main compete venv from uv.lock (this downloads CUDA torch, several GB)"
cd "$COMPETE"
sync_locked() {
  if uv sync --frozen --python 3.12; then return 0; fi
  if [ "$ALLOW_RELOCK" = 1 ] && [ "$ECTYPE_ONLY" = 0 ]; then
    log "frozen sync failed; re-resolving (--allow-relock): library versions may differ"
    uv sync --python 3.12
    return
  fi
  log "frozen sync failed. Not re-resolving: the scoring libraries must be the locked versions."
  return 1
}
sync_locked

if [ "$ECTYPE_ONLY" = 1 ]; then
  "$COMPETE/.venv/bin/python" -W ignore - <<'PY'
import importlib.metadata as md
import inspect
import sys

sys.path.insert(0, ".")
import ectype
from ectype.models.base import JOINTS
from ectype.plugins import load_builtin_plugins
from harness.common import ectype_commit, ectype_src_hash, ectype_tree

load_builtin_plugins()
print(f"  ectype {ectype.__version__} from {ectype.__file__}")
print(f"  engine commit {ectype_commit() or 'not recorded'}, src/ectype tree "
      f"{ectype_tree() or 'not recorded'}, source hash {ectype_src_hash()}")
for d in ("sdmetrics", "lightgbm", "scikit-learn", "numpy", "pandas", "polars"):
    print(f"  {d} {md.version(d)}")
need = {"chain_copula", "forest_copula", "gaussian_copula", "independent"}
missing = sorted(need - set(JOINTS))
effort = "effort" in inspect.signature(ectype.Profiler.__init__).parameters
print(f"  joints registered: {sorted(need & set(JOINTS))}; Profiler(effort=...): {effort}")
if missing or not effort:
    sys.exit(f"this engine cannot run the final pass: missing joints {missing}, effort {effort}")
PY
  log "fetching datasets (sha256-verified) and writing splits for seeds 0-4"
  "$COMPETE/.venv/bin/python" "$COMPETE/run.py" prep --seeds 0 1 2 3 4 --threads 0 --priority normal
  log "setup complete. Next: bash $HERE/run.sh --final --smoke"
  exit 0
fi

# 4. synthcity venv ------------------------------------------------------------------------
log "syncing the synthcity venv"
[ -f "$COMPETE/envs/synthcity/pyproject.toml" ] || {
  log "envs/synthcity is not in this tarball: pack with pack.ps1 -IncludeSynthcityEnv, or use --ectype-only"
  exit 1
}
cd "$COMPETE/envs/synthcity"
sync_locked

# 5. GPU visibility from both venvs ---------------------------------------------------------
cd "$COMPETE"
for py in "$COMPETE/.venv/bin/python" "$COMPETE/envs/synthcity/.venv/bin/python"; do
  "$py" - <<'PY'
import sys, torch
ok = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if ok else "-"
cap = ".".join(map(str, torch.cuda.get_device_capability(0))) if ok else "-"
print(f"{sys.prefix}: torch {torch.__version__}, CUDA available {ok}, {name}, sm {cap}")
if ok:
    x = torch.randn(256, 256, device="cuda")
    print("  GPU matmul ok:", bool(torch.isfinite((x @ x).sum()).item()))
PY
done

# 6. imports of every competitor ----------------------------------------------------------
"$COMPETE/.venv/bin/python" -W ignore - <<'PY'
import importlib.metadata as md
import ectype, sdv, sdmetrics, lightgbm, arfpy, mostlyai.sdk  # noqa: F401
from ectype.models.base import JOINTS
from ectype.plugins import load_builtin_plugins
load_builtin_plugins()
for d in ("ectype-data", "sdv", "sdmetrics", "lightgbm", "mostlyai", "mostlyai-engine", "arfpy", "torch"):
    print(f"  {d} {md.version(d)}")
print("  forest_copula registered:", "forest_copula" in JOINTS)
PY
"$COMPETE/envs/synthcity/.venv/bin/python" -W ignore - <<'PY' 2>/dev/null
import importlib.metadata as md
from synthcity.plugins import Plugins
names = Plugins(categories=["generic"]).list()
print(f"  synthcity {md.version('synthcity')}: ddpm {'ddpm' in names}, arf {'arf' in names}")
PY

# 7. datasets and splits --------------------------------------------------------------------
log "fetching datasets (sha256-verified) and writing splits for seeds 0-4"
"$COMPETE/.venv/bin/python" "$COMPETE/run.py" prep --seeds 0 1 2 3 4 --threads 0 --priority normal
log "setup complete. Next: bash $HERE/run.sh --smoke"
