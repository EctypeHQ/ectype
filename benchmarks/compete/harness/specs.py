"""Dataset and method registry (stdlib only).

Datasets come from ``benchmarks/datasets.toml`` via ``benchmarks/fetch.py``. The fields here
only say how the *evaluation* treats each table: its prediction target, which numeric columns
are integer-coded categories, and the (documented) columns the harness drops before splitting.
Methods never see these hints; each library uses its own default type detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    label: str
    target: str
    task: str                                   # "binary" | "multiclass" | "regression" | "none"
    positive: Any = None                        # positive class for binary ROC AUC
    categorical: tuple[str, ...] = ()           # numeric columns evaluated as categories
    drop: tuple[str, ...] = ()                  # removed by the harness before the split
    target_transform: str | None = None         # "log1p" for skewed regression targets
    tabsyn: str | None = None                   # name in the TabSyn paper's suite, if any
    notes: tuple[str, ...] = ()
    path: str | None = None                     # local parquet file (private tables only)


COVERTYPE_CATEGORICAL = (
    tuple(f"Wilderness_Area{i}" for i in range(1, 5))
    + tuple(f"Soil_Type{i}" for i in range(1, 41)) + ("Cover_Type",))
NEWS_CATEGORICAL = (
    tuple(f"data_channel_is_{c}" for c in
          ("lifestyle", "entertainment", "bus", "socmed", "tech", "world"))
    + tuple(f"weekday_is_{d}" for d in
            ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"))
    + ("is_weekend",))

DATASETS: dict[str, DatasetSpec] = {s.name: s for s in [
    DatasetSpec("adult", "UCI Adult", "income", "binary", ">50K", tabsyn="Adult"),
    DatasetSpec("credit_default", "UCI Default of Credit Card Clients",
                "default payment next month", "binary", 1,
                categorical=("SEX", "EDUCATION", "MARRIAGE", "default payment next month"),
                drop=("ID",), tabsyn="Default",
                notes=("the row-number column ID is dropped",)),
    DatasetSpec("bank_marketing", "UCI Bank Marketing (bank-full)", "y", "binary", "yes"),
    DatasetSpec("california_housing", "California Housing (original 9 columns)",
                "median_house_value", "regression"),
    DatasetSpec("magic_gamma", "UCI MAGIC Gamma Telescope", "class", "binary", "h",
                tabsyn="Magic"),
    DatasetSpec("covertype", "UCI Covertype (50,000-row subsample)", "Cover_Type",
                "multiclass", categorical=COVERTYPE_CATEGORICAL),
    DatasetSpec("shoppers", "UCI Online Shoppers Purchasing Intention", "Revenue", "binary",
                True, categorical=("OperatingSystems", "Browser", "Region", "TrafficType"),
                tabsyn="Shoppers"),
    DatasetSpec("beijing_pm25", "UCI Beijing PM2.5", "pm2.5", "regression", tabsyn="Beijing",
                notes=("rows with a missing pm2.5 stay in the data; TSTR drops them",)),
    DatasetSpec("online_news", "UCI Online News Popularity", "shares", "regression",
                categorical=NEWS_CATEGORICAL, target_transform="log1p", tabsyn="News",
                notes=("TSTR predicts log1p(shares)",)),
]}

def _private_datasets() -> dict[str, DatasetSpec]:
    """Private tables, registered from a JSON file named by ``ECTYPE_COMPETE_PRIVATE``.

    The file lives outside the repository and looks like
    ``[{"name": ..., "label": ..., "path": ".../table.parquet", "categorical": [...]}]``.
    Private tables have no prediction target (``task="none"``): the utility metric is skipped
    for them. They are never part of ``all`` or of the lane presets; name them explicitly.
    """
    import json
    import os

    src = os.environ.get("ECTYPE_COMPETE_PRIVATE")
    if not src:
        return {}
    out = {}
    with open(src, encoding="utf-8") as fh:
        for e in json.load(fh):
            out[e["name"]] = DatasetSpec(
                e["name"], e.get("label", e["name"]), "", "none",
                categorical=tuple(e.get("categorical", ())), drop=tuple(e.get("drop", ())),
                notes=("private table: not redistributable, results not reproducible by others",),
                path=e["path"])
    return out


PRIVATE_DATASETS = _private_datasets()
DATASETS.update(PRIVATE_DATASETS)

#: dataset order used everywhere (tables, ranks, job order)
DATASET_ORDER = ("adult", "credit_default", "bank_marketing", "shoppers", "magic_gamma",
                 "beijing_pm25", "online_news", "california_housing", "covertype")


@dataclass(frozen=True)
class MethodSpec:
    name: str
    label: str
    phase: str                  # "reference" | "light" | "deep"
    env: str                    # "main" | "synthcity" (preferred venv)
    library: str                # distribution whose version is recorded
    frame: str = "pandas"       # what the adapter wants: "pandas" | "polars"
    licence: str = ""
    handles_missing: bool = True
    notes: tuple[str, ...] = field(default=())


METHODS: dict[str, MethodSpec] = {m.name: m for m in [
    MethodSpec("real-train", "Real train split (reference, not a method)", "reference",
               "main", "", "polars"),
    MethodSpec("ectype", "Ectype (default: Profiler() with nothing passed)", "light", "main",
               "ectype", "polars", "Apache-2.0"),
    MethodSpec("ectype-fast", 'Ectype, effort="fast" (Gaussian copula)', "light", "main",
               "ectype", "polars", "Apache-2.0"),
    MethodSpec("ectype-best", 'Ectype, effort="best" (chain copula in full)', "light", "main",
               "ectype", "polars", "Apache-2.0"),
    MethodSpec("ectype-auto", 'Ectype, joint="auto"', "light", "main", "ectype", "polars",
               "Apache-2.0"),
    MethodSpec("ectype-independent", 'Ectype, joint="independent" (baseline)', "light",
               "main", "ectype", "polars", "Apache-2.0"),
    MethodSpec("ectype-forest", 'Ectype, joint="forest_copula"', "light", "main", "ectype",
               "polars", "Apache-2.0"),
    MethodSpec("ectype-chain", 'Ectype, joint="chain_copula" (the default model, named)',
               "light", "main", "ectype", "polars", "Apache-2.0"),
    MethodSpec("sdv-gaussiancopula", "SDV GaussianCopulaSynthesizer", "light", "main", "sdv",
               licence="BUSL-1.1"),
    MethodSpec("cart", "CART, synthpop-style (our implementation, scikit-learn trees)",
               "light", "main", "scikit-learn", licence="BSD-3-Clause (scikit-learn)",
               handles_missing=False),
    MethodSpec("arf", "ARF, adversarial random forests (synthcity plugin; arfpy fallback)",
               "light", "synthcity", "synthcity", licence="Apache-2.0 / MIT (arfpy)",
               handles_missing=False),
    MethodSpec("sdv-ctgan", "SDV CTGANSynthesizer", "deep", "main", "sdv", licence="BUSL-1.1"),
    MethodSpec("sdv-tvae", "SDV TVAESynthesizer", "deep", "main", "sdv", licence="BUSL-1.1"),
    MethodSpec("mostlyai", "MOSTLY AI SDK, local TabularARGN", "deep", "main", "mostlyai",
               licence="Apache-2.0"),
    MethodSpec("synthcity-ddpm", "Synthcity ddpm (TabDDPM)", "deep", "synthcity", "synthcity",
               licence="Apache-2.0", handles_missing=False),
]}

ALIASES = {"ctgan": "sdv-ctgan", "tvae": "sdv-tvae", "ddpm": "synthcity-ddpm",
           "tabddpm": "synthcity-ddpm", "gaussiancopula": "sdv-gaussiancopula",
           "synthcity-arf": "arf", "tabularargn": "mostlyai"}

#: What each Ectype method passes to ``ectype.Profiler`` besides the seed. This is the whole
#: definition of the method: ``ectype`` passes nothing, so it measures whatever the engine
#: under test does by default.
ECTYPE_ARGS: dict[str, dict[str, str]] = {
    "ectype": {},
    "ectype-fast": {"effort": "fast"},
    "ectype-best": {"effort": "best"},
    "ectype-auto": {"joint": "auto"},
    "ectype-independent": {"joint": "independent"},
    "ectype-forest": {"joint": "forest_copula"},
    "ectype-chain": {"joint": "chain_copula"},
}

#: What a row of each Ectype method records when it ran on an engine with today's defaults
#: (ADR-0015): (joint kind fitted, effort). ``None`` = any kind (``joint="auto"`` chooses).
#: The adapter refuses a fit that contradicts the arguments it passed; the report uses this
#: table to tell rows of today's meaning from rows of an earlier engine, where the same
#: method name measured something else (``ectype`` was the Gaussian copula).
ECTYPE_FITS: dict[str, tuple[str | None, str]] = {
    "ectype": ("chain_copula", "balanced"),
    "ectype-fast": ("gaussian_copula", "fast"),
    "ectype-best": ("chain_copula", "best"),
    "ectype-auto": (None, "balanced"),
    "ectype-independent": ("independent", "balanced"),
    "ectype-forest": ("forest_copula", "balanced"),
    "ectype-chain": ("chain_copula", "balanced"),
}

#: Ectype's methods in the final pass. ``ectype-chain`` is left out: with the chain copula as
#: the default it fits the same model as ``ectype``. It stays runnable by name.
FINAL_ECTYPE = ("ectype", "ectype-fast", "ectype-best", "ectype-auto", "ectype-independent",
                "ectype-forest")

#: methods that exist only when their joint model is registered in the engine being tested
OPTIONAL_JOINTS = {"ectype-forest": "forest_copula", "ectype-chain": "chain_copula"}
#: methods that exist only when the engine being tested has the ``effort`` setting
OPTIONAL_EFFORT = {m: a["effort"] for m, a in ECTYPE_ARGS.items() if "effort" in a}


def is_ectype(method: str) -> bool:
    return method.startswith("ectype")


GROUPS = {
    "reference": [m for m, s in METHODS.items() if s.phase == "reference"],
    "light": [m for m, s in METHODS.items() if s.phase in ("reference", "light")],
    "deep": [m for m, s in METHODS.items() if s.phase == "deep"],
    # every Ectype method. Not called "ectype": that is the name of the default method
    "ectype-all": [m for m in METHODS if is_ectype(m)],
    "ectype-final": list(FINAL_ECTYPE),
    "competitors": [m for m, s in METHODS.items() if s.phase != "reference"
                    and not is_ectype(m)],
}
GROUPS["all"] = list(METHODS)
assert set(ECTYPE_ARGS) == set(ECTYPE_FITS) == set(GROUPS["ectype-all"])
# a name means one thing: no group shares its name with a method or an alias
assert not set(GROUPS) & (set(METHODS) | set(ALIASES)), set(GROUPS) & (set(METHODS) | set(ALIASES))

#: parameters used by ``--smoke``: tiny training budgets so every adapter runs in seconds
SMOKE_PARAMS: dict[str, dict[str, Any]] = {
    "sdv-ctgan": {"epochs": 2},
    "sdv-tvae": {"epochs": 2},
    "mostlyai": {"max_epochs": 1, "max_training_time": 1},
    "synthcity-ddpm": {"n_iter": 20},
    "arf": {"num_trees": 10},
}

#: rough relative cost of a dataset (thousands of train cells = rows x columns), used only to
#: balance ``part:i/n`` dataset partitions across lanes
DATASET_COST = {"adult": 390, "credit_default": 576, "bank_marketing": 615, "shoppers": 178,
                "magic_gamma": 167, "beijing_pm25": 420, "online_news": 1870,
                "california_housing": 149, "covertype": 2200}

#: lane presets used by remote/run.sh (deep datasets split to balance rows x columns)
LANE_DATASETS = {
    "gpu-a": ("covertype", "online_news", "shoppers"),
    "gpu-b": ("adult", "credit_default", "bank_marketing", "beijing_pm25",
              "california_housing", "magic_gamma"),
}


def resolve_methods(names: list[str]) -> list[str]:
    """Method names, aliases and group names to method names, in the order given. An exact
    method name always means that one method (``ectype`` is the default method alone; the
    group of every Ectype method is ``ectype-all``)."""
    out: list[str] = []
    for raw in names:
        for part in raw.split(","):
            key = part.strip().lower()
            if not key:
                continue
            key = ALIASES.get(key, key)
            if key in METHODS:
                items = [key]
            elif key in GROUPS:
                items = GROUPS[key]
            else:
                raise SystemExit(f"unknown method {part!r}; known: {', '.join(METHODS)} "
                                 f"or groups {', '.join(GROUPS)}")
            out.extend(m for m in items if m not in out)
    return out


def partition(i: int, n: int) -> list[str]:
    """Part ``i`` (1-based) of ``n`` cost-balanced dataset groups (greedy, largest first)."""
    if not 1 <= i <= n:
        raise SystemExit(f"bad partition part:{i}/{n}")
    loads = [0] * n
    parts: list[list[str]] = [[] for _ in range(n)]
    for d in sorted(DATASET_ORDER, key=lambda x: -DATASET_COST[x]):
        k = loads.index(min(loads))
        parts[k].append(d)
        loads[k] += DATASET_COST[d]
    return [d for d in DATASET_ORDER if d in parts[i - 1]]


def resolve_datasets(names: list[str]) -> list[str]:
    out: list[str] = []
    for raw in names:
        for part in raw.split(","):
            key = part.strip()
            if not key:
                continue
            if key.startswith("part:"):
                i, n = key[5:].split("/")
                items = partition(int(i), int(n))
            elif key == "all":
                items = list(DATASET_ORDER)
            elif key in LANE_DATASETS:
                items = list(LANE_DATASETS[key])
            elif key in DATASETS:
                items = [key]
            else:
                raise SystemExit(f"unknown dataset {part!r}; known: {', '.join(DATASET_ORDER)}")
            out.extend(d for d in items if d not in out)
    return out
