"""Synthesizer adapters: ``fit(train, ctx)`` then ``sample(n, ctx)``.

Every adapter uses its library's defaults (epochs, model sizes, type detection). The only
deviations, all recorded in each result row's ``notes``:

* report generation that does not change the model is switched off (MOSTLY AI model/data QA
  reports), so it does not count as fit or sample time;
* libraries without missing-value support (our CART, ARF, TabDDPM) get the same neutral
  encoding (:class:`MissingCodec`): a missing category becomes ``"__NA__"``; a numeric column
  with gaps gets a ``<col>__isna`` indicator and median fill, decoded back to nulls afterwards;
* ``--smoke`` replaces training budgets with tiny ones (``specs.SMOKE_PARAMS``).

Imports are lazy: this module also runs in the synthcity venv (pandas, no polars/ectype).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.common import dist_version, torch_threads
from harness.specs import ECTYPE_ARGS, METHODS, SMOKE_PARAMS


class MethodUnavailable(RuntimeError):
    """The method cannot run in this environment (recorded as status "unavailable")."""


@dataclass
class Ctx:
    method: str
    dataset: str
    seed: int
    threads: int
    allow_gpu: bool
    smoke: bool
    workdir: Path
    env: str
    params: dict[str, Any] = field(default_factory=dict)


def seed_everything(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def cuda_in_use(allow_gpu: bool) -> bool:
    if not allow_gpu:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


class Adapter:
    impl: str = ""

    def __init__(self) -> None:
        self.notes: list[str] = []
        self.info: dict[str, Any] = {}
        self.gpu_used = False

    def fit(self, train: Any, ctx: Ctx) -> None:
        raise NotImplementedError

    def sample(self, n: int, ctx: Ctx) -> Any:
        raise NotImplementedError


# ------------------------------------------------------------------------- missing values


class MissingCodec:
    """Neutral missing-value encoding for libraries that cannot take nulls (see module doc)."""

    NA = "__NA__"

    def fit(self, df: Any) -> MissingCodec:
        import pandas as pd

        self.columns = list(df.columns)
        self.kinds: dict[str, str] = {}
        self.medians: dict[str, float] = {}
        self.int_cols: set[str] = set()
        for c in self.columns:
            s = df[c]
            if pd.api.types.is_bool_dtype(s):
                kind = "bool"
            elif pd.api.types.is_numeric_dtype(s):
                kind = "num_na" if s.isna().any() else "num"
                if pd.api.types.is_integer_dtype(s):
                    self.int_cols.add(c)
            elif s.dropna().map(type).isin([bool]).all() and s.notna().any():
                kind = "bool"
            else:
                kind = "cat"
            self.kinds[c] = kind
            if kind == "num_na":
                self.medians[c] = float(s.median())
        self.used = any(k in ("num_na",) for k in self.kinds.values()) or any(
            df[c].isna().any() for c in self.columns if self.kinds[c] in ("cat", "bool"))
        return self

    def encode(self, df: Any) -> Any:
        import numpy as np
        import pandas as pd

        out: dict[str, Any] = {}
        for c in self.columns:
            s, kind = df[c], self.kinds[c]
            if kind == "bool":
                out[c] = np.where(s.isna(), self.NA, s.astype(str)).astype(object)
            elif kind == "cat":
                out[c] = np.where(s.isna(), self.NA, s.astype(str)).astype(object)
            elif kind == "num_na":
                out[f"{c}__isna"] = np.where(s.isna(), "1", "0").astype(object)
                out[c] = s.astype(float).fillna(self.medians[c])
            else:
                out[c] = s
        return pd.DataFrame(out, index=df.index).reset_index(drop=True)

    def decode(self, syn: Any) -> Any:
        import numpy as np
        import pandas as pd

        out: dict[str, Any] = {}
        for c in self.columns:
            kind = self.kinds[c]
            s = syn[c]
            if kind == "bool":
                txt = s.astype(str).str.strip()
                val = txt.map({"True": True, "False": False, "1": True, "0": False,
                               "1.0": True, "0.0": False})
                out[c] = val.astype(object).where(val.notna(), None)
            elif kind == "cat":
                txt = s.astype(object)
                out[c] = txt.where(txt.astype(str) != self.NA, None)
            elif kind == "num_na":
                ind = syn[f"{c}__isna"].astype(str).str.strip()
                v = pd.to_numeric(s, errors="coerce").astype(float)
                v[ind.isin(["1", "1.0", "True"]).to_numpy()] = np.nan
                out[c] = v
            else:
                out[c] = s
        return pd.DataFrame(out).reset_index(drop=True)


# ----------------------------------------------------------------------------- adapters


class RealTrain(Adapter):
    """Reference: the train split itself (shows each metric's best attainable value and that
    the privacy attacks detect an exact copy)."""

    impl = "train split, unchanged"

    def fit(self, train: Any, ctx: Ctx) -> None:
        self.train = train

    def sample(self, n: int, ctx: Ctx) -> Any:
        return self.train


class EctypeAdapter(Adapter):
    """``ectype.Profiler(seed=<seed>, **specs.ECTYPE_ARGS[method])``: exactly the arguments
    the method names and nothing else. ``ectype`` passes only the seed, so it measures the
    default of the engine under test, whatever that is.

    What was actually fitted is read back from the fingerprint and written to the row
    (``joint_kind``, ``effort``, ``joint_limited`` and the engine's own account in
    ``joint_reason`` / ``joint_limits``; ``fp.diagnostics["joint"]``, ADR-0015). A fit that
    contradicts the arguments passed (``effort="fast"`` that did not fit at ``fast``, a named
    joint that was not the one fitted) is an error, not a row under the wrong name.
    """

    def __init__(self, method: str) -> None:
        super().__init__()
        self.method = method
        self.args: dict[str, str] = dict(ECTYPE_ARGS[method])

    def fit(self, train: Any, ctx: Ctx) -> None:
        import inspect

        import ectype
        from ectype.models.base import JOINTS
        from ectype.plugins import load_builtin_plugins

        load_builtin_plugins()
        joint = self.args.get("joint")
        if joint and joint != "auto" and joint not in JOINTS:
            raise MethodUnavailable(f"joint {joint!r} is not registered in this ectype "
                                    f"build (registered: {', '.join(JOINTS)})")
        if "effort" in self.args and "effort" not in inspect.signature(
                ectype.Profiler.__init__).parameters:
            raise MethodUnavailable("this ectype build has no effort setting "
                                    "(Profiler(effort=...) arrived with ADR-0015)")
        shown = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        self.impl = f"ectype {ectype.__version__} Profiler({shown})"
        self.info["profiler_args"] = dict(self.args)
        self.fp = ectype.Profiler(seed=int(ctx.seed), **self.args).fit(train)
        self.info.update(ectype_fit_facts(self.fp))
        self._check_fit()
        try:
            path = ctx.workdir / "fingerprint.dfp"
            self.fp.save(str(path))
            self.info["artifact_bytes"] = path.stat().st_size
        except Exception as exc:  # noqa: BLE001 - size is informational only
            self.notes.append(f"fingerprint size not measured: {exc}")

    def _check_fit(self) -> None:
        """Refuse a fit that is not what the method's arguments ask for."""
        kind, effort = self.info.get("joint_kind"), self.info.get("effort")
        joint, asked_effort = self.args.get("joint"), self.args.get("effort")
        if joint and joint != "auto" and kind != joint:
            raise RuntimeError(f"{self.method}: Profiler(joint={joint!r}) fitted {kind!r}")
        if asked_effort and effort != asked_effort:
            raise RuntimeError(f"{self.method}: Profiler(effort={asked_effort!r}) reports "
                               f"effort {effort!r}")
        budget = (self.info.get("joint_limits") or {}).get("work_budget")
        if asked_effort == "best" and budget:
            raise RuntimeError(f"{self.method}: effort='best' ran with a work budget "
                               f"({budget:g}); it should fit in full")

    def sample(self, n: int, ctx: Ctx) -> Any:
        import ectype

        return ectype.Generator(self.fp).generate(int(n), seed=int(ctx.seed))


def ectype_fit_facts(fp: Any) -> dict[str, Any]:
    """What a fingerprint says was fitted. Engines before ADR-0015 have no
    ``diagnostics["joint"]``: ``effort`` and ``joint_limited`` are then ``None`` (not
    recorded), which is how the report recognises their rows."""
    diag = getattr(fp, "diagnostics", None) or {}
    told = diag.get("joint") or {}
    sel = (diag.get("marginal_selection") or {}).get("__joint_selection__")
    joint = fp.manifest.model.joint
    kind = told.get("kind") or (
        str(sel["chosen"]) if isinstance(sel, dict) and sel.get("chosen")
        else (joint.kind if joint is not None else None))
    limits = told.get("limits") or {}
    return {
        "joint_kind": kind,
        "effort": told.get("effort"),
        "joint_requested": told.get("requested"),
        "joint_reason": told.get("reason"),
        # limited BY THE WORK BUDGET: only the chain copula has one, and effort="best" lifts
        # it. Anything else the engine reports (rows capped, predictors set by hand) is in
        # joint_limits.
        "joint_limited": (bool(limits.get("limited")) and bool(limits.get("work_budget"))
                          if told else None),
        "joint_limits": dict(limits) or None,
    }


class SdvAdapter(Adapter):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind

    def fit(self, train: Any, ctx: Ctx) -> None:
        seed_everything(ctx.seed)
        import sdv
        from sdv.metadata import Metadata

        torch_threads(ctx.threads)
        md = Metadata.detect_from_dataframes({"data": train})
        table = md.to_dict()["tables"]["data"]
        self.info["sdv_sdtypes"] = {c: v.get("sdtype") for c, v in table["columns"].items()}
        if table.get("primary_key"):
            self.info["sdv_primary_key"] = table["primary_key"]
            self.notes.append(f"SDV auto-detected primary key {table['primary_key']!r}")
        params = dict(ctx.params)
        if self.kind == "gaussiancopula":
            from sdv.single_table import GaussianCopulaSynthesizer

            synth = GaussianCopulaSynthesizer(md, **params)
            name = "GaussianCopulaSynthesizer"
        elif self.kind == "ctgan":
            from sdv.single_table import CTGANSynthesizer

            synth = CTGANSynthesizer(md, enable_gpu=ctx.allow_gpu, **params)
            name = "CTGANSynthesizer"
            self.gpu_used = cuda_in_use(ctx.allow_gpu)
        else:
            from sdv.single_table import TVAESynthesizer

            synth = TVAESynthesizer(md, enable_gpu=ctx.allow_gpu, **params)
            name = "TVAESynthesizer"
            self.gpu_used = cuda_in_use(ctx.allow_gpu)
        self.impl = f"sdv {sdv.__version__} {name}" + (f"({params})" if params else "()")
        try:                                    # SDV >= 2 takes {table name: DataFrame}
            synth.fit({"data": train})
        except Exception as exc:  # noqa: BLE001 - SDV 1.x takes the DataFrame itself
            if "dictionary" not in str(exc):
                raise
            synth.fit(train)
        self.synth = synth

    def sample(self, n: int, ctx: Ctx) -> Any:
        out = self.synth.sample(num_rows=int(n))
        if isinstance(out, dict):              # SDV >= 2 returns {table name: DataFrame}
            out = out.get("data", next(iter(out.values())))
        return out


class CartAdapter(Adapter):
    """synthpop-style sequential CART (our implementation).

    Columns are visited in table order. The first is bootstrapped from train; every later
    column ``j`` gets a scikit-learn tree (classifier for categories, regressor for numbers,
    ``min_samples_leaf=5``) on columns ``< j``. A synthetic row is dropped down that tree and
    takes the column-``j`` value of a random *training row in the same leaf*, as synthpop's
    ``cart`` method does. Categorical predictors are ordinal codes (scikit-learn trees have no
    native categorical splits).
    """

    MIN_LEAF = 5

    def fit(self, train: Any, ctx: Ctx) -> None:
        import numpy as np
        import pandas as pd
        import sklearn
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

        self.impl = (f"ours: sequential CART on scikit-learn {sklearn.__version__} trees "
                     f"(min_samples_leaf={self.MIN_LEAF}, leaf-value sampling)")
        self.codec = MissingCodec().fit(train)
        if self.codec.used:
            self.notes.append("missing values via MissingCodec (indicator / __NA__ category)")
        df = self.codec.encode(train)
        self.cols = list(df.columns)
        self.levels: dict[str, np.ndarray] = {}
        self.int_cols = {c for c in self.cols if pd.api.types.is_integer_dtype(df[c])}
        X = np.empty((len(df), len(self.cols)), dtype=float)
        for j, c in enumerate(self.cols):
            s = df[c]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                X[:, j] = s.to_numpy(dtype=float)
            else:
                levels, codes = np.unique(s.astype(str).to_numpy(), return_inverse=True)
                self.levels[c] = levels
                X[:, j] = codes
        self.X = X
        self.trees: list[Any] = [None]
        for j in range(1, len(self.cols)):
            c = self.cols[j]
            cls = DecisionTreeClassifier if c in self.levels else DecisionTreeRegressor
            tree = cls(min_samples_leaf=self.MIN_LEAF, random_state=int(ctx.seed))
            y = X[:, j].astype(int) if c in self.levels else X[:, j]
            tree.fit(X[:, :j], y)
            leaves = tree.apply(X[:, :j])
            order = np.argsort(leaves, kind="stable")
            uniq, starts, counts = np.unique(leaves[order], return_index=True,
                                             return_counts=True)
            self.trees.append((tree, uniq, starts, counts, order))
        self.info["n_leaves_mean"] = float(np.mean([t[1].size for t in self.trees[1:]])) \
            if len(self.trees) > 1 else 0.0

    def sample(self, n: int, ctx: Ctx) -> Any:
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng([int(ctx.seed), 1729])
        n = int(n)
        out = np.empty((n, len(self.cols)), dtype=float)
        out[:, 0] = self.X[rng.integers(0, self.X.shape[0], n), 0]
        for j in range(1, len(self.cols)):
            tree, uniq, starts, counts, order = self.trees[j]
            leaves = tree.apply(out[:, :j])
            k = np.searchsorted(uniq, leaves)
            pick = starts[k] + np.minimum((rng.random(n) * counts[k]).astype(np.int64),
                                          counts[k] - 1)
            out[:, j] = self.X[order[pick], j]
        cols: dict[str, Any] = {}
        for j, c in enumerate(self.cols):
            if c in self.levels:
                cols[c] = self.levels[c][out[:, j].astype(int)]
            elif c in self.int_cols:
                cols[c] = out[:, j].astype(np.int64)
            else:
                cols[c] = out[:, j]
        return self.codec.decode(pd.DataFrame(cols))


class ArfAdapter(Adapter):
    def fit(self, train: Any, ctx: Ctx) -> None:
        self.codec = MissingCodec().fit(train)
        if self.codec.used:
            self.notes.append("missing values via MissingCodec (indicator / __NA__ category)")
        df = self.codec.encode(train)
        self.enc_cols = list(df.columns)
        params = dict(ctx.params)
        seed_everything(ctx.seed)
        torch_threads(ctx.threads)
        if ctx.env == "synthcity":
            from synthcity.plugins import Plugins
            from synthcity.plugins.core.dataloader import GenericDataLoader

            self.plugin = Plugins(categories=["generic"]).get(
                "arf", random_state=int(ctx.seed), workspace=ctx.workdir / "synthcity",
                verbose=False, **params)
            self.impl = (f"synthcity {dist_version('synthcity')} arf plugin "
                         f"(arfpy {dist_version('arfpy')})" + (f" {params}" if params else ""))
            self.plugin.fit(GenericDataLoader(df))
        else:
            from arfpy import arf

            self.notes.append("synthcity venv unavailable: arfpy used directly")
            self.impl = f"arfpy {dist_version('arfpy')}" + (f" {params}" if params else "")
            self.model = arf.arf(x=df, verbose=False, **params)
            self.model.forde()

    def sample(self, n: int, ctx: Ctx) -> Any:
        if ctx.env == "synthcity":
            syn = self.plugin.generate(count=int(n), random_state=int(ctx.seed)).dataframe()
        else:
            seed_everything(ctx.seed + 1)
            syn = self.model.forge(n=int(n))
        return self.codec.decode(syn[self.enc_cols])


class DdpmAdapter(Adapter):
    def fit(self, train: Any, ctx: Ctx) -> None:
        if ctx.env != "synthcity":
            raise MethodUnavailable("synthcity venv (envs/synthcity/.venv) not installed")
        import torch
        from synthcity.plugins import Plugins
        from synthcity.plugins.core.dataloader import GenericDataLoader

        torch_threads(ctx.threads)
        self.codec = MissingCodec().fit(train)
        if self.codec.used:
            self.notes.append("missing values via MissingCodec (indicator / __NA__ category)")
        df = self.codec.encode(train)
        self.enc_cols = list(df.columns)
        self.gpu_used = cuda_in_use(ctx.allow_gpu)
        device = torch.device("cuda" if self.gpu_used else "cpu")
        params = dict(ctx.params)
        self.plugin = Plugins(categories=["generic"]).get(
            "ddpm", random_state=int(ctx.seed), workspace=ctx.workdir / "synthcity",
            device=device, **params)
        self.impl = (f"synthcity {dist_version('synthcity')} ddpm plugin"
                     + (f" {params}" if params else ""))
        with _ddpm_index_guard() as kept_numeric:
            self.plugin.fit(GenericDataLoader(df))
        if kept_numeric:
            self.notes.append(
                "library bug worked around: after its quantile transform, synthcity re-classified "
                "continuous column(s) as categorical and used their values as class indices, which "
                "crashes training; they were kept continuous, as its own encoder had classified "
                f"them ({', '.join(sorted(kept_numeric))})")

    def sample(self, n: int, ctx: Ctx) -> Any:
        syn = self.plugin.generate(count=int(n), random_state=int(ctx.seed)).dataframe()
        return self.codec.decode(syn[self.enc_cols])


@contextlib.contextmanager
def _ddpm_index_guard() -> Iterator[set[str]]:
    """Work around a crash in synthcity's TabDDPM (seen in 0.2.12) without changing its model.

    The plugin classifies columns twice. Its ``TabularEncoder`` first decides, on the raw values,
    which columns are continuous, and quantile-transforms those to normal scores. ``TabDDPM.fit``
    then decides again, on the *transformed* values, treating every column with at most 10
    distinct values as categorical and using its values directly as class indices. When the
    quantile transform collapses a continuous column to 10 or fewer distinct values (rare levels
    clipped to a bound, or values closer together than the transformer's tolerance), that column
    becomes "categorical" with indices such as -5.199, and training dies in ``one_hot``
    (a device-side assert on CUDA).

    Inside this context the second decision keeps a column categorical only if its values are
    valid class indices (whole numbers in ``[0, classes)``); any other column stays continuous,
    which is how the library's own encoder had classified it. For data where the library does
    not crash the result is identical, so the guard is a no-op there. The names of the columns it
    kept continuous are collected in the yielded set and written to the result row's notes.
    """
    import numpy as np
    import synthcity.plugins.core.models.tabular_ddpm as ddpm_module

    original = ddpm_module.discrete_columns
    kept_numeric: set[str] = set()

    def guarded(dataframe: Any, max_classes: int = 10, return_counts: bool = False) -> list:
        found = original(dataframe, max_classes, True)
        valid = []
        for col, count in found:
            values = dataframe[col].to_numpy(dtype=float)
            if (np.isfinite(values).all() and (values >= 0).all() and (values < count).all()
                    and (values == np.floor(values)).all()):
                valid.append((col, count))
            else:
                kept_numeric.add(str(col))
        return valid if return_counts else [col for col, _ in valid]

    ddpm_module.discrete_columns = guarded
    try:
        yield kept_numeric
    finally:
        ddpm_module.discrete_columns = original


class MostlyAdapter(Adapter):
    def fit(self, train: Any, ctx: Ctx) -> None:
        torch_threads(ctx.threads)
        seed_everything(ctx.seed)
        port = None
        if os.name == "nt":
            port = _loopback_only_mostly_server()
        from mostlyai.sdk import MostlyAI

        home = ctx.workdir / "mostlyai_home"
        self.mostly = MostlyAI(local=True, local_dir=str(home), local_port=port, quiet=True)
        tmc: dict[str, Any] = {"enable_model_report": False}
        tmc.update(ctx.params)
        self.notes.append("enable_model_report=False and enable_data_report=False "
                          "(QA reports only; the model is unchanged)")
        config = {"name": f"{ctx.dataset}-s{ctx.seed}", "random_state": int(ctx.seed),
                  "tables": [{"name": "data", "data": train,
                              "tabular_model_configuration": tmc}]}
        self.impl = (f"mostlyai {dist_version('mostlyai')} / mostlyai-engine "
                     f"{dist_version('mostlyai-engine')} local TabularARGN"
                     + (f" {ctx.params}" if ctx.params else ""))
        self.gpu_used = cuda_in_use(ctx.allow_gpu)
        self.generator = self.mostly.train(config=config, start=True, wait=True,
                                           progress_bar=False)
        status = str(getattr(self.generator, "training_status", "") or "")
        if status and "DONE" not in status.upper():
            raise RuntimeError(f"MOSTLY AI training ended with status {status}")

    def sample(self, n: int, ctx: Ctx) -> Any:
        cfg = {"random_state": int(ctx.seed),
               "tables": [{"name": "data", "configuration": {"sample_size": int(n),
                                                             "enable_data_report": False}}]}
        sd = self.mostly.generate(self.generator, config=cfg, start=True, wait=True,
                                  progress_bar=False)
        data = sd.data()
        if isinstance(data, dict):
            data = data["data"]
        return data


def _loopback_only_mostly_server() -> int:
    """On Windows the MOSTLY AI local server uses TCP on 0.0.0.0; bind loopback instead (no
    firewall prompt, nothing exposed) on a free port."""
    import socket

    from mostlyai.sdk._local import server as srv

    if not getattr(srv.LocalServer, "_compete_loopback", False):
        original = srv.LocalServer._create_server

        def _create_server(self: Any) -> None:
            if self.port is not None:
                self.host = "127.0.0.1"
            original(self)

        srv.LocalServer._create_server = _create_server
        srv.LocalServer._compete_loopback = True
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_adapter(method: str) -> Adapter:
    if method not in METHODS:
        raise KeyError(method)
    if method in ECTYPE_ARGS:
        return EctypeAdapter(method)
    return {
        "real-train": lambda: RealTrain(),
        "sdv-gaussiancopula": lambda: SdvAdapter("gaussiancopula"),
        "sdv-ctgan": lambda: SdvAdapter("ctgan"),
        "sdv-tvae": lambda: SdvAdapter("tvae"),
        "cart": lambda: CartAdapter(),
        "arf": lambda: ArfAdapter(),
        "synthcity-ddpm": lambda: DdpmAdapter(),
        "mostlyai": lambda: MostlyAdapter(),
    }[method]()


def method_params(method: str, smoke: bool) -> dict[str, Any]:
    return dict(SMOKE_PARAMS.get(method, {})) if smoke else {}
