"""Schema-driven authoring (M27): compile a declarative spec into a fingerprint.

A spec is a plain dict (YAML-like, but no YAML dependency: parse YAML yourself if you want it)::

    {
      "name": "customers",
      "columns": [
        {"name": "income", "type": "numeric", "dist": "lognormal", "mu": 10.5, "sigma": 0.6,
         "decimals": 2, "missing": 0.05},
        {"name": "age", "type": "numeric", "dist": "normal", "mean": 41, "sd": 12},
        {"name": "orders", "type": "numeric", "dist": "poisson", "lam": 3},
        {"name": "segment", "type": "categorical", "probs": {"a": 0.5, "b": 0.3, "c": 0.2}},
        {"name": "vip", "type": "boolean", "p": 0.1},
        {"name": "joined", "type": "datetime", "start": "2020-01-01", "end": "2024-12-31"},
        {"name": "customer_id", "type": "identifier", "kind": "int_sequence"}
      ],
      "correlations": [{"columns": ["income", "age"], "rho": 0.4}],      # or ["a", "b", rho]
      "constraints": ["age >= 18"],                                       # or {"id", "expression"}
      "derived": {"income_k": "income / 1000"},                           # or [{"column", ...}]
      "missing": {"age": 0.02},
      "build": {"policy": "standard", "n_reference": 10000, "seed": 0}
    }

``columns`` may also be a mapping ``{name: entry}``. Numeric distribution parameters can be given
inline (as above) or under ``"params"``.

Semantics
---------
* **Marginals** are constructed directly from the registered model classes: ``normal`` (mu,
  sigma; aliases mean, sd/std), ``lognormal`` (mu, sigma, shift=0), ``gamma`` (a/shape, scale,
  loc=0), ``beta`` (a, b, lo=0, hi=1), ``uniform`` (lo/low, hi/high), ``poisson`` (lam/mean) and
  ``negbinom`` (r, mu/mean, shift=0). The last two make integer (discrete) columns.
  ``datetime`` columns are uniform between ``start`` and ``end`` (dates give a ``Date`` column,
  timestamps a ``Datetime('us')`` column).
* **Correlations** are rank correlations by default (``method="spearman"``): the latent Gaussian
  copula correlation is ``2 sin(pi rho / 6)``, exact for continuous margins and approximate for
  discrete and categorical ones (for a categorical column, "higher" means a later label in the
  ``probs`` order). ``method="latent"`` sets the copula correlation directly. The full latent
  matrix must be positive definite; a contradictory spec fails with an
  :class:`AuthoringError` that names the conflicting pairs.
* **Encodings and missingness** come from :class:`~ectype.models.encoding.MixedEncoder`
  fitted on a reference sample drawn independently from the marginals (no category reordering
  and no conditional tree, since the reference sample carries no dependence); null rates are
  set exactly to the stated rates.
* **Targets** (calibration and sealed) are measured on ``n_reference`` rows generated from the
  authored model, so they are the user's stated intentions as realised by the engine
  (``manifest.diagnostics["targets_source"]``).
* ``provenance.config`` is ``{"mode": "schema_driven", "spec": <the normalised spec>, ...}``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import polars as pl

from ectype.errors import ScenarioError
from ectype.fingerprint.container import canonical_json
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.fingerprint.schema import (
    ColumnSchema,
    ConstraintSpec,
    DatasetInfo,
    DerivedSpec,
    Manifest,
    ModelSpec,
    Provenance,
    TargetsSection,
)
from ectype.models import marginals as _marginals  # noqa: F401 (registers kinds)
from ectype.models.base import MARGINALS, MarginalModel
from ectype.models.copulas import GaussianCopula
from ectype.rng import stream
from ectype.scenarios.feasibility import explain_not_pd, min_eigenvalue
from ectype.types import Enforcement, LogicalType, Role, Severity


class AuthoringError(ScenarioError):
    """An authored spec is invalid or self-contradictory."""


#: dist -> (registered kind, parameter names, defaults, aliases, discrete)
DISTRIBUTIONS: dict[str, tuple[str, tuple[str, ...], dict[str, float], dict[str, str], bool]] = {
    "normal": ("normal", ("mu", "sigma"), {}, {"mean": "mu", "sd": "sigma", "std": "sigma"},
               False),
    "lognormal": ("lognormal", ("shift", "mu", "sigma"), {"shift": 0.0}, {}, False),
    "gamma": ("gamma", ("loc", "a", "scale"), {"loc": 0.0}, {"shape": "a"}, False),
    "beta": ("beta", ("lo", "hi", "a", "b"), {"lo": 0.0, "hi": 1.0}, {}, False),
    "uniform": ("uniform", ("lo", "hi"), {}, {"low": "lo", "high": "hi"}, False),
    "poisson": ("poisson", ("lam",), {}, {"mean": "lam", "lambda": "lam"}, True),
    "negbinom": ("negbinom", ("shift", "r", "mu"), {"shift": 0.0}, {"mean": "mu"}, True),
}
_POSITIVE = {"sigma", "scale", "a", "b", "lam", "r"}
_COLUMN_KEYS = {"name", "type", "dist", "params", "decimals", "missing", "dtype", "probs", "p",
                "start", "end", "kind", "start_value"}
CORR_METHODS = ("spearman", "latent")
DEFAULT_N_REFERENCE = 10_000


# ---------------------------------------------------------------------------------------------
# normalisation
# ---------------------------------------------------------------------------------------------


def _num(x: Any, what: str) -> float:
    if isinstance(x, bool):
        raise AuthoringError(f"{what}: expected a number, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise AuthoringError(f"{what}: expected a number, got {x!r}") from None
    if not math.isfinite(v):
        raise AuthoringError(f"{what}: must be finite, got {v}")
    return v


def _rate(x: Any, what: str) -> float:
    r = _num(x, what)
    if not 0.0 <= r < 1.0:
        raise AuthoringError(f"{what}: missing rate must be in [0, 1), got {r}")
    return r


def _numeric_params(name: str, dist: str, raw: Mapping[str, Any]) -> dict[str, float]:
    if dist not in DISTRIBUTIONS:
        raise AuthoringError(f"column {name!r}: unknown distribution {dist!r}; choose one of "
                             f"{sorted(DISTRIBUTIONS)}")
    _, names, defaults, aliases, discrete = DISTRIBUTIONS[dist]
    params: dict[str, float] = {}
    for k, v in raw.items():
        key = aliases.get(k, k)
        if key not in names:
            raise AuthoringError(f"column {name!r}: {dist} has no parameter {k!r}; parameters "
                                 f"are {list(names)} (aliases {aliases or 'none'})")
        if key in params:
            raise AuthoringError(f"column {name!r}: parameter {key!r} given twice")
        params[key] = _num(v, f"column {name!r} parameter {k!r}")
    for k, v in defaults.items():
        params.setdefault(k, v)
    missing = [k for k in names if k not in params]
    if missing:
        raise AuthoringError(f"column {name!r}: {dist} needs parameters {missing}")
    for k in names:
        if k in _POSITIVE and params[k] <= 0:
            raise AuthoringError(f"column {name!r}: {dist} parameter {k!r} must be > 0, got "
                                 f"{params[k]}")
    if "hi" in params and params["hi"] <= params["lo"]:
        raise AuthoringError(f"column {name!r}: {dist} needs hi > lo, got lo={params['lo']}, "
                             f"hi={params['hi']}")
    if dist == "negbinom":
        if params["mu"] < 0:
            raise AuthoringError(f"column {name!r}: negbinom mean must be >= 0")
        if params["shift"] != round(params["shift"]):
            raise AuthoringError(f"column {name!r}: negbinom shift must be an integer")
    if discrete and dist == "poisson" and params["lam"] > 1e6:
        raise AuthoringError(f"column {name!r}: poisson lam too large")
    return {k: params[k] for k in names}


def _parse_time(x: Any, what: str) -> tuple[float, bool]:
    """(epoch value, is_date): days for dates, microseconds for datetimes."""
    if isinstance(x, str):
        try:
            x = dt.date.fromisoformat(x) if len(x) == 10 else dt.datetime.fromisoformat(x)
        except ValueError:
            raise AuthoringError(f"{what}: cannot parse {x!r} as an ISO date/datetime") from None
    if isinstance(x, dt.datetime):
        if x.tzinfo is not None:
            x = x.astimezone(dt.UTC).replace(tzinfo=None)
        delta = x - dt.datetime(1970, 1, 1)
        return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds, False
    if isinstance(x, dt.date):
        return float((x - dt.date(1970, 1, 1)).days), True
    raise AuthoringError(f"{what}: expected a date, datetime or ISO string, got {x!r}")


def _column_entry(name: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(entry.get("type", "numeric"))
    out: dict[str, Any] = {"name": name, "type": kind}
    if kind == "numeric":
        dist = str(entry.get("dist", "normal"))
        raw = dict(entry.get("params") or {})
        raw.update({k: v for k, v in entry.items() if k not in _COLUMN_KEYS})
        out["dist"] = dist
        out["params"] = _numeric_params(name, dist, raw)
        if entry.get("decimals") is not None:
            d = int(entry["decimals"])
            if d < 0:
                raise AuthoringError(f"column {name!r}: decimals must be >= 0")
            out["decimals"] = d
        if entry.get("dtype") is not None:
            out["dtype"] = str(entry["dtype"])
    elif kind == "categorical":
        probs = entry.get("probs")
        if not isinstance(probs, Mapping) or not probs:
            raise AuthoringError(f"column {name!r}: categorical needs probs={{label: p}}")
        p = {str(k): _num(v, f"column {name!r} probability of {k!r}") for k, v in probs.items()}
        if any(v < 0 for v in p.values()):
            raise AuthoringError(f"column {name!r}: probabilities must be >= 0")
        total = sum(p.values())
        if total <= 0 or abs(total - 1.0) > 0.01:
            raise AuthoringError(f"column {name!r}: probabilities sum to {total:.6g}, not 1")
        out["probs"] = {k: v / total for k, v in p.items()}
    elif kind == "boolean":
        pv = _num(entry.get("p"), f"column {name!r} p")
        if not 0.0 <= pv <= 1.0:
            raise AuthoringError(f"column {name!r}: p must be in [0, 1], got {pv}")
        out["p"] = pv
    elif kind == "datetime":
        for k in ("start", "end"):
            if entry.get(k) is None:
                raise AuthoringError(f"column {name!r}: datetime needs {k!r}")
        lo, d0 = _parse_time(entry["start"], f"column {name!r} start")
        hi, d1 = _parse_time(entry["end"], f"column {name!r} end")
        if d0 != d1:
            raise AuthoringError(f"column {name!r}: start and end must both be dates or both "
                                 f"datetimes")
        if hi <= lo:
            raise AuthoringError(f"column {name!r}: end must be after start")
        out["start"] = str(entry["start"])
        out["end"] = str(entry["end"])
    elif kind == "identifier":
        k = str(entry.get("kind", "int_sequence"))
        if k not in ("int_sequence", "uuid4"):
            raise AuthoringError(f"column {name!r}: identifier kind must be int_sequence or "
                                 f"uuid4")
        out["kind"] = k
        if k == "int_sequence":
            out["start_value"] = int(entry.get("start_value", 1))
    else:
        raise AuthoringError(f"column {name!r}: unknown type {kind!r}; use numeric, "
                             f"categorical, boolean, datetime or identifier")
    if entry.get("missing") is not None:
        if kind == "identifier":
            raise AuthoringError(f"column {name!r}: identifiers cannot have missing values")
        out["missing"] = _rate(entry["missing"], f"column {name!r}")
    return out


def normalize_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a spec dict and return its canonical (JSON-safe) form."""
    if not isinstance(spec, Mapping):
        raise AuthoringError("spec must be a dict")
    unknown = set(spec) - {"name", "columns", "correlations", "constraints", "derived",
                           "missing", "build", "description"}
    if unknown:
        raise AuthoringError(f"unknown spec keys {sorted(unknown)}")
    raw_cols = spec.get("columns")
    if not raw_cols:
        raise AuthoringError("spec has no columns")
    items: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_cols, Mapping):
        items = [(str(k), v) for k, v in raw_cols.items()]
    else:
        for e in raw_cols:
            if not isinstance(e, Mapping) or "name" not in e:
                raise AuthoringError(f"column entry {e!r} needs a 'name'")
            items.append((str(e["name"]), e))
    columns: list[dict[str, Any]] = []
    names: list[str] = []
    for name, entry in items:
        if name in names:
            raise AuthoringError(f"column {name!r} is declared twice")
        if name.startswith("__"):
            raise AuthoringError(f"column {name!r}: names starting with '__' are reserved")
        columns.append(_column_entry(name, entry))
        names.append(name)
    by_name = {c["name"]: c for c in columns}
    for col, r in dict(spec.get("missing") or {}).items():
        if col not in by_name:
            raise AuthoringError(f"missing: unknown column {col!r}")
        if by_name[col]["type"] == "identifier":
            raise AuthoringError(f"missing: identifier {col!r} cannot have missing values")
        by_name[col]["missing"] = _rate(r, f"missing[{col!r}]")

    derived: list[dict[str, Any]] = []
    raw_der = spec.get("derived") or []
    if isinstance(raw_der, Mapping):
        raw_der = [{"column": k, "expression": v} for k, v in raw_der.items()]
    for d in raw_der:
        col, expr = str(d["column"]), str(d["expression"])
        if col in by_name or col in [x["column"] for x in derived]:
            raise AuthoringError(f"derived column {col!r} clashes with another column")
        entry = {"column": col, "expression": expr,
                 "dtype": str(d.get("dtype", "Float64")),
                 "logical_type": str(d.get("logical_type", "continuous"))}
        if d.get("decimals") is not None:
            dec = d["decimals"]
            if isinstance(dec, bool) or not isinstance(dec, int) or dec < 0:
                raise AuthoringError(f"derived column {col!r}: decimals must be a whole "
                                     f"number >= 0, got {dec!r}")
            entry["decimals"] = dec
        derived.append(entry)

    features = {c["name"] for c in columns if c["type"] != "identifier"}
    corrs: list[dict[str, Any]] = []
    seen: dict[frozenset[str], float] = {}
    for c in spec.get("correlations") or []:
        if isinstance(c, Mapping):
            a, b = (str(x) for x in c["columns"])
            rho, method = c["rho"], str(c.get("method", "spearman"))
        else:
            a, b, rho = c[0], c[1], c[2]
            method = str(c[3]) if len(c) > 3 else "spearman"
            a, b = str(a), str(b)
        for x in (a, b):
            if x not in features:
                raise AuthoringError(f"correlation ({a}, {b}): {x!r} is not a modeled column")
        if a == b:
            raise AuthoringError(f"correlation ({a}, {b}): a column cannot be correlated with "
                                 f"itself")
        if method not in CORR_METHODS:
            raise AuthoringError(f"correlation ({a}, {b}): method must be one of {CORR_METHODS}")
        r = _num(rho, f"correlation ({a}, {b})")
        if not -1.0 < r < 1.0:
            raise AuthoringError(f"correlation ({a}, {b}) = {r}: must lie strictly inside "
                                 f"(-1, 1)")
        key = frozenset((a, b))
        if key in seen and seen[key] != r:
            raise AuthoringError(f"correlation ({a}, {b}) is given twice with different values "
                                 f"({seen[key]} and {r})")
        seen[key] = r
        corrs.append({"columns": [a, b], "rho": r, "method": method})

    constraints: list[dict[str, Any]] = []
    for i, c in enumerate(spec.get("constraints") or []):
        if isinstance(c, str):
            constraints.append({"id": f"user_{i + 1}", "expression": c})
        else:
            d = dict(c)
            d.setdefault("id", f"user_{i + 1}")
            constraints.append({k: (str(v) if k in ("id", "expression") else v)
                                for k, v in d.items()})
    out: dict[str, Any] = {"name": str(spec.get("name", "authored")), "columns": columns,
                           "correlations": corrs, "constraints": constraints,
                           "derived": derived}
    if spec.get("description"):
        out["description"] = str(spec["description"])
    return out


# ---------------------------------------------------------------------------------------------
# compilation
# ---------------------------------------------------------------------------------------------


def _schema_and_marginal(c: dict[str, Any]) -> tuple[ColumnSchema, MarginalModel | None,
                                                     ModelSpec | None]:
    from ectype.models.marginals import CategoricalMarginal

    name, kind = c["name"], c["type"]
    rate = float(c.get("missing", 0.0))
    common = {"name": name, "nullable": rate > 0, "null_fraction": rate, "overridden": True,
              "notes": ["schema-driven (authored)"]}
    if kind == "numeric":
        reg_kind, _, _, _, discrete = DISTRIBUTIONS[c["dist"]]
        model = MARGINALS.get(reg_kind)(**c["params"])  # type: ignore[call-arg]
        lt = LogicalType.DISCRETE if discrete else LogicalType.CONTINUOUS
        dtype = c.get("dtype") or ("Int64" if discrete else "Float64")
        lo = float(np.asarray(model.ppf(np.array([1e-9])))[0])
        hi = float(np.asarray(model.ppf(np.array([1 - 1e-9])))[0])
        cs = ColumnSchema(logical_type=lt, physical_dtype=dtype, integer_valued=discrete,
                          decimals=c.get("decimals"), min_value=lo, max_value=hi, **common)
        return cs, model, None
    if kind == "categorical":
        labels = np.asarray(list(c["probs"]), dtype=str)
        model = CategoricalMarginal(labels, np.asarray(list(c["probs"].values())))
        cs = ColumnSchema(logical_type=LogicalType.CATEGORICAL, physical_dtype="String",
                          n_unique=len(labels), **common)
        return cs, model, None
    if kind == "boolean":
        p = float(c["p"])
        model = CategoricalMarginal(np.array(["False", "True"]), np.array([1.0 - p, p]))
        cs = ColumnSchema(logical_type=LogicalType.BOOLEAN, physical_dtype="Boolean",
                          n_unique=2, **common)
        return cs, model, None
    if kind == "datetime":
        from ectype.models.marginals import UniformMarginal

        lo, is_date = _parse_time(c["start"], name)
        hi, _ = _parse_time(c["end"], name)
        model = UniformMarginal(lo=lo, hi=hi)
        cs = ColumnSchema(logical_type=LogicalType.DATETIME,
                          physical_dtype="Date" if is_date else
                          "Datetime(time_unit='us', time_zone=None)",
                          datetime_unit="d" if is_date else "us", is_date=is_date,
                          min_value=lo, max_value=hi, **common)
        return cs, model, None
    # identifier
    if c["kind"] == "int_sequence":
        spec = ModelSpec(kind="int_sequence", params={"start": int(c.get("start_value", 1))})
        cs = ColumnSchema(name=name, logical_type=LogicalType.DISCRETE, role=Role.IDENTIFIER,
                          physical_dtype="Int64", integer_valued=True, overridden=True)
    else:
        spec = ModelSpec(kind="uuid4", params={})
        cs = ColumnSchema(name=name, logical_type=LogicalType.STRING, role=Role.IDENTIFIER,
                          physical_dtype="String", overridden=True)
    return cs, None, spec


def _reference_sample(features: list[ColumnSchema], marginals: dict[str, MarginalModel],
                      n: int, seed: int) -> pl.DataFrame:
    from ectype.io.values import values_to_column

    series = []
    for cs in features:
        m = marginals[cs.name]
        v = np.asarray(m.ppf(stream(seed, "authoring", "reference", cs.name).random(n)),
                       dtype=np.float64)
        k = int(round(cs.null_fraction * n))
        if k:
            idx = stream(seed, "authoring", "nulls", cs.name).permutation(n)[:k]
            v[idx] = np.nan
        labels = getattr(m, "labels", None)
        series.append(values_to_column(v, cs, labels))
    return pl.DataFrame(series)


def _fit_encoder(ref: pl.DataFrame, features: list[ColumnSchema],
                 marginals: dict[str, MarginalModel], policy: Any, seed: int) -> Any:
    from ectype.models.encoding import MixedEncoder

    accepted = inspect.signature(MixedEncoder.fit).parameters
    kwargs: dict[str, Any] = {k: False for k in ("order_categories", "conditional") if k in accepted}
    return MixedEncoder.fit(ref, features, marginals, policy, stream(seed, "authoring",
                                                                     "encoder"), **kwargs)


def _latent_matrix(latent: list[str], corrs: list[dict[str, Any]]) -> np.ndarray:
    from ectype.scenarios.feasibility import spearman_to_latent

    pos = {c: i for i, c in enumerate(latent)}
    r = np.eye(len(latent))
    for c in corrs:
        a, b = c["columns"]
        v = spearman_to_latent(c["rho"]) if c["method"] == "spearman" else float(c["rho"])
        r[pos[a], pos[b]] = r[pos[b], pos[a]] = v
    return r


def _decimals(node: Any, by_name: Mapping[str, ColumnSchema]) -> int | None:
    """Decimal places of an arithmetic expression's exact result, or ``None`` when they are
    not bounded or not known: a sum or difference has as many as its most precise term, a
    product the sum of its factors' (``price * quantity`` with two and none: two). Division,
    other operators and functions (but ``abs``, ``round``) give ``None``."""
    from decimal import Decimal

    from ectype.fingerprint import expressions as ex

    if isinstance(node, ex.Literal):
        if node.kind == "int":
            return 0
        if node.kind == "float" and isinstance(node.value, float) and math.isfinite(node.value):
            exp = Decimal(repr(node.value)).as_tuple().exponent
            return max(0, -exp) if isinstance(exp, int) else None
        return None
    if isinstance(node, ex.Column):
        col = by_name.get(node.name)
        if col is None or col.logical_type not in (LogicalType.CONTINUOUS, LogicalType.DISCRETE):
            return None
        if col.decimals is not None:
            return int(col.decimals)
        return 0 if col.integer_valued else None
    if isinstance(node, ex.Unary):
        return _decimals(node.operand, by_name) if node.op == "-" else None
    if isinstance(node, ex.Binary) and node.op in ("+", "-", "*"):
        a, b = _decimals(node.left, by_name), _decimals(node.right, by_name)
        if a is None or b is None:
            return None
        return max(a, b) if node.op in ("+", "-") else a + b
    if isinstance(node, ex.Call):
        if node.name == "abs" and len(node.args) == 1:
            return _decimals(node.args[0], by_name)
        if node.name == "round" and len(node.args) == 2                 and isinstance(node.args[1], ex.Literal) and node.args[1].kind == "int":
            return int(cast(int, node.args[1].value))
    return None


#: above this many decimal places a computed column is left as computed
_MAX_DERIVED_DECIMALS = 12


def _rounded(d: Mapping[str, Any], by_name: Mapping[str, ColumnSchema]) -> str:
    """The expression of an authored derived column, rounded to the decimal places its exact
    result has (or to its ``decimals``), so that float arithmetic adds no noise:
    ``price * quantity`` gives 57.93, not 57.92999999999999. Values that are already exact are
    unchanged. A column whose result has no bounded number of decimals (a division), an
    integer result and a non-float column keep the expression as written."""
    from ectype.fingerprint import expressions as ex

    expr = str(d["expression"])
    if not str(d.get("dtype", "Float64")).startswith("Float"):
        return expr
    node = ex.parse(expr)
    if isinstance(node, ex.Call) and node.name == "round":
        return expr                         # rounded as written
    dec = d.get("decimals")
    if dec is None:
        dec = _decimals(node, by_name)
        if dec is None or dec == 0 or dec > _MAX_DERIVED_DECIMALS:
            return expr
    return f"round({expr}, {int(dec)})"


def compile_spec(spec: Mapping[str, Any], *, policy: Any = "standard",
                 n_reference: int = DEFAULT_N_REFERENCE, seed: int = 0,
                 sealed_fraction: float = 0.3) -> Fingerprint:
    """Compile a (normalised or raw) spec into a :class:`Fingerprint`."""
    from ectype.fingerprint import expressions
    from ectype.models.encoding import split_specs
    from ectype.scenarios.mutate import retarget, sample_seed, untargeted

    norm = normalize_spec(spec)
    n_reference = int(n_reference)
    if n_reference < 200:
        raise AuthoringError(f"n_reference must be >= 200, got {n_reference}")
    pol = resolve_policy(policy)
    store = ArrayStore()
    schemas: list[ColumnSchema] = []
    marginals: dict[str, MarginalModel] = {}
    identifiers: dict[str, ModelSpec] = {}
    for c in norm["columns"]:
        cs, model, ident = _schema_and_marginal(c)
        schemas.append(cs)
        if model is not None:
            marginals[cs.name] = model
        if ident is not None:
            identifiers[cs.name] = ident
    for d in norm["derived"]:
        try:
            lt = LogicalType(d["logical_type"])
        except ValueError:
            raise AuthoringError(f"derived column {d['column']!r}: unknown logical type "
                                 f"{d['logical_type']!r}") from None
        schemas.append(ColumnSchema(name=d["column"], logical_type=lt, role=Role.DERIVED,
                                    physical_dtype=d["dtype"], overridden=True,
                                    notes=["schema-driven (authored), derived"]))
    by_name = {c.name: c for c in schemas}
    for d in norm["derived"]:
        try:
            expressions.check(d["expression"], by_name)
        except Exception as exc:  # noqa: BLE001
            raise AuthoringError(f"derived column {d['column']!r}: {exc}") from exc
    constraints = []
    for c in norm["constraints"]:
        try:
            expressions.check(c["expression"], by_name)
        except Exception as exc:  # noqa: BLE001
            raise AuthoringError(f"constraint {c['id']!r}: {exc}") from exc
        constraints.append(ConstraintSpec.model_validate({
            "severity": Severity.HARD, "enforcement": Enforcement.REJECTION, **c}))

    features = [s for s in schemas if s.name in marginals]
    ref = _reference_sample(features, marginals, n_reference, seed)
    encoder = _fit_encoder(ref, features, marginals, pol, seed)
    enc_specs, miss_specs = split_specs(encoder.to_specs(store))
    rates = {c["name"]: float(c.get("missing", 0.0)) for c in norm["columns"]}
    for col, s in list(miss_specs.items()):
        miss_specs[col] = s.model_copy(update={"params": {**s.params, "rate": rates[col]}})

    latent = list(encoder.latent_columns)
    r = _latent_matrix(latent, norm["correlations"])
    if min_eigenvalue(r) < 1e-8:
        stated = {(c["columns"][0], c["columns"][1]): c["rho"] for c in norm["correlations"]}
        raise AuthoringError("contradictory correlation spec: " + explain_not_pd(r, latent,
                                                                                 stated))
    joint = GaussianCopula(latent, r).to_spec(store, "joint")

    cfg = {"mode": "schema_driven", "spec": norm, "policy": pol.model_dump(mode="json"),
           "n_reference": n_reference, "seed": int(seed), "sealed_fraction": sealed_fraction}
    manifest = Manifest(
        dataset=DatasetInfo(name=norm["name"], source_records=n_reference,
                            source_columns=len(schemas),
                            description=norm.get("description") or
                            "schema-driven (authored) fingerprint: no source data; "
                            "source_records is the reference sample size"),
        columns=schemas,
        disclosure_policy=pol,
        targets=TargetsSection(seal_hash="0" * 64, sealed_fraction=sealed_fraction,
                               partition_seed=int(seed)),
        provenance=Provenance(config=cfg,
                              config_hash=hashlib.sha256(canonical_json(cfg)).hexdigest(),
                              fit_seed=int(seed)),
    )
    msec = manifest.model
    msec.marginals = {name: m.to_spec(store, f"marginal.{name}.")
                      for name, m in marginals.items()}
    msec.encodings = enc_specs
    msec.missingness = miss_specs
    msec.joint = joint
    msec.identifiers = identifiers
    msec.derived = [DerivedSpec(column=d["column"],
                                expression=_rounded(d, by_name))
                    for d in norm["derived"]]
    msec.column_order = [s.name for s in schemas]
    manifest.constraints.confirmed = constraints
    draft = untargeted(manifest, store, {"authoring": {"mode": "schema_driven"}})
    try:
        out, _ = retarget(draft, n=n_reference, seed=sample_seed(seed, "authoring"),
                          op="schema_driven")
    except AuthoringError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AuthoringError(f"the authored fingerprint cannot generate data: {exc}") from exc
    return out


def build_from_spec(spec: Mapping[str, Any], **build: Any) -> Fingerprint:
    """Build a fingerprint from a spec dict. Build options (``policy``, ``n_reference``,
    ``seed``, ``sealed_fraction``) come from ``spec["build"]``, overridden by keywords."""
    opts = dict(spec.get("build") or {}) if isinstance(spec, Mapping) else {}
    opts.update(build)
    bad = set(opts) - {"policy", "n_reference", "seed", "sealed_fraction"}
    if bad:
        raise AuthoringError(f"unknown build options {sorted(bad)}")
    return compile_spec({k: v for k, v in spec.items() if k != "build"}, **opts)


__all__ = ["CORR_METHODS", "DISTRIBUTIONS", "AuthoringError", "build_from_spec",
           "compile_spec", "normalize_spec"]
