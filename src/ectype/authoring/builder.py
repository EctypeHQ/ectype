"""Fluent Python builder for schema-driven fingerprints (M27).

::

    fp = (FingerprintBuilder("customers")
          .numeric("income", dist="lognormal", mu=10.5, sigma=0.6)
          .numeric("age", dist="normal", mean=41, sd=12)
          .categorical("segment", probs={"a": 0.5, "b": 0.3, "c": 0.2})
          .boolean("vip", p=0.1)
          .datetime("joined", "2020-01-01", "2024-12-31")
          .correlation("income", "age", 0.4)
          .constraint("age >= 18")
          .derived("income_k", "income / 1000")
          .missing("income", 0.05)
          .build(policy="standard", n_reference=10_000, seed=0))

The builder only records a declarative spec (:meth:`to_spec`); :meth:`build` compiles it with
:func:`ectype.authoring.spec.compile_spec`, so ``build_from_spec(b.to_spec())`` gives
the same fingerprint. See that module for the semantics (correlations are Spearman by default).
"""

from __future__ import annotations

import copy
import datetime as dt
from typing import Any

from ectype.authoring.spec import (
    DEFAULT_N_REFERENCE,
    AuthoringError,
    compile_spec,
    normalize_spec,
)
from ectype.fingerprint.core import Fingerprint


def _when(x: Any) -> Any:
    return x.isoformat() if isinstance(x, dt.date | dt.datetime) else x


class FingerprintBuilder:
    """Accumulates columns, relationships and rules; ``build()`` returns a Fingerprint."""

    def __init__(self, name: str = "authored", *, description: str | None = None) -> None:
        self._spec: dict[str, Any] = {"name": str(name), "columns": [], "correlations": [],
                                      "constraints": [], "derived": [], "missing": {}}
        if description:
            self._spec["description"] = description

    # -- columns -------------------------------------------------------------------------------
    def _add(self, entry: dict[str, Any]) -> FingerprintBuilder:
        if any(c["name"] == entry["name"] for c in self._spec["columns"]):
            raise AuthoringError(f"column {entry['name']!r} is declared twice")
        self._spec["columns"].append(entry)
        normalize_spec(self._spec)          # validate eagerly: errors point at the call
        return self

    def numeric(self, col: str, dist: str = "lognormal", *, decimals: int | None = None,
                dtype: str | None = None, **params: float) -> FingerprintBuilder:
        entry: dict[str, Any] = {"name": col, "type": "numeric", "dist": dist,
                                 "params": dict(params)}
        if decimals is not None:
            entry["decimals"] = decimals
        if dtype is not None:
            entry["dtype"] = dtype
        return self._add(entry)

    def categorical(self, col: str, probs: dict[Any, float]) -> FingerprintBuilder:
        return self._add({"name": col, "type": "categorical",
                          "probs": {str(k): v for k, v in probs.items()}})

    def boolean(self, col: str, p: float) -> FingerprintBuilder:
        return self._add({"name": col, "type": "boolean", "p": p})

    def datetime(self, col: str, start: Any, end: Any) -> FingerprintBuilder:
        return self._add({"name": col, "type": "datetime", "start": _when(start),
                          "end": _when(end)})

    def identifier(self, col: str, kind: str = "int_sequence", *,
                   start: int = 1) -> FingerprintBuilder:
        entry: dict[str, Any] = {"name": col, "type": "identifier", "kind": kind}
        if kind == "int_sequence":
            entry["start_value"] = int(start)
        return self._add(entry)

    # -- relationships and rules -----------------------------------------------------------------
    def correlation(self, a: str, b: str, rho: float, *,
                    method: str = "spearman") -> FingerprintBuilder:
        self._spec["correlations"].append({"columns": [a, b], "rho": rho, "method": method})
        try:
            normalize_spec(self._spec)
        except AuthoringError:
            self._spec["correlations"].pop()
            raise
        return self

    def constraint(self, expr: str, *, id: str | None = None) -> FingerprintBuilder:  # noqa: A002
        entry: dict[str, Any] = {"expression": expr}
        entry["id"] = id or f"user_{len(self._spec['constraints']) + 1}"
        self._spec["constraints"].append(entry)
        return self

    def derived(self, col: str, expr: str, *, dtype: str = "Float64",
                logical_type: str = "continuous") -> FingerprintBuilder:
        self._spec["derived"].append({"column": col, "expression": expr, "dtype": dtype,
                                      "logical_type": logical_type})
        try:
            normalize_spec(self._spec)
        except AuthoringError:
            self._spec["derived"].pop()
            raise
        return self

    def missing(self, col: str, rate: float) -> FingerprintBuilder:
        self._spec["missing"][col] = rate
        try:
            normalize_spec(self._spec)
        except AuthoringError:
            del self._spec["missing"][col]
            raise
        return self

    # -- output ------------------------------------------------------------------------------
    def to_spec(self) -> dict[str, Any]:
        """The declarative spec (a plain dict, accepted by ``build_from_spec``)."""
        return copy.deepcopy(self._spec)

    def build(self, policy: Any = "standard", n_reference: int = DEFAULT_N_REFERENCE,
              seed: int = 0, *, sealed_fraction: float = 0.3) -> Fingerprint:
        return compile_spec(self._spec, policy=policy, n_reference=n_reference, seed=seed,
                            sealed_fraction=sealed_fraction)


__all__ = ["FingerprintBuilder"]
