"""Read a fingerprint into the report's own view model (ADR-0016, sections 2 and 3).

This is the only module of :mod:`ectype.reporting` that knows the fingerprint: manifest field
names, model kinds, array names and diagnostics. Everything else of the report sees a
:class:`~ectype.reporting.view.ReportView`.

* :func:`build_view` takes a loaded :class:`~ectype.fingerprint.core.Fingerprint`, turns its
  manifest into JSON-shaped data and hands it to :func:`view_from_parts`. It never opens the
  sealed targets.
* :func:`view_from_parts` works on dictionaries and lists only and never raises: every read
  goes through helpers that return a default for a missing key or a value of the wrong type,
  each column and each section is read in a guard of its own, and whatever could not be read
  becomes an :class:`~ectype.reporting.view.Unread` record while the rest is still built.
* :data:`KNOWN_KEYS` lists, per level of the manifest, every key the adapter knows (shown or
  deliberately not shown). Any other key is reported as unread, so nothing is dropped
  silently.

Column distributions are rebuilt by the engine's own model code
(:func:`ectype.models.base.marginal_from_spec`) evaluated on an even grid of :data:`GRID`
probabilities; the stored arrays are only a fallback for a model kind the engine does not know.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ectype.reporting import view as v

if TYPE_CHECKING:  # pragma: no cover
    from ectype.fingerprint.core import Fingerprint

# -- caps -------------------------------------------------------------------------------------

GRID = 4000
BINS = 40
MAX_BARS = 12
MAX_ATOMS = 6
ATOM_MIN_SHARE = 0.01
MAX_PAIRS = 40
MATRIX_COLUMNS = 24
MAX_SUGGESTED = 50
MAX_NOT_APPLIED = 30
MAX_NOTES = 8
MAX_TEXT = 600

#: integer-valued columns with at most this many distinct grid values are drawn as bars
MAX_ORDERED_LEVELS = 25
#: quantiles stated for every histogram
QUANTILE_PROBS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
#: label of the bucket the policy pools rare categories into
POOLED_LABEL = "__other__"
#: prefix of the engine's note on a column that looks like personal data
PERSONAL_NOTE = "looks like personal data"

# -- vocabulary this version of the report knows ---------------------------------------------
# (``test_report_schema_coverage.py`` checks these against the engine's own lists)

#: column role -> handling, for roles that decide the handling on their own
ROLE_HANDLING: dict[str, str] = {
    "feature": "modeled",
    "identifier": "identifier",
    "pseudonym": "pseudonym",
    "reference": "reference",
    "constant": "constant",
    "derived": "computed",
    "excluded": "excluded",
}
LOGICAL_TYPES = frozenset({"continuous", "discrete", "boolean", "categorical", "datetime",
                           "string", "text"})
TRANSFORM_KINDS = frozenset({"difference", "identity", "copy"})
ORDERING_METHODS = frozenset({"reflect"})
CALENDAR_METHODS = frozenset({"transport"})
ENTITY_METHODS = frozenset({"lookup"})
SUM_MODES = frozenset({"split", "scale", "sum", "ratio"})
SUM_ROUNDINGS = frozenset({"exact", "independent"})
MEASURES = frozenset({"spearman", "cramers_v", "correlation_ratio"})

#: manifest keys the adapter knows at each tracked level (shown or deliberately not shown)
KNOWN_KEYS: dict[str, frozenset[str]] = {
    "manifest": frozenset({
        "fingerprint_version", "dataset", "columns", "disclosure_policy",
        "disclosure_diagnostics", "model", "constraints", "targets", "diagnostics",
        "provenance",
        "generation",            # generation defaults (seed, chunk size): not shown
        "requires",              # features a reader must know (ADR-0028): not shown
        "temporal", "population", "relational", "extensions",   # listed in extra_sections
    }),
    "dataset": frozenset({"name", "source_records", "source_columns", "description",
                          "grain"}),          # grain: not shown
    "column": frozenset({
        "name", "logical_type", "role", "physical_dtype", "null_fraction", "n_unique",
        "decimals", "min_value", "max_value", "integer_valued", "datetime_unit", "is_date",
        "pattern", "confidence", "overridden", "notes",
        "nullable", "timezone", "bool_labels",          # not shown
    }),
    "disclosure_policy": frozenset({
        "profile", "min_category_support", "quantile_resolution", "tail_clip",
        "rare_cell_min", "significant_digits", "identifiers", "sensitive"}),
    "disclosure_diagnostics": frozenset({
        "smallest_stored_support", "pooled_categories", "warnings", "nn_distance_ratio",
        "max_quantiles_per_row"}),                       # max_quantiles_per_row: not shown
    "model": frozenset({
        "marginals", "encodings", "joint", "constants", "derived", "transforms", "orderings",
        "calendars", "entities", "references", "sums", "coordinates",
        "intraday",                                      # read_intraday (column cards)
        # not shown: how missing values, identifiers, the stand-ins of pooled rows
        # (ADR-0019) and the generation order are produced
        "conditional", "missingness", "identifiers", "stand_ins", "column_order",
        "generation_order",
        # not shown: the list of dates written as whole numbers (ADR-0022); each such column's
        # card shows its type, its pattern (%Y%m%d) and its note
        "date_numbers",
    }),
    "constraints": frozenset({"confirmed", "suggested"}),
    "provenance": frozenset({
        "created_at", "engine_version", "fit_seed", "lineage",
        "dependencies", "config", "config_hash"}),      # not shown
    "diagnostics": frozenset({
        "calendars", "copies", "entities", "functions", "structure", "sums", "coordinates",
        "intraday",                                      # not shown (ADR-0018)
        "temporal",                                      # suggested panels and series
        "ratios",            # not shown: each ratio is in model.sums, on its column's card
        "budget",            # not shown: the row limit of the fit (ADR-0024); `ectype profile`
                             # and `ectype inspect` print its notes
        "quality",           # read_quality (ADR-0027), when written to the manifest
        "privacy_unit",      # read_privacy: what the minimum support counts (ADR-0029)
        # written by mutate and merge; the page says how the fingerprint was made (lineage)
        # and does not show their detail
        "targets_source", "merge_dropped_constraints", "merge_scoped_constraints",
        "merge_transforms", "merge_component_shares"}),
    "container_diagnostics": frozenset({
        "associations", "excluded_columns", "pseudonymised_columns",
        "joint",                                         # read_joint_diagnostics
        "marginal_selection",                            # not shown
        "quality",                                       # read_quality (ADR-0027)
        "scenario"}),                                    # mutate's own report: not shown
}

#: association strength from which columns count as carrying the same information, and the
#: weakest pair a group of such columns may contain
NEAR_IDENTICAL = 0.98
GROUP_FLOOR = 0.95
SYMMETRIC_MEASURES = frozenset({"spearman", "cramers_v"})

_EXTRA_SECTIONS = ("temporal", "population", "relational")
#: units and methods of a time-of-day spec this report can describe (ADR-0018)
INTRADAY_UNITS = frozenset({"us", "hhmm"})
INTRADAY_METHODS = frozenset({"transport"})
_NOT_SELECTED_KINDS = (("structure", "ordering"), ("functions", "computed"), ("sums", "sum"),
                       ("entities", "entity"), ("calendars", "weekly"), ("copies", "copy"),
                       ("temporal", "time shape"))


# -- small, total readers ---------------------------------------------------------------------


def _d(x: Any) -> Mapping[str, Any]:
    if type(x) is dict:
        return x
    return x if isinstance(x, Mapping) else {}


def _l(x: Any) -> list[Any]:
    return list(x) if isinstance(x, (list, tuple)) else []


def _get(m: Any, key: str, default: Any = None) -> Any:
    if type(m) is dict:
        return m.get(key, default)
    if isinstance(m, Mapping):
        try:
            return m.get(key, default)
        except Exception:
            return default
    return default


def _s(x: Any, default: str = "") -> str:
    """A string as stored; numbers are written as text, anything else gives ``default``."""
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float) and math.isfinite(x):
        return repr(x)
    return default


def _os(x: Any) -> str | None:
    out = _s(x)
    return out if out else None


def _num(x: Any) -> float | None:
    if type(x) is float:
        return x if math.isfinite(x) else None
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        return None
    try:
        f = float(x)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _int(x: Any) -> int | None:
    f = _num(x)
    if f is None or abs(f) > 2 ** 62:
        return None
    return int(f) if float(int(f)) == f else None


def _strs(x: Any) -> list[str]:
    return [s for s in (_s(i) for i in _l(x)) if s]


def _text(x: Any) -> str:
    """A string capped at :data:`MAX_TEXT` characters (cut ones end with an ellipsis)."""
    s = _s(x)
    return s if len(s) <= MAX_TEXT else s[: MAX_TEXT - 1] + "…"


def _value_text(x: Any) -> str | None:
    if x is None:
        return None
    if isinstance(x, (str, int, float, bool)):
        return _text(_s(x, str(x)))
    import json

    try:
        return _text(json.dumps(x, sort_keys=True, default=str))
    except Exception:
        return _text(repr(x))


def _kind_of(x: Any) -> str:
    return type(x).__name__ if x is not None else "null"


def _entries(x: Any) -> int | None:
    return len(x) if isinstance(x, (list, tuple, dict, Mapping)) else None


def _array(arrays: Mapping[str, Any], ref: Any) -> np.ndarray | None:
    if not isinstance(ref, str):
        return None
    a = _get(arrays, ref)
    if a is None:
        return None
    try:
        return np.asarray(a)
    except Exception:
        return None


def _num_array(arrays: Mapping[str, Any], ref: Any) -> np.ndarray | None:
    a = _array(arrays, ref)
    if a is None:
        return None
    try:
        out = np.asarray(a, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    return out


def _version(x: Any) -> tuple[int, int, int] | None:
    parts = _s(x).split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    return int(parts[0]), int(parts[1]), int(parts[2])


def _err(e: BaseException) -> str:
    return _text(f"{type(e).__name__}: {e}")


def _finite_or_none(x: float) -> float | None:
    return x if math.isfinite(x) else None


# -- public API -------------------------------------------------------------------------------


def build_view(fp: Fingerprint, *, load_warnings: Sequence[str] = ()) -> v.ReportView:
    """The view of a loaded fingerprint. Never opens the sealed targets."""
    problems: list[v.Unread] = []

    def take(where: str, fn: Callable[[], Any], default: Any) -> Any:
        try:
            return fn()
        except Exception as e:
            problems.append(v.Unread(where=where, what="could not be read", reason=_err(e)))
            return default

    manifest = take("manifest", lambda: fp.manifest.model_dump(mode="json"), {})
    arrays = take("arrays", lambda: fp.arrays.as_dict(), {})
    diagnostics = take("diagnostics", lambda: dict(fp.diagnostics), {})
    calibration = take("targets.calibration",
                       lambda: [t.model_dump(mode="json") for t in fp.calibration.targets], [])
    content_id = take("content_id", lambda: str(fp.content_hash())[:12], "")
    out = view_from_parts(manifest, arrays, diagnostics=diagnostics, calibration=calibration,
                          content_id=content_id, load_warnings=load_warnings)
    out.unread[:0] = problems
    return out


def load_view(path: str | os.PathLike[str]) -> v.ReportView:
    """Load a ``.dfp`` and build its view. The warnings the engine gives while loading (fields
    of a newer minor format it ignored) become unread records; errors propagate."""
    from ectype.fingerprint.core import Fingerprint

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fp = Fingerprint.load(path)
    texts = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    return build_view(fp, load_warnings=texts)


def view_from_parts(manifest: Any, arrays: Mapping[str, Any] | None = None, *,
                    diagnostics: Mapping[str, Any] | None = None,
                    calibration: Sequence[Mapping[str, Any]] | None = None,
                    content_id: str = "", load_warnings: Sequence[str] = ()) -> v.ReportView:
    """The view of a fingerprint given as JSON-shaped parts. Never raises."""
    try:
        b = _Builder(manifest, arrays, diagnostics, calibration, content_id, load_warnings)
        b.build()
        out = b.view
    except Exception as e:   # pragma: no cover - every section has its own guard
        out = v.ReportView(unread=[v.Unread(where="manifest", what="could not be read",
                                            reason=_err(e))])
    try:
        _scrub(out)
    except Exception:        # pragma: no cover
        pass
    return out


# -- the builder ------------------------------------------------------------------------------


class _Builder:
    def __init__(self, manifest: Any, arrays: Any, diagnostics: Any, calibration: Any,
                 content_id: Any, load_warnings: Any) -> None:
        self.view = v.ReportView()
        self.raw = manifest
        self.m: Mapping[str, Any] = _d(manifest)
        self.arrays: Mapping[str, Any] = _d(arrays)
        self.cdiag: Mapping[str, Any] = _d(diagnostics)
        self.calibration: list[Any] = _l(calibration)
        self.content_id = _s(content_id)
        self.load_warnings = [_s(w, repr(w)) for w in _l(load_warnings)] \
            if not isinstance(load_warnings, str) else [load_warnings]
        self.model: Mapping[str, Any] = {}
        self.marginals: Mapping[str, Any] = {}
        self.columns: list[Mapping[str, Any]] = []
        self.by_name: dict[str, Mapping[str, Any]] = {}
        self.mdiag: Mapping[str, Any] = {}
        self.policy: Mapping[str, Any] = {}
        self.pooled: Mapping[str, Any] = {}
        self.derived: dict[str, Mapping[str, Any]] = {}
        self.differences: dict[str, tuple[int, Mapping[str, Any]]] = {}
        self.identities: dict[str, tuple[int, Mapping[str, Any]]] = {}
        self.split_parts: dict[str, tuple[Mapping[str, Any], int]] = {}
        self.sum_totals: dict[str, Mapping[str, Any]] = {}
        self.places: dict[str, tuple[str, Mapping[str, Any]]] = {}
        #: the member of a ``ratio`` sum (ADR-0023): its base times a hidden ratio
        self.ratio_parts: dict[str, Mapping[str, Any]] = {}
        self.fn_applied: dict[str, Mapping[str, Any]] = {}
        #: near-copies (``copy`` transforms, ADR-0021) by target, and the copy records of the
        #: diagnostics (computed copies and near-copies) by column
        self.copies: dict[str, tuple[int, Mapping[str, Any]]] = {}
        self.copy_applied: dict[str, Mapping[str, Any]] = {}
        self.pseudonyms: Mapping[str, Any] = {}
        self.unread = self.view.unread
        self._models: dict[str, Any] = {}

    # -- guards -------------------------------------------------------------------------------
    def guard(self, where: str, fn: Callable[[], Any], column: str | None = None) -> Any:
        try:
            return fn()
        except Exception as e:
            self.unread.append(v.Unread(where=where, what="could not be read", reason=_err(e),
                                        column=column))
            return None

    def expect_dict(self, where: str, value: Any) -> Mapping[str, Any]:
        if value is None or isinstance(value, Mapping):
            return _d(value)
        self.unread.append(v.Unread(where=where, what="unexpected value",
                                    reason=f"expected an object, found {_kind_of(value)}",
                                    entries=_entries(value)))
        return {}

    def expect_list(self, where: str, value: Any) -> list[Any]:
        if value is None or isinstance(value, (list, tuple)):
            return _l(value)
        self.unread.append(v.Unread(where=where, what="unexpected value",
                                    reason=f"expected a list, found {_kind_of(value)}",
                                    entries=_entries(value)))
        return []

    def unknown_keys(self, level: str, where: str, obj: Any,
                     sink: list[v.Unread] | None = None, column: str | None = None) -> None:
        if not isinstance(obj, Mapping):
            return
        known = KNOWN_KEYS[level]
        for key in obj:
            if key in known:
                continue
            name = _s(key, repr(key))
            (self.unread if sink is None else sink).append(v.Unread(
                where=f"{where}.{name}" if where else name, what="unknown section",
                entries=_entries(obj[key]), column=column))

    # -- whole --------------------------------------------------------------------------------
    def build(self) -> None:
        if not isinstance(self.raw, Mapping):
            self.unread.append(v.Unread(where="manifest", what="unexpected value",
                                        reason=f"expected an object, found "
                                               f"{_kind_of(self.raw)}",
                                        entries=_entries(self.raw)))
        for text in self.load_warnings:
            self.unread.append(v.Unread(where="manifest",
                                        what="fields ignored by the engine while loading",
                                        reason=_text(text)))
        self.guard("manifest", self.index)
        self.guard("manifest", self.read_unknown_sections)
        self.guard("overview", self.read_overview)
        self.guard("columns", self.read_columns)
        self.guard("relationships", self.read_relationships)
        self.guard("structure", self.read_structure)
        self.guard("privacy", self.read_privacy)
        self.guard("quality", self.read_quality)

    def index(self) -> None:
        m = self.m
        self.model = self.expect_dict("model", _get(m, "model"))
        self.marginals = self.expect_dict("model.marginals", _get(self.model, "marginals"))
        cols = self.expect_list("columns", _get(m, "columns"))
        for i, c in enumerate(cols):
            if isinstance(c, Mapping):
                self.columns.append(c)
            else:
                self.unread.append(v.Unread(where=f"columns[{i}]", what="unexpected value",
                                            reason=f"expected an object, found {_kind_of(c)}",
                                            entries=_entries(c)))
        for c in self.columns:
            name = _s(_get(c, "name"))
            if name and name not in self.by_name:
                self.by_name[name] = c
        self.mdiag = self.expect_dict("diagnostics", _get(m, "diagnostics"))
        self.policy = self.expect_dict("disclosure_policy", _get(m, "disclosure_policy"))
        dd = self.expect_dict("disclosure_diagnostics", _get(m, "disclosure_diagnostics"))
        self.pooled = _d(_get(dd, "pooled_categories"))
        self.pseudonyms = _d(_get(self.cdiag, "pseudonymised_columns"))
        for d in _l(_get(self.model, "derived")):
            col = _s(_get(d, "column"))
            if col and col not in self.derived:
                self.derived[col] = _d(d)
        for i, t in enumerate(_l(_get(self.model, "transforms"))):
            kind, target = _s(_get(t, "kind")), _s(_get(t, "target"))
            if not target:
                continue
            if kind == "identity":
                self.identities.setdefault(target, (i, _d(t)))
            elif kind == "copy":
                self.copies.setdefault(target, (i, _d(t)))
            elif kind == "difference" or kind not in TRANSFORM_KINDS:
                self.differences.setdefault(target, (i, _d(t)))
        for s in _l(_get(self.model, "sums")):
            mode = _s(_get(s, "mode"))
            parts = _strs(_get(s, "parts"))
            if mode == "split":
                for j, p in enumerate(parts):
                    self.split_parts.setdefault(p, (_d(s), j))
            elif mode == "sum":
                total = _s(_get(s, "total"))
                if total:
                    self.sum_totals.setdefault(total, _d(s))
            elif mode == "ratio":
                for p in parts:
                    self.ratio_parts.setdefault(p, _d(s))
        for x in _l(_get(self.model, "coordinates")):
            a, b = _s(_get(x, "latitude")), _s(_get(x, "longitude"))
            if a and b:
                self.places.setdefault(a, (b, _d(x)))
                self.places.setdefault(b, (a, _d(x)))
        for rec in _l(_get(_d(_get(self.mdiag, "functions")), "applied")):
            col = _s(_get(rec, "column"))
            if col:
                self.fn_applied.setdefault(col, _d(rec))
        for rec in _l(_get(_d(_get(self.mdiag, "copies")), "applied")):
            col = _s(_get(rec, "column"))
            if col:
                self.copy_applied.setdefault(col, _d(rec))

    def read_unknown_sections(self) -> None:
        m = self.m
        self.unknown_keys("manifest", "", m)
        for level, key in (("dataset", "dataset"), ("disclosure_diagnostics",
                                                     "disclosure_diagnostics"),
                           ("model", "model"), ("constraints", "constraints"),
                           ("provenance", "provenance"), ("diagnostics", "diagnostics")):
            self.unknown_keys(level, key, _get(m, key))
        self.unknown_keys("container_diagnostics", "fingerprint diagnostics", self.cdiag)
        ext = _get(m, "extensions")
        if isinstance(ext, Mapping) and ext:
            self.view.extra_sections.append("extensions")
        elif ext not in (None, {}) and not isinstance(ext, Mapping):
            self.unread.append(v.Unread(where="extensions", what="unexpected value",
                                        reason=f"expected an object, found {_kind_of(ext)}"))
        for name in _EXTRA_SECTIONS:
            sec = _get(m, name)
            if sec is None:
                continue
            if name == "temporal" and _s(_get(sec, "kind")) == "panel":
                # a panel section is described in the Structure part (ADR-0026): the fit
                # writes its description; a section of an engine before 0.2 has none
                lines = [_text(x) for x in _l(_get(sec, "description")) if _text(x)]
                self.view.structure.panel = lines or [
                    "Panel model of an engine before 0.2 (section format 1): raw scale, "
                    "generated with the generation guards of this engine."]
                continue
            self.view.extra_sections.append(name)

    # -- overview -----------------------------------------------------------------------------
    def read_overview(self) -> None:
        from ectype._version import FORMAT_VERSION, __version__

        m, o = self.m, self.view.overview
        ds = self.expect_dict("dataset", _get(m, "dataset"))
        prov = self.expect_dict("provenance", _get(m, "provenance"))
        targets = _d(_get(m, "targets"))
        o.name = _text(_get(ds, "name"))
        o.description = _text(_get(ds, "description"))
        o.rows = _int(_get(ds, "source_records"))
        o.columns = _int(_get(ds, "source_columns"))
        o.format_version = _s(_get(m, "fingerprint_version"))
        o.engine_version = _s(_get(prov, "engine_version"))
        o.created = _s(_get(prov, "created_at"))
        o.content_id = self.content_id
        o.policy = _s(_get(self.policy, "profile"))
        o.fit_seed = _int(_get(prov, "fit_seed"))
        for op in _l(_get(prov, "lineage"))[:MAX_NOTES * 4]:
            o.lineage.append(_lineage_text(op))
        o.targets_calibration = _int(_get(targets, "n_calibration"))
        o.targets_sealed = _int(_get(targets, "n_sealed"))
        o.reader_format = FORMAT_VERSION
        o.reader_engine = __version__
        mine, theirs = _version(FORMAT_VERSION), _version(o.format_version)
        if mine is not None and theirs is not None:
            o.older_format = theirs < mine
            o.newer_format = theirs > mine

    # -- columns ------------------------------------------------------------------------------
    def read_columns(self) -> None:
        cols = _l(_get(self.m, "columns"))
        known = {id(c) for c in self.columns}
        for i, c in enumerate(cols):
            if id(c) not in known:
                continue
            name = _s(_get(c, "name"))
            cv = v.ColumnView(name=name, index=i)
            self.view.columns.append(cv)
            try:
                self.read_column(cv, c)
            except Exception as e:
                cv.unread.append(v.Unread(where=f"columns.{name or i}",
                                          what="could not be read", reason=_err(e),
                                          column=name or None))
        listed = set(self.by_name)
        hidden = {lat for _, t in [*self.differences.values(), *self.copies.values()]
                  for lat in [_s(_get(_d(_get(t, "params")), "latent"))] if lat}
        for s in _l(_get(self.model, "sums")):
            hidden.update(_strs(_get(s, "latents")))
        for x in _l(_get(self.model, "coordinates")):
            hidden.add(_s(_get(x, "latent")))          # the place of a pair (ADR-0017)
        for key in self.marginals:
            name = _s(key, repr(key))
            if name not in listed and name not in hidden:
                self.unread.append(v.Unread(where=f"model.marginals.{name}",
                                            what="model of a column the manifest does not list",
                                            column=name))

    def read_column(self, cv: v.ColumnView, c: Mapping[str, Any]) -> None:
        name = cv.name
        where = f"columns.{name or cv.index}"
        self.unknown_keys("column", where, c, sink=cv.unread, column=name or None)
        cv.logical_type = _s(_get(c, "logical_type"))
        cv.role = _s(_get(c, "role"))
        cv.dtype = _s(_get(c, "physical_dtype"))
        cv.missing = _num(_get(c, "null_fraction"))
        cv.distinct = _int(_get(c, "n_unique"))
        cv.low = _num(_get(c, "min_value"))
        cv.high = _num(_get(c, "max_value"))
        cv.unit = _s(_get(c, "datetime_unit"))
        cv.is_date = _get(c, "is_date") is True
        cv.integer = _get(c, "integer_valued") is True
        cv.decimals = _int(_get(c, "decimals"))
        cv.pattern = _os(_get(c, "pattern"))
        cv.confidence = _num(_get(c, "confidence"))
        cv.overridden = _get(c, "overridden") is True
        notes = _strs(_get(c, "notes"))
        cv.notes = [_text(n) for n in notes[:MAX_NOTES]]
        cv.personal = any(n.startswith(PERSONAL_NOTE) for n in notes)
        if cv.logical_type not in LOGICAL_TYPES:
            cv.unread.append(v.Unread(where=f"{where}.logical_type",
                                      what=f"unknown logical type '{cv.logical_type}'",
                                      column=name))
        enc = _d(_get(_d(_get(self.model, "encodings")), name))
        cond = _get(_d(_get(enc, "params")), "conditional")
        cv.conditional_on = _os(_get(cond, "parent"))

        spec = _get(self.marginals, name)
        if spec is not None and not isinstance(spec, Mapping):
            cv.unread.append(v.Unread(where=f"model.marginals.{name}", what="unexpected value",
                                      reason=f"expected an object, found {_kind_of(spec)}",
                                      column=name))
            spec = None
        if spec is not None:
            cv.model_kind = _s(_get(spec, "kind")) or None
            slab = _get(_d(_get(spec, "params")), "slab")
            cv.slab_kind = _os(_get(slab, "kind"))

        role = cv.role
        handling = ROLE_HANDLING.get(role)
        if handling is None:
            cv.unread.append(v.Unread(where=f"{where}.role", what=f"unknown role '{role}'",
                                      column=name))
        if role == "identifier":
            cv.handling = "identifier"
            return
        if role == "constant":
            cv.handling = "constant"
            consts = _d(_get(self.model, "constants"))
            cv.constant = _value_text(consts.get(name)) if name in consts else None
            return
        if role == "excluded":
            cv.handling = "excluded"
            return
        if role == "pseudonym":
            cv.handling = "pseudonym"
            cv.stand_in_style = _os(_get(_get(self.pseudonyms, name), "token_style"))
            self.draw(cv, spec, f"model.marginals.{name}")
            if cv.levels is not None:
                cv.levels.stand_ins = True
            return
        if role == "reference":
            cv.handling = "reference"
            self.draw(cv, spec, f"model.marginals.{name}")
            if cv.histogram is not None or cv.levels is not None:
                cv.chart_of = "group sizes"
            return
        if name in self.derived:
            d = self.derived[name]
            cv.handling = "computed"
            cv.formula = _text(_get(d, "expression"))
            cv.inputs = self.derived_inputs(name, _s(_get(d, "expression")))
            return
        if name in self.copies:
            _, t = self.copies[name]
            cv.handling = "computed"
            cv.inputs = _strs(_get(t, "inputs"))
            cv.formula = _text(self.copy_text(name, t))
            return
        if name in self.differences:
            i, t = self.differences[name]
            self.offset(cv, i, t)
            return
        if name in self.identities:
            i, t = self.identities[name]
            cv.handling = "computed"
            inputs = _strs(_get(t, "inputs"))
            cv.inputs = inputs
            cv.formula = _text(_identity_text(name, inputs, _d(_get(t, "params"))))
            return
        if name in self.split_parts:
            s, j = self.split_parts[name]
            self.share(cv, s, j)
            return
        if name in self.places:
            other, x = self.places[name]
            cv.handling = "computed"
            cv.inputs = [other]
            cv.formula = _text(f"one place with {other} (ADR-0017): a point drawn inside a "
                               f"cell of the source's points")
            return
        if name in self.ratio_parts:
            s = self.ratio_parts[name]
            cv.handling = "computed"
            cv.inputs = [_s(_get(s, "total"))]
            cv.formula = _text(f"{name} = {_s(_get(s, 'total'))} * its ratio, a hidden column "
                               f"modeled in its place (ADR-0023, replicate weights)")
            return
        if name in self.sum_totals:
            s = self.sum_totals[name]
            cv.handling = "total"
            cv.inputs = _strs(_get(s, "parts"))
            cv.formula = _text(_sum_text(s))
            return
        if spec is not None:
            cv.handling = "modeled" if handling is not None else "unknown"
            self.draw(cv, spec, f"model.marginals.{name}")
            return
        cv.handling = "unknown"
        if handling is not None:
            cv.unread.append(v.Unread(where=f"columns.{name}",
                                      what="column with no model and no known arrangement",
                                      column=name))

    def copy_text(self, name: str, t: Mapping[str, Any]) -> str:
        """``"current equals amount on 97.0% of rows; modeled where it differs"``."""
        inputs = _strs(_get(t, "inputs"))
        params = _d(_get(t, "params"))
        f = inputs[0] if inputs else "?"
        scale = _get(params, "scale")
        if scale is not None and _num(scale) not in (None, 1.0):
            f = f"{f} * {scale}"
        if _get(params, "decimals") is not None:
            f = f"round({f}, {_int(_get(params, 'decimals'))})"
        share = _num(_get(self.copy_applied.get(name), "agreement"))
        on = f" on {share:.1%} of rows" if share is not None else " on most rows"
        return f"{name} equals {f}{on}; modeled where it differs (a near-copy)"

    def derived_inputs(self, name: str, expression: str) -> list[str]:
        rec = self.fn_applied.get(name)
        found = _columns_in(expression, self.by_name)
        base = _s(_get(rec, "base")) if rec is not None else ""
        if base and (base in found or not found):
            return [base, *[f for f in found if f != base]]
        return found

    def offset(self, cv: v.ColumnView, i: int, t: Mapping[str, Any]) -> None:
        name = cv.name
        kind = _s(_get(t, "kind"))
        params = _d(_get(t, "params"))
        inputs = _strs(_get(t, "inputs"))
        cv.inputs = inputs
        if kind != "difference":
            cv.handling = "unknown"
            cv.formula = _text(f"{name} = {kind}({', '.join(inputs)})")
            return          # the unread record is written with the structure (read_transforms)
        cv.handling = "offset"
        sign = _int(_get(params, "sign"))
        cv.gap_sign = -1 if sign == -1 else 1
        base = inputs[0] if inputs else "?"
        cv.formula = _text(f"{name} = {base} {'-' if cv.gap_sign < 0 else '+'} gap")
        latent = _s(_get(params, "latent"))
        spec = _get(self.marginals, latent) if latent else None
        hist = self.gap_histogram(t, f"model.marginals.{latent}", cv)
        if hist is not None:
            cv.histogram = hist
            cv.chart_of = "gap"
        elif spec is None:
            cv.chart_note = "No chart: the model of the gap is not in the fingerprint."
        else:
            cv.chart_note = "No chart: the model of the gap could not be drawn."
        if isinstance(spec, Mapping):
            cv.model_kind = _s(_get(spec, "kind")) or None
            cv.slab_kind = _os(_get(_get(_d(_get(spec, "params")), "slab"), "kind"))

    def gap_histogram(self, t: Mapping[str, Any], where: str,
                      cv: v.ColumnView | None) -> v.Histogram | None:
        params = _d(_get(t, "params"))
        latent = _s(_get(params, "latent"))
        spec = _get(self.marginals, latent) if latent else None
        if not isinstance(spec, Mapping):
            return None
        target = self.by_name.get(_s(_get(t, "target")), {})
        is_time = _s(_get(target, "logical_type")) == "datetime"
        axis = "duration" if is_time else "number"
        unit = _s(_get(params, "unit")) if is_time else ""
        integer = _s(_get(params, "latent_type")) == "discrete"
        dec = _int(_get(params, "decimals"))
        sink = cv.unread if cv is not None else self.unread
        drawn = self.distribution(spec, where, sink, cv.name if cv else None, axis=axis,
                                  unit=unit, integer=integer, decimals=dec, column=None,
                                  allow_levels=False)
        if isinstance(drawn, v.Histogram):
            return drawn
        return None

    def share(self, cv: v.ColumnView, s: Mapping[str, Any], j: int) -> None:
        cv.handling = "share"
        total = _s(_get(s, "total"))
        total_text = total or _s(_get(s, "constant"), "?")
        cv.inputs = [total] if total else []
        parts = _strs(_get(s, "parts"))
        latents = _strs(_get(s, "latents"))
        latent = latents[j] if j < len(latents) else ""
        spec = _get(self.marginals, latent) if latent else None
        if isinstance(spec, Mapping):
            cv.model_kind = _s(_get(spec, "kind")) or None
            cv.formula = _text(f"{cv.name} = {total_text} × its modeled share")
            drawn = self.distribution(spec, f"model.marginals.{latent}", cv.unread, cv.name,
                                      axis="share", unit="", integer=False, decimals=None,
                                      column=None, allow_levels=False)
            if isinstance(drawn, v.Histogram):
                cv.histogram = drawn
                cv.chart_of = "share"
            else:
                cv.chart_note = "No chart: the model of the share could not be drawn."
            return
        if len(parts) <= 1:
            cv.formula = _text(f"{cv.name} = {total_text}")
        else:
            others = [p for p in parts if p != cv.name]
            cv.formula = _text(f"{cv.name} = {total_text} - " + " - ".join(others))

    # -- distributions ------------------------------------------------------------------------
    def draw(self, cv: v.ColumnView, spec: Any, where: str) -> None:
        if not isinstance(spec, Mapping):
            cv.chart_note = "No chart: the fingerprint holds no model of this column."
            if cv.handling in ("modeled", "pseudonym", "reference"):
                cv.unread.append(v.Unread(where=where, what="no model for a modeled column",
                                          column=cv.name))
            return
        is_time = cv.logical_type == "datetime"
        drawn = self.distribution(
            spec, where, cv.unread, cv.name, axis="date" if is_time else "number",
            unit=cv.unit if is_time else "", integer=cv.integer or cv.logical_type == "discrete"
            or cv.is_date, decimals=cv.decimals, column=cv, allow_levels=True)
        if isinstance(drawn, v.Histogram):
            cv.histogram = drawn
        elif isinstance(drawn, v.Levels):
            cv.levels = drawn
            if cv.name in self.pooled:
                drawn.n_pooled = _int(self.pooled.get(cv.name))
        elif isinstance(drawn, str):
            cv.chart_note = drawn

    def distribution(self, spec: Mapping[str, Any], where: str, sink: list[v.Unread],
                     column_name: str | None, *, axis: str, unit: str, integer: bool,
                     decimals: int | None, column: v.ColumnView | None,
                     allow_levels: bool) -> v.Histogram | v.Levels | str | None:
        """A histogram or levels for one model spec, or a sentence saying why there is none.

        Notes (``chart_note``) set by a fallback are written to ``column`` when given."""
        kind = _s(_get(spec, "kind"))
        params = _d(_get(spec, "params"))
        refs = _d(_get(spec, "arrays"))
        model = None
        error: BaseException | None = None
        known = self.kind_known(kind)
        if known is False:
            sink.append(v.Unread(where=where, what=f"unknown model kind '{kind}'",
                                 column=column_name))
        model, grid, error, key = self.evaluate(kind, params, refs)
        if model is not None and error is None:
            chart_key = None if key is None else repr((
                key, axis, unit, integer, decimals, allow_levels,
                None if column is None else (column.low, column.high, column.integer),
                _get(self.policy, "tail_clip"), _get(self.pooled, column_name or "")))
            if chart_key is not None and chart_key in _CHART_CACHE:
                return _copy_chart(_CHART_CACHE[chart_key])
            try:
                labels = getattr(model, "labels", None)
                probs = getattr(model, "probs", None)
                chart: v.Histogram | v.Levels
                if labels is not None and probs is not None:
                    chart = self.levels_from(labels, probs, column_name)
                elif grid is None:
                    raise ValueError("the model has no quantile function")
                else:
                    chart = self.chart_from_grid(grid, model, kind, axis=axis, unit=unit,
                                                 integer=integer, decimals=decimals,
                                                 column=column, allow_levels=allow_levels)
                if chart_key is not None:
                    _CHART_CACHE[chart_key] = _copy_chart(chart)
                    while len(_CHART_CACHE) > _EVAL_CACHE_SIZE:
                        _CHART_CACHE.popitem(last=False)
                return chart
            except Exception as e:
                error = e
        if known is not False and error is not None:
            sink.append(v.Unread(where=where, what=f"model '{kind}' could not be evaluated",
                                 reason=_err(error), column=column_name))
        # fallback: the two array shapes every stored-distribution model has used so far
        why = (f"the model kind '{kind}' is not known to this version" if known is False
               else f"the engine could not evaluate its model ('{kind}')")
        for qn, ln in (("quantiles", "levels"), ("slab.quantiles", "slab.levels")):
            q = _num_array(self.arrays, _get(refs, qn))
            lv = _num_array(self.arrays, _get(refs, ln))
            if q is not None and lv is not None and q.size >= 2 and q.size == lv.size:
                ok = np.isfinite(q) & np.isfinite(lv)
                q, lv = q[ok], lv[ok]
                if q.size >= 2 and np.all(np.diff(lv) >= 0) and np.all(np.diff(q) >= 0):
                    u = (np.arange(GRID) + 0.5) / GRID
                    grid = np.interp(u, lv, q)
                    out = self.chart_from_grid(grid, None, kind, axis=axis, unit=unit,
                                               integer=integer, decimals=decimals,
                                               column=column, allow_levels=allow_levels)
                    note = (f"Drawn from the stored quantiles because {why}; the shape between "
                            f"them is interpolated.")
                    if column is not None:
                        column.chart_note = note
                    return out
        labels = _array(self.arrays, _get(refs, "labels"))
        probs = _num_array(self.arrays, _get(refs, "probs"))
        if labels is not None and probs is not None and labels.size == probs.size > 0:
            out_l = self.levels_from(labels, probs, column_name)
            if column is not None:
                column.chart_note = f"Drawn from the stored frequencies because {why}."
            return out_l
        return f"No chart: {why}, and it holds no stored quantiles or frequencies."

    def kind_known(self, kind: str) -> bool | None:
        try:
            from ectype.models.base import MARGINALS
        except Exception:  # pragma: no cover
            return None
        _register_kinds()
        return kind in MARGINALS

    def evaluate(self, kind: str, params: Mapping[str, Any], refs: Mapping[str, Any]
                 ) -> tuple[Any, np.ndarray | None, BaseException | None, str | None]:
        """The engine's model of a spec and its quantile grid (``None`` for a model with
        labels), or the error that stopped either, and the spec's content key. Cached by
        that key."""
        key = _spec_key(kind, params, refs, self.arrays)
        if key is not None and key in _EVAL_CACHE:
            _EVAL_CACHE.move_to_end(key)
            return (*_EVAL_CACHE[key], key)
        model: Any = None
        grid: np.ndarray | None = None
        error: BaseException | None = None
        try:
            model = self.build_model(kind, params, refs)
            if getattr(model, "labels", None) is None:
                grid = self.grid_of(model)
        except Exception as e:
            error = e
        if key is not None:
            _EVAL_CACHE[key] = (model, grid, error)
            while len(_EVAL_CACHE) > _EVAL_CACHE_SIZE:
                _EVAL_CACHE.popitem(last=False)
        return model, grid, error, key

    def build_model(self, kind: str, params: Mapping[str, Any], refs: Mapping[str, Any]
                    ) -> Any:
        from ectype.fingerprint.core import ArrayStore
        from ectype.fingerprint.schema import ModelSpec
        from ectype.models.base import marginal_from_spec

        _register_kinds()
        spec = ModelSpec(kind=kind, params=dict(params),
                         arrays={str(k): str(r) for k, r in refs.items()})
        store = ArrayStore({r: np.asarray(self.arrays[r]) for r in spec.arrays.values()
                            if r in self.arrays})
        return marginal_from_spec(spec, store)

    def grid_of(self, model: Any) -> np.ndarray:
        u = (np.arange(GRID) + 0.5) / GRID
        with np.errstate(all="ignore"):
            grid = np.asarray(model.ppf(u), dtype=np.float64).ravel()
        if grid.size != GRID:
            raise ValueError(f"ppf returned {grid.size} values for {GRID} probabilities")
        grid = grid[np.isfinite(grid)]
        if grid.size == 0:
            raise ValueError("ppf returned no finite value")
        return np.sort(grid)

    def levels_from(self, labels: Any, probs: Any, column_name: str | None) -> v.Levels:
        labs = [str(x) for x in np.asarray(labels).ravel().tolist()]
        p = np.asarray(probs, dtype=np.float64).ravel()
        p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
        total = float(p.sum())
        if total > 0:
            p = p / total
        pooled = None
        rows: list[tuple[str, float]] = []
        for lab, share in zip(labs, p.tolist()):
            if lab == POOLED_LABEL:
                pooled = (pooled or 0.0) + share
            else:
                rows.append((lab, share))
        order = sorted(range(len(rows)), key=lambda i: (-rows[i][1], i))
        out = v.Levels(n_levels=len(rows))
        for i in order[:MAX_BARS]:
            out.bars.append(v.Level(label=_text(rows[i][0]), share=rows[i][1]))
        rest = order[MAX_BARS:]
        if rest:
            out.bars.append(v.Level(label=f"{len(rest)} more values",
                                    share=float(sum(rows[i][1] for i in rest)), kind="rest",
                                    count=len(rest)))
        if pooled is not None:
            out.bars.append(v.Level(label=POOLED_LABEL, share=pooled, kind="pooled"))
            out.pooled_share = pooled
        if column_name is not None and column_name in self.pooled:
            out.n_pooled = _int(self.pooled.get(column_name))
        return out

    def chart_from_grid(self, grid: np.ndarray, model: Any, kind: str, *, axis: str,
                        unit: str, integer: bool, decimals: int | None,
                        column: v.ColumnView | None, allow_levels: bool
                        ) -> v.Histogram | v.Levels:
        grid = grid[np.isfinite(grid)]
        if grid.size > 1 and not bool(np.all(grid[1:] >= grid[:-1])):
            grid = np.sort(grid)
        n = grid.size
        if n == 0:
            raise ValueError("no finite value to draw")
        is_int = bool(integer and np.all(grid == np.round(grid)))
        values, counts = np.unique(grid, return_counts=True)
        if allow_levels and axis == "number" and is_int and values.size <= MAX_ORDERED_LEVELS:
            out = v.Levels(ordered=True, n_levels=int(values.size))
            for val, cnt in zip(values.tolist(), counts.tolist()):
                out.bars.append(v.Level(label=_number_label(val), share=cnt / n))
            return out
        h = v.Histogram(axis=axis, unit=unit)
        # point masses
        atoms: list[tuple[float, float]] = []
        mixed_atoms = getattr(model, "atoms", None) if model is not None else None
        if kind == "mixed" and mixed_atoms is not None:
            a = np.asarray(mixed_atoms, dtype=np.float64).ravel()
            p = np.asarray(getattr(model, "atom_probs", np.zeros(a.size)),
                           dtype=np.float64).ravel()
            weight = float(getattr(model, "slab_weight", 0.0)) + float(p.sum())
            stored = p / weight if weight > 0 else p
            h.n_atoms = int(a.size)
            gran = float(getattr(model, "granularity", 0.0) or 0.0)
            for i in sorted(range(a.size), key=lambda i: (-stored[i], a[i])):
                if len(atoms) >= MAX_ATOMS or stored[i] < ATOM_MIN_SHARE:
                    break
                tol = max(abs(a[i]) * 1e-9, 1e-12, 0.25 * gran)
                on = int(np.count_nonzero(np.abs(grid - a[i]) <= tol))
                # the share drawn is what the grid holds on the atom: its stored mass plus
                # the slab's own mass on that value, so bins and atoms add up to 1
                atoms.append((float(a[i]), on / n if on else float(stored[i])))
            steps = np.asarray(getattr(model, "level_steps", np.zeros(0)),
                               dtype=np.float64).ravel()
            h.heap_steps = [float(s) for s in steps.tolist() if s > gran * (1 + 1e-9)]
        elif not is_int and axis != "date":
            big = np.flatnonzero(counts >= ATOM_MIN_SHARE * n)
            found = sorted(((float(values[i]), float(counts[i]) / n) for i in big),
                           key=lambda x: (-x[1], x[0]))
            h.n_atoms = len(found)
            atoms = found[:MAX_ATOMS]
        gran = float(getattr(model, "granularity", 0.0) or 0.0) if kind == "mixed" else 0.0
        on_atom = np.zeros(n, dtype=bool)
        for val, _share in atoms:
            on_atom |= np.abs(grid - val) <= max(abs(val) * 1e-9, 1e-12, 0.25 * gran)
        h.atoms = [v.Atom(value=val, share=share) for val, share in atoms]
        rest = grid[~on_atom]
        lo, hi = float(grid[0]), float(grid[-1])
        if hi <= lo:
            # one stored value: no bins, a single point mass
            h.atoms = [v.Atom(value=lo, share=1.0)]
            h.n_atoms = 1
        else:
            # the scale is chosen on what the bins hold: a point mass at zero does not rule
            # out a log axis for the rest (the chart draws it in a slot of its own)
            basis = rest if rest.size else grid
            b_lo, b_hi = float(basis[0]), float(basis[-1])
            h.scale = "log" if b_hi > b_lo and _log_scale(basis, axis) else "linear"
            if h.scale == "log":
                edges = np.logspace(math.log10(b_lo), math.log10(b_hi), BINS + 1)
                edges[0], edges[-1] = b_lo, b_hi
            else:
                edges = np.linspace(lo, hi, BINS + 1)
            cnt, _ = np.histogram(rest, bins=edges)
            h.edges = [float(e) for e in edges.tolist()]
            h.shares = [c / n for c in cnt.tolist()]
        h.quantiles = [[p, float(grid[min(n - 1, int(p * n))])] for p in QUANTILE_PROBS]
        h.mean = _finite_or_none(float(np.mean(grid)))
        h.sd = _finite_or_none(float(np.std(grid)))
        h.low = column.low if column is not None and column.low is not None else lo
        h.high = column.high if column is not None and column.high is not None else hi
        tail = _l(_get(self.policy, "tail_clip"))
        clip = [_num(x) for x in tail]
        h.clipped = len(clip) == 2 and None not in clip and (clip[0] != 0.0 or clip[1] != 1.0)
        h.integer = is_int if column is None else column.integer
        h.decimals = decimals
        return h

    # -- relationships ------------------------------------------------------------------------
    def read_relationships(self) -> None:
        r = self.view.relationships
        joint = _get(self.model, "joint")
        self.guard("model.joint", lambda: self.read_joint(r, joint))
        self.guard("fingerprint diagnostics.joint", lambda: self.read_joint_diagnostics(r))
        assoc_raw = _get(self.cdiag, "associations")
        if assoc_raw is None:
            return
        assoc = self.expect_dict("fingerprint diagnostics.associations", assoc_raw)
        names = set(self.by_name)
        meta = _d(_get(assoc, "diagnostics"))
        pairs_raw = _l(_get(assoc, "pairs"))
        r.n_pairs = _int(_get(meta, "n_pairs"))
        if r.n_pairs is None and pairs_raw:
            r.n_pairs = len(pairs_raw)
        acols = _strs(_get(assoc, "columns"))
        r.n_columns = len(acols) if acols else None
        r.n_notable = _int(_get(meta, "n_candidates"))
        r.threshold = _num(_get(meta, "threshold"))
        r.left_out = _strs(_get(assoc, "excluded_rare_level_columns"))
        links = self.links()
        corr = self.joint_correlation(joint)
        spear = self.calibration_signs()
        pairs: list[tuple[str, str, str, float]] = []
        for p in pairs_raw:
            cols = _strs(_get(p, "columns"))
            strength = _num(_get(p, "strength"))
            if len(cols) != 2 or strength is None:
                continue
            pairs.append((cols[0], cols[1], _s(_get(p, "measure")), strength))
        pairs.sort(key=lambda x: -x[3])          # stable: the engine's order among ties
        pairs = [p for p in pairs if p[0] in names and p[1] in names and p[0] != p[1]]
        member = self.guard("fingerprint diagnostics.associations (groups)",
                            lambda: self.column_groups(r, pairs, links)) or {}
        unknown_measures: list[str] = []
        sides: dict[frozenset[Any], v.Pair] = {}
        for a, b, measure, strength in pairs:
            ga, gb = member.get(a), member.get(b)
            if ga is not None and ga == gb:
                continue                         # stated once, as a group
            key = frozenset((("g", ga) if ga is not None else ("c", a),
                             ("g", gb) if gb is not None else ("c", b)))
            if key in sides:
                sides[key].collapsed += 1
                continue
            if len(r.pairs) >= MAX_PAIRS:
                break
            if measure not in MEASURES and measure not in unknown_measures:
                unknown_measures.append(measure)
            sign = 0
            if measure == "spearman":
                sign = corr.get((a, b), 0) or spear.get((a, b), 0)
            pair = v.Pair(a=a, b=b, measure=measure, strength=strength, sign=sign,
                          explained_by=links.get(frozenset((a, b)), ""),
                          a_group=ga, b_group=gb)
            sides[key] = pair
            r.pairs.append(pair)
        for measure in unknown_measures:
            self.unread.append(v.Unread(where="fingerprint diagnostics.associations",
                                        what=f"unknown association measure '{measure}'"))
        shown = [(p.a, p.b, p.measure, p.strength) for p in r.pairs]
        r.matrix = self.guard("fingerprint diagnostics.associations.matrix",
                              lambda: self.matrix(assoc, shown + pairs, names))

    def column_groups(self, r: v.Relationships, pairs: list[tuple[str, str, str, float]],
                      links: Mapping[frozenset[str], str]) -> dict[str, int]:
        """Groups of columns that carry almost the same information, written to ``r.groups``;
        returns each member's group index. Two groups merge on a pair of at least
        :data:`NEAR_IDENTICAL` only when every measured pair across them is at least
        :data:`GROUP_FLOOR`, so a chain of strong pairs never ties two unrelated columns."""
        strength = {frozenset((a, b)): s for a, b, _m, s in pairs}
        order = {c.name: c.index for c in self.view.columns}
        cluster: dict[str, list[str]] = {}
        # only measures that treat the two columns alike can say "the same information": a
        # correlation ratio of 1 says the category fixes the number, not the reverse
        near = [p for p in pairs if p[3] >= NEAR_IDENTICAL and p[2] in SYMMETRIC_MEASURES]
        for a, b, _measure, _s in near:
            ca, cb = cluster.setdefault(a, [a]), cluster.setdefault(b, [b])
            if ca is cb:
                continue
            if all(strength.get(frozenset((x, y)), 0.0) >= GROUP_FLOOR for x in ca for y in cb):
                ca.extend(cb)
                for x in cb:
                    cluster[x] = ca
        member: dict[str, int] = {}
        seen: list[list[str]] = []
        for a, b, _measure, _s in near:           # groups in order of their strongest pair
            for name in (a, b):
                c = cluster.get(name)
                if c is None or len(c) < 2 or any(c is x for x in seen):
                    continue
                seen.append(c)
                cols = sorted(c, key=lambda n: order.get(n, 0))
                inside = [(x, y) for i, x in enumerate(cols) for y in cols[i + 1:]]
                measured = [strength[frozenset(p)] for p in inside if frozenset(p) in strength]
                measures = {m for x, y, m, _s in pairs if x in c and y in c}
                why = {links.get(frozenset(p), "") for p in inside}
                group = v.ColumnGroup(
                    columns=cols, weakest=min(measured) if measured else None,
                    measure=measures.pop() if len(measures) == 1 else "",
                    explained_by=why.pop() if len(why) == 1 else "")
                for n in cols:
                    member[n] = len(r.groups)
                r.groups.append(group)
        return member

    def read_joint(self, r: v.Relationships, joint: Any) -> None:
        if joint is None:
            return
        j = self.expect_dict("model.joint", joint)
        if not j:
            return
        kind = _s(_get(j, "kind"))
        r.joint_kind = kind or None      # carried as found; the page names it
        params = _d(_get(j, "params"))
        cols = _get(params, "columns")
        if isinstance(cols, list):
            r.joint_columns = len(cols)
        for key, val in params.items():
            if len(r.joint_facts) >= 6 or key == "columns":
                continue
            num = _num(val)
            if num is not None:
                r.joint_facts.append(v.Fact(label=_s(key), number=num))
            elif isinstance(val, str) and len(val) <= 80:
                r.joint_facts.append(v.Fact(label=_s(key), text=val))

    def read_joint_diagnostics(self, r: v.Relationships) -> None:
        """Why this joint model was fitted and what was limited (the profiler's own words).

        Only the two sentences are carried; the counts beside them (work budget, passes,
        rows) are the engine's bookkeeping and stay off the page."""
        raw = _get(self.cdiag, "joint")
        if raw is None:
            return
        d = self.expect_dict("fingerprint diagnostics.joint", raw)
        reason = _get(d, "reason")
        if isinstance(reason, str) and reason.strip():
            r.joint_reason = reason.strip()[:300]
        limits = _d(_get(d, "limits"))
        note = _get(limits, "note")
        if _get(limits, "limited") and isinstance(note, str) and note.strip():
            r.joint_limit = note.strip()[:600]

    def joint_correlation(self, joint: Any) -> dict[tuple[str, str], int]:
        out: dict[tuple[str, str], int] = {}
        try:
            params = _d(_get(joint, "params"))
            cols = _strs(_get(params, "columns"))
            arr = _num_array(self.arrays, _get(_d(_get(joint, "arrays")), "correlation"))
            k = len(cols)
            if arr is None or k < 2 or arr.size != k * k:
                return out
            mat = arr.reshape(k, k)
            for i in range(k):
                for j in range(i + 1, k):
                    x = mat[i, j]
                    if math.isfinite(x) and x != 0:
                        s = 1 if x > 0 else -1
                        out[(cols[i], cols[j])] = out[(cols[j], cols[i])] = s
        except Exception:
            return {}
        return out

    def calibration_signs(self) -> dict[tuple[str, str], int]:
        out: dict[tuple[str, str], int] = {}
        for t in self.calibration:
            if _s(_get(t, "metric")) != "bivariate.spearman":
                continue
            cols = _strs(_get(t, "columns"))
            x = _num(_get(t, "value"))
            if len(cols) == 2 and x is not None and x != 0:
                s = 1 if x > 0 else -1
                out[(cols[0], cols[1])] = out[(cols[1], cols[0])] = s
        return out

    def links(self) -> dict[frozenset[str], str]:
        """Pairs of columns tied by a structure, with the name of the structure."""
        out: dict[frozenset[str], str] = {}

        def tie(cols: Sequence[str], what: str) -> None:
            cs = [c for c in dict.fromkeys(cols) if c]
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    out.setdefault(frozenset((cs[i], cs[j])), what)

        def tie_one(a: str, others: Sequence[str], what: str) -> None:
            for o in others:
                if o and o != a:
                    out.setdefault(frozenset((a, o)), what)

        for s in _l(_get(self.model, "sums")):
            tie([_s(_get(s, "total")), *_strs(_get(s, "parts"))], "sum")
        for t in _l(_get(self.model, "transforms")):
            kind = _s(_get(t, "kind"))
            tie_one(_s(_get(t, "target")), _strs(_get(t, "inputs")),
                    "offset" if kind == "difference" else "computed")
        for name, d in self.derived.items():
            tie_one(name, self.derived_inputs(name, _s(_get(d, "expression"))), "computed")
        for g in _l(_get(self.model, "entities")):
            tie([_s(_get(g, "key")), *[_s(_get(a, "column")) for a in
                                       _l(_get(g, "attributes"))],
                 _s(_get(_get(g, "anchor"), "column"))], "entity")
        for o in _l(_get(self.model, "orderings")):
            tie_one(_s(_get(o, "target")),
                    [*_strs(_get(o, "lower")), *_strs(_get(o, "upper"))], "ordering")
        return out

    def matrix(self, assoc: Mapping[str, Any], pairs: list[tuple[str, str, str, float]],
               names: set[str]) -> v.Matrix | None:
        acols = _strs(_get(assoc, "columns"))
        pos = {c: i for i, c in enumerate(acols)}
        chosen: list[str] = []
        for a, b, *_rest in pairs:
            for c in (a, b):
                if c in names and c not in chosen and len(chosen) < MATRIX_COLUMNS:
                    chosen.append(c)
            if len(chosen) >= MATRIX_COLUMNS:
                break
        if len(chosen) < 2:
            return None
        raw = [_l(r) for r in _l(_get(assoc, "matrix"))]
        lookup = {frozenset((a, b)): s for a, b, _m, s in pairs}
        values: list[list[float]] = []
        for a in chosen:
            row: list[float] = []
            for b in chosen:
                if a == b:
                    row.append(1.0)
                    continue
                x: float | None = None
                ia, ib = pos.get(a), pos.get(b)
                if ia is not None and ib is not None and ia < len(raw):
                    line = raw[ia]
                    if ib < len(line):
                        x = _num(line[ib])
                if x is None:
                    x = lookup.get(frozenset((a, b)), 0.0)
                row.append(float(x))
            values.append(row)
        return v.Matrix(columns=chosen, values=values)

    # -- structure ----------------------------------------------------------------------------
    def read_structure(self) -> None:
        st = self.view.structure
        st.mode = _s(_get(_d(_get(self.mdiag, "structure")), "mode"))
        self.guard("model.transforms", self.read_transforms)
        self.guard("model.orderings", self.read_orderings)
        self.guard("model.derived", self.read_derived)
        self.guard("model.sums", self.read_sums)
        self.guard("model.entities", self.read_entities)
        self.guard("model.references", self.read_references)
        self.guard("model.calendars", self.read_calendars)
        self.guard("model.intraday", self.read_intraday)
        self.guard("constraints", self.read_constraints)
        self.guard("diagnostics.temporal", self.read_temporal_suggestions)
        self.guard("diagnostics", self.read_not_applied)

    def read_transforms(self) -> None:
        st = self.view.structure
        applied = _l(_get(_d(_get(self.mdiag, "structure")), "applied"))
        for i, t in enumerate(self.expect_list("model.transforms",
                                               _get(self.model, "transforms"))):
            def one(i: int = i, t: Any = t) -> None:
                t = self.expect_dict(f"model.transforms[{i}]", t)
                if not t:
                    return
                kind = _s(_get(t, "kind"))
                target = _s(_get(t, "target"))
                inputs = _strs(_get(t, "inputs"))
                params = _d(_get(t, "params"))
                if kind == "identity":
                    st.computed.append(v.Computed(
                        column=target, formula=_text(_identity_text(target, inputs, params)),
                        inputs=inputs, family="identity", source=_s(_get(params, "source"))))
                    return
                if kind == "copy":
                    rec = self.copy_applied.get(target)
                    agree = _num(_get(rec, "agreement")) if rec is not None else None
                    st.computed.append(v.Computed(
                        column=target, formula=_text(self.copy_text(target, t)),
                        inputs=inputs, family="near_copy",
                        exceptions=None if agree is None else 1.0 - agree,
                        source=_s(_get(params, "source"))))
                    return
                if kind != "difference":
                    # carried as found: an ordering-like item with the raw kind as ``how``
                    self.unread.append(v.Unread(where=f"model.transforms[{i}]",
                                                what=f"unknown transform kind '{kind}'",
                                                column=target or None))
                    st.orderings.append(v.Ordering(target=target, how=kind,
                                                   base=inputs[0] if inputs else None,
                                                   source=_s(_get(params, "source"))))
                    return
                sign = -1 if _int(_get(params, "sign")) == -1 else 1
                base = inputs[0] if inputs else None
                rec = next((a for a in applied if _s(_get(a, "target")) == target
                            and _s(_get(a, "kind")) in ("difference", "")), None)
                o = v.Ordering(
                    target=target, lower=[base] if base and sign > 0 else [],
                    upper=[base] if base and sign < 0 else [],
                    strict=_get(params, "strict") is True, how="gap", base=base,
                    signed=_get(params, "signed") is True,
                    exceptions=_num(_get(rec, "violation_rate")) if rec is not None else None,
                    source=_s(_get(params, "source")),
                    constraint=_os(_get(params, "constraint")))
                cv = self.view.column(target)
                if cv is not None and cv.chart_of == "gap":
                    o.gap = cv.histogram
                elif cv is None:
                    o.gap = self.gap_histogram(
                        t, f"model.marginals.{_s(_get(params, 'latent'))}", None)
                st.orderings.append(o)
            self.guard(f"model.transforms[{i}]", one)

    def read_orderings(self) -> None:
        st = self.view.structure
        for i, o in enumerate(self.expect_list("model.orderings",
                                               _get(self.model, "orderings"))):
            def one(i: int = i, o: Any = o) -> None:
                o = self.expect_dict(f"model.orderings[{i}]", o)
                if not o:
                    return
                method = _s(_get(o, "method"), "reflect") if "method" in o else "reflect"
                target = _s(_get(o, "target"))
                if method not in ORDERING_METHODS:
                    self.unread.append(v.Unread(where=f"model.orderings[{i}]",
                                                what=f"unknown ordering method '{method}'",
                                                column=target or None))
                cons = _strs(_get(o, "constraints"))
                st.orderings.append(v.Ordering(
                    target=target, lower=_strs(_get(o, "lower")),
                    upper=_strs(_get(o, "upper")), strict=_get(o, "strict") is True,
                    how="redraw" if method == "reflect" else method,
                    source=_s(_get(o, "source")), constraint=cons[0] if cons else None))
            self.guard(f"model.orderings[{i}]", one)

    def read_derived(self) -> None:
        st = self.view.structure
        for i, d in enumerate(self.expect_list("model.derived", _get(self.model, "derived"))):
            def one(i: int = i, d: Any = d) -> None:
                d = self.expect_dict(f"model.derived[{i}]", d)
                if not d:
                    return
                col = _s(_get(d, "column"))
                expr = _s(_get(d, "expression"))
                rec = self.fn_applied.get(col)
                cp = self.copy_applied.get(col)
                if rec is None and cp is not None:
                    # a computed copy (ADR-0021): its record is the copy's
                    rec = {"family": "copy", "exception_rate": _get(cp, "exception_rate")}
                st.computed.append(v.Computed(
                    column=col, formula=_text(expr), inputs=self.derived_inputs(col, expr),
                    family=_s(_get(rec, "family")) if rec is not None else "declared",
                    exceptions=_num(_get(rec, "exception_rate")) if rec is not None else None,
                    segments=_int(_get(rec, "segments")) if rec is not None else None,
                    source="detected" if rec is not None else "declared"))
            self.guard(f"model.derived[{i}]", one)

    def read_sums(self) -> None:
        st = self.view.structure
        applied = _l(_get(_d(_get(self.mdiag, "sums")), "applied"))
        used: set[int] = set()
        for i, s in enumerate(self.expect_list("model.sums", _get(self.model, "sums"))):
            def one(i: int = i, s: Any = s) -> None:
                s = self.expect_dict(f"model.sums[{i}]", s)
                if not s:
                    return
                parts = _strs(_get(s, "parts"))
                signs = [-1 if _int(x) == -1 else 1 for x in _l(_get(s, "signs"))]
                if len(signs) != len(parts):
                    signs = [1] * len(parts)
                mode = _s(_get(s, "mode"), "split") if "mode" in s else "split"
                rounding = _s(_get(s, "rounding"), "exact") if "rounding" in s else "exact"
                total = _os(_get(s, "total"))
                if mode not in SUM_MODES:
                    self.unread.append(v.Unread(where=f"model.sums[{i}]",
                                                what=f"unknown sum mode '{mode}'",
                                                column=total))
                if rounding not in SUM_ROUNDINGS:
                    self.unread.append(v.Unread(where=f"model.sums[{i}]",
                                                what=f"unknown sum rounding '{rounding}'",
                                                column=total))
                text = _sum_text(s)
                rec = None
                for k, a in enumerate(applied):
                    if k not in used and _s(_get(a, "sum")) == text:
                        rec = a
                        used.add(k)
                        break
                st.sums.append(v.SumRule(
                    total=total, constant=_num(_get(s, "constant")), parts=parts, signs=signs,
                    mode=mode, rounding=rounding,
                    mean_shares=[x for x in (_num(y) for y in _l(_get(s, "fallback")))
                                 if x is not None],
                    exceptions=_num(_get(rec, "violation_rate")) if rec is not None else None,
                    tolerance=_num(_get(s, "tolerance")), source=_s(_get(s, "source"))))
            self.guard(f"model.sums[{i}]", one)

    def read_entities(self) -> None:
        st = self.view.structure
        applied = _l(_get(_d(_get(self.mdiag, "entities")), "applied"))
        for i, g in enumerate(self.expect_list("model.entities", _get(self.model, "entities"))):
            def one(i: int = i, g: Any = g) -> None:
                g = self.expect_dict(f"model.entities[{i}]", g)
                if not g:
                    return
                key = _s(_get(g, "key"))
                method = _s(_get(g, "method"), "lookup") if "method" in g else "lookup"
                if method not in ENTITY_METHODS:
                    self.unread.append(v.Unread(where=f"model.entities[{i}]",
                                                what=f"unknown entity method '{method}'",
                                                column=key or None))
                rec = next((a for a in applied if _s(_get(a, "key")) == key), None)
                diag_attrs = {_s(_get(a, "attribute")): _d(a)
                              for a in _l(_get(rec, "attributes"))}
                keys = _array(self.arrays, _get(g, "keys"))
                n_keys = int(keys.size) if keys is not None else _int(_get(rec, "keys"))
                group = v.EntityGroup(key=key, n_keys=n_keys, source=_s(_get(g, "source")),
                                      key_stand_ins=_s(_get(self.by_name.get(key), "role"))
                                      == "pseudonym")
                for a in _l(_get(g, "attributes")):
                    col = _s(_get(a, "column"))
                    d = diag_attrs.get(col, {})
                    group.attributes.append(v.EntityAttribute(
                        column=col, entries=_int(_get(d, "entries")),
                        exceptions=_num(_get(d, "exception_rate"))))
                anchor = _get(g, "anchor")
                if isinstance(anchor, Mapping):
                    d = _d(_get(rec, "anchor"))
                    group.attributes.append(v.EntityAttribute(
                        column=_s(_get(anchor, "column")), entries=_int(_get(d, "entries")),
                        exceptions=_num(_get(d, "exception_rate")), anchor=True))
                st.entities.append(group)
            self.guard(f"model.entities[{i}]", one)

    def read_references(self) -> None:
        st = self.view.structure
        refs = self.expect_dict("model.references", _get(self.model, "references"))
        for name, spec in refs.items():
            def one(name: Any = name, spec: Any = spec) -> None:
                col = _s(name, repr(name))
                ref = v.ReferenceKey(column=col)
                kind = _s(_get(spec, "kind"))
                if kind:
                    ref.facts.append(v.Fact(label="surrogate kind", text=kind))
                cv = self.view.column(col)
                sizes = self.group_sizes(col)
                if sizes is not None:
                    vals, probs = sizes
                    inv = float(np.sum(probs / vals))
                    if inv > 0:
                        ref.mean_group = 1.0 / inv
                        ref.singletons = float(np.sum(probs[vals == 1]) / inv)
                    ref.max_group = float(vals.max())
                elif cv is not None and cv.histogram is not None:
                    ref.max_group = cv.histogram.high
                st.references.append(ref)
            self.guard(f"model.references.{_s(name, repr(name))}", one)

    def group_sizes(self, col: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Group sizes and their row shares, from the column's model evaluated on the grid."""
        spec = _get(self.marginals, col)
        if not isinstance(spec, Mapping):
            return None
        _model, grid, error, _key = self.evaluate(_s(_get(spec, "kind")),
                                                  _d(_get(spec, "params")),
                                                  _d(_get(spec, "arrays")))
        if grid is None or error is not None:
            return None
        grid = np.round(grid[grid >= 1])
        if grid.size == 0:
            return None
        vals, counts = np.unique(grid, return_counts=True)
        return vals.astype(np.float64), counts / counts.sum()

    def read_calendars(self) -> None:
        st = self.view.structure
        for i, c in enumerate(self.expect_list("model.calendars",
                                               _get(self.model, "calendars"))):
            def one(i: int = i, c: Any = c) -> None:
                c = self.expect_dict(f"model.calendars[{i}]", c)
                if not c:
                    return
                col = _s(_get(c, "column"))
                method = _s(_get(c, "method"), "transport") if "method" in c else "transport"
                if method not in CALENDAR_METHODS:
                    self.unread.append(v.Unread(where=f"model.calendars[{i}]",
                                                what=f"unknown calendar method '{method}'",
                                                column=col or None))
                period = _int(_get(c, "period")) if "period" in c else 7
                profile = [x for x in (_num(y) for y in _l(_get(c, "profile")))
                           if x is not None]
                p = period if period is not None and period > 0 else 7
                if period != 7:
                    self.unread.append(v.Unread(where=f"model.calendars[{i}]",
                                                what=f"calendar period {_get(c, 'period')!r}",
                                                column=col or None))
                if p == 7 and len(profile) == 7:
                    profile = _monday_first(profile)
                st.weekly.append(v.WeeklyPattern(column=col, weekday_shares=profile,
                                                 tied_to=_strs(_get(c, "anchors")), period=p))
            self.guard(f"model.calendars[{i}]", one)

    def read_intraday(self) -> None:
        """The time of day of timestamp columns (ADR-0018), onto their column cards."""
        for i, d in enumerate(self.expect_list("model.intraday", _get(self.model, "intraday"))):
            def one(i: int = i, d: Any = d) -> None:
                d = self.expect_dict(f"model.intraday[{i}]", d)
                if not d:
                    return
                col = _s(_get(d, "column"))
                unit = _s(_get(d, "unit"), "us") if "unit" in d else "us"
                method = _s(_get(d, "method"), "transport") if "method" in d else "transport"
                if unit not in INTRADAY_UNITS or method not in INTRADAY_METHODS:
                    self.unread.append(v.Unread(where=f"model.intraday[{i}]",
                                                what=f"time of day with unit '{unit}' and "
                                                     f"method '{method}'",
                                                column=col or None))
                    return
                cv = self.view.column(col)
                if cv is None:
                    return
                per = 1e-6 if unit == "us" else 60.0          # stored unit -> seconds
                day = 86_400_000_000 if unit == "us" else 1_440
                step = _num(_get(d, "step"))
                heaping: list[list[float]] = []
                for lv in _l(_get(d, "levels")):
                    pair = [_num(x) for x in _l(lv)]
                    a, b = (pair + [None, None])[:2]
                    if len(pair) == 2 and a is not None and b is not None:
                        heaping.append([a * per, b])
                hours: list[float] = []
                rows = [[x for x in (_num(y) for y in _l(r)) if x is not None]
                        for r in _l(_get(d, "profile"))]
                rows = [r for r in rows if r and len(r) % 24 == 0]
                if rows and all(len(r) == len(rows[0]) for r in rows):
                    k = len(rows[0]) // 24
                    mean = [sum(r[j] for r in rows) / len(rows) for j in range(len(rows[0]))]
                    hours = [sum(mean[h * k:(h + 1) * k]) for h in range(24)]
                cv.time_of_day = v.TimeOfDay(
                    clock="timestamp" if unit == "us" else "hhmm",
                    step=None if step is None else step * per,
                    date_only=step is not None and step >= day,
                    heaping=heaping, hour_shares=hours,
                    by_weekday=(_int(_get(d, "slots")) or 1) > 1 and bool(hours),
                    follows=(_s(_get(d, "base")) or None) if not hours else None)
            self.guard(f"model.intraday[{i}]", one)

    def read_constraints(self) -> None:
        from ectype.fingerprint.aliases import constraint_aliases

        st = self.view.structure
        cons = self.expect_dict("constraints", _get(self.m, "constraints"))
        every = [c for key in ("confirmed", "suggested")
                 for c in (_get(cons, key) or []) if isinstance(c, Mapping)]
        try:
            aliases = constraint_aliases(every)
        except Exception:  # noqa: BLE001 - a malformed entry: show the ids
            aliases = {}
        for c in self.expect_list("constraints.confirmed", _get(cons, "confirmed")):
            if not isinstance(c, Mapping):
                continue
            st.confirmed.append(v.Constraint(
                id=_s(_get(c, "id")), alias=aliases.get(_s(_get(c, "id")), ""),
                expression=_text(_get(c, "expression")),
                status="confirmed", description=_text(_get(c, "description")),
                enforcement=_s(_get(c, "enforcement"))))
        sugg = [c for c in self.expect_list("constraints.suggested", _get(cons, "suggested"))
                if isinstance(c, Mapping)]
        st.n_suggested = len(sugg)
        order = sorted(range(len(sugg)), key=lambda i: (
            -(_num(_get(sugg[i], "confidence")) or 0.0),
            -(_num(_get(sugg[i], "support")) or 0.0), i))
        for i in order[:MAX_SUGGESTED]:
            c = sugg[i]
            st.suggested.append(v.Constraint(
                id=_s(_get(c, "id")), alias=aliases.get(_s(_get(c, "id")), ""),
                expression=_text(_get(c, "expression")),
                status="suggested", family=_s(_get(c, "family")),
                description=_text(_get(_d(_get(c, "evidence")), "description")),
                confidence=_s(_get(c, "confidence_label")), support=_int(_get(c, "support")),
                violations=_int(_get(c, "violations"))))
        fams: dict[str, int] = {}
        for c in sugg:
            f = _s(_get(c, "family"))
            fams[f] = fams.get(f, 0) + 1
        st.suggested_families = [v.Fact(label=f, number=float(n), unit="constraints")
                                 for f, n in sorted(fams.items(), key=lambda x: (-x[1], x[0]))]

    def read_temporal_suggestions(self) -> None:
        st = self.view.structure
        for rec in _l(_get(_d(_get(self.mdiag, "temporal")), "suggested")):
            if not isinstance(rec, Mapping):
                continue
            time_col, entity_col = _s(_get(rec, "time_col")), _s(_get(rec, "entity_col"))
            confirm = f"time={time_col}" + (f",entity={entity_col}" if entity_col else "")
            st.temporal.append(v.TemporalSuggestion(
                id=_s(_get(rec, "id")), shape=_s(_get(rec, "shape")), time_col=time_col,
                entity_col=entity_col, spacing=_s(_get(rec, "spacing")),
                cadence=_s(_get(rec, "cadence")), n_entities=_int(_get(rec, "n_entities")),
                rows_per_entity=[x for x in (_num(y) for y in _l(_get(rec, "rows_per_entity")))
                                 if x is not None],
                attributes=sum(1 for e in _l(_get(rec, "entity_test"))
                               if isinstance(e, Mapping) and _get(e, "passed") is True),
                order_columns=sum(1 for e in _l(_get(rec, "order_test"))
                                  if isinstance(e, Mapping) and _get(e, "passed") is True),
                confirm=confirm, grid=_text(_get(rec, "grid"))))

    def read_not_applied(self) -> None:
        st = self.view.structure
        for section, kind in _NOT_SELECTED_KINDS:
            for rec in _l(_get(_d(_get(self.mdiag, section)), "not_selected")):
                if not isinstance(rec, Mapping):
                    continue
                st.n_not_applied += 1
                if len(st.not_applied) >= MAX_NOT_APPLIED:
                    continue
                st.not_applied.append(v.NotApplied(kind=kind, subject=_text(_subject(section,
                                                                                    rec)),
                                                   reason=_text(_get(rec, "reason"))))

    # -- privacy ------------------------------------------------------------------------------
    def read_quality(self) -> None:
        """The data quality record (ADR-0027): in the container's diagnostics, or in the
        manifest's. Every field is read with a default; an unknown pillar or check is shown
        by its stored name."""
        rec = _get(self.cdiag, "quality")
        if not isinstance(rec, Mapping):
            rec = _get(self.mdiag, "quality")
        if not isinstance(rec, Mapping):
            return
        q = v.Quality(rows=_int(_get(rec, "rows")),
                      rows_fit=_int(_get(_d(_get(rec, "rows_checked")), "fit")),
                      min_count=_int(_get(rec, "min_count")),
                      not_listed=_int(_get(rec, "findings_not_listed")) or 0,
                      cannot=_text(_get(rec, "cannot")), error=_text(_get(rec, "error")))
        for p in _l(_get(rec, "pillars")):
            if not isinstance(p, Mapping):
                continue
            q.pillars.append(v.QualityPillar(
                name=_s(_get(p, "pillar")), title=_s(_get(p, "title")),
                question=_text(_get(p, "question")), status=_s(_get(p, "status")),
                score=_int(_get(p, "score")), reason=_text(_get(p, "reason")),
                R=_num(_get(p, "R")), C=_num(_get(p, "C")), E=_num(_get(p, "E")),
                K=_int(_get(p, "K")), n_findings=_int(_get(p, "findings")) or 0,
                n_stated=_int(_get(p, "stated")) or 0))
        labels: dict[str, str] = {}
        for c in _l(_get(rec, "checks")):
            if not isinstance(c, Mapping) or not _s(_get(c, "check")):
                continue
            chk = v.QualityCheck(
                check=_s(_get(c, "check")), pillar=_s(_get(c, "pillar")),
                label=_text(_get(c, "label")), about=_text(_get(c, "about")),
                basis=_s(_get(c, "basis")), weight=_num(_get(c, "weight")) or 0.0,
                status=_s(_get(c, "status")), reason=_text(_get(c, "reason")),
                rows=_s(_get(c, "rows"), "all"))
            labels[chk.check] = chk.label
            q.checks.append(chk)
        for f in _l(_get(rec, "findings")):
            if not isinstance(f, Mapping):
                continue
            check = _s(_get(f, "check"))
            q.findings.append(v.QualityFinding(
                pillar=_s(_get(f, "pillar")), check=check, label=labels.get(check, check),
                basis=_s(_get(f, "basis")), weight=_num(_get(f, "weight")) or 0.0,
                columns=_strs(_get(f, "columns")), count=_int(_get(f, "count")),
                below=_int(_get(f, "below")), of=_int(_get(f, "of")),
                share=_num(_get(f, "share")), points=_num(_get(f, "points")) or 0.0,
                text=_text(_get(f, "text")), rows=_s(_get(f, "rows"), "all")))
        low = _d(_get(rec, "lowest"))
        q.lowest = _s(_get(low, "pillar"))
        self.view.quality = q

    def read_privacy(self) -> None:
        pv = self.view.privacy
        pol = self.policy
        pv.policy = _s(_get(pol, "profile"))
        pv.sensitive = _get(pol, "sensitive") is True
        pv.min_category_support = _int(_get(pol, "min_category_support"))
        pv.quantile_resolution = _int(_get(pol, "quantile_resolution"))
        pv.tail_clip = [x for x in (_num(y) for y in _l(_get(pol, "tail_clip")))
                        if x is not None]
        pv.rare_cell_min = _int(_get(pol, "rare_cell_min"))
        pv.significant_digits = _int(_get(pol, "significant_digits"))
        pv.identifiers = _s(_get(pol, "identifiers"))
        for key, val in pol.items():
            if key in KNOWN_KEYS["disclosure_policy"]:
                continue
            num = _num(val)
            pv.other_facts.append(v.Fact(label=_s(key, repr(key)), number=num,
                                         text="" if num is not None else
                                         (_value_text(val) or "")))
        dd = _d(_get(self.m, "disclosure_diagnostics"))
        pv.smallest_stored_support = _int(_get(dd, "smallest_stored_support"))
        unit = _d(_get(self.mdiag, "privacy_unit"))
        cols = [_s(c) for c in _l(_get(unit, "columns")) if _s(c)]
        if cols and not _get(unit, "counted_as"):
            pv.unit = ("distinct values of " + " and ".join(f"'{c}'" for c in cols)
                       + (f" ({_s(_get(unit, 'source'))})" if _get(unit, "source") else ""))
        try:
            from ectype.fingerprint.levels import level_lines

            pv.level = level_lines(self.m)
        except Exception:  # a page is built from any manifest, also a damaged one
            pv.level = []
        nn = _num(_get(dd, "nn_distance_ratio"))
        if nn is not None:
            pv.other_facts.append(v.Fact(label="nearest-neighbour distance ratio", number=nn))
        pv.warnings = [_text(w) for w in _strs(_get(dd, "warnings"))]
        excluded_notes = _d(_get(self.cdiag, "excluded_columns"))
        for cv in self.view.columns:
            c = self.by_name.get(cv.name, {})
            notes = _strs(_get(c, "notes"))
            personal = next((n for n in notes if n.startswith(PERSONAL_NOTE)), "")
            if cv.role in ("pseudonym", "identifier", "reference"):
                pv.personal.append(v.PersonalColumn(column=cv.name, handling=cv.role,
                                                    style=cv.stand_in_style or "",
                                                    reason=_text(personal)))
            elif cv.role == "excluded":
                if not personal:
                    personal = next((n for n in _strs(_get(excluded_notes, cv.name))
                                     if n.startswith(PERSONAL_NOTE)), "")
                if personal:
                    pv.personal.append(v.PersonalColumn(column=cv.name, handling="excluded",
                                                        reason=_text(personal)))
            if cv.model_kind == "summary" or cv.slab_kind == "summary":
                pv.coarse_columns.append(cv.name)
        for name, n in self.pooled.items():
            col = _s(name, repr(name))
            pc = self.view.column(col)
            share = pc.levels.pooled_share if pc is not None and pc.levels is not None else None
            pv.pooled.append(v.PooledColumn(column=col, n_pooled=_int(n), share=share))


# -- helpers that need no state ---------------------------------------------------------------

#: evaluated models by spec content (the same spec is often met again: the same fingerprint
#: reported twice, or a fuzzed copy of a manifest that shares its arrays)
_EVAL_CACHE: OrderedDict[str, tuple[Any, np.ndarray | None, BaseException | None]] =     OrderedDict()
_EVAL_CACHE_SIZE = 2048
#: charts drawn from a cached model with the same settings (handed out as copies)
_CHART_CACHE: OrderedDict[str, Any] = OrderedDict()


def _copy_chart(chart: Any) -> Any:
    from dataclasses import replace

    if isinstance(chart, v.Histogram):
        return replace(chart, edges=list(chart.edges), shares=list(chart.shares),
                       atoms=[replace(a) for a in chart.atoms],
                       heap_steps=list(chart.heap_steps),
                       quantiles=[list(q) for q in chart.quantiles])
    if isinstance(chart, v.Levels):
        return replace(chart, bars=[replace(b) for b in chart.bars])
    return chart


def _spec_key(kind: str, params: Mapping[str, Any], refs: Mapping[str, Any],
              arrays: Mapping[str, Any]) -> str | None:
    import hashlib
    import json

    try:
        h = hashlib.sha256(json.dumps([kind, params, sorted((str(k), str(r))
                                                            for k, r in refs.items())],
                                      sort_keys=True, allow_nan=True).encode())
        for _name, ref in sorted((str(k), r) for k, r in refs.items()):
            a = _array(arrays, ref)
            if a is None:
                h.update(b"-")
                continue
            if a.dtype.hasobject:
                return None
            h.update(f"{a.dtype.str}{a.shape}".encode())
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()
    except Exception:
        return None



def _register_kinds() -> None:
    """Make every built-in model kind known (a mutated, merged or calibrated fingerprint uses
    kinds that only their own modules register). A failure leaves the kinds already known."""
    try:
        from ectype.plugins import load_builtin_plugins

        load_builtin_plugins()
    except Exception:  # noqa: BLE001 - the fallback chart covers an unknown kind
        pass


def _lineage_text(op: Any) -> str:
    if not isinstance(op, Mapping):
        return _text(_s(op, "unknown operation"))
    name = _s(_get(op, "op"), "operation")
    detail = [f"{k} {_s(val)}" for k, val in op.items()
              if k not in ("op", "parent", "parents") and isinstance(val, (str, int, float))
              and not isinstance(val, bool) and len(_s(val)) <= 40][:2]
    return _text(" ".join([name, *detail]))


def _identity_text(target: str, inputs: Sequence[str], params: Mapping[str, Any]) -> str:
    op = _s(_get(params, "op"), "?")
    if len(inputs) == 2:
        return f"{target} = {inputs[0]} {op} {inputs[1]}"
    return f"{target} = {op}({', '.join(inputs)})"


def _sum_text(s: Mapping[str, Any]) -> str:
    """``total = a + b - c`` (as the engine writes it in its diagnostics); a ``ratio``
    (ADR-0023) is ``part = total * ratio``."""
    parts = _strs(_get(s, "parts"))
    if _s(_get(s, "mode")) == "ratio":
        return f"{', '.join(parts)} = {_s(_get(s, 'total'))} * ratio"
    signs = [-1 if _int(x) == -1 else 1 for x in _l(_get(s, "signs"))]
    if len(signs) != len(parts):
        signs = [1] * len(parts)
    terms = ""
    for sign, part in zip(signs, parts):
        terms += (" - " if sign < 0 else (" + " if terms else "")) + part
    total = _s(_get(s, "total"))
    if not total:
        c = _num(_get(s, "constant"))
        total = f"{c or 0.0:g}"
    return f"{total} = {terms}"


def _subject(section: str, rec: Mapping[str, Any]) -> str:
    if section == "structure":
        return _s(_get(rec, "expression"))
    if section in ("functions", "copies"):
        col, base = _s(_get(rec, "column")), _s(_get(rec, "base"))
        return f"{col} from {base}" if base else col
    if section == "sums":
        return _s(_get(rec, "sum")) or _s(_get(rec, "expression"))
    if section == "entities":
        attr, key = _s(_get(rec, "attribute")), _s(_get(rec, "key"))
        return f"{attr} of {key}" if key else attr
    if section == "temporal":
        ent, time = _s(_get(rec, "entity_col")), _s(_get(rec, "time_col"))
        return f"{ent} over {time}" if ent else time
    return _s(_get(rec, "column"))


_BACKTICK = re.compile(r"`([^`]+)`")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _columns_in(expression: str, columns: Mapping[str, Any]) -> list[str]:
    """Column names an expression mentions, in order of first appearance."""
    found: list[str] = []
    for m in _BACKTICK.finditer(expression):
        if m.group(1) in columns and m.group(1) not in found:
            found.append(m.group(1))
    bare = _BACKTICK.sub(" ", expression)
    bare = re.sub(r"'[^']*'", " ", bare)
    for m in _WORD.finditer(bare):
        if m.group(0) in columns and m.group(0) not in found:
            found.append(m.group(0))
    return found


def _monday_first(profile: Sequence[float]) -> list[float]:
    """A profile indexed by day number modulo 7 (day 0 = 1970-01-01, a Thursday), Monday
    first."""
    return [float(profile[(i + 4) % 7]) for i in range(7)]


def _log_scale(grid: np.ndarray, axis: str) -> bool:
    """Whether a distribution is drawn on a log axis: all values positive, a number or a
    duration, strongly right-skewed (p95/p05 >= 1000, or the upper tail at least 20 times
    longer than the lower one)."""
    if axis not in ("number", "duration") or grid.size == 0 or float(grid[0]) <= 0:
        return False
    n = grid.size

    def q(p: float) -> float:
        return float(grid[min(n - 1, int(p * n))])

    p01, p05, p50, p95, p99 = q(0.01), q(0.05), q(0.5), q(0.95), q(0.99)
    if p05 > 0 and p95 / p05 >= 1000:
        return True
    return p50 > p01 and (p99 - p50) >= 20 * (p50 - p01)


def _number_label(x: float) -> str:
    if float(x).is_integer():
        return str(int(x))
    return f"{x:g}"


def _scrub(obj: Any) -> None:
    """Replace every non-finite float in a view (fields and list items) by ``None``."""
    for name, val in vars(obj).items():
        if isinstance(val, float):
            if not math.isfinite(val):
                setattr(obj, name, None)
        elif type(val) is list:
            _scrub_list(val)
        elif hasattr(type(val), "__dataclass_fields__"):
            _scrub(val)


def _scrub_list(items: list[Any]) -> None:
    if not items:
        return
    try:
        if math.isfinite(math.fsum(items)):      # a list of finite numbers (the usual case)
            return
    except (TypeError, OverflowError, ValueError):
        pass
    for i, x in enumerate(items):
        if isinstance(x, float):
            if not math.isfinite(x):
                items[i] = None
        elif type(x) is list:
            _scrub_list(x)
        elif hasattr(type(x), "__dataclass_fields__"):
            _scrub(x)


__all__ = [
    "ATOM_MIN_SHARE", "BINS", "GRID", "KNOWN_KEYS", "MATRIX_COLUMNS", "MAX_ATOMS", "MAX_BARS",
    "MAX_NOTES", "MAX_NOT_APPLIED", "MAX_PAIRS", "MAX_SUGGESTED", "MAX_TEXT", "ROLE_HANDLING",
    "build_view", "load_view", "view_from_parts",
]


# -- comparison of two fingerprints -----------------------------------------------------------
# ``compare_view(a, b)``: the view of the comparison page (ADR-0016, section 7). The engine's
# drift comparison is read as the JSON-shaped dictionary of ``DriftReport.to_dict()`` (without
# ``verbose``, so no target value is ever read: only distances, thresholds, metric names and
# counts), through the same total readers as the rest of this module.

#: drifted column pairs kept in the view (the page says how many there are in all)
MAX_DRIFT_PAIRS = 40
#: schema notes of the engine kept in the view (then one line with the count of the rest)
MAX_DRIFT_NOTES = 20
#: category labels named in a change sentence, and the length each is cut to
MAX_CHANGE_LABELS = 5
CHANGE_LABEL_CHARS = 60
#: the sentence for a pseudonymised column (the renderer does not count it as a change)
STAND_IN_CHANGE = ("category sets are not compared: the labels are stand-in tokens, assigned "
                   "independently in each fingerprint")


def _loaded(source: Fingerprint | str | os.PathLike[str]) -> tuple[Fingerprint, list[str]]:
    """A fingerprint and the warnings the engine gave while loading it (none when ``source``
    is already loaded). Errors of loading propagate."""
    if not isinstance(source, str | os.PathLike):
        return source, []
    from ectype.fingerprint.core import Fingerprint

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fp = Fingerprint.load(source)
    return fp, [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def compare_view(a: Fingerprint | str | os.PathLike[str],
                 b: Fingerprint | str | os.PathLike[str], *,
                 sensitivity: str | float = "standard") -> v.DriftView:
    """The comparison of two fingerprints (``a`` the reference, ``b`` the candidate; each a
    loaded fingerprint or the path of a ``.dfp``) as a
    :class:`~ectype.reporting.view.DriftView`. Errors of loading a path propagate.

    A ``ValueError`` for an unknown ``sensitivity`` propagates (a usage error). Any other
    failure of the comparison, or of reading its result, becomes an ``Unread`` record
    (``where="comparison"``) and the view is still built from the two fingerprints' views,
    with the verdict ``"inconclusive"``. Sealed target values are never read: the result is
    taken from ``DriftReport.to_dict()`` without ``verbose`` (distances, thresholds, metric
    names and counts only).
    """
    from ectype.fingerprint.comparison import compare, resolve_sensitivity, sensitivity_label

    resolve_sensitivity(sensitivity)           # raises ValueError for a bad value
    try:
        label = sensitivity_label(sensitivity)
    except Exception:
        label = _s(sensitivity)
    a, warned_a = _loaded(a)
    b, warned_b = _loaded(b)
    va = build_view(a, load_warnings=warned_a)
    vb = build_view(b, load_warnings=warned_b)
    out = v.DriftView(a=va, b=vb, sensitivity=label)
    data: Any = None
    try:
        data = compare(a, b, sensitivity=sensitivity).to_dict()
    except Exception as e:
        out.unread.append(v.Unread(where="comparison", what="the comparison could not be made",
                                   reason=_err(e)))
    try:
        _read_comparison(out, data)
    except Exception as e:
        out.unread.append(v.Unread(where="comparison", what="could not be read",
                                   reason=_err(e)))
        out.verdict = "inconclusive"
        out.pairs, out.n_pairs = [], 0
        try:
            out.columns = _drift_columns(va, vb, {}, [], [])
        except Exception:     # pragma: no cover - names only
            out.columns = []
    try:
        _scrub(out)
    except Exception:         # pragma: no cover
        pass
    return out


def _read_comparison(out: v.DriftView, data: Any) -> None:
    """Fill ``out`` from ``DriftReport.to_dict()``. Without a result (``None``) the column list
    is built from the two views alone and the verdict is inconclusive."""
    d = _d(data)
    if data is None or not d:
        if data is not None:
            out.unread.append(v.Unread(where="comparison", what="unexpected value",
                                       reason=f"expected an object, found {_kind_of(data)}"))
        out.verdict = "inconclusive"
        out.columns = _drift_columns(out.a, out.b, {}, [], [])
        return
    if _get(d, "drifted") is True:
        out.verdict = "drift"
    elif _get(d, "inconclusive") is True or _get(d, "drifted") is not False:
        out.verdict = "inconclusive"
    else:
        out.verdict = "none"
    decision = _d(_get(d, "decision"))
    label = _s(_get(decision, "sensitivity"))
    if label:
        out.sensitivity = label
    out.q = _num(_get(decision, "q"))
    targets = _d(_get(d, "targets"))
    out.n_targets = _int(_get(targets, "n_matched"))
    out.n_drifted = _int(_get(targets, "n_drifted"))
    out.n_errors = len(_l(_get(targets, "errors")))
    unmatched = _d(_get(targets, "unmatched"))
    out.only_a = len(_l(_get(unmatched, "only_a")))
    out.only_b = len(_l(_get(unmatched, "only_b")))
    schema = _d(_get(d, "schema"))
    notes = [_text(n) for n in _strs(_get(schema, "notes"))]
    if len(notes) > MAX_DRIFT_NOTES:
        rest = len(notes) - MAX_DRIFT_NOTES
        notes = [*notes[:MAX_DRIFT_NOTES],
                 f"and {rest} more {'note' if rest == 1 else 'notes'} of the engine"]
    out.notes = notes
    out.policy_warnings = [_text(w) for w in _strs(_get(d, "policy_warnings"))]
    results = [_d(r) for r in _l(_get(targets, "results"))]
    loc = _d(_get(d, "localisation"))
    ranking = [_d(r) for r in _l(_get(loc, "columns"))]
    out.columns = _drift_columns(out.a, out.b, schema, ranking, results)
    pairs = [_d(r) for r in _l(_get(loc, "pairs"))]
    out.n_pairs = len(pairs)
    for p in pairs[:MAX_DRIFT_PAIRS]:
        cols = _strs(_get(p, "columns"))
        if len(cols) < 2:
            continue
        metric, _ = _worst(results, cols)
        out.pairs.append(v.DriftPair(a=cols[0], b=cols[1], score=_num(_get(p, "score")) or 0.0,
                                     n_drifted=_int(_get(p, "n_drifted")) or 0,
                                     worst_metric=metric))


def _worst(results: list[Mapping[str, Any]],
           columns: Sequence[str]) -> tuple[str, float | None]:
    """The failed target on exactly ``columns`` furthest beyond its threshold: its metric and
    ``distance / tolerance`` (``None`` when the tolerance is 0 or missing)."""
    want = list(columns)
    best_metric, best_ratio, seen = "", None, False
    for r in results:
        if _get(r, "passed") is not False or _strs(_get(r, "columns")) != want:
            continue
        dist, tol = _num(_get(r, "distance")), _num(_get(r, "tolerance"))
        ratio = dist / tol if dist is not None and tol is not None and tol > 0 else None
        if not seen or (ratio is not None and (best_ratio is None or ratio > best_ratio)):
            best_metric, best_ratio, seen = _s(_get(r, "metric")), ratio, True
    return best_metric, best_ratio


def _labels_sentence(labels: list[str], side: str) -> str:
    n = len(labels)
    shown = ["the pooled bucket of rare values" if lab == POOLED_LABEL
             else lab if len(lab) <= CHANGE_LABEL_CHARS else lab[: CHANGE_LABEL_CHARS - 1] + "…"
             for lab in labels[:MAX_CHANGE_LABELS]]
    text = ", ".join(shown)
    if n > MAX_CHANGE_LABELS:
        text += f" and {n - MAX_CHANGE_LABELS} more"
    what = "1 category appears" if n == 1 else f"{n} categories appear"
    return f"{what} only in the {side}: {text}"


def _drift_columns(va: v.ReportView, vb: v.ReportView, schema: Mapping[str, Any],
                   ranking: list[Mapping[str, Any]],
                   results: list[Mapping[str, Any]]) -> list[v.DriftColumn]:
    """One entry per column of either fingerprint: drifted by score, then changed, added,
    removed, steady (each in table order: the first's, then the second's)."""
    names_a = [c.name for c in va.columns if isinstance(c.name, str)]
    names_b = [c.name for c in vb.columns if isinstance(c.name, str)]
    set_a, set_b = set(names_a), set(names_b)
    added = set(_strs(_get(schema, "added"))) | (set_b - set_a)
    removed = set(_strs(_get(schema, "removed"))) | (set_a - set_b)
    order: list[str] = []
    seen: set[str] = set()
    extra = [*_strs(_get(schema, "added")), *_strs(_get(schema, "removed")),
             *(_s(_get(r, "column")) for r in ranking)]
    for n in [*names_a, *names_b, *extra]:
        if n and n not in seen:
            seen.add(n)
            order.append(n)

    changes: dict[str, list[str]] = {}
    for key, word in (("type_changes", "type"), ("role_changes", "role")):
        for name, ch in _d(_get(schema, key)).items():
            x = _s(_get(ch, "a")) or "not recorded"
            y = _s(_get(ch, "b")) or "not recorded"
            changes.setdefault(_s(name), []).append(f"{word} changed from {x} to {y}")
    for name, ch in _d(_get(schema, "category_changes")).items():
        plus, minus = _strs(_get(ch, "added")), _strs(_get(ch, "removed"))
        lst = changes.setdefault(_s(name), [])
        if plus:
            lst.append(_labels_sentence(plus, "second"))
        if minus:
            lst.append(_labels_sentence(minus, "first"))
        if not plus and not minus:
            lst.append("the category sets differ")
    changed = {n for n, lst in changes.items() if lst}
    for name in _strs(_get(schema, "pseudonymised")):
        changes.setdefault(name, []).append(STAND_IN_CHANGE)

    rank: dict[str, Mapping[str, Any]] = {}
    for r in ranking:
        n = _s(_get(r, "column"))
        if n and n not in rank:
            rank[n] = r

    out: list[v.DriftColumn] = []
    for name in order:
        r = rank.get(name, {})
        score = _num(_get(r, "score")) or 0.0
        dc = v.DriftColumn(name=name, score=max(score, 0.0),
                           n_drifted=_int(_get(r, "n_drifted")) or 0,
                           changes=list(changes.get(name, [])))
        if name in added and name not in set_a:
            dc.status = "added"
        elif name in removed and name not in set_b:
            dc.status = "removed"
        elif score > 0:
            dc.status = "drifted"
        elif name in changed:
            dc.status = "changed"
        if dc.status == "drifted" or dc.n_drifted:
            dc.worst_metric, dc.worst_ratio = _worst(results, [name])
        out.append(dc)

    pos = {n: i for i, n in enumerate(order)}
    rank_of = {"drifted": 0, "changed": 1, "added": 2, "removed": 3, "steady": 4}
    out.sort(key=lambda c: (rank_of.get(c.status, 4),
                            -c.score if c.status == "drifted" else 0.0, pos[c.name]))
    return out
