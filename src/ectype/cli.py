"""Command-line interface: ``ectype <command> ...``.

Commands: profile, inspect, constraints, generate, validate, compare, schema, report.

Exit codes (the same for every command; guide page 14 lists them):

* 0 -- success.
* 1 -- a check failed: validation failed, drift found with ``--fail-on-drift``, or ``mutate`` /
  ``calibrate`` wrote a result that did not achieve the request (``--allow-partial``: exit 0).
* 2 -- usage error: bad arguments or option values, or a named input file that does not exist.
* 3 -- any other error: an input that exists but cannot be read (a directory, no permission,
  not a valid table, fingerprint or JSON file), an output that cannot be written, a library
  error (:class:`EctypeError`), or an unexpected internal error.
* 130 -- interrupted.

Errors print one line to stderr; ``--debug`` re-raises with the full traceback.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from ectype._version import FORMAT_VERSION, __version__
from ectype.errors import EctypeError, ProfilingError
from ectype.fingerprint.schema import ENTITY_LEVEL

if TYPE_CHECKING:
    from ectype.generation.manifest import GenerationManifest

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_ERROR = 3

PROG = "ectype"

#: output suffix -> format understood by the generator / io.write_table
_OUTPUT_FORMATS = {
    ".parquet": "parquet",
    ".pq": "parquet",
    ".csv": "csv",
    ".arrow": "ipc",
    ".ipc": "ipc",
    ".feather": "ipc",
}


class UsageError(Exception):
    """Bad command-line usage detected after argument parsing (exit code 2)."""


class InputError(Exception):
    """A named file exists but cannot be read (exit code 3, like any other error)."""


#: joint models selectable with ``ectype profile --joint`` (the ones that need no optional
#: extra); the first is the default (``ectype.models.base.DEFAULT_JOINT``)
CLI_JOINTS = ("chain_copula", "gaussian_copula", "forest_copula", "gaussian_mixture_copula",
              "vine_copula", "auto", "independent")


def _joint_option(text: str) -> tuple[str, Any]:
    """``KEY=VALUE`` of ``--joint-option``: a number, ``none``, ``true``/``false`` or text."""
    key, value = _split_assignment(text, "--joint-option")
    low = value.strip().lower()
    if low in ("none", "null"):
        return key, None
    if low in ("true", "false"):
        return key, low == "true"
    for cast in (int, float):
        try:
            return key, cast(value)
        except ValueError:
            pass
    return key, value


def _joint_line(fp: Any) -> str:
    """Which joint model a fingerprint was fitted with, why, and what was limited."""
    m = fp.manifest
    if m.model.joint is None:
        return "joint model: none (no modeled columns)"
    info = (fp.diagnostics or {}).get("joint") or {}
    line = f"joint model: {m.model.joint.kind}"
    if info.get("reason"):
        line += f" ({info['reason']})"
    note = (info.get("limits") or {}).get("note")
    if note:
        line += f"; {note}"
    return line


def _budget_notes(fp: Any) -> list[str]:
    """The fit budget's notes (ADR-0024): one sentence per limit applied, none without one."""
    rec = (fp.manifest.diagnostics or {}).get("budget") or {}
    return [str(n) for n in rec.get("notes") or []]


#: a fit announces itself on standard error when the engine expects it to take longer than
#: this (seconds), and standard error is a terminal or ``--progress`` is given
PROGRESS_AFTER = 10.0
#: an input file at least this large is announced while it is read (bytes)
PROGRESS_READ_BYTES = 200 * 2**20


def _clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def _duration(seconds: float) -> str:
    s = int(round(seconds))
    if s < 60:
        return f"{max(s, 1)} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


class _ProgressPrinter:
    """``Profiler(progress=...)`` for ``ectype profile``: the estimate once, then one line per
    step, on standard error. Silent unless ``enabled`` (a terminal, or ``--progress``) and the
    engine's estimate is above ``PROGRESS_AFTER`` seconds; standard output is never used."""

    def __init__(self, enabled: bool, stream: Any = None) -> None:
        self.enabled = enabled
        self.stream = stream if stream is not None else sys.stderr
        self.active = False
        self.decided = False

    def say(self, text: str) -> None:
        print(f"{PROG}: {text}", file=self.stream, flush=True)

    def __call__(self, ev: Any) -> None:
        if not self.enabled:
            return
        if not self.decided and ev.estimate > 0:
            self.decided = True
            self.active = ev.estimate > PROGRESS_AFTER
            if self.active:
                rows = (f", statistics from {ev.fit_rows:,} rows"
                        if ev.fit_rows < ev.rows else "")
                self.say(f"fitting {ev.rows:,} rows x {ev.columns} columns{rows}; expected to "
                         f"take about {_duration(ev.estimate)} (estimate for the reference "
                         f"machine, ADR-0024)")
        if not self.active:
            return
        if ev.stage == "done":
            self.say(f"fitted in {_duration(ev.elapsed)}")
        else:
            self.say(f"[{_clock(ev.elapsed)}] {ev.stage}")


def cmd_calibrate(args: argparse.Namespace) -> int:
    from ectype.calibration import calibrate

    fp = _load_fp(args.fingerprint)
    result = calibrate(fp, budget_iterations=args.iterations, n_samples=args.samples,
                       seed=args.seed, tolerance_scale=args.tolerance_scale,
                       time_budget_s=args.time_budget)
    out = result.fingerprint.save(args.output)
    _out(result.summary())
    if args.report:
        Path(args.report).write_text(json.dumps(result.to_dict(), indent=2, default=str),
                                     encoding="utf-8")
    _out(f"wrote {out}")
    if not result.converged:
        return _partial(args, f"calibration did not converge ({result.stopped_reason}); the "
                              f"best fingerprint found was still written to {out}")
    return EXIT_OK


def _partial(args: argparse.Namespace, message: str) -> int:
    """Exit code for a result that was written but not fully achieved."""
    if getattr(args, "allow_partial", False):
        _out(f"note: {message} (--allow-partial: exit 0)")
        return EXIT_OK
    print(f"{PROG}: {message}; pass --allow-partial to accept it", file=sys.stderr)
    return EXIT_FAILED


def _parse_kv(items: list[str] | None, flag: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        if "=" not in item:
            raise UsageError(f"{flag} expects COLUMN=NUMBER, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = _number(v, f"{flag} {item!r}")
    return out


def _number(text: str, where: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise UsageError(f"{where}: {text.strip()!r} is not a number") from None


def _seed(text: str) -> int:
    """``--seed``: a whole number of 0 or more."""
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"invalid seed {text!r}: expected a whole number "
                                         "of 0 or more")
    return value


def cmd_mutate(args: argparse.Namespace) -> int:
    from ectype.scenarios import mutate

    fp = _load_fp(args.fingerprint)
    corr = {}
    for item in args.correlation or []:
        pair, _, val = item.partition("=")
        a, _, b = pair.partition(",")
        if not (a and b and val):
            raise UsageError(f"--correlation expects A,B=RHO, got {item!r}")
        corr[(a.strip(), b.strip())] = _number(val, f"--correlation {item!r}")
    kwargs: dict[str, Any] = {k: v for k, v in {
        "shift": _parse_kv(args.shift, "--shift"), "scale": _parse_kv(args.scale, "--scale"),
        "mean_multiplier": _parse_kv(args.mean_multiplier, "--mean-multiplier"),
        "missing_rate": _parse_kv(args.missing_rate, "--missing-rate"), "correlation": corr,
    }.items() if v}
    if args.spec:
        kwargs.update(_read_json(args.spec, "spec"))
    if not kwargs:
        raise UsageError("no changes requested")
    result = mutate(fp, seed=args.seed, **kwargs)
    out = result.fingerprint.save(args.output)
    _out(result.summary() if hasattr(result, "summary") else str(result.achieved))
    _out(f"wrote {out}")
    if not getattr(result, "ok", True):
        return _partial(args, f"some requested changes were not achieved; the mutated "
                              f"fingerprint was still written to {out}")
    return EXIT_OK


def cmd_merge(args: argparse.Namespace) -> int:
    from ectype.scenarios import merge

    fps = [_load_fp(p) for p in args.fingerprints]
    weights = ([_number(w, f"--weights {args.weights!r}") for w in args.weights.split(",")]
               if args.weights else None)
    out = merge(fps, weights, seed=args.seed).save(args.output)
    _out(f"wrote {out}")
    return EXIT_OK


def cmd_author(args: argparse.Namespace) -> int:
    from ectype.authoring import build_from_spec

    spec = _read_json(args.spec, "spec")
    build: dict[str, Any] = {"seed": args.seed}
    if args.policy:
        build["policy"] = args.policy
    out = build_from_spec(spec, **build).save(args.output)
    _out(f"wrote {out}")
    return EXIT_OK


def _tables_arg(items: list[str] | None) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    for item in items or []:
        name, sep, path = item.partition("=")
        if not sep:
            raise UsageError(f"--table expects NAME=PATH, got {item!r}")
        tables[name.strip()] = _read_table(path, "table")
    if not tables:
        raise UsageError("at least one --table NAME=PATH is required")
    return tables


def cmd_relational(args: argparse.Namespace) -> int:
    from ectype import relational as rel

    if args.rel_command == "profile":
        schema = _read_json(args.schema, "schema")
        rfp = rel.RelationalProfiler(schema, policy=args.policy, seed=args.seed).fit(
            _tables_arg(args.table))
        _out(f"wrote {rfp.save(args.output)}")
        return EXIT_OK
    if args.rel_command == "generate":
        from ectype.io import write_table

        rfp = rel.load_relational(_existing(args.fingerprint, "relational fingerprint"))
        tables = rel.RelationalGenerator(rfp).generate(n_root=args.rows, seed=args.seed)
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            path = write_table(df, out_dir / f"{name}.{args.format}")
            _out(f"wrote {df.height} rows to {path}")
        return EXIT_OK
    rfp = rel.load_relational(_existing(args.fingerprint, "relational fingerprint"))
    report = rel.validate_relational(rfp, _tables_arg(args.table))
    _out(report.summary())
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=2, default=str),
                                   encoding="utf-8")
    return EXIT_OK if report.relational_passed else EXIT_FAILED


def cmd_timeseries(args: argparse.Namespace) -> int:
    from ectype.io import write_table
    from ectype.temporal.pipeline import generate_temporal

    fp = _load_fp(args.fingerprint)
    req: dict[str, Any] = {}
    if args.count_policy is not None:
        req["count_policy"] = args.count_policy
    if args.entities is not None:
        req["n_entities"] = args.entities
    for key in ("start", "end", "periods", "freq", "rows"):
        val = getattr(args, key)
        if val is not None:
            req["n_rows" if key == "rows" else key] = val
    df = generate_temporal(fp, seed=args.seed, **req)
    out = write_table(df, args.output)
    _out(f"wrote {df.height} rows to {out}")
    return EXIT_OK


# Small helpers
# ---------------------------------------------------------------------------------------------


def _is_terminal(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _out(text: str = "") -> None:
    sys.stdout.write(text + ("" if text.endswith("\n") else "\n"))


def _existing(path: str | Path, what: str = "file") -> Path:
    """An input file named on the command line: missing is a usage error (exit 2); a directory
    cannot be read (exit 3)."""
    p = Path(path)
    if not p.exists():
        raise UsageError(f"{what} not found: {path}")
    if p.is_dir():
        raise InputError(f"cannot read {what} {path}: it is a directory, not a file")
    return p


def _read_table(path: str | Path, what: str) -> Any:
    """Read an input table; a file that is not a readable table is an input error (exit 3)."""
    import warnings

    from ectype.io import read_table
    from ectype.io.adapters import TextColumnWarning

    p = _existing(path, what)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", TextColumnWarning)
            table = read_table(p)
        for w in caught:
            if issubclass(w.category, TextColumnWarning):
                print(f"{PROG}: warning: {w.message}", file=sys.stderr)
            else:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        return table
    except (EctypeError, MemoryError):
        raise
    except Exception as exc:  # noqa: BLE001 - the reader's own error, named on one line
        raise InputError(f"cannot read {what} {path}: {type(exc).__name__}: "
                         f"{_one_line(exc)}") from exc


def _read_json(path: str, what: str) -> Any:
    p = _existing(path, what)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read {what} {path}: not valid JSON ({exc})") from exc


def _load_fp(path: str) -> Any:
    from ectype.fingerprint.core import Fingerprint

    return Fingerprint.load(_existing(path, "fingerprint"))


def _split_assignment(text: str, flag: str) -> tuple[str, str]:
    if "=" not in text:
        raise UsageError(f"{flag} expects NAME=VALUE, got {text!r}")
    name, value = text.split("=", 1)
    name, value = name.strip(), value.strip()
    if not name or not value:
        raise UsageError(f"{flag} expects NAME=VALUE, got {text!r}")
    return name, value


def _parse_overrides(items: Sequence[str]) -> dict[str, dict[str, Any]]:
    from ectype.types import LogicalType, Role

    types = {t.value for t in LogicalType}
    roles = {r.value for r in Role}
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        col, spec = _split_assignment(item, "--override")
        ltype, _, role = spec.partition(":")
        ltype, role = ltype.strip().lower(), role.strip().lower()
        entry: dict[str, Any] = {}
        if ltype:
            if ltype not in types:
                raise UsageError(f"--override {item!r}: unknown logical type {ltype!r} "
                                 f"(choose from {', '.join(sorted(types))})")
            entry["logical_type"] = ltype
        if role:
            if role not in roles:
                raise UsageError(f"--override {item!r}: unknown role {role!r} "
                                 f"(choose from {', '.join(sorted(roles))})")
            entry["role"] = role
        if not entry:
            raise UsageError(f"--override {item!r} sets nothing")
        out.setdefault(col, {}).update(entry)
    return out


def _write_atomic(fp: Any, target: Path) -> Path:
    """Save a fingerprint via a temp file in the same directory, then replace ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        fp.save(tmp)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return target


# ---------------------------------------------------------------------------------------------
# Minimal YAML emitter (block style; JSON-compatible scalars)
# ---------------------------------------------------------------------------------------------

_PLAIN = re.compile(r"^[A-Za-z_./][A-Za-z0-9_./ +\-()]*$")
_RESERVED = {"y", "n", "yes", "no", "on", "off", "true", "false", "null", "none", "~"}


def _yaml_scalar(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return ".nan"
        if math.isinf(v):
            return ".inf" if v > 0 else "-.inf"
        return repr(v)
    s = str(v)
    if (_PLAIN.match(s) and s.lower() not in _RESERVED and not s.endswith(" ")
            and ": " not in s and " #" not in s):
        return s
    return json.dumps(s, ensure_ascii=False)


def _yaml_key(k: Any) -> str:
    return _yaml_scalar(str(k))


def _yaml_lines(obj: Any, indent: int) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = _yaml_key(k)
            if isinstance(v, dict) and v:
                lines.append(f"{pad}{key}:")
                lines.extend(_yaml_lines(v, indent + 2))
            elif isinstance(v, (list, tuple)) and v:
                lines.append(f"{pad}{key}:")
                lines.extend(_yaml_lines(list(v), indent + 2))
            else:
                lines.append(f"{pad}{key}: {_yaml_inline(v)}")
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            if isinstance(v, dict) and v:
                sub = _yaml_lines(v, indent + 2)
                lines.append(f"{pad}- {sub[0].lstrip()}")
                lines.extend(sub[1:])
            elif isinstance(v, (list, tuple)) and v:
                sub = _yaml_lines(list(v), indent + 2)
                lines.append(f"{pad}- {sub[0].lstrip()}")
                lines.extend(sub[1:])
            else:
                lines.append(f"{pad}- {_yaml_inline(v)}")
    else:
        lines.append(f"{pad}{_yaml_inline(obj)}")
    return lines


def _yaml_inline(v: Any) -> str:
    if isinstance(v, dict):
        return "{}"
    if isinstance(v, (list, tuple)):
        return "[]"
    return _yaml_scalar(v)


def to_yaml(obj: Any) -> str:
    """Render JSON-like data as block-style YAML (no external dependency)."""
    return "\n".join(_yaml_lines(obj, 0)) + "\n"


# ---------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------


def _public_manifest(fp: Any) -> dict[str, Any]:
    """The manifest as JSON data. Sealed targets are never included (counts/families only)."""
    m = fp.manifest.model_dump(mode="json")
    targets = m.get("targets", {})
    m["targets"] = {k: v for k, v in targets.items()
                    if k in {"calibration_ref", "n_calibration", "n_sealed", "sealed_families",
                             "sealed_fraction", "seal_hash", "partition_seed"}}
    return m


def _transform_model(t: Any, m: Any) -> str:
    """The effective model of a column computed by a structural transform, for the summary's
    column table: ``"start + delta (gamma)"`` for a difference (the hidden delta is what is
    modeled, with that marginal) or ``"qty * price"`` for an identity (nothing is modeled)."""
    if t.kind == "difference" and len(t.inputs) == 1:
        spec = m.model.marginals.get(str(t.params.get("latent")))
        op = "+" if t.params.get("sign", 1) == 1 else "-"
        return f"{t.inputs[0]} {op} delta ({spec.kind if spec is not None else '?'})"
    if t.kind == "identity" and len(t.inputs) == 2:
        return f"{t.inputs[0]} {t.params.get('op', '?')} {t.inputs[1]}"
    if t.kind == "copy" and len(t.inputs) == 1:
        spec = m.model.marginals.get(str(t.params.get("latent")))
        return (f"copy of {t.inputs[0]} where it agrees, else "
                f"{spec.kind if spec is not None else '?'}")
    return f"{t.kind}({', '.join(t.inputs)})"


def _transform_rule(t: Any, m: Any) -> str:
    """One line on how a structural transform computes its target."""
    if t.kind == "difference" and len(t.inputs) == 1:
        latent = str(t.params.get("latent"))
        spec = m.model.marginals.get(latent)
        op = "+" if t.params.get("sign", 1) == 1 else "-"
        support = ("signed delta (the source's out-of-order rows are kept)"
                   if t.params.get("signed") is True else "delta >= 0")
        return (f"{t.target} = {t.inputs[0]} {op} delta, {support} modeled as "
                f"{spec.kind if spec is not None else '?'} (hidden column {latent})")
    if t.kind == "identity" and len(t.inputs) == 2:
        dec = t.params.get("decimals")
        rounding = "" if dec is None else f", rounded to {dec} decimals"
        return f"{t.target} = {t.inputs[0]} {t.params.get('op', '?')} {t.inputs[1]}{rounding}"
    if t.kind == "copy" and len(t.inputs) == 1:
        latent = str(t.params.get("latent"))
        spec = m.model.marginals.get(latent)
        f = t.inputs[0]
        if t.params.get("scale", 1) != 1:
            f = f"{f} * {t.params['scale']}"
        if t.params.get("decimals") is not None:
            f = f"round({f}, {t.params['decimals']})"
        share = next((r.get("agreement") for r in
                      m.diagnostics.get("copies", {}).get("applied", [])
                      if r.get("column") == t.target), None)
        on = f"on {float(share):.1%} of rows" if share is not None else "on most rows"
        return (f"{t.target} equals {f} {on} (a near-copy): {f} where the hidden column "
                f"{latent} is empty, else that column, modeled as "
                f"{spec.kind if spec is not None else '?'}")
    return f"{t.target} = {t.kind}({', '.join(t.inputs)}) (not understood by this engine)"


def _summary(fp: Any) -> str:
    m = fp.manifest
    t = m.targets
    lines = [
        f"Fingerprint: {m.dataset.name}",
        f"  format version : {m.fingerprint_version}",
        f"  engine version : {m.provenance.engine_version}",
        f"  created        : {m.provenance.created_at}",
        f"  source         : {m.dataset.source_records} rows x {m.dataset.source_columns} columns",
        f"  policy         : {m.disclosure_policy.profile}"
        + (" (SENSITIVE)" if m.disclosure_policy.sensitive else ""),
        f"  joint model    : {m.model.joint.kind if m.model.joint else 'none'}",
        f"  targets        : {t.n_calibration} calibration, {t.n_sealed} sealed",
    ]
    limits = ((getattr(fp, "diagnostics", None) or {}).get("joint") or {}).get("limits") or {}
    if limits.get("note"):
        lines.insert(-1, f"  joint limits   : {limits['note']}")
    for note in _budget_notes(fp):
        lines.insert(-1, f"  budget         : {note}")
    if t.sealed_families:
        lines.append(f"  sealed families: {', '.join(t.sealed_families)}")
    needs = fp.manifest.model_dump(mode="json").get("requires") or []
    if needs:
        lines.append(f"  requires       : {', '.join(needs)} (ADR-0028)")
    lines.append(f"  constraints    : {len(m.constraints.confirmed)} confirmed, "
                 f"{len(m.constraints.suggested)} suggested")
    if m.temporal is not None and m.temporal.enabled:
        shape = m.temporal.model_dump(mode="json").get("shape") or {}
        lines.append(f"  temporal model : {m.temporal.model_dump(mode='json').get('kind')}, "
                     f"time {shape.get('time_col')!r}"
                     + (f", entity {shape.get('entity_col')!r}" if shape.get("entity_col")
                        else ""))
    for s in fp.temporal_suggestions:
        lines.append(f"  suggested      : {s.id} {s.summary()} (not applied). {s.what_for()}")
        note = s.grid_note()
        if note:
            lines.append(f"                   {note}")
    transforms = {t.target: t for t in m.model.transforms}
    if transforms:
        kinds = [t.kind for t in transforms.values()]
        lines.append("  transforms     : " + ", ".join(
            f"{kinds.count(k)} {k}" for k in dict.fromkeys(kinds)))
    summed = {c: x for x in m.model.sums
              for c in (x.parts if x.mode in ("split", "ratio")
                        else [x.total] if x.mode == "sum" else [])}
    if m.model.sums:
        modes = [x.mode for x in m.model.sums]
        lines.append("  sums           : " + ", ".join(
            f"{modes.count(k)} {k}" for k in dict.fromkeys(modes)))
    if m.model.coordinates:
        lines.append("  coordinates    : " + ", ".join(
            f"({x.latitude}, {x.longitude})" for x in m.model.coordinates))
    lines.append("")
    lines.append("Columns:")
    width = max([len(c.name) for c in m.columns] + [4])
    lines.append(f"  {'name':<{width}}  {'type':<11}  {'role':<10}  {'nulls':>6}  model")
    looked_up = {a.column: g.key for g in m.model.entities for a in g.attributes}
    paired = {**{x.latitude: x.longitude for x in m.model.coordinates},
              **{x.longitude: x.latitude for x in m.model.coordinates}}
    followed = {g.anchor.column: g.key for g in m.model.entities if g.anchor is not None}
    for c in m.columns:
        spec = m.model.marginals.get(c.name) or m.model.identifiers.get(c.name)
        model = spec.kind if spec is not None else ("constant" if c.name in m.model.constants
                                                    else "-")
        if any(d.column == c.name for d in m.model.derived):
            model = "derived"
        if c.name in looked_up:
            model = f"{model}; attribute of {looked_up[c.name]}"
        if c.name in followed:
            model = f"{model}; anchor of {followed[c.name]}"
        if c.name in m.model.references:
            model = f"group sizes ({model}), fresh keys"
        if c.name in transforms:
            model = _transform_model(transforms[c.name], m)
        if c.name in summed:
            model = ("share of its total" if summed[c.name].mode == "split"
                     else f"{summed[c.name].total} times a ratio"
                     if summed[c.name].mode == "ratio" else "sum of its parts")
        if c.name in paired:
            model = f"one place with {paired[c.name]}"
        lines.append(f"  {c.name:<{width}}  {c.logical_type.value:<11}  {c.role.value:<10}  "
                     f"{c.null_fraction:>6.1%}  {model}")
    if transforms:
        rows = [(t.target, t.kind, ", ".join(t.inputs), _transform_rule(t, m))
                for t in m.model.transforms]
        w = [max(len(r[i]) for r in [("target", "kind", "inputs"), *rows]) for i in range(3)]
        lines.append("")
        lines.append("Transforms:")
        lines.append(f"  {'target':<{w[0]}}  {'kind':<{w[1]}}  {'inputs':<{w[2]}}  rule")
        for target, kind, inputs, rule in rows:
            lines.append(f"  {target:<{w[0]}}  {kind:<{w[1]}}  {inputs:<{w[2]}}  {rule}")
    if m.model.orderings:
        lines.append("")
        lines.append("Orderings (enforced by redrawing the target from its truncated marginal):")
        for o in m.model.orderings:
            op = "<" if o.strict else "<="
            parts = [f"{b} {op} {o.target}" for b in o.lower] \
                + [f"{o.target} {op} {b}" for b in o.upper]
            lines.append(f"  {o.target}: {', '.join(parts)}  ({o.method})")
    if m.model.calendars:
        lines.append("")
        lines.append("Calendars (rows moved by whole days onto the column's weekly profile):")
        for cal in m.model.calendars:
            tied = f"  tied to {', '.join(cal.anchors)}" if cal.anchors else ""
            shares = "  follows its anchors only"
            if cal.profile:
                shares = "  shares by day number mod 7: " + " ".join(
                    f"{x:.3f}" for x in cal.profile)
            lines.append(f"  {cal.column}:{shares}{tied}")
    if m.model.intraday:
        lines.append("")
        lines.append("Time of day (restored after decoding; the day is kept):")
        for d in m.model.intraday:
            parts = [f"step {d.step} {'min' if d.unit == 'hhmm' else 'us'}"]
            if d.levels:
                parts.append("heaping " + ", ".join(f"{w:.1%} at {lv:g}" for lv, w in d.levels))
            if d.profile:
                parts.append(f"day shape in {d.bins} parts"
                             + (" by weekday" if d.slots > 1 else ""))
            if d.anchors:
                parts.append(f"tied to {', '.join(d.anchors)}")
            lines.append(f"  {d.column}: " + "; ".join(parts))
    if m.model.entities:
        lines.append("")
        lines.append("Entity groups (attributes are read from their key; the key follows "
                     "its anchor):")
        for g in m.model.entities:
            lines.append("  " + _entity_line(g))
    if m.model.sums:
        from ectype.profiling.sums import sum_text

        lines.append("")
        lines.append("Sums (computed after decoding; split: the parts from the total and "
                     "their modeled shares, sum: the total from its parts):")
        for x in m.model.sums:
            lines.append(f"  {x.mode:<5}  {sum_text(x)}")
    if m.model.derived:
        lines.append("")
        lines.append("Derived:")
        for d in m.model.derived:
            lines.append(f"  {d.column} = {d.expression}")
    from ectype.fingerprint.levels import level_lines

    lines.append("")
    lines.append("Privacy level:")
    lines.extend(f"  {line}" for line in level_lines(m, fp))
    warnings = list(m.disclosure_diagnostics.warnings)
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in warnings)
    return "\n".join(lines) + "\n"


def _entity_line(group: Any) -> str:
    """``key -> attributes (anchor: column)`` for one entity group."""
    attrs = ", ".join(a.column for a in group.attributes) or "(no looked-up attribute)"
    anchor = f" (anchor: {group.anchor.column})" if group.anchor is not None else ""
    return f"{group.key} -> {attrs}{anchor}"


# ---------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------


#: the disclosure levels, from the least to the most withheld (ADR-0029)
_LEVEL_CHOICES = ["research", "standard", ENTITY_LEVEL, "strict"]


def _privacy_unit_option(value: str | None) -> list[str] | None:
    """``--privacy-unit``: the column(s) whose distinct values are the entities, separated by
    commas (none: the level's own sources)."""
    if value is None:
        return None
    names = [v.strip() for v in str(value).split(",") if v.strip()]
    if not names:
        raise UsageError("--privacy-unit needs column names")
    return names


def cmd_profile(args: argparse.Namespace) -> int:
    from ectype.profiler import Profiler

    if not 0.0 <= args.sealed_fraction <= 1.0:
        raise UsageError("--sealed-fraction must be between 0 and 1")
    src = _existing(args.input, "input")
    overrides = _parse_overrides(args.override)
    derived = dict(_split_assignment(d, "--derived") for d in args.derived)
    entities: dict[str, list[str]] = {}
    for item in args.entity:
        key, attrs = _split_assignment(item, "--entity")
        names = [a.strip() for a in attrs.split(",") if a.strip()]
        if not names:
            raise UsageError(f"--entity {item!r}: no attribute columns (KEY=ATTR[,ATTR...])")
        entities.setdefault(key, []).extend(names)
    if entities and args.structure == "off":
        raise UsageError("--entity declares an entity group, which --structure off disables")
    coordinates: str | list[tuple[str, str]] = "off" if args.no_coordinates else "auto"
    if args.coordinates:
        if args.no_coordinates:
            raise UsageError("--coordinates and --no-coordinates cannot be used together")
        if args.structure == "off":
            raise UsageError("--coordinates declares a coordinate pair, which --structure off "
                             "disables")
        coordinates = []
        for item in args.coordinates:
            halves = [c.strip() for c in item.split(",")]
            if len(halves) != 2 or not all(halves):
                raise UsageError(f"--coordinates {item!r}: give two columns, LATITUDE,LONGITUDE")
            coordinates.append((halves[0], halves[1]))
    temporal: Any = None
    if args.temporal is not None:
        from ectype.temporal.suggest import parse_cli_option
        try:
            temporal = parse_cli_option(args.temporal) or "auto"
        except ProfilingError as e:
            raise UsageError(str(e)) from None
    profiler = Profiler(
        policy=args.policy, sealed_fraction=args.sealed_fraction, seed=args.seed,
        overrides=overrides or None, constraints=args.constraint or None,
        derived=derived or None, joint=args.joint,
        name=args.name or "dataset", structure=args.structure, entities=entities or None,
        joint_options=dict(_joint_option(o) for o in args.joint_option) or None,
        effort=args.effort, coordinates=coordinates,
        rare_stand_ins=args.rare_stand_ins, email_domains=args.email_domains,
        copies="off" if args.no_copies else "auto", temporal=temporal,
        suggest_temporal=not args.no_temporal_suggestions,
        quality="auto" if args.quality else "off",
        privacy_unit=_privacy_unit_option(args.privacy_unit),
    )
    show = args.progress if args.progress is not None else _is_terminal(sys.stderr)
    printer = _ProgressPrinter(show)
    if show and src.stat().st_size >= PROGRESS_READ_BYTES:
        printer.say(f"reading {src.name} ({src.stat().st_size / 2**20:,.0f} MB)")
    profiler.progress = printer
    fp = profiler.fit(_read_table(src, "input"))
    out = fp.save(args.output)
    m = fp.manifest
    _out(f"wrote {out}")
    if not args.name:
        # the file's name is shown here only, never stored: it can name a client or a project
        _out(f"  name: {m.dataset.name} (give the fingerprint a name with --name "
             f"{shlex.quote(src.stem)})")
    _out(f"  {m.dataset.source_records} rows x {m.dataset.source_columns} columns, "
         f"policy={m.disclosure_policy.profile}, "
         f"targets={m.targets.n_calibration} calibration + {m.targets.n_sealed} sealed")
    _out(f"  {_joint_line(fp)}")
    for note in _budget_notes(fp):
        _out(f"  budget: {note}")
    if m.constraints.suggested:
        _out(f"  {len(m.constraints.suggested)} suggested constraints "
             f"(review with: {PROG} constraints {out} --list)")
    pseudonyms = [c.name for c in m.columns if c.role.value == "pseudonym"]
    if pseudonyms:
        _out(f"  pseudonymised (values replaced by stand-in tokens): {', '.join(pseudonyms)} "
             f"(keep real values with --override COLUMN=:feature)")
    if m.model.references:
        _out(f"  reference keys (repeat structure kept, fresh key values): "
             f"{', '.join(m.model.references)} (model the values with --override "
             f"COLUMN=:feature)")
    for g in m.model.entities:
        _out(f"  entity group: {_entity_line(g)}")
    for x in m.model.coordinates:
        _out(f"  coordinates: ({x.latitude}, {x.longitude}) modelled as one place (turn off "
             f"with --no-coordinates)")
    if m.temporal is not None and m.temporal.enabled:
        sec = m.temporal.model_dump(mode="json")
        shape = sec.get("shape") or {}
        _out(f"  temporal model: {sec.get('kind')} (time {shape.get('time_col')!r}"
             + (f", entity {shape.get('entity_col')!r}" if shape.get("entity_col") else "")
             + f"; generate with: {PROG} timeseries {out} -o OUT --periods N)")
        if sec.get("kind") == "panel":
            for line in sec.get("description") or []:
                _out(f"    {line}")
    for s in fp.temporal_suggestions:
        _out(f"  suggested ({s.id}): {s.summary()} (not applied)")
        note = s.grid_note(src.name)
        if note:
            _out(f"    {note}")
        _out(f"    {s.what_for(f'{PROG} profile {src.name} -o OUT.dfp --temporal')}")
    from ectype.fingerprint.levels import level_lines

    for line in level_lines(m, fp):
        _out(f"  level: {line}")
    told = getattr(fp, "size_rule", None)
    if told:
        # (ADR-0029: said here, never stored: the file's row count is the rows the fit kept)
        _out(f"  size rule: {told['rows_left_out']} rows of {told['units_trimmed']} "
             f"privacy unit(s) larger than the minimum-th largest were left out of the fit "
             f"(not stored in the fingerprint)")
    for w in m.disclosure_diagnostics.warnings:
        _out(f"  warning: {w}")
    q = fp.quality
    if q is not None:
        for line in q.summary(3).splitlines():
            _out(f"  {line}")
        if not q.stored:
            _out(f"    {_not_stored_line(m.disclosure_policy.profile, src.name)}")
        else:
            if q.withheld:
                _out(f"    {_withheld_line(q.withheld, q.min_count, src.name)}")
            _out(f"    (the whole analysis: {PROG} quality {out}; the page: {PROG} report {out})")
    return EXIT_OK


NO_RECORD = ("the fingerprint holds no quality analysis (it is stored only under the research "
             "policy, and not with --no-quality or by an older engine)")


def _not_stored_line(policy: str, data: str) -> str:
    """Under standard and strict: the analysis stays with the data (ADR-0027, section 4)."""
    return (f"(computed from the data; under the {policy} policy it is not stored in the "
            f"fingerprint. See it again with {PROG} quality {data}, example rows with "
            f"--details OUT.html)")


def _withheld_line(k: int, m: int, data: str) -> str:
    """What the fingerprint leaves out, for the owner at fit time (ADR-0027, section 4)."""
    what = "finding" if k == 1 else "findings"
    verb = "is" if k == 1 else "are"
    return (f"{k} {what} on fewer than {m} rows {verb} not stored in the fingerprint; see "
            f"them with {PROG} quality {data}")


def _quality_text(q: Any) -> str:
    """The whole stored analysis as text (``ectype inspect``, ``ectype quality``)."""
    from ectype.quality import CANNOT

    if getattr(q, "error", ""):
        return ("Data quality\n  the analysis could not be completed when the fingerprint was "
                f"fitted: {q.error}\n")
    lines = ["Data quality", f"  {CANNOT}",
             f"  rows checked: every row ({q.rows:,}) for the checks of single columns, "
             f"duplicates and panels; {q.rows_checked.get('fit', q.rows):,} for the relations "
             f"between columns"]
    for p in q.pillars:
        if p.score is None:
            word = "not applicable" if p.status == "not_applicable" else "not measured"
            lines.append(f"  {p.title}: {word} ({p.reason})")
            # (a stated finding, such as a tendency, can exist where nothing is scored)
            for f in p.findings:
                lines.append(f"    . {f.text}  [{f.check}, stated]")
            continue
        lines.append(f"  {p.title}: {p.score}  (R={p.R:.4g}, C={p.C:.4g}, E={p.E:.4g}, "
                     f"K={p.K})  {p.question}")
        scored = [f for f in p.findings if f.scored]
        stated = [f for f in p.findings if not f.scored]
        for f in scored[:15]:
            lines.append(f"    - {f.text}  [{f.check}, weight {f.weight:g}, "
                         f"{f.points:.3g} points]")
        if len(scored) > 15:
            lines.append(f"    ... and {len(scored) - 15} more")
        for f in stated[:8]:
            lines.append(f"    . {f.text}  [{f.check}, stated]")
        if len(stated) > 8:
            lines.append(f"    . ... and {len(stated) - 8} more stated")
        for word, status in (("not applicable", "not_applicable"), ("not run", "not_run")):
            idle = [c for c in p.checks if c.status == status and c.reason]
            if idle:
                lines.append(f"    {word}: " + "; ".join(f"{c.check} ({c.reason})"
                                                      for c in idle))
    if q.findings_not_listed:
        lines.append(f"  {q.findings_not_listed} findings that flag the least are not listed")
    return "\n".join(lines) + "\n"


def cmd_inspect(args: argparse.Namespace) -> int:
    from ectype.errors import UnsupportedFeatureError

    try:
        fp = _load_fp(args.fingerprint)
    except UnsupportedFeatureError as e:
        # describe what can be read without the model (ADR-0028), then fail as load does
        from ectype.fingerprint.container import read_header

        raw = read_header(args.fingerprint)
        given = raw.get("provenance")
        prov: dict[str, Any] = given if isinstance(given, dict) else {}
        _out("\n".join([
            f"Fingerprint: {e.name or '?'}",
            f"  format version : {e.format_version or '?'}",
            f"  engine version : {e.written_by or '?'}",
            f"  created        : {prov.get('created_at', '?')}",
            f"  requires       : {', '.join(str(x) for x in raw.get('requires') or [])}",
            f"  not known here : {', '.join(e.features)} (read it with ectype "
            f"{e.written_by or 'a newer version'} or later)",
        ]))
        raise
    q = fp.quality
    if args.format in ("json", "yaml"):
        doc = _public_manifest(fp)
        if q is not None:
            # (the data quality record, ADR-0027: kept with the fingerprint's diagnostics)
            doc["quality"] = q.to_dict()
        _out(json.dumps(doc, indent=2, ensure_ascii=False) if args.format == "json"
             else to_yaml(doc))
    else:
        _out(_summary(fp))
        if q is not None:
            _out(_quality_text(q))
        else:
            _out(f"Data quality: {NO_RECORD}.")
    return EXIT_OK


def cmd_quality(args: argparse.Namespace) -> int:
    """The data quality analysis of a fingerprint, or of a table (fitted in memory first);
    with --details, a local page of examples read from the table (not for sharing)."""
    from ectype.profiler import Profiler

    src = _existing(args.input, "input")
    fp: Any
    data: Any = None
    if src.suffix.lower() == ".dfp":
        if args.details:
            raise UsageError("--details reads the data again: give the table as INPUT and "
                             "the fingerprint with --fingerprint")
        fp = _load_fp(str(src))
    else:
        data = _read_table(src, "input")
        policy = args.policy
        seed = 0
        if args.fingerprint:
            # fitted again in memory with the fingerprint's policy and seed: the exact
            # findings come from the data, never from the file
            given = _load_fp(args.fingerprint)
            policy = policy or given.manifest.disclosure_policy.profile
            seed = int(given.manifest.provenance.fit_seed or 0)
            if policy == "custom":
                policy = given.manifest.disclosure_policy
        fp = Profiler(policy=policy or "standard", seed=seed).fit(data)
    q = fp.quality
    if q is None:
        raise UsageError(f"{NO_RECORD}; see it with {PROG} quality DATA")
    if args.details:
        from ectype.quality import details

        page = details(data, fp, args.details)
        _out(f"wrote {page} (it holds values from the data: keep it local, do not share it)")
    if args.json:
        Path(args.json).write_text(json.dumps(q.to_dict(), indent=2, ensure_ascii=False),
                                   encoding="utf-8")
        _out(f"wrote {args.json}")
    if not q.stored:
        _out("Computed from the data (exact counts); under this policy the analysis is not "
             "stored in the fingerprint.")
    _out(_quality_text(q))
    if data is not None and q.stored and q.min_count > 1 and q.exact_findings:
        stored = {(f.check, tuple(f.columns)) for f in q.findings}
        _out("Computed from the data (exact counts; the fingerprint stores counts rounded to "
             f"multiples of {q.min_count} and leaves out findings on fewer than "
             f"{q.min_count} rows):")
        for f in q.exact_findings:
            if not f.scored and f.basis == "columns":
                continue
            mark = "" if (f.check, tuple(f.columns)) in stored else "  [not stored]"
            _out(f"  - {f.text}{mark}")
    return EXIT_OK


def cmd_constraints(args: argparse.Namespace) -> int:
    if args.confirm and not (args.output or args.in_place):
        raise UsageError("--confirm needs -o/--output OUT.dfp or --in-place")
    if args.output and args.in_place:
        raise UsageError("use either -o/--output or --in-place, not both")
    fp = _load_fp(args.fingerprint)
    for cid in args.confirm:
        fp = fp.confirm_constraint(cid)
    aliases = fp.constraint_aliases()
    if args.confirm:
        target = Path(args.fingerprint) if args.in_place else Path(args.output)
        _write_atomic(fp, target)
        _out(f"confirmed {len(args.confirm)} constraint(s): {', '.join(args.confirm)}")
        _out(f"wrote {target}")
    if args.list or not args.confirm:
        c = fp.manifest.constraints
        width = max([len(a) for a in aliases.values()] + [12])
        idw = max([len(x.id) for x in [*c.confirmed, *c.suggested]] + [6]) + 2

        def name(cid: str) -> str:
            alias = aliases.get(cid, cid)
            stored = f"({cid})" if alias != cid else ""
            return f"{alias:<{width}} {stored:<{idw}}"

        _out(f"Confirmed constraints ({len(c.confirmed)}):")
        if not c.confirmed:
            _out("  (none)")
        for x in c.confirmed:
            _out(f"  {name(x.id)} {x.severity.value:<5} {x.enforcement.value:<10} "
                 f"{x.expression}")
        _out(f"Suggested constraints ({len(c.suggested)}):")
        if not c.suggested:
            _out("  (none)")
        for s in c.suggested:
            _out(f"  {name(s.id)} {s.family:<10} {s.confidence_label:<6} "
                 f"support={s.support} violations={s.violations}  {s.expression}")
        if c.confirmed or c.suggested:
            _out("(alias, then stored id; --confirm accepts either)")
    return EXIT_OK


def cmd_generate(args: argparse.Namespace) -> int:
    from ectype.generation.generator import Generator

    if args.rows < 0:
        raise UsageError("--rows must be >= 0")
    if args.chunk_size is not None and args.chunk_size <= 0:
        raise UsageError("--chunk-size must be > 0")
    out = Path(args.output)
    fmt = _OUTPUT_FORMATS.get(out.suffix.lower())
    if fmt is None:
        raise UsageError(f"unsupported output extension {out.suffix or '(none)'!r}; "
                         f"use one of {', '.join(sorted(_OUTPUT_FORMATS))}")
    gen = Generator.from_fingerprint(_load_fp(args.fingerprint))
    manifest: GenerationManifest | None
    if fmt in ("parquet", "csv"):
        manifest = gen.generate_to(out, args.rows, args.seed, chunk_size=args.chunk_size,
                                   format=fmt)
    else:
        from ectype.io import write_table

        df = gen.generate(args.rows, args.seed, chunk_size=args.chunk_size)
        write_table(df, out, format=fmt)
        manifest = gen.last_manifest
        if manifest is not None:
            manifest.output_path = str(out)
            manifest.format = fmt
    if args.manifest:
        if manifest is None:
            raise EctypeError("generator did not produce a run manifest")
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        manifest.to_json(args.manifest)
    _out(f"wrote {args.rows} rows to {out}")
    if manifest is not None:
        _out(f"  seed={manifest.seed} chunk_size={manifest.chunk_size} "
             f"chunks={manifest.n_chunks} acceptance={manifest.acceptance_rate:.3f} "
             f"time={manifest.wall_time_s:.2f}s")
        for note in manifest.notes:
            _out(f"  note: {note}")
    if args.manifest:
        _out(f"  manifest: {args.manifest}")
    return EXIT_OK


def _sensitivity(value: str) -> str:
    from ectype.fingerprint.comparison import resolve_sensitivity

    try:
        resolve_sensitivity(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def _sensitivity_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """``{"sensitivity": ...}`` unless the default was kept (so the call stays minimal)."""
    value = getattr(args, "sensitivity", "standard")
    return {} if value == "standard" else {"sensitivity": value}


def cmd_validate(args: argparse.Namespace) -> int:
    from ectype.validation.validator import validate

    fp = _load_fp(args.fingerprint)
    syn = _read_table(args.synthetic, "synthetic data")
    hold = _read_table(args.holdout, "holdout data") if args.holdout else None
    report = validate(fp, syn, holdout=hold, **_sensitivity_kwargs(args))
    _out(report.summary())
    if args.json:
        report.to_json(args.json)
        _out(f"wrote {args.json}")
    if args.html:
        report.to_html(args.html)
        _out(f"wrote {args.html}")
    passed = bool(report.passed)
    _out("RESULT: PASSED" if passed else "RESULT: FAILED")
    return EXIT_OK if passed else EXIT_FAILED


def _drift_found(report: Any) -> bool:
    for attr in ("drift_detected", "drifted", "has_drift"):
        v = getattr(report, attr, None)
        if v is not None:
            return bool(v() if callable(v) else v)
    passed = getattr(report, "passed", None)
    return passed is not None and not bool(passed)


def cmd_compare(args: argparse.Namespace) -> int:
    from ectype.fingerprint.comparison import compare

    a = _load_fp(args.a)
    b = _load_fp(args.b)
    report = compare(a, b, **_sensitivity_kwargs(args))
    _out(report.summary())
    if args.json:
        report.to_json(args.json)
        _out(f"wrote {args.json}")
    if args.html:
        report.to_html(args.html)
        _out(f"wrote {args.html}")
    drift = _drift_found(report)
    passed = getattr(report, "passed", None)
    inconclusive = not drift and passed is not None and not bool(passed)
    if drift:
        _out("RESULT: DRIFT")
    elif inconclusive:
        errors = getattr(report, "errors", None) or []
        _out(f"RESULT: INCONCLUSIVE ({len(errors)} target(s) could not be compared; no drift "
             f"found among the rest)")
    else:
        _out("RESULT: NO DRIFT")
    # fail closed: an inconclusive comparison is not evidence of "no drift"
    return EXIT_FAILED if ((drift or inconclusive) and args.fail_on_drift) else EXIT_OK


def cmd_schema(args: argparse.Namespace) -> int:
    from ectype.fingerprint.schema import manifest_json_schema

    text = json.dumps(manifest_json_schema(), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        _out(f"wrote {p}")
    else:
        sys.stdout.write(text)
    return EXIT_OK


def cmd_report(args: argparse.Namespace) -> int:
    """``ectype report``: the one-page profile report of a fingerprint (or of a table, fitted
    in memory first), or the comparison page of two fingerprints. A thin wrapper of
    :func:`ectype.reporting.report` and :func:`ectype.reporting.compare_report`."""
    from ectype.reporting import MIN_MAX_BYTES, compare_report, report

    if len(args.input) > 2:
        raise UsageError("report takes one input, or two fingerprints to compare, not "
                         f"{len(args.input)}")
    inputs = [_existing(i, "input") for i in args.input]
    src = inputs[0]
    two = len(inputs) == 2
    is_fp = src.suffix.lower() == ".dfp"
    if two:
        tables = [str(i) for i in inputs if i.suffix.lower() != ".dfp"]
        if tables:
            raise UsageError("a comparison takes two fingerprints (.dfp); fit "
                             f"{' and '.join(tables)} first with `ectype profile`")
        for flag, given in (("--columns", args.columns is not None),
                            ("--detail", args.detail != "auto"),
                            ("--policy", args.policy is not None)):
            if given:
                raise UsageError(f"{flag} applies to the report of one input, not to a "
                                 "comparison of two fingerprints")
    else:
        if args.sensitivity != "standard":
            raise UsageError("--sensitivity applies to a comparison of two fingerprints")
        if is_fp and args.policy is not None:
            raise UsageError("--policy applies to a table, which is fitted first; a "
                             "fingerprint keeps the policy it was fitted under")
    default = f"{src.stem}-vs-{inputs[1].stem}-report.html" if two else f"{src.stem}-report.html"
    out = Path(args.output) if args.output else Path(default)
    if out.suffix.lower() not in (".html", ".htm"):
        raise UsageError(f"the output must end in .html or .htm: {out}")
    if args.max_bytes is not None and args.max_bytes < MIN_MAX_BYTES:
        raise UsageError(f"--max-bytes must be at least {MIN_MAX_BYTES}, not {args.max_bytes}")

    def write(target: Path, text: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def kb(size: int) -> str:
        return (f"{size / 1_000_000:.1f} MB" if size >= 1_000_000
                else f"{max(1, round(size / 1000))} KB")

    if two:
        budget = {"max_bytes": args.max_bytes} if args.max_bytes is not None else {}
        cmp_ = compare_report(inputs[0], inputs[1], title=args.title, **budget,
                              **_sensitivity_kwargs(args))
        write(out, cmp_.to_html_string())
        if args.json:
            write(Path(args.json), json.dumps(cmp_.to_dict(), indent=2, ensure_ascii=False,
                                              allow_nan=False) + "\n")
        _out(cmp_.summary(warnings=False))
        _out(f"wrote {out} ({kb(cmp_.size_bytes)}, comparison of two fingerprints)")
        if args.json:
            _out(f"wrote {args.json}")
        for w in cmp_.warnings:
            _out(f"warning: {w}")
        if args.open:
            import webbrowser

            webbrowser.open(out.resolve().as_uri())
        return EXIT_OK

    columns = None
    if args.columns is not None:
        columns = list(dict.fromkeys(c.strip() for c in args.columns.split(",") if c.strip()))
        if not columns:
            raise UsageError("--columns names no column")

    source: Any = src
    if not is_fp:
        from ectype.profiler import Profiler

        policy = {"policy": args.policy} if args.policy is not None else {}
        source = Profiler(**policy).fit(_read_table(src, "input"))
    kwargs: dict[str, Any] = {"detail": args.detail, "columns": columns, "title": args.title}
    if not is_fp:
        # the heading of a page about this table (display only: the fitted fingerprint keeps
        # the default name, and a .dfp path gets its stem from report() itself)
        kwargs["display_name"] = src.stem
    if args.max_bytes is not None:
        kwargs["max_bytes"] = args.max_bytes
    try:
        rep = report(source, **kwargs)
    except ValueError as e:
        if columns is not None and str(e).startswith("unknown column"):
            raise UsageError(f"--columns: {e}") from None
        raise

    write(out, rep.to_html_string())
    if args.json:
        write(Path(args.json), json.dumps(rep.to_dict(), indent=2, ensure_ascii=False,
                                          allow_nan=False) + "\n")
    shown = kb(rep.size_bytes)
    n = len(rep.view.columns)
    _out(rep.summary(warnings=False))
    _out(f"wrote {out} ({shown}, {n} column{'' if n == 1 else 's'}, {rep.detail} detail)")
    if args.json:
        _out(f"wrote {args.json}")
    if not is_fp:
        _out("fitted in memory; the fingerprint was not saved (ectype profile keeps one)")
    for w in rep.warnings:
        _out(f"warning: {w}")
    if args.open:
        import webbrowser

        webbrowser.open(out.resolve().as_uri())
    return EXIT_OK


# ---------------------------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------------------------


_NEGATIVE_NUMBER = re.compile(r"^-\d+$|^-\d*\.\d+$")


class _Parser(argparse.ArgumentParser):
    """An argument parser whose commands report an unknown option themselves.

    Plain :mod:`argparse` hands options a command does not know back to the top-level parser,
    which then prints the top-level usage ("unrecognized arguments"); and if a required option
    was misspelled, it reports the missing option rather than the misspelled one. Here a command
    (a parser without subcommands) names the unknown option, suggests the closest valid one and
    prints its own usage.
    """

    _seen: list[str]

    def _is_command(self) -> bool:
        return not any(isinstance(a, argparse._SubParsersAction) for a in self._actions)

    def _option_strings(self) -> list[str]:
        return [o for a in self._actions for o in a.option_strings]

    def _unknown_options(self, args: Sequence[str]) -> list[str]:
        known = self._option_strings()
        longs = [o for o in known if o.startswith("--")]
        out: list[str] = []
        for tok in args:
            if tok == "--":
                break
            if not tok.startswith("-") or tok == "-" or _NEGATIVE_NUMBER.match(tok):
                continue
            name = tok.split("=", 1)[0]
            if name in known:
                continue
            if name.startswith("--"):
                if self.allow_abbrev and any(o.startswith(name) for o in longs):
                    continue
            elif name[:2] in known:  # a short option with its value attached: -ofile.dfp
                continue
            out.append(name)
        return out

    def _unknown_message(self, unknown: Sequence[str]) -> str:
        import difflib

        names = sorted(o for o in self._option_strings() if o.startswith("--"))
        parts = []
        for name in unknown:
            close = difflib.get_close_matches(name, names, n=1, cutoff=0.6)
            parts.append(f"{name} (did you mean {close[0]}?)" if close else name)
        word = "option" if len(unknown) == 1 else "options"
        return f"unknown {word}: {', '.join(parts)}"

    def parse_known_args(self, args: Any = None, namespace: Any = None) -> Any:
        if args is not None:
            self._seen = list(args)
        ns, extras = super().parse_known_args(args, namespace)
        if extras and self._is_command():
            unknown = self._unknown_options(extras)
            if unknown:
                self.error(self._unknown_message(unknown))
            self.error(f"unrecognized arguments: {' '.join(extras)}")
        return ns, extras

    def error(self, message: str) -> NoReturn:
        # a misspelled option is the likelier cause of any other complaint (a "missing"
        # required option, a stray value), so it is the one reported
        if self._is_command() and not message.startswith("unknown option"):
            unknown = self._unknown_options(getattr(self, "_seen", []))
            if unknown:
                message = self._unknown_message(unknown)
        super().error(message)


def build_parser() -> argparse.ArgumentParser:
    common = _Parser(add_help=False)
    common.add_argument("--debug", action="store_true", default=argparse.SUPPRESS,
                        help="show full tracebacks on errors")

    parser = _Parser(
        prog=PROG, parents=[common],
        description="Statistical fingerprinting and synthetic reconstruction for tables.",
        epilog="exit codes: 0 ok, 1 a check failed, 2 usage error or missing input, 3 any "
               "other error",
    )
    parser.add_argument("--version", action="version",
                        version=f"{PROG} {__version__} (format {FORMAT_VERSION})")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    sub.required = True

    p = sub.add_parser("profile", parents=[common], help="fit a fingerprint to a table")
    p.add_argument("input", help="source table (.parquet, .csv, .arrow, ...)")
    p.add_argument("-o", "--output", required=True, help="output fingerprint (.dfp)")
    p.add_argument("--policy", choices=_LEVEL_CHOICES, default="standard",
                   help="the disclosure level: research, standard (default), "
                        f"{ENTITY_LEVEL} (counts a known entity), strict (also a suggested "
                        "one, minimum 20); you choose the trade (ADR-0029)")
    p.add_argument("--seed", type=_seed, default=0)
    p.add_argument("--sealed-fraction", type=float, default=0.3)
    p.add_argument("--name", default=None,
                   help="dataset name stored in the fingerprint (default: dataset; the input "
                        "file's name is not stored unless you pass it here)")
    p.add_argument("--override", action="append", default=[], metavar="COL=TYPE[:ROLE]",
                   help="override a column's logical type and/or role (repeatable)")
    p.add_argument("--constraint", action="append", default=[], metavar="EXPR",
                   help="hard constraint expression (repeatable)")
    p.add_argument("--derived", action="append", default=[], metavar="COL=EXPR",
                   help="derived column expression (repeatable)")
    p.add_argument("--entity", action="append", default=[], metavar="KEY=ATTR[,ATTR...]",
                   help="declare an entity group: every value of the key column has one "
                        "value of each attribute column, which is then looked up from the "
                        "key (repeatable)")
    p.add_argument("--coordinates", action="append", default=[], metavar="LAT,LON",
                   help="declare a coordinate pair, modelled as one place (repeatable; any "
                        "two numeric columns, also projected coordinates). Without it, pairs "
                        "are found by name with --structure auto")
    p.add_argument("--no-coordinates", action="store_true",
                   help="model latitude and longitude as separate columns (no pair is "
                        "detected)")
    p.add_argument("--no-copies", action="store_true",
                   help="do not look for copies and near-copies (a column that equals another "
                        "on most rows, ADR-0021): such a pair is modeled as two columns")
    p.add_argument("--temporal", default=None, metavar="time=COL[,entity=COL]",
                   help="fit a temporal model as well: a panel or per-entity events with an "
                        "entity column, a series without one (what the profiler suggests is "
                        "printed after a fit and by inspect; 'auto' detects the shape); "
                        "generate time-ordered output with the timeseries command")
    p.add_argument("--no-temporal-suggestions", action="store_true",
                   help="do not look for a panel or series to suggest")
    p.add_argument("--effort", choices=["fast", "balanced", "best"], default="balanced",
                   help="how much fitting time to spend, when you would rather not choose a "
                        "model: fast (the Gaussian copula: the shortest fit, the least "
                        "faithful), balanced (default: the chain copula, with its tree search "
                        "limited to a work budget on very wide or tall tables; the output "
                        "says when) or best (the chain copula in full, however long a wide "
                        "table takes)")
    p.add_argument("--joint", choices=list(CLI_JOINTS), default=None,
                   help="name the model of how columns move together yourself (default: "
                        "chosen by --effort, which fits chain_copula): chain_copula "
                        "(sequential conditional trees, the closest to the source), "
                        "gaussian_copula (one correlation matrix: the fastest and smallest), "
                        "forest_copula, gaussian_mixture_copula, vine_copula, auto (fit them "
                        "all and keep the default unless another is clearly better on the "
                        "calibration targets; several times slower) or independent "
                        "(baseline: no dependence)")
    p.add_argument("--joint-option", action="append", default=[], metavar="KEY=VALUE",
                   help="an option of the joint model's fit (repeatable), e.g. "
                        "max_predictors=32 or n_trees=3 for chain_copula; overrides what "
                        "--effort sets")
    p.add_argument("--structure", choices=["auto", "confirmed", "off"], default="auto",
                   help="model orderings (a <= b) and identities (c == a * b) directly, so "
                        "they hold by construction: auto (default: confirmed constraints, and "
                        "suggestions that are all but certain), confirmed (confirmed "
                        "constraints only) or off (every column modeled separately, "
                        "constraints enforced by rejection)")
    p.add_argument("--privacy-unit", default=None, metavar="COL[,COL]",
                   help="the column(s) whose distinct values are the entities to protect, "
                        "such as a customer or a store (ADR-0029); counted at the levels "
                        f"{ENTITY_LEVEL} and strict, where a stored value then stands for that "
                        "many distinct entities, not rows")
    p.add_argument("--rare-stand-ins", choices=["expand", "pool"], default="expand",
                   help="rows of a pseudonymised column whose value is below the support "
                        "minimum: expand (default: fresh stand-ins whose sizes are not "
                        "learned from the rare values) or pool (generated as __other__)")
    p.add_argument("--email-domains", choices=["replace", "providers"], default="replace",
                   help="domains of an identifier column of e-mail addresses: replace "
                        "(default: every domain replaced by one reserved example domain; "
                        "nothing about the domains is stored) or providers (public mail "
                        "providers held by enough addresses are kept, with their shares; "
                        "every other domain is replaced by a stand-in)")
    p.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None,
                   help="show the expected fit time and the step the fit is in, on standard "
                        "error, when the fit is expected to take more than 10 seconds "
                        "(default: only when standard error is a terminal)")
    p.add_argument("--quality", action=argparse.BooleanOptionalAction, default=True,
                   help="analyse the data quality of the table (six pillars scored from 0 to "
                        "100, shown at every fit; stored in the fingerprint under research "
                        "only; default: on); --no-quality skips it")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("inspect", parents=[common], help="show a fingerprint's manifest")
    p.add_argument("fingerprint")
    p.add_argument("--format", choices=["yaml", "json", "summary"], default="summary")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser(
        "quality", parents=[common], help="data quality analysis of a table, by pillar",
        description="Print the data quality analysis of a table: six pillars "
                    "(completeness, uniqueness, validity, consistency, timeliness, "
                    "plausibility), each scored from 0 to 100 from the shares its checks flag, "
                    "and the findings, most important first. Under standard and strict the "
                    "analysis stays with the data (give the table as INPUT); under research "
                    "it is stored in the fingerprint, and a .dfp shows it. With --details, "
                    "read the table again and write a local page of example rows for each "
                    "finding: it holds values from the data and is not for sharing.")
    p.add_argument("input", metavar="INPUT",
                   help="a fingerprint (.dfp), or a table (.csv, .parquet, ...) to analyse")
    p.add_argument("--fingerprint", default=None, metavar="FP.dfp",
                   help="with a table as INPUT: the fingerprint fitted to it (default: fit "
                        "one in memory)")
    p.add_argument("--details", default=None, metavar="OUT.html",
                   help="write a local page of examples for each finding (needs the table)")
    p.add_argument("--json", default=None, metavar="OUT.json",
                   help="also write the analysis as JSON here")
    p.add_argument("--policy", choices=_LEVEL_CHOICES, default=None,
                   help="disclosure policy of the fit, for a table without --fingerprint")
    p.set_defaults(func=cmd_quality)

    p = sub.add_parser("constraints", parents=[common],
                       help="list suggested/confirmed constraints; confirm suggestions")
    p.add_argument("fingerprint")
    p.add_argument("--list", action="store_true", help="list constraints")
    p.add_argument("--confirm", action="append", default=[], metavar="ID",
                   help="confirm a suggested constraint by its alias or id (repeatable)")
    p.add_argument("-o", "--output", default=None, help="write the updated fingerprint here")
    p.add_argument("--in-place", action="store_true", help="overwrite the input fingerprint")
    p.set_defaults(func=cmd_constraints)

    p = sub.add_parser("generate", parents=[common], help="generate synthetic rows")
    p.add_argument("fingerprint", help="fingerprint file (.dfp)")
    p.add_argument("--rows", type=int, required=True, help="number of rows to generate")
    p.add_argument("--seed", type=_seed, default=None,
                   help="random seed (default: the seed stored in the fingerprint)")
    p.add_argument("--chunk-size", type=int, default=None,
                   help="rows per generated chunk (default: the fingerprint's setting); the "
                        "same seed, chunk size and thread count give the same rows")
    p.add_argument("-o", "--output", required=True, help="output (.parquet, .csv or .arrow)")
    p.add_argument("--manifest", default=None, help="write the run manifest JSON here")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("validate", parents=[common],
                       help="validate synthetic data against a fingerprint")
    p.add_argument("fingerprint")
    p.add_argument("synthetic")
    p.add_argument("--holdout", default=None, help="real holdout table")
    p.add_argument("--json", default=None, help="write the JSON report here")
    p.add_argument("--html", default=None, help="write the HTML report here")
    p.add_argument("--sensitivity", type=_sensitivity, default="standard",
                   help="false-discovery rate of the sealed verdict: strict (q=0.20), "
                        "standard (q=0.05, default), lenient (q=0.01), or a number in (0, 1)")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("compare", parents=[common], help="drift between two fingerprints")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json", default=None)
    p.add_argument("--html", default=None)
    p.add_argument("--fail-on-drift", action="store_true",
                   help="exit 1 if drift is found or the comparison is inconclusive")
    p.add_argument("--sensitivity", type=_sensitivity, default="standard",
                   help="false-discovery rate of the target-drift decision: strict (q=0.20), "
                        "standard (q=0.05, default), lenient (q=0.01), or a number in (0, 1)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("calibrate", parents=[common],
                       help="correct post-processing distortion using calibration targets only")
    p.add_argument("fingerprint")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--seed", type=_seed, default=0)
    p.add_argument("--tolerance-scale", type=float, default=1.0)
    p.add_argument("--time-budget", type=float, default=120.0)
    p.add_argument("--report", default=None, help="write the calibration report JSON here")
    p.add_argument("--allow-partial", action="store_true",
                   help="exit 0 even if calibration does not converge (the output is written "
                        "either way)")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("timeseries", parents=[common],
                       help="generate time-ordered output from a temporal fingerprint")
    p.add_argument("fingerprint")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--periods", type=int, default=None)
    p.add_argument("--freq", default=None, help="polars duration, e.g. 1d, 1h")
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--entities", type=int, default=None,
                   help="number of entities (panels / entity event streams); default: as many "
                        "as in the source")
    p.add_argument("--count-policy", choices=["fixed", "natural"], default=None,
                   help="default: fixed; for a panel with no window or size given, natural "
                        "(the source's shape)")
    p.add_argument("--seed", type=_seed, default=None)
    p.set_defaults(func=cmd_timeseries)

    p = sub.add_parser("mutate", parents=[common], help="create a scenario fingerprint")
    p.add_argument("fingerprint")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--shift", action="append", metavar="COL=DELTA")
    p.add_argument("--scale", action="append", metavar="COL=FACTOR")
    p.add_argument("--mean-multiplier", action="append", metavar="COL=M")
    p.add_argument("--missing-rate", action="append", metavar="COL=RATE")
    p.add_argument("--correlation", action="append", metavar="A,B=RHO")
    p.add_argument("--spec", default=None, help="JSON file with mutate() keyword arguments")
    p.add_argument("--seed", type=_seed, default=0)
    p.add_argument("--allow-partial", action="store_true",
                   help="exit 0 even if a requested change is not achieved (the output is "
                        "written either way)")
    p.set_defaults(func=cmd_mutate)

    p = sub.add_parser("merge", parents=[common], help="mix compatible fingerprints")
    p.add_argument("fingerprints", nargs="+")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--weights", default=None, help="comma-separated, e.g. 0.3,0.7")
    p.add_argument("--seed", type=_seed, default=0)
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("author", parents=[common],
                       help="build a fingerprint from a JSON spec (schema-driven mode)")
    p.add_argument("spec", help="specification file (JSON)")
    p.add_argument("-o", "--output", required=True, help="write the fingerprint here (.dfp)")
    p.add_argument("--policy", default=None,
                   help="disclosure policy: strict, standard or research (default: the spec's)")
    p.add_argument("--seed", type=_seed, default=0, help="random seed for the build (default 0)")
    p.set_defaults(func=cmd_author)

    p = sub.add_parser("relational", parents=[common], help="multi-table fingerprints (.dfpr)")
    rsub = p.add_subparsers(dest="rel_command", metavar="ACTION", required=True)
    rp = rsub.add_parser("profile", parents=[common], help="fit a relational fingerprint")
    rp.add_argument("--schema", required=True, help="RelationalSchema JSON")
    rp.add_argument("--table", action="append", metavar="NAME=PATH")
    rp.add_argument("-o", "--output", required=True)
    rp.add_argument("--policy", default="standard")
    rp.add_argument("--seed", type=_seed, default=0)
    rp.set_defaults(func=cmd_relational)
    rg = rsub.add_parser("generate", parents=[common], help="generate related tables")
    rg.add_argument("fingerprint")
    rg.add_argument("--rows", type=int, required=True, help="rows for each root table")
    rg.add_argument("-o", "--output", required=True, help="output directory")
    rg.add_argument("--format", choices=["parquet", "csv", "arrow"], default="parquet")
    rg.add_argument("--seed", type=_seed, default=42)
    rg.set_defaults(func=cmd_relational)
    rv = rsub.add_parser("validate", parents=[common], help="validate related tables")
    rv.add_argument("fingerprint")
    rv.add_argument("--table", action="append", metavar="NAME=PATH")
    rv.add_argument("--json", default=None)
    rv.set_defaults(func=cmd_relational)

    p = sub.add_parser("schema", parents=[common], help="print the manifest JSON Schema")
    p.add_argument("-o", "--output", default=None)
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser(
        "report", parents=[common],
        help="one-page HTML profile of a fingerprint, or a comparison of two",
        description="Write one self-contained HTML page that describes a table: each column, "
                    "how columns move together, the structure the engine found and what the "
                    "disclosure policy did. The page is built from the fingerprint alone, so "
                    "its size does not grow with the data and it shows nothing the fingerprint "
                    "does not hold. Two fingerprints give a comparison page: what drifted "
                    "between the first (the reference) and the second, side by side.")
    p.add_argument("input", nargs="+", metavar="INPUT",
                   help="a fingerprint (.dfp), or a table (.csv, .parquet, .arrow, ...) to fit "
                        "in memory first; or two fingerprints to compare")
    p.add_argument("-o", "--output", default=None, metavar="OUT.html",
                   help="the page to write (.html); default: INPUT's name with -report.html "
                        "(for a comparison, the two names joined by -vs-), in the current "
                        "folder")
    p.add_argument("--force", action="store_true",
                   help="accepted for compatibility; an existing output is overwritten, as by "
                        "every command")
    p.add_argument("--detail", choices=["auto", "full", "compact", "list"], default="auto",
                   help="how each column is drawn: auto (default: full up to 200 columns, "
                        "compact up to 1,000, a list beyond, and one level lower while the page "
                        "is over --max-bytes), full, compact or list")
    p.add_argument("--columns", default=None, metavar="A,B,C",
                   help="report on these columns only (comma-separated)")
    p.add_argument("--max-bytes", type=int, default=None, metavar="N",
                   help="size budget of the page in bytes (default 5000000, at least 100000)")
    p.add_argument("--json", default=None, metavar="OUT.json",
                   help="also write the report's data as JSON here")
    p.add_argument("--title", default=None, metavar="TEXT", help="heading of the page")
    p.add_argument("--policy", choices=_LEVEL_CHOICES, default=None,
                   help="disclosure policy of the fit, for a table input only (default: the "
                        "profiler's default)")
    p.add_argument("--sensitivity", type=_sensitivity, default="standard", metavar="LEVEL",
                   help="for a comparison only, the false-discovery rate of the drift "
                        "decision: strict (q=0.20), standard (q=0.05, default), lenient "
                        "(q=0.01), or a number in (0, 1)")
    p.add_argument("--open", action="store_true", help="open the page in a browser")
    p.set_defaults(func=cmd_report)
    return parser


def _one_line(exc: BaseException) -> str:
    msg = " ".join(str(exc).split())
    return msg or type(exc).__name__


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:  # --help / --version (0) or usage errors (2)
        code = e.code
        return code if isinstance(code, int) else (EXIT_OK if code is None else EXIT_USAGE)
    debug = bool(getattr(args, "debug", False))
    try:
        return int(args.func(args))
    except UsageError as e:
        if debug:
            raise
        print(f"{PROG}: error: {_one_line(e)}", file=sys.stderr)
        return EXIT_USAGE
    except InputError as e:
        if debug:
            raise
        print(f"{PROG}: error: {_one_line(e)}", file=sys.stderr)
        return EXIT_ERROR
    except EctypeError as e:
        if debug:
            raise
        print(f"{PROG}: error: {type(e).__name__}: {_one_line(e)}", file=sys.stderr)
        return EXIT_ERROR
    except OSError as e:  # a file that cannot be read or written: no traceback needed
        if debug:
            raise
        where = f": {e.filename}" if e.filename else ""
        print(f"{PROG}: error: {type(e).__name__}: {e.strerror or _one_line(e)}{where}",
              file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print(f"{PROG}: interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001 - one clean line, traceback only with --debug
        if debug:
            raise
        print(f"{PROG}: error: {type(e).__name__}: {_one_line(e)} (rerun with --debug "
              f"for a traceback)", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
