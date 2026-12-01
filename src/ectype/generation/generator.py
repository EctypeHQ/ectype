"""Fixed-count generation from a fingerprint (no source data needed).

Pipeline for every chunk ``i`` (random streams are ``rng.stream(seed, "chunk", i, component)``):

1. ``joint.sample`` latent normal scores (component ``"joint"``). A candidate row with a
   score that is not a finite number would decode to nulls; it is dropped and replaced like a
   rejected row and counted in the manifest's notes;
2. ``encoder.decode`` to feature columns in source dtypes, nulls applied from the missingness
   indicators (component ``"decode"``); with structural transforms (format 0.3,
   ``profiling.structure``) the encoder is a :class:`~ectype.profiling.structure.
   StructuredEncoder`: the inverse transforms run right after decoding, in topological order
   (``target = base + sign * delta`` converted back with the target's schema, then
   ``target = a op b`` rounded to its decimals), and the hidden ``__delta__*`` latents are
   dropped, so everything below sees the source columns only. Orderings enforced without a
   transform (format 0.4, ``model.orderings``) run in the same pass, each after what produces
   its bounds: a row that breaks one gets a new value of the ordering's target from that
   column's marginal truncated at the bound (``profiling.structure.redraw``; deterministic).
   Calendars (format 0.4, ``model.calendars``, ADR-0012) run next: a date column with a
   weekly profile has its rows moved by whole days onto that profile, with one uniform number
   per row and calendar from the chunk's ``"decode"`` stream (``profiling.calendar``).
   The time of day of timestamp columns (``model.intraday``, ADR-0018) is restored after
   them: the day is kept, the time of day is mapped onto the source's day, rounded to its
   heaping levels and floored to its step, with two uniform numbers per row and spec from
   the same stream (``profiling.intraday``).
   Entity groups (format 0.4, ``model.entities``, ADR-0013) run last: the key of a group is
   made to agree with the group's anchor column (a row whose key belongs to another anchor
   value gets a key of its own value, with one uniform number per row and anchored group
   from the same ``"decode"`` stream), then every attribute of a row whose key has an entry
   in the group's table is replaced by that entry (``profiling.entity``);
3. clamp repair of simple bound constraints (``enforcement: repair``);
4. constants, then null columns for columns that have no generator. A constant whose empty
   cells the fit made a feature of the joint model (ADR-0031: its empty rows and its filled
   rows both at least the policy's minimum) is empty where its hidden indicator
   ``"__empty__<column>"`` is true and holds its value in the other rows, before the derived
   columns and the hard constraints read the column; every other constant (and every
   constant of a file written by an earlier version) holds its value in every row;
5. derived columns, in dependency order, via native Polars expressions;
6. hard constraints: rows whose expression is ``false`` are rejected (``null`` counts as
   satisfied, SQL ``CHECK`` semantics). The chunk is topped up by drawing more candidates from
   the *same, continued* chunk streams, for at most
   ``manifest.generation.max_rejection_rounds`` rounds; if the chunk is still short (or no row
   at all was accepted in the first ``ZERO_ACCEPTANCE_ROUNDS`` rounds) a
   :class:`GenerationError` reports the acceptance rate and the violated constraint ids;
7. identifiers are assigned to the accepted rows from the *global* output row index
   (``int_sequence`` is ``start + index``, so it is unique across chunks);
   Pooled rows of pseudonymised columns with a pool (``model.stand_ins``, ADR-0019) get
   fresh stand-ins right after decoding, before the cast to source dtypes (stream
   ``(seed, "chunk", i, "stand_in")``; the pool's weights come from
   ``(seed, "stand_in", column, "key")``, ``generation.stand_ins``);
8. reference keys (format 0.4, ``model.references``, ADR-0013): up to here a ``reference``
   column holds the group size the model drew for the row. The accepted rows of the chunk
   that drew the same size are now grouped at random, and every group gets a fresh key
   numbered from the global row index (``profiling.reference.assign_keys``; stream
   ``(seed, "chunk", i, "reference", column)``). A group never spans two chunks.

Output has exactly ``n`` rows (``n == 0`` gives an empty frame with the output schema), the
columns in ``plan.output_columns`` order with source dtypes; excluded columns are omitted.

Reproducibility contract
------------------------
Output is bit-for-bit identical for the same fingerprint (content hash), seed, chunk size,
engine version, pinned dependency versions, platform and thread count (``generate_to`` writes
byte-identical files). Measured from one file at 1, 3, 8 and 20 threads: the default joint
model gave the same rows at every count; the forest and the Gaussian copula differed in one
or two decimal columns.
Output is **not invariant to chunk size**: streams are keyed per chunk, so changing
``chunk_size`` changes the rows (only ``int_sequence`` and ``string_token`` identifiers depend
on the global row index alone). Different chunk sizes are statistically equivalent.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from ectype.compiler.plan import Plan, compile_plan, enum_downgrades
from ectype.errors import FingerprintError, GenerationError
from ectype.fingerprint.core import Fingerprint
from ectype.generation.enforce import (
    apply_repairs,
    cast_to,
    dtype_from_string,
    violation_masks,
)
from ectype.generation.identifiers import generate_identifier, identifier_capacity
from ectype.generation.manifest import (
    ConstraintStats,
    GenerationManifest,
    config_hash,
)
from ectype.io.values import OTHER
from ectype.profiling.reference import finish_references, reference_capacity
from ectype.rng import stream

#: Give up on a chunk early if no candidate at all was accepted in this many rounds.
#: decoding rounds spent finding the template rows of a key's stand-ins (ADR-0019)
_TEMPLATE_ROUNDS = 8
ZERO_ACCEPTANCE_ROUNDS = 5
#: Floor on the estimated acceptance rate when sizing top-up batches.
_MIN_RATE = 0.01
_ROW = "__ts_row__"
#: key of ``_RunStats.violations`` under which candidates dropped for a non-finite latent score
#: are counted (never a constraint id: those cannot start with two underscores and end so)
NONFINITE = "__nonfinite_scores__"
FORMATS = ("parquet", "csv")

if TYPE_CHECKING:
    from ectype.models.base import JointModel
    from ectype.models.encoding import MixedEncoder
    from ectype.profiling.entity import EntityEncoder
    from ectype.profiling.structure import StructuredEncoder


@dataclass
class _RunStats:
    sampled: int = 0
    emitted: int = 0
    violations: dict[str, int] = field(default_factory=dict)
    repaired: dict[str, int] = field(default_factory=dict)
    pooled_to_null: dict[str, int] = field(default_factory=dict)


def _cast_identifier(s: pl.Series, dtype: pl.DataType | None) -> pl.Series:
    """Cast an identifier column strictly: an out-of-range value must never become null."""
    if dtype is None or s.dtype == dtype:
        return s
    try:
        return s.cast(dtype, strict=True)
    except (pl.exceptions.PolarsError, OverflowError) as exc:
        raise GenerationError(f"identifier column {s.name!r} cannot be represented as "
                              f"{dtype}: {exc}") from exc


class Generator:
    """Generate synthetic rows from a compiled fingerprint."""

    last_manifest: GenerationManifest | None
    joint: JointModel | None
    #: decodes latent scores to source columns (a ``StructuredEncoder`` when the fingerprint
    #: has structural transforms: its ``decode`` already applies them)
    encoder: MixedEncoder | StructuredEncoder | EntityEncoder | None

    def __init__(self, fp: Fingerprint, plan: Plan | None = None) -> None:
        from ectype.models.base import joint_from_spec, marginal_from_spec
        from ectype.models.copulas import IndependentJoint
        from ectype.models.encoding import MISSING_PREFIX, MixedEncoder
        from ectype.profiling.structure import StructuredEncoder

        self.fingerprint = fp
        self.plan = plan if plan is not None else compile_plan(fp)
        self.last_manifest = None
        model = fp.manifest.model
        plan_ = self.plan
        self.notes = list(plan_.notes)

        self.encoder = None
        self.joint = None
        self._perm: np.ndarray | None = None
        self._pools: dict[int, Any] = {}
        if plan_.feature_columns:
            marginals = {c: marginal_from_spec(model.marginals[c], fp.arrays)
                         for c in plan_.feature_columns}
            specs = dict(model.encodings)
            for col, spec in model.missingness.items():
                key = col if col.startswith(MISSING_PREFIX) else f"{MISSING_PREFIX}{col}"
                specs[key] = spec
            columns = [plan_.schema_of(c) for c in plan_.feature_columns]
            inner = MixedEncoder.from_specs(specs, marginals, columns, fp.arrays)
            self.encoder = inner
            if (plan_.transforms or plan_.orderings or plan_.calendars or plan_.sums
                    or plan_.intraday or plan_.coordinates):
                self.encoder = StructuredEncoder(inner, plan_.transforms,
                                                 {**plan_.schemas, **plan_.latent_schemas},
                                                 plan_.orderings, plan_.calendars, plan_.sums,
                                                 intraday=plan_.intraday,
                                                 coordinates=plan_.coordinates)
            if plan_.entities:
                from ectype.profiling.entity import EntityEncoder
                self.encoder = EntityEncoder(self.encoder, plan_.entities)
            latent = list(self.encoder.latent_columns)
            if model.joint is None:
                self.joint = IndependentJoint(latent)
                self.notes.append("no joint model in fingerprint; sampling independently")
            else:
                self.joint = joint_from_spec(model.joint, fp.arrays)
            jcols = list(self.joint.columns)
            if jcols != latent:
                if sorted(jcols) != sorted(latent):
                    raise FingerprintError(
                        f"joint model columns {jcols} do not match the encoder's latent "
                        f"columns {latent}")
                pos = {c: j for j, c in enumerate(jcols)}
                self._perm = np.array([pos[c] for c in latent], dtype=np.int64)

        self._dtypes = {c: dtype_from_string(plan_.schemas[c].physical_dtype)
                        if c in plan_.schemas else None for c in plan_.output_columns}
        # Enum columns whose model can emit labels outside the categories (the pooled
        # "__other__" bucket) are generated as String; compile_plan records the downgrade.
        for c in enum_downgrades(fp):
            if c in self._dtypes:
                self._dtypes[c] = pl.String()
        self._constants: dict[str, pl.Series] = {}
        for c, v in plan_.constants.items():
            self._constants[c] = cast_to(pl.Series(c, [v]), self._dtypes.get(c))
        # a constant's empty-cell indicator in the joint model (ADR-0031): constant -> the
        # hidden column that says where its cell is empty
        from ectype.profiling.structural import empty_name
        self._constant_empty = {c: empty_name(c) for c in plan_.constants
                                if empty_name(c) in plan_.latent_schemas}

    # -- construction --------------------------------------------------------------------
    @classmethod
    def from_fingerprint(cls, fp_or_path: Fingerprint | str | Path) -> Generator:
        fp = fp_or_path if isinstance(fp_or_path, Fingerprint) else Fingerprint.load(fp_or_path)
        return cls(fp)

    # -- configuration ---------------------------------------------------------------------
    def _resolve(self, n: int, seed: int | None, chunk_size: int | None) -> tuple[int, int, int]:
        if isinstance(n, bool) or int(n) != n or n < 0:
            raise ValueError(f"n must be a non-negative integer, got {n!r}")
        gen = self.fingerprint.manifest.generation
        seed = gen.default_seed if seed is None else int(seed)
        chunk = gen.chunk_size if chunk_size is None else int(chunk_size)
        if chunk < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")
        for col, spec in self.plan.identifiers.items():
            cap = identifier_capacity(spec, self.plan.schemas.get(col))
            if cap is not None and cap < n:
                raise GenerationError(f"identifier column {col!r} can produce at most {cap} "
                                      f"unique values; {n} rows requested")
        for col, spec in self.plan.references.items():
            cap = reference_capacity(spec, self._dtypes.get(col))
            if cap is not None and cap < n:
                raise GenerationError(f"reference column {col!r} has room for {cap} fresh "
                                      f"keys in its dtype; {n} rows requested")
        return int(n), seed, chunk

    # -- candidate rows --------------------------------------------------------------------
    def _stand_ins(self, seed: int) -> Any:
        """The pools of fresh stand-ins for pooled rows (ADR-0019) for one seed, or None."""
        if not self.plan.stand_ins:
            return None
        cached = self._pools.get(seed)
        if cached is None:
            from ectype.generation.stand_ins import StandIns
            direct: dict[str, list[str]] = {}
            for g in self.fingerprint.manifest.model.entities:
                cols = [a.column for a in g.attributes]
                if g.anchor is not None:
                    cols.append(g.anchor.column)
                direct.setdefault(g.key, []).extend(cols)
            # an attribute that is itself a group's key brings that group's attributes along
            # (company -> ZIP code -> city)
            carry: dict[str, list[str]] = {}
            for key in direct:
                seen: list[str] = []
                todo = list(direct[key])
                while todo:
                    c = todo.pop(0)
                    if c != key and c not in seen:
                        seen.append(c)
                        todo.extend(direct.get(c, []))
                carry[key] = seen
            cached = StandIns(self.plan.stand_ins, self.fingerprint.arrays, seed,
                              self._templates(seed, carry))
            self._pools = {seed: cached}
        return cached

    def _templates(self, seed: int, carry: dict[str, list[str]]) -> dict[str, pl.DataFrame]:
        """One decoded pooled row per stand-in of each entity key with a pool (ADR-0019): the
        group's columns of rows the model decodes with the key pooled, from streams of their
        own, so they do not depend on chunks. Fewer rows than stand-ins (a key that is rarely
        pooled) are reused in turn."""
        out: dict[str, pl.DataFrame] = {}
        if self.joint is None or self.encoder is None:
            return out
        for key, attrs in carry.items():
            spec = self.plan.stand_ins.get(key)
            if spec is None:
                continue
            count = int(spec.params["count"])
            joint_rng = stream(seed, "stand_in", "template", key, "joint")
            decode_rng = stream(seed, "stand_in", "template", key, "decode")
            parts: list[pl.DataFrame] = []
            got = 0
            for _ in range(_TEMPLATE_ROUNDS):
                z = self.joint.sample(2 * count + 1000, joint_rng)
                if self._perm is not None:
                    z = z[:, self._perm]
                z = z[np.isfinite(z).all(axis=1)]
                feats = self.encoder.decode(z, decode_rng)
                cols = [a for a in attrs if a in feats.columns and a != key]
                if key not in feats.columns or not cols:
                    break
                sel = feats.filter(pl.col(key).cast(pl.String) == OTHER).select(cols)
                parts.append(sel)
                got += sel.height
                if got >= count:
                    break
            if got:
                out[key] = pl.concat(parts).head(count)
        return out

    def _candidates(self, b: int, joint_rng: np.random.Generator,
                    decode_rng: np.random.Generator, stats: _RunStats,
                    pools: Any = None, pool_rng: np.random.Generator | None = None
                    ) -> pl.DataFrame:
        if self.encoder is not None and self.joint is not None:
            z = self.joint.sample(b, joint_rng)
            if self._perm is not None:
                z = z[:, self._perm]
            # A score that is not a number decodes to a null, also in a column (or in the
            # hidden gap of a difference target) that is never missing. No joint model should
            # return one; a candidate row that has one is dropped like a rejected row (the
            # chunk is topped up from the same streams) and counted in the manifest.
            finite = np.isfinite(z).all(axis=1)
            if not finite.all():
                stats.violations[NONFINITE] = stats.violations.get(NONFINITE, 0) + int(
                    (~finite).sum())
                z = z[finite]
            feats = self.encoder.decode(z, decode_rng)
            if pools is not None and pool_rng is not None:
                # pooled rows of pseudonymised columns get fresh stand-ins (ADR-0019), before
                # the cast to source dtypes would turn an integer column's pool into nulls
                feats = pools.expand(feats, pool_rng)
            df = pl.DataFrame({_ROW: np.zeros(feats.height, dtype=np.int8)})
            df = df.hstack(self._normalize(feats, stats))
        else:
            df = pl.DataFrame({_ROW: np.zeros(b, dtype=np.int8)})
        return self._complete(df, stats)

    def _complete(self, df: pl.DataFrame, stats: _RunStats) -> pl.DataFrame:
        """Repairs, constants, null columns and derived columns on decoded features. A
        constant with an empty-cell indicator is empty where the decoded indicator is true;
        the indicators are dropped."""
        plan = self.plan
        b = df.height
        repairs = plan.repairs
        if repairs:
            df, counts = apply_repairs(df, repairs)
            for k, v in counts.items():
                stats.repaired[k] = stats.repaired.get(k, 0) + v
        extra = []
        flags = [f for f in self._constant_empty.values() if f in df.columns]
        for name, s1 in self._constants.items():
            col = s1.new_from_index(0, b) if b else s1.clear()
            flag = self._constant_empty.get(name)
            if flag is not None and flag in df.columns and b:
                gone = df.get_column(flag).cast(pl.Boolean).fill_null(False)
                col = pl.select(pl.when(gone).then(None).otherwise(col).alias(name)).to_series()
            extra.append(col)
        if flags:
            df = df.drop(flags)
        for c in plan.unmodeled:
            extra.append(pl.repeat(None, b, dtype=self._dtypes.get(c) or pl.Null,
                                   eager=True).alias(c))
        if extra:
            df = df.with_columns(extra)
        for d in plan.derived:
            df = df.with_columns(d.expr.alias(d.column))
            dt = self._dtypes.get(d.column)
            if dt is not None and df.schema[d.column] != dt:
                df = df.with_columns(cast_to(df.get_column(d.column), dt))
        return df

    def _normalize(self, feats: pl.DataFrame, stats: _RunStats) -> pl.DataFrame:
        """Cast decoded features to their source dtypes so the schema never depends on the
        chunk. The pooled ``"__other__"`` category of a numerically coded categorical column
        has no representation in that dtype and becomes null (counted in the manifest)."""
        fixed = []
        for name, dt in feats.schema.items():
            target = self._dtypes.get(name)
            if target is None or dt == target or name in self.plan.references:
                continue                   # (a reference column holds group sizes until _finish)
            s = feats.get_column(name)
            if dt == pl.String:
                n_other = int((s == OTHER).sum())
                if n_other:
                    stats.pooled_to_null[name] = stats.pooled_to_null.get(name, 0) + n_other
            fixed.append(cast_to(s, target))
        return feats.with_columns(fixed) if fixed else feats

    def rejection_mask(self, features: pl.DataFrame) -> np.ndarray:
        """``True`` for rows of decoded feature columns that the hard constraints would reject
        (after the same normalisation, repair and derivation the generator applies). Used to
        diagnose how rejection reweights sub-populations, e.g. merged components.

        A constant with an empty-cell indicator (ADR-0031) is empty only where the hidden
        column ``"__empty__<column>"`` is among ``features`` and true; source columns do not
        hold it, so from them the constant counts as filled in every row, and rows the generator
        rejects because the constant is empty are not marked."""
        stats = _RunStats()
        plan = self.plan
        df = pl.DataFrame({_ROW: np.zeros(features.height, dtype=np.int8)})
        if features.width:
            feats = features.select([c for c in features.columns
                                     if c in plan.decoded_columns or c in plan.latent_schemas])
            if plan.coordinates:
                # undecoded places (rather than the pairs): draw the points
                from ectype.profiling.coordinates import apply_coordinates
                feats = apply_coordinates(feats, plan.coordinates, plan.schemas, None)
            if plan.steps or plan.sums:
                # undecoded latents (rather than source columns): compute their targets; the
                # orderings are enforced as in decoding (a no-op on rows that went through it)
                from ectype.profiling.structure import apply_structure
                from ectype.profiling.sums import apply_sums
                inner = getattr(self.encoder, "inner", None)
                marginals = inner.marginals if inner is not None else {}
                known = {**plan.schemas, **plan.latent_schemas}
                feats = apply_sums(apply_structure(feats, plan.steps, known, marginals),
                                   plan.sums, known)
                feats = feats.drop([c for c in feats.columns if c in plan.latent_schemas])
            df = df.hstack(self._normalize(feats, stats))
        df = self._complete(df, stats)
        bad = np.zeros(df.height, dtype=bool)
        for mk in violation_masks(df, self.plan.constraints).values():
            bad |= mk
        return bad

    def generate_chunk(self, i: int, n: int, seed: int | None = None, *,
                       chunk_size: int | None = None) -> tuple[pl.DataFrame, _RunStats]:
        """Generate chunk ``i`` of an ``n``-row run exactly as the sequential generator would.

        Used by parallel/distributed generation: concatenating chunks ``0..k`` in order equals
        ``generate(n, seed, chunk_size=chunk_size)`` byte for byte. Returns the frame and the
        chunk's enforcement statistics (mergeable).
        """
        gen_defaults = self.fingerprint.manifest.generation
        s = gen_defaults.default_seed if seed is None else int(seed)
        chunk = int(chunk_size or gen_defaults.chunk_size)
        start = i * chunk
        if i < 0 or (n > 0 and start >= n):
            raise GenerationError(f"chunk {i} is outside a {n}-row run of {chunk}-row chunks")
        m = max(0, min(chunk, n - start))
        stats = _RunStats()
        stats.emitted = start
        return self._chunk(i, m, s, stats), stats

    def _chunk(self, i: int, m: int, seed: int, stats: _RunStats) -> pl.DataFrame:
        plan = self.plan
        joint_rng = stream(seed, "chunk", i, "joint")
        decode_rng = stream(seed, "chunk", i, "decode")
        pools = self._stand_ins(seed)
        pool_rng = stream(seed, "chunk", i, "stand_in") if pools is not None else None
        max_rounds = max(1, int(self.fingerprint.manifest.generation.max_rejection_rounds))
        parts: list[pl.DataFrame] = []
        accepted = sampled = 0
        cap = max(4 * m, 64)
        rounds = 0
        while True:
            need = m - accepted
            if rounds == 0:
                b = m
            else:
                rate = max(accepted / max(sampled, 1), _MIN_RATE)
                b = min(cap, math.ceil(need / rate * 1.2) + 8)
            frame = self._candidates(b, joint_rng, decode_rng, stats, pools, pool_rng)
            sampled += b
            rounds += 1
            if plan.constraints:
                masks = violation_masks(frame, plan.constraints)
                bad = np.zeros(frame.height, dtype=bool)
                for cid, mk in masks.items():
                    stats.violations[cid] = stats.violations.get(cid, 0) + int(mk.sum())
                    bad |= mk
                if bad.any():
                    frame = frame.filter(pl.Series(~bad))
            parts.append(frame)
            accepted += frame.height
            if accepted >= m:
                break
            if rounds >= max_rounds or (accepted == 0 and rounds >= ZERO_ACCEPTANCE_ROUNDS):
                stats.sampled += sampled
                worst = sorted(((v, k) for k, v in stats.violations.items() if v), reverse=True)
                ids = [k for _, k in worst]
                rate = accepted / max(sampled, 1)
                raise GenerationError(
                    f"could not generate {m} rows for chunk {i} after {rounds} rejection "
                    f"rounds: accepted {accepted} of {sampled} candidates (acceptance rate "
                    f"{rate:.4%}). Violated constraints (most violations first): {ids} "
                    f"(violation counts {dict((k, v) for v, k in worst)}). The constraints "
                    f"may be infeasible under the model, or contradictory.")
        stats.sampled += sampled
        out = pl.concat(parts, how="vertical") if len(parts) > 1 else parts[0]
        out = out.head(m)
        return self._finish(out, ("chunk", i), seed, stats)

    def _finish(self, df: pl.DataFrame, key: tuple[str | int, ...], seed: int,
                stats: _RunStats) -> pl.DataFrame:
        m = df.height
        ids = []
        for col, spec in self.plan.identifiers.items():
            s = generate_identifier(spec, self.plan.schemas.get(col), m, stats.emitted,
                                    stream(seed, "identifier", col, "key"),
                                    stream(seed, *key, "identifier", col))
            s = _cast_identifier(s.alias(col), self._dtypes.get(col))
            # An identifier that is empty in part of the source (an optional reference such as
            # a parent key) keeps that share of empty cells. The cells are chosen independently
            # of the other columns: the identifier itself is regenerated, never modelled.
            schema = self.plan.schemas.get(col)
            null_share = float(getattr(schema, "null_fraction", 0.0) or 0.0)
            if null_share > 0.0:
                empty = stream(seed, *key, "identifier", col, "null").random(m) < null_share
                s = pl.select(pl.when(pl.Series(empty)).then(None).otherwise(s).alias(col)
                              ).to_series()
            ids.append(s)
        if ids:
            df = df.with_columns(ids)
        if self.plan.references:
            df = finish_references(df, self.plan.references, stats.emitted,
                                   lambda col: stream(seed, *key, "reference", col))
        stats.emitted += m
        cols = []
        for c in self.plan.output_columns:
            s = df.get_column(c)
            cols.append(cast_to(s, self._dtypes.get(c)))
        return pl.DataFrame(cols)

    def _empty(self, seed: int) -> pl.DataFrame:
        stats = _RunStats()
        df = self._candidates(0, stream(seed, "empty", "joint"), stream(seed, "empty", "decode"),
                              stats)
        return self._finish(df, ("empty",), seed, stats)

    def iter_chunks(self, n: int, seed: int | None = None, *, chunk_size: int | None = None
                    ) -> Iterator[pl.DataFrame]:
        """Yield the output in chunks (memory bounded by ``chunk_size``)."""
        n, seed, chunk = self._resolve(n, seed, chunk_size)
        yield from self._iter(n, seed, chunk, _RunStats())

    def _iter(self, n: int, seed: int, chunk: int, stats: _RunStats) -> Iterator[pl.DataFrame]:
        n_chunks = math.ceil(n / chunk)
        for i in range(n_chunks):
            m = min(chunk, n - i * chunk)
            yield self._chunk(i, m, seed, stats)

    # -- manifest ----------------------------------------------------------------------------
    def _manifest(self, n: int, seed: int, chunk: int, stats: _RunStats, wall: float,
                  path: str | None = None, fmt: str | None = None) -> GenerationManifest:
        gen = self.fingerprint.manifest.generation
        config: dict[str, Any] = {
            "n": n, "seed": seed, "chunk_size": chunk,
            "max_rejection_rounds": gen.max_rejection_rounds,
            "zero_acceptance_rounds": ZERO_ACCEPTANCE_ROUNDS,
            "format": fmt,
        }
        constraints = {
            c.id: ConstraintStats(enforcement=c.enforcement.value,
                                  violations=stats.violations.get(c.id, 0),
                                  repaired=stats.repaired.get(c.id, 0))
            for c in self.plan.constraints}
        for c in self.plan.measured:
            constraints[c.id] = ConstraintStats(enforcement="none")
        notes = list(self.notes)
        if stats.violations.get(NONFINITE):
            notes.append(f"{stats.violations[NONFINITE]} candidate row(s) were dropped and "
                         f"replaced because the joint model returned a latent score that is "
                         f"not a finite number (a fault of the joint model: please report it)")
        return GenerationManifest(
            fingerprint_hash=self.plan.fingerprint_hash, seed=seed, n_rows=n,
            chunk_size=chunk, n_chunks=math.ceil(n / chunk), config=config,
            config_hash=config_hash(config), rows_sampled=stats.sampled,
            acceptance_rate=(n / stats.sampled) if stats.sampled else 1.0,
            constraints=constraints, chunk_size_invariant=False, wall_time_s=wall,
            output_path=path, format=fmt, notes=notes,
            pooled_to_null=dict(stats.pooled_to_null))

    # -- public API --------------------------------------------------------------------------
    def generate(self, n: int, seed: int | None = None, *, chunk_size: int | None = None
                 ) -> pl.DataFrame:
        """Generate exactly ``n`` rows. Sets :attr:`last_manifest`."""
        t0 = time.perf_counter()
        n, seed, chunk = self._resolve(n, seed, chunk_size)
        stats = _RunStats()
        parts = list(self._iter(n, seed, chunk, stats))
        if not parts:
            out = self._empty(seed)
        elif len(parts) == 1:
            out = parts[0]
        else:
            out = pl.concat(parts, how="vertical")
        self.last_manifest = self._manifest(n, seed, chunk, stats, time.perf_counter() - t0)
        return out

    def generate_to(self, path: str | Path, n: int, seed: int | None = None, *,
                    chunk_size: int | None = None, format: str | None = None
                    ) -> GenerationManifest:
        """Stream ``n`` rows to a Parquet or CSV file chunk by chunk (bounded memory)."""
        t0 = time.perf_counter()
        n, seed, chunk = self._resolve(n, seed, chunk_size)
        path = Path(path)
        fmt = (format or path.suffix.lstrip(".")).lower()
        if fmt == "pq":
            fmt = "parquet"
        if fmt not in FORMATS:
            raise ValueError(f"unsupported output format {fmt!r}; use one of {FORMATS}")
        path.parent.mkdir(parents=True, exist_ok=True)
        stats = _RunStats()
        chunks = self._iter(n, seed, chunk, stats)
        if fmt == "parquet":
            import pyarrow.parquet as pq

            writer = None
            try:
                for df in chunks:
                    table = df.to_arrow()
                    if writer is None:
                        writer = pq.ParquetWriter(str(path), table.schema, compression="snappy")
                    writer.write_table(table)
                if writer is None:
                    table = self._empty(seed).to_arrow()
                    writer = pq.ParquetWriter(str(path), table.schema, compression="snappy")
                    writer.write_table(table)
            finally:
                if writer is not None:
                    writer.close()
        else:
            with path.open("wb") as fh:
                first = True
                for df in chunks:
                    df.write_csv(fh, include_header=first)
                    first = False
                if first:
                    self._empty(seed).write_csv(fh, include_header=True)
        manifest = self._manifest(n, seed, chunk, stats, time.perf_counter() - t0,
                                  str(path), fmt)
        self.last_manifest = manifest
        return manifest


def generate(fp_or_path: Fingerprint | str | Path, n: int, seed: int | None = None, *,
             chunk_size: int | None = None) -> pl.DataFrame:
    """Shortcut for ``Generator.from_fingerprint(fp).generate(n, seed, chunk_size=...)``."""
    return Generator.from_fingerprint(fp_or_path).generate(n, seed, chunk_size=chunk_size)


__all__ = ["FORMATS", "Generator", "ZERO_ACCEPTANCE_ROUNDS", "generate"]
