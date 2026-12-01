"""Generate a set of related tables from a :class:`RelationalFingerprint`.

Order is topological (parents first):

1. **Root tables** are generated with the normal :class:`~ectype.Generator`; their
   ``__n_<child>`` helper columns give the number of children of every generated row.
2. **Child tables**: every generated parent row with count ``m`` gets ``m`` child rows drawn
   from the child fingerprint *conditionally on that parent* (below). Child rows are emitted
   grouped by parent, in parent order.
3. **Keys**: primary keys come from each table's identifier generator (fresh values, never
   copied); each foreign key is the primary key of the synthetic parent the row was generated
   for, so referential integrity is 100% by construction.
4. Helper columns (``__n_*``, ``__parent_*``) are dropped from the output; columns come out in
   source order and source dtypes.

Conditional copula sampling
---------------------------
The child's latent vector is split into the parent-helper block ``p`` (``__parent_*`` scores and
their missingness indicators) and the rest ``c``. The generated parent values are encoded with
the *child's* encoder (so they live in the child's latent space), and the remaining latents are
drawn rejection-free from the Gaussian conditional::

    z_c | z_p  ~  N( R_cp R_pp^-1 z_p ,  R_cc - R_cp R_pp^-1 R_pc )

then decoded with the child's encoder; the helper columns are overwritten with the exact parent
values. Children of one parent are conditionally independent given the parent's features.

Approximations (documented):

* When the child's joint model is not a Gaussian copula (mixture / vine copula), the latent
  correlation ``R`` is the empirical correlation of a fixed-seed sample of 20 000 draws from the
  joint, i.e. a moment-matched Gaussian approximation of its dependence on the parent block.
  The independence joint is exact (``R = I``: the parent has no influence).
* A ``__parent_*`` categorical column that the encoder made a conditional child of a non-helper
  categorical (Chow-Liu forest) is encoded with its marginal intervals, because the column it
  is conditioned on is not known before the child row is drawn.
* Encoding discrete/categorical parent values uses a randomized PIT inside the value's interval
  (one draw per parent, shared by its children).

Child counts: when the fingerprint stores count strata (per-category count quantiles of the
categorical parent column most associated with the count), the copula's counts are
quantile-matched within each category after the parent table is generated (see
:func:`stratify_counts`): a Gaussian copula alone attenuates category -> count relations.

Constraints: the child's own hard constraints and the cross-table constraints (evaluated on the
child row joined with its parent row) are enforced by rejection *per child row*: violating rows
are redrawn for the same parent from the continued streams, for at most
``manifest.generation.max_rejection_rounds`` rounds. A cross-table constraint of the form
``child_col op parent.col`` (``op`` one of ``>=``, ``>``, ``<=``, ``<``) is then kept like a
confirmed ordering: the rows that still break it take the parent's value (the next value the
child column can hold beyond it, for a strict inequality), and their number is in
:attr:`RelationalGenerator.last_diagnostics` (ADR-0031: a parent among the ``m - 1`` most
extreme is encoded as the ``m``-th, so its children are drawn as for that parent and rejection
alone may not reach its own value). Any other constraint that still fails, or a row that
breaks the child's own hard constraints, raises :class:`GenerationError`.

Reproducibility: output is a deterministic function of the relational fingerprint, ``n_root``
and ``seed`` (all randomness from ``rng.stream(seed, "relational", ...)``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from ectype.errors import GenerationError
from ectype.fingerprint.expressions import Binary, Column, parse
from ectype.generation.enforce import (
    apply_repairs,
    cast_to,
    dtype_from_string,
    violation_masks,
)
from ectype.generation.generator import Generator
from ectype.generation.identifiers import generate_identifier
from ectype.relational.fit import (
    OTHER,
    RelationalFingerprint,
    RelationshipFit,
    cross_violations,
    rewrite_parent_refs,
    strata_labels,
)
from ectype.rng import stream

_ROW = "__rel_row__"
_FALLBACK_DRAWS = 20_000


def _table_seed(seed: int, name: str) -> int:
    return int(stream(seed, "relational", "table", name).integers(0, 2**31 - 1))


def _nearest_pd(s: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    s = 0.5 * (s + s.T)
    w, v = np.linalg.eigh(s)
    return (v * np.maximum(w, floor)) @ v.T


class _ChildSampler:
    """Conditional sampler for one child table (see module doc)."""

    def __init__(self, gen: Generator, fit: RelationshipFit) -> None:
        from ectype.models.copulas import GaussianCopula
        from ectype.models.encoding import missing_name

        self.gen = gen
        self.fit = fit
        self.plan = gen.plan
        self.helpers = [c.helper_column for c in fit.conditioning]
        self.notes: list[str] = []
        enc, joint = gen.encoder, gen.joint
        self.encoder = enc
        if enc is None or joint is None:
            self.latent: list[str] = []
            self.p_idx = np.zeros(0, dtype=np.int64)
            self.c_idx = np.zeros(0, dtype=np.int64)
            return
        latent = list(enc.latent_columns)
        self.latent = latent
        jcols = list(joint.columns)
        pos = {c: j for j, c in enumerate(jcols)}
        perm = np.array([pos[c] for c in latent], dtype=np.int64)
        if isinstance(joint, GaussianCopula):
            r = np.asarray(joint.corr, dtype=float)[np.ix_(perm, perm)]
        else:
            draws = joint.sample(_FALLBACK_DRAWS, stream(0, "relational", "fallback", fit.
                                                         relationship.child))[:, perm]
            r = np.corrcoef(draws, rowvar=False) if len(latent) > 1 else np.ones((1, 1))
            r = np.nan_to_num(np.atleast_2d(r))
            np.fill_diagonal(r, 1.0)
            self.notes.append(f"{fit.relationship.child}: joint {joint.kind!r} is not a "
                              f"Gaussian copula; conditional sampling uses its moment-matched "
                              f"Gaussian approximation")
        helper_latent = set(self.helpers) | {missing_name(h) for h in self.helpers}
        self.p_idx = np.array([j for j, c in enumerate(latent) if c in helper_latent],
                              dtype=np.int64)
        self.c_idx = np.array([j for j, c in enumerate(latent) if c not in helper_latent],
                              dtype=np.int64)
        d = len(latent)
        if self.p_idx.size:
            rpp = r[np.ix_(self.p_idx, self.p_idx)]
            rpc = r[np.ix_(self.p_idx, self.c_idx)]
            rcc = r[np.ix_(self.c_idx, self.c_idx)]
            rpp = _nearest_pd(rpp, 1e-6)
            sol = np.linalg.solve(rpp, rpc)              # R_pp^-1 R_pc
            self.coef = sol.T                            # (c, p)
            cov = _nearest_pd(rcc - rpc.T @ sol)
        else:
            self.coef = np.zeros((self.c_idx.size, 0))
            cov = r[np.ix_(self.c_idx, self.c_idx)] if d else np.zeros((0, 0))
        self.chol = np.linalg.cholesky(_nearest_pd(cov)) if self.c_idx.size else \
            np.zeros((0, 0))
        parents = enc.conditional_parents
        for h in self.helpers:
            par = parents.get(h)
            if par is not None and par not in self.helpers:
                self.notes.append(f"{fit.relationship.child}: helper {h!r} is encoded "
                                  f"conditionally on child column {par!r}; parent values use "
                                  f"marginal intervals (approximation)")
        self._dtypes = {c: dtype_from_string(self.plan.schemas[c].physical_dtype)
                        if c in self.plan.schemas else None for c in self.plan.output_columns}

    # -- latent ----------------------------------------------------------------------------
    def encode_parents(self, helper_values: pl.DataFrame, rng: np.random.Generator
                       ) -> np.ndarray:
        """Helper latents ``(n_parents, |p|)`` of the generated parent values."""
        enc = self.encoder
        n = helper_values.height
        if enc is None or not self.p_idx.size:
            return np.zeros((n, 0))
        cols = []
        for name in enc.columns:
            dt = dtype_from_string(self.plan.schemas[name].physical_dtype)
            if name in helper_values.columns:
                cols.append(cast_to(helper_values.get_column(name), dt).alias(name))
            else:
                cols.append(pl.Series(name, [None] * n, dtype=dt or pl.Float64))
        z = enc.encode(pl.DataFrame(cols, height=n), rng)
        return z[:, self.p_idx]

    def sample_latent(self, zp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        m = zp.shape[0]
        z = np.empty((m, len(self.latent)))
        if self.p_idx.size:
            z[:, self.p_idx] = zp
        if self.c_idx.size:
            e = rng.standard_normal((m, self.c_idx.size))
            z[:, self.c_idx] = zp @ self.coef.T + e @ self.chol.T
        return z

    # -- rows ------------------------------------------------------------------------------
    def candidates(self, z: np.ndarray, helper_rows: pl.DataFrame,
                   decode_rng: np.random.Generator, pools: Any = None,
                   pool_rng: np.random.Generator | None = None) -> pl.DataFrame:
        plan = self.plan
        m = z.shape[0]
        df = pl.DataFrame({_ROW: np.zeros(m, dtype=np.int8)})
        if self.encoder is not None and len(self.latent):
            feats = self.encoder.decode(z, decode_rng)
            if pools is not None and pool_rng is not None:
                # pooled rows of pseudonymised columns get fresh stand-ins (ADR-0019), as in
                # a single-table generator
                feats = pools.expand(feats, pool_rng)
            fixed = [cast_to(feats.get_column(c), self._dtypes.get(c)) for c in feats.columns]
            df = df.hstack(fixed)
        if helper_rows.width:
            df = df.with_columns(cast_to(helper_rows.get_column(h), self._dtypes.get(h))
                                 .alias(h) for h in helper_rows.columns if h in df.columns)
        if plan.repairs:
            df, _ = apply_repairs(df, plan.repairs)
        extra = []
        for c, v in plan.constants.items():
            s = cast_to(pl.Series(c, [v]), self._dtypes.get(c))
            extra.append(s.new_from_index(0, m) if m else s.clear())
        for c in plan.unmodeled:
            extra.append(pl.repeat(None, m, dtype=self._dtypes.get(c) or pl.Null,
                                   eager=True).alias(c))
        if extra:
            df = df.with_columns(extra)
        for d in plan.derived:
            df = df.with_columns(d.expr.alias(d.column))
            dt = self._dtypes.get(d.column)
            if dt is not None and df.schema[d.column] != dt:
                df = df.with_columns(cast_to(df.get_column(d.column), dt))
        return df


class RelationalGenerator:
    """Generate related tables from a :class:`RelationalFingerprint`."""

    def __init__(self, rfp: RelationalFingerprint) -> None:
        self.rfp = rfp
        self.schema = rfp.schema
        self.generators = {n: Generator(fp) for n, fp in rfp.fingerprints.items()}
        self.samplers: dict[str, _ChildSampler] = {}
        self.notes: list[str] = []
        #: per child table of the last :meth:`generate`: ``child_rows`` and
        #: ``cross_constraint_rows_set``, the rows set to their parent's value to keep a
        #: cross-table ordering (module doc); not stored in any file
        self.last_diagnostics: dict[str, dict[str, int]] = {}
        for f in rfp.section.relationships:
            s = _ChildSampler(self.generators[f.relationship.child], f)
            self.samplers[f.relationship.child] = s
            self.notes.extend(s.notes)

    @classmethod
    def from_fingerprint(cls, rfp_or_path: Any) -> RelationalGenerator:
        if isinstance(rfp_or_path, RelationalFingerprint):
            return cls(rfp_or_path)
        return cls(RelationalFingerprint.load(rfp_or_path))

    def _roots(self, n_root: dict[str, int] | int | None) -> dict[str, int]:
        roots = self.schema.roots
        info = self.rfp.section.tables
        if n_root is None:
            out = {r: info[r].source_records for r in roots}
        elif isinstance(n_root, dict):
            unknown = sorted(set(n_root) - set(roots))
            if unknown:
                raise ValueError(f"n_root names non-root tables {unknown}; roots are {roots}")
            out = {r: int(n_root.get(r, info[r].source_records)) for r in roots}
        else:
            out = {r: int(n_root) for r in roots}
        for r, n in out.items():
            if n < 0:
                raise ValueError(f"n_root[{r!r}] must be >= 0")
        return out

    # -----------------------------------------------------------------------------------------
    def generate(self, n_root: dict[str, int] | int | None = None, seed: int = 42, *,
                 keep_helpers: bool = False) -> dict[str, pl.DataFrame]:
        """Generate every table. ``n_root`` sets the row count of the root tables (an int
        applies to every root; default: the source sizes). Child sizes follow from the
        generated child counts."""
        seed = int(seed)
        sizes = self._roots(n_root)
        full: dict[str, pl.DataFrame] = {}
        self.last_diagnostics = {}
        for name in self.schema.topological_order():
            if name in sizes:
                full[name] = self.generators[name].generate(sizes[name],
                                                            seed=_table_seed(seed, name))
            else:
                rel = self.schema.parents_of(name)[0]
                full[name] = self._child(name, rel, full[rel.parent], seed)
            for crel in self.schema.children_of(name):
                fit = self.samplers[crel.child].fit
                if fit.count_strata is not None:
                    full[name] = stratify_counts(full[name], fit,
                                                 stream(seed, "relational", crel.child,
                                                        "strata"))
        out = {}
        for name in self.schema.tables:
            info = self.rfp.section.tables[name]
            df = full[name]
            cols = list(info.columns)
            if keep_helpers:
                cols += [c for c in info.count_columns if c in df.columns]
            out[name] = df.select(cols)
        return out

    def _child(self, name: str, rel: Any, parent: pl.DataFrame, seed: int) -> pl.DataFrame:
        sampler = self.samplers[name]
        fit = sampler.fit
        fp = self.rfp.fingerprints[name]
        cross = [c for c in self.rfp.section.cross_constraints if c.child == name]
        counts_s = parent.get_column(fit.count_column).cast(pl.Float64).fill_null(0.0)
        counts = np.clip(np.rint(counts_s.fill_nan(0.0).to_numpy()), 0, None).astype(np.int64)
        m = int(counts.sum())
        idx = np.repeat(np.arange(parent.height), counts)
        helper_parent = parent.select([pl.col(c.parent_column).alias(c.helper_column)
                                       for c in fit.conditioning])
        zp_par = sampler.encode_parents(helper_parent, stream(seed, "relational", name,
                                                              "parent_encode"))
        if zp_par.ndim != 2 or zp_par.shape[0] != parent.height:
            # No conditioning columns (child independent of parent attributes): an empty
            # (rows, 0) latent block keeps indexing and Gaussian conditioning well-defined.
            zp_par = np.zeros((parent.height, 0))
        zp = zp_par[idx]
        helper_rows = helper_parent[idx] if helper_parent.width else pl.DataFrame()
        parent_rows = parent[idx]
        lat_rng = stream(seed, "relational", name, "latent")
        dec_rng = stream(seed, "relational", name, "decode")
        table_seed = _table_seed(seed, name)
        pools = sampler.gen._stand_ins(table_seed)
        pool_rng = stream(seed, "relational", name, "stand_in") if pools is not None else None

        frame = sampler.candidates(sampler.sample_latent(zp, lat_rng), helper_rows, dec_rng,
                                   pools, pool_rng)
        max_rounds = max(1, int(fp.manifest.generation.max_rejection_rounds))
        rounds = 1
        set_rows = 0
        while True:
            bad = self._violations(frame, sampler, cross, parent_rows, rel)
            if not bad.any():
                break
            if rounds >= max_rounds:
                frame, set_rows = _keep_orderings(frame, sampler, cross, parent_rows)
                bad = self._violations(frame, sampler, cross, parent_rows, rel)
                if not bad.any():
                    break
                raise GenerationError(
                    f"table {name!r}: {int(bad.sum())} of {m} child rows still violate "
                    f"constraints after {rounds} rejection rounds; the constraints may be "
                    f"infeasible given the parent rows")
            rows = np.flatnonzero(bad)
            redo = sampler.candidates(sampler.sample_latent(zp[rows], lat_rng),
                                      helper_rows[rows] if helper_rows.width
                                      else pl.DataFrame(), dec_rng, pools, pool_rng)
            frame = _replace_rows(frame, rows, redo)
            rounds += 1
        self.last_diagnostics[name] = {"child_rows": m, "cross_constraint_rows_set": set_rows}

        # keys: fresh primary key; foreign key -> synthetic parent's primary key
        plan = sampler.plan
        ids = []
        for col, spec in plan.identifiers.items():
            s = generate_identifier(spec, plan.schemas.get(col), m, 0,
                                    stream(seed, "relational", name, "identifier", col, "key"),
                                    stream(seed, "relational", name, "identifier", col))
            ids.append(cast_to(s.alias(col), sampler._dtypes.get(col)))
        if ids:
            frame = frame.with_columns(ids)
        if plan.references:
            # reference keys of the child's own columns (ADR-0013): group sizes -> fresh keys
            from ectype.profiling.reference import finish_references
            frame = finish_references(
                frame, plan.references, 0,
                lambda col: stream(seed, "relational", name, "reference", col))
        fk_schema = next((c for c in fp.manifest.columns if c.name == rel.child_fk), None)
        fk = parent_rows.get_column(rel.parent_key)
        fk = cast_to(fk, dtype_from_string(fk_schema.physical_dtype) if fk_schema else None)
        frame = frame.with_columns(fk.alias(rel.child_fk))
        cols = [c for c in plan.output_columns if c in frame.columns]
        if rel.child_fk not in cols:
            cols.append(rel.child_fk)
        return frame.select([cast_to(frame.get_column(c), sampler._dtypes.get(c))
                             if c in sampler._dtypes else frame.get_column(c) for c in cols])

    @staticmethod
    def _violations(frame: pl.DataFrame, sampler: _ChildSampler, cross: list[Any],
                    parent_rows: pl.DataFrame, rel: Any) -> np.ndarray:
        bad = np.zeros(frame.height, dtype=bool)
        if sampler.plan.constraints:
            for mk in violation_masks(frame, sampler.plan.constraints).values():
                bad |= mk
        if cross and frame.height:
            p = parent_rows.rename({c: f"parent.{c}" for c in parent_rows.columns})
            joined = pl.concat([frame, p], how="horizontal")
            for mk in cross_violations(joined, cross).values():
                bad |= mk
        return bad


def stratify_counts(parent: pl.DataFrame, fit: RelationshipFit, rng: np.random.Generator
                    ) -> pl.DataFrame:
    """Within-category quantile matching of the generated child counts.

    For every category ``g`` of ``fit.count_strata.column`` the generated counts of the parents
    in ``g`` are ranked (ties broken at random), mapped to ``u = (rank + 0.5) / n_g`` and
    replaced by the stored conditional quantile ``Q_{count | g}(u)`` (linear interpolation over
    the stored levels, rounded). The copula's ordering *within* each category -- and so its
    dependence on the other parent attributes -- is kept; the conditional count distribution
    per category matches the fingerprint. Unseen / pooled labels use ``"__other__"``.
    """
    st = fit.count_strata
    col = fit.count_column
    if st is None or st.column not in parent.columns or col not in parent.columns             or parent.height == 0:
        return parent
    lab = strata_labels(parent.get_column(st.column))
    known = set(st.labels)
    lab = np.where(np.isin(lab, list(known)), lab, OTHER)
    counts = parent.get_column(col).cast(pl.Float64).fill_null(0.0).fill_nan(0.0).to_numpy()
    jitter = rng.random(counts.size)
    out = counts.copy()
    for g, lv, q in zip(st.labels, st.levels, st.quantiles, strict=True):
        idx = np.flatnonzero(lab == g)
        if idx.size == 0:
            continue
        order = np.lexsort((jitter[idx], counts[idx]))
        u = np.empty(idx.size)
        u[order] = (np.arange(idx.size) + 0.5) / idx.size
        out[idx] = np.rint(np.interp(u, np.asarray(lv), np.asarray(q)))
    s = pl.Series(col, np.clip(out, 0, None)).cast(parent.schema[col], strict=False)
    return parent.with_columns(s)


def _ordering_form(expression: str) -> tuple[str, str, str] | None:
    """``(child_col, op, parent_col)`` when ``expression`` is ``child_col op parent.col`` with
    ``op`` one of ``>=``, ``>``, ``<=``, ``<``; ``None`` for any other expression."""
    try:
        node = parse(rewrite_parent_refs(expression))
    except Exception:  # noqa: BLE001 - a constraint that does not parse is not of the form
        return None
    if not (isinstance(node, Binary) and node.op in (">=", ">", "<=", "<")
            and isinstance(node.left, Column) and isinstance(node.right, Column)):
        return None
    child, par = node.left.name, node.right.name
    if child.startswith("parent.") or not par.startswith("parent."):
        return None
    return child, node.op, par[len("parent."):]


def _beyond(parent: pl.Series, dtype: pl.DataType, op: str) -> pl.Series | None:
    """The value of ``dtype`` nearest ``parent`` on the allowed side of ``child op parent``:
    the parent's value, or for a strict inequality the next value the child column can hold
    beyond it (integers and dates: one unit; floats: the adjacent float of the column's
    precision). ``None`` for a type this does not cover."""
    up = op in (">=", ">")
    strict = op in (">", "<")
    if dtype.is_integer():
        v = parent.cast(pl.Float64, strict=False).to_numpy()
        if up:
            out = np.floor(v) + 1 if strict else np.ceil(v)
        else:
            out = np.ceil(v) - 1 if strict else np.floor(v)
        return pl.Series(out).cast(dtype, strict=False)
    if dtype == pl.Date or isinstance(dtype, pl.Datetime):
        phys = parent.cast(dtype, strict=False).to_physical().cast(pl.Int64)
        if strict:
            phys = phys + (1 if up else -1)
        return phys.cast(pl.Int32 if dtype == pl.Date else pl.Int64).cast(dtype)
    if dtype.is_float():
        ftype = np.float32 if dtype == pl.Float32 else np.float64
        v = parent.cast(pl.Float64, strict=False).to_numpy()
        x = v.astype(ftype)
        if up:
            lag = (x <= v) if strict else (x < v)
            x = np.where(lag, np.nextafter(x, ftype(np.inf)), x)
        else:
            lag = (x >= v) if strict else (x > v)
            x = np.where(lag, np.nextafter(x, ftype(-np.inf)), x)
        return pl.Series(x).cast(dtype)
    return None


def _keep_orderings(frame: pl.DataFrame, sampler: _ChildSampler, cross: list[Any],
                    parent_rows: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """``frame`` with the rows that break a cross-table constraint of the form
    ``child_col op parent.col`` set to the parent's value (:func:`_beyond`), and the number of
    rows set. Rows that break the child's own hard constraints, or a constraint of another
    form, are left as they are (the caller raises)."""
    if not cross or not frame.height:
        return frame, 0
    own = np.zeros(frame.height, dtype=bool)
    if sampler.plan.constraints:
        for mk in violation_masks(frame, sampler.plan.constraints).values():
            own |= mk
    p = parent_rows.rename({c: f"parent.{c}" for c in parent_rows.columns})
    joined = pl.concat([frame, p], how="horizontal")
    masks = cross_violations(joined, cross)
    changed = np.zeros(frame.height, dtype=bool)
    for c in cross:
        mk = masks[c.id] & ~own
        form = _ordering_form(c.expression)
        if not mk.any() or form is None:
            continue
        child, op, par = form
        if child not in frame.columns or par not in parent_rows.columns:
            continue
        rows = np.flatnonzero(mk)
        s = frame.get_column(child)
        new = _beyond(parent_rows.get_column(par)[rows], s.dtype, op)
        if new is None:
            continue
        frame = frame.with_columns(s.clone().scatter(rows, new))
        changed[rows] = True
    return frame, int(changed.sum())


def _replace_rows(frame: pl.DataFrame, rows: np.ndarray, redo: pl.DataFrame) -> pl.DataFrame:
    redo = redo.select(frame.columns)
    pos = np.arange(frame.height)
    keep = np.ones(frame.height, dtype=bool)
    keep[rows] = False
    a = frame.filter(pl.Series(keep)).with_columns(pl.Series("__pos", pos[keep]))
    b = redo.with_columns(pl.Series("__pos", rows))
    return pl.concat([a, b], how="vertical_relaxed").sort("__pos").drop("__pos")


def generate_relational(rfp: RelationalFingerprint | Any, n_root: dict[str, int] | int | None
                        = None, seed: int = 42) -> dict[str, pl.DataFrame]:
    """Shortcut for ``RelationalGenerator.from_fingerprint(rfp).generate(n_root, seed)``."""
    return RelationalGenerator.from_fingerprint(rfp).generate(n_root, seed)


__all__ = ["RelationalGenerator", "generate_relational", "stratify_counts"]
