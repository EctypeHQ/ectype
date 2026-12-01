"""The stand-in tokens of a pseudonym column follow what the fingerprint stores, not the rows
(ADR-0031; ``profiling.pseudonym``).

The token stream was seeded by a digest of every source value with its count, so one row more
or less of any value, or one single-row value written differently, drew other tokens: another
tag, another numbering, other shape-style codes, stored and generated. Under a policy with a
minimum ``m`` above 1 the stream is now seeded from the fit's seed, the column's name and the
counts the categorical marginal stores for the column (after pooling, as a partition of the
stored count of its filled rows), so two tables whose stored content for the column is equal
draw the same tokens. ``research`` keeps the released stream.

All values are fabricated.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from below_minimum import POLICIES, assert_plant_is_control, fit, generated, ks, minimum

N = 2000
STYLES = ("indexed", "shape", "int", "email")
OVERRIDES = {"who": {"role": "pseudonym"}}


def _value(style: str, tag: str, j: int):
    if style == "indexed":
        return f"{tag} person {j:04d}"
    if style == "shape":
        base = {"name": 200, "rare": 300, "lone": 400, "solo": 500}[tag]
        return f"({base + j % 100}) 555-{j:04d}"
    if style == "int":
        # seven digits: room for 9,000,000 codes, so a drawn code meets a planted value (and
        # is drawn again, see test_a_rare_value_equal_to_a_drawn_stand_in_changes_that_one)
        # almost never
        return {"name": 1_000_000, "rare": 3_000_000, "lone": 5_000_000,
                "solo": 7_000_000}[tag] + j
    return f"{tag}.{j:04d}@mail.test"


def _frame(style: str, pooled: int, k: int, tag: str, kept: int = 40) -> pl.DataFrame:
    """``N`` rows of ``kept`` levels of about ``N / kept`` rows, ``pooled`` single-row values,
    and ``k`` rows written as ``tag``: single-row values "lone" / "solo", or "name" (the first
    kept level)."""
    r = np.random.default_rng(5)
    vals = [_value(style, "name", int(i)) for i in r.integers(0, kept, N)]
    for j in range(pooled):
        vals[j] = _value(style, "rare", j)
    for j in range(k):
        vals[pooled + j] = _value(style, tag, 0 if tag == "name" else j)
    return pl.DataFrame({"who": pl.Series(vals, dtype=pl.Int64 if style == "int" else pl.String),
                         "x": np.random.default_rng(3).normal(0, 1, N)})


def _tokens(fp) -> list[str]:
    return sorted(str(v) for v in generated(fp)["who"].drop_nulls().unique().to_list())


@pytest.mark.parametrize(("style", "policy", "k", "pooled"),
                         [(s, p, k, q) for s in STYLES for p in POLICIES for k in ks(p)
                          for q in (0, 60)])
def test_a_few_single_row_values_written_otherwise_draw_the_same_tokens(style, policy, k,
                                                                        pooled):
    """``k`` rows of new single-row values store and generate what ``k`` rows of other new
    single-row values do: every stored count is equal, so the tokens are too. On the released
    0.3.0 (and before this repair) the digest of every value drew another tag and numbering
    (indexed, e-mail) or other codes (shape, integer)."""
    assert_plant_is_control(policy, _frame(style, pooled, k, "lone"),
                            _frame(style, pooled, k, "solo"), overrides=OVERRIDES)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("policy", POLICIES)
def test_2m_rows_of_a_new_kept_level_draw_other_tokens(style, policy):
    """A change of what is stored (here a new level of ``2 m`` rows) draws other tokens
    (counter-test: nothing links two fingerprints of different stored content)."""
    m = minimum(policy)
    a = fit(policy, _frame(style, 60, 0, "lone"), overrides=OVERRIDES)
    b_df = _frame(style, 60, 0, "lone").with_columns(
        pl.when(pl.int_range(pl.len()) >= N - 2 * m)
        .then(pl.lit(_value(style, "solo", 0)))
        .otherwise(pl.col("who")).alias("who"))
    b = fit(policy, b_df, overrides=OVERRIDES)
    ta, tb = set(_tokens(a)), set(_tokens(b))
    assert len(ta & tb) < 0.1 * len(ta)


@pytest.mark.parametrize("style", STYLES)
def test_research_draws_from_every_value(style):
    """Under ``research`` the released stream: one single-row value written otherwise draws
    other tokens."""
    a = fit("research", _frame(style, 60, 1, "lone"), overrides=OVERRIDES)
    b = fit("research", _frame(style, 60, 1, "solo"), overrides=OVERRIDES)
    ta, tb = set(_tokens(a)), set(_tokens(b))
    assert len(ta & tb) < 0.1 * len(ta)


# ----------------- the stored pool count (place (b), pseudonym._pseudonymise_column n_stored)

def _phones(pooled: int, k: int, planted: bool) -> pl.DataFrame:
    """Phone-like values: 40 kept levels, ``pooled`` single-row values, and ``k`` rows of new
    single-row values (planted) or empty (the control: fewer than ``m`` empty cells are none)."""
    r = np.random.default_rng(5)
    vals = [f"({200 + int(i) % 100}) 555-{int(i):04d}" for i in r.integers(0, 40, N)]
    for j in range(pooled):
        vals[j] = f"({300 + j % 100}) 555-{j:04d}"
    for j in range(k):
        vals[pooled + j] = f"({400 + j % 100}) 555-{j:04d}" if planted else None
    return pl.DataFrame({"who": vals, "x": np.random.default_rng(3).normal(0, 1, N)})


def _pool_and_other(fp) -> tuple[int, int, str]:
    """The stored pool count, the stored count of ``__other__`` (from the marginal's
    probabilities and the row count) and the column's pseudonym note (the one that names the
    pool; after the merge of the 0.3.2 development line the marginal's own pooling note comes after it, a
    stored count of the rare rows of its own)."""
    from ectype.fingerprint.disclosure import OTHER

    labels, probs, _ = _stored(fp)
    rows = int(fp.manifest.dataset.source_records)
    other = int(round(sum(p for lab, p in zip(labels, probs) if lab == OTHER) * rows))
    notes = [c for c in fp.manifest.columns if c.name == "who"][0].notes
    note = next((n for n in notes if n.startswith("pseudonymised")), notes[-1])
    return int(fp.manifest.model.stand_ins["who"].params["count"]), other, note


@pytest.mark.parametrize(("policy", "k"), [(p, k) for p in POLICIES for k in ks(p)])
@pytest.mark.parametrize("pooled", [40, 61, 95, 133, 187])
def test_the_pool_count_follows_the_stored_count_of_the_pooled_rows(policy, k, pooled):
    """The stand-in pool's count is the size law's count for the pooled rows as the marginal
    stores them (a multiple of ``m``), not for the exact pooled rows: on the released 0.3.0
    (and before this repair) it gave the exact number back to about two rows (R6)."""
    from ectype.profiling.pseudonym import pool_size

    fp = fit(policy, _phones(pooled, k, True), overrides=OVERRIDES)
    count, other, _ = _pool_and_other(fp)
    assert other % minimum(policy) == 0
    assert count == pool_size(other, minimum(policy))


@pytest.mark.parametrize(("policy", "k", "pooled"),
                         [("standard", 1, 60), ("standard", 9, 85), ("strict", 1, 60),
                          ("strict", 19, 69)])
def test_k_more_pooled_rows_store_the_pool_of_k_empty_cells(policy, k, pooled):
    """``k`` rows of new single-row values store the pool count and pool note that ``k`` empty
    cells do, where the marginal stores the same count of pooled rows for both (the sizes
    here; elsewhere the stored count itself crosses a multiple of ``m``, the rule's edge).
    Sizes chosen on the merged engine (the development line's partition, whose ties go by count, then
    label: ADR-0031's order independence); strict k = 19 at 70 pooled rows stored 100
    against 80 there, 69 stores 80 for both (a development scan, not published).
    The rest of the file is not compared: the column's confidence and stored distinct count
    are readings of their own (structural)."""
    p = _pool_and_other(fit(policy, _phones(pooled, k, True), overrides=OVERRIDES))
    c = _pool_and_other(fit(policy, _phones(pooled, k, False), overrides=OVERRIDES))
    assert p[1] == c[1]
    assert p == c


# ----------------- the width of numbered tokens (place (c), pseudonym._indexed_tokens)

def _names(pooled: int, k: int, planted: bool) -> pl.DataFrame:
    """60 kept names, ``pooled`` single-row names, and ``k`` rows of new single-row names
    (planted) or empty (control)."""
    r = np.random.default_rng(5)
    vals = [f"p{int(i):03d} person" for i in r.integers(0, 60, N)]
    for j in range(pooled):
        vals[j] = f"r{j:04d} person"
    for j in range(k):
        vals[pooled + j] = f"l{j:04d} person" if planted else None
    return pl.DataFrame({"who": vals, "x": np.random.default_rng(3).normal(0, 1, N)})


@pytest.mark.parametrize(("policy", "k", "pooled"),
                         [("standard", 1, 70), ("standard", 9, 75), ("strict", 1, 43),
                          ("strict", 19, 105)])
def test_k_more_pooled_rows_leave_the_width_of_numbered_tokens(policy, k, pooled):
    """The numbered tokens' width follows the kept levels and the pool (``n_kept + n_pool``):
    ``k`` rows of new single-row values store the width ``k`` empty cells do where the stored
    count of the pooled rows is equal. Before the pool followed the stored count (70ea6c5),
    strict k = 19 at 43 pooled rows wrote 12-character tokens against 11 (the pool count of
    the exact rows crossed 100 with the kept levels). The k = m - 1 sizes are chosen on the
    merged engine, where the development line's partition (ties by count, then label) stores other
    ``__other__`` counts at 85 (standard) and 43 (strict): 75 and 105 store equal ones
    (a development scan); at 105 both widths are 12, so the strict case no
    longer sits at the width's edge (no size near it stores equal counts)."""
    fp = fit(policy, _names(pooled, k, True), overrides=OVERRIDES)
    fc = fit(policy, _names(pooled, k, False), overrides=OVERRIDES)
    (lp, _, _), (lc, _, _) = _stored(fp), _stored(fc)
    assert _pool_and_other(fp)[1] == _pool_and_other(fc)[1]
    assert {len(x) for x in lp if x != "__other__"} == {len(x) for x in lc if x != "__other__"}
    assert fp.manifest.model.stand_ins["who"].params["width"] == \
        fc.manifest.model.stand_ins["who"].params["width"]


# ----------------- the fallback width of integer codes (place (c), pseudonym._shape_tokens)

#: (policy, k, kept codes, pooled rows) where the plant moved the fallback width before the
#: repair while the stored count of the pooled rows is equal (a scan of the kept codes at 140
#: pooled rows; for k = m - 1 the stored count itself always differed there)
FALLBACK_CASES = [("standard", 1, 46, 140), ("strict", 1, 48, 140)]


def _codes3(kept: int, pooled: int, k: int, planted: bool) -> pl.DataFrame:
    """3-digit integer codes with too little room for stand-ins of their own width (the
    fallback width is used): ``kept`` kept codes, ``pooled`` single-row codes, and ``k`` rows of new
    single-row codes (planted) or empty (control)."""
    r = np.random.default_rng(5)
    vals = [100 + int(i) for i in r.integers(0, kept, N)]
    for j in range(pooled):
        vals[j] = 300 + j
    for j in range(k):
        vals[pooled + j] = 800 + j if planted else None
    return pl.DataFrame({"who": pl.Series(vals, dtype=pl.Int64),
                         "x": np.random.default_rng(3).normal(0, 1, N)})


@pytest.mark.parametrize(("policy", "k", "kept", "pooled"), FALLBACK_CASES)
def test_k_more_rare_codes_leave_the_fallback_width(policy, k, kept, pooled):
    """The fallback width of integer stand-ins is sized for the kept levels and the stored
    count of the pooled rows, not for every distinct code: ``k`` rows of new single-row codes
    store the width ``k`` empty cells do where the stored count of the pooled rows is equal.
    Before this repair the rare codes counted one by one added a digit at these sizes.

    Only k = 1 is planted. With k = m - 1 the plant holds m - 1 pooled rows more than the
    control, and the stored count of the pooled rows (the nearest multiple of m) then crosses a
    multiple of m itself: at 140 pooled rows 140 against 149 are stored as 140 against 150
    (standard), 140 against 159 as 140 against 160 (strict). The precondition of this test
    (an equal stored ``__other__`` count) fails, so such a case would test the stored count,
    not the width; the scan of the kept codes at 140 pooled rows found no k = m - 1 case with
    an equal stored count."""
    fp = fit(policy, _codes3(kept, pooled, k, True), overrides=OVERRIDES)
    fc = fit(policy, _codes3(kept, pooled, k, False), overrides=OVERRIDES)
    (lp, _, sp), (lc, _, sc) = _stored(fp), _stored(fc)
    assert _pool_and_other(fp)[1] == _pool_and_other(fc)[1]
    assert {len(x) for x in lp if x != "__other__"} == {len(x) for x in lc if x != "__other__"}
    assert {len(x) for x in sp} == {len(x) for x in sc}


# ----------------- the collision of a drawn stand-in with a source value (4-digit codes)

def _codes4(planted: int) -> pl.DataFrame:
    """4-digit integer codes (room for 9,000 codes): 40 kept levels, 60 single-row values and
    one row written as ``planted``."""
    r = np.random.default_rng(5)
    vals = [1000 + int(i) for i in r.integers(0, 40, N)]
    for j in range(60):
        vals[j] = 3000 + j
    vals[60] = planted
    return pl.DataFrame({"who": pl.Series(vals, dtype=pl.Int64),
                         "x": np.random.default_rng(3).normal(0, 1, N)})


def _stored(fp, name: str = "who") -> tuple[list[str], np.ndarray, list[str]]:
    """What the file holds of the column: the marginal's labels and probabilities, and the
    stored shape-style stand-ins of its pool."""
    arrays = fp._live_arrays()
    spec = fp.manifest.model.marginals[name]
    labels = [str(x) for x in np.asarray(arrays[spec.arrays["labels"]]).tolist()]
    probs = np.asarray(arrays[spec.arrays["probs"]], dtype=np.float64)
    pool = fp.manifest.model.stand_ins.get(name)
    stand_ins = ([str(x) for x in np.asarray(arrays[pool.arrays["tokens"]]).tolist()]
                 if pool is not None and "tokens" in pool.arrays else [])
    return labels, probs, stand_ins


def _replay_from_file(fp, policy: str, name: str = "who") -> set[str]:
    """The attack on a stream seeded from stored content only: rebuild the stream from the
    file alone (the fit seed of its provenance, the column's name, the row count, the stored
    counts after pooling), draw the kept levels' and the pool's stand-ins again with no source
    value to avoid, and return the drawn stand-ins the file does not hold: the candidates the
    fit skipped because they equal a source value."""
    import hashlib

    from ectype.fingerprint.disclosure import OTHER, resolve_policy
    from ectype.profiling.pseudonym import _shape_tokens
    from ectype.rng import stream

    m = fp.manifest
    seed, rows = int(m.provenance.fit_seed), int(m.dataset.source_records)
    labels, probs, stand_ins = _stored(fp, name)
    parts = np.rint(probs * rows).astype(np.int64)
    kept = sorted((int(-c), lab) for lab, c in zip(labels, parts) if lab != OTHER)
    seq = [("k", -c) for c, _ in kept] + [("o", int(c)) for lab, c in zip(labels, parts)
                                         if lab == OTHER]
    h = hashlib.sha256()
    h.update(f"ectype.pseudonym.stored\x1f{seed}\x1f{name}\x1f{rows}\x1f".encode())
    for tag, c in seq:
        h.update(f"{tag}{c}\x1f".encode())
    rng = stream(int.from_bytes(h.digest()[:16], "little"), "pseudonym", name)
    rng.permutation(len(kept))
    support = int(resolve_policy(policy).min_category_support)
    drawn = _shape_tokens(name, pl.Series(name, [lab for _, lab in kept], dtype=pl.String),
                          len(kept) + len(stand_ins), set(), support, rng, pl.Int64,
                          n_values=len(kept))
    return set(drawn or []) - set(labels) - set(stand_ins)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_file_alone_cannot_replay_the_stream_and_find_a_source_value(policy):
    """A source value that a drawn stand-in met is skipped; were the stream seeded from what
    the file stores only, anyone holding the file could replay it and read the skipped value
    off as a gap. The kept values' digest in the seed (amended decision 1) prevents the replay:
    the planted value (equal to a stand-in the control draws) is not recovered from the
    plant's file, and the replay meets almost none of the file's stand-ins."""
    control = fit(policy, _codes4(7000), overrides=OVERRIDES)
    labels, _, stand_ins = _stored(control)
    planted = int(sorted(x for x in labels if x.isdigit())[0])
    plant = fit(policy, _codes4(planted), overrides=OVERRIDES)
    found = _replay_from_file(plant, policy)
    assert str(planted) not in found
    p_labels, _, p_stand_ins = _stored(plant)
    assert len(found) > 0.9 * (len(p_labels) + len(p_stand_ins) - 1)   # an unrelated stream


@pytest.mark.parametrize("policy", POLICIES)
def test_a_rare_value_equal_to_a_drawn_stand_in_changes_that_one(policy):
    """The edge the rule keeps (a proposed stated exception): a stand-in is never a source
    value, so a single-row value equal to a stand-in the stream draws makes the fit draw that
    stand-in again. Exactly one stored label differs from the control's (whose single-row
    value meets no stand-in); every stored probability and every pool stand-in is equal."""
    control = fit(policy, _codes4(7000), overrides=OVERRIDES)
    labels, probs, stand_ins = _stored(control)
    planted = sorted(x for x in labels if x.isdigit())[0]
    plant = fit(policy, _codes4(int(planted)), overrides=OVERRIDES)
    p_labels, p_probs, p_stand_ins = _stored(plant)
    assert set(labels) - set(p_labels) == {planted}
    assert len(set(p_labels) - set(labels)) == 1 and planted not in p_labels
    assert sorted(p_probs.tolist()) == sorted(probs.tolist())
    assert p_stand_ins == stand_ins
