"""The conditional draw of the chain copula (ADR-0030 section 3): ``ChainCopula.prefix_of``,
``ChainCopula.sample_given`` and ``MixedEncoder.encode_columns``.

The draw given a prefix of the chain order is the unconditional draw cut in two, so its test
is an identity: with the prefix of rows ``sample`` drew and the random stream advanced past
the uniforms ``sample`` used for the prefix, ``sample_given`` gives ``sample``'s rows bit for
bit. Fabricated tables only.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import polars as pl
import pytest
from scipy import special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import POLICIES
from ectype.models.base import joint_from_spec
from ectype.models.chain import ChainCopula
from ectype.models.encoding import MixedEncoder
from ectype.rng import stream

POLICY = POLICIES["standard"]


def _normal_scores(x: np.ndarray) -> np.ndarray:
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / len(x))


def _encoder(df: pl.DataFrame, *, conditional: bool) -> MixedEncoder:
    from ectype.io.values import column_to_values
    from ectype.profiling.structural import profile_structure
    from ectype.profiling.univariate import fit_categorical, fit_marginal
    from ectype.types import LogicalType

    cols = profile_structure(df, policy=POLICY)
    marginals = {}
    for c in cols:
        if c.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            marginals[c.name] = fit_categorical(df[c.name], c, POLICY)
        else:
            v = column_to_values(df[c.name], c)
            marginals[c.name], _ = fit_marginal(v[~np.isnan(v)], c, POLICY,
                                                stream(0, "marginal", c.name))
    return MixedEncoder.fit(df, cols, marginals, POLICY, stream(0, "encoder"),
                            conditional=conditional)


def _mixed_frame(n: int = 5000, seed: int = 0) -> pl.DataFrame:
    """Continuous, categorical, a count, a zero-inflated amount and a column with nulls."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    seg = np.where(x + 0.5 * rng.standard_normal(n) > 0.3, "gold", "basic")
    tier = np.where(seg == "gold", rng.choice(["a", "b", "c"], n, p=[0.8, 0.15, 0.05]),
                    rng.choice(["a", "b", "c"], n, p=[0.1, 0.3, 0.6]))
    visits = rng.poisson(np.exp(0.4 * x + 0.6 * (seg == "gold")))
    spend = np.where(rng.random(n) < np.where(seg == "gold", 0.1, 0.5), 0.0,
                     np.round(np.exp(1.0 + 0.7 * x + 0.3 * rng.standard_normal(n)), 2))
    score = np.where(rng.random(n) < np.where(visits == 0, 0.5, 0.05), np.nan,
                     x + 0.3 * rng.standard_normal(n))
    return pl.DataFrame({"x": x, "seg": seg, "tier": tier, "visits": visits, "spend": spend,
                         "score": score}).with_columns(pl.col("score").fill_nan(None))


class _Fitted:
    def __init__(self, chain: ChainCopula, encoder: MixedEncoder | None = None,
                 frame: pl.DataFrame | None = None) -> None:
        self.chain, self.encoder, self.frame = chain, encoder, frame


@pytest.fixture(scope="module")
def continuous() -> _Fitted:
    """Continuous columns only: two clusters with different correlations."""
    rng = stream(0, "unit-chain-conditional-mixture")
    n = 4000
    lab = rng.random(n) < 0.5
    e = rng.standard_normal((n, 4))
    c1 = np.linalg.cholesky(np.array([[1, .7, .2, .1], [.7, 1, .1, 0], [.2, .1, 1, .5],
                                      [.1, 0, .5, 1]]))
    c2 = np.linalg.cholesky(np.array([[1, -.7, 0, 0], [-.7, 1, .3, 0], [0, .3, 1, -.4],
                                      [0, 0, -.4, 1]]))
    z = _normal_scores(np.where(lab[:, None], e @ c1.T - 1.5, e @ c2.T + 1.5))
    return _Fitted(ChainCopula.fit(z, ["a", "b", "c", "d"], policy=POLICY,
                                   rng=stream(1, "chain")))


def _through_encoder(conditional: bool) -> _Fitted:
    df = _mixed_frame()
    enc = _encoder(df, conditional=conditional)
    z = enc.encode(df, stream(0, "encode"))
    chain = ChainCopula.fit(z, list(enc.latent_columns), policy=POLICY, rng=stream(0, "joint"),
                            atoms=enc.latent_atoms, values=enc.latent_values)
    return _Fitted(chain, enc, df)


@pytest.fixture(scope="module")
def mixed() -> _Fitted:
    """Categories, a count, a zero spike and a missingness indicator; no conditional table."""
    f = _through_encoder(conditional=False)
    assert "__missing__score" in f.chain.columns
    assert np.all(f.chain.col_parent < 0) and np.any(f.chain.col_indicator >= 0)
    return f


@pytest.fixture(scope="module")
def parented() -> _Fitted:
    """As ``mixed``, with ``tier`` encoded conditionally on ``seg`` (a conditional table)."""
    f = _through_encoder(conditional=True)
    assert f.encoder.conditional_parents.get("tier") == "seg"
    assert np.any(f.chain.col_parent >= 0)
    return f


def _chains(request: pytest.FixtureRequest) -> list[ChainCopula]:
    return [request.getfixturevalue(n).chain for n in ("continuous", "mixed", "parented")]


def _given(chain: ChainCopula, k: int, n: int, seed: int, *, shuffle: bool = True
           ) -> tuple[np.ndarray, np.ndarray]:
    """``sample(n)`` and the conditional draw given its first ``k`` columns of the order,
    with the stream advanced past the uniforms ``sample`` used for them."""
    full = chain.sample(n, stream(seed, "draw"))
    names = [chain.columns[int(j)] for j in chain.order[:k]]
    if shuffle:                                 # the prefix may be named in any order
        names = names[::-1]
    idx = [chain.columns.index(c) for c in names]
    rng = stream(seed, "draw")
    for _ in range(k):
        rng.random((4, n))
    return full, chain.sample_given(names, full[:, idx], rng)


@pytest.mark.parametrize("name", ["continuous", "mixed", "parented"])
def test_a_draw_given_a_prefix_of_a_sample_is_that_sample(request, name):
    chain = request.getfixturevalue(name).chain
    d = len(chain.columns)
    for k in sorted({0, 1, 2, d // 2, d - 1, d}):
        full, again = _given(chain, k, 3000, seed=k)
        np.testing.assert_array_equal(again, full)
    # (the chain with the conditional table has the parent ahead of the child in its prefix)
    if name == "parented":
        child = int(np.flatnonzero(chain.col_parent >= 0)[0])
        rank = [int(j) for j in chain.order].index(child)
        full, again = _given(chain, rank + 1, 3000, seed=7)
        np.testing.assert_array_equal(again, full)


def test_the_prefix_must_lead_the_order(request):
    for chain in _chains(request):
        order = [chain.columns[int(j)] for j in chain.order]
        assert chain.prefix_of(order[:2][::-1]) == 2
        assert chain.prefix_of([]) == 0
        z = np.zeros((5, 1))
        with pytest.raises(ValueError, match="not the first 1 columns"):
            chain.prefix_of([order[1]])
        with pytest.raises(ValueError, match="not the first 1 columns"):
            chain.sample_given([order[-1]], z, stream(0, "x"))
        with pytest.raises(ValueError, match="not latent columns"):
            chain.sample_given(["nope"], z, stream(0, "x"))
        with pytest.raises(ValueError, match="more than once"):
            chain.prefix_of([order[0], order[0]])
        with pytest.raises(ValueError, match="shape"):
            chain.sample_given(order[:1], np.zeros((5, 2)), stream(0, "x"))
        with pytest.raises(ValueError, match="finite"):
            chain.sample_given(order[:1], np.full((5, 1), np.nan), stream(0, "x"))
        assert chain.sample_given(order[:1], np.zeros((0, 1)), stream(0, "x")).shape == (
            0, len(chain.columns))


def test_a_column_is_never_given_without_its_parent_or_indicator(parented):
    chain, enc, df = parented.chain, parented.encoder, parented.frame
    order = [chain.columns[int(j)] for j in chain.order]
    # in the chain: a conditional child or a column with nulls comes after the column it needs
    for child in ("tier", "score"):
        need = "seg" if child == "tier" else "__missing__score"
        head = order[:order.index(child) + 1]
        with pytest.raises(ValueError, match="not the first"):
            chain.prefix_of([c for c in head if c != need])
    # in the encoder: a conditionally encoded column without its parent is refused
    with pytest.raises(ValueError, match="encoded conditionally"):
        enc.encode_columns(df, ["tier"], stream(0, "e"))
    with pytest.raises(ValueError, match="not latent columns"):
        enc.encode_columns(df, ["nope"], stream(0, "e"))
    assert enc.encode_columns(df, ["seg", "tier"], stream(0, "e")).shape == (df.height, 2)


@pytest.mark.parametrize("name", ["mixed", "parented"])
def test_encoding_a_subset_is_encoding_the_table(request, name):
    """All latent columns: ``encode``'s scores bit for bit (the same codecs, imputation,
    jitter and stream). A subset: the scores ``encode`` gives those columns whenever no
    column before them in latent order draws from the stream (a continuous one does not)."""
    f = request.getfixturevalue(name)
    enc, df = f.encoder, f.frame
    full = enc.encode(df, stream(3, "encode"))
    names = list(enc.latent_columns)
    np.testing.assert_array_equal(enc.encode_columns(df, names, stream(3, "encode")), full)
    shuffled = names[::-1]
    np.testing.assert_array_equal(enc.encode_columns(df, shuffled, stream(3, "encode")),
                                  full[:, ::-1])
    lead = names[:1]                            # ``x``: a continuous column, no draws
    np.testing.assert_array_equal(enc.encode_columns(df, lead, stream(3, "encode")),
                                  full[:, :1])
    # the given prefix, encoded, is what a conditional draw takes
    chain = f.chain
    order = [chain.columns[int(j)] for j in chain.order]
    k = 3
    zp = enc.encode_columns(df, order[:k], stream(4, "encode"))
    out = chain.sample_given(order[:k], zp, stream(4, "joint"))
    np.testing.assert_array_equal(out[:, [chain.columns.index(c) for c in order[:k]]], zp)
    # ... and decodes to the given values where they are tied: a category, an empty cell
    back = enc.decode(out)
    for c in order[:k]:
        if c.startswith("__missing__"):
            base = c[len("__missing__"):]
            np.testing.assert_array_equal(back[base].is_null().to_numpy(),
                                          df[base].is_null().to_numpy())
        elif df[c].dtype == pl.String:
            assert back[c].to_list() == df[c].to_list()


def _bin_centre(chain: ChainCopula, j: int, b: int) -> tuple[float, float]:
    """A latent score at the centre of predictor bin ``b`` of continuous column ``j`` (no
    atoms) and the half-width of a window around it that stays inside the bin."""
    n_bins = chain._bins_of(j)
    lo, hi = special.ndtri(b / n_bins), special.ndtri((b + 1) / n_bins)
    mid = float(special.ndtri((b + 0.5) / n_bins))
    return mid, 0.25 * float(min(mid - lo, hi - mid))


def test_a_draw_given_a_value_follows_the_fitted_conditional(continuous, mixed):
    """Rows drawn given a prefix value against the rows of a large unconditional sample whose
    prefix lies near that value: the same distribution of every other column."""
    # a continuous prefix value (the first column of the order, at the centre of a bin)
    chain = continuous.chain
    j0 = int(chain.order[0])
    pool = chain.sample(1_000_000, stream(5, "pool"))
    for b in (40, 64, 100):
        z0, half = _bin_centre(chain, j0, b)
        near = pool[np.abs(pool[:, j0] - z0) < half]
        assert near.shape[0] > 1000
        got = chain.sample_given([chain.columns[j0]], np.full((20_000, 1), z0),
                                 stream(6, "given", b))
        for j in range(len(chain.columns)):
            if j == j0:
                continue
            p = stats.ks_2samp(got[:, j], near[:, j]).pvalue
            assert p > 1e-3, (b, chain.columns[j], p)
            se = np.sqrt(got[:, j].var() / len(got) + near[:, j].var() / len(near))
            assert abs(got[:, j].mean() - near[:, j].mean()) < 4.0 * se, (b, chain.columns[j])
    # an atomic prefix: the first two columns of the order of the mixed chain, at each pair of
    # atoms an unconditional sample holds often enough
    chain = mixed.chain
    head = [int(j) for j in chain.order[:2]]
    pool = chain.sample(200_000, stream(7, "pool"))
    st = [chain._cols[j] for j in head]
    assert all(c.n_atoms for c in st)
    u = special.ndtr(pool)
    atoms = np.column_stack([st[i].assign(u[:, j], np.zeros(len(pool), dtype=np.int64))
                             for i, j in enumerate(head)])
    seen = 0
    for pair in {tuple(r) for r in atoms.tolist()}:
        rows = np.all(atoms == np.asarray(pair), axis=1)
        if rows.sum() < 5000:
            continue
        seen += 1
        # the given scores: those of the sample's own rows (jitter inside the atom included)
        src = pool[rows][:, head][:20_000]
        got = chain.sample_given([chain.columns[j] for j in head], src, stream(8, "g", seen))
        for j in range(len(chain.columns)):
            if j in head:
                continue
            p = stats.ks_2samp(got[:, j], pool[rows][:, j]).pvalue
            assert p > 1e-3, (pair, chain.columns[j], p)
    assert seen >= 2


def _spec_digest(chain: ChainCopula) -> str:
    store = ArrayStore()
    spec = chain.to_spec(store, "joint.")
    h = hashlib.sha256(json.dumps(spec.params, sort_keys=True, default=str).encode())
    for name in sorted(spec.arrays):
        a = store.get(spec.arrays[name])
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def test_the_conditional_draw_stores_nothing(request):
    """The spec and arrays of a chain are those of the fit, whether or not it was drawn from
    conditionally; a chain restored from its spec draws the same conditional rows; and a
    fingerprint's content hash does not move."""
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    for chain in _chains(request):
        before = _spec_digest(chain)
        order = [chain.columns[int(j)] for j in chain.order]
        zp = chain.sample(500, stream(9, "p"))[:, [chain.columns.index(c) for c in order[:2]]]
        a = chain.sample_given(order[:2], zp, stream(9, "g"))
        chain.prefix_of(order[:2])
        assert _spec_digest(chain) == before
        store = ArrayStore()
        back = joint_from_spec(chain.to_spec(store, "joint."), store)
        np.testing.assert_array_equal(back.sample_given(order[:2], zp, stream(9, "g")), a)
    fp = Profiler(seed=0, joint="chain_copula").fit(_mixed_frame(2000))
    h = fp.content_hash()
    gen = Generator(fp)
    joint = gen.joint
    order = [joint.columns[int(j)] for j in joint.order]
    joint.sample_given(order[:1], np.zeros((10, 1)), stream(0, "g"))
    assert fp.content_hash() == h


# -- conditioning columns at fit (ADR-0030 plan step 2) -----------------------------------------

def _prefix_names(chain: ChainCopula, k: int) -> list[str]:
    return [chain.columns[int(j)] for j in chain.order[:k]]


@pytest.mark.parametrize("conditional", [False, True])
def test_conditioning_columns_are_stumps_and_change_nothing_after_them(conditional):
    """A fit with ``conditioning`` is a fit with ``first`` whose given columns are stored as
    stumps: the same order, the same draws of every later column given the prefix, and one
    leaf with the marginal for each given column."""
    df = _mixed_frame()
    enc = _encoder(df, conditional=conditional)
    z = enc.encode(df, stream(0, "encode"))
    names = list(enc.latent_columns)
    given = ["__missing__score", "score", "seg", "x"]
    kw = {"policy": POLICY, "atoms": enc.latent_atoms, "values": enc.latent_values}
    a = ChainCopula.fit(z, names, rng=stream(0, "joint"), first=given, **kw)
    b = ChainCopula.fit(z, names, rng=stream(0, "joint"), conditioning=given, **kw)
    assert [int(j) for j in a.order] == [int(j) for j in b.order]
    k = b.prefix_of(given)
    assert sorted(_prefix_names(b, k)) == sorted(given)
    assert sorted(b.info["conditioning"]) == sorted(given) and "first" not in b.info
    zp = z[:2000][:, [names.index(c) for c in _prefix_names(b, k)]]
    np.testing.assert_array_equal(
        a.sample_given(_prefix_names(a, k), zp, stream(1, "g")),
        b.sample_given(_prefix_names(b, k), zp, stream(1, "g")))
    for c in given:
        j = b.columns.index(c)
        t0, t1 = int(b.col_trees[j]), int(b.col_trees[j + 1])
        nodes = b.nodes[int(b.tree_offsets[t0]):int(b.tree_offsets[t1])]
        assert nodes.shape[0] == 1 and nodes[0, 0] == -1                 # one leaf
        assert not np.any(b.beta[j]) and int(b.ridge_offsets[j + 1] - b.ridge_offsets[j]) == 0
    assert b.n_leaves < a.n_leaves
    # a stump draws the marginal: an unconditional sample still has N(0, 1) scores there
    s = b.sample(20_000, stream(2, "s"))
    assert stats.kstest(s[:, b.columns.index("x")], "norm").pvalue > 1e-3
    # the spec round trip keeps the prefix
    store = ArrayStore()
    back = joint_from_spec(b.to_spec(store, "joint."), store)
    assert back.info["conditioning"] == b.info["conditioning"]
    np.testing.assert_array_equal(back.sample_given(given, z[:50][:, [names.index(c) for c in
                                                                     given]], stream(3, "g")),
                                  b.sample_given(given, z[:50][:, [names.index(c) for c in
                                                                  given]], stream(3, "g")))


def test_conditioning_needs_its_indicators_and_parents():
    df = _mixed_frame()
    enc = _encoder(df, conditional=True)
    z = enc.encode(df, stream(0, "encode"))
    names = list(enc.latent_columns)
    kw = {"policy": POLICY, "atoms": enc.latent_atoms, "values": enc.latent_values,
          "rng": stream(0, "joint")}
    with pytest.raises(ValueError, match="not given"):
        ChainCopula.fit(z, names, conditioning=["score"], **kw)          # its indicator
    with pytest.raises(ValueError, match="not given"):
        ChainCopula.fit(z, names, conditioning=["tier"], **kw)           # its parent, seg
    with pytest.raises(ValueError, match="latent columns"):
        ChainCopula.fit(z, names, conditioning=["nope"], **kw)
    with pytest.raises(ValueError, match="order="):
        ChainCopula.fit(z, names, conditioning=["x"], order=names, **kw)


def test_a_separate_forest_links_no_given_column_to_a_drawn_one():
    """``MixedEncoder.fit(separate=...)``: the conditional categorical forest is learned within
    the named columns and within the others, never across (``tier`` is a child of ``seg``
    otherwise)."""
    from ectype.io.values import column_to_values
    from ectype.profiling.structural import profile_structure
    from ectype.profiling.univariate import fit_categorical, fit_marginal
    from ectype.types import LogicalType

    df = _mixed_frame()
    assert _encoder(df, conditional=True).conditional_parents == {"tier": "seg"}
    cols = profile_structure(df, policy=POLICY)
    marginals = {}
    for c in cols:
        if c.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            marginals[c.name] = fit_categorical(df[c.name], c, POLICY)
        else:
            v = column_to_values(df[c.name], c)
            marginals[c.name], _ = fit_marginal(v[~np.isnan(v)], c, POLICY,
                                                stream(0, "marginal", c.name))
    for apart in (["seg"], ["tier"], ["seg", "tier"]):
        enc = MixedEncoder.fit(df, cols, marginals, POLICY, stream(0, "encoder"),
                               separate=apart)
        for child, parent in enc.conditional_parents.items():
            assert (child in apart) == (parent in apart)
        if len(apart) == 2:
            assert enc.conditional_parents == {"tier": "seg"}
