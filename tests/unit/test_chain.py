"""Unit tests for the chain copula (``models.chain``, kind ``"chain_copula"``)."""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import pytest
from scipy import special, stats

from ectype.fingerprint.core import ArrayStore
from ectype.fingerprint.disclosure import POLICIES, resolve_policy
from ectype.models.base import JOINTS, joint_from_spec
from ectype.models.chain import (
    KIND_CONTINUOUS,
    KIND_NOMINAL,
    KIND_ORDINAL,
    LOC_QUANTUM,
    MAX_BLOCKS,
    STORE_BITS,
    ChainCopula,
    _copy_intervals,
    _Ridges,
)
from ectype.models.encoding import VALUE_LEVELS, LatentAtoms
from ectype.models.forest import _coarsen
from ectype.rng import stream

POLICY = POLICIES["standard"]


def _normal_scores(x: np.ndarray) -> np.ndarray:
    return special.ndtri((stats.rankdata(x, axis=0) - 0.5) / len(x))


def _mixture_z(n: int = 2000, seed: int = 0) -> np.ndarray:
    rng = stream(seed, "unit-chain-mixture")
    lab = rng.random(n) < 0.5
    e = rng.standard_normal((n, 3))
    c1 = np.linalg.cholesky(np.array([[1, .7, .2], [.7, 1, .1], [.2, .1, 1]]))
    c2 = np.linalg.cholesky(np.array([[1, -.7, 0], [-.7, 1, .3], [0, .3, 1]]))
    return _normal_scores(np.where(lab[:, None], e @ c1.T - 1.5, e @ c2.T + 1.5))


def _jitter(lo: np.ndarray, hi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A latent score inside ``[lo, hi]`` (what the encoder's randomized PIT does)."""
    return special.ndtri(lo + (hi - lo) * rng.uniform(1e-6, 1.0 - 1e-6, np.shape(lo)))


def _edges(codes: np.ndarray, k: int) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.bincount(codes, minlength=k) / codes.size)])


class _Table:
    """A mixed table encoded by hand: latent scores, the encoder-style atoms and the values."""

    columns = ["x", "flag", "level", "amount", "y", "__missing__y"]

    def __init__(self, n: int = 4000, seed: int = 0) -> None:
        rng = stream(seed, "unit-chain-table")
        x = rng.standard_normal(n)
        flag = (rng.random(n) < special.expit(1.5 * x)).astype(np.int64)        # nominal, 2
        level = np.clip(np.rint(1.5 + x + 0.7 * rng.standard_normal(n)), 0, 4).astype(np.int64)
        zero = rng.random(n) < np.where(flag == 1, 0.5, 0.15)                  # zero-inflated
        amount = np.where(zero, 0.0, np.exp(0.8 * x + 0.5 * rng.standard_normal(n)))
        y = 0.8 * x + 0.6 * rng.standard_normal(n)
        missing = rng.random(n) < np.where(flag == 1, 0.3, 0.05)
        self.x, self.flag, self.level, self.zero, self.missing = x, flag, level, zero, missing
        self.atoms: dict[str, LatentAtoms] = {}
        e_flag, e_level = _edges(flag, 2), _edges(level, 5)
        self.atoms["flag"] = LatentAtoms(e_flag[None, :-1], e_flag[None, 1:], True)
        self.atoms["level"] = LatentAtoms(e_level[None, :-1], e_level[None, 1:], False)
        p0 = float(zero.mean())
        self.atoms["amount"] = LatentAtoms(np.array([[0.0]]), np.array([[p0]]), False)
        rate = float(missing.mean())
        self.rate, self.p0 = rate, p0
        self.atoms["__missing__y"] = LatentAtoms(np.array([[0.0, 1.0 - rate]]),
                                                 np.array([[1.0 - rate, 1.0]]), True)
        u_amount = p0 + (1.0 - p0) * (stats.rankdata(amount[~zero]) - 0.5) / int((~zero).sum())
        z_amount = _jitter(np.zeros(n), np.full(n, p0), rng)
        z_amount[~zero] = special.ndtri(u_amount)
        z_y = rng.standard_normal(n)                                   # imputed where missing
        z_y[~missing] = _normal_scores(y[~missing])
        m = missing.astype(np.int64)
        self.z = np.column_stack([
            _normal_scores(x), _jitter(e_flag[flag], e_flag[flag + 1], rng),
            _jitter(e_level[level], e_level[level + 1], rng), z_amount, z_y,
            _jitter(np.where(m == 1, 1.0 - rate, 0.0), np.where(m == 1, 1.0, 1.0 - rate), rng)])
        self.level_edges = e_level

    def decode(self, z: np.ndarray) -> dict[str, np.ndarray]:
        u = special.ndtr(z)
        return {"x": z[:, 0], "flag": (u[:, 1] > 1.0 - self.flag.mean()).astype(np.int64),
                "level": np.clip(np.searchsorted(self.level_edges, u[:, 2]) - 1, 0, 4),
                "zero": u[:, 3] <= self.p0, "y": z[:, 4], "missing": u[:, 5] > 1.0 - self.rate}


@pytest.fixture(scope="module")
def mixture_z() -> np.ndarray:
    return _mixture_z()


@pytest.fixture(scope="module")
def model(mixture_z) -> ChainCopula:
    return ChainCopula.fit(mixture_z, ["a", "b", "c"], policy=POLICY, rng=stream(1, "chain"))


@pytest.fixture(scope="module")
def table() -> _Table:
    return _Table()


@pytest.fixture(scope="module")
def table_model(table) -> ChainCopula:
    return ChainCopula.fit(table.z, table.columns, policy=POLICY, rng=stream(1, "table"),
                           atoms=table.atoms)


def test_registered_the_default_and_the_baseline_of_auto():
    from ectype.models.base import DEFAULT_JOINT
    from ectype.profiler import Profiler
    from ectype.profiling.multivariate import (
        CANDIDATES,
        LIKELIHOOD_CANDIDATES,
        OPT_IN_CANDIDATES,
        auto_candidates,
    )

    assert JOINTS.get("chain_copula") is ChainCopula
    # the default joint model, and what joint="auto" starts from (ADR-0015)
    assert DEFAULT_JOINT == "chain_copula" == Profiler().joint
    assert CANDIDATES["chain_copula"] is ChainCopula and not OPT_IN_CANDIDATES
    assert "chain_copula" in auto_candidates()
    assert "chain_copula" not in LIKELIHOOD_CANDIDATES      # it has no density


def test_spec_round_trip(model, table_model):
    for m in (model, table_model):
        store = ArrayStore()
        spec = m.to_spec(store, "joint.")
        json.dumps(spec.model_dump())                       # params are plain JSON
        arrays = {k: store.get(v) for k, v in spec.arrays.items()}
        assert {a.dtype for a in arrays.values()} == {np.dtype(np.int32), np.dtype(np.float32)}
        assert arrays["nodes"].dtype == np.int32 and arrays["means"].dtype == np.float32
        back = joint_from_spec(spec, store)
        assert type(back) is ChainCopula
        assert back.columns == m.columns and back.info["order"] == m.info["order"]
        assert back.n_parameters == m.n_parameters
        assert back.n_leaves == m.n_leaves and back.n_trees == m.n_trees
        np.testing.assert_array_equal(back.sample(700, stream(3, "s")),
                                      m.sample(700, stream(3, "s")))
        s2 = ArrayStore()                                   # and it serialises identically
        assert back.to_spec(s2, "joint.") == spec
        for k, v in store.as_dict().items():
            np.testing.assert_array_equal(v, s2.as_dict()[k])


def test_determinism(mixture_z, table):
    cols = ["a", "b", "c"]
    m1 = ChainCopula.fit(mixture_z, cols, policy=POLICY, rng=stream(7, "fit"))
    m2 = ChainCopula.fit(mixture_z, cols, policy=POLICY, rng=stream(7, "fit"))
    s1, s2 = ArrayStore(), ArrayStore()
    assert m1.to_spec(s1, "j.") == m2.to_spec(s2, "j.")
    for k, v in s1.as_dict().items():
        np.testing.assert_array_equal(v, s2.as_dict()[k])
    np.testing.assert_array_equal(m1.sample(400, stream(8, "x")), m2.sample(400, stream(8, "x")))
    m3 = ChainCopula.fit(mixture_z, cols, policy=POLICY, rng=stream(8, "fit"))
    assert not np.array_equal(m1.sample(50, stream(8, "x")), m3.sample(50, stream(8, "x")))
    t1 = ChainCopula.fit(table.z, table.columns, policy=POLICY, rng=stream(7, "t"),
                         atoms=table.atoms)
    t2 = ChainCopula.fit(table.z, table.columns, policy=POLICY, rng=stream(7, "t"),
                         atoms=table.atoms)
    np.testing.assert_array_equal(t1.sample(400, stream(8, "x")), t2.sample(400, stream(8, "x")))
    # rows are drawn independently of how many are asked for at once
    assert t1.sample(0, stream(8, "x")).shape == (0, 6)
    assert t1.sample(1, stream(8, "x")).shape == (1, 6)


def test_output_marginals_standard_normal(model, table_model):
    # (the grid comes from 2^17 seeded draws, so the marginals are N(0, 1) up to about 0.004
    # in the CDF; a Kolmogorov-Smirnov test on 10,000 rows leaves room for that)
    s = model.sample(20000, stream(4, "marg"))
    assert s.shape == (20000, 3) and np.all(np.isfinite(s))
    for j in range(3):
        assert stats.kstest(s[:10000, j], "norm").pvalue > 0.01
        assert abs(s[:, j].mean()) < 0.03 and abs(s[:, j].std() - 1.0) < 0.03
    # with atoms: tilted atom frequencies and the re-standardised continuous parts
    t = table_model.sample(20000, stream(4, "marg"))
    assert np.all(np.isfinite(t)) and np.abs(t).max() < 6.5
    for j in range(t.shape[1]):
        assert stats.kstest(t[:10000, j], "norm").pvalue > 0.01, table_model.columns[j]
        assert abs(t[:, j].mean()) < 0.03 and abs(t[:, j].std() - 1.0) < 0.03


def test_far_tails_carry_the_normal_mass():
    """Conditional spreads that grow with ``|a|`` give leaves of a few rows with wide blocks,
    whose draws reach far beyond the scores they were fitted on. Beyond the grid a draw gets
    N(0, 1)'s own tail, so a marginal's extremes are no more frequent than in N(0, 1)
    (extrapolating the grid put 6 to 20 times its mass beyond 4.5 here)."""
    rng = stream(0, "unit-chain-tails")
    n = 12000
    a, c = rng.standard_normal(n), rng.standard_normal(n)
    b = (0.3 + a ** 2) * rng.standard_t(3, n) + 2.0 * c * (a > 1.0)
    e = b * np.exp(0.5 * c) + rng.standard_normal(n)
    z = _normal_scores(np.column_stack([a, c, b, e]))
    m = ChainCopula.fit(z, ["a", "c", "b", "e"], policy=POLICY, rng=stream(1, "tails"))
    s = m.sample(1_000_000, stream(2, "s"))
    for j in range(4):
        far = np.abs(s[:, j])
        assert far.max() < 5.9                                  # nothing at the clip
        assert int((far > 4.5).sum()) <= 30                     # N(0, 1): 6.8
        assert int((far > 5.0).sum()) <= 6                      # N(0, 1): 0.6
        assert 0.5e-4 < float((far > 3.5).mean()) / 2.0 < 5e-4  # N(0, 1): 2.3e-4
    assert abs(stats.spearmanr(np.abs(s[:50000, 0]), np.abs(s[:50000, 2])).statistic
               - stats.spearmanr(np.abs(z[:, 0]), np.abs(z[:, 2])).statistic) < 0.05


def _audit(m: ChainCopula, z: np.ndarray, leaf_min: int, cell_min: int) -> int:
    """Check every stored leaf, cell, block and slope against the rows it was fitted on;
    returns the number of leaves checked."""
    checked = 0
    for j, (leaves, cell) in enumerate(m.leaf_rows(z)):
        rt = m._runtime[j]
        ds, k = rt.ds, rt.n_cells
        blocks = np.diff(ds.mean_offsets)
        assert blocks.max(initial=0) <= MAX_BLOCKS
        dense = rt.col.n_atoms if rt.col.kind == KIND_CONTINUOUS else -1   # "continuous" cell
        for t, tree in enumerate(rt.trees):
            seen = leaves[t] >= 0
            rows, code = leaves[t][seen], cell[seen]
            assert code.min() >= 0 and code.max() < k
            leaf_ids = tree[2][tree[0] < 0]
            count = np.bincount(rows, minlength=ds.n)
            assert count[leaf_ids].min() >= leaf_min                 # every leaf
            assert count.sum() == seen.sum()
            per = np.bincount(rows * k + code, minlength=ds.n * k).reshape(ds.n, k)
            in_cell = np.zeros(rows.size, dtype=bool)
            for r in leaf_ids:
                stored = ds.cell_atom[ds.cell_offsets[r]:ds.cell_offsets[r + 1]]
                assert np.all(per[r, stored] >= cell_min)            # every stored cell
                small = np.setdiff1d(np.arange(k), stored)
                assert np.all(per[r, small] < cell_min)              # and no other
                in_cell |= (rows == r) & np.isin(code, stored)
            if rt.col.kind == KIND_NOMINAL:
                assert np.all(blocks == 0)
                checked += leaf_ids.size
                continue
            scored = ~in_cell if rt.col.kind == KIND_ORDINAL else (code == dense)
            outside = np.bincount(rows[scored], minlength=ds.n)
            # a block summarises at least cell_min rows (one block borrowed from the whole
            # leaf, or from an ancestor, when fewer rows than that are to be described)
            assert np.all(blocks[leaf_ids] <= np.maximum(outside[leaf_ids] // cell_min, 1))
            lined = ds.line_col[leaf_ids] >= 0
            assert np.all(outside[leaf_ids][lined] >= cell_min)      # a slope needs them too
            checked += leaf_ids.size
    return checked


@pytest.mark.parametrize("profile", ["standard", "strict", "research"])
def test_every_leaf_and_cell_describes_enough_rows(table, profile):
    policy = POLICIES[profile]
    floor = max(policy.min_category_support, policy.rare_cell_min, 5)
    m = ChainCopula.fit(table.z, table.columns, policy=policy, rng=stream(2, profile),
                        atoms=table.atoms)
    assert m.info["leaf_min"] == floor and m.info["cell_min"] == floor
    assert _audit(m, table.z, floor, floor) >= len(table.columns)
    kinds = dict(zip(table.columns, m.col_kind))
    assert kinds["flag"] == KIND_NOMINAL and kinds["level"] == KIND_ORDINAL
    assert kinds["amount"] == KIND_CONTINUOUS and kinds["__missing__y"] == KIND_NOMINAL
    # a larger leaf minimum may be asked for, never a smaller one
    big = ChainCopula.fit(table.z, table.columns, policy=policy, rng=stream(2, profile),
                          atoms=table.atoms, min_samples_leaf=3 * floor)
    assert big.info["leaf_min"] == 3 * floor and big.n_leaves <= m.n_leaves
    _audit(big, table.z, 3 * floor, floor)
    low = ChainCopula.fit(table.z, table.columns, policy=policy, rng=stream(2, profile),
                          atoms=table.atoms, min_samples_leaf=1)
    assert low.info["leaf_min"] == floor


def test_bagged_trees_keep_the_minimums(table):
    m = ChainCopula.fit(table.z, table.columns, policy=POLICY, rng=stream(3, "bag"),
                        atoms=table.atoms, n_trees=3)
    assert m.n_trees == 3 * len(table.columns)
    _audit(m, table.z, 10, 10)
    s = m.sample(4000, stream(1, "s"))
    assert np.all(np.isfinite(s))


def test_stored_values_are_coarsened(table, table_model):
    ds = table_model.dists
    np.testing.assert_array_equal(np.round(ds.means / LOC_QUANTUM) * LOC_QUANTUM, ds.means)
    for arr in (ds.sds, ds.cell_prob, ds.rest[ds.rest > 0], table_model.tilt,
                ds.line_slope[ds.line_slope != 0]):
        mant, _ = np.frexp(arr)
        np.testing.assert_array_equal(np.round(mant * 2 ** STORE_BITS), mant * 2 ** STORE_BITS)
    # a rest is never stored below the cell minimum of its leaf: it is dropped or rounded up,
    # so a share times any leaf size it could belong to is never a small exact count
    assert np.all((ds.rest == 0) | (ds.rest >= 10.0 / len(table.z) - 1e-9))
    coarse = resolve_policy({"profile": "standard", "significant_digits": 2})
    m = ChainCopula.fit(table.z, table.columns, policy=coarse, rng=stream(0, "coarse"),
                        atoms=table.atoms)
    for arr in (m.dists.sds, m.dists.cell_prob, m.beta):
        np.testing.assert_allclose(arr, _coarsen(arr, coarse), rtol=2.0 ** -STORE_BITS, atol=0)
    assert np.all(np.diff(m.grid, axis=1) > 0)


def test_atoms_missingness_and_dependence_are_reproduced(table, table_model):
    real = table.decode(table.z)
    syn = table.decode(table_model.sample(40000, stream(5, "s")))
    # atom frequencies equal the encoder's (the tilt), not just approximately the leaves'
    assert abs(syn["flag"].mean() - real["flag"].mean()) < 0.01
    assert abs(syn["zero"].mean() - real["zero"].mean()) < 0.01
    assert abs(syn["missing"].mean() - real["missing"].mean()) < 0.01
    np.testing.assert_allclose(np.bincount(syn["level"], minlength=5) / 40000,
                               np.bincount(real["level"], minlength=5) / 4000, atol=0.012)
    for f in (0, 1):                                    # dependence between the kinds
        r, s = real["flag"] == f, syn["flag"] == f
        assert abs(syn["zero"][s].mean() - real["zero"][r].mean()) < 0.05      # 0.15 / 0.5
        assert abs(syn["missing"][s].mean() - real["missing"][r].mean()) < 0.05  # 0.05 / 0.3
        assert abs(syn["x"][s].mean() - real["x"][r].mean()) < 0.1
        assert abs(syn["level"][s].mean() - real["level"][r].mean()) < 0.12
    assert syn["zero"][syn["flag"] == 1].mean() - syn["zero"][syn["flag"] == 0].mean() > 0.25
    ok_r, ok_s = ~real["missing"], ~syn["missing"]
    assert abs(np.corrcoef(syn["x"][ok_s], syn["y"][ok_s])[0, 1]
               - np.corrcoef(real["x"][ok_r], real["y"][ok_r])[0, 1]) < 0.04
    # a missing value's score is an independent N(0, 1) draw, as the encoder imputes it
    assert abs(np.corrcoef(syn["x"][~ok_s], syn["y"][~ok_s])[0, 1]) < 0.08
    assert abs(stats.spearmanr(syn["x"], syn["level"]).statistic
               - stats.spearmanr(real["x"], real["level"]).statistic) < 0.04
    # the order: an indicator comes before the column it masks
    order = table_model.info["order"]
    assert order.index("__missing__y") < order.index("y")


def test_conditional_child_is_drawn_in_its_parents_intervals():
    """A conditionally encoded child (``LatentAtoms.parent``): its score is drawn inside the
    interval row of the parent's sampled atom, so the encoder decodes the value the leaf chose
    and P(child | parent) survives, as does what else the child depends on."""
    rng = stream(0, "unit-chain-cpt")
    n = 6000
    g = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    w = rng.standard_normal(n)
    p_h = np.array([0.1, 0.5, 0.9])[g]
    h = (rng.random(n) < np.clip(p_h + 0.25 * np.tanh(w), 0.02, 0.98)).astype(np.int64)
    e_g = _edges(g, 3)
    cond = np.array([np.mean(h[g == k] == 0) for k in range(3)])       # P(h = 0 | g)
    lower = np.column_stack([np.zeros(4), np.append(cond, np.mean(h == 0))])
    upper = np.column_stack([np.append(cond, np.mean(h == 0)), np.ones(4)])
    atoms = {"g": LatentAtoms(e_g[None, :-1], e_g[None, 1:], True),
             "h": LatentAtoms(lower, upper, True, "g")}
    z = np.column_stack([_normal_scores(w), _jitter(e_g[g], e_g[g + 1], rng),
                         _jitter(lower[g, h], upper[g, h], rng)])
    cols = ["w", "g", "h"]
    m = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "cpt"), atoms=atoms)
    assert m.col_parent.tolist() == [-1, -1, 1]
    assert m.info["order"].index("g") < m.info["order"].index("h")
    s = m.sample(30000, stream(2, "s"))
    u = special.ndtr(s)
    sg = np.clip(np.searchsorted(e_g, u[:, 1]) - 1, 0, 2)
    sh = (u[:, 2] > cond[sg]).astype(np.int64)             # the encoder's conditional decode
    for k in range(3):
        assert abs(sh[sg == k].mean() - h[g == k].mean()) < 0.03
        hi, lo = s[:, 0] > 0.5, s[:, 0] < -0.5             # the residual dependence on w
        r_hi, r_lo = z[:, 0] > 0.5, z[:, 0] < -0.5
        got = sh[(sg == k) & hi].mean() - sh[(sg == k) & lo].mean()
        want = h[(g == k) & r_hi].mean() - h[(g == k) & r_lo].mean()
        assert abs(got - want) < 0.08
    # the child's score is uniform inside the conditional interval: N(0, 1) overall
    assert stats.kstest(s[:10000, 2], "norm").pvalue > 0.01
    store = ArrayStore()
    back = joint_from_spec(m.to_spec(store, "c."), store)
    np.testing.assert_array_equal(back.sample(300, stream(1, "s")), m.sample(300, stream(1, "s")))


def _copy_table(n: int = 6000, seed: int = 0):
    """``b`` copies ``a`` in 60% of the rows with the flag and 5% of the others."""
    rng = stream(seed, "unit-chain-copy")
    a = rng.lognormal(0.0, 1.0, n)
    flag = rng.integers(0, 2, n)
    copy = rng.random(n) < np.where(flag == 1, 0.6, 0.05)
    b = np.where(copy, a, rng.lognormal(0.5, 1.2, n))
    levels = (np.arange(VALUE_LEVELS) + 0.5) / VALUE_LEVELS
    values = {"a": np.quantile(a, levels), "b": np.quantile(b, levels)}
    z = np.column_stack([_normal_scores(a), _jitter(flag * 0.5, flag * 0.5 + 0.5, rng),
                         _normal_scores(b)])
    atoms = {"flag": LatentAtoms(np.array([[0.0, 0.5]]), np.array([[0.5, 1.0]]), True)}
    return z, atoms, values, copy, flag


def test_rows_that_copy_an_earlier_column_stay_copies():
    z, atoms, values, copy, flag = _copy_table()
    cols = ["a", "flag", "b"]
    levels = (np.arange(VALUE_LEVELS) + 0.5) / VALUE_LEVELS
    m = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "copy"), atoms=atoms,
                        values=values)
    # one ridge: whichever of the two comes later in the order copies the other
    owner = int(np.flatnonzero(np.diff(m.ridge_offsets))[0])
    assert m.ridge_col.size == 1 and {owner, int(m.ridge_col[0])} == {0, 2}
    assert m._rank[int(m.ridge_col[0])] < m._rank[owner]
    _audit(m, z, 10, 10)                                   # a ridge is a cell like any other

    def copies(v: np.ndarray) -> tuple[float, float]:
        u = special.ndtr(v)
        xa, xb = np.interp(u[:, 0], levels, values["a"]), np.interp(u[:, 2], levels, values["b"])
        same = np.abs(xb - xa) <= 0.02 * np.abs(xa)
        on = u[:, 1] > 0.5
        return float(same[on].mean()), float(same[~on].mean())

    s = m.sample(30000, stream(2, "s"))
    got = copies(s)
    assert abs(got[0] - copy[flag == 1].mean()) < 0.04     # 0.6
    assert abs(got[1] - copy[flag == 0].mean()) < 0.03     # 0.05
    for j in range(3):                                     # the copies keep b's marginal
        assert stats.kstest(s[:10000, j], "norm").pvalue > 0.01
        assert abs(s[:, j].mean()) < 0.03 and abs(s[:, j].std() - 1.0) < 0.03
    store = ArrayStore()
    spec = m.to_spec(store, "r.")
    back = joint_from_spec(spec, store)
    np.testing.assert_array_equal(back.sample(500, stream(3, "s")), m.sample(500, stream(3, "s")))
    # without the quantile functions there is no ridge (and nothing breaks)
    plain = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "copy"), atoms=atoms)
    assert plain.ridge_col.size == 0 and plain.ridge_offsets.tolist() == [0, 0, 0, 0]
    # tables that are not quantile functions are ignored
    odd = ChainCopula.fit(z, cols, policy=POLICY, rng=stream(1, "copy"), atoms=atoms,
                          values={"a": values["a"][::-1], "b": values["b"][:8]})
    assert odd.ridge_col.size == 0

    def broken(name: str, fn) -> None:
        arrays = store.as_dict()
        bad = dict(arrays)
        bad[spec.arrays[name]] = fn(arrays[spec.arrays[name]].copy())
        with pytest.raises(ValueError):
            ChainCopula.from_spec(spec, ArrayStore(bad))

    broken("ridge_col", lambda a: np.full_like(a, owner))  # a column cannot copy itself
    broken("ridge_col", lambda a: np.full_like(a, 9))
    broken("ridge_offsets", lambda a: np.array([0, 0, 1, 1], dtype=a.dtype))   # not continuous
    broken("ridge_lower", lambda a: a + 20.0)
    broken("ridge_upper", lambda a: np.full_like(a, np.nan))


def test_a_copy_needs_a_value_the_column_can_take():
    """``b`` copies ``a`` only where ``a`` is small, and ``a`` reaches far beyond every value
    of ``b``. A sampled row that draws "copy" with such an ``a`` has nothing to copy and
    takes the leaf's density; it must not be sent to the end of ``b``'s marginal."""
    rng = stream(3, "unit-chain-copy-range")
    n = 6000
    a = rng.lognormal(0.0, 1.0, n)
    copy = (rng.random(n) < 0.5) & (a < 2.0)
    b = np.where(copy, a, np.minimum(rng.lognormal(0.0, 0.4, n), 3.0))
    levels = (np.arange(VALUE_LEVELS) + 0.5) / VALUE_LEVELS
    values = {"a": np.quantile(a, levels), "b": np.quantile(b, levels)}
    assert np.mean(a > b.max()) > 0.05
    z = np.column_stack([_normal_scores(a), _normal_scores(b)])
    m = ChainCopula.fit(z, ["a", "b"], policy=POLICY, rng=stream(1, "range"), values=values)
    assert m.ridge_col.tolist() == [0] and m.info["order"] == ["a", "b"]
    s = m.sample(200_000, stream(2, "s"))
    u = special.ndtr(s)
    xa, xb = np.interp(u[:, 0], levels, values["a"]), np.interp(u[:, 1], levels, values["b"])
    same = np.abs(xb - xa) <= 0.02 * xa
    assert abs(same[xa < 1.5].mean() - copy[a < 1.5].mean()) < 0.05      # the copies are there
    assert same[xa > 4.0].mean() < 0.01                                  # and only possible ones
    assert float((s[:, 1] > 4.0).mean()) < 3e-4                          # N(0, 1): 3.2e-5
    assert np.abs(s[:, 1]).max() < 5.9
    assert stats.kstest(s[:10000, 1], "norm").pvalue > 0.01
    # the mechanism: a partner value outside the column's table has no interval, in the
    # sampler and when the fit labels the rows that copy
    vp, vt = np.linspace(0.0, 10.0, 64), np.linspace(2.0, 6.0, 64)
    lo, hi = _copy_intervals(vp, vt)
    ridge = _Ridges(np.array([0]), lo[None, :], hi[None, :])
    gone = ridge.outside(lo, hi)
    assert gone[vp < 2.0].all() and gone[vp > 6.0].all()
    assert not gone[(vp > 2.1) & (vp < 5.9)].any()
    at_levels = special.ndtri((np.arange(64) + 0.5) / 64)[:, None]       # the partner's scores
    labelled = ridge.which(np.where(vp < 4.0, 1e-6, 1.0 - 1e-6), at_levels,
                           np.zeros((64, 1), dtype=bool))
    assert np.all(labelled[gone] == -1)
    inside = ridge.which(0.5 * (lo + hi), at_levels, np.zeros((64, 1), dtype=bool))
    assert np.all(inside[~gone] == 0) and np.all(inside[gone] == -1)


def test_a_tied_partner_on_the_edge_of_its_interval_is_no_copy():
    """The encoder does not jitter a tied value of a float column: every row with a page value
    of zero has the latent score of the upper edge of zero's interval. Looked up there, the
    partner's quantile table is half-way to its next value, and a third of the positive
    rates below looked like "copies" of it; sampled, they landed on the rate's own zero and
    took its share from 0.40 to 0.54. Partners are looked up inside the interval, and a copy
    never lands on one of the column's atoms."""
    rng = stream(0, "unit-chain-edge")
    n = 8 * VALUE_LEVELS
    zeros_p, zeros_t = 717 * 8, int(0.4 * n)               # the edge falls between two levels
    page = np.concatenate([np.zeros(zeros_p), rng.lognormal(3.0, 1.0, n - zeros_p)])
    rate = np.concatenate([np.zeros(zeros_t), rng.beta(2.0, 5.0, n - zeros_t) * 0.2])
    page, rate = rng.permutation(page), rng.permutation(rate)
    assert page[page > 0].min() > rate.max()               # no value in common but zero

    def plain_pit(x: np.ndarray) -> np.ndarray:
        u = (stats.rankdata(x) - 0.5) / n
        u[x == 0] = np.mean(x == 0)                        # the upper edge of zero's interval
        return special.ndtri(u)

    levels = (np.arange(VALUE_LEVELS) + 0.5) / VALUE_LEVELS
    values = {"page": np.quantile(page, levels), "rate": np.quantile(rate, levels)}
    atoms = {"page": LatentAtoms(np.array([[0.0]]), np.array([[zeros_p / n]]), False),
             "rate": LatentAtoms(np.array([[0.0]]), np.array([[zeros_t / n]]), False)}
    z = np.column_stack([plain_pit(page), plain_pit(rate)])
    m = ChainCopula.fit(z, ["page", "rate"], policy=POLICY, rng=stream(1, "edge"),
                        atoms=atoms, values=values)
    assert m.col_kind.tolist() == [KIND_CONTINUOUS, KIND_CONTINUOUS]
    assert m.ridge_col.size == 0
    s = m.sample(100_000, stream(2, "s"))
    u = special.ndtr(s)
    assert abs(np.mean(u[:, 0] < zeros_p / n) - zeros_p / n) < 0.01
    assert abs(np.mean(u[:, 1] < zeros_t / n) - zeros_t / n) < 0.01


def test_order_can_be_given_and_keeps_prerequisites(table):
    names = ["y", "amount", "level", "flag", "x", "__missing__y"]
    m = ChainCopula.fit(table.z, table.columns, policy=POLICY, rng=stream(0, "order"),
                        atoms=table.atoms, order=names)
    assert m.info["order"] == ["__missing__y", "y", "amount", "level", "flag", "x"]
    assert sorted(m.order.tolist()) == list(range(6))
    with pytest.raises(ValueError):
        ChainCopula.fit(table.z, table.columns, policy=POLICY, atoms=table.atoms,
                        order=names[:-1])
    auto = ChainCopula.fit(table.z, table.columns, policy=POLICY, rng=stream(0, "order"),
                           atoms=table.atoms).info["order"]
    assert auto[0] == "__missing__y"                       # indicators first ...
    assert auto.index("flag") < auto.index("x")            # ... then atomic before continuous
    assert auto.index("level") < auto.index("amount")


def test_end_to_end_through_the_encoder():
    """The real encoder's ``latent_atoms`` drive the model: zero-inflated and tied columns come
    back as exact values with their frequencies and their dependence."""
    from ectype.io.values import column_to_values
    from ectype.models.encoding import MixedEncoder
    from ectype.profiling.structural import profile_structure
    from ectype.profiling.univariate import fit_categorical, fit_marginal
    from ectype.types import LogicalType

    rng = np.random.default_rng(0)
    n = 5000
    x = rng.standard_normal(n)
    seg = np.where(x + 0.5 * rng.standard_normal(n) > 0.3, "gold", "basic")
    tier = np.where(seg == "gold", rng.choice(["a", "b"], n, p=[0.8, 0.2]),
                    rng.choice(["a", "b"], n, p=[0.2, 0.8]))
    visits = rng.poisson(np.exp(0.4 * x + 0.6 * (seg == "gold")))
    spend = np.where(rng.random(n) < np.where(seg == "gold", 0.1, 0.5), 0.0,
                     np.round(np.exp(1.0 + 0.7 * x + 0.3 * rng.standard_normal(n)), 2))
    score = np.where(rng.random(n) < np.where(visits == 0, 0.5, 0.05), np.nan,
                     x + 0.3 * rng.standard_normal(n))
    df = pl.DataFrame({"x": x, "seg": seg, "tier": tier, "visits": visits, "spend": spend,
                       "score": score}).with_columns(pl.col("score").fill_nan(None))
    cols = profile_structure(df, policy=POLICY)
    marginals = {}
    for c in cols:
        if c.logical_type in (LogicalType.CATEGORICAL, LogicalType.BOOLEAN):
            marginals[c.name] = fit_categorical(df[c.name], c, POLICY)
        else:
            v = column_to_values(df[c.name], c)
            marginals[c.name], _ = fit_marginal(v[~np.isnan(v)], c, POLICY,
                                                stream(0, "marginal", c.name))
    enc = MixedEncoder.fit(df, cols, marginals, POLICY, stream(0, "encoder"))
    atoms = enc.latent_atoms
    assert {"seg", "tier", "visits", "spend", "__missing__score"} <= set(atoms)
    assert "x" not in atoms and atoms["seg"].nominal and not atoms["visits"].nominal
    parents = enc.conditional_parents
    for child, par in parents.items():                     # conditional rows: parent's + marginal
        assert atoms[child].parent == par
        assert atoms[child].lower.shape[0] == atoms[par].lower.shape[1] + 1
    for a in atoms.values():
        assert np.all(a.upper >= a.lower) and a.lower.min() >= 0 and a.upper.max() <= 1
    values = enc.latent_values                             # numeric quantile functions
    assert set(values) == {"x", "visits", "spend", "score"}
    for v in values.values():
        assert v.shape == (VALUE_LEVELS,) and np.all(np.isfinite(v)) and np.all(np.diff(v) >= 0)
    z = enc.encode(df, stream(0, "encode"))
    m = ChainCopula.fit(z, list(enc.latent_columns), policy=POLICY, rng=stream(0, "joint"),
                        atoms=atoms, values=values)
    kinds = dict(zip(m.columns, m.col_kind))
    assert kinds["seg"] == KIND_NOMINAL and kinds["__missing__score"] == KIND_NOMINAL
    assert kinds["x"] == KIND_CONTINUOUS and kinds["spend"] == KIND_CONTINUOUS
    syn = enc.decode(m.sample(20000, stream(1, "s")))
    assert syn.columns == df.columns
    # a tied value comes back as itself, with its frequency: the zero spike of ``spend``
    assert abs((syn["spend"] == 0).mean() - (df["spend"] == 0).mean()) < 0.015
    assert abs(syn["score"].null_count() / 20000 - df["score"].null_count() / n) < 0.01
    for name in ("seg", "tier"):
        share = syn[name].value_counts(normalize=True).sort(name)["proportion"].to_numpy()
        want = df[name].value_counts(normalize=True).sort(name)["proportion"].to_numpy()
        np.testing.assert_allclose(share, want, atol=0.015)

    def rate(frame: pl.DataFrame, mask: pl.Expr, what: pl.Expr) -> float:
        return float(frame.filter(mask).select(what.mean()).item())

    for frame_seg in ("gold", "basic"):                    # zero-inflation by segment
        mask = pl.col("seg") == frame_seg
        assert abs(rate(syn, mask, pl.col("spend") == 0)
                   - rate(df, mask, pl.col("spend") == 0)) < 0.04
        assert abs(rate(syn, mask, pl.col("tier") == "a")
                   - rate(df, mask, pl.col("tier") == "a")) < 0.04
        assert abs(rate(syn, mask, pl.col("visits")) - rate(df, mask, pl.col("visits"))) < 0.15
    for zero in (True, False):                             # missingness driven by a count
        mask = (pl.col("visits") == 0) if zero else (pl.col("visits") > 0)
        assert abs(rate(syn, mask, pl.col("score").is_null())
                   - rate(df, mask, pl.col("score").is_null())) < 0.05
    both = syn.drop_nulls("score")
    assert abs(np.corrcoef(both["x"], both["score"])[0, 1]
               - np.corrcoef(df.drop_nulls("score")["x"], df.drop_nulls("score")["score"])[0, 1]
               ) < 0.03
    # the encoder restored from its specs gives the same atoms
    store = ArrayStore()
    again = MixedEncoder.from_specs(enc.to_specs(store), marginals, cols, store).latent_atoms
    assert set(again) == set(atoms)
    for k, a in atoms.items():
        np.testing.assert_array_equal(a.lower, again[k].lower)
        np.testing.assert_array_equal(a.upper, again[k].upper)
        assert a.nominal == again[k].nominal and a.parent == again[k].parent


def test_profiler_and_generator_accept_the_chain():
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    rng = np.random.default_rng(0)
    n = 4000
    x = rng.standard_normal(n)
    y = x + 0.5 * rng.standard_normal(n)
    miss = rng.random(n) < np.where(x > 0.5, 0.6, 0.05)
    df = pl.DataFrame({"x": x, "y": y, "g": rng.choice(["p", "q"], n)}).with_columns(
        pl.when(pl.Series(miss)).then(None).otherwise(pl.col("y")).alias("y"))
    fp = Profiler(seed=0, joint="chain_copula").fit(df)
    joint = fp.manifest.model.joint
    assert joint is not None and joint.kind == "chain_copula"
    assert "__missing__y" in joint.params["columns"]
    assert sorted(joint.params["order"]) == sorted(joint.params["columns"])
    syn = Generator(fp).generate(n, seed=1)
    sx, sm = syn["x"].to_numpy(), syn["y"].is_null().to_numpy()
    assert abs(sm.mean() - miss.mean()) < 0.02                       # the rate itself
    hi, lo = sm[sx > 0.5].mean(), sm[sx <= 0.5].mean()               # MAR: 0.6 vs 0.05
    assert abs(hi - miss[x > 0.5].mean()) < 0.1 and abs(lo - miss[x <= 0.5].mean()) < 0.07
    assert hi - lo > 0.35
    obs = ~sm
    # (0.89 in the source; the profiler passes the encoder's atoms once the integration lines
    # of ADR-0008 are applied, and until then the imputed scores of missing rows dilute it)
    assert np.corrcoef(sx[obs], syn["y"].to_numpy()[obs])[0, 1] > 0.7
    np.testing.assert_array_equal(Generator(fp).generate(300, seed=5)["x"].to_numpy(),
                                  Generator(fp).generate(300, seed=5)["x"].to_numpy())


def test_edge_cases():
    rng = stream(0, "edge")
    one = ChainCopula.fit(rng.standard_normal((600, 1)), ["a"], policy=POLICY, rng=rng)
    s = one.sample(3000, stream(11, "s"))
    assert s.shape == (3000, 1) and stats.kstest(s[:, 0], "norm").pvalue > 0.01
    # below the leaf minimum nothing may be said about the rows: the independence copula
    tiny = ChainCopula.fit(rng.standard_normal((5, 3)), list("abc"), policy=POLICY, rng=rng)
    assert tiny.n_leaves == 3 and tiny.dists.cell_atom.size == 0
    np.testing.assert_array_equal(tiny.dists.means, 0.0)
    np.testing.assert_array_equal(tiny.dists.sds, 1.0)
    np.testing.assert_array_equal(tiny.beta, 0.0)
    t = tiny.sample(4000, stream(2, "s"))
    assert stats.kstest(t[:, 1], "norm").pvalue > 0.01
    assert np.max(np.abs(np.corrcoef(t.T) - np.eye(3))) < 0.06
    empty = ChainCopula.fit(np.zeros((50, 0)), [], policy=POLICY, rng=rng)
    assert empty.sample(7, stream(3, "s")).shape == (7, 0)
    store = ArrayStore()
    assert joint_from_spec(empty.to_spec(store, "e."), store).sample(2, rng).shape == (2, 0)
    # a constant column and a duplicated column do not break the fit
    z = rng.standard_normal((500, 2))
    odd = ChainCopula.fit(np.column_stack([z, z[:, 0], np.zeros(500)]), list("abcd"),
                          policy=POLICY, rng=rng)
    so = odd.sample(4000, stream(4, "s"))
    assert np.all(np.isfinite(so)) and np.corrcoef(so[:, 0], so[:, 2])[0, 1] > 0.98
    with pytest.raises(ValueError):
        ChainCopula.fit(rng.standard_normal((50, 2)), ["a"], policy=POLICY)
    for bad in ({"n_bins": 1}, {"n_trees": 0}, {"subsample": 1.0}, {"max_leaves": 0}):
        with pytest.raises(ValueError):
            ChainCopula.fit(rng.standard_normal((50, 2)), ["a", "b"], policy=POLICY, **bad)
    with pytest.raises(ValueError):                        # atoms that are not intervals
        ChainCopula.fit(rng.standard_normal((50, 2)), ["a", "b"], policy=POLICY,
                        atoms={"a": LatentAtoms(np.array([[0.0, np.nan]]),
                                                np.array([[0.5, 1.0]]), True)})
    # the Gaussian copula's keywords are accepted (and not needed)
    ChainCopula.fit(rng.standard_normal((200, 2)), ["a", "b"], policy=POLICY, rng=rng,
                    attenuation=np.ones(2), hermite=None)


def test_from_spec_rejects_malformed_arrays(table_model):
    store = ArrayStore()
    spec = table_model.to_spec(store, "joint.")

    def broken(name: str, fn) -> None:
        arrays = store.as_dict()
        bad = dict(arrays)
        bad[spec.arrays[name]] = fn(arrays[spec.arrays[name]].copy())
        with pytest.raises(ValueError):
            ChainCopula.from_spec(spec, ArrayStore(bad))

    def child_points_back(a: np.ndarray) -> np.ndarray:
        inner = np.flatnonzero(a[:, 0] >= 0)
        a[inner[-1], 2] = 0
        return a

    def splits_on_itself(a: np.ndarray) -> np.ndarray:
        # the last tree belongs to the last column in the arrays; a split on a column that
        # is not earlier in the order would make sampling circular
        inner = np.flatnonzero(a[:, 0] >= 0)
        a[inner[-1], 0] = int(table_model.order[-1])
        return a

    def set_first(value: float):
        def fn(a: np.ndarray) -> np.ndarray:
            a.flat[0] = value
            return a
        return fn

    def swap_order(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        i, j = np.flatnonzero(a == 4)[0], np.flatnonzero(a == 5)[0]   # y before its indicator
        a[i], a[j] = a[j], a[i]
        return a

    broken("nodes", child_points_back)
    broken("nodes", splits_on_itself)
    broken("nodes", set_first(99))
    broken("order", lambda a: np.zeros_like(a))
    if table_model.info["order"].index("__missing__y") < table_model.info["order"].index("y"):
        broken("order", swap_order)
    broken("col_kind", set_first(7))
    broken("cell_prob", set_first(-1.0))
    broken("cell_atom", set_first(200))
    broken("sds", set_first(0.0))
    broken("means", set_first(np.nan))
    broken("rest", set_first(2.0))
    broken("tilt", set_first(0.0))
    broken("grid", lambda a: a[:, ::-1].copy())
    broken("atom_lower", lambda a: a + 9.0)
    broken("tree_offsets", lambda a: a[:-1])
    broken("mean_offsets", lambda a: a[::-1].copy())
    broken("line_col", lambda a: np.full_like(a, 99))
    lined = np.flatnonzero(store.get(spec.arrays["line_col"]) >= 0)
    if lined.size:                                           # a line along a later column
        last = int(table_model.order[-1])

        def later(a: np.ndarray) -> np.ndarray:
            a[:] = last
            return a
        broken("line_col", later)


def test_selection_accepts_the_chain_candidate():
    from ectype.profiling.multivariate import select_joint_by_targets

    rng = np.random.default_rng(1)
    n = 3000
    lab = rng.random(n) < 0.5
    xy = np.where(lab[:, None], rng.normal(-2.0, 0.5, (n, 2)), rng.normal(2.0, 0.5, (n, 2)))
    xy[:, 1] = np.where(lab, xy[:, 1], -xy[:, 1])
    z = _normal_scores(xy)
    kind, chosen, diags = select_joint_by_targets(
        z, ["x", "y"], lambda s: pl.DataFrame({"x": s[:, 0], "y": s[:, 1]}), [], {},
        seed=0, policy=POLICY, candidates=("gaussian_copula",),
        reference=pl.DataFrame({"x": z[:, 0], "y": z[:, 1]}))
    # the chain is the baseline: it is fitted whatever the candidates, and kept unless
    # another model clearly beats it
    assert diags["baseline"] == "chain_copula"
    assert set(diags["models"]) == {"gaussian_copula", "chain_copula"}
    assert "calibration_passed" in diags["models"]["chain_copula"]
    assert "eligible" in diags["models"]["gaussian_copula"]
    assert kind == "chain_copula" == chosen.kind          # two clusters: no Gaussian copula
    # ... and the old baseline can still be asked for
    kind, chosen, diags = select_joint_by_targets(
        z, ["x", "y"], lambda s: pl.DataFrame({"x": s[:, 0], "y": s[:, 1]}), [], {},
        seed=0, policy=POLICY, candidates=("chain_copula",), baseline="gaussian_copula",
        reference=pl.DataFrame({"x": z[:, 0], "y": z[:, 1]}))
    assert diags["baseline"] == "gaussian_copula"
    assert "eligible" in diags["models"]["chain_copula"]
    assert kind in ("gaussian_copula", "chain_copula") and chosen.kind == kind


def test_runtime_and_size_are_bounded():
    rng = stream(0, "runtime")
    n, d = 6000, 12
    r = 0.5 * np.eye(d) + 0.5
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(r).T
    t0 = time.perf_counter()
    m = ChainCopula.fit(z, [f"c{j}" for j in range(d)], policy=POLICY, rng=rng)
    assert time.perf_counter() - t0 < 30.0
    assert m.n_leaves <= d * n // 10
    store = ArrayStore()
    m.to_spec(store, "j.")
    assert sum(a.nbytes for a in store.as_dict().values()) < 400_000
    t0 = time.perf_counter()
    s = m.sample(20000, stream(1, "s"))
    assert time.perf_counter() - t0 < 5.0
    iu = np.triu_indices(d, 1)
    assert np.max(np.abs(np.corrcoef(s.T)[iu] - np.corrcoef(z.T)[iu])) < 0.05
    assert sum(m.split_counts().values()) == int(np.sum(m.nodes[:, 0] >= 0))


def test_a_conditional_child_draws_only_what_its_parent_allows():
    """A depot belongs to one zone, and a third column (the dock count) predicts the depot
    better than the zone does, so the depot's leaves are not pure in the zone. A row must
    still draw a depot of its own zone: 48% of the rows named a depot of another zone before
    the draw looked at the parent, against 0.2% for the Gaussian copula."""
    from ectype.generation.generator import Generator
    from ectype.profiler import Profiler

    r = np.random.default_rng(0)
    pop = np.random.default_rng(42)
    k, n = 150, 6000
    zone = np.array(["north", "south", "east", "west", "centre"])[pop.integers(0, 5, k)]
    w = 1.0 / np.arange(1, k + 1) ** 0.7
    depot = r.choice(k, n, p=w / w.sum())
    src = pl.DataFrame({"depot": [f"{11 * d:05d}" for d in depot], "depot_zone": zone[depot],
                        "depot_docks": 100 + 3 * depot,
                        "weight": np.round(r.gamma(2.0, 40.0, n), 1)})
    fp = Profiler(seed=1, joint="chain_copula", structure="off",
                  suggest_constraints=False).fit(src)
    joint = fp.manifest.model.joint
    assert joint.kind == "chain_copula"
    out = Generator(fp).generate(n, seed=2)
    real = src.select("depot", "depot_zone").unique()
    kept = out.filter(pl.col("depot") != "__other__")
    assert kept.join(real, on=["depot", "depot_zone"], how="anti").height <= 0.002 * kept.height
    # ... and the depots keep their frequencies (the tilt is fitted to the same draws)
    top = src["depot"].value_counts(sort=True).head(5)
    got = dict(zip(*out["depot"].value_counts().get_columns()))
    for name, count in top.iter_rows():
        assert abs(got.get(name, 0) - count) < 0.15 * count, (name, count, got.get(name))
