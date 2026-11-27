"""What a user who passes nothing gets (ADR-0015): the chain copula as the default joint model,
``joint="auto"`` that starts from it, the work budget that keeps a wide or tall fit short, the
``effort`` setting, and the record of all of it in the fit diagnostics and the CLI output."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ectype.cli import CLI_JOINTS
from ectype.cli import main as cli
from ectype.fingerprint.core import ArrayStore, Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.generation.generator import Generator
from ectype.models import chain
from ectype.models.base import DEFAULT_JOINT, JOINTS
from ectype.models.chain import (
    DEFAULT_WORK_BUDGET,
    MIN_BUDGET_ROWS,
    MIN_PREDICTORS,
    ChainCopula,
    affordable_predictors,
    fit_work,
    plan_work,
    screen_work,
    tree_work,
)
from ectype.profiler import DEFAULT_EFFORT, EFFORTS, Profiler, fit
from ectype.rng import stream

POLICY = resolve_policy("standard")


def _table(n: int = 1500, seed: int = 0) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    k = r.integers(0, 2, n)
    return pl.DataFrame({
        "a": np.round(np.where(k == 0, r.normal(0, 1, n), r.normal(5, 1, n)), 3),
        "b": np.round(np.where(k == 0, r.normal(0, 1, n), r.normal(-4, 1, n)), 3),
        "kind": np.where(k == 0, "x", r.choice(["y", "z"], n)),
        "count": r.poisson(3 + 4 * k),
    })


# ---------------------------------------------------------------------------------------------
# the default
# ---------------------------------------------------------------------------------------------


def test_the_default_joint_model_is_the_chain_copula_everywhere():
    assert DEFAULT_JOINT == "chain_copula" and DEFAULT_JOINT in JOINTS
    assert Profiler().joint == DEFAULT_JOINT
    assert CLI_JOINTS[0] == DEFAULT_JOINT          # the CLI's default is the first choice
    fp = fit(_table())
    assert fp.manifest.model.joint.kind == "chain_copula"
    config = fp.manifest.provenance.config
    assert (config["joint"], config["effort"], config["joint_options"]) == (
        "chain_copula", "balanced", {})
    info = fp.diagnostics["joint"]
    assert (info["requested"], info["effort"], info["kind"], info["reason"]) == (
        None, "balanced", "chain_copula", 'effort="balanced", the default')
    assert info["limits"]["limited"] is False and "note" not in info["limits"]
    assert info["limits"]["work_budget"] == DEFAULT_WORK_BUDGET
    # naming the default model is the same fit
    named = fit(_table(), joint="chain_copula")
    assert named.diagnostics["joint"]["reason"] == "named by joint="
    assert named.manifest.model.joint.arrays.keys() == fp.manifest.model.joint.arrays.keys()
    assert all(np.array_equal(named.arrays.get(a), fp.arrays.get(a))
               for a in fp.manifest.model.joint.arrays.values())


def test_effort_levels():
    """fast, balanced and best: the joint model when none is named, and the chain copula's
    work budget. An explicit joint= wins; joint_options override the level."""
    assert list(EFFORTS) == ["fast", "balanced", "best"] and DEFAULT_EFFORT == "balanced"
    assert [Profiler(effort=e).joint for e in EFFORTS] == [
        "gaussian_copula", "chain_copula", "chain_copula"]
    assert Profiler(effort="fast", joint="chain_copula").joint == "chain_copula"
    assert Profiler(effort="best", joint="gaussian_copula").joint == "gaussian_copula"
    with pytest.raises(ValueError, match="effort must be one of"):
        Profiler(effort="maximum")
    df = _table(800)
    fast = Profiler(effort="fast", suggest_constraints=False).fit(df)
    assert fast.manifest.model.joint.kind == "gaussian_copula"
    assert fast.diagnostics["joint"]["reason"] == 'effort="fast"'
    assert fast.manifest.provenance.config["effort"] == "fast"
    best = Profiler(effort="best", suggest_constraints=False).fit(df)
    info = best.diagnostics["joint"]
    assert (info["kind"], info["reason"]) == ("chain_copula", 'effort="best"')
    assert info["limits"]["work_budget"] == 0.0 and info["limits"]["limited"] is False
    # an explicit joint: the model is the caller's, the budget still the level's
    named = Profiler(effort="best", joint="chain_copula", suggest_constraints=False).fit(df)
    assert named.manifest.model.joint.params["work_budget"] == 0.0
    quick = Profiler(effort="fast", joint="chain_copula", suggest_constraints=False).fit(df)
    assert quick.manifest.model.joint.params["work_budget"] == DEFAULT_WORK_BUDGET
    # joint_options override the level
    own = Profiler(effort="best", joint_options={"work_budget": 5e7},
                   suggest_constraints=False).fit(df)
    assert own.manifest.model.joint.params["work_budget"] == 5e7


@pytest.mark.parametrize("joint", ["gaussian_copula", "forest_copula", "gaussian_mixture_copula",
                                   "vine_copula", "independent"])
def test_every_model_stays_selectable_by_name(joint):
    fp = Profiler(joint=joint, suggest_constraints=False).fit(_table(600))
    assert fp.manifest.model.joint.kind == joint
    info = fp.diagnostics["joint"]
    assert (info["requested"], info["kind"], info["reason"]) == (joint, joint, "named by joint=")
    assert info["effort"] == "balanced"                   # recorded, and without effect here
    assert "limits" not in info
    assert Generator.from_fingerprint(fp).generate(50, seed=1).height == 50


def test_auto_starts_from_the_default_and_says_what_it_chose():
    fp = Profiler(joint="auto", suggest_constraints=False).fit(_table())
    sel = fp.diagnostics["marginal_selection"]["__joint_selection__"]
    assert sel["baseline"] == "chain_copula"
    assert set(sel["models"]) == {"chain_copula", "gaussian_copula", "gaussian_mixture_copula",
                                  "vine_copula", "forest_copula"}
    assert "eligible" not in sel["models"]["chain_copula"]          # the baseline is not judged
    assert all("eligible" in v for k, v in sel["models"].items() if k != "chain_copula")
    info = fp.diagnostics["joint"]
    assert info["requested"] == "auto"
    assert info["kind"] == sel["chosen"] == fp.manifest.model.joint.kind
    assert 'joint="auto"' in info["reason"] and "chain_copula (the default)" in info["reason"]
    if info["kind"] == "chain_copula":
        assert "no candidate clearly beat" in info["reason"]
    else:
        assert "clearly better on one" in info["reason"]


def test_joint_options_reach_the_fit_and_the_record():
    df = _table()
    fp = Profiler(joint_options={"n_trees": 2, "max_predictors": 2}).fit(df)
    params = fp.manifest.model.joint.params
    assert (params["n_trees"], params["max_predictors"], params["work_budget"]) == (2, 2, 0.0)
    assert fp.manifest.provenance.config["joint_options"] == {"n_trees": 2, "max_predictors": 2}
    info = fp.diagnostics["joint"]
    assert info["options"] == {"n_trees": 2, "max_predictors": 2}
    assert info["limits"]["limited"] and info["limits"]["note"].startswith("as asked, ")
    # options of another model
    fp = Profiler(joint="forest_copula", joint_options={"n_trees": 3}).fit(df)
    assert fp.manifest.model.joint.params["n_trees"] == 3
    with pytest.raises(TypeError):
        Profiler(joint="independent", joint_options={"n_trees": 3}).fit(df)


# ---------------------------------------------------------------------------------------------
# the work budget
# ---------------------------------------------------------------------------------------------


def test_work_is_counted_in_passes_over_rows_and_predictors():
    unit = 700 + chain.WORK_ROW_OVERHEAD                  # 0.7 of the rows grow a tree
    # 5 columns: 0 + 1 + 2 + 3 + 4 predictors, each searched for WORK_LEVELS levels
    assert tree_work(1000, 5) == 10 * unit * chain.WORK_LEVELS
    assert tree_work(1000, 5, levels=1) == 10 * unit
    assert tree_work(1000, 5, 2, levels=1) == (0 + 1 + 2 + 2 + 2) * unit
    assert tree_work(1000, 5, 9) == tree_work(1000, 5)
    assert tree_work(1000, 5, n_trees=3) == 3 * tree_work(1000, 5)
    assert tree_work(1000, 1) == 0 == tree_work(1000, 0)
    # the columns still to come, from a chain position on
    assert tree_work(1000, 5, levels=1, first=3) == (3 + 4) * unit
    assert tree_work(1000, 5, 2, levels=1, first=1) == (1 + 2 + 2 + 2) * unit
    # choosing the predictors is a (cheaper) pass over all of them, for the columns that
    # have more
    look = (1000 + chain.WORK_ROW_OVERHEAD) * chain.SCREEN_PASS
    assert screen_work(1000, 5, 0) == 0                   # no limit, nothing to choose
    assert screen_work(1000, 5, 2) == (3 + 4) * look
    assert screen_work(1000, 5, 2, first=4) == 4 * look
    assert screen_work(1000, 5, 4) == 0
    assert screen_work(10**6, 5, 2) == (3 + 4) * chain.SCREEN_PASS * (
        chain.SCREEN_ROWS + chain.WORK_ROW_OVERHEAD)
    assert fit_work(1000, 5, 2) == tree_work(1000, 5, 2) + screen_work(1000, 5, 2)
    # the closed forms against the sums they stand for
    for d in (0, 1, 7, 23):
        for first in (0, 3, 30):
            for k in (0, 1, 5, 22, 40):
                pairs = sum(t if not k else min(t, k) for t in range(first, d))
                assert tree_work(0, d, k, levels=1, first=first) == pairs * chain.WORK_ROW_OVERHEAD
                looks = sum(t for t in range(first, d) if k and t > k)
                assert screen_work(0, d, k, first=first) == pytest.approx(
                    looks * chain.WORK_ROW_OVERHEAD * chain.SCREEN_PASS)


def test_affordable_predictors():
    def need(k: int, first: int = 0) -> float:
        return fit_work(5_000, 200, k, levels=6.0, first=first)

    assert affordable_predictors(need(0), 5_000, 200, 0, levels=6.0) == 0     # all of them
    k = affordable_predictors(0.5 * need(0), 5_000, 200, 0, levels=6.0)
    assert MIN_PREDICTORS < k < 198
    assert need(k) <= 0.5 * need(0) < need(k + 1)         # the largest number that fits
    assert affordable_predictors(1.0, 5_000, 200, 0, levels=6.0) == MIN_PREDICTORS  # the floor
    # from a chain position on, only the columns still to come count
    assert affordable_predictors(need(0, 150), 5_000, 200, 150, levels=6.0) == 0
    assert affordable_predictors(0.5 * need(0, 150), 5_000, 200, 150, levels=6.0) > k
    # trees that search deeper make every predictor dearer
    assert affordable_predictors(0.5 * need(0), 5_000, 200, 0, levels=12.0) < k
    # where choosing would cost more than searching them all, nothing is limited
    assert affordable_predictors(1.0, 5_000, 18, 0, levels=6.0) == 0
    assert affordable_predictors(1.0, 5_000, 200, 0, levels=0.1) == 0


def test_a_table_expected_within_the_budget_keeps_its_rows():
    for rows, d in ((48_000, 55), (24_000, 24), (1_000_000, 20), (300, 40)):
        plan = plan_work(rows, d)
        assert plan["limited"] is False and plan["max_predictors"] == 0
        assert plan["fit_rows"] == min(rows, chain.MAX_FIT_ROWS)
        assert plan["expected"] == tree_work(plan["fit_rows"], d) <= DEFAULT_WORK_BUDGET


def test_beyond_the_budget_predictors_are_limited_first_and_rows_last():
    budget = 0.5 * fit_work(5_000, 200)
    wide = plan_work(5_000, 200, budget)            # wide and short: predictors only
    assert wide["limited"] and wide["fit_rows"] == 5_000
    assert MIN_PREDICTORS < wide["max_predictors"] < 199
    assert wide["expected"] == fit_work(5_000, 200) > budget
    assert fit_work(5_000, 200, wide["max_predictors"]) <= budget
    floor_work = fit_work(chain.MAX_FIT_ROWS, 130, MIN_PREDICTORS)
    both = plan_work(240_000, 130, 0.6 * floor_work)      # wide and tall: the floor, then rows
    assert both["max_predictors"] == MIN_PREDICTORS
    assert MIN_BUDGET_ROWS < both["fit_rows"] < chain.MAX_FIT_ROWS
    assert fit_work(both["fit_rows"], 130, MIN_PREDICTORS) <= 0.6 * floor_work
    assert fit_work(both["fit_rows"] + 1, 130, MIN_PREDICTORS) > 0.6 * floor_work
    floor = plan_work(1_000_000, 1500)              # never below the two floors
    assert (floor["max_predictors"], floor["fit_rows"]) == (MIN_PREDICTORS, MIN_BUDGET_ROWS)
    assert fit_work(MIN_BUDGET_ROWS, 1500, MIN_PREDICTORS) > DEFAULT_WORK_BUDGET
    short = plan_work(3_000, 1500)                  # a short table keeps the rows it has
    assert (short["max_predictors"], short["fit_rows"]) == (MIN_PREDICTORS, 3_000)
    # no budget: nothing is limited
    for none in (None, 0):
        assert plan_work(240_000, 130, none)["limited"] is False
    # a larger budget limits less
    assert plan_work(5_000, 200, 1.2 * budget)["max_predictors"] > wide["max_predictors"]


def _latent(n: int = 4000, d: int = 30, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """Latent scores in which column j follows its four predecessors (and no column before
    them, given those), so the best predictors of a column are its nearest ones."""
    r = np.random.default_rng(seed)
    z = np.zeros((n, d))
    for j in range(d):
        z[:, j] = z[:, max(j - 4, 0):j].sum(axis=1) * 0.4 + r.standard_normal(n)
        z[:, j] /= z[:, j].std()
    return z, [f"c{j}" for j in range(d)]


def _split_columns(m: ChainCopula, j: int) -> set[int]:
    """The columns the trees of column ``j`` split on."""
    a, b = int(m.tree_offsets[m.col_trees[j]]), int(m.tree_offsets[m.col_trees[j + 1]])
    return {int(f) for f in m.nodes[a:b, 0] if f >= 0}


def test_screening_keeps_the_predictors_that_split_best():
    z, columns = _latent()
    cols = [chain._Column(chain.KIND_CONTINUOUS, np.zeros((1, 0)), np.zeros((1, 0)), -1, -1,
                          chain.DEFAULT_BINS) for _ in columns]
    st = chain._encode(z, cols, range(len(columns)))
    n_values = np.array([c.n_values for c in cols])
    y = z[:, 20]
    target = chain._Target(np.zeros(len(y), dtype=np.int64), 1, (y - y.mean()) / y.std(),
                           np.ones(len(y)))
    rows = np.arange(len(y))
    kept = chain._screen(st.bins, list(range(20)), n_values, rows, target, min_leaf=10, keep=4)
    assert kept == [16, 17, 18, 19]                       # in the order they were given
    assert chain._screen(st.bins, [3, 19, 7], n_values, rows, target, min_leaf=10,
                         keep=0) == [3, 19, 7]            # no limit
    assert chain._screen(st.bins, [3, 19], n_values, rows, target, min_leaf=10,
                         keep=5) == [3, 19]               # fewer predictors than the limit


def test_a_limited_fit_splits_on_few_columns_and_says_so():
    z, columns = _latent()
    # (without the linear base and the local lines, the trees carry all of the dependence)
    trees_only = {"linear": False, "lines": False}
    full = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), work_budget=None,
                           **trees_only)
    assert full.info["max_predictors"] == 0 and full.info["work_budget"] == 0.0
    assert (full.info["limited_columns"], full.info["screen_work"]) == (0, 0.0)
    # the passes the fit made: its trees searched several levels, and in full that is what
    # the fit "would have taken in full"
    assert full.info["tree_work"] > tree_work(4000, 30, levels=1)
    assert full.info["unlimited_work"] == pytest.approx(full.info["tree_work"])
    lim = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), work_budget=1.0)
    assert lim.info["max_predictors"] == MIN_PREDICTORS       # never fewer than the floor
    assert lim.info["limited_columns"] == 30 - 1 - MIN_PREDICTORS
    assert lim.info["work_budget"] == 1.0
    lim = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), max_predictors=4,
                          **trees_only)
    assert lim.info["max_predictors"] == 4 and lim.info["work_budget"] == 0.0
    assert lim.info["limited_columns"] == 30 - 1 - 4
    assert lim.info["tree_work"] < 0.5 * full.info["tree_work"]
    assert lim.info["screen_work"] == screen_work(4000, 30, 4)
    # every column's trees split on at most 4 distinct earlier columns, and those are its
    # neighbours in the dependence (earlier in the chain's own order, not in the table's)
    for j in range(len(columns)):
        assert len(_split_columns(lim, j)) <= 4
    near = [all(abs(f - j) <= 5 for f in _split_columns(lim, j)) for j in range(len(columns))]
    assert np.mean(near) > 0.9
    assert any(len(_split_columns(full, j)) > 4 for j in range(len(columns)))   # in full: more
    # the dependence that matters is kept
    s = lim.sample(20_000, stream(1, "s"))
    for a, b in ((10, 11), (20, 23), (25, 29)):
        assert abs(np.corrcoef(s[:, a], s[:, b])[0, 1] - np.corrcoef(z[:, a], z[:, b])[0, 1]) < 0.1
    # the record survives the spec, and the fit is deterministic
    store = ArrayStore()
    back = ChainCopula.from_spec(lim.to_spec(store, "j."), store)
    assert back.info["max_predictors"] == 4 and back.info["source_rows"] == 4000
    again = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), max_predictors=4,
                            **trees_only)
    assert np.array_equal(again.nodes, lim.nodes)


def test_the_budget_is_applied_as_the_fit_goes():
    """The fit counts the passes it makes. While what is left covers the columns still to
    come they are fitted in full; after that their trees choose among fewer predictors, so
    the fit ends near its budget whatever depth its trees turn out to have."""
    z, columns = _latent(2000, 40)
    full = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), work_budget=None)
    spent = full.info["tree_work"]
    budget = 0.85 * spent
    lim = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), work_budget=budget)
    info = lim.info
    assert 0 < info["limited_columns"] < 40 - 1 - MIN_PREDICTORS
    assert info["max_predictors"] > MIN_PREDICTORS
    assert 0.9 * budget <= info["tree_work"] + info["screen_work"] <= 1.02 * budget
    assert info["unlimited_work"] == pytest.approx(spent, rel=0.1)
    # a column with no more predictors than the limit is the full fit's
    chain_order = [int(j) for j in lim.order]
    assert chain_order == [int(j) for j in full.order]
    early = chain_order[:MIN_PREDICTORS + 1]

    def trees(m: ChainCopula, j: int) -> np.ndarray:
        a, b = int(m.tree_offsets[m.col_trees[j]]), int(m.tree_offsets[m.col_trees[j + 1]])
        return m.nodes[a:b]

    assert all(np.array_equal(trees(lim, j), trees(full, j)) for j in early)
    # counted work, not seconds: the same data gives the same model
    again = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), work_budget=budget)
    assert np.array_equal(again.nodes, lim.nodes) and again.info == lim.info
    # a larger budget limits fewer columns, and those less
    more = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"),
                           work_budget=0.95 * spent)
    assert more.info["limited_columns"] < info["limited_columns"]
    assert more.info["max_predictors"] > info["max_predictors"]
    # and one that cannot be met stops at the floor
    floor = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), work_budget=1.0)
    assert (floor.info["max_predictors"], floor.info["limited_columns"]) == (
        MIN_PREDICTORS, 40 - 1 - MIN_PREDICTORS)


def test_a_fit_within_the_budget_is_the_unlimited_fit():
    z, columns = _latent(2000, 12)
    a = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"))
    b = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), work_budget=None)
    c = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), max_predictors=0)
    assert np.array_equal(a.nodes, b.nodes) and np.array_equal(a.nodes, c.nodes)
    assert a.info["work_budget"] == DEFAULT_WORK_BUDGET and a.info["max_predictors"] == 0
    assert a.info["tree_work"] == b.info["tree_work"] == c.info["tree_work"]


def test_rows_are_limited_only_when_predictors_are_not_enough():
    z, columns = _latent(30_000, 20)
    # (a budget that 16 predictors per column fit into keeps every row: plan_work, above)
    roomy = fit_work(30_000, 20, MIN_PREDICTORS) * 1.01
    assert plan_work(30_000, 20, roomy)["fit_rows"] == 30_000
    tight = fit_work(MIN_BUDGET_ROWS, 20, MIN_PREDICTORS) * 0.9
    m = ChainCopula.fit(z, columns, policy=POLICY, rng=stream(0, "j"), work_budget=tight)
    assert (m.info["fit_rows"], m.info["source_rows"]) == (MIN_BUDGET_ROWS, 30_000)
    with pytest.raises(ValueError, match="work_budget"):
        ChainCopula.fit(z, columns, policy=POLICY, work_budget=-1.0)
    with pytest.raises(ValueError, match="max_predictors"):
        ChainCopula.fit(z, columns, policy=POLICY, max_predictors=-1)


def test_the_profiler_and_the_cli_say_what_was_limited(tmp_path, capsys, monkeypatch):
    # (a floor of 4 predictors, so that a table of 12 columns has something to limit)
    monkeypatch.setattr(chain, "MIN_PREDICTORS", 4)
    r = np.random.default_rng(3)
    n, d = 1200, 12
    base = r.standard_normal((n, 4))
    df = pl.DataFrame({f"x{j}": np.round(base[:, j % 4] + 0.5 * r.standard_normal(n), 3)
                       for j in range(d)})
    budget = 1.0                                    # every column that can be is limited
    fp = Profiler(joint_options={"work_budget": budget}, suggest_constraints=False).fit(df)
    limits = fp.diagnostics["joint"]["limits"]
    assert limits["limited"] and limits["fit_rows"] == n
    assert (limits["max_predictors"], limits["limited_columns"]) == (4, d - 1 - 4)
    assert limits["latent_columns"] == d and limits["unlimited_work"] > limits["tree_work"]
    assert limits["screen_work"] > 0 and limits["work_budget"] == budget
    note = ("to keep the fit within its work budget, the trees of 7 of the model's 12 columns "
            "chose among their best-screened earlier columns (at least 4 each) "
            '(effort="best" fits in full)')
    assert limits["note"] == note
    asked = Profiler(joint_options={"max_predictors": 5}, suggest_constraints=False).fit(df)
    assert asked.diagnostics["joint"]["limits"]["note"] == (
        "as asked, each column's trees chose among the 5 best-screened of its up to 11 "
        "earlier columns")
    # the command line: the default says which model and why; a limit is spelled out
    src = tmp_path / "t.parquet"
    df.write_parquet(src)
    assert cli(["profile", str(src), "-o", str(tmp_path / "a.dfp")]) == 0
    out = capsys.readouterr().out
    assert 'joint model: chain_copula (effort="balanced", the default)' in out
    assert "budget" not in out
    assert cli(["profile", str(src), "-o", str(tmp_path / "b.dfp"),
                "--joint-option", f"work_budget={budget}"]) == 0
    out = capsys.readouterr().out
    assert f'joint model: chain_copula (effort="balanced", the default); {note}' in out
    assert cli(["inspect", str(tmp_path / "b.dfp")]) == 0
    assert f"joint limits   : {note}" in capsys.readouterr().out
    assert cli(["inspect", str(tmp_path / "a.dfp")]) == 0
    assert "joint limits" not in capsys.readouterr().out
    # forcing a choice: no budget (--effort best, or the option itself), or another model
    assert cli(["profile", str(src), "-o", str(tmp_path / "c.dfp"), "--effort", "best"]) == 0
    assert 'joint model: chain_copula (effort="best")\n' in capsys.readouterr().out
    full = Fingerprint.load(tmp_path / "c.dfp")
    assert full.diagnostics["joint"]["limits"]["limited"] is False
    assert full.manifest.provenance.config["effort"] == "best"
    assert cli(["profile", str(src), "-o", str(tmp_path / "c2.dfp"),
                "--joint-option", "work_budget=none", "--joint-option", "n_trees=2"]) == 0
    capsys.readouterr()
    assert Fingerprint.load(tmp_path / "c2.dfp").manifest.provenance.config[
        "joint_options"] == {"work_budget": None, "n_trees": 2}
    assert cli(["profile", str(src), "-o", str(tmp_path / "d.dfp"), "--joint",
                "gaussian_copula"]) == 0
    assert "joint model: gaussian_copula (named by joint=)" in capsys.readouterr().out
    assert cli(["profile", str(src), "-o", str(tmp_path / "e.dfp"), "--effort", "fast"]) == 0
    assert 'joint model: gaussian_copula (effort="fast")' in capsys.readouterr().out


def test_relational_children_keep_the_gaussian_copula():
    """A child's rows are drawn from the Gaussian conditional given its parent's values, so a
    child table keeps the Gaussian copula; a table without a parent gets the default."""
    from ectype.relational import RelationalProfiler

    r = np.random.default_rng(0)
    n = 300
    customers = pl.DataFrame({"customer_id": np.arange(n), "age": r.integers(18, 80, n),
                              "tier": r.choice(["a", "b"], n)})
    owner = r.integers(0, n, 1500)
    orders = pl.DataFrame({"order_id": np.arange(1500), "customer_id": owner,
                           "amount": np.round(r.gamma(2.0, 20.0, 1500), 2)})
    schema = {"tables": {"customers": "customer_id", "orders": "order_id"},
              "relationships": [{"parent": "customers", "parent_key": "customer_id",
                                 "child": "orders", "child_fk": "customer_id"}]}
    rfp = RelationalProfiler(schema, seed=0).fit({"customers": customers, "orders": orders})
    kinds = {name: f.manifest.model.joint.kind for name, f in rfp.fingerprints.items()}
    assert kinds == {"customers": "chain_copula", "orders": "gaussian_copula"}
    named = RelationalProfiler(schema, seed=0, per_table_kwargs={
        "customers": {"joint": "gaussian_copula"}}).fit(
        {"customers": customers, "orders": orders})
    assert named.fingerprints["customers"].manifest.model.joint.kind == "gaussian_copula"


def test_scenarios_and_calibration_on_the_default_model():
    """What a fingerprint with the default joint model can and cannot do afterwards: marginal
    scenarios and marginal calibration work; correlations and new missingness indicators are
    a Gaussian copula's, and the error says how to get one."""
    from ectype.calibration import calibrate
    from ectype.errors import ScenarioError
    from ectype.scenarios import mutate

    fp = fit(_table(2000), suggest_constraints=False)
    assert fp.manifest.model.joint.kind == "chain_copula"
    moved = mutate(fp, shift={"a": 1.0}, n_sample=2000)
    assert moved.checks["shift[a]"]["within_tolerance"]
    assert moved.fingerprint.manifest.model.joint.kind == "chain_copula"
    with pytest.raises(ScenarioError, match="fit with effort='fast' or joint='gaussian_copula' to change corr"):
        mutate(fp, correlation={("a", "b"): 0.2}, n_sample=2000)
    with pytest.raises(ScenarioError, match="a Gaussian copula can: fit with effort='fast' or joint="):
        mutate(fp, missing_rate={"a": 0.1}, n_sample=2000)
    res = calibrate(fp, seed=0, n_samples=1000, budget_iterations=1)
    assert res.fingerprint.manifest.model.joint.kind == "chain_copula"
    assert all(a.kind != "latent_correlation" for a in res.adjustments)
    # the same requests on a Gaussian copula, by name or through effort="fast"
    gauss = fit(_table(2000), suggest_constraints=False, effort="fast")
    done = mutate(gauss, correlation={("a", "b"): 0.2}, missing_rate={"a": 0.1}, n_sample=2000)
    assert done.fingerprint.manifest.model.joint.kind == "gaussian_copula"


def test_what_the_default_is_worse_at_and_auto_catches():
    """A small table drawn from a Gaussian copula with moderate correlations between a
    many-valued whole number, a flag and a date: the chain copula's trees keep too little of
    them at 5,000 rows, the Gaussian copula is the true model, and joint="auto" says so."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from synthetic_suite import mixed_types

    from ectype.validation.validator import validate

    df, _ = mixed_types(5000, 0)

    def sealed(fp: Fingerprint) -> float:
        out = Generator.from_fingerprint(fp).generate(5000, seed=1)
        return float(validate(fp, out, seed=0).sealed.pass_rate)

    default = Profiler(seed=0).fit(df)
    fast = Profiler(seed=0, effort="fast").fit(df)
    assert sealed(fast) >= 0.95 > sealed(default)        # measured: 1.00 and 0.73
    auto = Profiler(seed=0, joint="auto").fit(df)
    chosen = auto.manifest.model.joint.kind
    assert chosen in {"gaussian_copula", "gaussian_mixture_copula", "vine_copula"}
    assert sealed(auto) >= 0.9
