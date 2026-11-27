from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import fetch  # noqa: E402
from benchmarks.run import run, shape_only  # noqa: E402
from benchmarks.synthetic_suite import SMALL_TABLE_MAX_ROWS, SUITE, generate  # noqa: E402

EXPECTED = {"independent", "anscombe", "xor", "heavy_tail", "mixed_types", "mixture",
            "missing_mar", "rules", "small_table", "high_cardinality"}
N = 20_000


@pytest.fixture(scope="module")
def big() -> dict[str, tuple[pl.DataFrame, dict]]:
    return {name: fn(N, 7) for name, fn in SUITE.items()}


def test_suite_contents():
    assert set(SUITE) == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_deterministic_and_seed_sensitive(name):
    a, ga = SUITE[name](300, 11)
    b, gb = SUITE[name](300, 11)
    c, _ = SUITE[name](300, 12)
    assert_frame_equal(a, b)
    assert ga.keys() == gb.keys()
    assert not a.equals(c)


@pytest.mark.parametrize("name", sorted(EXPECTED))
@pytest.mark.parametrize("n", [1, 37, 2000])
def test_shape(name, n):
    df, gt = SUITE[name](n, 0)
    expected = min(n, SMALL_TABLE_MAX_ROWS) if name == "small_table" else n
    assert df.height == expected
    assert gt["n_rows"] == expected and gt["name"] == name and gt["seed"] == 0
    assert df.width == SUITE[name](5, 1)[0].width >= 3


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_ground_truth_json_serialisable(name):
    _, gt = SUITE[name](50, 0)
    gt = {k: v for k, v in gt.items() if not isinstance(v, np.ndarray)}
    json.dumps(gt)


def test_bad_inputs():
    with pytest.raises(ValueError):
        SUITE["xor"](0, 0)
    with pytest.raises(KeyError, match="unknown synthetic"):
        generate("nope", 10, 0)


# --- planted structure --------------------------------------------------------------------------


def _corr(df: pl.DataFrame, a: str, b: str) -> float:
    return float(np.corrcoef(df[a].cast(pl.Float64), df[b].cast(pl.Float64))[0, 1])


def test_independent(big):
    df, gt = big["independent"]
    num = df.select(pl.exclude("category")).cast(pl.Float64).to_numpy()
    c = np.corrcoef(num, rowvar=False)
    assert np.max(np.abs(c - np.eye(c.shape[0]))) < 0.05
    assert abs(df["normal"].mean() - 10) < 0.1
    assert abs(df["flag"].mean() - gt["marginals"]["flag"]["p"]) < 0.02
    freqs = df["category"].value_counts(normalize=True).sort("category")
    probs = dict(zip(gt["marginals"]["category"]["categories"],
                     gt["marginals"]["category"]["probs"], strict=True))
    for cat, p in freqs.rows():
        assert abs(p - probs[cat]) < 0.02


def test_anscombe(big):
    df, gt = big["anscombe"]
    assert abs(_corr(df, "x1", "y1") - 0.816) < 0.03
    a, b, c = gt["pairs"]["2"]["coefficients"]
    np.testing.assert_allclose(df["y2"], a * df["x2"] ** 2 + b * df["x2"] + c)
    resid = (df["y3"] - (3 + 0.5 * df["x3"])).to_numpy()
    assert set(np.round(resid, 9)) <= {0.0, 4.0}
    assert 0.01 < np.mean(resid > 1) < 0.03
    assert set(df["x4"].unique().to_list()) == {8.0, 19.0}
    assert (df.filter(pl.col("x4") == 19.0)["y4"] == 12.5).all()


def test_xor_exact(big):
    df, _ = big["xor"]
    assert (df["c"] == (df["a"] ^ df["b"])).all()
    assert (np.sign(df["y"]) == np.sign(df["x1"] * df["x2"])).all()
    for a, b in [("a", "c"), ("b", "c"), ("a", "b"), ("x1", "y"), ("x2", "y")]:
        assert abs(_corr(df, a, b)) < 0.04


def test_heavy_tail(big):
    df, gt = big["heavy_tail"]
    assert df["pareto"].min() >= 1.0
    assert df["lognormal"].min() > 0
    q99 = gt["true_quantiles"]["pareto"][0.99]
    assert abs(df["pareto"].quantile(0.99) / q99 - 1) < 0.25
    assert 0.005 < df["rare_event"].mean() < 0.016
    assert abs((df["claim_amount"] == 0).mean() - 0.7) < 0.02
    assert df["student_t"].abs().max() > 20  # heavy tails actually present


def test_mixed_types(big):
    df, gt = big["mixed_types"]
    assert df.schema["signup_date"] == pl.Date
    assert df.schema["is_member"] == pl.Boolean
    assert df["signup_date"].min() >= dt.date(2015, 1, 1)
    assert df["signup_date"].max() <= dt.date(2024, 12, 31)
    assert df["age"].min() >= 18 and df["age"].max() <= 79
    assert _corr(df, "age", "income") > 0.3
    means = df.group_by("segment").agg(pl.col("income").mean()).sort("income")["segment"]
    assert means.to_list() == ["basic", "plus", "premium"]   # categorical-numeric dependence
    member = df.group_by("is_member").agg(pl.col("age").mean()).sort("is_member")["age"]
    assert member[1] > member[0] + 3                         # boolean-numeric dependence
    days = df["signup_date"].cast(pl.Int32)
    assert _corr(df.with_columns(days.alias("d")), "age", "d") < -0.3   # date-numeric
    assert abs(df["is_member"].mean() - 0.4) < 0.02


def test_mixture(big):
    df, gt = big["mixture"]
    labels = gt["labels"]
    assert labels.shape == (N,)
    np.testing.assert_allclose(np.bincount(labels) / N, gt["weights"], atol=0.02)
    for k, mean in enumerate(gt["means"]):
        m = labels == k
        np.testing.assert_allclose([df["x"].to_numpy()[m].mean(), df["y"].to_numpy()[m].mean()],
                                   mean, atol=0.1)
    web = (df["channel"] == "web").to_numpy()
    assert web[labels == 0].mean() > 0.6 > web[labels == 2].mean()


def test_missing_mar(big):
    df, gt = big["missing_mar"]
    rate = df["income"].is_null().mean()
    assert abs(rate - gt["missingness"]["income"]["expected_rate"]) < 0.02
    assert 0.1 < rate < 0.5
    old = df.filter(pl.col("age") >= 60)["income"].is_null().mean()
    young = df.filter(pl.col("age") < 30)["income"].is_null().mean()
    assert old > 3 * young                                  # missingness depends on age
    assert abs(df["region"].is_null().mean() - 0.05) < 0.01
    assert df["age"].null_count() == 0 and df["score"].null_count() == 0


def test_rules_hold_exactly(big):
    df, gt = big["rules"]
    assert (df["start_date"] <= df["end_date"]).all()
    assert (df["start_date"] == df["end_date"]).any()
    assert ((df["total"] - df["qty"] * df["price"]).abs() <= 0.005 + 1e-9).all()
    assert ((df["discount"] >= 0) & (df["discount"] <= df["total"])).all()
    assert df["qty"].min() >= 1 and df["qty"].max() <= 20
    assert df["order_id"].is_unique().all()
    fd = gt["functional_dependencies"]["product -> category"]
    assert all(fd[p] == c for p, c in df.select("product", "category").unique().rows())
    assert (df["price"] == df["price"].round(2)).all()


def test_small_table(big):
    df, gt = big["small_table"]
    assert df.height == SMALL_TABLE_MAX_ROWS
    assert gt["max_rows"] == SMALL_TABLE_MAX_ROWS
    assert _corr(df, "height_cm", "weight_kg") > 0.55


def test_high_cardinality(big):
    df, gt = big["high_cardinality"]
    assert df["city"].n_unique() > 1000
    assert df["merchant"].n_unique() > 0.5 * N
    top = df["city"].value_counts(sort=True)
    assert top["city"][0] == "city_00000"
    assert abs(top["count"][0] / N - gt["city"]["top_probs"][0]) < 0.02
    pairs = df.select("city", "region").unique()
    assert pairs["city"].n_unique() == pairs.height              # city -> region is functional
    assert df["region"].n_unique() <= 50


# --- runner and fetch (offline) -------------------------------------------------------------


def test_run_writes_parquet(tmp_path):
    def boom(df, **_):
        raise RuntimeError("kaput")

    path = run(["xor", "rules"], shape_only, seeds=[0, 1], n_rows=100, run_id="t1",
               results_dir=tmp_path)
    assert path == (tmp_path / "t1.parquet").resolve()
    res = pl.read_parquet(path)
    assert set(res["dataset"]) == {"xor", "rules"}
    assert res.filter(pl.col("metric") == "rows")["value"].to_list() == [100.0] * 4
    assert (res["status"] == "ok").all() and (res["source"] == "synthetic").all()

    bad = pl.read_parquet(run(["xor", "not_a_dataset"], boom, n_rows=10, run_id="t2",
                              results_dir=tmp_path))
    assert (bad["status"] == "error").all()
    assert bad["error"].str.contains("kaput").any()
    assert bad["error"].str.contains("unknown dataset").any()


def test_datasets_toml_entries():
    cfg = fetch.load_config()
    assert {"adult", "credit_default"} <= set(cfg)
    for name, entry in cfg.items():
        assert entry["url"].startswith("https://"), name
        assert entry["license"] and entry["format"] in {"csv", "xls", "zip", "tgz", "gz"}
        assert len(entry["sha256"]) == 64, name
    assert len(cfg["adult"]["columns"]) == 15


def test_fetch_parses_local_csv(tmp_path, monkeypatch):
    raw = b"39, State-gov, ?\n50, Private, 13\n\n"
    cfg = {"toy": {"url": "https://example.invalid/x", "license": "x", "format": "csv",
                   "sha256": fetch.hashlib.sha256(raw).hexdigest(), "has_header": False,
                   "strip": True, "null_values": ["?"], "columns": ["age", "wc", "n"],
                   "expected_shape": [2, 3]}}
    monkeypatch.setattr(fetch, "load_config", lambda path=None: cfg)
    (tmp_path / "toy.csv").write_bytes(raw)
    df = fetch.load_dataset("toy", data_dir=tmp_path)   # present + hash ok: no network
    assert df.columns == ["age", "wc", "n"]
    assert df["wc"].to_list() == ["State-gov", "Private"]
    assert df["n"].to_list() == [None, 13]
    (tmp_path / "toy.csv").write_bytes(raw + b"1, x, 2\n")
    with pytest.raises(fetch.HashMismatchError):
        fetch.load_dataset("toy", data_dir=tmp_path)


def test_xls_grid_to_frame():
    grid = [[None, "X1", "Y"], ["ID", "AMT", "label"], [1.0, 2.5, "a"], [2.0, 3.0, None]]
    df = fetch._grid_to_frame(grid, header_row=1)
    assert df.columns == ["ID", "AMT", "label"]
    assert df.schema["ID"] == pl.Int64 and df.schema["AMT"] == pl.Float64
    assert df["label"].to_list() == ["a", None]


@pytest.mark.skipif(not (fetch.DATA_DIR / "credit_default.xls").exists(),
                    reason="credit_default not downloaded")
def test_xls_reader_on_real_file():
    from benchmarks._xls import read_xls_cells

    grid = read_xls_cells((fetch.DATA_DIR / "credit_default.xls").read_bytes())
    assert len(grid) == 30_002 and len(grid[0]) == 25
    assert grid[1][0] == "ID" and grid[1][-1] == "default payment next month"
