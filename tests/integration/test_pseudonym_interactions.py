"""Pseudonymised columns next to modeled date orderings and an identifier with empty cells.

One fabricated permit table combines what ADR-0009, ADR-0010 and the identifier change each
tested alone:

* ``contractor_name`` / ``contractor_phone``: 400 fabricated contractors with power-law
  frequencies, a third of the rows empty (pseudonymised by default);
* ``applied -> issue -> completed``: date gaps that do not depend on their base (adopted as
  ``difference`` transforms; six ``issue`` rows are out of order, fewer than the policy
  minimum, so that one is not signed, ADR-0031);
* ``status = max(issue, 2007-03-15) + lag``: never before ``issue``, with a gap made of its
  base (kept as a modeled column, the ordering enforced by redraw: ``model.orderings``);
* ``parent_ref``: a unique reference that 40% of the rows lack (an identifier with empty cells);
* ``kind`` and ``cost`` depend on the contractor, and ``cost`` on the ``completed`` gap.
"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.core import Fingerprint
from ectype.generation.generator import Generator
from ectype.profiler import Profiler
from ectype.types import LogicalType, Role
from ectype.validation.validator import validate

N = 12_000
K = 400
PSEUDONYMS = ("contractor_name", "contractor_phone")
KINDS = np.array(["new", "alteration", "repair", "demolition"])


def _day(text: str) -> int:
    return int((np.datetime64(text) - np.datetime64("1970-01-01")).astype(int))


def _dates(days: np.ndarray, null: np.ndarray | None = None) -> pl.Series:
    s = pl.Series("d", np.asarray(days, dtype=np.int64).astype(np.int32)).cast(pl.Date)
    if null is not None:
        s = pl.DataFrame({"d": s, "m": null}).select(
            pl.when(pl.col("m")).then(None).otherwise(pl.col("d")).alias("d")).to_series()
    return s


def _contractors() -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    r = np.random.default_rng(99)
    names = [f"Contractor {i:03d} Example {chr(65 + i % 26)}" for i in range(K)]
    phones = [f"({200 + (37 * i) % 700}) {300 + (11 * i) % 600}-{i:04d}" for i in range(K)]
    return names, phones, r.integers(0, 4, K), r.normal(0.0, 0.8, K)


def permits(seed: int = 0, n: int = N) -> pl.DataFrame:
    names, phones, c_kind, c_scale = _contractors()
    r = np.random.default_rng(seed)
    w = 1.0 / np.arange(1, K + 1) ** 1.1
    who = r.choice(K, n, p=w / w.sum())
    empty = r.random(n) < 1 / 3
    applied = (_day("1980-01-01") + (_day("2026-06-30") - _day("1980-01-01"))
               * r.beta(1.6, 1.0, n)).astype(np.int64)
    gap = np.minimum(np.ceil(r.lognormal(3.0, 1.3, n)), 3000).astype(np.int64)
    rows = r.choice(n, size=round(0.0005 * n), replace=False)     # a few typing errors
    gap[rows] = -r.integers(1, 400, rows.size)
    issue = applied + gap
    done_gap = np.round(r.gamma(1.6, 110.0, n)).astype(np.int64)
    completed = issue + done_gap
    lag = np.where(r.random(n) < 0.3, r.exponential(400.0, n), r.exponential(12.0, n))
    status = np.maximum(issue, _day("2007-03-15")) + np.round(lag).astype(np.int64)
    kind = np.where((r.random(n) < 0.85) & ~empty, c_kind[who], r.integers(0, 4, n))
    cost = np.exp(8.0 + np.where(empty, 0.0, c_scale[who]) + r.normal(0, 0.5, n)) \
        * (1 + done_gap / 400)

    def personal(values: list[str]) -> pl.Series:
        return pl.Series([None if e else values[i] for e, i in zip(empty, who)],
                         dtype=pl.String)

    return pl.DataFrame({
        "parent_ref": [None if u < 0.4 else f"REF-{seed}-{i:07d}"
                       for i, u in enumerate(r.random(n))],
        "contractor_name": personal(names),
        "contractor_phone": personal(phones),
        "applied": _dates(applied), "issue": _dates(issue),
        "completed": _dates(completed, r.random(n) < 0.18),
        "status": _dates(status),
        "kind": KINDS[kind], "cost": np.round(cost, 2),
    })


def _archive_strings(path) -> set[str]:
    out: set[str] = set()

    def walk(o) -> None:
        if isinstance(o, dict):
            for key, v in o.items():
                out.add(str(key))
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            out.add(o)

    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            data = zf.read(name)
            if name.endswith(".json"):
                walk(json.loads(data))
            elif name.endswith(".npy"):
                arr = np.load(io.BytesIO(data), allow_pickle=False)
                if arr.dtype.kind in "US":
                    out.update(str(x) for x in arr.ravel().tolist())
            else:
                out.update(data.decode("utf-8").split())
    return out


def _days(df: pl.DataFrame, col: str) -> np.ndarray:
    return df[col].cast(pl.Int32).cast(pl.Float64).fill_null(np.nan).to_numpy()


def _eta(df: pl.DataFrame, group: str, value: str) -> float:
    """Correlation ratio of ``value`` on the levels of ``group`` (levels under 10 rows pooled)."""
    d = df.select(group, value).drop_nulls()
    counts = d.group_by(group).len()
    small = counts.filter(pl.col("len") < 10)[group].to_list()
    d = d.with_columns(pl.when(pl.col(group).is_in(small)).then(pl.lit("__other__"))
                       .otherwise(pl.col(group)).alias(group))
    y = d[value].log().to_numpy()
    means = d.with_columns(pl.col(value).log().mean().over(group).alias("m"))["m"].to_numpy()
    return float(np.sqrt(((means - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()))


@pytest.fixture(scope="module")
def source() -> pl.DataFrame:
    return permits()


@pytest.fixture(scope="module")
def fp(source) -> Fingerprint:
    return Profiler(seed=2, name="permits").fit(source)


@pytest.fixture(scope="module")
def synthetic(fp) -> pl.DataFrame:
    return Generator(fp).generate(N, seed=4)


def test_every_feature_is_applied_to_its_columns(fp):
    cols = {c.name: c for c in fp.manifest.columns}
    for name in PSEUDONYMS:
        assert (cols[name].role, cols[name].logical_type) == (
            Role.PSEUDONYM, LogicalType.CATEGORICAL)
    assert cols["parent_ref"].role == Role.IDENTIFIER
    assert cols["parent_ref"].null_fraction == pytest.approx(0.4, abs=0.02)
    for name in ("applied", "issue", "completed", "status"):
        assert cols[name].role == Role.FEATURE and cols[name].logical_type == LogicalType.DATETIME
    model = fp.manifest.model
    differences = {t.target: t for t in model.transforms if t.kind == "difference"}
    assert differences["issue"].inputs == ["applied"]
    # six rows out of order, fewer than the policy minimum: none (ADR-0031), not signed
    assert differences["issue"].params.get("signed") is None
    assert differences["completed"].inputs == ["issue"]
    [ordering] = model.orderings                                  # status keeps its marginal
    assert ordering.target == "status" and ordering.lower == ["issue"]
    # the pseudonym columns are modeled like any categorical, beside the hidden gap latents
    for name in PSEUDONYMS:
        assert model.marginals[name].kind == "categorical" and name in model.encodings
    assert "issue" not in model.marginals and "status" in model.marginals
    assert fp.manifest.fingerprint_version == "0.5.0"


def test_generated_rows_hold_all_three_properties(fp, source, synthetic):
    real = set(source["contractor_name"].drop_nulls()) | set(
        source["contractor_phone"].drop_nulls())
    # pseudonyms: tokens only, the empty share of the source, a comparable number of levels
    for name in PSEUDONYMS:
        values = set(synthetic[name].drop_nulls().unique())
        assert values and not values & real
        assert abs(synthetic[name].null_count() / N - source[name].null_count() / N) < 0.02
    kept = int((source["contractor_name"].drop_nulls().value_counts()["count"] >= 10).sum())
    stored = set(fp.arrays.get(fp.manifest.model.marginals["contractor_name"].arrays["labels"])
                 .tolist())
    # kept levels only: pooled rows carry fresh stand-ins (ADR-0019), not stored labels
    tokens = len(set(synthetic["contractor_name"].drop_nulls().to_list())
                 & (stored - {"__other__"}))
    assert 0.8 * kept <= tokens <= kept
    # the enforced ordering holds in every row, and so does the difference: the six source
    # rows out of order are fewer than the policy minimum and are not reproduced
    assert float(np.nanmin(_days(synthetic, "status") - _days(synthetic, "issue"))) >= 0
    gap = _days(synthetic, "issue") - _days(synthetic, "applied")
    assert np.mean(gap < 0) == 0
    done = _days(synthetic, "completed") - _days(synthetic, "issue")
    assert float(np.nanmin(done)) >= 0
    assert abs(synthetic["completed"].null_count() / N - 0.18) < 0.02
    assert np.nanmedian(done) == pytest.approx(
        np.nanmedian(_days(source, "completed") - _days(source, "issue")), rel=0.1)
    # the identifier: unique where present, never a source value, the source's empty share
    refs = synthetic["parent_ref"].drop_nulls()
    assert refs.n_unique() == refs.len()
    assert not set(refs) & set(source["parent_ref"].drop_nulls())
    assert abs(synthetic["parent_ref"].null_count() / N - 0.4) < 0.03
    # dependence of the cost on the (pseudonymised) contractor survives the date transforms
    assert _eta(source, "contractor_name", "cost") > 0.4
    assert _eta(synthetic, "contractor_name", "cost") == pytest.approx(
        _eta(source, "contractor_name", "cost"), abs=0.15)


def test_plain_categorical_models_the_same_table_the_same_way(source, synthetic):
    """Pseudonymising changes the labels and nothing else: dates, identifier and cost are
    generated as with ordinary categoricals."""
    plain = Profiler(seed=2, name="permits", overrides={
        c: {"logical_type": "categorical", "role": "feature"} for c in PSEUDONYMS}).fit(source)
    assert [t.model_dump() for t in plain.manifest.model.transforms] == [
        t.model_dump() for t in Profiler(seed=2).fit(source).manifest.model.transforms]
    other = Generator(plain).generate(N, seed=4)
    for name in ("applied", "issue", "completed", "status"):
        assert np.nanmedian(_days(other, name)) == pytest.approx(
            np.nanmedian(_days(synthetic, name)), abs=45)
    assert other["cost"].median() == pytest.approx(synthetic["cost"].median(), rel=0.05)
    assert _eta(other, "contractor_name", "cost") == pytest.approx(
        _eta(synthetic, "contractor_name", "cost"), abs=0.03)
    assert other["parent_ref"].null_count() == synthetic["parent_ref"].null_count()


def test_save_load_round_trip_and_nothing_real_in_the_file(fp, source, synthetic, tmp_path):
    path = fp.save(tmp_path / "permits.dfp")
    real = set(source["contractor_name"].drop_nulls()) | set(
        source["contractor_phone"].drop_nulls()) | set(source["parent_ref"].drop_nulls())
    blob = "\x00".join(_archive_strings(path))
    assert [v for v in real if v in blob] == []
    loaded = Fingerprint.load(path)
    assert loaded.content_hash() == fp.content_hash()
    assert loaded.manifest.model.transforms == fp.manifest.model.transforms
    assert loaded.manifest.model.orderings == fp.manifest.model.orderings
    assert [c.role for c in loaded.manifest.columns] == [c.role for c in fp.manifest.columns]
    assert Generator(loaded).generate(N, seed=4).equals(synthetic)


def test_validation_with_a_real_holdout(fp, synthetic):
    holdout = permits(seed=11, n=4000)
    report = validate(fp, synthetic, holdout=holdout)
    checks = {c.name: c for c in report.structural}
    assert report.structural_passed, [c.message for c in report.structural if not c.passed]
    assert checks["identifiers"].passed            # empty cells where the source had them
    assert all(r.error is None for s in report.sections.values() for r in s.results)
    assert report.header["pseudonymised_columns"] == sorted(PSEUDONYMS)
    sec = report.holdout
    assert sec is not None
    assert any("sorted level-frequency profiles" in n for n in sec.notes)
    by_id = {r.id: r for r in sec.results}
    for name in PSEUDONYMS:
        assert by_id[f"univariate.frequencies:{name}"].passed
        assert by_id[f"univariate.missing_rate:{name}"].passed
    assert not any(r.metric == "bivariate.contingency" and set(r.columns) & set(PSEUDONYMS)
                   for r in sec.results)
    # the date columns are validated on the source columns, as before
    for name in ("issue", "completed", "status"):
        assert f"univariate.ks:{name}" in by_id
    assert by_id["univariate.missing_rate:completed"].passed
    # against the fingerprint itself the pseudonym targets compare tokens with tokens
    calibration = {r.id: r for r in report.calibration.results}
    for name in PSEUDONYMS:
        assert calibration[f"univariate.frequencies:{name}"].passed


def test_confirmed_ordering_with_a_pseudonym_column(source):
    """A confirmed ordering is enforced (no row breaks it) and validates as a hard constraint."""
    fp = Profiler(seed=2, constraints=["issue <= status", "issue <= completed"]).fit(source)
    assert fp.manifest.column("contractor_name").role == Role.PSEUDONYM
    out = Generator(fp).generate(6000, seed=1)
    assert float(np.nanmin(_days(out, "status") - _days(out, "issue"))) >= 0
    assert float(np.nanmin(_days(out, "completed") - _days(out, "issue"))) >= 0
    report = validate(fp, out)
    assert report.structural_passed and not report.hard_violations
    assert len(report.constraints) == 2
    real = set(source["contractor_name"].drop_nulls())
    assert not set(out["contractor_name"].drop_nulls()) & real
