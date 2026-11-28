"""Panel suggestions end to end (ADR-0020): suggest, confirm, fit, generate; an unconfirmed
suggestion changes no output; what the confirmed panel path stores per entity."""

from __future__ import annotations

import datetime as dt
import io
import zipfile

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.cli import main
from ectype.generation.generator import Generator
from ectype.temporal.pipeline import generate_temporal
from ectype.temporal.suggest import TemporalSuggestion

D0 = dt.date(2023, 1, 1)


def _panel(n_stations: int = 40, n_days: int = 120, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_stations):
        level = rng.normal(50, 10)
        start = int(rng.integers(0, 30))
        e = 0.0
        for d in range(start, n_days):
            e = 0.8 * e + rng.normal()
            rows.append((f"STN{s:03d}X", D0 + dt.timedelta(days=d),
                         ["north", "south", "east"][s % 3],
                         level + 4 * np.sin(2 * np.pi * d / 7) + 3 * e,
                         int(rng.poisson(5))))
    return pl.DataFrame(rows, schema=["station", "date", "region", "reading", "count"],
                        orient="row")


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    return _panel()


@pytest.fixture(scope="module")
def flat_fp(panel: pl.DataFrame) -> ectype.Fingerprint:
    return ectype.Profiler(seed=1, joint="gaussian_copula").fit(panel)


def test_suggest_confirm_fit_generate(panel, flat_fp, tmp_path):
    # suggested, not applied
    assert flat_fp.manifest.temporal is None
    sugg = flat_fp.temporal_suggestions
    assert [(s.shape, s.entity_col, s.time_col, s.cadence) for s in sugg[:1]] == [
        ("panel", "station", "date", "1d")]
    # the suggestion survives save and load
    loaded = ectype.load(flat_fp.save(tmp_path / "flat.dfp"))
    assert [s.to_dict() for s in loaded.temporal_suggestions] == [s.to_dict() for s in sugg]
    # confirmed: fit again with the suggestion
    fp = ectype.Profiler(seed=1, joint="gaussian_copula", temporal=sugg[0]).fit(panel)
    sec = fp.manifest.temporal
    assert sec is not None and sec.enabled and sec.model_dump()["kind"] == "panel"
    assert fp.temporal_suggestions == []           # nothing left to suggest
    assert fp.manifest.provenance.config["temporal"] == {"time_col": "date",
                                                          "entity_col": "station"}
    fp = ectype.load(fp.save(tmp_path / "panel.dfp"))
    syn = generate_temporal(fp, mode="resample", count_policy="natural", seed=3)
    assert {"station", "date", "reading", "count"} <= set(syn.columns)
    assert syn["station"].n_unique() == panel["station"].n_unique()
    assert not set(syn["station"].to_list()) & set(panel["station"].to_list())
    # rows of an entity are in time order, one per day, within the fitted window
    assert syn.equals(syn.sort(["station", "date"]))
    assert syn.group_by("station", "date").len()["len"].max() == 1
    assert syn["date"].min() >= panel["date"].min()
    assert syn["date"].max() <= panel["date"].max()
    # lifetimes are drawn: entities do not all span the whole window
    assert syn.group_by("station").len()["len"].n_unique() > 1
    # a row follows the previous one of its entity, as in the source
    def lag1(df: pl.DataFrame) -> float:
        d = df.sort("station", "date").with_columns(
            r=pl.col("reading") - pl.col("reading").mean().over("station"))
        d = d.with_columns(p=pl.col("r").shift(1).over("station")).drop_nulls("p")
        return float(np.corrcoef(d["r"].to_numpy(), d["p"].to_numpy())[0, 1])
    assert lag1(syn) > 0.5 and lag1(panel) > 0.5
    # the flat generator still works on a confirmed fingerprint
    assert Generator(fp).generate(100, seed=1).height == 100


def test_unconfirmed_suggestion_changes_no_output(panel, flat_fp):
    off = ectype.Profiler(seed=1, joint="gaussian_copula", suggest_temporal=False).fit(panel)
    assert off.temporal_suggestions == [] and "temporal" not in off.manifest.diagnostics
    a = Generator(flat_fp).generate(2000, seed=5)
    b = Generator(off).generate(2000, seed=5)
    assert a.equals(b)
    # the two manifests differ only by the suggestion and the switch that turned it off
    ma = flat_fp.manifest.model_dump(mode="json")
    mb = off.manifest.model_dump(mode="json")
    for m in (ma, mb):
        m["diagnostics"].pop("temporal", None)
        m["provenance"].pop("created_at")
        m["provenance"]["config"].pop("suggest_temporal", None)
        m["provenance"].pop("config_hash")
    assert ma == mb


def test_table_without_a_suggestion_keeps_its_fingerprint():
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"a": rng.normal(size=300), "b": rng.choice(list("xyz"), 300),
                       "when": [D0 + dt.timedelta(days=int(d))
                                for d in rng.integers(0, 900, 300)]})
    on = ectype.Profiler(seed=1, joint="gaussian_copula").fit(df)
    off = ectype.Profiler(seed=1, joint="gaussian_copula", suggest_temporal=False).fit(df)
    assert on.temporal_suggestions == []
    assert "temporal" not in on.manifest.diagnostics
    assert "suggest_temporal" not in on.manifest.provenance.config
    assert on.manifest.provenance.config_hash != off.manifest.provenance.config_hash
    a = on.manifest.model_dump(mode="json")
    b = off.manifest.model_dump(mode="json")
    for m in (a, b):
        m["provenance"].pop("created_at")
        m["provenance"].pop("config_hash")
        m["provenance"]["config"].pop("suggest_temporal", None)
    assert a == b


@pytest.mark.parametrize("policy", ["strict", "standard", "research"])
def test_panel_path_stores_no_entity(policy, tmp_path):
    """What the confirmed panel path adds to the fingerprint is pooled over entities: no key
    value, no array with one entry per entity (lifetime quantiles: one per
    ``min_category_support`` entities at most), under each policy."""
    df = _panel(n_stations=60, n_days=90, seed=2)
    pol = ectype.Profiler(policy=policy).policy
    probe = ectype.Profiler(seed=1, policy=policy, joint="gaussian_copula").fit(df)
    assert probe.temporal_suggestions, policy
    fp = ectype.Profiler(seed=1, policy=policy, joint="gaussian_copula",
                         temporal=probe.temporal_suggestions[0]).fit(df)
    def stored_text(f: ectype.Fingerprint, name: str) -> bytes:
        blob = f.save(tmp_path / name).read_bytes()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            return b"".join(z.read(n) for n in z.namelist())

    # no key value is stored that the flat fingerprint of today does not already store (the
    # flat model keeps a key seen min_category_support times as a category label)
    keys = df["station"].unique().to_list()
    flat_text, panel_text = stored_text(probe, "flat.dfp"), stored_text(fp, "panel.dfp")
    in_flat = {k for k in keys if k.encode() in flat_text}
    in_panel = {k for k in keys if k.encode() in panel_text}
    assert in_panel <= in_flat
    n_ent = df["station"].n_unique()
    sec = fp.manifest.temporal.model_dump(mode="json")
    sizes = {name.removeprefix("arrays/"): int(np.asarray(fp.arrays.get(name)).size)
             for name in fp.arrays.as_dict() if name.startswith("arrays/temporal.")}
    assert sizes, "the panel section stores its arrays in the archive"
    n_par = len(sec["entity_effects"]["params"])
    for name, size in sizes.items():
        if name.startswith("temporal.lifetimes."):
            # quantiles over entities: each stands for min_category_support entities
            assert size <= n_ent // pol.min_category_support + 1, (name, size)
        elif name.startswith("temporal.entity_effects.mean"):
            assert size == n_par
        elif name.startswith("temporal.entity_effects.covariance"):
            assert size == n_par * n_par
        else:
            # seasonal coefficients, innovation correlation: pooled over all entities
            assert size <= 64, (name, size)
    assert sec["n_entities"] == n_ent
    # the section itself names no entity
    assert not any(k in repr(sec) for k in keys)


_RANKING = ("better", "recommend", "improv", "should", "more realistic")


def _assert_describes_and_does_not_rank(text: str) -> None:
    """ADR-0020, addendum: a suggestion says what confirming it gives, never that it is better."""
    lines = [ln for ln in text.lower().splitlines() if "panel" in ln or "time-ordered" in ln]
    assert lines
    assert not [w for w in _RANKING for ln in lines if w in ln], text


@pytest.mark.parametrize("entity", ["station", None])
def test_what_for_says_what_confirming_gives(entity):
    s = TemporalSuggestion(id="t_0001", shape="panel" if entity else "series", time_col="date",
                           entity_col=entity, spacing="regular", cadence="1mo",
                           regularity=1.0, n_rows=600, n_entities=51 if entity else None)
    text = s.what_for()
    per = " per entity" if entity else ""
    assert text.startswith(f"For time-ordered output{per}, fit with --temporal time=date")
    assert text.endswith("The table model is unchanged if you do nothing.")
    _assert_describes_and_does_not_rank(s.summary() + " " + text)


def test_cli_suggests_and_confirms(panel, tmp_path, capsys):
    src = tmp_path / "panel.parquet"
    panel.write_parquet(src)
    out = tmp_path / "flat.dfp"
    assert main(["profile", str(src), "-o", str(out), "--seed", "1", "--effort", "fast"]) == 0
    text = capsys.readouterr().out
    assert "suggested (t_0001): looks like a panel" in text
    assert ("For time-ordered output per entity, fit with ectype profile panel.parquet -o "
            "OUT.dfp --temporal time=date,entity=station (then generate with `ectype "
            "timeseries`). The table model is unchanged if you do nothing.") in text
    _assert_describes_and_does_not_rank(text)
    assert main(["inspect", str(out)]) == 0
    text = capsys.readouterr().out
    assert "suggested      : t_0001 looks like a panel" in text
    assert ("For time-ordered output per entity, fit with --temporal time=date,entity=station "
            "(then generate with `ectype timeseries`). The table model is unchanged if you "
            "do nothing.") in text
    _assert_describes_and_does_not_rank(text)
    conf = tmp_path / "panel.dfp"
    assert main(["profile", str(src), "-o", str(conf), "--seed", "1", "--effort", "fast",
                 "--temporal", "time=date,entity=station"]) == 0
    text = capsys.readouterr().out
    assert "temporal model: panel" in text and "suggested (" not in text
    syn = tmp_path / "syn.parquet"
    assert main(["timeseries", str(conf), "-o", str(syn), "--seed", "3", "--periods", "30"]) == 0
    capsys.readouterr()
    gen = pl.read_parquet(syn)
    assert gen["station"].n_unique() == panel["station"].n_unique()
    assert gen.height == 30 * panel["station"].n_unique()
    assert main(["profile", str(src), "-o", str(tmp_path / "quiet.dfp"), "--effort", "fast",
                 "--no-temporal-suggestions"]) == 0
    assert "suggested (" not in capsys.readouterr().out


def test_report_shows_the_suggestion(flat_fp):
    from ectype.reporting import report

    rep = report(flat_fp)
    view = rep.view
    assert [(t.shape, t.entity_col, t.time_col) for t in view.structure.temporal] == [
        ("panel", "station", "date")]
    assert not [u for u in view.all_unread() if "temporal" in u.where]
    html = rep.to_html_string()
    assert "Rows that follow an entity over time" in html
    assert "--temporal time=date,entity=station" in html
    assert "For time-ordered output per entity, profile again with" in html
    assert "The table model is unchanged if you do nothing." in html
    i = html.index("Rows that follow an entity over time")
    _assert_describes_and_does_not_rank(html[i:html.index("</p>", i)])
