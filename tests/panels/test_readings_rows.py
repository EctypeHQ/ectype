"""ADR-0031, panel stage merged forward (0.3.2): the open readings of ``temporal/``.

Each place is proved as the detectors' decision says: the plant against its control, under
``standard`` and ``strict``, ``k = 1`` and ``m - 1``, by stored content and by generated
rows; a counter-test where at least ``m`` rows (``2 m``) do change the decision. Fabricated
tables only.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import re

import numpy as np
import polars as pl
import pytest
from floor_events import EV_ENTITY, EV_TIME, event_table
from section_view import rows_policy

import ectype

pytestmark = pytest.mark.slow

M = {"standard": 10, "strict": 20}
POLICY_NAMES = ("standard", "strict")
_HASH = re.compile(r"-[0-9a-f]{12}\.npy")


def _section(fp: ectype.Fingerprint) -> tuple[str, dict[str, bytes]]:
    sec = json.dumps(fp.manifest.temporal.model_dump(mode="json"), sort_keys=True)
    arrays = {_HASH.sub(".npy", n): np.asarray(fp.arrays.get(n)).tobytes()
              for n in fp.arrays.as_dict() if n.startswith("arrays/temporal.")}
    return _HASH.sub(".npy", sec), arrays


def _fit(df: pl.DataFrame, policy: str, temporal: dict | None = None,
         suggest: bool = False) -> ectype.Fingerprint:
    return ectype.Profiler(policy=rows_policy(policy), seed=0, effort="fast", suggest_temporal=suggest,
                           quality="off", temporal=temporal).fit(df)


# ---- events: tied timestamps are spread by a width read by rank --------------------------------

OPT_EV = {"time_col": EV_TIME, "entity_col": EV_ENTITY, "value_cols": ["kind", "amount"]}


@functools.cache
def _ties_base() -> pl.DataFrame:
    """The event table with 40 tied events (a copy of the 3rd event of the first 40
    customers), so that the fit spreads ties."""
    df = event_table()
    ents = df[EV_ENTITY].unique().sort().to_list()[:40]
    third = (df.filter(pl.col(EV_ENTITY).is_in(ents)).group_by(EV_ENTITY, maintain_order=True)
             .agg(pl.all().slice(2, 1)).explode(pl.all().exclude(EV_ENTITY)))
    return pl.concat([df, third.select(df.columns)]).sort(EV_ENTITY, EV_TIME)


def _close_pairs(k: int, gap_us: int) -> pl.DataFrame:
    """``k`` customers (the last ones) get one more event ``gap_us`` after their 5th."""
    df = _ties_base()
    ents = df[EV_ENTITY].unique().sort().to_list()[-k:]
    fifth = (df.filter(pl.col(EV_ENTITY).is_in(ents)).group_by(EV_ENTITY, maintain_order=True)
             .agg(pl.all().slice(4, 1)).explode(pl.all().exclude(EV_ENTITY)))
    fifth = fifth.select(df.columns).with_columns(
        pl.col(EV_TIME) + pl.duration(microseconds=gap_us))
    return pl.concat([df, fifth]).sort(EV_ENTITY, EV_TIME)


@functools.cache
def _pair_fit(k: int, close: bool, policy: str) -> ectype.Fingerprint:
    gap = 1_000 if close else 4_000
    return _fit(_close_pairs(k, gap), policy, OPT_EV)


def _gen(fp: ectype.Fingerprint) -> list[str]:
    return [ectype.generate_temporal(fp, seed=s, mode="resample", count_policy="natural")
            .write_csv() for s in range(3)]


#: the event process's gamma fit reads the gap values of the pairs (not by rank): under
#: ``standard`` nine pairs 1 ms apart against 4 ms move its shape 0.793609 against 0.795984,
#: its scale 1.26007 against 1.25631 and its AIC 6198.9 against 6202.17; under ``strict`` the
#: section is equal
_GAPS_READ_BY_VALUE = pytest.mark.xfail(
    strict=True, reason="the event process's gamma fit reads the values of the m - 1 smallest "
    "and largest gaps, not their ranks (shape 0.793609 against 0.795984 with 9 pairs under "
    "standard); open in 0.3.2, see ADR-0031, 'Open places'")


@pytest.mark.parametrize(("kind", "policy"), [
    pytest.param(kind, policy, id=f"{kind}-{policy}",
                 marks=[_GAPS_READ_BY_VALUE] if (kind, policy) == ("m-1", "standard") else [])
    for policy in POLICY_NAMES for kind in ("one", "m-1")])
def test_a_close_pair_of_events_sets_no_spread_of_tied_times(policy, kind):
    """``k`` < ``m`` pairs of events 1 ms apart against the same pairs 4 ms apart (the
    smallest gap the other events hold is 51 s; both are among the ``m - 1`` smallest gaps
    after the ties are spread, which enter by rank): the spread of tied timestamps is read
    from the ``m``-th smallest positive gap (by rank), so the section and the generated rows
    are equal. On ``16dfa23`` the closest pair set the spread (half its gap)."""
    k = {"one": 1, "m-1": M[policy] - 1}[kind]
    plant, ctl = _pair_fit(k, True, policy), _pair_fit(k, False, policy)
    assert _section(plant) == _section(ctl)
    assert _gen(plant) == _gen(ctl)


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_the_minimum_of_close_pairs_sets_the_spread(policy):
    """Counter-test: ``2 m`` close pairs hold the ``m``-th smallest gap, and the section
    differs from that of the pairs 4 ms apart."""
    k = 2 * M[policy]
    assert _section(_pair_fit(k, True, policy)) != _section(_pair_fit(k, False, policy))


# ---- suggestions and detection: distinct counts by R4 ------------------------------------------


def _key_edge(k: int, new_keys: bool) -> pl.DataFrame:
    """40 shops of 4 weekly rows and 20 of 1 row (180 rows, 60 keys: n // 3; the median
    rows per key, 4, away from its own limit); ``k`` more rows: shops of their own
    (``new_keys``) or a second week of one-row shops (control)."""
    rng = np.random.default_rng(7)
    rows = []
    start = dt.date(2024, 1, 1)
    for s in range(60):
        n = 4 if s < 40 else 1
        v = rng.lognormal(6, 0.5) * np.exp(np.cumsum(rng.normal(0, 0.1, n)))
        rows += [(f"S{s:03d}", start + dt.timedelta(weeks=w), float(round(v[w], 2)))
                 for w in range(n)]
    for j in range(k):
        rows.append((f"N{j:03d}", start, float(round(rng.lognormal(6, 0.5), 2))) if new_keys
                    else (f"S{40 + j:03d}", start + dt.timedelta(weeks=1),
                          float(round(rng.lognormal(6, 0.5), 2))))
    return pl.DataFrame(rows, schema=["shop", "week", "sales"], orient="row")


def _decided(fp: ectype.Fingerprint) -> dict:
    """What a suggestion decides: the pairs suggested and the pairs not selected (with the
    first words of their reason)."""
    d = fp.manifest.model_dump(mode="json").get("diagnostics", {}).get("temporal") or {}
    return {"suggested": [(s.get("time_col"), s.get("entity_col"), s.get("shape"))
                          for s in d.get("suggested", [])],
            "not_selected": [(s.get("time_col"), s.get("entity_col"),
                              " ".join(str(s.get("reason", "")).split()[:3]))
                             for s in d.get("not_selected", [])]}


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "m-1"])
def test_keys_of_fewer_rows_than_the_minimum_refuse_no_entity_key(policy, kind):
    """``k`` < ``m`` rows with keys of their own at the limit ``n // 3``: the key is still
    tried (R4: the limit refuses only when the distinct count is above it with ``m - 1`` rows
    taken away), by the suggestion and by detection, as in the control. On ``c690e9e`` one
    such row removed the stored panel suggestion."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.temporal.detect import _entity_candidates
    from ectype.temporal.suggest import _key_candidates

    k = {"one": 1, "m-1": M[policy] - 1}[kind]
    plant, ctl = _key_edge(k, True), _key_edge(k, False)
    pol = resolve_policy(policy)
    assert _key_candidates(plant, {}, {"week"}, pol) == _key_candidates(ctl, {}, {"week"}, pol)
    assert _entity_candidates(plant, {"week"}, pol) == _entity_candidates(ctl, {"week"}, pol)
    assert _decided(_fit(plant, policy, suggest=True)) == _decided(
        _fit(ctl, policy, suggest=True))


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_keys_of_the_minimum_of_rows_refuse_the_key(policy):
    """Counter-test: ``2 m`` rows with keys of their own put the key above ``n // 3``."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.temporal.detect import _entity_candidates
    from ectype.temporal.suggest import _key_candidates

    pol = resolve_policy(policy)
    plant = _key_edge(2 * M[policy], True)
    assert _key_candidates(plant, {}, {"week"}, pol) == []
    assert _entity_candidates(plant, {"week"}, pol) == []


def _grade64(k: int, new: bool) -> pl.DataFrame:
    """The floor panel with a label ``grade`` of 64 values; ``k`` rows with labels of their
    own (``new``) or with an existing label (control)."""
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel().with_row_index("__i")
    lab = [f"G{(i // 7) % 64:02d}" for i in range(df.height)]
    for j in range(k):
        lab[j * 53] = f"N{j:02d}" if new else lab[j * 53 + 1]
    return df.with_columns(pl.Series("grade", lab)).drop("__i").sort(ENTITY, TIME)


def _reasons(fp: ectype.Fingerprint) -> list:
    d = fp.manifest.model_dump(mode="json")["diagnostics"].get("temporal") or {}
    return [s.get("reasons") for s in d.get("suggested", [])]


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "m-1"])
def test_labels_of_fewer_rows_than_the_minimum_keep_a_column_in_the_tests(policy, kind):
    """``k`` < ``m`` rows with labels of their own beside 64 labels: the column stays among
    the shuffle tests' values (R4), so the stored suggestion decides and reads as in the
    control (on ``c690e9e`` one such row took the column out and changed the reasons)."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.temporal.suggest import _value_columns

    k = {"one": 1, "m-1": M[policy] - 1}[kind]
    fp_p = _fit(_grade64(k, True), policy, suggest=True)
    fp_c = _fit(_grade64(k, False), policy, suggest=True)
    pol = resolve_policy(policy)
    skip = {"week", "shop"}
    assert (_value_columns(list(fp_p.manifest.columns), _grade64(k, True), skip, pol)
            == _value_columns(list(fp_c.manifest.columns), _grade64(k, False), skip, pol))
    assert _decided(fp_p) == _decided(fp_c)
    assert _reasons(fp_p) == _reasons(fp_c)


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_labels_of_the_minimum_of_rows_take_a_column_out_of_the_tests(policy):
    """Counter-test: ``2 m`` rows with labels of their own: 64 + 2 m labels stay above 64."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.temporal.suggest import _value_columns

    k = 2 * M[policy]
    fp = _fit(_grade64(k, True), policy)
    _, cat = _value_columns(list(fp.manifest.columns), _grade64(k, True), {"week", "shop"},
                            resolve_policy(policy))
    assert "grade" not in cat


# ---- a column constant within each entity: R1 with the support side ----------------------------


def _with_lat(k: int) -> pl.DataFrame:
    """The floor panel with ``lat`` constant per shop; ``k`` rows of the first shop with a
    second value."""
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel()
    ents = df[ENTITY].unique().sort().to_list()
    lat = pl.DataFrame({ENTITY: ents, "lat": [40.0 + 0.1 * i for i in range(len(ents))]})
    df = df.join(lat, on=ENTITY).sort(ENTITY, TIME)
    r = pl.col(TIME).rank("dense").over(ENTITY)
    return df.with_columns(pl.when((pl.col(ENTITY) == ents[0]) & (r <= k)).then(pl.lit(99.0))
                           .otherwise(pl.col("lat")).alias("lat"))


OPT_AUTO = {"time_col": "week", "entity_col": "shop"}


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "m-1"])
def test_fewer_rows_than_the_minimum_keep_a_column_constant_within_entities(policy, kind):
    """``k`` < ``m`` rows of one shop with a second ``lat``: the column is still constant
    within the entities and stays out of the panel's value columns; the section is the
    control's, byte for byte (on ``c690e9e`` one row made ``lat`` a value column)."""
    k = {"one": 1, "m-1": M[policy] - 1}[kind]
    plant, ctl = _fit(_with_lat(k), policy, OPT_AUTO), _fit(_with_lat(0), policy, OPT_AUTO)
    assert "lat" not in plant.manifest.temporal.model_dump(mode="json")["value_cols"]
    assert _section(plant) == _section(ctl)


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_the_minimum_of_rows_with_a_second_value_make_a_value_column(policy):
    """Counter-test: ``2 m`` rows with a second ``lat`` put it among the value columns."""
    fp = _fit(_with_lat(2 * M[policy]), policy, OPT_AUTO)
    assert "lat" in fp.manifest.temporal.model_dump(mode="json")["value_cols"]


@pytest.mark.parametrize("policy", POLICY_NAMES)
def test_a_constant_held_by_fewer_rows_than_the_minimum_is_decided_as_before(policy):
    """The support side: where the rows that hold the constant are fewer than ``m`` too
    (``lat`` on 5 rows, one of them a second value), the decision is the raw one (not
    constant), as at ``c64073c``; with the second value gone it is constant."""
    from ectype.fingerprint.disclosure import resolve_policy
    from ectype.temporal.pipeline import _constant_within

    pol = resolve_policy(policy)
    df = pl.DataFrame({"shop": ["a", "a", "a", "b", "b", "c"],
                       "lat": [1.0, 1.0, 2.0, 3.0, 3.0, None]})
    assert _constant_within(df, "shop", ["lat"], pol) == set()
    assert _constant_within(df.with_columns(pl.col("lat").replace(2.0, 1.0)), "shop", ["lat"],
                            pol) == {"lat"}


# ---- the variance estimate: entities with 8 periods counted (long_ok) ----------------------------


def _sparse_margin(n_ent: int, n_steps: int, obs: int) -> pl.DataFrame:
    """A floor panel with ``margin`` observed on the first ``obs`` weeks of each shop only."""
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel(n_ent=n_ent, n_steps=n_steps)
    r = pl.col(TIME).rank("dense").over(ENTITY)
    return df.with_columns(pl.when(r <= obs).then(pl.col("margin")).otherwise(None)
                           .alias("margin")).sort(ENTITY, TIME)


def _short_shops(df: pl.DataFrame, k: int, rows: int, margin_obs: int | None) -> pl.DataFrame:
    """``k`` shops of ``rows`` weeks in the middle, ``margin`` on ``margin_obs`` of them."""
    from floor_tables import ENTITY, TIME, floor_panel
    weeks = df[TIME].unique().sort().to_list()
    w0 = len(weeks) // 2 - rows // 2
    src = floor_panel(n_ent=k, n_steps=len(weeks), seed=5)
    out = []
    for j, (_, g) in enumerate(src.group_by(ENTITY, maintain_order=True)):
        g = g.sort(TIME).slice(w0, rows).with_columns(pl.lit(f"Y{j:03d}").alias(ENTITY))
        if margin_obs is not None:
            g = g.with_columns(pl.when(pl.int_range(pl.len()) < margin_obs)
                               .then(pl.col("margin")).otherwise(None).alias("margin"))
        out.append(g.select(df.columns))
    return pl.concat([df, *out]).sort(ENTITY, TIME)


def _outcome(df: pl.DataFrame, policy: str) -> str:
    from floor_tables import option
    try:
        _fit(df, policy, option())
    except Exception as e:  # noqa: BLE001 - the outcome is what is compared
        return type(e).__name__
    return "fits"


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("kind", ["one", "m-1"])
def test_short_entities_with_eight_periods_make_no_fit_exist(policy, kind):
    """30 shops whose ``margin`` is observed on 7 weeks each (no entity has 8 periods in
    every series): the fit is refused. ``k`` < ``m`` short shops of ``m - 1`` full weeks
    (plant) and the same shops with ``margin`` on 7 weeks (control) are refused alike: an
    entity with fewer than ``m`` rows is not counted for the variance estimate. On
    ``c690e9e`` one such shop made the fit exist."""
    m = M[policy]
    k = {"one": 1, "m-1": m - 1}[kind]
    base = _sparse_margin(30, 2 * m + 4, 7)
    assert _outcome(_short_shops(base, k, m - 1, None), policy) == _outcome(
        _short_shops(base, k, m - 1, 7), policy)


# ---- the slopes of the time effects: an entity of fewer than m rows gets none ------------------


def _sloped_short_shops(k: int, rows: int) -> pl.DataFrame:
    from floor_tables import ENTITY, TIME, floor_panel
    df = floor_panel()
    weeks = df[TIME].unique().sort().to_list()
    w0 = len(weeks) // 2 - rows // 2
    src = floor_panel(n_ent=k, n_steps=len(weeks), seed=5)
    out = []
    for j, (_, g) in enumerate(src.group_by(ENTITY, maintain_order=True)):
        g = g.sort(TIME).slice(w0, rows).with_columns(pl.lit(f"Y{j:03d}").alias(ENTITY))
        g = g.with_columns((pl.col("sales") * (1.0 + 0.05 * pl.int_range(pl.len())))
                           .round(2).alias("sales"))
        out.append(g.select(df.columns))
    return pl.concat([df, *out]).sort(ENTITY, TIME)


@pytest.mark.parametrize("policy", POLICY_NAMES)
@pytest.mark.parametrize("rows", ["8", "m-1"])
def test_an_entity_of_fewer_rows_than_the_minimum_gets_no_slope_in_the_time_effects(
        policy, rows, monkeypatch):
    """``m - 1`` shops of 8 (``m - 1``) weeks with a steep slope beside the 79 floor shops:
    a slope of its own is a stored quantity of one entity, so an entity with fewer than ``m``
    rows gets none in the time effects (the per-entity minimum is the larger of 8 and ``m``;
    8 under ``research``). The section equals that of the fit whose time effects are given
    that minimum explicitly; on ``c690e9e`` the short shops had slopes of their own."""
    from floor_tables import option

    import ectype.temporal.panel as P

    m = M[policy]
    n = {"8": 8, "m-1": m - 1}[rows]
    df = _sloped_short_shops(m - 1, n)
    got = _section(_fit(df, policy, option()))
    orig = P._time_effects

    def at_least_m(y, iters=50, min_slope_rows=8, policy=None):
        return orig(y, iters, max(min_slope_rows, m), policy)

    monkeypatch.setattr(P, "_time_effects", at_least_m)
    assert got == _section(_fit(df, policy, option()))
