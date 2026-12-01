"""The report's adapter (ADR-0016 sections 2 to 4): a fingerprint becomes a plain view.

A fabricated table that exercises every feature the report describes (``report_table.py``) is
fitted once per joint model that fits quickly. Its view must describe everything the
manifest holds, with no unread record, and must never carry a source value the fingerprint
does not hold. Hand-made manifests check the pieces: fallbacks, unknown vocabulary, the
weekday order, the log-scale and point-mass rules and the sign of a pair.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from report_table import FEATURES, fit_feature_table, source_labels

from ectype.fingerprint.core import Fingerprint
from ectype.reporting import view as v
from ectype.reporting.adapter import (
    ATOM_MIN_SHARE,
    KNOWN_KEYS,
    MATRIX_COLUMNS,
    MAX_ATOMS,
    MAX_PAIRS,
    MAX_TEXT,
    _log_scale,
    _monday_first,
    build_view,
    load_view,
    view_from_parts,
)

#: joint models that fit the feature table quickly (each about 20 to 25 s on 4,000 rows)
JOINTS = ("gaussian_copula", "independent", "chain_copula", "gaussian_mixture_copula",
          "vine_copula", "forest_copula")


@pytest.fixture(scope="module", params=JOINTS)
def fp(request) -> Fingerprint:
    return fit_feature_table(request.param)


@pytest.fixture(scope="module")
def gauss() -> Fingerprint:
    return fit_feature_table("gaussian_copula")


def _shares_ok(view: v.ReportView) -> list[str]:
    bad = []
    hists = [(c.name, c.histogram) for c in view.columns if c.histogram is not None]
    hists += [(f"ordering {o.target}", o.gap) for o in view.structure.orderings
              if o.gap is not None]
    for name, h in hists:
        total = sum(h.shares) + sum(a.share for a in h.atoms)
        if not math.isclose(total, 1.0, abs_tol=0.01) or len(h.edges) != len(h.shares) + 1:
            bad.append(f"{name}: histogram adds up to {total}")
    for c in view.columns:
        if c.levels is not None:
            total = sum(b.share for b in c.levels.bars)
            if not math.isclose(total, 1.0, abs_tol=0.01):
                bad.append(f"{c.name}: levels add up to {total}")
    return bad


# -- the fitted feature table -----------------------------------------------------------------


def test_the_feature_table_has_every_feature(gauss):
    m = gauss.manifest
    roles = {c.name: c.role.value for c in m.columns}
    assert roles["shipment_ref"] == "identifier" and roles["site"] == "constant"
    assert roles["customer_phone"] == "pseudonym" and roles["batch_id"] == "reference"
    assert roles["comment"] == "excluded"
    assert set(FEATURES) == set(roles)
    model = m.model
    assert [t.target for t in model.transforms if t.kind == "difference"] == ["shipped_at"]
    assert [o.target for o in model.orderings] == ["final_amount"]
    assert {d.column for d in model.derived} == {"order_weekday", "weight_band"}
    assert "ordered_on" in [c.column for c in model.calendars]
    [group] = model.entities
    assert group.key == "depot" and group.anchor is not None and group.attributes
    assert len(model.sums) == 1 and list(model.references) == ["batch_id"]
    kinds = {k: s.kind for k, s in model.marginals.items()}
    assert kinds["discount"] == "mixed"
    assert {"normal", "gamma"} & set(kinds.values())
    # eight rare products: their count is below the policy minimum, so it is stored as none
    # (ADR-0031); their 24 rows are pooled into __other__ all the same
    assert "product" not in m.disclosure_diagnostics.pooled_categories
    assert "__other__" in gauss.arrays.get(model.marginals["product"].arrays["labels"]).tolist()
    assert sum(c.null_fraction > 0 for c in m.columns) >= 3


def test_the_view_describes_everything_and_reads_all_of_it(fp):
    view = build_view(fp)
    assert view.all_unread() == []
    model = fp.manifest.model
    st = view.structure
    assert len(st.sums) == len(model.sums)
    assert len(st.entities) == len(model.entities)
    assert len(st.references) == len(model.references)
    assert len(st.weekly) == len(model.calendars)
    diffs = [t for t in model.transforms if t.kind == "difference"]
    idents = [t for t in model.transforms if t.kind == "identity"]
    assert len(st.orderings) == len(diffs) + len(model.orderings)
    assert sorted(o.how for o in st.orderings) == sorted(
        ["gap"] * len(diffs) + ["redraw"] * len(model.orderings))
    # (near-copies, ADR-0021: the table's whole-number weight is the kilogram weight rounded on
    # most rows, and the page lists it with the computed columns)
    copies = [t for t in model.transforms if t.kind == "copy"]
    assert len(st.computed) == len(model.derived) + len(idents) + len(copies)
    near = sorted(c.column for c in st.computed if c.family == "near_copy")
    assert near == sorted(t.target for t in copies)
    assert len(st.confirmed) == len(fp.manifest.constraints.confirmed)
    assert st.n_suggested == len(fp.manifest.constraints.suggested)
    assert len(view.columns) == len(fp.manifest.columns)
    group = st.entities[0]
    assert group.n_keys == 80 and [a.anchor for a in group.attributes][-1] is True
    assert all(a.entries is not None for a in group.attributes)
    [ref] = st.references
    assert ref.column == "batch_id" and 1 < (ref.mean_group or 0) < 5
    assert ref.max_group == 5 and 0 < (ref.singletons or 0) < 1
    # every column with a model of its own is drawn
    for c in view.columns:
        if c.handling in ("modeled", "pseudonym", "reference"):
            assert c.histogram is not None or c.levels is not None, c.name
        assert c.handling in v.HANDLINGS
    assert _shares_ok(view) == []
    rel = view.relationships
    assert 0 < len(rel.pairs) <= MAX_PAIRS and rel.n_pairs and rel.n_pairs >= len(rel.pairs)
    assert rel.matrix is not None and 2 <= len(rel.matrix.columns) <= MATRIX_COLUMNS
    assert rel.joint_kind == model.joint.kind
    json.dumps(view.to_dict(), allow_nan=False)


def test_column_handlings(gauss):
    view = build_view(gauss)
    h = {c.name: c.handling for c in view.columns}
    assert h["shipment_ref"] == "identifier" and h["site"] == "constant"
    assert h["customer_phone"] == "pseudonym" and h["batch_id"] == "reference"
    assert h["comment"] == "excluded" and h["shipped_at"] == "offset"
    assert h["order_weekday"] == h["weight_band"] == "computed"
    assert h["temperature"] == h["discount"] == h["pallets"] == "modeled"
    assert view.column("site").constant == "Harbourview"
    ship = view.column("shipped_at")
    assert ship.inputs == ["received_at"] and ship.gap_sign == 1 and ship.chart_of == "gap"
    assert ship.histogram is not None and ship.histogram.axis == "duration"
    assert ship.histogram.unit == "us" and ship.formula == "shipped_at = received_at + gap"
    band = view.column("weight_band")
    assert band.inputs == ["weight_whole"] and band.formula.startswith("step(")
    assert view.column("batch_id").chart_of == "group sizes"
    assert view.column("ordered_on").histogram.axis == "date"
    assert view.column("ordered_on").histogram.scale == "linear"
    assert view.column("customer_phone").personal is True
    assert view.column("customer_phone").stand_in_style
    prio = view.column("priority").levels
    assert prio is not None and prio.ordered and [b.label for b in prio.bars][:4] == \
        ["1", "2", "3", "4"]
    express = view.column("express").levels
    assert express is not None and {b.label for b in express.bars} == {"False", "True"}
    for name in ("temperature", "weight_kg", "product", "express"):
        assert (view.column(name).missing or 0) > 0


def test_the_mixed_marginal_shows_its_atoms_and_heaping(gauss):
    h = build_view(gauss).column("discount").histogram
    assert h is not None and h.n_atoms >= len(h.atoms) > 0
    assert len(h.atoms) <= MAX_ATOMS and all(a.share >= ATOM_MIN_SHARE for a in h.atoms)
    assert h.atoms[0].value == 0.0 and h.atoms[0].share > 0.3
    assert [a.share for a in h.atoms] == sorted((a.share for a in h.atoms), reverse=True)
    assert 5.0 in h.heap_steps
    assert [p for p, _ in h.quantiles] == [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    assert h.clipped is True


def test_structure_details(gauss):
    st = build_view(gauss).structure
    gap = next(o for o in st.orderings if o.how == "gap")
    assert gap.target == "shipped_at" and gap.lower == ["received_at"] and gap.base
    assert gap.gap is not None and gap.source == "confirmed"
    redraw = next(o for o in st.orderings if o.how == "redraw")
    assert redraw.target == "final_amount" and redraw.lower == ["quote"]
    [s] = st.sums
    assert s.total == "pallets" and len(s.parts) == 3 and len(s.mean_shares) == 3
    assert s.exceptions is not None
    week = next(w for w in st.weekly if w.column == "ordered_on")
    assert len(week.weekday_shares) == 7 and week.weekday_shares[5:] == [0.0, 0.0]
    fams = {f.label: f.number for f in st.suggested_families}
    assert sum(fams.values()) == st.n_suggested
    by = {c.column: c for c in st.computed}
    assert by["weight_band"].family == "step" and by["weight_band"].segments == 3
    assert by["order_weekday"].family == "calendar"


def test_nothing_of_the_source_reaches_the_view(gauss):
    view = build_view(gauss)
    blob = json.dumps(view.to_dict(), allow_nan=False)
    labels = source_labels()
    for column, values in labels.items():
        leaked = sorted(x for x in values if x in blob)
        assert leaked == [], f"{column}: {leaked[:5]}"
    phone = view.column("customer_phone").levels
    assert phone is not None and phone.stand_ins is True
    assert view.column("shipment_ref").histogram is None
    assert view.column("comment").levels is None and view.column("comment").histogram is None


def test_pooled_buckets_and_privacy(gauss):
    view = build_view(gauss)
    pooled = gauss.manifest.disclosure_diagnostics.pooled_categories
    assert pooled
    for name, n in pooled.items():
        lv = view.column(name).levels
        assert lv is not None and lv.bars[-1].kind == "pooled" and lv.n_pooled == n
        assert lv.n_levels == sum(b.kind == "level" for b in lv.bars) + sum(
            b.count or 0 for b in lv.bars if b.kind == "rest")
    pv = view.privacy
    assert {p.column: p.handling for p in pv.personal} == {
        "shipment_ref": "identifier", "customer_phone": "pseudonym", "batch_id": "reference"}
    assert {p.column for p in pv.pooled} == set(pooled)
    assert all(p.share is not None and p.share > 0 for p in pv.pooled)
    assert pv.policy == "standard" and pv.tail_clip == [0.005, 0.995]
    o = view.overview
    assert o.name == "parcel-shipments" and o.rows == 4000 and o.columns == 27
    assert o.content_id == gauss.content_hash()[:12] and o.fit_seed == 1
    assert not o.older_format and not o.newer_format and o.reader_format


def test_the_view_is_deterministic(gauss):
    assert build_view(gauss).to_dict() == build_view(gauss).to_dict()


def test_load_view_equals_build_view(gauss, tmp_path):
    path = gauss.save(tmp_path / "f.dfp")
    loaded = Fingerprint.load(path)
    assert load_view(path).to_dict() == build_view(loaded).to_dict()


def test_sealed_targets_are_never_read(gauss, monkeypatch):
    def refuse(self):
        raise AssertionError("the report opened the sealed targets")

    monkeypatch.setattr(Fingerprint, "open_seal", refuse)
    view = build_view(gauss)
    assert view.all_unread() == [] and view.columns


def test_load_warnings_become_unread_records(gauss):
    view = build_view(gauss, load_warnings=["ignoring unknown field(s): model.widgets"])
    [u] = view.all_unread()
    assert u.where == "manifest" and u.what == "fields ignored by the engine while loading"
    assert "model.widgets" in u.reason


def _edit_manifest(src, dst, edit):
    """Rewrite the manifest of a saved fingerprint, with fresh checksums."""
    import hashlib
    import zipfile

    with zipfile.ZipFile(src) as zf:
        files = {n: zf.read(n) for n in zf.namelist() if n != "checksums.sha256"}
    m = json.loads(files["manifest.json"])
    edit(m)
    files["manifest.json"] = json.dumps(m).encode()
    lines = [f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in sorted(files.items())]
    files["checksums.sha256"] = ("\n".join(lines) + "\n").encode()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in sorted(files):
            zf.writestr(n, files[n])
    return dst


def test_a_newer_minor_version_is_reported_with_the_fields_it_ignored(gauss, tmp_path):
    def edit(m):
        m["fingerprint_version"] = "0.9.0"
        m["model"]["widgets"] = {"a": 1}

    dst = _edit_manifest(gauss.save(tmp_path / "a.dfp"), tmp_path / "b.dfp", edit)
    view = load_view(dst)
    assert view.overview.newer_format is True and view.overview.format_version == "0.9.0"
    [u] = view.all_unread()
    assert u.what == "fields ignored by the engine while loading" and "model.widgets" in u.reason


# -- input that is not a manifest -------------------------------------------------------------


@pytest.mark.parametrize("bad", [{}, None, [], {"columns": 3, "model": "x"}, "text", 7,
                                 {"columns": [None, 3, {"name": None}], "model": {"marginals": 5}}])
def test_anything_gives_a_view(bad):
    view = view_from_parts(bad)
    assert isinstance(view, v.ReportView)
    json.dumps(view.to_dict(), allow_nan=False)
    if bad not in ({}, None):
        assert view.all_unread()


def test_unknown_sections_are_listed():
    m = _manifest([_col("x", "continuous")], {"marginals": {"x": _normal()},
                                              "widgets": {"a": 1, "b": 2, "c": 3}})
    m["population"] = {"enabled": True}
    m["extensions"] = {"vendor": {"k": 1}}
    m["provenance"] = {"engine_version": "9", "zz": 1}
    view = view_from_parts(m)
    where = {u.where: u for u in view.all_unread()}
    assert where["model.widgets"].what == "unknown section" and where["model.widgets"].entries == 3
    assert "provenance.zz" in where
    assert view.extra_sections == ["extensions", "population"]


def test_newer_and_older_formats_are_flagged():
    assert view_from_parts({**_manifest([]), "fingerprint_version": "0.9.0"}
                           ).overview.newer_format
    assert view_from_parts({**_manifest([]), "fingerprint_version": "0.2.0"}
                           ).overview.older_format


# -- hand-made manifests ----------------------------------------------------------------------


def _col(name: str, logical_type: str, role: str = "feature", **kw) -> dict:
    return {"name": name, "logical_type": logical_type, "role": role, "physical_dtype": "Float64",
            **kw}


def _normal(mu: float = 10.0, sigma: float = 2.0) -> dict:
    return {"kind": "normal", "params": {"mu": mu, "sigma": sigma}, "arrays": {}}


def _manifest(columns: list[dict], model: dict | None = None, **kw) -> dict:
    return {"fingerprint_version": "0.4.0",
            "dataset": {"name": "made-up", "source_records": 100, "source_columns": len(columns)},
            "columns": columns, "disclosure_policy": {"profile": "standard"},
            "model": model or {}, **kw}


def test_an_unknown_marginal_kind_falls_back_to_its_stored_quantiles():
    lv = np.linspace(0.0, 1.0, 11)
    q = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50.0])
    arrays = {"arrays/l.npy": lv, "arrays/q.npy": q}
    m = _manifest([_col("x", "continuous")], {"marginals": {"x": {
        "kind": "beta_prime", "params": {}, "arrays": {"levels": "arrays/l.npy",
                                                         "quantiles": "arrays/q.npy"}}}})
    view = view_from_parts(m, arrays)
    c = view.column("x")
    assert c.histogram is not None and "stored quantiles" in c.chart_note
    assert math.isclose(sum(c.histogram.shares), 1.0)
    assert c.histogram.quantiles[3] == [0.5, pytest.approx(5.0, abs=0.01)]
    [u] = c.unread
    assert u.where == "model.marginals.x" and u.what == "unknown model kind 'beta_prime'"
    # frequencies, and nothing at all
    m["model"]["marginals"]["x"] = {"kind": "fancy", "arrays": {"labels": "arrays/a.npy",
                                                                "probs": "arrays/p.npy"}}
    view = view_from_parts(m, {"arrays/a.npy": np.array(["a", "b"]),
                               "arrays/p.npy": np.array([0.25, 0.75])})
    assert [b.label for b in view.column("x").levels.bars] == ["b", "a"]
    assert "stored frequencies" in view.column("x").chart_note
    m["model"]["marginals"]["x"] = {"kind": "fancy"}
    c = view_from_parts(m).column("x")
    assert c.histogram is None and c.levels is None and c.chart_note.startswith("No chart")


def test_an_unknown_role_is_carried_and_still_drawn():
    m = _manifest([_col("x", "continuous", role="witness")], {"marginals": {"x": _normal()}})
    c = view_from_parts(m).column("x")
    assert c.handling == "unknown" and c.role == "witness" and c.histogram is not None
    assert [u.what for u in c.unread] == ["unknown role 'witness'"]


def test_an_unknown_logical_type_is_named():
    m = _manifest([_col("x", "quaternion")], {"marginals": {"x": _normal()}})
    c = view_from_parts(m).column("x")
    assert c.logical_type == "quaternion" and c.histogram is not None
    assert [u.what for u in c.unread] == ["unknown logical type 'quaternion'"]


def test_an_unknown_transform_kind_is_named_and_kept():
    m = _manifest([_col("a", "continuous"), _col("b", "continuous"), _col("c", "continuous")],
                  {"marginals": {"a": _normal(), "b": _normal()},
                   "transforms": [{"kind": "ratio", "target": "c", "inputs": ["a", "b"],
                                   "params": {}}]})
    view = view_from_parts(m)
    unread = [(u.where, u.what, u.column) for u in view.all_unread()]
    assert ("model.transforms[0]", "unknown transform kind 'ratio'", "c") in unread
    assert view.column("c").handling == "unknown" and "ratio" in view.column("c").formula
    assert [o.how for o in view.structure.orderings] == ["ratio"]


def test_an_identity_transform_is_a_computed_column():
    m = _manifest([_col("q", "discrete"), _col("p", "continuous"), _col("t", "continuous")],
                  {"marginals": {"q": _normal(), "p": _normal()},
                   "transforms": [{"kind": "identity", "target": "t", "inputs": ["q", "p"],
                                   "params": {"op": "*", "decimals": 2}}]})
    view = view_from_parts(m)
    t = view.column("t")
    assert t.handling == "computed" and t.formula == "t = q * p" and t.inputs == ["q", "p"]
    assert [(c.column, c.family) for c in view.structure.computed] == [("t", "identity")]
    assert view.all_unread() == []


def test_an_unknown_sum_mode_is_named_and_split_parts_are_shares():
    cols = [_col(n, "continuous") for n in ("t", "a", "b", "u", "x", "y")]
    shares = {"kind": "uniform", "params": {"lo": 0.0, "hi": 1.0}, "arrays": {}}
    m = _manifest(cols, {
        "marginals": {"t": _normal(), "u": _normal(), "__share__a": shares},
        "sums": [{"total": "t", "parts": ["a", "b"], "mode": "split", "latents": ["__share__a"]},
                 {"total": "u", "parts": ["x", "y"], "mode": "blend"}]})
    view = view_from_parts(m)
    a, b = view.column("a"), view.column("b")
    assert a.handling == b.handling == "share" and a.inputs == ["t"]
    assert a.chart_of == "share" and a.histogram is not None and a.histogram.axis == "share"
    assert b.histogram is None and b.formula == "b = t - a"
    assert [s.mode for s in view.structure.sums] == ["split", "blend"]
    unread = [(u.where, u.what) for u in view.all_unread()]
    assert ("model.sums[1]", "unknown sum mode 'blend'") in unread


def test_a_sum_mode_total_is_computed_from_its_parts():
    cols = [_col(n, "discrete") for n in ("t", "a", "b")]
    m = _manifest(cols, {"marginals": {"a": _normal(), "b": _normal()},
                         "sums": [{"total": "t", "parts": ["a", "b"], "signs": [1, -1],
                                   "mode": "sum"}]})
    t = view_from_parts(m).column("t")
    assert t.handling == "total" and t.formula == "t = a - b" and t.inputs == ["a", "b"]


def test_weekday_profiles_are_put_monday_first():
    # stored by day number modulo 7: slot 0 is a Thursday (1970-01-01)
    stored = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    assert _monday_first(stored) == [0.5, 0.6, 0.7, 0.1, 0.2, 0.3, 0.4]
    m = _manifest([_col("d", "datetime", datetime_unit="d", is_date=True)],
                  {"calendars": [{"column": "d", "period": 7, "profile": stored}]})
    [w] = view_from_parts(m).structure.weekly
    assert w.weekday_shares == [0.5, 0.6, 0.7, 0.1, 0.2, 0.3, 0.4] and w.period == 7


def test_the_log_scale_rule():
    u = (np.arange(4000) + 0.5) / 4000
    skewed = np.exp(np.sort(np.random.default_rng(0).normal(0, 2.5, 4000)))
    assert _log_scale(skewed, "number") and _log_scale(skewed, "duration")
    assert not _log_scale(skewed, "date")
    assert not _log_scale(np.sort(np.random.default_rng(0).normal(10, 1, 4000)), "number")
    assert not _log_scale(skewed - 1.0, "number")          # not all positive
    del u
    lognormal = {"kind": "lognormal", "params": {"shift": 0.0, "mu": 0.0, "sigma": 2.5}}
    m = _manifest([_col("x", "continuous")], {"marginals": {"x": lognormal}})
    assert view_from_parts(m).column("x").histogram.scale == "log"
    m = _manifest([_col("x", "continuous")], {"marginals": {"x": _normal()}})
    assert view_from_parts(m).column("x").histogram.scale == "linear"


def test_the_point_mass_rule():
    values = np.concatenate([[0.0], np.linspace(1.5, 99.5, 100)])
    probs = np.concatenate([[0.3], np.full(100, 0.007)])
    arrays = {"arrays/v.npy": values, "arrays/p.npy": probs}
    spec = {"kind": "discrete_empirical", "arrays": {"values": "arrays/v.npy",
                                                      "probs": "arrays/p.npy"}}
    m = _manifest([_col("x", "continuous", decimals=1)], {"marginals": {"x": spec}})
    h = view_from_parts(m, arrays).column("x").histogram
    assert h is not None and [a.value for a in h.atoms] == [0.0] and h.n_atoms == 1
    assert h.atoms[0].share == pytest.approx(0.3, abs=0.002)
    assert math.isclose(sum(h.shares) + h.atoms[0].share, 1.0)
    # an integer column with few values is drawn as bars instead
    m = _manifest([_col("x", "discrete", integer_valued=True)], {"marginals": {"x": {
        "kind": "discrete_empirical", "arrays": {"values": "arrays/v.npy",
                                                 "probs": "arrays/p.npy"}}}})
    ints = {"arrays/v.npy": np.array([1.0, 2.0, 3.0]), "arrays/p.npy": np.array([.5, .3, .2])}
    lv = view_from_parts(m, ints).column("x").levels
    assert lv is not None and lv.ordered and [b.label for b in lv.bars] == ["1", "2", "3"]


def test_the_sign_of_a_pair():
    cols = [_col("a", "continuous"), _col("b", "continuous"), _col("c", "continuous")]
    assoc = {"columns": ["a", "b", "c"],
             "matrix": [[1, .6, .4], [.6, 1, .2], [.4, .2, 1]],
             "pairs": [{"columns": ["a", "b"], "measure": "spearman", "strength": 0.6},
                       {"columns": ["a", "c"], "measure": "spearman", "strength": 0.4},
                       {"columns": ["b", "c"], "measure": "cramers_v", "strength": 0.2}],
             "diagnostics": {"n_pairs": 3, "n_candidates": 3, "threshold": 0.05}}
    joint = {"kind": "gaussian_copula", "params": {"columns": ["a", "b"], "shrinkage": 0.01},
             "arrays": {"correlation": "arrays/c.npy"}}
    m = _manifest(cols, {"marginals": {n: _normal() for n in "abc"}, "joint": joint})
    calib = [{"metric": "bivariate.spearman", "columns": ["c", "a"], "value": 0.35}]
    view = view_from_parts(m, {"arrays/c.npy": np.array([[1.0, -0.5], [-0.5, 1.0]])},
                           diagnostics={"associations": assoc}, calibration=calib)
    signs = {(p.a, p.b): p.sign for p in view.relationships.pairs}
    assert signs == {("a", "b"): -1, ("a", "c"): 1, ("b", "c"): 0}
    rel = view.relationships
    assert rel.n_pairs == 3 and rel.threshold == 0.05 and rel.joint_columns == 2
    assert rel.matrix.columns == ["a", "b", "c"] and rel.matrix.values[0][1] == 0.6
    assert [f.label for f in rel.joint_facts] == ["shrinkage"]


def test_a_pair_tied_by_a_structure_says_so():
    cols = [_col(n, "continuous") for n in ("t", "a", "b")]
    assoc = {"columns": ["t", "a", "b"],
             "pairs": [{"columns": ["t", "a"], "measure": "spearman", "strength": 0.9},
                       {"columns": ["a", "b"], "measure": "spearman", "strength": 0.1}]}
    m = _manifest(cols, {"marginals": {n: _normal() for n in "tab"},
                         "sums": [{"total": "t", "parts": ["a"], "mode": "scale"}]})
    view = view_from_parts(m, diagnostics={"associations": assoc})
    assert [p.explained_by for p in view.relationships.pairs] == ["sum", ""]


def test_long_text_is_cut():
    m = _manifest([_col("x", "categorical", notes=["n" * 5000] * 20)],
                  {"derived": [{"column": "x", "expression": "f(" + "y" * 5000 + ")"}]})
    c = view_from_parts(m).column("x")
    assert len(c.formula) == MAX_TEXT and c.formula.endswith("…")
    assert len(c.notes) == 8 and all(len(n) == MAX_TEXT for n in c.notes)


def test_non_finite_numbers_never_reach_the_view():
    m = _manifest([_col("x", "continuous", null_fraction=float("nan"),
                        min_value=float("inf"))], {"marginals": {"x": _normal()}})
    view = view_from_parts(m)
    json.dumps(view.to_dict(), allow_nan=False)
    assert view.column("x").missing is None


def test_known_keys_cover_every_tracked_level():
    assert set(KNOWN_KEYS) == {"manifest", "dataset", "column", "disclosure_policy",
                               "disclosure_diagnostics", "model", "constraints", "provenance",
                               "diagnostics", "container_diagnostics"}


def test_joint_diagnostics_are_read_and_stated():
    """The profiler says why it fitted a joint model and what it limited; the page repeats it."""
    import polars as pl

    import ectype
    from ectype.reporting import render as render_mod
    from ectype.reporting.adapter import view_from_parts

    rng = np.random.default_rng(3)
    df = pl.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600),
                       "c": rng.integers(0, 4, size=600).astype(str)})
    fp = ectype.fit(df, seed=1)
    report = ectype.report(fp)
    assert report.view.all_unread() == []
    rel = report.view.relationships
    assert rel.joint_reason and "effort" in rel.joint_reason
    assert rel.joint_limit is None                      # a three-column table is never limited
    assert "Why this model:" in report.to_html_string()

    diagnostics = dict(fp.diagnostics)
    diagnostics["joint"] = {**diagnostics["joint"], "limits": {
        "limited": True, "note": "to keep the fit within its work budget, the trees of 4 of "
        "the model's 9 columns chose among their best-screened earlier columns"}}
    manifest, arrays = fp.manifest.model_dump(mode="json"), fp.arrays.as_dict()
    view = view_from_parts(manifest, arrays, diagnostics=diagnostics)
    assert view.all_unread() == []
    assert view.relationships.joint_limit.startswith("to keep the fit")
    assert "To keep the fit within its work budget" in render_mod.render(view)

    # a malformed section degrades to an unread record, never to an exception
    diagnostics["joint"] = "not a mapping"
    broken = view_from_parts(manifest, arrays, diagnostics=diagnostics)
    assert broken.relationships.joint_reason is None
    assert any("joint" in u.where for u in broken.all_unread())
