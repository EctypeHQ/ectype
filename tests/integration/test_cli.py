from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ectype import Fingerprint, __version__
from ectype.cli import main, to_yaml
from ectype.fingerprint.schema import SuggestedConstraint

ROOT = Path(__file__).resolve().parents[2]


def _make_df(n: int, seed: int, shift: float = 0.0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    amount = np.round(rng.normal(50 + shift, 10, n), 2)
    null_mask = rng.random(n) < 0.1
    start = dt.date(2024, 1, 1)
    return pl.DataFrame({
        "id": np.arange(1, n + 1),
        "amount": pl.Series(amount).set(pl.Series(null_mask), None),
        "qty": rng.poisson(3, n),
        "cat": rng.choice(["a", "b", "c", "d"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "flag": rng.random(n) < 0.3,
        "day": [start + dt.timedelta(days=int(d)) for d in rng.integers(0, 365, n)],
    })


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("cli")
    _make_df(2000, 1).write_parquet(d / "real.parquet")
    _make_df(2000, 2, shift=25.0).write_csv(d / "shifted.csv")
    return d


@pytest.fixture(scope="module")
def fp_path(data_dir) -> Path:
    out = data_dir / "real.dfp"
    assert main(["profile", str(data_dir / "real.parquet"), "-o", str(out), "--seed", "3",
                 "--name", "retail"]) == 0
    return out


def _run(argv, capsys):
    rc = main([str(a) for a in argv])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


# ---------------------------------------------------------------------------------------------
# basics
# ---------------------------------------------------------------------------------------------


def test_version(capsys):
    rc, out, _ = _run(["--version"], capsys)
    assert rc == 0 and __version__ in out


def test_version_subprocess():
    exe = ROOT / ".venv" / "Scripts" / "python.exe"
    python = str(exe) if exe.exists() else sys.executable
    res = subprocess.run([python, "-m", "ectype.cli", "--version"], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert __version__ in res.stdout


def test_no_command_is_usage_error(capsys):
    rc, _, err = _run([], capsys)
    assert rc == 2 and "usage" in err.lower()


def test_unknown_option_is_usage_error(capsys):
    rc, _, _ = _run(["generate", "x.dfp", "--bogus"], capsys)
    assert rc == 2


@pytest.mark.parametrize("argv,command,suggestion", [
    (["generate", "x.dfp", "--rows", "10", "-o", "x.csv", "--sed", "3"], "generate", "--seed"),
    (["generate", "x.dfp", "--rwos", "10", "-o", "x.csv"], "generate", "--rows"),
    (["profile", "x.csv", "-o", "x.dfp", "--polcy", "strict"], "profile", "--policy"),
    (["relational", "generate", "x.dfpr", "--rows", "1", "-o", "out", "--sed", "2"],
     "relational generate", "--seed"),
])
def test_misspelled_option_names_the_command_and_the_closest_option(argv, command, suggestion,
                                                                    capsys):
    rc, _, err = _run(argv, capsys)
    assert rc == 2
    assert f"usage: ectype {command} " in err
    assert "usage: ectype [-h]" not in err
    assert f"did you mean {suggestion}?" in err


def test_abbreviated_option_still_accepted(fp_path, tmp_path, capsys):
    rc, _, _ = _run(["generate", fp_path, "--row", 5, "-o", tmp_path / "a.csv"], capsys)
    assert rc == 0


def test_stray_argument_names_the_command(capsys):
    rc, _, err = _run(["generate", "x.dfp", "--rows", "1", "-o", "x.csv", "extra"], capsys)
    assert rc == 2 and "usage: ectype generate " in err and "extra" in err


def test_schema_print_and_write(tmp_path, capsys):
    rc, out, _ = _run(["schema"], capsys)
    assert rc == 0
    schema = json.loads(out)
    assert schema["title"].startswith("ectype")
    rc, _, _ = _run(["schema", "-o", tmp_path / "s.json"], capsys)
    assert rc == 0 and json.loads((tmp_path / "s.json").read_text())["$id"] == schema["$id"]


def test_yaml_emitter():
    text = to_yaml({"a": 1, "b": [1, "x y", {"c": None, "d": []}], "e": {}, "f": "yes",
                    "g": "k: v", "h": True, "i": 1.5})
    assert "a: 1\n" in text
    assert "  - \"x y\"" in text or "  - x y" in text
    assert "  - c: null\n    d: []\n" in text
    assert "e: {}" in text and 'f: "yes"' in text and 'g: "k: v"' in text
    assert "h: true" in text and "i: 1.5" in text


# ---------------------------------------------------------------------------------------------
# profile / inspect / constraints
# ---------------------------------------------------------------------------------------------


def test_profile_options(data_dir, tmp_path, capsys):
    out = tmp_path / "opt.dfp"
    rc, stdout, err = _run([
        "profile", data_dir / "real.parquet", "-o", out, "--policy", "strict", "--seed", "7",
        "--sealed-fraction", "0.4", "--override", "qty=discrete", "--constraint", "qty >= 0",
        "--joint", "independent",
    ], capsys)
    assert rc == 0, err
    assert "wrote" in stdout
    fp = Fingerprint.load(out)
    m = fp.manifest
    assert m.disclosure_policy.profile == "strict"
    assert m.dataset.name == "dataset"          # the file's name is not stored by default
    assert "name: dataset (give the fingerprint a name with --name real)" in stdout
    assert m.targets.sealed_fraction == 0.4
    assert m.column("qty").logical_type.value == "discrete"
    assert [c.expression for c in m.constraints.confirmed] == ["qty >= 0"]
    assert m.model.joint is not None and m.model.joint.kind == "independent"


def test_profile_derived(tmp_path, capsys):
    rng = np.random.default_rng(0)
    q = rng.integers(1, 10, 500)
    p = np.round(rng.uniform(1, 5, 500), 2)
    pl.DataFrame({"q": q, "p": p, "total": q * p}).write_csv(tmp_path / "t.csv")
    rc, _, err = _run(["profile", tmp_path / "t.csv", "-o", tmp_path / "t.dfp",
                       "--derived", "total=q * p", "--override", "q=discrete:feature"], capsys)
    assert rc == 0, err
    m = Fingerprint.load(tmp_path / "t.dfp").manifest
    assert [(d.column, d.expression) for d in m.model.derived] == [("total", "q * p")]


def test_profile_errors(data_dir, tmp_path, capsys):
    rc, _, err = _run(["profile", tmp_path / "missing.csv", "-o", tmp_path / "x.dfp"], capsys)
    assert rc == 2 and "not found" in err
    rc, _, err = _run(["profile", data_dir / "real.parquet", "-o", tmp_path / "x.dfp",
                       "--override", "qty=banana"], capsys)
    assert rc == 2 and "banana" in err
    rc, _, _ = _run(["profile", data_dir / "real.parquet", "-o", tmp_path / "x.dfp",
                     "--policy", "lax"], capsys)
    assert rc == 2
    # library error: constraint references an unknown column -> ExpressionError -> 3
    rc, _, err = _run(["profile", data_dir / "real.parquet", "-o", tmp_path / "x.dfp",
                       "--constraint", "nope > 0"], capsys)
    assert rc == 3
    assert err.count("\n") == 1 and "Traceback" not in err and "ExpressionError" in err


def test_debug_reraises(data_dir, tmp_path):
    from ectype.errors import ExpressionError

    with pytest.raises(ExpressionError):
        main(["profile", str(data_dir / "real.parquet"), "-o", str(tmp_path / "x.dfp"),
              "--constraint", "nope > 0", "--debug"])


def test_inspect_formats(fp_path, capsys):
    rc, out, _ = _run(["inspect", fp_path], capsys)
    assert rc == 0 and "Fingerprint: retail" in out and "sealed" in out
    assert "amount" in out and "continuous" in out

    rc, out, _ = _run(["inspect", fp_path, "--format", "json"], capsys)
    assert rc == 0
    data = json.loads(out)
    assert data["dataset"]["name"] == "retail"
    t = data["targets"]
    assert t["n_sealed"] > 0 and t["sealed_families"]
    # only counts/families of sealed targets: no sealed target content anywhere
    fp = Fingerprint.load(fp_path)
    sealed_ids = {x.id for x in fp.open_seal().targets}
    calib_ids = {x.id for x in fp.calibration.targets}
    for sid in sealed_ids - calib_ids:
        assert f'"{sid}"' not in out

    rc, out, _ = _run(["inspect", fp_path, "--format", "yaml"], capsys)
    assert rc == 0 and "dataset:\n  name: retail" in out and "n_sealed:" in out


@pytest.fixture(scope="module")
def jobs_path(tmp_path_factory) -> Path:
    """A table with an ordering (start <= end) and an identity (total = qty * price)."""
    rng = np.random.default_rng(0)
    n = 2000
    days = rng.integers(0, 1000, n)
    dur = np.round(rng.gamma(2.0, 5.0, n)).astype(np.int64)
    qty = rng.poisson(2.5, n) + 1
    price = np.round(rng.gamma(3.0, 8.0, n), 2)
    epoch = np.datetime64("2024-01-01")
    path = tmp_path_factory.mktemp("jobs") / "jobs.parquet"
    pl.DataFrame({
        "start": pl.Series(epoch + days.astype("timedelta64[D]")),
        "end": pl.Series(epoch + (days + dur).astype("timedelta64[D]")),
        "qty": qty, "price": price, "total": np.round(qty * price, 2),
    }).write_parquet(path)
    return path


@pytest.mark.parametrize("mode, expected", [
    (None, [("identity", "total"), ("difference", "end")]),          # the default is auto
    ("auto", [("identity", "total"), ("difference", "end")]),
    ("confirmed", [("difference", "end")]),
    ("off", []),
])
def test_profile_structure(jobs_path, tmp_path, capsys, mode, expected):
    out = tmp_path / "jobs.dfp"
    flag = [] if mode is None else ["--structure", mode]
    rc, _, err = _run(["profile", jobs_path, "-o", out, "--constraint", "start <= end", *flag],
                      capsys)
    assert rc == 0, err
    m = Fingerprint.load(out).manifest
    assert [(t.kind, t.target) for t in m.model.transforms] == expected
    assert m.provenance.config["structure"] == (mode or "auto")
    assert m.diagnostics["structure"]["mode"] == (mode or "auto")


def test_profile_structure_rejects_unknown_mode(jobs_path, tmp_path, capsys):
    rc, _, err = _run(["profile", jobs_path, "-o", tmp_path / "x.dfp", "--structure", "maybe"],
                      capsys)
    assert rc == 2 and "--structure" in err and "auto" in err


def test_inspect_shows_transforms(jobs_path, tmp_path, capsys):
    out = tmp_path / "jobs.dfp"
    assert _run(["profile", jobs_path, "-o", out, "--constraint", "start <= end"],
                capsys)[0] == 0
    rc, text, _ = _run(["inspect", out], capsys)
    assert rc == 0
    marginals = Fingerprint.load(out).manifest.model.marginals
    gap = marginals["__delta__end"].kind          # what stands for `end` in the model
    assert "end" not in marginals and "total" not in marginals
    lines = text.splitlines()
    assert "  transforms     : 1 identity, 1 difference" in lines
    # the column table gives a computed column its effective model, never "-"
    columns = {ln.split()[0]: ln for ln in lines[lines.index("Columns:") + 2:
                                                 lines.index("Transforms:") - 1]}
    assert columns["end"].endswith(f"start + delta ({gap})")
    assert columns["total"].endswith("qty * price")
    assert columns["start"].split()[-1] == marginals["start"].kind
    assert not any(ln.rstrip().endswith(" -") for ln in columns.values())
    # the transforms section: target, kind, base / inputs, and the rule
    section = lines[lines.index("Transforms:") + 1:]
    assert section[0].split() == ["target", "kind", "inputs", "rule"]
    rows = {ln.split()[0]: ln for ln in section[1:3]}
    assert rows["end"].split()[:3] == ["end", "difference", "start"]
    assert f"end = start + delta, delta >= 0 modeled as {gap}" in rows["end"]
    assert "(hidden column __delta__end)" in rows["end"]
    assert rows["total"].split()[:4] == ["total", "identity", "qty,", "price"]
    assert rows["total"].endswith("total = qty * price, rounded to 2 decimals")

    rc, text, _ = _run(["inspect", out, "--format", "json"], capsys)
    data = json.loads(text)
    assert [(t["kind"], t["target"], t["inputs"]) for t in data["model"]["transforms"]] == [
        ("identity", "total", ["qty", "price"]), ("difference", "end", ["start"])]
    rc, text, _ = _run(["inspect", out, "--format", "yaml"], capsys)
    assert rc == 0 and "transforms:" in text and "latent: __delta__end" in text

    # without transforms the summary has no such section (and looks as it always did)
    plain = tmp_path / "plain.dfp"
    assert _run(["profile", jobs_path, "-o", plain, "--constraint", "start <= end",
                 "--structure", "off"], capsys)[0] == 0
    rc, text, _ = _run(["inspect", plain], capsys)
    assert rc == 0 and "Transforms:" not in text and "transforms     :" not in text
    assert "delta" not in text


def test_inspect_transform_on_the_smaller_side(tmp_path, capsys):
    """``start = end - delta`` (the target is the smaller side) reads with a minus."""
    rng = np.random.default_rng(7)
    n = 2000
    end = rng.uniform(50, 150, n)
    start = end - rng.gamma(2.0, 3.0, n)
    start[rng.random(n) < 0.06] = np.nan          # start missing while end is present
    pl.DataFrame({"start": start, "end": end}).with_columns(
        pl.col("start").fill_nan(None)).write_parquet(tmp_path / "t.parquet")
    out = tmp_path / "t.dfp"
    assert _run(["profile", tmp_path / "t.parquet", "-o", out, "--constraint",
                 "start <= end"], capsys)[0] == 0
    rc, text, _ = _run(["inspect", out], capsys)
    assert rc == 0 and "end - delta (" in text
    assert "start = end - delta, delta >= 0 modeled as" in text


def test_scenario_commands_on_transformed_fingerprints(jobs_path, tmp_path, capsys):
    """mutate, merge and calibrate accept fingerprints with structural transforms."""
    fp = tmp_path / "jobs.dfp"
    assert _run(["profile", jobs_path, "-o", fp, "--constraint", "start <= end"], capsys)[0] == 0
    rc, out, err = _run(["mutate", fp, "-o", tmp_path / "later.dfp", "--shift", "end=5"], capsys)
    assert rc == 0, err
    assert "[ok ] shift[end]: requested 5.0" in out
    rc, _, err = _run(["mutate", fp, "-o", tmp_path / "bad.dfp", "--shift", "end=-3"], capsys)
    assert rc == 3 and "ScenarioError" in err and "negative gap" in err
    assert not (tmp_path / "bad.dfp").exists()
    rc, _, err = _run(["mutate", fp, "-o", tmp_path / "bad.dfp", "--mean-multiplier",
                       "total=1.1"], capsys)
    assert rc == 3 and "is derived" in err
    rc, _, err = _run(["merge", fp, tmp_path / "later.dfp", "-o", tmp_path / "mix.dfp",
                       "--weights", "0.5,0.5"], capsys)
    assert rc == 0, err
    mixed = Fingerprint.load(tmp_path / "mix.dfp")
    assert [t.target for t in mixed.manifest.model.transforms] == ["total", "end"]
    rc, text, _ = _run(["inspect", tmp_path / "mix.dfp"], capsys)
    assert rc == 0 and "start + delta (discrete_mixture)" in text
    rc, _, err = _run(["calibrate", fp, "-o", tmp_path / "cal.dfp", "--iterations", "2",
                       "--samples", "2000", "--allow-partial"], capsys)
    assert rc == 0, err
    rc, _, err = _run(["generate", tmp_path / "mix.dfp", "--rows", 500, "-o",
                       tmp_path / "mix.parquet"], capsys)
    assert rc == 0, err
    rows = pl.read_parquet(tmp_path / "mix.parquet")
    assert rows.columns == ["start", "end", "qty", "price", "total"]
    assert (rows["start"] <= rows["end"]).all()


def test_inspect_corrupt_file(tmp_path, capsys):
    bad = tmp_path / "bad.dfp"
    bad.write_bytes(b"not a zip file")
    rc, _, err = _run(["inspect", bad], capsys)
    assert rc == 3 and err.strip() and "Traceback" not in err
    rc, _, err = _run(["inspect", tmp_path / "missing.dfp"], capsys)
    assert rc == 2 and "not found" in err


@pytest.fixture()
def fp_with_suggestions(fp_path, tmp_path) -> Path:
    fp = Fingerprint.load(fp_path)
    fp.manifest.constraints.suggested = [
        SuggestedConstraint(id="c_0001", expression="qty >= 0", family="bound", support=2000,
                            confidence=0.95, confidence_label="high"),
        SuggestedConstraint(id="c_0002", expression="amount >= 0", family="bound",
                            support=1800, confidence=0.9, confidence_label="high"),
    ]
    return fp.save(tmp_path / "sugg.dfp")


def test_constraints_list_and_confirm(fp_with_suggestions, tmp_path, capsys):
    rc, out, _ = _run(["constraints", fp_with_suggestions, "--list"], capsys)
    assert rc == 0 and "c_0001" in out and "Suggested constraints (2)" in out

    # --confirm without -o / --in-place is a usage error
    rc, _, err = _run(["constraints", fp_with_suggestions, "--confirm", "c_0001"], capsys)
    assert rc == 2 and "--in-place" in err

    out_path = tmp_path / "confirmed.dfp"
    rc, out, _ = _run(["constraints", fp_with_suggestions, "--confirm", "c_0001",
                       "-o", out_path, "--list"], capsys)
    assert rc == 0 and "Confirmed constraints (1)" in out
    m = Fingerprint.load(out_path).manifest
    assert [c.id for c in m.constraints.confirmed] == ["c_0001"]
    assert [s.id for s in m.constraints.suggested] == ["c_0002"]
    # the source file is untouched
    src = Fingerprint.load(fp_with_suggestions).manifest
    assert len(src.constraints.suggested) == 2

    rc, _, _ = _run(["constraints", fp_with_suggestions, "--confirm", "c_0002",
                     "--in-place"], capsys)
    assert rc == 0
    m = Fingerprint.load(fp_with_suggestions).manifest
    assert [c.id for c in m.constraints.confirmed] == ["c_0002"]

    # unknown id -> ConstraintError -> 3
    rc, _, err = _run(["constraints", fp_with_suggestions, "--confirm", "zzz",
                       "-o", tmp_path / "z.dfp"], capsys)
    assert rc == 3 and "zzz" in err


# ---------------------------------------------------------------------------------------------
# generate / validate / compare
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".parquet", ".csv", ".arrow"])
def test_generate_formats(fp_path, tmp_path, capsys, suffix):
    out = tmp_path / f"syn{suffix}"
    man = tmp_path / "run.json"
    rc, stdout, err = _run(["generate", fp_path, "--rows", 300, "--seed", 5,
                            "--chunk-size", 128, "-o", out, "--manifest", man], capsys)
    assert rc == 0, err
    from ectype.io import read_table

    df = read_table(out)
    assert df.height == 300
    assert set(df.columns) >= {"amount", "cat", "flag", "day"}
    meta = json.loads(man.read_text())
    assert meta["seed"] == 5 and meta["n_rows"] == 300


def test_generate_deterministic(fp_path, tmp_path, capsys):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    assert _run(["generate", fp_path, "--rows", 200, "--seed", 9, "-o", a], capsys)[0] == 0
    assert _run(["generate", fp_path, "--rows", 200, "--seed", 9, "-o", b], capsys)[0] == 0
    assert pl.read_parquet(a).equals(pl.read_parquet(b))


def test_generate_errors(fp_path, tmp_path, capsys):
    rc, _, err = _run(["generate", fp_path, "--rows", 10, "-o", tmp_path / "x.xlsx"], capsys)
    assert rc == 2 and ".xlsx" in err
    rc, _, _ = _run(["generate", fp_path, "-o", tmp_path / "x.csv"], capsys)  # --rows missing
    assert rc == 2
    rc, _, _ = _run(["generate", fp_path, "--rows", "-1", "-o", tmp_path / "x.csv"], capsys)
    assert rc == 2
    rc, _, _ = _run(["generate", tmp_path / "nope.dfp", "--rows", 1, "-o",
                     tmp_path / "x.csv"], capsys)
    assert rc == 2


class _FakeReport:
    def __init__(self, passed: bool) -> None:
        self.passed = passed

    def summary(self) -> str:
        return "fake summary"

    def to_json(self, path):
        Path(path).write_text("{}")

    def to_html(self, path):
        Path(path).write_text("<html></html>")


@pytest.mark.parametrize("passed,code", [(True, 0), (False, 1)])
def test_validate_exit_codes(fp_path, data_dir, tmp_path, capsys, monkeypatch, passed, code):
    import ectype.validation.validator as v

    monkeypatch.setattr(v, "validate", lambda fp, syn, holdout=None: _FakeReport(passed))
    rc, out, _ = _run(["validate", fp_path, data_dir / "real.parquet",
                       "--json", tmp_path / "r.json"], capsys)
    assert rc == code and "fake summary" in out
    assert (tmp_path / "r.json").exists()


def test_validate_missing_input(fp_path, tmp_path, capsys):
    rc, _, err = _run(["validate", fp_path, tmp_path / "nope.parquet"], capsys)
    assert rc == 2 and "not found" in err


@pytest.mark.parametrize("passed,flag,code", [(False, True, 1), (False, False, 0),
                                              (True, True, 0)])
def test_compare_fail_on_drift(fp_path, capsys, monkeypatch, passed, flag, code):
    import ectype.fingerprint.comparison as c

    monkeypatch.setattr(c, "compare", lambda a, b: _FakeReport(passed))
    argv = ["compare", fp_path, fp_path] + (["--fail-on-drift"] if flag else [])
    rc, out, _ = _run(argv, capsys)
    assert rc == code and "fake summary" in out


class _InconclusiveReport:
    """No drifted target, but some targets could not be compared."""

    drifted = False
    passed = False
    errors = [{"target": "t1", "error": "boom"}]

    def summary(self):
        return "fake summary"


@pytest.mark.parametrize("flag,code", [(True, 1), (False, 0)])
def test_compare_inconclusive_fails_closed(fp_path, capsys, monkeypatch, flag, code):
    import ectype.fingerprint.comparison as c

    monkeypatch.setattr(c, "compare", lambda a, b: _InconclusiveReport())
    argv = ["compare", fp_path, fp_path] + (["--fail-on-drift"] if flag else [])
    rc, out, _ = _run(argv, capsys)
    assert rc == code
    assert "RESULT: INCONCLUSIVE" in out and "RESULT: NO DRIFT" not in out


def test_end_to_end(data_dir, fp_path, tmp_path, capsys):
    # inspect
    rc, out, _ = _run(["inspect", fp_path], capsys)
    assert rc == 0 and "retail" in out
    # generate
    syn = tmp_path / "syn.parquet"
    rc, _, err = _run(["generate", fp_path, "--rows", 2000, "--seed", 42, "-o", syn,
                       "--manifest", tmp_path / "gen.json"], capsys)
    assert rc == 0, err
    # validate (with a real holdout); exit 0 = passed, 1 = failed - both are valid outcomes
    report_json, report_html = tmp_path / "val.json", tmp_path / "val.html"
    holdout = tmp_path / "holdout.csv"
    _make_df(1000, 11).write_csv(holdout)
    rc, out, err = _run(["validate", fp_path, syn, "--holdout", holdout,
                         "--json", report_json, "--html", report_html], capsys)
    assert rc in (0, 1), err
    assert ("RESULT: PASSED" in out) == (rc == 0)
    data = json.loads(report_json.read_text())
    assert data["passed"] == (rc == 0)
    assert report_html.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype")
    # profile a shifted dataset and compare
    shifted = tmp_path / "shifted.dfp"
    rc, _, err = _run(["profile", data_dir / "shifted.csv", "-o", shifted, "--seed", 3],
                      capsys)
    assert rc == 0, err
    rc, out, err = _run(["compare", fp_path, shifted, "--json", tmp_path / "drift.json",
                         "--html", tmp_path / "drift.html"], capsys)
    assert rc == 0, err
    assert "RESULT: DRIFT" in out
    assert json.loads((tmp_path / "drift.json").read_text())
    assert (tmp_path / "drift.html").exists()
    rc, _, _ = _run(["compare", fp_path, shifted, "--fail-on-drift"], capsys)
    assert rc == 1
    rc, out, _ = _run(["compare", fp_path, fp_path, "--fail-on-drift"], capsys)
    assert rc == 0 and "RESULT: NO DRIFT" in out


def test_calibrate_and_timeseries_commands(tmp_path):
    import datetime as _dt

    import numpy as _np
    import polars as _pl

    import ectype as _ts
    from ectype.cli import main as _main

    r = _np.random.default_rng(0)
    df = _pl.DataFrame({"x": r.normal(size=1500), "y": r.gamma(2.0, size=1500)})
    fp_path = _ts.Profiler(constraints=["x <= y"]).fit(df).save(tmp_path / "a.dfp")
    assert _main(["calibrate", str(fp_path), "-o", str(tmp_path / "b.dfp"), "--iterations", "2",
                  "--time-budget", "30", "--allow-partial"]) == 0
    assert (tmp_path / "b.dfp").exists()

    n = 400
    t = _np.arange(n)
    s = _pl.DataFrame({"d": [_dt.date(2023, 1, 1) + _dt.timedelta(days=int(i)) for i in t],
                       "v": 5 + 0.01 * t + _np.sin(2 * _np.pi * t / 7) + r.normal(size=n)})
    tp = _ts.Profiler(temporal="auto").fit(s).save(tmp_path / "t.dfp")
    out = tmp_path / "t.parquet"
    assert _main(["timeseries", str(tp), "-o", str(out), "--start", "2025-01-01",
                  "--periods", "30", "--freq", "1d", "--seed", "1"]) == 0
    assert _pl.read_parquet(out).height == 30


def test_mutate_merge_author_commands(tmp_path):
    import json as _json

    import numpy as _np
    import polars as _pl

    import ectype as _ts
    from ectype.cli import main as _main

    r = _np.random.default_rng(1)
    df = _pl.DataFrame({"income": r.lognormal(10, 0.4, 2000), "age": r.normal(40, 10, 2000),
                        "seg": r.choice(["a", "b"], 2000)})
    a = _ts.Profiler().fit(df).save(tmp_path / "a.dfp")
    assert _main(["mutate", str(a), "-o", str(tmp_path / "m.dfp"),
                  "--mean-multiplier", "income=1.1"]) == 0
    assert _main(["merge", str(a), str(tmp_path / "m.dfp"), "-o", str(tmp_path / "g.dfp"),
                  "--weights", "0.5,0.5"]) == 0
    spec = {"name": "authored",
            "columns": [{"name": "x", "type": "numeric", "dist": "normal", "mean": 0, "sd": 1},
                        {"name": "y", "type": "numeric", "dist": "gamma", "a": 2, "scale": 1}],
            "correlations": [["x", "y", 0.5]],
            "build": {"n_reference": 2000}}
    (tmp_path / "s.json").write_text(_json.dumps(spec))
    assert _main(["author", str(tmp_path / "s.json"), "-o", str(tmp_path / "au.dfp")]) == 0
    assert _ts.load(tmp_path / "au.dfp").manifest.provenance.config.get("mode") == "schema_driven"
    assert _main(["mutate", str(a), "-o", str(tmp_path / "x.dfp")]) == 2


def test_relational_commands(tmp_path):
    import json as _json

    import numpy as _np
    import polars as _pl

    from ectype.cli import main as _main

    r = _np.random.default_rng(3)
    n = 300
    cust = _pl.DataFrame({"customer_id": _np.arange(1, n + 1),
                          "income": r.lognormal(10, 0.3, n),
                          "segment": r.choice(["a", "b"], n)})
    counts = r.poisson(3, n) + 1
    orders = _pl.DataFrame({"order_id": _np.arange(1, counts.sum() + 1),
                            "customer_id": _np.repeat(cust["customer_id"].to_numpy(), counts),
                            "amount": r.gamma(2.0, 50.0, counts.sum())})
    cust.write_parquet(tmp_path / "c.parquet")
    orders.write_parquet(tmp_path / "o.parquet")
    schema = {"tables": {"customers": "customer_id", "orders": "order_id"},
              "relationships": [{"parent": "customers", "parent_key": "customer_id",
                                 "child": "orders", "child_fk": "customer_id"}]}
    (tmp_path / "schema.json").write_text(_json.dumps(schema))
    tables = ["--table", f"customers={tmp_path / 'c.parquet'}",
              "--table", f"orders={tmp_path / 'o.parquet'}"]
    assert _main(["relational", "profile", "--schema", str(tmp_path / "schema.json"), *tables,
                  "-o", str(tmp_path / "shop.dfpr")]) == 0
    assert _main(["relational", "generate", str(tmp_path / "shop.dfpr"), "--rows", "200",
                  "-o", str(tmp_path / "out")]) == 0
    out = ["--table", f"customers={tmp_path / 'out' / 'customers.parquet'}",
           "--table", f"orders={tmp_path / 'out' / 'orders.parquet'}"]
    assert _main(["relational", "validate", str(tmp_path / "shop.dfpr"), *out]) in (0, 1)


def test_mutate_and_calibrate_partial_results_exit_1(tmp_path, capsys):
    """Regression: an unachieved mutation / non-converged calibration exits 1 (output still
    written) unless --allow-partial is passed."""
    import numpy as _np
    import polars as _pl

    import ectype as _ts
    from ectype.cli import main as _main

    r = _np.random.default_rng(0)
    df = _pl.DataFrame({"x": r.gamma(2, 3, 3000), "y": r.normal(size=3000)})
    fp = _ts.Profiler(seed=1, constraints=["x < 12"]).fit(df).save(tmp_path / "fp.dfp")
    # shift is truncated by the hard constraint: not achievable
    assert _main(["mutate", str(fp), "-o", str(tmp_path / "m.dfp"), "--shift", "x=4"]) == 1
    assert (tmp_path / "m.dfp").exists()
    assert "--allow-partial" in capsys.readouterr().err
    assert _main(["mutate", str(fp), "-o", str(tmp_path / "m2.dfp"), "--shift", "x=4",
                  "--allow-partial"]) == 0
    assert _main(["calibrate", str(fp), "-o", str(tmp_path / "c.dfp"), "--iterations", "1",
                  "--samples", "2000"]) == 1
    assert (tmp_path / "c.dfp").exists()
    assert _main(["calibrate", str(fp), "-o", str(tmp_path / "c2.dfp"), "--iterations", "1",
                  "--samples", "2000", "--allow-partial"]) == 0


@pytest.mark.parametrize("joint", ["chain_copula", "forest_copula", "auto"])
def test_profile_accepts_every_builtin_joint(tmp_path, capsys, joint):
    """The model the published results describe must be selectable from the command line."""
    src = tmp_path / "t.parquet"
    _make_df(600, 3).write_parquet(src)
    out = tmp_path / f"{joint}.dfp"
    assert main(["profile", str(src), "-o", str(out), "--joint", joint]) == 0
    capsys.readouterr()
    fp = Fingerprint.load(out)
    kind = fp.manifest.model.joint.kind
    assert kind == joint or joint == "auto"
    syn = tmp_path / "s.parquet"
    assert main(["generate", str(out), "--rows", "200", "--seed", "1", "-o", str(syn)]) == 0
    assert pl.read_parquet(syn).height == 200
