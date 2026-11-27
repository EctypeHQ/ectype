"""The exit codes of ``ectype``, the same for every command (guide page 14):

0 success; 1 a check failed; 2 usage error or a named input file that does not exist;
3 any other error (an input that cannot be read, an output that cannot be written, a library
error, an unexpected internal error); 130 interrupted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ectype.cli import main


@pytest.fixture(scope="module")
def work(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("exit")
    rng = np.random.default_rng(0)
    n = 300
    pl.DataFrame({"a": rng.normal(size=n), "b": rng.integers(0, 5, n),
                  "c": rng.choice(["x", "y"], n)}).write_csv(d / "t.csv")
    assert main(["profile", str(d / "t.csv"), "-o", str(d / "fp.dfp")]) == 0
    (d / "garbage.dfp").write_bytes(b"not a fingerprint")
    (d / "garbage.parquet").write_bytes(b"not parquet")
    (d / "bad.json").write_text("{not json", encoding="utf-8")
    (d / "folder").mkdir()
    (d / "afile").write_text("x", encoding="utf-8")
    return d


def _run(argv, work: Path, capsys) -> tuple[int, str]:
    rc = main([str(work / a) if isinstance(a, Path) else str(a) for a in argv])
    return rc, capsys.readouterr().err


P = Path  # a file name inside the work folder

# a missing input file: exit 2, for every command that names one
MISSING = [
    ["inspect", P("missing.dfp")],
    ["constraints", P("missing.dfp")],
    ["generate", P("missing.dfp"), "--rows", 5, "-o", P("x.csv")],
    ["validate", P("missing.dfp"), P("t.csv")],
    ["validate", P("fp.dfp"), P("missing.csv")],
    ["validate", P("fp.dfp"), P("t.csv"), "--holdout", P("missing.csv")],
    ["compare", P("fp.dfp"), P("missing.dfp")],
    ["calibrate", P("missing.dfp"), "-o", P("o.dfp")],
    ["timeseries", P("missing.dfp"), "-o", P("o.csv")],
    ["mutate", P("missing.dfp"), "-o", P("o.dfp"), "--shift", "a=1"],
    ["mutate", P("fp.dfp"), "-o", P("o.dfp"), "--spec", P("missing.json")],
    ["merge", P("fp.dfp"), P("missing.dfp"), "-o", P("o.dfp")],
    ["author", P("missing.json"), "-o", P("o.dfp")],
    ["profile", P("missing.csv"), "-o", P("o.dfp")],
    ["report", P("missing.dfp"), "-o", P("r.html")],
    ["relational", "profile", "--schema", P("missing.json"), "--table", "t=t.csv",
     "-o", P("o.dfpr")],
    ["relational", "generate", P("missing.dfpr"), "--rows", 1, "-o", P("out")],
    ["relational", "validate", P("missing.dfpr"), "--table", "t=t.csv"],
]

# an input that exists but cannot be read: exit 3
UNREADABLE = [
    ["inspect", P("garbage.dfp")],
    ["inspect", P("folder")],
    ["generate", P("folder"), "--rows", 5, "-o", P("x.csv")],
    ["profile", P("garbage.parquet"), "-o", P("o.dfp")],
    ["profile", P("folder"), "-o", P("o.dfp")],
    ["validate", P("fp.dfp"), P("garbage.parquet")],
    ["validate", P("fp.dfp"), P("t.csv"), "--holdout", P("folder")],
    ["report", P("folder"), "-o", P("r.html")],
    ["author", P("bad.json"), "-o", P("o.dfp")],
    ["mutate", P("fp.dfp"), "-o", P("o.dfp"), "--spec", P("bad.json")],
    ["relational", "generate", P("folder"), "--rows", 1, "-o", P("out")],
]

# an output that cannot be written (its folder is a file): exit 3
UNWRITABLE = [
    ["profile", P("t.csv"), "-o", P("afile/o.dfp")],
    ["generate", P("fp.dfp"), "--rows", 5, "-o", P("afile/o.csv")],
    ["schema", "-o", P("afile/s.json")],
]

# a bad option value, found by the command rather than by the parser: exit 2
BAD_VALUES = [
    ["mutate", P("fp.dfp"), "-o", P("o.dfp"), "--shift", "a=abc"],
    ["mutate", P("fp.dfp"), "-o", P("o.dfp"), "--correlation", "a,b=high"],
    ["merge", P("fp.dfp"), P("fp.dfp"), "-o", P("o.dfp"), "--weights", "a,b"],
    ["generate", P("fp.dfp"), "--rows", 5, "-o", P("x.csv"), "--seed", "-1"],
    ["profile", P("t.csv"), "-o", P("o.dfp"), "--seed", "-1"],
    ["merge", P("fp.dfp"), P("fp.dfp"), "-o", P("o.dfp"), "--seed", "x"],
]


def _id(argv) -> str:
    return " ".join(str(a) for a in argv[:2])


@pytest.mark.parametrize("argv", MISSING, ids=_id)
def test_missing_input_is_a_usage_error(argv, work, capsys, monkeypatch):
    monkeypatch.chdir(work)
    rc, err = _run(argv, work, capsys)
    assert rc == 2, err
    assert "not found" in err and "Traceback" not in err


@pytest.mark.parametrize("argv", UNREADABLE, ids=_id)
def test_unreadable_input_is_exit_3_with_a_plain_message(argv, work, capsys, monkeypatch):
    monkeypatch.chdir(work)
    rc, err = _run(argv, work, capsys)
    assert rc == 3, err
    assert err.count("\n") == 1 and "--debug for a traceback" not in err
    assert "not found" not in err  # a directory exists: it is not "missing"


@pytest.mark.parametrize("argv", UNWRITABLE, ids=_id)
def test_unwritable_output_is_exit_3(argv, work, capsys):
    rc, err = _run(argv, work, capsys)
    assert rc == 3, err
    assert err.count("\n") == 1 and "--debug for a traceback" not in err


@pytest.mark.parametrize("argv", BAD_VALUES, ids=lambda a: " ".join(str(x) for x in a[-2:]))
def test_bad_option_value_is_a_usage_error(argv, work, capsys):
    rc, err = _run(argv, work, capsys)
    assert rc == 2, err
    assert "Traceback" not in err and "ValueError" not in err


def test_library_error_is_exit_3(work, capsys):
    rc, err = _run(["mutate", P("fp.dfp"), "-o", P("o.dfp"), "--shift", "nosuch=1"], work,
                   capsys)
    assert rc == 3 and "ScenarioError" in err


def test_internal_error_is_exit_3_and_points_to_debug(work, capsys, monkeypatch):
    import ectype.cli as cli

    def boom(args):
        raise RuntimeError("something broke")

    parser = cli.build_parser
    monkeypatch.setattr(cli, "build_parser", lambda: _with(parser(), "inspect", boom))
    rc, err = _run(["inspect", P("fp.dfp")], work, capsys)
    assert rc == 3
    assert "RuntimeError: something broke" in err and "--debug" in err


def _with(parser, command, func):
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    sub.choices[command].set_defaults(func=func)
    return parser


def test_success_and_failed_check(work, capsys, monkeypatch):
    import ectype.validation.validator as v

    assert _run(["inspect", P("fp.dfp")], work, capsys)[0] == 0

    class Failed:
        passed = False

        def summary(self) -> str:
            return "summary"

    monkeypatch.setattr(v, "validate", lambda *a, **k: Failed())
    assert _run(["validate", P("fp.dfp"), P("t.csv")], work, capsys)[0] == 1


def test_usage_errors_from_the_parser(work, capsys):
    assert _run([], work, capsys)[0] == 2
    assert _run(["inspect"], work, capsys)[0] == 2
    assert _run(["inspect", P("fp.dfp"), "--format", "xml"], work, capsys)[0] == 2


def test_interrupted_is_130(work, capsys, monkeypatch):
    import ectype.cli as cli

    def interrupt(args):
        raise KeyboardInterrupt

    parser = cli.build_parser
    monkeypatch.setattr(cli, "build_parser", lambda: _with(parser(), "inspect", interrupt))
    assert _run(["inspect", P("fp.dfp")], work, capsys)[0] == 130

