"""The dataset name a fingerprint gets from each entry point."""

from __future__ import annotations

import inspect

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.cli import main
from ectype.profiler import Profiler


@pytest.fixture(scope="module")
def table() -> pl.DataFrame:
    rng = np.random.default_rng(3)
    return pl.DataFrame({"x": rng.normal(size=200), "k": rng.choice(["a", "b"], 200)})


def _name(fp: ectype.Fingerprint) -> str:
    return fp.manifest.dataset.name


def test_fit_documents_a_name_parameter():
    p = inspect.signature(ectype.fit).parameters["name"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default == "dataset"
    assert inspect.signature(Profiler).parameters["name"].default == "dataset"
    assert "name" in (ectype.fit.__doc__ or "")


def test_names_from_each_entry_point(table, tmp_path, capsys):
    # the 0.1.0 default: a fit stores "dataset" unless a name is given, from a path too
    path = tmp_path / "orders.csv"
    table.write_csv(path)
    opts = {"suggest_constraints": False, "max_pairs": 0}
    assert _name(ectype.fit(table, **opts)) == "dataset"
    assert _name(ectype.fit(table, name="accounts", **opts)) == "accounts"
    assert _name(ectype.fit(path, **opts)) == "dataset"
    assert _name(ectype.fit(str(path), **opts)) == "dataset"
    assert _name(ectype.fit(path, name="other", **opts)) == "other"
    assert _name(Profiler(**opts).fit(table)) == "dataset"
    assert _name(Profiler(name="n", **opts).fit(path)) == "n"
    assert _name(Profiler(**opts).fit(path)) == "dataset"
    out = tmp_path / "cli.dfp"
    capsys.readouterr()
    assert main(["profile", str(path), "-o", str(out)]) == 0
    assert _name(ectype.load(str(out))) == "dataset"
    # the file's stem is suggested on the terminal only
    printed = capsys.readouterr().out
    assert "  name: dataset (give the fingerprint a name with --name orders)" in printed
    named = tmp_path / "named.dfp"
    assert main(["profile", str(path), "-o", str(named), "--name", "q4"]) == 0
    assert _name(ectype.load(str(named))) == "q4"
    assert "give the fingerprint a name" not in capsys.readouterr().out
    assert main(["inspect", str(out)]) == 0
    assert "Fingerprint: dataset" in capsys.readouterr().out


def _saved_bytes(path) -> list[bytes]:
    """The saved file and every member of it, decompressed."""
    import zipfile

    out = [path.read_bytes()]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            out += [name.encode("utf-8"), z.read(name)]
    return out


@pytest.mark.parametrize("entry", ["python", "cli"])
def test_a_default_fit_does_not_store_the_file_name(table, tmp_path, entry):
    stem = "acme_client_qz7_ledger"
    path = tmp_path / f"{stem}.parquet"
    table.write_parquet(path)
    saved = tmp_path / "out.dfp"
    if entry == "python":
        ectype.fit(path, suggest_constraints=False, max_pairs=0).save(saved)
    else:
        assert main(["profile", str(path), "-o", str(saved)]) == 0
    needles = (stem.encode("utf-8"), stem.encode("utf-32-le"))
    assert not [n for b in _saved_bytes(saved) for n in needles if n in b]
