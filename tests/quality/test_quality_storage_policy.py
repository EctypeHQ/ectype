"""Under standard and strict the quality analysis stays with the data: nothing of it is
written to the fingerprint, and what a file shows does not depend on the table's quality
(ADR-0027, section 4). Under research it is stored."""

from __future__ import annotations

import contextlib
import io
import pickle
import zipfile

import numpy as np
import polars as pl
import pytest

import ectype
from ectype.cli import main as cli_main
from ectype.reporting import report

REAL_STORAGE = True


def _clean(n: int = 1500) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    return pl.DataFrame({"id": np.arange(n), "g": rng.choice(["a", "b", "c"], n),
                         "x": np.round(rng.lognormal(3, 0.5, n), 2)})


def _dirty(n: int = 1500) -> pl.DataFrame:
    df = _clean(n).to_pandas()
    df.loc[:299, "g"] = "N/A"                 # 300 missing-value words
    df.loc[300:599, "x"] = -999999.0          # 300 sentinels
    df = pl.from_pandas(df)
    return pl.concat([df, df[:200]])          # 200 duplicate rows


def _shown(fp, path) -> dict[str, str]:
    fp.save(path)
    out = {}
    for cmd in ("inspect", "quality"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            cli_main([cmd, str(path)])
        out[cmd] = buf.getvalue()
    page = report(ectype.load(path)).to_html_string()
    out["report"] = page[page.index('<section id="quality"'):page.index('<section id="columns"')]
    out["inspect"] = out["inspect"][out["inspect"].index("Data quality"):]
    return out


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_nothing_of_the_analysis_is_in_the_file(policy, tmp_path):
    fp = ectype.Profiler(policy=policy, seed=0).fit(_dirty())
    assert fp.quality is not None and not fp.quality.stored       # the owner's view
    assert fp.quality.findings and fp.quality.min_count == 1       # exact counts
    fp.save(tmp_path / "d.dfp")
    with zipfile.ZipFile(tmp_path / "d.dfp") as z:
        names = z.namelist()
        blob = b"".join(z.read(x) for x in names)
    assert not [x for x in names if "quality" in x], names
    for word in (b"disguised_missing", b"duplicate_rows", b"pillars", b"min_count"):
        assert word not in blob
    assert ectype.load(tmp_path / "d.dfp").quality is None
    assert b"disguised_missing" not in pickle.dumps(fp)


@pytest.mark.parametrize("policy", ["standard", "strict"])
def test_what_a_file_shows_does_not_depend_on_the_table(policy, tmp_path):
    clean = _shown(ectype.Profiler(policy=policy, seed=0).fit(_clean()), tmp_path / "c.dfp")
    dirty = _shown(ectype.Profiler(policy=policy, seed=0).fit(_dirty()), tmp_path / "d.dfp")
    assert clean == dirty
    assert "stored only under the research policy" in clean["quality"]
    assert "research" in clean["report"]


def test_under_research_the_record_is_stored(tmp_path):
    fp = ectype.Profiler(policy="research", seed=0).fit(_dirty())
    fp.save(tmp_path / "r.dfp")
    with zipfile.ZipFile(tmp_path / "r.dfp") as z:
        assert "diagnostics/quality.json" in z.namelist()
    back = ectype.load(tmp_path / "r.dfp").quality
    assert back is not None and back.stored
    assert any(f.check == "duplicate_rows" and f.count == 200 for f in back.findings)
