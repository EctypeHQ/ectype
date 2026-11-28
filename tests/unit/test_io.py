from __future__ import annotations

import datetime as dt

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from polars.testing import assert_frame_equal

from ectype.io import infer_format, read_table, to_pandas, write_table


@pytest.fixture
def df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "i": [1, 2, None],
            "x": [0.5, None, 2.25],
            "s": ["a", "b", None],
            "b": [True, False, None],
            "d": [dt.date(2020, 1, 1), dt.date(2021, 6, 30), None],
            "t": [dt.datetime(2020, 1, 1, 12, 30), None, dt.datetime(1999, 12, 31, 23, 59, 59)],
        }
    )


# --- in-memory sources -------------------------------------------------------------------------


def test_polars_dataframe_passthrough(df):
    assert_frame_equal(read_table(df), df)


def test_lazyframe_collected(df):
    assert_frame_equal(read_table(df.lazy()), df)


def test_series_becomes_frame(df):
    out = read_table(df["x"])
    assert out.columns == ["x"]


def test_column_selection_orders_columns(df):
    out = read_table(df, columns=["s", "i"])
    assert out.columns == ["s", "i"]
    assert read_table(df.lazy(), columns="x").columns == ["x"]


def test_missing_column_clear_error(df):
    with pytest.raises(ValueError, match="nope"):
        read_table(df, columns=["i", "nope"])
    with pytest.raises(ValueError, match="nope"):
        read_table(df.lazy(), columns=["nope"])


def test_pandas_dataframe(df):
    pdf = df.to_pandas()
    out = read_table(pdf)
    assert out.columns == df.columns
    assert out["s"].to_list() == ["a", "b", None]
    assert out["d"].dtype in (pl.Date, pl.Datetime("ns"), pl.Datetime("us"), pl.Datetime("ms"))
    assert read_table(pdf, columns=["x"]).columns == ["x"]


def test_pandas_named_index_kept_unnamed_dropped():
    pdf = pd.DataFrame({"v": [1, 2]}, index=pd.Index(["p", "q"], name="key"))
    assert read_table(pdf).columns == ["key", "v"]
    pdf2 = pd.DataFrame({"v": [1, 2]}, index=[10, 20])
    assert read_table(pdf2).columns == ["v"]


def test_pandas_non_string_column_names():
    out = read_table(pd.DataFrame({0: [1], 1: [2]}))
    assert out.columns == ["0", "1"]


def test_pyarrow_table(df):
    tbl = df.to_arrow()
    assert_frame_equal(read_table(tbl), df)
    assert read_table(tbl, columns=["t"]).columns == ["t"]
    batch = tbl.to_batches()[0]
    assert read_table(batch).shape == df.shape
    assert isinstance(pa.table({"a": [1]}), pa.Table)


@pytest.mark.parametrize("bad", [42, [1, 2], {"a": [1]}, object()])
def test_unsupported_source(bad):
    with pytest.raises(TypeError, match="unsupported table source"):
        read_table(bad)


# --- files ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("ext", [".parquet", ".arrow", ".feather", ".ipc"])
def test_binary_roundtrip_exact(df, tmp_path, ext):
    p = write_table(df, tmp_path / f"t{ext}")
    assert p.exists()
    assert_frame_equal(read_table(p), df)
    assert_frame_equal(read_table(str(p), columns=["b", "d"]), df.select("b", "d"))


@pytest.mark.parametrize("ext", [".json", ".ndjson", ".jsonl"])
def test_json_roundtrip(df, tmp_path, ext):
    simple = df.select("i", "x", "s", "b")
    p = write_table(simple, tmp_path / f"t{ext}")
    assert_frame_equal(read_table(p), simple)
    assert read_table(p, columns=["s"]).columns == ["s"]


def test_csv_roundtrip_parses_dates(df, tmp_path):
    p = write_table(df, tmp_path / "t.csv")
    out = read_table(p)
    assert out["d"].dtype == pl.Date
    assert isinstance(out["t"].dtype, pl.Datetime)
    assert out["d"].to_list() == df["d"].to_list()
    assert out["t"].to_list() == df["t"].to_list()
    assert out["i"].to_list() == [1, 2, None]
    assert out["s"].to_list() == ["a", "b", None]


def test_csv_column_selection_and_missing(df, tmp_path):
    p = write_table(df, tmp_path / "t.csv")
    assert read_table(p, columns=["x", "i"]).columns == ["x", "i"]
    with pytest.raises(ValueError, match="zzz"):
        read_table(p, columns=["zzz"])


def test_tsv_roundtrip(df, tmp_path):
    p = write_table(df.select("i", "s"), tmp_path / "t.tsv")
    assert "\t" in p.read_text()
    assert_frame_equal(read_table(p), df.select("i", "s"))


def test_csv_datetime_with_timezone(tmp_path):
    d = pl.DataFrame({"t": [dt.datetime(2020, 1, 1, 12)]}).with_columns(
        pl.col("t").dt.replace_time_zone("UTC")
    )
    out = read_table(write_table(d, tmp_path / "tz.csv"))
    assert isinstance(out["t"].dtype, pl.Datetime)
    assert out["t"].dtype.time_zone is not None


def test_write_creates_parent_dirs(df, tmp_path):
    p = write_table(df, tmp_path / "a" / "b" / "c.parquet")
    assert p.exists() and p.parent.name == "b"


def test_write_lazyframe(df, tmp_path):
    p = write_table(df.lazy(), tmp_path / "lazy.parquet")
    assert_frame_equal(read_table(p), df)


def test_explicit_format_overrides_extension(df, tmp_path):
    p = write_table(df, tmp_path / "data.bin", format="parquet")
    assert_frame_equal(read_table(p, format="parquet"), df)


def test_extension_case_insensitive(df, tmp_path):
    p = write_table(df, tmp_path / "UP.PARQUET")
    assert_frame_equal(read_table(p), df)


def test_unknown_extension_errors(df, tmp_path):
    with pytest.raises(ValueError, match="cannot infer table format"):
        write_table(df, tmp_path / "x.xlsx")
    (tmp_path / "x.xlsx").write_bytes(b"")
    with pytest.raises(ValueError, match="cannot infer table format"):
        read_table(tmp_path / "x.xlsx")
    with pytest.raises(ValueError, match="unsupported table format"):
        write_table(df, tmp_path / "x.parquet", format="xlsx")


def test_missing_file_and_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_table(tmp_path / "missing.csv")
    with pytest.raises(IsADirectoryError):
        read_table(tmp_path)


def test_write_rejects_non_polars(tmp_path):
    with pytest.raises(TypeError, match="polars DataFrame"):
        write_table(pd.DataFrame({"a": [1]}), tmp_path / "x.csv")


def test_infer_format():
    assert infer_format("a/b.feather") == "ipc"
    assert infer_format("x.NDJSON") == "ndjson"


# --- pandas -----------------------------------------------------------------------------------


def test_to_pandas(df, tmp_path):
    pdf = to_pandas(df)
    assert isinstance(pdf, pd.DataFrame)
    assert list(pdf.columns) == df.columns
    assert len(pdf) == 3
    assert to_pandas(pdf) is pdf
    assert isinstance(to_pandas(df.lazy()), pd.DataFrame)
    p = write_table(df, tmp_path / "p.parquet")
    assert len(to_pandas(p)) == 3


def test_pandas_roundtrip_values(df):
    back = read_table(to_pandas(df.select("i", "x", "s", "b")))
    assert back["x"].to_list() == [0.5, None, 2.25]
    assert back["i"].to_list() == [1, 2, None]
    assert back["b"].to_list() == [True, False, None]


def test_csv_column_that_turns_to_text_after_the_guess_window(tmp_path, capsys):
    """A code column that is numeric for the rows polars guesses the type from and holds a
    letter code further down is read as text, with one warning naming the column (ADR-0024
    follow-up); ``ectype profile`` reads it and says so on standard error."""
    import warnings

    from ectype.cli import main
    from ectype.io import read_table
    from ectype.io.adapters import TextColumnWarning

    n = 3000
    section = [f"{i % 20:02d}" for i in range(n)]
    section[2500] = "XX"
    path = tmp_path / "trade.csv"
    amount = [str(i) for i in range(n)]
    amount[2700] = "12.5"                     # whole numbers, then a decimal: read as floats
    pl.DataFrame({"section": section, "value": [float(i) for i in range(n)],
                  "amount": amount, "flow": [i % 2 for i in range(n)]}).write_csv(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = read_table(path)
    assert df.height == n and df.schema["section"] == pl.String
    assert df["section"][2500] == "XX" and df.schema["value"] == pl.Float64
    assert df.schema["amount"] == pl.Float64 and df["amount"][2700] == 12.5
    texts = [w for w in caught if issubclass(w.category, TextColumnWarning)]
    assert len(texts) == 1 and "'section'" in str(texts[0].message)
    assert "'amount'" not in str(texts[0].message)
    assert "XX" not in str(texts[0].message)
    ok = tmp_path / "ok.csv"
    pl.DataFrame({"a": [1, 2, 3]}).write_csv(ok)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        read_table(ok)
    assert not [w for w in caught if issubclass(w.category, TextColumnWarning)]
    rc = main(["profile", str(path), "-o", str(tmp_path / "t.dfp"), "--joint",
               "gaussian_copula"])
    err = capsys.readouterr().err
    assert rc == 0
    lines = [ln for ln in err.splitlines() if "read as text" in ln]
    assert len(lines) == 1 and lines[0].startswith("ectype: warning: column(s) 'section'")
