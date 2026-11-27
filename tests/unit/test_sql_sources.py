"""Read-only SQL sources through DuckDB (M32)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

duckdb = pytest.importorskip("duckdb")

from ectype.io.sql import (  # noqa: E402
    ReadOnlyViolation,
    check_read_only,
    profile_sql,
    read_sql,
    source_sql,
)


@pytest.fixture()
def con():
    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE orders AS SELECT range AS id, range % 7 AS grp, "
              "(range * 37 % 1000) / 10.0 AS amount FROM range(5000)")
    yield c
    c.close()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("sql")
    rng = np.random.default_rng(0)
    for i in range(2):
        pl.DataFrame({"a": np.arange(i * 100, (i + 1) * 100),
                      "b": rng.normal(size=100)}).write_parquet(d / f"part{i}.parquet")
    pl.DataFrame({"a": [1, 2, 3], "s": ["x", "y", "z"]}).write_csv(d / "t.csv")
    db = d / "store.duckdb"
    c = duckdb.connect(str(db))
    c.execute("CREATE TABLE t AS SELECT range AS v FROM range(50)")
    c.close()
    return d, db


def test_read_table_and_query(con):
    df = read_sql("orders", connection=con)
    assert isinstance(df, pl.DataFrame) and df.shape == (5000, 3)
    q = read_sql("SELECT grp, count(*) AS n FROM orders GROUP BY grp ORDER BY grp;",
                 connection=con)
    assert q.get_column("n").sum() == 5000 and q.height == 7
    assert read_sql("FROM orders WHERE id < 3", connection=con).height == 3
    lit = read_sql("SELECT 'drop; insert -- x' AS s", connection=con)
    assert lit.item() == "drop; insert -- x"


def test_file_sources_and_database(files):
    d, db = files
    assert read_sql(str(d / "*.parquet")).shape == (200, 2)
    assert read_sql(d / "t.csv").shape == (3, 2)
    assert read_sql(f"SELECT sum(a) AS s FROM read_parquet('{(d / '*.parquet').as_posix()}')"
                    ).item() == sum(range(200))
    assert read_sql("t", database=db).height == 50
    with pytest.raises(FileNotFoundError):
        read_sql("t", database=d / "missing.duckdb")


def test_database_opened_read_only(files):
    _, db = files
    c = duckdb.connect(str(db), read_only=True)
    try:
        with pytest.raises(duckdb.Error):
            c.execute("CREATE TABLE z (a INT)")
    finally:
        c.close()


def test_sample_pushdown_is_deterministic(con, files):
    a = read_sql("SELECT * FROM orders WHERE grp > 1", connection=con, sample_rows=200, seed=3)
    b = read_sql("SELECT * FROM orders WHERE grp > 1", connection=con, sample_rows=200, seed=3)
    c = read_sql("SELECT * FROM orders WHERE grp > 1", connection=con, sample_rows=200, seed=4)
    assert a.height == 200 and a.equals(b) and not a.equals(c)
    assert a.get_column("grp").min() > 1
    assert a.get_column("id").n_unique() == 200
    # thread setting restored after the single-threaded sample
    before = con.execute("SELECT current_setting('threads')").fetchone()[0]
    read_sql("orders", connection=con, sample_rows=10)
    assert con.execute("SELECT current_setting('threads')").fetchone()[0] == before
    d, _ = files
    s1 = read_sql(str(d / "*.parquet"), sample_rows=20, seed=9)
    s2 = read_sql(str(d / "*.parquet"), sample_rows=20, seed=9)
    assert s1.height == 20 and s1.equals(s2)
    assert read_sql("orders", connection=con, sample_rows=10_000).height == 5000


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders",
    "DELETE FROM orders",
    "INSERT INTO orders VALUES (1, 1, 1.0)",
    "UPDATE orders SET grp = 0",
    "SELECT 1; DROP TABLE orders",
    "SELECT * FROM orders; SELECT 1",
    "COPY orders TO 'out.csv'",
    "ATTACH 'other.db'",
    "PRAGMA database_list",
    "SET threads = 1",
    "CREATE TABLE x AS SELECT 1",
    "WITH a AS (SELECT 1) INSERT INTO orders SELECT * FROM a",
    "SELECT 1 /* hidden */ ; DROP TABLE orders",
    "INSTALL httpfs",
])
def test_non_select_refused(con, sql):
    with pytest.raises(ReadOnlyViolation):
        read_sql(sql, connection=con)
    assert con.execute("SELECT count(*) FROM orders").fetchone()[0] == 5000


def test_guard_helpers():
    assert check_read_only("SELECT 1;") == "SELECT 1"
    assert source_sql("main.orders") == 'SELECT * FROM "main"."orders"'
    with pytest.raises(ReadOnlyViolation):
        check_read_only("SELECT 'unterminated")
    with pytest.raises(ValueError):
        read_sql("orders", connection=object(), database="x.duckdb")


def test_profile_sql(con):
    fp = profile_sql("SELECT grp, amount FROM orders", connection=con, sample_rows=1000, seed=1)
    assert {c.name for c in fp.manifest.columns} >= {"grp", "amount"}


# ---------------------------------------------------------------------------------------------
# Review regressions (format review, findings 9 and 10)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sql", [
    "SELECT nextval('s') AS v",
    "SELECT NEXTVAL ('s')",
    "SELECT setval('s', 10)",
    "SELECT setseed(0.5)",
    'SELECT "nextval"(\'s\')',
    "SELECT * FROM query('CREATE TABLE z AS SELECT 42 AS b')",
    "SELECT * FROM query('SELECT nextval(''s'')')",
    "SELECT * FROM checkpoint()",
    "SELECT * FROM force_checkpoint()",
    "SELECT * FROM enable_logging()",
    "SELECT * FROM truncate_duckdb_logs()",
    "SELECT write_log('x')",
])
def test_state_changing_functions_refused(sql):
    with pytest.raises(ReadOnlyViolation):
        check_read_only(sql)


def test_nextval_does_not_advance_the_sequence():
    c = duckdb.connect(":memory:")
    c.execute("CREATE SEQUENCE s START 1")
    with pytest.raises(ReadOnlyViolation):
        read_sql("SELECT nextval('s') AS v", connection=c)
    assert c.execute("SELECT nextval('s')").fetchone()[0] == 1
    c.close()


@pytest.mark.parametrize("sql", [
    "SELECT currval('s')",
    'SELECT "query", "nextval" FROM t',
    "SELECT 'nextval(1)' AS x",
    "SELECT $$ nextval('s'); DROP TABLE t $$ AS x",
    "SELECT $tag$ it's ; fine $tag$ AS x",
    "SELECT $1",
    "SELECT E'a\\'b' AS x",
])
def test_harmless_queries_pass(sql):
    assert check_read_only(sql) == sql


@pytest.mark.parametrize("sql", [
    "SELECT $$'$$ AS x; DROP TABLE t; SELECT $$'$$ AS y",
    "SELECT $q$ x $q$ AS a; DROP TABLE t",
    "SELECT E'\\'' AS x; DROP TABLE t",
])
def test_dollar_and_escape_quotes_do_not_hide_statements(sql):
    with pytest.raises(ReadOnlyViolation):
        check_read_only(sql)


def test_unterminated_dollar_quote_refused():
    with pytest.raises(ReadOnlyViolation, match="unterminated"):
        check_read_only("SELECT $a$ never closed")


def test_trailing_line_comment_with_sampling(con):
    q = "SELECT id FROM orders -- note"
    assert read_sql(q, connection=con).height == 5000
    assert read_sql(q, connection=con, sample_rows=5).height == 5
