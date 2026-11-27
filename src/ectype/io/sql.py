"""Read-only SQL sources through DuckDB (M32, the optional ``[sql]`` extra).

:func:`read_sql` accepts

* a ``SELECT`` / ``WITH`` / ``FROM``-first query,
* a table or view name (``orders``, ``main.orders``, ``db.main.orders``), or
* a file path or glob DuckDB can scan directly: Parquet (``data/*.parquet``), CSV/TSV (via
  ``read_csv_auto``) or JSON/NDJSON,

against a DuckDB database file (``database=``, opened ``read_only=True``), an existing DuckDB
``connection=`` (e.g. in-memory), or a fresh in-memory connection.

Sampling is pushed down into DuckDB: ``USING SAMPLE reservoir(n ROWS) REPEATABLE (seed)``, run
single-threaded so the same seed gives the same rows.

Read-only guard: queries are checked conservatively before execution. Only one statement is
allowed (no ``;`` chains), it must start with ``SELECT``, ``WITH`` or ``FROM``, and keywords
that write or change state (``INSERT``, ``COPY``, ``ATTACH``, ``PRAGMA``, ``SET``, ...) are
refused anywhere outside string literals (single-quoted, ``E'...'`` escape strings and
``$tag$...$tag$`` dollar quotes are all recognised). Calls to functions with side effects
(``nextval``, ``setval``, ``setseed``, ``checkpoint``, logging/profiling switches, ``query``
which runs SQL held in a string, ...) are refused too. This is a guard rail, not a sandbox:
for untrusted SQL, also use a ``read_only`` database file.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from ectype.errors import EctypeError

if TYPE_CHECKING:  # pragma: no cover
    from ectype.fingerprint.core import Fingerprint

__all__ = ["ReadOnlyViolation", "profile_sql", "read_sql", "source_sql"]

_INSTALL_HINT = ("DuckDB is required for SQL sources: install the optional extra with "
                 "`pip install ectype-data[sql]` (or `pip install duckdb`).")

_FORBIDDEN = frozenset({
    "INSERT", "UPDATE", "DELETE", "MERGE", "UPSERT", "DROP", "CREATE", "ALTER", "TRUNCATE",
    "ATTACH", "DETACH", "COPY", "EXPORT", "IMPORT", "INSTALL", "LOAD", "PRAGMA", "SET",
    "RESET", "CALL", "CHECKPOINT", "FORCE", "VACUUM", "GRANT", "REVOKE", "BEGIN", "COMMIT",
    "ROLLBACK", "ABORT", "USE", "PREPARE", "EXECUTE", "DEALLOCATE", "ANALYZE", "COMMENT",
})
#: Functions that change database/session state (or run SQL hidden in a string literal, which
#: the keyword guard cannot see). ``currval`` only reads and stays allowed.
_FORBIDDEN_FUNCTIONS = frozenset({
    "nextval", "setval", "setseed", "checkpoint", "force_checkpoint",
    "enable_logging", "disable_logging", "truncate_duckdb_logs", "write_log",
    "enable_profiling", "disable_profiling", "add_grammar_extension",
    "remove_grammar_extension", "create_external_resource", "destroy_external_resource",
    "register_external_resource", "register_external_resource_type",
    "deregister_external_resource", "python_map_function", "query",
    "json_execute_serialized_sql", "import_database", "copy_database",
})
_FUNC_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_$]*)\s*\(")
_DOLLAR_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)?\$")
_STARTERS = ("SELECT", "WITH", "FROM")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*){0,2}$")
_FILE_READERS = {
    ".parquet": "read_parquet", ".pq": "read_parquet",
    ".csv": "read_csv_auto", ".tsv": "read_csv_auto", ".txt": "read_csv_auto",
    ".gz": "read_csv_auto",
    ".json": "read_json_auto", ".ndjson": "read_json_auto", ".jsonl": "read_json_auto",
}


class ReadOnlyViolation(EctypeError, ValueError):
    """A SQL source was not a single read-only SELECT statement."""


def _duckdb() -> Any:
    try:
        import duckdb
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(_INSTALL_HINT) from e
    return duckdb


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_$"


def _strip_literals(sql: str, *, keep_identifiers: bool = False) -> str:
    """Remove comments and string/identifier literals so keyword checks see only code.

    With ``keep_identifiers`` a double-quoted identifier is replaced by its (space-padded)
    content instead of a placeholder, so quoted function names stay visible.
    """
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        prev = sql[i - 1] if i > 0 else ""
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            if j < 0:
                raise ReadOnlyViolation("unterminated /* comment in SQL")
            i = j + 2
            out.append(" ")
        elif ch == "$" and not _is_ident_char(prev) and (m := _DOLLAR_RE.match(sql, i)):
            tag = m.group(0)
            j = sql.find(tag, m.end())
            if j < 0:
                raise ReadOnlyViolation(f"unterminated dollar-quoted string {tag} in SQL")
            out.append(" '' ")
            i = j + len(tag)
        elif ch in ("'", '"'):
            # E'...' escape strings honour backslash escapes
            escapes = (ch == "'" and prev in ("E", "e")
                       and not (i >= 2 and _is_ident_char(sql[i - 2])))
            j = i + 1
            while True:
                if escapes:
                    while j < n and sql[j] != ch:
                        j += 2 if sql[j] == "\\" else 1
                    if j >= n:
                        j = -1
                else:
                    j = sql.find(ch, j)
                if j < 0:
                    raise ReadOnlyViolation("unterminated quoted literal in SQL")
                if j + 1 < n and sql[j + 1] == ch:  # doubled quote escape
                    j += 2
                    continue
                break
            if ch == "'":
                out.append(" '' ")
            elif keep_identifiers:
                out.append(" " + sql[i + 1:j].replace('""', '"') + " ")
            else:
                out.append(' "x" ')
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def check_read_only(sql: str) -> str:
    """Return ``sql`` (without a trailing ``;``) if it passes the read-only guard, else raise
    :class:`ReadOnlyViolation`."""
    code = _strip_literals(sql).strip()
    if code.endswith(";"):
        code = code[:-1].rstrip()
        sql = sql.rstrip()
        sql = sql[: sql.rfind(";")]
    if ";" in code:
        raise ReadOnlyViolation("only a single SQL statement is allowed (found ';')")
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code)
    if not words or words[0].upper() not in _STARTERS:
        raise ReadOnlyViolation(
            f"only read-only queries starting with {'/'.join(_STARTERS)} are allowed, got "
            f"{(words[0] if words else '(empty)')!r}")
    bad = sorted({w.upper() for w in words} & _FORBIDDEN)
    if bad:
        raise ReadOnlyViolation(f"refusing SQL that contains non-read-only keyword(s) {bad}")
    calls = {m.group(1).lower() for m in
             _FUNC_CALL_RE.finditer(_strip_literals(sql, keep_identifiers=True))}
    bad_calls = sorted(calls & _FORBIDDEN_FUNCTIONS)
    if bad_calls:
        raise ReadOnlyViolation(
            f"refusing SQL that calls state-changing function(s) {bad_calls}")
    return sql


def _quote_ident(name: str) -> str:
    return ".".join('"' + part.replace('"', '""') + '"' for part in name.split("."))


def _quote_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _looks_like_query(text: str) -> bool:
    m = re.match(r"\s*\(*\s*([A-Za-z_]+)", text)
    return m is not None and m.group(1).upper() in _STARTERS and len(text.split()) > 1


def source_sql(query_or_table: str | Path) -> str:
    """The checked ``SELECT`` that reads ``query_or_table`` (query, table name or file)."""
    if isinstance(query_or_table, Path):
        text = str(query_or_table)
    elif isinstance(query_or_table, str):
        text = query_or_table.strip()
    else:
        raise TypeError(f"query_or_table must be a str or Path, not "
                        f"{type(query_or_table).__name__}")
    if not text:
        raise ValueError("empty SQL source")
    suffix = Path(text).suffix.lower()
    is_path = isinstance(query_or_table, Path)
    if not is_path and _IDENT_RE.match(text) and (suffix not in _FILE_READERS
                                                  or not Path(text).exists()):
        return f"SELECT * FROM {_quote_ident(text)}"
    if is_path or (suffix in _FILE_READERS and not _looks_like_query(text)):
        reader = _FILE_READERS.get(suffix)
        if reader is None:
            raise ValueError(f"cannot read {text!r} with DuckDB: unsupported extension "
                             f"{suffix or '(none)'!r}; supported: {sorted(_FILE_READERS)}")
        path = text.replace("\\", "/")
        extra = ", delim='\\t'" if suffix == ".tsv" else ""
        return f"SELECT * FROM {reader}({_quote_str(path)}{extra})"
    return check_read_only(text)


def _sampled(sql: str, sample_rows: int, seed: int) -> str:
    # newline before ')' so a trailing ``--`` comment in ``sql`` cannot swallow it
    return (f"SELECT * FROM ({sql}\n) AS _ts_source "
            f"USING SAMPLE reservoir({int(sample_rows)} ROWS) REPEATABLE ({int(seed)})")


def _check_parsed(con: Any, duckdb: Any, sql: str) -> None:
    """Second guard: DuckDB's own parser must see exactly one SELECT statement."""
    extract = getattr(con, "extract_statements", None)
    if extract is None:  # pragma: no cover - very old DuckDB
        return
    stmts = extract(sql)
    if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
        raise ReadOnlyViolation("only a single read-only SELECT statement is allowed")


def _fetch(con: Any, sql: str) -> pl.DataFrame:
    out = pl.from_arrow(con.sql(sql).to_arrow_table())
    assert isinstance(out, pl.DataFrame)
    return out


def read_sql(query_or_table: str | Path, *, connection: Any = None,
             database: str | Path | None = None, sample_rows: int | None = None,
             seed: int = 0) -> pl.DataFrame:
    """Run a read-only query (or read a table / file) through DuckDB into a polars frame.

    ``connection`` is an open ``duckdb.DuckDBPyConnection``; ``database`` a DuckDB file path
    (opened read-only). Give at most one; with neither, an in-memory connection is used (handy
    for file sources). ``sample_rows`` draws a reservoir sample of that many rows inside
    DuckDB, reproducibly for a given ``seed``.
    """
    duckdb = _duckdb()
    if connection is not None and database is not None:
        raise ValueError("pass either connection= or database=, not both")
    if sample_rows is not None and (isinstance(sample_rows, bool) or int(sample_rows) < 0):
        raise ValueError(f"sample_rows must be a non-negative integer, got {sample_rows!r}")
    sql = source_sql(query_or_table)
    own = connection is None
    if database is not None:
        db = Path(database)
        if not db.exists():
            raise FileNotFoundError(f"no such DuckDB database: {str(db)!r}")
        con = duckdb.connect(str(db), read_only=True)
    elif connection is not None:
        con = connection
    else:
        con = duckdb.connect(":memory:")
    try:
        _check_parsed(con, duckdb, sql)
        if sample_rows is None:
            return _fetch(con, sql)
        # Reservoir sampling is only repeatable single-threaded; restore the setting after.
        threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
        con.execute("SET threads = 1")
        try:
            return _fetch(con, _sampled(sql, int(sample_rows), int(seed)))
        finally:
            con.execute(f"SET threads = {int(threads)}")
    finally:
        if own:
            con.close()


def profile_sql(query_or_table: str | Path, *, connection: Any = None,
                database: str | Path | None = None, sample_rows: int | None = 100_000,
                seed: int = 0, **profiler_kwargs: Any) -> Fingerprint:
    """Read a (sampled) SQL source and fit a fingerprint: ``Profiler(seed=seed, ...).fit``."""
    from ectype.profiler import Profiler

    df = read_sql(query_or_table, connection=connection, database=database,
                  sample_rows=sample_rows, seed=seed)
    profiler_kwargs.setdefault("seed", seed)
    return Profiler(**profiler_kwargs).fit(df)
