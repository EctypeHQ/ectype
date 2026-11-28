"""Expand ``labels_src.tsv`` into ``labels.jsonl``: one label line per column, one per table.

The source holds the labels as ordered rules per table (column regex -> labels); this script
reads each table's column names (header only, as the development-set reader names them),
applies the first matching rule to every column, and fails when a column matches no rule or
a rule matches no column. Edit the source, then rebuild:

    python benchmarks/colmeaning/build_labels.py [--root DIR]

The output holds column names and labels only, never a cell value.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from scheme import CONFIDENCE, KEYS, KINDS, PERSONAL, check_consistent  # noqa: E402

SOURCE = HERE / "labels_src.tsv"
OUT = HERE / "labels.jsonl"
_CONF = {"s": "sure", "l": "likely", "u": "unsure"}


@dataclass
class Rule:
    pattern: re.Pattern[str]
    kind: str
    personal: str
    key: str
    conf: tuple[str, str, str]
    evidence: str
    line: int
    used: int = 0


@dataclass
class Subject:
    columns: list[str]
    row_is: str
    conf: str
    evidence: str


def parse_source(text: str) -> tuple[dict[str, str], dict[str, list[Rule]],
                                     dict[str, Subject]]:
    """``(alias -> table id, alias -> rules in order, alias -> subject)``."""
    tables: dict[str, str] = {}
    rules: dict[str, list[Rule]] = {}
    subjects: dict[str, Subject] = {}
    for n, raw in enumerate(text.splitlines(), 1):
        if not raw.strip() or raw.startswith("#"):
            continue
        f = raw.split("\t")
        if f[0] == "@table":
            tables[f[1]] = f[2]
            rules.setdefault(f[1], [])
            continue
        if f[0] == "@subject":
            cols = [] if f[2] == "-" else f[2].split("+")
            if f[4] not in _CONF:
                raise ValueError(f"line {n}: confidence {f[4]!r}")
            subjects[f[1]] = Subject(cols, f[3], _CONF[f[4]], f[5])
            continue
        if len(f) != 7:
            raise ValueError(f"line {n}: expected 7 tab-separated fields, got {len(f)}")
        alias, pat, kind, personal, key, conf, evidence = f
        if alias not in tables:
            raise ValueError(f"line {n}: unknown table alias {alias!r}")
        if kind not in KINDS or personal not in PERSONAL or key not in KEYS:
            raise ValueError(f"line {n}: unknown label in {kind!r} {personal!r} {key!r}")
        if len(conf) != 3 or any(c not in _CONF for c in conf):
            raise ValueError(f"line {n}: confidence must be three of s/l/u, got {conf!r}")
        problem = check_consistent(kind, key)
        if problem:
            raise ValueError(f"line {n}: {problem}")
        rules[alias].append(Rule(re.compile(pat), kind, personal, key,
                                 (_CONF[conf[0]], _CONF[conf[1]], _CONF[conf[2]]),
                                 evidence, n))
    return tables, rules, subjects


def label_table(table: str, columns: list[str], rules: list[Rule],
                subject: Subject | None) -> list[dict]:
    out: list[dict] = []
    for col in columns:
        rule = next((r for r in rules if r.pattern.fullmatch(col)), None)
        if rule is None:
            raise ValueError(f"{table}: column {col!r} matches no rule")
        rule.used += 1
        out.append({"table": table, "column": col, "kind": rule.kind,
                    "kind_conf": rule.conf[0], "personal": rule.personal,
                    "personal_conf": rule.conf[1], "key": rule.key, "key_conf": rule.conf[2],
                    "evidence": rule.evidence})
    unused = [r.line for r in rules if not r.used]
    if unused:
        raise ValueError(f"{table}: source lines {unused} match no column")
    if subject is None:
        raise ValueError(f"{table}: no @subject line")
    names = []
    for s in subject.columns:
        hits = [c for c in columns if re.fullmatch(s, c)]
        if len(hits) != 1:
            raise ValueError(f"{table}: subject {s!r} matches {len(hits)} columns")
        names.append(hits[0])
    out.insert(0, {"table": table, "column": None, "subject": names,
                   "row_is": subject.row_is, "subject_conf": subject.conf,
                   "evidence": subject.evidence})
    return out


def read_columns(path: Path, comment_prefix: str | None) -> list[str]:
    import polars as pl

    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    lf = pl.scan_csv(path, separator=sep, infer_schema_length=0, ignore_errors=True,
                     truncate_ragged_lines=True, encoding="utf8-lossy",
                     comment_prefix=comment_prefix)
    return list(lf.collect_schema().names())


def main() -> int:
    from tables import data_root, load_registry

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    root = data_root(a.root)
    tables, rules, subjects = parse_source(SOURCE.read_text(encoding="utf-8"))
    by_id = {t.id: t for t in load_registry()}
    missing = set(by_id) - set(tables.values())
    if missing:
        raise SystemExit(f"tables without labels: {sorted(missing)}")
    lines: list[dict] = []
    for t in load_registry():                      # registry order
        alias = next(k for k, v in tables.items() if v == t.id)
        cols = read_columns(root / t.path, t.comment_prefix)
        lines.extend(label_table(t.id, cols, rules[alias], subjects.get(alias)))
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        for rec in lines:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_cols = sum(1 for r in lines if r["column"] is not None)
    print(f"{n_cols} column labels and {len(tables)} table labels -> {a.out.name}")
    for q in ("kind", "personal", "key"):
        counts = {c: sum(1 for r in lines if r["column"] is not None and r[f"{q}_conf"] == c)
                  for c in CONFIDENCE}
        print(f"  {q}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
