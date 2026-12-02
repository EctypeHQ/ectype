"""The column-meaning scorer (benchmarks/colmeaning) on a tiny fabricated table.

Every value below is made up. The end-to-end test fits the engine on 300 fabricated rows."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

COLMEANING = Path(__file__).resolve().parents[2] / "benchmarks" / "colmeaning"


def load_benchmark(folder: Path, prefix: str, *names: str) -> list[ModuleType]:
    """Import modules of a benchmark folder without leaving its module names behind.

    Benchmark folders share module names (``tables`` is in ``benchmarks/colmeaning`` and in
    ``benchmarks/panels``) and their modules import each other by the bare name, so in one
    pytest process the folder imported first would own the name for every later test. While
    the modules load, the folder is first on ``sys.path`` and owns its names; afterwards each
    of its modules stays in ``sys.modules`` as ``<prefix>_<name>`` only, and ``sys.path`` and
    the modules the names held before are restored."""
    own = {p.stem for p in folder.glob("*.py")}
    path = list(sys.path)
    held = {n: sys.modules.pop(n) for n in own if n in sys.modules}
    sys.path.insert(0, str(folder))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        for n in own:
            if n in sys.modules:
                sys.modules[f"{prefix}_{n}"] = sys.modules.pop(n)
        sys.modules.update(held)
        sys.path[:] = path


B, EC, S, _decisions, _scheme = load_benchmark(
    COLMEANING, "colmeaning_bench", "build_labels", "empty_columns", "score", "decisions",
    "scheme")
decisions, personal_kind = _decisions.decisions, _decisions.personal_kind
check_consistent = _scheme.check_consistent

T = "made-up/orders.csv"


def lab(column: str, kind: str = "category", personal: str = "no", key: str = "neither",
        conf: str = "sure") -> dict[str, object]:
    return {"table": T, "column": column, "kind": kind, "kind_conf": conf,
            "personal": personal, "personal_conf": conf, "key": key, "key_conf": conf,
            "evidence": "made up"}


def subject(*cols: str) -> dict[str, object]:
    return {"table": T, "column": None, "subject": list(cols), "row_is": "order",
            "subject_conf": "sure", "evidence": "made up"}


def dec(column: str, role: str = "feature", lt: str = "categorical",
        note: str | None = None, n: int | None = 5) -> dict[str, object]:
    return {"column": column, "role": role, "logical_type": lt, "personal_note": note,
            "n_unique": n}


def engine(cols: list[dict[str, object]], entities: list[dict[str, object]] | None = None,
           status: str = "ok") -> list[dict[str, object]]:
    return [{"table": T, "status": status, "columns": cols, "entities": entities or []}]


LABELS = [
    subject("customer_id"),
    lab("order_id", "record_id", key="row_id"),
    lab("customer_id", "reference", key="reference"),
    lab("customer_name", "person_name", personal="yes"),
    lab("contact_email", "email", personal="yes"),
    lab("shop_phone", "phone", personal="depends"),
    lab("amount", "money"),
    lab("note", "free_text", personal="depends"),
    lab("store", "category"),
]


def test_counts_and_disagreements() -> None:
    eng = engine([
        dec("order_id", "identifier", "string"),
        dec("customer_id", "feature", "categorical", n=400),        # reference missed
        dec("customer_name", "pseudonym", "categorical", "person name"),
        dec("contact_email", "feature", "categorical"),               # personal missed
        dec("shop_phone", "pseudonym", "categorical", "phone number"),
        dec("amount", "feature", "categorical"),                      # type: money as cat
        dec("note", "excluded", "text"),
        dec("store", "reference", "categorical", n=8),                # false reference
    ], entities=[{"key": "customer_id", "attributes": ["customer_name"], "anchor": None}])
    res = S.compare(LABELS, eng)
    q = res.questions
    assert (q["personal"].tp, q["personal"].fp, q["personal"].fn) == (1, 0, 1)
    assert q["personal"].precision == 1.0 and q["personal"].recall == 0.5
    # yes or depends: name, phone found; e-mail and note missed
    assert (q["personal_incl_depends"].tp, q["personal_incl_depends"].fn) == (2, 2)
    assert res.depends == {"flagged": 1, "not flagged": 1}
    assert (q["identifier"].tp, q["identifier"].fp, q["identifier"].fn) == (1, 0, 0)
    assert (q["reference"].tp, q["reference"].fp, q["reference"].fn) == (0, 1, 1)
    assert (q["any_key"].tp, q["any_key"].fp, q["any_key"].fn) == (1, 1, 1)
    got = {(d["column"], d["question"], d["type"]) for d in res.disagreements}
    assert got == {
        ("contact_email", "personal", "missed"),
        ("note", "personal", "missed (depends)"),
        ("customer_id", "reference", "missed"),
        ("store", "reference", "false alarm"),
        ("amount", "type", "money as categorical"),
    }
    assert res.subjects[0]["outcome"] == "found: entity group key"
    assert res.types[("money", "categorical")] == 1


def test_reference_level_filter_and_missing_columns() -> None:
    eng = engine([dec("customer_id", "feature", "categorical", n=12),
                  dec("order_id", "identifier", "string")])
    res = S.compare([subject("order_id"), lab("customer_id", "reference", key="reference"),
                     lab("order_id", "record_id", key="row_id"), lab("gone")], eng)
    assert res.questions["reference"].fn == 1
    assert res.questions["reference_gt20"].fn == 0          # 12 levels: left out
    assert res.missing == [{"table": T, "column": "gone"}]
    assert res.subjects[0]["outcome"] == "found: identifier"


def test_failed_table_is_skipped_and_composite_subject_not_scored() -> None:
    res = S.compare([subject("a", "b"), lab("a")], engine([dec("a")], status="error"))
    assert res.skipped_tables and not res.tables
    res = S.compare([subject("a", "b"), lab("a"), lab("b")], engine([dec("a"), dec("b")]))
    assert res.subjects[0]["outcome"] == "composite (not scored)"


@pytest.mark.parametrize(("kind", "role", "lt", "note", "want"), [
    ("money", "feature", "continuous", None, None),
    ("measure", "feature", "categorical", None, "measure as categorical"),
    ("datetime", "feature", "discrete", None, "datetime as discrete"),
    ("free_text", "excluded", "text", None, None),
    ("free_text", "pseudonym", "categorical", "name", "free text modelled"),
    ("category", "excluded", "string", None, "excluded"),
    ("street_address", "excluded", "text", "address", None),
    ("money", "constant", "discrete", None, None),
])
def test_type_conflict(kind: str, role: str, lt: str, note: str | None,
                       want: str | None) -> None:
    e = S.engine_view(dec("c", role, lt, note))
    assert S.type_conflict(kind, e) == want


def test_empty_columns_are_listed_and_left_out(tmp_path: Path) -> None:
    eng = engine([dec("order_id", "identifier", "string"),
                  dec("customer_id", "feature", "categorical", n=400),
                  dec("operator", "constant", "categorical", n=0)])
    labels = [subject("order_id"), lab("order_id", "record_id", key="row_id"),
              lab("customer_id", "reference", key="reference"),
              lab("operator", "person_name", personal="yes")]
    full = S.compare(labels, eng)
    assert full.questions["personal"].fn == 1 and full.questions["reference"].fn == 1
    path = tmp_path / "empty.tsv"
    rows = [("table", "column", "training_rows"), (T, "operator", "240"),
            (T, "customer_id", "240")]
    path.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    empty = S.read_empty(path)
    assert empty == {(T, "operator"), (T, "customer_id")}
    res = S.compare(labels, eng, empty)
    assert [x["column"] for x in res.empty] == ["customer_id", "operator"]
    q = res.questions
    assert (q["personal"].tp, q["personal"].fp, q["personal"].fn) == (0, 0, 0)
    assert (q["reference"].tp, q["reference"].fn) == (0, 0)
    assert q["identifier"].tp == 1
    assert not [d for d in res.disagreements if d["column"] in ("operator", "customer_id")]
    assert "left out of every question" in S.render_report(res, "engine-test", 4)
    assert S.read_empty(tmp_path / "absent.tsv") == set()
    assert S.read_empty(None) == set()


def test_empty_columns_finds_missing_and_blank_columns() -> None:
    df = pl.DataFrame({"a": [1, None, 3], "b": [None, None, None], "c": ["", "  ", None],
                       "d": ["", "x", None]}, schema={"a": pl.Int64, "b": pl.String,
                                                      "c": pl.String, "d": pl.String})
    assert EC.empty_columns(df) == ["b", "c"]


def test_report_and_review_render() -> None:
    eng = engine([dec("order_id", "identifier", "string"),
                  dec("customer_id", "feature", "categorical", n=400)])
    labels = [subject("customer_id"), lab("order_id", "record_id", key="row_id"),
              lab("customer_id", "reference", key="reference", conf="likely")]
    labels[1]["kind_conf"] = "unsure"
    res = S.compare(labels, eng)
    report = S.render_report(res, "engine-test", 2)
    assert "| Row identifier (role identifier) | 1 | 0 | 0 | 1.00 | 1.00 |" in report
    assert "`customer_id`" in report
    review = S.render_review(res, labels)
    assert "`order_id`: kind = record_id" in review
    assert "`customer_id`, reference: label reference (likely)" in review


def test_review_lists_resolved_items_and_leaves_them_out_of_the_open_lists(
        tmp_path: Path) -> None:
    eng = engine([dec("order_id", "identifier", "string"),
                  dec("customer_id", "feature", "categorical", n=400),
                  dec("store", "feature", "categorical", n=400)])
    labels = [subject("order_id"), lab("order_id", "record_id", key="row_id"),
              lab("customer_id", "reference", key="reference", conf="likely"),
              lab("store", "reference", key="reference", conf="likely")]
    labels[0]["subject_conf"] = "unsure"
    res = S.compare(labels, eng)
    head = ["item", "table", "column", "field", "current", "final_value", "final_conf"]
    rows = [head, ["U01", T, "customer_id", "key", "reference (unsure)", "reference", "sure"],
            ["U02", T, "", "subject", "order_id (unsure)", "-", "likely"]]
    path = tmp_path / "rulings.tsv"
    path.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    rulings = S.read_resolved(path)
    review = S.render_review(res, labels, rulings)
    assert "## Resolved in the 2026-11 review (2)" in review
    assert "- [x] U01 **orders.csv** `customer_id`: key reference (kept), sure" in review
    assert "- [x] U02 **orders.csv**, subject: subject order_id -> -, likely" in review
    open_part = review.split("## Open")[1:]
    assert not any("`customer_id`" in p for p in open_part)
    assert any("`store`, reference" in p for p in open_part)
    assert not any(", subject:" in p for p in open_part)
    assert S.read_resolved(tmp_path / "absent.tsv") == []


SOURCE = """\
@table\tord\tmade-up/orders.csv
@subject\tord\tcust_.*\torder\ts\tmade up
ord\torder_id\trecord_id\tno\trow_id\tsss\tunique
ord\tcust_.*\treference\tno\treference\tssl\trepeats
ord\t.*\tcategory\tno\tneither\tsss\tthe rest
"""


def test_build_labels_rules() -> None:
    tables, rules, subjects = B.parse_source(SOURCE)
    out = B.label_table("made-up/orders.csv", ["order_id", "cust_no", "store"], rules["ord"],
                        subjects["ord"])
    assert out[0] == {"table": "made-up/orders.csv", "column": None, "subject": ["cust_no"],
                      "row_is": "order", "subject_conf": "sure", "evidence": "made up"}
    assert [(r["column"], r["kind"], r["key_conf"]) for r in out[1:]] == [
        ("order_id", "record_id", "sure"), ("cust_no", "reference", "likely"),
        ("store", "category", "sure")]
    _, rules, _ = B.parse_source(SOURCE)
    with pytest.raises(ValueError, match="match no column"):
        B.label_table("made-up/orders.csv", ["order_id", "store"], rules["ord"],
                      subjects["ord"])


def test_build_labels_rejects_bad_lines() -> None:
    with pytest.raises(ValueError, match="unknown label"):
        B.parse_source("@table\tx\tt.csv\nx\ta\tnot_a_kind\tno\tneither\tsss\te\n")
    with pytest.raises(ValueError, match="needs kind"):
        B.parse_source("@table\tx\tt.csv\nx\ta\tcategory\tno\trow_id\tsss\te\n")
    with pytest.raises(ValueError, match="confidence"):
        B.parse_source("@table\tx\tt.csv\nx\ta\tcategory\tno\tneither\tsxs\te\n")
    assert check_consistent("reference", "reference") is None
    assert check_consistent("reference", "neither") is not None


def test_personal_kind_reads_only_the_fixed_phrase() -> None:
    assert personal_kind(["looks like personal data (e-mail address: values look like "
                          "e-mail addresses); role 'pseudonym' by default"]) == "e-mail address"
    assert personal_kind(["integer-valued; modeled as discrete"]) is None


def _fabricated(n: int = 300) -> pl.DataFrame:
    first = ["Avery", "Blake", "Casey", "Drew", "Emery", "Finley", "Gray", "Harper"]
    last = ["Stone", "Rivers", "Hill", "Marsh", "Lake", "Brook", "Field", "Wood"]
    return pl.DataFrame({
        "order_id": [f"ORD{100000 + i}" for i in range(n)],
        "customer_name": [f"{first[i % 8]} {last[(i // 8) % 8]}" for i in range(n)],
        "contact_email": [f"user{i % 97}@example.org" for i in range(n)],
        "amount": [round(10 + (i * 37 % 500) / 7, 2) for i in range(n)],
        "store": [["north", "south", "east"][i % 3] for i in range(n)],
    })


def test_end_to_end_on_a_fitted_fingerprint() -> None:
    import ectype

    fp = ectype.Profiler().fit(_fabricated())
    d = decisions(fp)
    by = {c["column"]: c for c in d["columns"]}
    assert by["order_id"]["role"] == "identifier"
    assert by["contact_email"]["personal_note"] == "e-mail address"
    labels = [subject("order_id"), lab("order_id", "record_id", key="row_id"),
              lab("customer_name", "person_name", personal="yes"),
              lab("contact_email", "email", personal="yes"),
              lab("amount", "money"), lab("store", "category")]
    res = S.compare(labels, [{"table": T, "status": "ok", **d}])
    assert res.questions["identifier"].recall == 1.0
    assert res.questions["personal"].precision == 1.0
    assert res.questions["personal"].tp >= 1
    assert not [x for x in res.disagreements if x["question"] == "type"]
