"""Compare the engine's column decisions with the labels, question by question.

Inputs: ``labels.jsonl`` (``build_labels.py``) and an engine decisions file
(``fit_tables.py``). Outputs: a Markdown report with precision and recall per question and
every disagreement, the disagreements as JSON lines, and the review list for a person.

    python benchmarks/colmeaning/score.py [--engine results/engine-0.1.0.jsonl]

How engine decisions map to the questions (README.md, "Scoring"):

* personal: the column has the role ``pseudonym`` or a personal-data note;
* row identifier: the role ``identifier``;
* reference: the role ``reference``;
* subject: a labelled subject column is the key of an entity group, or an identifier.

``depends`` personal labels are left out of precision and recall and reported apart.
Columns with no values in the rows the engine was fitted on (``empty_columns.tsv``, written by
``empty_columns.py``) are listed and left out of every column question: no detector can find
a key or personal data in a column without values. They stay labelled.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LABELS = HERE / "labels.jsonl"
ENGINE = HERE / "results" / "engine-0.1.0.jsonl"
EMPTY = HERE / "empty_columns.tsv"
RESOLVED = HERE / "review" / "check_rulings.tsv"
#: review question -> label field
QUESTION_FIELD = {"identifier": "key", "reference": "key", "personal": "personal",
                  "type": "kind"}

#: engine logical types acceptable for each label kind (outside them: a type disagreement)
NUMERIC = {"continuous", "discrete"}
TYPE_OK: dict[str, set[str]] = {
    "money": NUMERIC, "measure": NUMERIC | {"boolean"},
    "datetime": {"datetime"},
    "free_text": {"text"},
}
#: reference roles that count as "the engine treats it as a key"
KEY_ROLES = {"identifier", "reference"}
#: level count above which a reference is one the engine's reference rule is built for
REFERENCE_MIN_LEVELS = 20


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, truth: bool, pred: bool) -> None:
        if truth and pred:
            self.tp += 1
        elif pred:
            self.fp += 1
        elif truth:
            self.fn += 1
        else:
            self.tn += 1

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    def as_dict(self) -> dict[str, Any]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
                "precision": self.precision, "recall": self.recall}


@dataclass
class Result:
    questions: dict[str, Counts] = field(default_factory=dict)
    depends: Counter[str] = field(default_factory=Counter)
    types: Counter[tuple[str, str]] = field(default_factory=Counter)
    disagreements: list[dict[str, Any]] = field(default_factory=list)
    subjects: list[dict[str, Any]] = field(default_factory=list)
    missing: list[dict[str, Any]] = field(default_factory=list)
    empty: list[dict[str, Any]] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    skipped_tables: list[dict[str, Any]] = field(default_factory=list)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def read_empty(path: Path | None) -> set[tuple[str, str]]:
    """``(table, column)`` pairs of columns with no values; none when the file is absent."""
    if path is None or not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        table, column = line.split("	")[:2]
        if table == "table" and column == "column":
            continue
        out.add((table, column))
    return out


def engine_view(d: dict[str, Any]) -> dict[str, Any]:
    """The engine's answers for one column decision."""
    role = d["role"]
    return {"personal": role == "pseudonym" or d.get("personal_note") is not None,
            "identifier": role == "identifier", "reference": role == "reference",
            "key": role in KEY_ROLES, "role": role, "type": d["logical_type"],
            "note": d.get("personal_note"), "n_unique": d.get("n_unique")}


def _engine_text(e: dict[str, Any]) -> str:
    s = f"{e['role']}/{e['type']}"
    return s + (f" (personal note: {e['note']})" if e["note"] else "")


def _dis(lab: dict[str, Any], e: dict[str, Any], question: str, label: str,
         conf: str, kind: str) -> dict[str, Any]:
    return {"table": lab["table"], "column": lab["column"], "question": question,
            "label": label, "label_conf": conf, "engine": _engine_text(e),
            "kind": lab["kind"], "type": kind, "evidence": lab["evidence"]}


def type_conflict(kind: str, e: dict[str, Any]) -> str | None:
    """A short description of a type disagreement, or None.

    Constants and identifiers are not compared (their type is not modelled). A column the
    engine excluded is a disagreement unless the label says free text, or the engine
    excluded it as personal data.
    """
    role, lt = e["role"], e["type"]
    if role in ("constant", "identifier"):
        return None
    if role == "excluded":
        if kind == "free_text" or e["note"]:
            return None
        return "excluded"
    if kind == "free_text":
        return "free text modelled"
    ok = TYPE_OK.get(kind)
    if ok is not None and lt not in ok:
        return f"{kind} as {lt}"
    return None


def compare(labels: list[dict[str, Any]], engine: list[dict[str, Any]],
            empty: set[tuple[str, str]] | None = None) -> Result:
    """Score the labels against the engine; columns in ``empty`` are listed, not scored."""
    res = Result()
    empty = empty or set()
    for q in ("personal_incl_depends", "personal", "identifier", "reference",
              "reference_gt20", "any_key"):
        res.questions[q] = Counts()
    by_table: dict[str, dict[str, Any]] = {}
    for rec in engine:
        if rec.get("status") == "ok":
            by_table[rec["table"]] = rec
    col_labels: dict[str, list[dict[str, Any]]] = defaultdict(list)
    subj: dict[str, dict[str, Any]] = {}
    for lab in labels:
        if lab["column"] is None:
            subj[lab["table"]] = lab
        else:
            col_labels[lab["table"]].append(lab)
    for table, labs in col_labels.items():
        if table not in by_table:
            res.skipped_tables.append({"table": table, "reason": "no engine decisions"})
            continue
        rec = by_table[table]
        res.tables.append(table)
        dec = {d["column"]: engine_view(d) for d in rec["columns"]}
        for lab in labs:
            if (table, lab["column"]) in empty:
                res.empty.append({"table": table, "column": lab["column"], "kind": lab["kind"],
                                  "personal": lab["personal"], "key": lab["key"]})
                continue
            e = dec.get(lab["column"])
            if e is None:
                res.missing.append({"table": table, "column": lab["column"]})
                continue
            _score_column(res, lab, e)
        _score_subject(res, subj.get(table), rec, dec)
    return res


def _score_column(res: Result, lab: dict[str, Any], e: dict[str, Any]) -> None:
    q = res.questions
    pers, key = lab["personal"], lab["key"]
    if pers == "depends":
        res.depends["flagged" if e["personal"] else "not flagged"] += 1
        if not e["personal"]:
            res.disagreements.append(_dis(lab, e, "personal", pers, lab["personal_conf"],
                                          "missed (depends)"))
    else:
        q["personal"].add(pers == "yes", e["personal"])
        if (pers == "yes") != e["personal"]:
            res.disagreements.append(_dis(lab, e, "personal", pers, lab["personal_conf"],
                                          "missed" if pers == "yes" else "false alarm"))
    q["personal_incl_depends"].add(pers != "no", e["personal"])
    q["identifier"].add(key == "row_id", e["identifier"])
    q["reference"].add(key == "reference", e["reference"])
    q["any_key"].add(key != "neither", e["key"])
    n = e["n_unique"]
    if key != "reference" or n is None or n > REFERENCE_MIN_LEVELS:
        q["reference_gt20"].add(key == "reference", e["reference"])
    for name, truth, pred in (("identifier", key == "row_id", e["identifier"]),
                              ("reference", key == "reference", e["reference"])):
        if truth != pred:
            res.disagreements.append(_dis(lab, e, name, key, lab["key_conf"],
                                          "missed" if truth else "false alarm"))
    res.types[(lab["kind"], e["role"] if e["role"] in ("excluded", "constant", "identifier",
                                                         "reference", "pseudonym")
               else e["type"])] += 1
    conflict = type_conflict(lab["kind"], e)
    if conflict:
        res.disagreements.append(_dis(lab, e, "type", lab["kind"], lab["kind_conf"], conflict))


def _score_subject(res: Result, lab: dict[str, Any] | None, rec: dict[str, Any],
                   dec: dict[str, dict[str, Any]]) -> None:
    keys = [g["key"] for g in rec.get("entities", [])]
    if lab is None:
        return
    cols = lab["subject"]
    if not cols:
        outcome = "no subject labelled"
    elif len(cols) > 1:
        outcome = "composite (not scored)"
    elif cols[0] in keys:
        outcome = "found: entity group key"
    elif dec.get(cols[0], {}).get("identifier"):
        outcome = "found: identifier"
    elif dec.get(cols[0], {}).get("reference"):
        outcome = "found: reference"
    else:
        outcome = "missed"
    res.subjects.append({"table": lab["table"], "subject": cols, "conf": lab["subject_conf"],
                         "row_is": lab["row_is"], "entity_keys": keys, "outcome": outcome})


# ------------------------------------------------------------------------------ output


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def short(table: str) -> str:
    return table.split("/")[-1]


QUESTION_TEXT = {
    "personal": "Personal: yes only (depends left out)",
    "personal_incl_depends": "Personal: yes or depends",
    "identifier": "Row identifier (role identifier)",
    "reference": "Reference (role reference)",
    "reference_gt20": f"Reference, labels with more than {REFERENCE_MIN_LEVELS} levels",
    "any_key": "Any key (identifier or reference)",
}


def render_report(res: Result, engine_name: str, n_labels: int) -> str:
    out = [f"# Column-meaning baseline: {engine_name}", "",
           f"{len(res.tables)} tables, {n_labels} labelled columns. Generated by "
           "`score.py`; the method is in README.md.", "",
           "| Question | TP | FP | FN | Precision | Recall |", "|---|---|---|---|---|---|"]
    for q, c in res.questions.items():
        out.append(f"| {QUESTION_TEXT[q]} | {c.tp} | {c.fp} | {c.fn} | {_pct(c.precision)} "
                   f"| {_pct(c.recall)} |")
    out += ["", f"Columns labelled `depends`: {sum(res.depends.values())}, of which the engine "
            f"flagged {res.depends['flagged']} as personal.", ""]
    if res.empty:
        out += [f"Columns with no values in the rows the engine was fitted on, left out of every "
                f"question above ({len(res.empty)}; labels kept). A column is empty when it has "
                "no value, or only blank text, in the training rows the engine was fitted on; the "
                "score is against what the engine was fitted on, not the whole file.", "",
                "| Table | Column | Kind | Personal | Key |", "|---|---|---|---|---|"]
        out += [f"| {short(x['table'])} | `{x['column']}` | {x['kind']} | {x['personal']} | "
                f"{x['key']} |" for x in res.empty]
        out += [""]
    if res.skipped_tables or res.missing:
        out += ["Not scored: " + "; ".join(
            [f"{short(t['table'])} ({t['reason']})" for t in res.skipped_tables]
            + [f"{short(m['table'])}: {m['column']!r} (no decision)" for m in res.missing]), ""]
    out += ["## Subject column (question d)", "",
            "| Table | Labelled subject | Engine entity-group keys | Outcome |",
            "|---|---|---|---|"]
    for s in res.subjects:
        out.append(f"| {short(s['table'])} | {' + '.join(s['subject']) or '(none)'} "
                   f"({s['conf']}) | {', '.join(s['entity_keys']) or '-'} | {s['outcome']} |")
    tally = Counter(s["outcome"] for s in res.subjects)
    out += ["", "Outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())), ""]
    out += ["## Label kind against engine decision", "",
            "Rows: label kind. Columns: the engine's role when it is not `feature`, otherwise "
            "its logical type.", ""]
    kinds = sorted({k for k, _ in res.types})
    cols = sorted({v for _, v in res.types})
    out += ["| kind | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k in kinds:
        out.append(f"| {k} | " + " | ".join(str(res.types.get((k, c), "")) for c in cols) + " |")
    out += ["", "## Disagreements", "",
            "Every column where the label and the engine disagree on personal, identifier or "
            "reference, then the type disagreements.", ""]
    order = {"personal": 0, "identifier": 1, "reference": 2, "type": 3}
    rows = sorted(res.disagreements, key=lambda d: (order[d["question"]], d["table"],
                                                     d["column"]))
    out += ["| Question | Table | Column | Label (confidence) | Engine | What |",
            "|---|---|---|---|---|---|"]
    for d in rows:
        out.append(f"| {d['question']} | {short(d['table'])} | `{d['column']}` | {d['label']} "
                   f"({d['label_conf']}) | {d['engine']} | {d['type']} |")
    return "\n".join(out) + "\n"


def read_resolved(path: Path | None) -> list[dict[str, str]]:
    """Rows of a rulings file (``review/check_rulings.tsv``); none when it is absent."""
    if path is None or not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _resolved_lines(rulings: list[dict[str, str]]) -> list[str]:
    """One ticked line per resolved item, with the ruling of each of its fields."""
    items: dict[str, list[dict[str, str]]] = {}
    for r in rulings:
        items.setdefault(r["item"], []).append(r)
    out = []
    for item, rows in items.items():
        r0 = rows[0]
        where = (f"**{short(r0['table'])}**, subject" if r0["field"] == "subject"
                 else f"**{short(r0['table'])}** `{r0['column']}`")
        parts = []
        for r in rows:
            cur = r["current"].split(" (")[0]
            what = (f"{cur} -> {r['final_value']}" if cur != r["final_value"]
                    else f"{r['final_value']} (kept)")
            parts.append(f"{r['field']} {what}, {r['final_conf']}")
        out.append(f"- [x] {item} {where}: " + "; ".join(parts))
    return out


def render_review(res: Result, labels: list[dict[str, Any]],
                  rulings: list[dict[str, str]] | None = None) -> str:
    """Unsure labels, and disagreements whose label is not sure, for a person to check.

    Labels resolved by a review (``rulings``) are listed as resolved and left out of the
    open lists."""
    rulings = rulings or []
    done = {(r["table"], r["column"] or None, r["field"]) for r in rulings}
    out = ["# Column-meaning labels: review list", "",
           "For a person to check. Each item is either a label marked unsure, or a "
           "disagreement with the engine where the label is not marked sure. Tick an item when "
           "checked; change the label in `labels_src.tsv` (then rebuild `labels.jsonl`) when it "
           "is wrong. Generated by `score.py --review`; the numbers in the report count these "
           "labels as they stand.", ""]
    if rulings:
        res_lines = _resolved_lines(rulings)
        out += [f"## Resolved in the 2026-11 review ({len(res_lines)})", "",
                "Ruled by two analysts and approved; applied to `labels_src.tsv` "
                "(`REVIEW-PROPOSALS.md`, `review/`). Each field: the ruling and its confidence.",
                "", *res_lines, ""]
    unsure: list[str] = []
    for lab in labels:
        if lab["column"] is None:
            if (lab["table"], None, "subject") in done:
                continue
            if lab["subject_conf"] == "unsure":
                unsure.append(f"- [ ] **{short(lab['table'])}**, subject: "
                              f"{' + '.join(lab['subject']) or '(none)'} - {lab['evidence']}")
            continue
        qs = [q for q in ("kind", "personal", "key") if lab[f"{q}_conf"] == "unsure"
              and (lab["table"], lab["column"], q) not in done]
        if qs:
            what = ", ".join(f"{q} = {lab[q]}" for q in qs)
            unsure.append(f"- [ ] **{short(lab['table'])}** `{lab['column']}`: {what} - "
                          f"{lab['evidence']}")
    out += [f"## Open: labels marked unsure ({len(unsure)})", "", *unsure, ""]
    dis = [d for d in res.disagreements
           if d["label_conf"] != "sure" and (d["question"] != "type" or d["type"] in (
               "excluded", "free text modelled"))
           and (d["table"], d["column"], QUESTION_FIELD[d["question"]]) not in done]
    out += [f"## Open: disagreements where the label is not sure ({len(dis)})", "",
            "Type disagreements are listed only when the engine excluded a column or modelled "
            "one labelled free text.", ""]
    for d in sorted(dis, key=lambda d: (d["table"], d["column"], d["question"])):
        out.append(f"- [ ] **{short(d['table'])}** `{d['column']}`, {d['question']}: label "
                   f"{d['label']} ({d['label_conf']}), engine {d['engine']} ({d['type']}) - "
                   f"{d['evidence']}")
    return "\n".join(out) + "\n"


def summary_json(res: Result) -> dict[str, Any]:
    return {"tables": len(res.tables),
            "questions": {q: c.as_dict() for q, c in res.questions.items()},
            "depends": dict(res.depends), "empty": len(res.empty),
            "subjects": Counter(s["outcome"] for s in res.subjects),
            "disagreements": Counter((d["question"], d["type"]) for d in res.disagreements)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--engine", type=Path, default=ENGINE)
    ap.add_argument("--empty", type=Path, default=EMPTY,
                    help="columns with no values, left out (default empty_columns.tsv)")
    ap.add_argument("--resolved", type=Path, default=RESOLVED,
                    help="rulings of a past review (default review/check_rulings.tsv)")
    ap.add_argument("--out", type=Path, help="report (default results/<engine>-score.md)")
    ap.add_argument("--review", type=Path, nargs="?", const=HERE / "REVIEW.md",
                    help="also write the review list (default REVIEW.md)")
    a = ap.parse_args()
    labels = read_jsonl(a.labels)
    res = compare(labels, read_jsonl(a.engine), read_empty(a.empty))
    stem = a.engine.stem
    out = a.out or a.engine.with_name(f"{stem}-score.md")
    n_labels = sum(1 for x in labels if x["column"] is not None and x["table"] in res.tables)
    out.write_text(render_report(res, stem, n_labels), encoding="utf-8", newline="\n")
    dis_path = out.with_name(f"{stem}-disagreements.jsonl")
    with dis_path.open("w", encoding="utf-8", newline="\n") as f:
        for d in res.disagreements:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    if a.review:
        a.review.write_text(render_review(res, labels, read_resolved(a.resolved)),
                            encoding="utf-8", newline="\n")
    s = summary_json(res)
    for q, c in s["questions"].items():
        print(f"{q:24s} P={_pct(c['precision'])} R={_pct(c['recall'])} "
              f"(tp {c['tp']} fp {c['fp']} fn {c['fn']})")
    print(f"depends: {s['depends']}; empty columns left out: {s['empty']}; "
          f"subjects: {dict(s['subjects'])}")
    print(f"report -> {out.name}, disagreements -> {dis_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
