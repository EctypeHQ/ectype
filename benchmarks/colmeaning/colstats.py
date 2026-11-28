"""Summary statistics per column of the development tables, without any cell value.

For each column: the dtype as read, the missing share, the distinct count and ratio, and
for text columns the length distribution, character classes and the commonest value
*shapes* (letters, digits and runs written as ``A`` / ``a`` / ``9``, punctuation kept, so
``"9{5}"`` is five digits and ``"Aa+ Aa+"`` two capitalised words). Numbers give whether they
are whole and how many digits they have, never their values. This is what the labels in
``labels.jsonl`` were made from, together with column names and the publishers' data
dictionaries.

    python benchmarks/colmeaning/colstats.py [--tables PART ...] [--out FILE]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tables import data_root, load_registry, load_table, sample, select  # noqa: E402

_RUN = re.compile(r"(9+|A+|a+|L+| +)")


def shape(value: str) -> str:
    """The shape of a text value: uppercase ``A``, lowercase ``a``, other letters ``L``, digits
    ``9``, spaces kept, punctuation kept; runs of letters become ``A+`` / ``a+``, runs of
    digits ``9{n}`` (``9+`` above 12)."""
    mapped = []
    for ch in value[:80]:
        if ch.isdigit():
            mapped.append("9")
        elif ch.isalpha():
            mapped.append("A" if "A" <= ch <= "Z" else "a" if "a" <= ch <= "z" else "L")
        elif ch.isspace():
            mapped.append(" ")
        else:
            mapped.append(ch)
    out = []
    for part in _RUN.split("".join(mapped)):
        if not part:
            continue
        c = part[0]
        if c == "9":
            out.append("9" if len(part) == 1 else f"9{{{len(part)}}}" if len(part) <= 12
                       else "9+")
        elif c in "AaL":
            out.append(c if len(part) == 1 else c + "+")
        elif c == " ":
            out.append(" ")
        else:
            out.append(part)
    s = "".join(out)
    return s + ("..." if len(value) > 80 else "")


def column_stats(s: Any) -> dict[str, Any]:
    import polars as pl

    n = s.len()
    nn = s.drop_nulls()
    rec: dict[str, Any] = {"dtype": str(s.dtype), "missing": round(1 - nn.len() / n, 3)
                           if n else 1.0}
    nu = nn.n_unique() if nn.len() else 0
    rec["distinct"] = nu
    rec["distinct_ratio"] = round(nu / nn.len(), 3) if nn.len() else 0.0
    if nn.len() == 0:
        return rec
    if s.dtype == pl.String:
        t = nn.cast(pl.String)
        lens = t.str.len_chars()
        rec["len"] = [int(lens.min()), int(lens.median()), int(lens.max())]
        rec["blank"] = round(float((t.str.strip_chars() == "").mean()), 3)
        rec["digits_only"] = round(float(t.str.contains(r"^[0-9]+$").mean()), 3)
        rec["has_space"] = round(float(t.str.contains(r"\s").mean()), 3)
        rec["has_at"] = round(float(t.str.contains("@").mean()), 3)
        rec["has_lower"] = round(float(t.str.contains(r"[a-z]").mean()), 3)
        top = t.head(20_000).to_list()
        c = Counter(shape(v) for v in top)
        rec["shapes"] = [(k, round(v / len(top), 2)) for k, v in c.most_common(4)]
        rec["n_shapes"] = len(c)
    elif s.dtype.is_numeric():
        v = nn.cast(pl.Float64)
        whole = bool((v == v.round(0)).all())
        rec["whole"] = whole
        rec["negative"] = round(float((v < 0).mean()), 3)
        a = v.abs().filter(v.abs() >= 1)
        if a.len():
            d = a.log10().floor() + 1
            rec["int_digits"] = [int(d.min()), int(d.median()), int(d.max())]
        rec["sorted"] = bool(s.is_sorted()) if not s.has_nulls() else False
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", nargs="*")
    ap.add_argument("--root")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    root = data_root(a.root)
    lines: list[str] = []
    for t in select(load_registry(), a.tables):
        df = sample(load_table(root / t.path, t.comment_prefix))
        lines.append(f"## {t.id}  rows={df.height} cols={df.width}")
        for name in df.columns:
            lines.append(f"{name}\t{column_stats(df[name])}")
        lines.append("")
        print(f"{t.id}: {df.height} x {df.width}", file=sys.stderr)
    text = "\n".join(lines)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
