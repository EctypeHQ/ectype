"""Detectors part B (ADR-0031, 0.3.2): ``research`` unchanged, step 3 of each proof.

For every probe case of part B (plant and control, the tables of the
``tests/unit/test_below_minimum_*.py`` modules and of ``tests/statistical/test_small_counts.py``),
the ``research`` fit's content hash and a hash of 500 generated rows (seed 3), one line per
table, and the combined hash. The tables are built by the test modules of the tree the script
runs in; the base side of a comparison is the branch ``detect-b-research-base`` (``c64073c``
with this script and copies of those modules), so that both sides run on one machine (hashes
are compared on one machine only).

    python benchmarks/tools/detectors_b_research.py OUT.txt [place ...]

Places: label_order, small_counts, coordinates, intraday, functional, ratios, sums,
copies, encoding, cpt_counts, declared_roles. Default: all.
"""

from __future__ import annotations

import hashlib
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "unit"))
sys.path.insert(0, os.path.join(ROOT, "tests", "statistical"))
warnings.simplefilter("ignore")

import ectype  # noqa: E402


def label_order():
    import test_below_minimum_label_order as t
    for policy in ("standard", "strict"):
        m = t.minimum(policy)
        for k in (0, 1, m - 1, 2 * m):
            yield f"label_order {policy} k={k}", t._table(t._counts(policy, k))


def small_counts():
    import test_small_counts as t
    for k in (0, 1, 9, 10, 19, 20):
        yield f"small_counts label k={k}", t._plants("label", k)


def coordinates():
    import numpy as np
    import polars as pl
    import test_below_minimum_coordinates as t
    for k in (1, 9, 19, 40):
        for how in ("half", "lat95", "empty", "none"):
            yield f"coordinates {how} k={k}", t._table(k, how)
        yield f"coordinates locations k={k}", t._locations(k, True)
        p = t._axis_points(k, True)
        yield f"coordinates axis k={k}", pl.DataFrame({"latitude": p[:, 0],
                                                        "longitude": p[:, 1]})
    yield "coordinates locations control", t._locations(0, False)
    yield "coordinates small", t._table(1, "half", rows=np.array([0]))[:19]


def intraday():
    import polars as pl
    import test_below_minimum_intraday as t
    for k in (1, 9, 19, 40):
        for how in ("minute75", "empty", "none"):
            yield f"intraday {how} k={k}", t._table(k, how)
        yield f"intraday rowmin k={k}", t._at_the_row_minimum(k, True)
        yield f"intraday hours k={k}", pl.DataFrame({"start_hhmm": t._hours(k, True)})
    yield "intraday small", t._table(1, "minute75")[:39]


def functional():
    import test_below_minimum_functional as t
    for k in (1, 9, 19, 40):
        for planted in (True, False):
            yield f"functional periodic {planted} k={k}", t._table(k, planted)
            yield f"functional residues {planted} k={k}", t._residues(k, planted)
    yield "functional small", t._table(1, True)[:39]
    for k in (1, 9, 19, 40):                      # place 3, the rest
        for planted in (True, False):
            yield f"functional months {planted} k={k}", t._months(k, planted)
            yield f"functional years {planted} k={k}", t._years(k, planted)
            yield f"functional levels {planted} k={k}", t._levels(k, planted)
            yield f"functional constant {planted} k={k}", t._constant(k, planted)


def ratios():
    import test_below_minimum_ratios as t
    for k in (1, 9, 19, 40):
        for how in ("negative", "empty", "none"):
            yield f"ratios {how} k={k}", t._table(k, how)
    yield "ratios small", t._table(1, "negative")[:39]


def sums():
    import test_below_minimum_sums as t
    for k in (1, 9, 19, 40):
        for kind, make in t.TABLES.items():
            for planted in (True, False):
                yield f"sums {kind} {planted} k={k}", make(k, planted)
    for kind, make in t.TABLES.items():
        yield f"sums {kind} small", make(1, True)[:19]


def copies():
    import test_below_minimum_copies as t
    for k in (1, 9, 19, 40):
        for planted in (True, False):
            yield f"copies distinct {planted} k={k}", t._distinct(k, planted)
            for policy in ("standard", "strict"):
                yield f"copies floor {policy} {planted} k={k}", t._floor(k, planted, policy)
            yield f"copies empty {planted} k={k}", t._empty(k, planted)
    yield "copies small", t._empty(1, True)[:150]


def encoding():
    import test_below_minimum_encoding as t
    for policy in ("standard", "strict"):
        m = t.minimum(policy)
        for k in (1, m - 1):
            for planted in (True, False):
                yield f"encoding {policy} {planted} k={k}", t._table(policy, k, planted)
        yield f"encoding {policy} level 2m", t._table(policy, 0, False, c=2 * m)
        yield f"encoding {policy} level 2m k={m + 2}", t._table(policy, m + 2, True, c=2 * m)
    yield "encoding small", t._table("standard", 1, True)[2980:]


def cpt_counts():
    import test_below_minimum_cpt_counts as t
    for policy in ("standard", "strict"):
        m = t.minimum(policy)
        c, seed = 3 * m + m // 2 - 1, t.SEEDS[policy]
        for k in (1, m - 1, 2 * m):
            for planted in (True, False):
                yield f"cpt_counts {policy} {planted} k={k}", t._table(c, k, planted, seed)
        yield f"cpt_counts {policy} level 2m+3", t._table(2 * m + 3, 0, False)
    yield "cpt_counts small", t._table(37, 3, True)[2950:]


def declared_roles():
    """Place 11's tables; ``g`` is declared a pseudonym in the fit (``ROLE_OVERRIDES``)."""
    import test_below_minimum_declared_roles as t
    for k in (1, 9, 19, 40):
        for planted in (True, False):
            yield f"declared_roles {planted} k={k}", t._table(k, planted)


#: the overrides a place's tables are fitted with (the rest: none)
ROLE_OVERRIDES = {"declared_roles": {"g": {"role": "pseudonym"}}}


#: the version written into every manifest before its content hash (the tag's)
ENGINE_VERSION = "0.3.0"


PLACES = {"label_order": label_order, "small_counts": small_counts,
          "coordinates": coordinates, "intraday": intraday, "functional": functional,
          "ratios": ratios, "sums": sums, "copies": copies, "encoding": encoding,
          "cpt_counts": cpt_counts, "declared_roles": declared_roles}


def main(argv: list[str]) -> int:
    out_path, places = argv[0], (argv[1:] or list(PLACES))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    h = hashlib.sha256()
    with open(out_path, "w", encoding="utf-8") as out:
        print("engine", ectype.__file__, file=out, flush=True)
        for place in places:
            for name, df in PLACES[place]():
                kw = {"overrides": ROLE_OVERRIDES[place]} if place in ROLE_OVERRIDES else {}
                fp = ectype.Profiler("research", seed=0, **kw).fit(df)
                rows = ectype.Generator(fp).generate(500, seed=3)
                # the content hash carries the manifest's engine version, which is not part of
                # what research keeps bit for bit: written as the tag's (as the 0.3.2 development line's
                # rank-only research test does), so that an engine past 0.3.0 compares
                fp.manifest.provenance.engine_version = ENGINE_VERSION
                line = (f"{name} {fp.content_hash()} "
                        f"{hashlib.sha256(rows.write_csv().encode()).hexdigest()[:16]}")
                print(line, file=out, flush=True)
                h.update(line.encode())
        print("all", h.hexdigest(), file=out, flush=True)
    print("all", h.hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
