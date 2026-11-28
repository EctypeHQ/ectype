"""Statistics behind REVIEW-PROPOSALS.md: the evidence for each item of REVIEW.md.

For the columns the review items name, and for the columns their questions depend on, this
prints counts and shapes: missing share, distinct count, how many rows share a value, value
shapes (``colstats.shape``), and checks written for the question of each item (does a code
map one to one onto another code, is a number found in a lookup table, does a column
determine the attributes of an entity, is a combination of columns unique). It never prints
a value of a column that is or may be personal; for other columns it prints at most five
example values, and only where an example helps.

Files are read in full (not the development-set sample), as text, with only the columns
needed. The two exceptions are said in the output.

    POLARS_MAX_THREADS=2 python -I benchmarks/colmeaning/review_stats.py [--only PART ...]
        [--out FILE]

The data root comes from ``ECTYPE_DEVSET_ROOT`` (or ``--root``), as for the other scripts.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from colstats import shape  # noqa: E402
from tables import data_root  # noqa: E402

OUT: list[str] = []


def say(line: str = "") -> None:
    OUT.append(line)


def read(path: Path, cols: list[str], sep: str = ",", n_rows: int | None = None) -> Any:
    """The named columns of a CSV/TSV file, every value as text, blanks as null."""
    import polars as pl

    lf = pl.scan_csv(path, separator=sep, infer_schema=False, truncate_ragged_lines=True,
                     encoding="utf8-lossy", n_rows=n_rows)
    names = lf.collect_schema().names()
    want = []
    for c in cols:
        hit = [n for n in names if n.strip() == c]
        if not hit:
            raise SystemExit(f"column {c!r} not in {path.name}")
        want.append(hit[0])
    df = lf.select(want).collect()
    df.columns = [c.strip() for c in df.columns]
    return df.with_columns([pl.col(c).str.strip_chars().replace("", None) for c in df.columns])


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def describe(df: Any, col: str, examples: bool = False, personal: bool = False) -> None:
    """Missing share, distinct count, repeat distribution, lengths and shapes of a column."""

    s = df[col]
    n = s.len()
    nn = s.drop_nulls()
    say(f"- `{col}`: rows {n:,}; missing {pct(1 - nn.len() / n) if n else 'n/a'}")
    if nn.len() == 0:
        say("  - no values")
        return
    vc = nn.value_counts(sort=True)
    counts = vc["count"]
    nu = vc.height
    say(f"  - distinct {nu:,} ({pct(nu / nn.len())} of filled rows); rows per value: "
        f"median {int(counts.median())}, p90 {int(counts.quantile(0.9))}, max {int(counts.max())};"
        f" values seen once {pct(float((counts == 1).mean()))}")
    lens = nn.str.len_chars()
    sample = nn.head(50_000).to_list()
    sh = Counter(shape(v) for v in sample)
    top = ", ".join(f"`{k}` {pct(v / len(sample))}" for k, v in sh.most_common(4))
    say(f"  - length min/median/max {int(lens.min())}/{int(lens.median())}/{int(lens.max())};"
        f" digits only {pct(float(nn.str.contains(r'^[0-9]+$').mean()))};"
        f" shapes ({len(sh)} in the first {len(sample):,}): {top}")
    if examples and not personal:
        ex = vc[col].head(5).to_list()
        say(f"  - commonest values: {', '.join(repr(x) for x in ex)}")


def determines(df: Any, key: list[str] | str, attr: str) -> str:
    """How far ``key`` determines ``attr``: share of key values (seen on 2+ filled rows)
    whose rows all hold one value of ``attr``."""
    import polars as pl

    key = [key] if isinstance(key, str) else key
    d = df.select(key + [attr]).drop_nulls()
    g = d.group_by(key).agg(pl.len().alias("n"), pl.col(attr).n_unique().alias("u"))
    g2 = g.filter(pl.col("n") >= 2)
    if g2.height == 0:
        return f"{'+'.join(key)} -> {attr}: no key value repeats"
    one = float((g2["u"] == 1).mean())
    rows = float(g2.filter(pl.col("u") == 1)["n"].sum() / g2["n"].sum())
    return (f"{'+'.join(key)} -> {attr}: {pct(one)} of the {g2.height:,} repeated key values "
            f"hold a single `{attr}` ({pct(rows)} of their rows); max {int(g['u'].max())} "
            f"values per key")


def unique_share(df: Any, cols: list[str]) -> str:
    """Share of rows whose combination of ``cols`` occurs once."""
    import polars as pl

    d = df.select(cols).drop_nulls()
    g = d.group_by(cols).agg(pl.len().alias("n"))
    once = int(g.filter(pl.col("n") == 1)["n"].sum())
    return (f"{' + '.join(cols)}: {g.height:,} combinations over {d.height:,} complete rows; "
            f"rows whose combination is unique {pct(once / d.height) if d.height else 'n/a'}")


def decimals(df: Any, col: str) -> str:

    s = df[col].drop_nulls()
    d = s.str.extract(r"\.(\d+)$", 1).str.len_chars().fill_null(0)
    vc = d.value_counts(sort=True)
    top = ", ".join(f"{r[0]} digits {pct(r[1] / s.len())}" for r in vc.head(4).iter_rows())
    return f"`{col}` decimal places: {top}"


def in_set(values: Any, ref: set[str]) -> str:
    v = values.drop_nulls().unique().to_list()
    hit = sum(1 for x in v if x in ref)
    return f"{hit:,} of {len(v):,} distinct values found ({pct(hit / len(v)) if v else 'n/a'})"


ORG = re.compile(
    r"(\b(LLC|L\.?L\.?C|INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|LP|L\.?P|LLP|"
    r"PLLC|PC|P\.?C|TRUST|TRUSTEES?|FOUNDATION|ASSOCIATION|ASSN|GROUP|PARTNERS|PARTNERSHIP|"
    r"HOLDINGS?|ENTERPRISES?|BANK|CHURCH|UNIVERSITY|CLUB|SERVICES?|CENTER|CENTRE|SCHOOL|"
    r"RESTAURANTS?|INTERNATIONAL|MANAGEMENT|PROPERTIES|INVESTMENTS?|VENTURES?|SOLUTIONS|"
    r"STUDIOS?|SOCIETY|INSTITUTE|HOSPITAL|COOPERATIVE|COOP|DBA|THE)\b)|&",
    re.IGNORECASE)
PERSON_SHAPE = re.compile(r"^[A-Za-z'\-\.]+( [A-Za-z'\-\.]+){1,3}$")


def name_mix(s: Any, label: str) -> str:
    """Share of values holding a company-form word (a floor for organisations) and share
    shaped like two to four plain words with no such word (a ceiling for persons)."""
    v = s.drop_nulls()
    org = v.map_elements(lambda x: bool(ORG.search(x)), return_dtype=bool)
    per = v.map_elements(lambda x: bool(PERSON_SHAPE.match(x)) and not ORG.search(x),
                         return_dtype=bool)
    return (f"{label}: {v.len():,} filled rows; with a company-form word {pct(float(org.mean()))};"
            f" two to four plain words without one {pct(float(per.mean()))}; neither "
            f"{pct(1 - float(org.mean()) - float(per.mean()))}")


# --------------------------------------------------------------------------- per table


def bts(root: Path) -> None:
    import polars as pl

    d = root / "time-and-linked/bts-ontime-2023-01"
    say("## bts-ontime-2023-01: On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2023_1.csv")
    say()
    airport = ["OriginAirportID", "OriginAirportSeqID", "Origin", "DestAirportID",
               "DestAirportSeqID", "Dest"]
    div = [f"Div{i}{p}" for i in range(1, 6) for p in ("Airport", "AirportID", "AirportSeqID",
                                                       "TailNum")]
    cols = ["FlightDate", "Reporting_Airline", "DOT_ID_Reporting_Airline",
            "IATA_CODE_Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
            "CRSDepTime", "Cancelled", "Diverted"] + airport + div
    df = read(d / "On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2023_1.csv",
              cols)
    say(f"Rows read: {df.height:,} (whole file).")
    say()
    say("### Airline codes")
    for c in ("Reporting_Airline", "DOT_ID_Reporting_Airline", "IATA_CODE_Reporting_Airline"):
        describe(df, c, examples=True)
    for a, b in (("Reporting_Airline", "DOT_ID_Reporting_Airline"),
                 ("DOT_ID_Reporting_Airline", "Reporting_Airline"),
                 ("Reporting_Airline", "IATA_CODE_Reporting_Airline"),
                 ("IATA_CODE_Reporting_Airline", "Reporting_Airline")):
        say(f"  - {determines(df, a, b)}")
    car = read(d / "L_UNIQUE_CARRIERS.csv", ["Code"])
    say(f"  - Reporting_Airline in L_UNIQUE_CARRIERS.Code ({car.height:,} rows): "
        f"{in_set(df['Reporting_Airline'], set(car['Code'].to_list()))}")
    say(f"  - {determines(df, 'Tail_Number', 'Reporting_Airline')}")
    say()
    say("### Flight number")
    describe(df, "Flight_Number_Reporting_Airline", examples=True)
    f = "Flight_Number_Reporting_Airline"
    say(f"  - {determines(df, f, 'Reporting_Airline')}")
    for k in ([f, "FlightDate"], ["Reporting_Airline", f, "FlightDate"],
              ["Reporting_Airline", f, "FlightDate", "Origin"]):
        say(f"  - {unique_share(df, k)}")
    od = df.with_columns((pl.col("Origin") + "-" + pl.col("Dest")).alias("route"))
    say(f"  - over the month, {determines(od, ['Reporting_Airline', f], 'route')}")
    say(f"  - over the month, {determines(od, ['Reporting_Airline', f], 'Origin')}")
    say(f"  - over the month, {determines(od, ['Reporting_Airline', f, 'Origin'], 'CRSDepTime')}")
    say(f"  - over the month, {determines(od, ['Reporting_Airline', f], 'Tail_Number')}")
    g = od.group_by(["Reporting_Airline", f]).agg(pl.col("FlightDate").n_unique().alias("days"))
    say(f"  - carrier + flight number pairs: {g.height:,}; days flown per pair: median "
        f"{int(g['days'].median())}, flown on 25+ of the 31 days "
        f"{pct(float((g['days'] >= 25).mean()))}")
    say()
    say("### Aircraft tail numbers")
    describe(df, "Tail_Number")
    for c in div:
        if c.endswith("TailNum"):
            describe(df, c)
    say()
    say("### Airport codes")
    for c in airport:
        describe(df, c, examples=c in ("Origin",))
    for a, b in (("Origin", "OriginAirportID"), ("OriginAirportID", "Origin"),
                 ("OriginAirportID", "OriginAirportSeqID"),
                 ("OriginAirportSeqID", "OriginAirportID")):
        say(f"  - {determines(df, a, b)}")
    lk = set(read(d / "L_AIRPORT_ID.csv", ["Code"])["Code"].to_list())
    for c in ("OriginAirportID", "DestAirportID", "Div1AirportID", "Div2AirportID"):
        say(f"  - `{c}` in L_AIRPORT_ID.Code ({len(lk):,} codes): {in_set(df[c], lk)}")
    ids = set(df["OriginAirportID"].drop_nulls().unique().to_list()) | set(
        df["DestAirportID"].drop_nulls().unique().to_list())
    say(f"  - `Div1AirportID` among the month's origin and destination airports: "
        f"{in_set(df['Div1AirportID'], ids)}")
    for c in div:
        if not c.endswith("TailNum"):
            describe(df, c)
    say(f"  - diverted flights (Diverted = 1.00): "
        f"{int((df['Diverted'] == '1.00').sum()):,}")
    say()


def brpo(root: Path) -> None:
    import polars as pl

    p = root / "operational-records/batonrouge-purchase-orders/batonrouge-purchase-orders.csv"
    say("## batonrouge-purchase-orders: batonrouge-purchase-orders.csv")
    say()
    df = read(p, ["record_type", "source_document", "source_doc_type", "source_doc_desc",
                  "requisition_no", "input_date", "dept_num", "annual_contract",
                  "vendor_name_1", "item_number", "item_description", "total_amount"])
    say(f"Rows read: {df.height:,} (whole file).")
    say()
    describe(df, "record_type", examples=True)
    describe(df, "source_doc_type", examples=True)
    say("### source_document")
    describe(df, "source_document", examples=True)
    h = df.filter(pl.col("record_type") == "H")
    hc = h.group_by("source_document").len()
    say(f"  - header rows per document number: always one "
        f"{pct(float((hc['len'] == 1).mean()))} of {hc.height:,} documents")
    say(f"  - {unique_share(df.filter(pl.col('record_type') == 'D'), ['source_document', 'item_number'])}"
        " (detail rows)")
    say(f"  - {determines(df, 'source_document', 'vendor_name_1')} (vendor name not printed)")
    say(f"  - {determines(df, 'source_document', 'input_date')}")
    say("### requisition_no")
    describe(df, "requisition_no", examples=True)
    g = h.group_by("requisition_no").agg(pl.col("source_document").n_unique().alias("docs"))
    say(f"  - documents per requisition number (header rows): median "
        f"{int(g['docs'].median())}, one document {pct(float((g['docs'] == 1).mean()))}, max "
        f"{int(g['docs'].max())}")
    say(f"  - {determines(h, 'source_document', 'requisition_no')} (header rows)")
    say(f"  - {determines(h, 'requisition_no', 'dept_num')} (header rows)")
    say(f"  - {determines(h, 'requisition_no', 'vendor_name_1')} (header rows)")
    say(f"  - requisition number 0: {int((h['requisition_no'] == '0').sum()):,} header rows")
    hy = h.filter(pl.col("requisition_no") != "0").with_columns(
        pl.col("input_date").str.slice(0, 4).alias("input_year"))
    gy = hy.group_by("requisition_no").agg(pl.col("input_year").n_unique().alias("y"),
                                           pl.col("dept_num").n_unique().alias("d"))
    say(f"  - per non-zero requisition number (header rows): input years median "
        f"{int(gy['y'].median())} (one year only {pct(float((gy['y'] == 1).mean()))}), "
        f"departments median {int(gy['d'].median())}")
    say(f"  - {determines(hy, ['requisition_no', 'dept_num', 'input_year'], 'vendor_name_1')}"
        " (header rows, vendor name not printed)")
    gd = hy.group_by(["requisition_no", "dept_num"]).agg(
        pl.col("source_document").n_unique().alias("n"))
    say(f"  - documents per requisition number + department: one "
        f"{pct(float((gd['n'] == 1).mean()))}, max {int(gd['n'].max())}")
    say("### annual_contract")
    describe(df, "annual_contract", examples=True)
    say(f"  - {determines(df, 'source_document', 'annual_contract')}")
    ga = h.drop_nulls("annual_contract").group_by("annual_contract").agg(
        pl.col("source_document").n_unique().alias("docs"))
    say(f"  - purchase orders per annual contract (header rows): median "
        f"{int(ga['docs'].median())}, p90 {int(ga['docs'].quantile(0.9))}, max "
        f"{int(ga['docs'].max())}; contracts used by one PO only "
        f"{pct(float((ga['docs'] == 1).mean()))}")
    docs = set(df["source_document"].drop_nulls().unique().to_list())
    contracts = set(h.filter(pl.col("source_doc_type") == "C")["source_document"].to_list())
    say(f"  - annual_contract values that are document numbers in this table: "
        f"{in_set(df['annual_contract'], docs)}; of contract documents (source_doc_type C): "
        f"{in_set(df['annual_contract'], contracts)}")
    say(f"  - {determines(h, 'annual_contract', 'vendor_name_1')} (vendor name not printed)")
    say("  - annual_contract filled by source_doc_type: " + ", ".join(
        f"{r[0]} {pct(r[1])}" for r in h.group_by("source_doc_type").agg(
            pl.col("annual_contract").is_not_null().mean()).sort("source_doc_type").iter_rows()))
    say("### Descriptions (no values printed: hand-typed text may name people)")
    describe(df, "source_doc_desc", personal=True)
    say(f"  - {determines(df, 'source_document', 'source_doc_desc')}")
    describe(df, "item_description", personal=True)
    say()


def fdic(root: Path) -> None:
    import polars as pl

    p = root / "health-finance/fdic-failed-banks/failures.csv"
    say("## fdic-failed-banks: failures.csv")
    say()
    df = read(p, ["ID", "CERT", "FIN", "NAME", "FAILDATE", "RESTYPE", "RESTYPE1"])
    say(f"Rows read: {df.height:,} (whole file).")
    describe(df, "ID")
    describe(df, "CERT")
    describe(df, "FIN")
    describe(df, "RESTYPE", examples=True)
    say(f"- FIN equal to 0: {int((df['FIN'] == '0').sum()):,} rows; FIN with 0 read as missing:")
    fz = df.with_columns(pl.when(pl.col("FIN") == "0").then(None).otherwise(pl.col("FIN"))
                         .alias("FIN_nonzero"))
    describe(fz, "FIN_nonzero")
    shared = fz.drop_nulls("FIN_nonzero").filter(pl.col("FIN_nonzero").is_duplicated())
    sy = shared.with_columns(pl.col("FAILDATE").str.extract(r"(\d{4})$", 1).alias("y"))
    say(f"  - rows sharing a non-zero FIN: {shared.height:,} ({shared['FIN_nonzero'].n_unique()}"
        f" FIN values); their RESTYPE: " + ", ".join(
            f"{r[0]} {r[1]}" for r in shared.group_by("RESTYPE").len().iter_rows())
        + "; failure years: " + ", ".join(
            f"{r[0]} {r[1]}" for r in sy.group_by("y").len().sort("y").iter_rows()))
    g = shared.group_by("FIN_nonzero").agg(pl.col("FAILDATE").n_unique().alias("dates"))
    say(f"  - of those FIN values, all rows on one failure date: "
        f"{pct(float((g['dates'] == 1).mean()))}")
    dup = df.drop_nulls("CERT").filter(pl.col("CERT").is_duplicated())
    say(f"  - rows whose CERT occurs more than once: {dup.height:,} "
        f"({dup['CERT'].n_unique():,} certificate numbers); their RESTYPE: "
        + ", ".join(f"{r[0]} {r[1]}" for r in dup.group_by("RESTYPE").len().iter_rows()))
    say(f"  - {determines(df, 'CERT', 'NAME')}")
    say(f"  - {determines(fz, 'FIN_nonzero', 'CERT')}")
    say(f"  - {determines(df, 'CERT', 'FIN')}")
    yr = df.with_columns(pl.col("FAILDATE").str.extract(r"(\d{4})$", 1).cast(pl.Int32)
                         .alias("year"))
    miss = yr.group_by((pl.col("year") // 10 * 10).alias("decade")).agg(
        pl.col("CERT").is_null().mean().alias("cert_missing"),
        (pl.col("FIN") == "0").mean().alias("fin_zero"), pl.len()).sort("decade")
    say("  - by decade of failure, CERT missing / FIN = 0: " + "; ".join(
        f"{r[0]}s ({r[3]}) {pct(r[1])} / {pct(r[2])}" for r in miss.iter_rows()))
    say()


def sba(root: Path) -> None:
    import polars as pl

    p = root / "health-finance/sba-7a-loans/FOIA_7a_FY2020_Present_asof_260930.csv"
    say("## sba-7a-loans: FOIA_7a_FY2020_Present_asof_260930.csv")
    say()
    df = read(p, ["BorrName", "BorrStreet", "BorrCity", "BorrZip", "BusinessType",
                  "NaicsCode", "ApprovalDate", "GrossApproval", "LocationID", "FranchiseCode",
                  "FranchiseName", "BankName"])
    say(f"Rows read: {df.height:,} (whole file).")
    describe(df, "BusinessType", examples=True)
    say("### BorrName (no values printed)")
    describe(df, "BorrName", personal=True)
    say(f"  - {name_mix(df['BorrName'], 'all rows')}")
    for bt in df["BusinessType"].drop_nulls().unique().sort().to_list():
        sub = df.filter(pl.col("BusinessType") == bt)
        say(f"  - {name_mix(sub['BorrName'], f'BusinessType {bt}')}")
    for a in ("BorrStreet", "BorrZip", "BusinessType", "NaicsCode"):
        say(f"  - {determines(df, 'BorrName', a)}")
    for k in (["BorrName", "ApprovalDate"], ["BorrName", "ApprovalDate", "GrossApproval"],
              ["BorrName", "BorrStreet", "ApprovalDate", "GrossApproval", "LocationID"]):
        say(f"  - {unique_share(df, k)}")
    say("### FranchiseCode / FranchiseName")
    describe(df, "FranchiseCode", examples=True)
    describe(df, "FranchiseName", examples=True)
    say(f"  - {determines(df, 'FranchiseCode', 'FranchiseName')}")
    say(f"  - {determines(df, 'FranchiseName', 'FranchiseCode')}")
    say(f"  - rows with exactly one of the pair filled: "
        f"{int((df['FranchiseCode'].is_null() != df['FranchiseName'].is_null()).sum()):,}")
    say()


def laparking(root: Path) -> None:
    import polars as pl

    p = root / "operational-records/la-parking-citations-2025q1/la-parking-citations-2025q1.csv"
    say("## la-parking-citations-2025q1: la-parking-citations-2025q1.csv")
    say()
    df = read(p, ["ticket_number", "vin", "location", "loc_lat", "loc_long",
                  "geocodelocation", "meter_id"])
    say(f"Rows read: {df.height:,} (whole file). No location value is printed.")
    describe(df, "vin")
    raw = df["vin"]
    say(f"  - `vin` cells other than blank or the text 'None': "
        f"{int(raw.drop_nulls().filter(raw.drop_nulls() != 'None').len()):,}")
    describe(df, "location", personal=True)
    loc = df["location"].drop_nulls()
    say(f"  - `location` starting with a house number (digits then a space): "
        f"{pct(float(loc.str.contains(r'^[0-9]+[A-Z]? ').mean()))}; holding '/' or ' & ' "
        f"(an intersection): {pct(float(loc.str.contains(r'/| & ').mean()))}")
    for c in ("loc_lat", "loc_long"):
        describe(df, c, personal=True)
        say(f"  - {decimals(df, c)}")
    pts = df.with_columns((pl.col("loc_lat") + "," + pl.col("loc_long")).alias("point"))
    describe(pts, "point", personal=True)
    say(f"  - {determines(pts, 'location', 'point')}")
    say(f"  - {determines(pts, 'point', 'location')}")
    lat = df["loc_lat"].drop_nulls().cast(pl.Float64, strict=False)
    say(f"  - `loc_lat` outside 33 to 35 degrees (not in Los Angeles; placeholders): "
        f"{pct(float(((lat < 33) | (lat > 35)).mean()))}")
    describe(df, "geocodelocation", personal=True)
    say()


def mcfood(root: Path) -> None:
    import polars as pl

    p = root / "operational-records/montgomery-food-inspections/montgomery-food-inspections.csv"
    say("## montgomery-food-inspections: montgomery-food-inspections.csv")
    say()
    df = read(p, ["registration_number", "inspection_number", "business_name", "owner",
                  "address", "business_type", "location", "inspection_start_date"])
    say(f"Rows read: {df.height:,} (the whole file, itself a 300,000-row prefix of the portal "
        "table).")
    describe(df, "business_type", examples=True)
    say("### registration_number")
    describe(df, "registration_number", examples=True)
    g = df.group_by("registration_number").agg(pl.col("inspection_number").n_unique()
                                               .alias("insp"))
    say(f"  - inspections per registration number: median {int(g['insp'].median())}, "
        f"more than one {pct(float((g['insp'] > 1).mean()))}, max {int(g['insp'].max())}")
    for a in ("business_name", "owner", "address", "location", "business_type"):
        say(f"  - {determines(df, 'registration_number', a)}")
    say(f"  - {determines(df, 'inspection_number', 'registration_number')}")
    say("### business_name and owner (no values printed)")
    describe(df, "business_name", personal=True)
    describe(df, "owner", personal=True)
    say(f"  - {name_mix(df['business_name'], 'business_name')}")
    say(f"  - {name_mix(df['owner'], 'owner')}")
    est = df.unique("registration_number")
    same = est.filter(pl.col("business_name").str.to_uppercase()
                      == pl.col("owner").str.to_uppercase())
    say(f"  - establishments whose business_name equals the owner name: {same.height:,} of "
        f"{est.height:,} ({pct(same.height / est.height)}); of these, owner without a "
        f"company-form word: {int(same['owner'].map_elements(lambda x: not ORG.search(x), return_dtype=bool).sum()):,}"
        f"; of these, two to four plain words (the shape of a person's name): "
        f"{int(same['owner'].map_elements(lambda x: bool(PERSON_SHAPE.match(x)) and not ORG.search(x), return_dtype=bool).sum()):,}")
    for bt in est.group_by("business_type").len().sort("len", descending=True)["business_type"].head(8).to_list():
        sub = est.filter(pl.col("business_type") == bt)
        say(f"  - business_type {bt!r}: {sub.height:,} establishments; "
            f"{name_mix(sub['business_name'], 'business_name')}")
    say("### location (no values printed)")
    describe(df, "location", personal=True)
    say(f"  - {determines(df, 'location', 'registration_number')}")
    say()


def seacode(root: Path) -> None:
    import polars as pl

    p = root / "operational-records/seattle-code-complaints/seattle-code-complaints.csv"
    say("## seattle-code-complaints: seattle-code-complaints.csv")
    say()
    df = read(p, ["recordnum", "recordtype", "originaladdress1", "latitude", "longitude",
                  "location1"])
    say(f"Rows read: {df.height:,} (whole file). No address or point value is printed.")
    describe(df, "recordtype", examples=True)
    describe(df, "originaladdress1", personal=True)
    a = df["originaladdress1"].drop_nulls()
    say(f"  - starting with a house number: {pct(float(a.str.contains(r'^[0-9]+[A-Z]? ').mean()))};"
        f" holding ' / ' or ' & ' or ' AND ': {pct(float(a.str.contains(r' / | & | AND ').mean()))}")
    for c in ("latitude", "longitude"):
        describe(df, c, personal=True)
        say(f"  - {decimals(df, c)}")
    pts = df.with_columns((pl.col("latitude") + "," + pl.col("longitude")).alias("point"))
    say(f"  - {determines(pts, 'originaladdress1', 'point')}")
    say(f"  - {determines(pts, 'point', 'originaladdress1')}")
    describe(df, "location1", personal=True)
    say()


def sf311(root: Path) -> None:
    import polars as pl

    p = root / "operational-records/sf-311-cases-2023q1/sf-311-cases-2023q1.csv"
    say("## sf-311-cases-2023q1: sf-311-cases-2023q1.csv")
    say()
    df = read(p, ["service_request_id", "service_name", "service_subtype", "service_details",
                  "address", "lat", "long", "point", "point_geom", "media_url", "source"])
    say(f"Rows read: {df.height:,} (whole file). No address, point or link value is printed.")
    say("### service_details")
    describe(df, "service_details", personal=True)
    sd = df["service_details"].drop_nulls()
    vc = sd.value_counts(sort=True)
    for k in (10, 100):
        cov = float(vc.filter(pl.col("count") >= k)["count"].sum() / sd.len())
        say(f"  - rows holding a value used on {k}+ rows: {pct(cov)} "
            f"({vc.filter(pl.col('count') >= k).height:,} values)")
    say(f"  - rows holding a value used once: "
        f"{pct(float(vc.filter(pl.col('count') == 1)['count'].sum() / sd.len()))}")
    say(f"  - values with an underscore {pct(float(sd.str.contains('_').mean()))}; with a "
        f"lower-case letter {pct(float(sd.str.contains('[a-z]').mean()))}; longer than 40 "
        f"characters {pct(float((sd.str.len_chars() > 40).mean()))}")
    by = (df.drop_nulls("service_details").group_by("service_name")
          .agg(pl.len().alias("rows"), pl.col("service_details").n_unique().alias("distinct"))
          .sort("distinct", descending=True))
    say("  - distinct details by service_name (top 6): " + "; ".join(
        f"{r[0]!r} {r[2]:,} over {r[1]:,} rows" for r in by.head(6).iter_rows()))
    top = vc.head(5)["service_details"].to_list()
    say(f"  - commonest values: {', '.join(repr(x) for x in top)}")
    say(f"  - {determines(df, 'service_details', 'service_subtype')}")
    say("### Location columns")
    describe(df, "address", personal=True)
    a = df["address"].drop_nulls()
    say(f"  - starting with a house number: {pct(float(a.str.contains(r'^[0-9]+[A-Z]? ').mean()))};"
        f" an intersection (' & ', ' and ', '/'): "
        f"{pct(float(a.str.contains(r' & | and | AND |/').mean()))}")
    for c in ("lat", "long"):
        describe(df, c, personal=True)
        say(f"  - {decimals(df, c)}")
    pts = df.with_columns((pl.col("lat") + "," + pl.col("long")).alias("pt"))
    say(f"  - {determines(pts, 'address', 'pt')}")
    say(f"  - {determines(pts, 'pt', 'address')}")
    describe(df, "point", personal=True)
    describe(df, "point_geom", personal=True)
    say("### media_url")
    describe(df, "media_url", personal=True)
    m = df.drop_nulls("media_url")
    host = m["media_url"].str.extract(r"^(https?://[^/]+)", 1)
    say("  - hosts: " + ", ".join(f"{r[0]} {pct(r[1] / m.height)}"
                                  for r in host.value_counts(sort=True).head(4).iter_rows()))
    has_id = m.select(pl.col("media_url").str.contains(pl.col("service_request_id"),
                                                       literal=True)).to_series()
    say(f"  - link holding the row's service_request_id: {pct(float(has_id.mean()))}")
    image = float(m["media_url"].str.contains(r"(?i)\.(jpe?g|png|gif|heic)$").mean())
    say(f"  - link ending in an image extension: {pct(image)}")
    say("  - media_url filled by source: " + ", ".join(
        f"{r[0]} {pct(r[1])}" for r in df.group_by("source").agg(
            pl.col("media_url").is_not_null().mean()).sort("source").iter_rows()))
    say()


def sffire(root: Path) -> None:
    p = root / "operational-records/sf-fire-ems-calls-2023h1/sf-fire-ems-calls-2023h1.csv"
    say("## sf-fire-ems-calls-2023h1: sf-fire-ems-calls-2023h1.csv")
    say()
    df = read(p, ["call_number", "unit_id", "unit_type", "station_area", "battalion",
                  "address", "case_location"])
    say(f"Rows read: {df.height:,} (whole file).")
    describe(df, "unit_id", examples=True)
    for a in ("unit_type", "station_area", "battalion"):
        say(f"  - {determines(df, 'unit_id', a)}")
    say(f"  - {unique_share(df, ['call_number', 'unit_id'])}")
    describe(df, "address")
    a = df["address"].drop_nulls()
    say(f"  - holding '/' (intersection): {pct(float(a.str.contains('/').mean()))}; "
        f"'Block of' / 'BLOCK OF': {pct(float(a.str.contains('(?i)block of').mean()))}; "
        f"starting with digits: {pct(float(a.str.contains(r'^[0-9]').mean()))}")
    starts = a.filter(a.str.contains(r"^[0-9]"))
    sh = Counter(shape(v) for v in starts.head(50_000).to_list())
    say("  - shapes of those starting with digits: " + ", ".join(
        f"`{k}` {pct(v / max(starts.len(), 1))}" for k, v in sh.most_common(4)))
    say("  - commonest values: " + ", ".join(repr(x) for x in
                                            a.value_counts(sort=True)["address"].head(5)))
    describe(df, "case_location")
    say()


def sfbiz(root: Path) -> None:
    import polars as pl

    p = root / "operational-records/sf-registered-businesses/sf-registered-businesses.csv"
    say("## sf-registered-businesses: sf-registered-businesses.csv")
    say()
    df = read(p, ["uniqueid", "ttxid", "certificate_number", "ownership_name", "dba_name",
                  "full_business_address", "location", "location_end_date"])
    say(f"Rows read: {df.height:,} (whole file). No name, address or point value is printed.")
    say("### certificate_number")
    describe(df, "certificate_number")
    for a in ("ownership_name", "dba_name", "full_business_address"):
        say(f"  - {determines(df, 'certificate_number', a)}")
    say(f"  - {determines(df, 'ttxid', 'certificate_number')}")
    say("### ownership_name")
    describe(df, "ownership_name", personal=True)
    acct = df.unique("certificate_number")
    say(f"  - {name_mix(df['ownership_name'], 'all rows')}")
    say(f"  - {name_mix(acct['ownership_name'], 'one row per business account')}")
    same = acct.filter(pl.col("ownership_name").str.to_uppercase()
                       == pl.col("dba_name").str.to_uppercase())
    say(f"  - accounts whose dba_name equals ownership_name: {pct(same.height / acct.height)}")
    say("### location")
    describe(df, "location", personal=True)
    say(f"  - {determines(df, 'full_business_address', 'location')}")
    say(f"  - {determines(df, 'location', 'full_business_address')}")
    say()


def ctnurse(root: Path) -> None:
    import polars as pl

    p = root / "small-survey-text/ct-nursing-facility-registry/Nursing_Facility_Registry.csv"
    say("## ct-nursing-facility-registry: Nursing_Facility_Registry.csv")
    say()
    df = read(p, ["Federal Provider Number", "CT Credential Number", "FACILITY NAME",
                  "FACILITY TELEPHONE", "ADDRESS", "Reporting Year", "Level of Care"])
    say(f"Rows read: {df.height:,} (whole file).")
    for c in ("Federal Provider Number", "CT Credential Number"):
        describe(df, c, examples=True)
        say(f"  - {determines(df, c, 'FACILITY NAME')}")
        say(f"  - {determines(df, c, 'ADDRESS')}")
        say(f"  - {unique_share(df, [c, 'Reporting Year'])}")
    say(f"  - {determines(df, 'FACILITY NAME', 'Federal Provider Number')}")
    say("  - filled by reporting year (provider / credential): " + "; ".join(
        f"{r[0]} {pct(r[1])} / {pct(r[2])}" for r in df.group_by("Reporting Year").agg(
            pl.col("Federal Provider Number").is_not_null().mean(),
            pl.col("CT Credential Number").is_not_null().mean()).sort("Reporting Year").iter_rows()))
    describe(df, "FACILITY TELEPHONE")
    say(f"  - {determines(df, 'FACILITY TELEPHONE', 'FACILITY NAME')}")
    describe(df, "ADDRESS")
    say(f"  - {determines(df, 'ADDRESS', 'FACILITY NAME')}")
    describe(df, "Level of Care", examples=True)
    say()


def nhtsa(root: Path) -> None:
    import polars as pl

    p = root / "small-survey-text/nhtsa-complaints-slice/nhtsa_complaints_ldate2024.csv"
    say("## nhtsa-complaints-slice: nhtsa_complaints_ldate2024.csv")
    say()
    df = read(p, ["CMPLID", "ODINO", "VIN", "MAKETXT", "MODELTXT", "YEARTXT",
                  "VEHICLE_OPERATOR", "PROD_TYPE"])
    say(f"Rows read: {df.height:,} (whole file). No VIN value is printed.")
    describe(df, "VIN", personal=True)
    v = df.drop_nulls("VIN")
    say(f"  - length exactly 11: {pct(float((v['VIN'].str.len_chars() == 11).mean()))}; "
        f"letters I, O or Q anywhere (not allowed in a VIN): "
        f"{pct(float(v['VIN'].str.contains('[IOQ]').mean()))}")
    codes = "ABCDEFGHJKLMNPRSTVWXY"
    def year_code(y: int) -> str | None:
        if 2001 <= y <= 2009:
            return str(y - 2000)
        if 2010 <= y <= 2030:
            return codes[y - 2010]
        if 1980 <= y <= 2000:
            return codes[y - 1980]
        return None
    yy = v.filter(pl.col("YEARTXT") != "9999").with_columns(
        pl.col("YEARTXT").cast(pl.Int32, strict=False).map_elements(
            year_code, return_dtype=pl.String).alias("code"),
        pl.col("VIN").str.slice(9, 1).alias("pos10"))
    yy = yy.drop_nulls("code")
    say(f"  - character 10 of VIN equals the model-year code of YEARTXT: "
        f"{pct(float((yy['code'] == yy['pos10']).mean()))} of {yy.height:,} rows with a year")
    for a in ("MAKETXT", "MODELTXT", "YEARTXT"):
        say(f"  - {determines(df, 'VIN', a)}")
    g = v.group_by("VIN").agg(pl.col("ODINO").n_unique().alias("c"))
    say(f"  - complaints (ODINO) per VIN value: median {int(g['c'].median())}, more than one "
        f"{pct(float((g['c'] > 1).mean()))}, max {int(g['c'].max())}")
    describe(df, "PROD_TYPE", examples=True)
    say("  - VIN filled by PROD_TYPE: " + ", ".join(
        f"{r[0]} {pct(r[1])}" for r in df.group_by("PROD_TYPE").agg(
            pl.col("VIN").is_not_null().mean()).sort("PROD_TYPE").iter_rows()))
    describe(df, "VEHICLE_OPERATOR", personal=True)
    say()


def bls(root: Path) -> None:
    d = root / "time-and-linked/bls-laus-states-monthly"
    say("## bls-laus-states-monthly: la.series.tsv")
    say()
    df = read(d / "la.series.tsv", ["series_id", "area_type_code", "area_code",
                                     "measure_code", "seasonal", "series_title"], sep="\t")
    say(f"Rows read: {df.height:,} (whole file).")
    describe(df, "area_code", examples=True)
    area = read(d / "la.area.tsv", ["area_code", "area_type_code", "area_text"], sep="\t")
    say(f"  - in la.area.area_code ({area.height:,} rows): "
        f"{in_set(df['area_code'], set(area['area_code'].to_list()))}")
    say("  - la.area area types: " + ", ".join(
        f"{r[0]} {r[1]}" for r in area.group_by("area_type_code").len().sort("area_type_code")
        .iter_rows()))
    say(f"  - {determines(df, 'area_code', 'area_type_code')}")
    describe(df, "series_id")
    describe(df, "series_title", examples=True)
    say(f"  - {determines(df, 'series_title', 'series_id')}")
    say(f"  - {unique_share(df, ['series_title'])}")
    say(f"  - {unique_share(df, ['area_code', 'measure_code', 'seasonal'])}")
    say()


def epa(root: Path) -> None:
    import polars as pl

    p = root / "time-and-linked/epa-aqs-daily-pm25-2023/daily_88101_2023.csv"
    say("## epa-aqs-daily-pm25-2023: daily_88101_2023.csv")
    say()
    df = read(p, ["State Code", "County Code", "Site Num", "POC", "Local Site Name",
                  "Latitude", "Longitude", "Date Local"])
    say(f"Rows read: {df.height:,} (whole file).")
    describe(df, "Site Num", examples=True)
    s = df.with_columns((pl.col("State Code") + "-" + pl.col("County Code") + "-"
                         + pl.col("Site Num")).alias("site"))
    describe(s, "site")
    g = s.group_by("Site Num").agg(pl.col("site").n_unique().alias("sites"))
    say(f"  - distinct sites (state + county + site number) per Site Num value: median "
        f"{int(g['sites'].median())}, one site only {pct(float((g['sites'] == 1).mean()))}, max "
        f"{int(g['sites'].max())}")
    for a in ("Latitude", "Local Site Name"):
        say(f"  - {determines(s, 'Site Num', a)}")
        say(f"  - {determines(s, 'site', a)}")
    say(f"  - {unique_share(s, ['site', 'POC', 'Date Local'])}")
    say()


def usgs(root: Path) -> None:
    p = root / "time-and-linked/usgs-earthquakes-2023/usgs_m2p5_2023.csv"
    say("## usgs-earthquakes-2023: usgs_m2p5_2023.csv")
    say()
    df = read(p, ["id", "place"])
    say(f"Rows read: {df.height:,} (whole file).")
    describe(df, "place", examples=True)
    pl_ = df["place"].drop_nulls()
    pat = r"^[0-9]+(\.[0-9]+)? km [NSEW]{1,3} of "
    say(f"  - of the form '<n> km <direction> of <place>': {pct(float(pl_.str.contains(pat).mean()))};"
        " the rest are region names")
    rest = pl_.filter(~pl_.str.contains(pat))
    say("  - commonest region names: "
        + ", ".join(repr(x) for x in rest.value_counts(sort=True)["place"].head(5)))
    say()


def cmscost(root: Path) -> None:
    p = root / "health-finance/cms-hospital-cost-report-2024/CostReport_2024_Final.csv"
    say("## cms-hospital-cost-report-2024: CostReport_2024_Final.csv")
    say()
    df = read(p, ["rpt_rec_num", "Provider CCN", "Hospital Name", "Fiscal Year Begin Date",
                  "Street Address"])
    say(f"Rows read: {df.height:,} (whole file).")
    describe(df, "rpt_rec_num")
    describe(df, "Provider CCN", examples=True)
    say(f"  - {determines(df, 'Provider CCN', 'Hospital Name')}")
    say(f"  - {determines(df, 'Provider CCN', 'Street Address')}")
    say(f"  - {unique_share(df, ['Provider CCN', 'Fiscal Year Begin Date'])}")
    say()


PLATE = r"(^|[^A-Za-z0-9])[0-9][A-Z]{3}[0-9]{3}$"
PLATE_ANY_CASE = r"(^|[\s-])[0-9][A-Za-z]{3}[0-9]{3}\s*$"


def followup(root: Path) -> None:
    """Facts for applying the rulings: plate-shaped tokens, inspection numbers, codes of
    organisational units with a description column, and whole-file level counts."""
    import polars as pl

    say("## Follow-up after the independent check")
    say()
    say("### sf-311-cases-2023q1 `service_details`: tokens shaped like a licence plate")
    df = read(root / "operational-records/sf-311-cases-2023q1/sf-311-cases-2023q1.csv",
              ["service_name", "service_details"])
    sd = df.drop_nulls("service_details")
    end = sd["service_details"].str.contains(PLATE)
    endi = sd["service_details"].str.contains(PLATE_ANY_CASE)
    say(f"- rows {df.height:,}; ending in a token shaped `9AAA999` (a digit, three capital "
        f"letters, three digits): {int(end.sum()):,} ({pct(float(end.sum()) / df.height)}); "
        f"with letters of either case and trailing spaces allowed: {int(endi.sum()):,} "
        f"({pct(float(endi.sum()) / df.height)}). No value printed.")
    by = sd.filter(endi).group_by("service_name").len().sort("len", descending=True)
    say("- by service: " + ", ".join(f"{r[0]!r} {r[1]:,}" for r in by.iter_rows()))
    say()
    say("### montgomery-food-inspections `inspection_number`")
    mc = read(root / "operational-records/montgomery-food-inspections/montgomery-food-inspections.csv",
              ["registration_number", "inspection_number", "inspection_start_date",
               "inspection_type", "status", "address", "location"])
    describe(mc, "inspection_number", examples=True)
    g = mc.group_by("inspection_number").agg(
        pl.col("registration_number").n_unique().alias("est"),
        pl.col("inspection_start_date").n_unique().alias("dates"),
        pl.col("address").n_unique().alias("addr"),
        pl.col("location").n_unique().alias("loc"))
    say(f"- establishments per inspection number: one {pct(float((g['est'] == 1).mean()))}, "
        f"median {int(g['est'].median())}, max {int(g['est'].max())}; inspection number + "
        f"establishment pairs {mc.select(['inspection_number', 'registration_number']).unique().height:,}")
    multi = g.filter(pl.col("est") > 1)
    say(f"- of the {multi.height:,} numbers naming several establishments: one date "
        f"{pct(float((multi['dates'] == 1).mean()))}, one address "
        f"{pct(float((multi['addr'] == 1).mean()))}, one point {pct(float((multi['loc'] == 1).mean()))}")
    for a in ("inspection_start_date", "inspection_type", "status"):
        say(f"  - {determines(mc, 'inspection_number', a)}")
        say(f"  - {determines(mc, ['inspection_number', 'registration_number'], a)}")
    pre = mc.with_columns(pl.col("inspection_number").str.extract(r"^(\d+)-", 1).alias("p"),
                          pl.col("inspection_start_date").str.slice(2, 2).alias("yy"))
    ok = pre.drop_nulls("p")
    say(f"- numbers shaped `<nn>-<n>`: {pct(ok.height / mc.height)} of rows; prefix equals the "
        f"two-digit year of the inspection date on {pct(float((ok['p'] == ok['yy']).mean()))}")
    say()
    say("### Codes of organisational units that have a description column")
    br = read(root / "operational-records/batonrouge-purchase-orders/batonrouge-purchase-orders.csv",
              ["dept_num", "dept_name", "cost_center", "cost_center_name", "vendor_name_1"])
    for c, d in (("dept_num", "dept_name"), ("cost_center", "cost_center_name")):
        describe(br, c, examples=True)
        say(f"  - {determines(br, c, d)}")
        say(f"  - {determines(br, d, c)}")
    say(f"  - {determines(br, 'cost_center', 'dept_num')}")
    say(f"  - cost_center equal to dept_num on {pct(float((br['cost_center'] == br['dept_num']).mean()))}"
        f" of rows; cost_center_name equal to dept_name on "
        f"{pct(float((br['cost_center_name'] == br['dept_name']).mean()))}")
    la = read(root / "operational-records/la-parking-citations-2025q1/la-parking-citations-2025q1.csv",
              ["agency", "agency_desc", "route", "violation_code"])
    describe(la, "agency", examples=True)
    say(f"  - {determines(la, 'agency', 'agency_desc')}")
    say(f"  - {determines(la, 'agency_desc', 'agency')}")
    say(f"  - {determines(la, 'route', 'agency')}")
    sb = read(root / "health-finance/sba-7a-loans/FOIA_7a_FY2020_Present_asof_260930.csv",
              ["FranchiseCode", "FranchiseName", "NaicsCode", "LocationID", "BankName"])
    say(f"  - {determines(sb, 'FranchiseCode', 'NaicsCode')}")
    describe(sb, "LocationID")
    say(f"  - {determines(sb, 'LocationID', 'BankName')}")
    say()
    say("### Whole-file level counts for evidence texts taken from the sample")
    hm = read(root / "health-finance/hmda-de-2022/hmda_2022_de.csv", ["lei"])
    describe(hm, "lei")
    sf = read(root / "operational-records/sf-fire-ems-calls-2023h1/sf-fire-ems-calls-2023h1.csv",
              ["unit_id"])
    say(f"- sf-fire `unit_id`: {sf['unit_id'].n_unique():,} values over {sf.height:,} rows")
    say()


SECTIONS: dict[str, Callable[[Path], None]] = {
    "bts": bts, "brpo": brpo, "fdic": fdic, "sba": sba, "laparking": laparking,
    "mcfood": mcfood, "seacode": seacode, "sf311": sf311, "sffire": sffire, "sfbiz": sfbiz,
    "ctnurse": ctnurse, "nhtsa": nhtsa, "bls": bls, "epa": epa, "usgs": usgs,
    "cmscost": cmscost, "followup": followup,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", help="section names: " + ", ".join(SECTIONS))
    ap.add_argument("--root")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    root = data_root(a.root)
    say("# Review statistics")
    say()
    say("Generated by `review_stats.py`. Counts and shapes only; no value of a column that is "
        "or may be personal.")
    say()
    for name, fn in SECTIONS.items():
        if a.only and name not in a.only:
            continue
        print(f"{name} ...", file=sys.stderr, flush=True)
        fn(root)
    text = "\n".join(OUT) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
