"""Score a deidentified CSV with NIST SDNist and keep the comparable numbers.

Runs in ``.venv-sdnist``. It calls SDNist's own report function with ``download=False`` (the
excerpts must already be on disk) and ``show_report=False`` (the command-line tool opens a web
browser). SDNist writes ``report.json``, ``ui.json`` and an HTML page into ``--report-dir``;
this script then appends a summary line to ``--out``:

* k-marginal score (0 to 1000; 1000 means every 3-way marginal of the target matches);
* propensity mean squared error (0 means a classifier cannot tell the two tables apart);
* unique exact matches: target records unique in the target (on all compared features) that
  appear unchanged in the deidentified data, as a count and percentage;
* apparent matches on the quasi-identifiers SDNist uses.

Usage::

    .venv-sdnist/Scripts/python -I benchmarks/compete/reference/sdnist_report.py \\
        --deid <work>/sdnist/ectype_ma2019.csv --target MA \\
        --data-root <downloads>/diverse_communities_data_excerpts \\
        --report-dir <work>/sdnist/report_ma2019 --out <results>/sdnist.jsonl --label ectype
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _find(obj: Any, key: str) -> list[Any]:
    """Every value stored under ``key`` anywhere in a nested JSON object."""
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                hits.append(v)
            hits.extend(_find(v, key))
    elif isinstance(obj, list):
        for v in obj:
            hits.extend(_find(v, key))
    return hits


def summarise(report: dict[str, Any], report_dir: Path) -> dict[str, Any]:
    """The numbers of ``report.json`` that published SDNist reports also show."""
    import csv

    km = report.get("k_marginal", {}).get("k_marginal_synopsys", {})
    uem = report.get("unique_exact_matches", {})
    desc = report.get("data_description", {})
    out: dict[str, Any] = {
        "target_records": desc.get("target", {}).get("records"),
        "target_features": desc.get("target", {}).get("features"),
        "deid_records": desc.get("deid", {}).get("records"),
        "deid_features_scored": desc.get("deid", {}).get("features"),
        "k_marginal_score": km.get("k_marginal_score"),
        "sub_sampling_equivalent": km.get("sub_sampling_equivalent"),
        "pmse": report.get("propensity mean square error", {}).get("pmse_score"),
        "uem_matched": uem.get("records matched in target data"),
        "uem_percent": uem.get("percent records matched in target data"),
        "unique_target_records": uem.get("unique target records"),
        "created_on": report.get("created_on"),
    }
    am = report.get("apparent_match_distribution", {}).get("unique_matched_percents")
    if am and (report_dir / am).exists():
        with (report_dir / am).open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        pct = [float(r["percent_match"]) for r in rows]
        quasi = [c for c in (rows[0].keys() if rows else []) if c and not c.endswith(("_x", "_y"))
                 and c != "percent_match"]
        out["apparent_matches"] = len(rows)
        out["apparent_match_quasi_ids"] = quasi
        out["apparent_matches_percent_match_mean"] = sum(pct) / len(pct) if pct else None
        out["apparent_matches_all_features_equal"] = sum(v >= 100.0 for v in pct)
    return out


def main() -> None:
    from sdnist.load import TestDatasetName
    from sdnist.report.__main__ import run
    from sdnist.version import __version__

    names = {"MA": TestDatasetName.ma2019, "TX": TestDatasetName.tx2019,
             "NATIONAL": TestDatasetName.national2019}
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--deid", type=Path, required=True)
    ap.add_argument("--target", choices=sorted(names), default="MA")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--report-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="ectype")
    args = ap.parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    run(synthetic_filepath=args.deid, output_directory=args.report_dir,
        dataset_name=names[args.target], data_root=args.data_root,
        labels_dict={"method": args.label}, download=False, show_report=False)
    report = json.loads((args.report_dir / "report.json").read_text(encoding="utf-8"))
    rec = {"label": args.label, "target": names[args.target].name, "sdnist_version": __version__,
           **summarise(report, args.report_dir)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1)[:4000])


if __name__ == "__main__":
    main()
