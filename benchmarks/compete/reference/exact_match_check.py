"""Exact copies of training rows: chance matches versus injected copies (fabricated tables).

Two fabricated order tables are drawn from a known population:

* ``low``: five columns with small category sets and coarse numbers (about 7,000 possible
  rows, most of the mass on a few hundred), so synthetic rows equal real rows by chance;
* ``high``: the same plus an amount with cents and an order date, so chance matches are rare.

Each table has an ``order_id`` identifier, 40,000 training rows and 10,000 holdout rows (the
benchmark's 80/20 split). Synthetic rows come from

* ``fresh``: new draws from the population (a generator that copies nothing);
* ``ectype``: Ectype fitted on the training rows with the defaults (only for ``low``, where
  chance matches are expected);
* ``fresh+copies``: fresh draws in which a share of the rows (1%, 0.1%, 0.01%) is replaced by
  copies of random training rows.

Every case is scored with :func:`ectype.privacy.nn_distance_ratio` at the suite's defaults
(identifier left out, as :func:`run_privacy_suite` does for fitted generators) with the number of
synthetic rows equal to the training rows, and once more with ten times as many synthetic rows.
Each line of the output records the size-matched exact-match fields that existed before (and
the level they give) and the full-frame test (train matches, expected matches, z, the indicator
``exact_match_beyond_chance``) at the suite's level (``EXACT_MATCH_P``, ``EXACT_MATCH_Z``).

``--null-reps N`` adds ``N`` more runs of fresh rows (copying nothing) per table and sample
size, to count false alarms. The summary also counts the runs in the suggestive band
(``exact_match_suggestive``: significant at one-sided p < 0.01 but not at the suite's level;
no risk raised) and, for comparison, the runs the earlier level (one-sided p < 0.01,
z > 2.326) would have flagged.

``--null-sweep N`` runs only ``N`` copy-nothing samples of the high-variety table at 40,000
synthetic rows (seeds apart from the main run) and prints how many land in each band, to
measure the false-alarm and suggestive shares directly.

``--null-sim N`` simulates the test itself under its null: 50,000 distinct real rows split
40,000 / 10,000 at random, and 40,000 synthetic rows of which a fixed number (10, 100, 1,000,
10,000) equal some real row by chance, chosen without regard to the split. It prints, per
number of chance matches, the share of ``N`` runs flagged and in the suggestive band. With few
chance matches the z score cannot reach either level (all matches in train gives at most
``0.5 * sqrt(m)``), so the shares depend on how many rows match by chance.

Usage::

    python benchmarks/compete/reference/exact_match_check.py --out results/exact_match.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from ectype.privacy import nn_distance_ratio
from ectype.privacy.report import EXACT_MATCH_P, EXACT_MATCH_Z, _level

N_TRAIN, N_HOLDOUT = 40_000, 10_000
RATES = (0.01, 0.001, 0.0001)
#: the level before 0.2 (one-sided p < 0.01), kept in the summary for comparison
EARLIER_Z = 2.326
REGIONS = ["north", "south", "east", "west", "central"]
CHANNELS = ["web", "store", "phone"]
CATEGORIES = ["books", "music", "garden", "toys", "tools", "food", "games", "office"]
PRICES = np.array([5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200], dtype=np.int64)


def population(n: int, rng: np.random.Generator, variety: str) -> pl.DataFrame:
    """``n`` fabricated orders; ``variety`` is ``"low"`` or ``"high"``."""
    region = rng.choice(REGIONS, n, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    channel = rng.choice(CHANNELS, n, p=[0.6, 0.3, 0.1])
    cat_i = rng.choice(len(CATEGORIES), n, p=[0.25, 0.15, 0.15, 0.12, 0.1, 0.1, 0.08, 0.05])
    quantity = np.minimum(1 + rng.poisson(0.6, n), 6)
    price_i = np.clip(cat_i + rng.integers(-1, 3, n) + 2, 0, len(PRICES) - 1)
    df = pl.DataFrame({
        "region": region,
        "channel": channel,
        "category": np.asarray(CATEGORIES)[cat_i],
        "quantity": quantity.astype(np.int64),
        "unit_price": PRICES[price_i],
    })
    if variety == "high":
        amount = np.round(PRICES[price_i] * quantity * rng.lognormal(0.0, 0.15, n), 2)
        day = rng.integers(0, 730, n)
        df = df.with_columns(pl.Series("amount", amount),
                             (pl.lit(np.datetime64("2024-01-01")).cast(pl.Date)
                              + pl.duration(days=pl.Series(day))).alias("order_date"))
    return df


def with_ids(df: pl.DataFrame, start: int) -> pl.DataFrame:
    return df.with_columns(pl.Series("order_id", np.arange(start, start + df.height)))


def inject(syn: pl.DataFrame, train: pl.DataFrame, rate: float,
           rng: np.random.Generator) -> pl.DataFrame:
    """Replace ``round(rate * len(syn))`` random synthetic rows by random training rows."""
    n_copy = int(round(rate * syn.height))
    if n_copy == 0:
        return syn
    cols = syn.columns
    keep = np.ones(syn.height, dtype=bool)
    keep[rng.choice(syn.height, n_copy, replace=False)] = False
    copies = train.select(cols)[rng.choice(train.height, n_copy, replace=False)]
    return pl.concat([syn.filter(pl.Series(keep)), copies])


def score(train: pl.DataFrame, holdout: pl.DataFrame, syn: pl.DataFrame) -> dict[str, object]:
    d = nn_distance_ratio(train, holdout, syn, seed=0, exclude=["order_id"], n_permutations=0)
    excess = d.excess_exact_match_rate
    gated = excess if excess > d.exact_match_noise or excess == 0 else None
    return {
        "n_synthetic": syn.height,
        "size_matched": {
            "exact_match_rate": d.exact_match_rate,
            "holdout_exact_match_rate": d.holdout_exact_match_rate,
            "excess_exact_match_rate": excess,
            "exact_match_noise": d.exact_match_noise,
            "level": _level("excess_exact_match_rate", gated),
        },
        "full": {
            "train_match_count": d.train_match_count,
            "holdout_match_count": d.holdout_match_count,
            "train_match_expected": d.train_match_expected,
            "train_match_sd": d.train_match_sd,
            "exact_match_z": d.exact_match_z,
            "exact_match_beyond_chance": d.exact_match_beyond_chance,
            "exact_match_suggestive": d.exact_match_suggestive,
            "exact_match_suggested_n_synthetic": d.exact_match_suggested_n_synthetic,
            "level": _level("exact_match_beyond_chance", d.exact_match_beyond_chance),
            "exact_match_detectable_rate": d.exact_match_detectable_rate,
            "level_p": EXACT_MATCH_P,
            "level_z": EXACT_MATCH_Z,
        },
        "statement": d.exact_match_statement(),
    }


def ectype_generator(train: pl.DataFrame):  # -> ectype.Generator
    import ectype

    return ectype.Generator.from_fingerprint(ectype.fit(train))


def summarise(lines: list[dict]) -> list[dict]:
    """Share of repetitions flagged by each check, per table, sample size, source and rate."""
    groups: dict[tuple, list[dict]] = {}
    for rec in lines:
        key = (rec["table"], rec["n_synthetic"], rec["source"], rec["rate"])
        groups.setdefault(key, []).append(rec)
    out = []
    for (table, n_syn, source, rate), recs in groups.items():
        est = [r["full"]["exact_match_beyond_chance"] or 0.0 for r in recs]
        out.append({
            "table": table, "n_synthetic": n_syn, "source": source, "rate": rate,
            "reps": len(recs),
            "size_matched_flagged": sum(r["size_matched"]["level"] != "low" for r in recs),
            "size_matched_excess_mean": float(np.mean(
                [r["size_matched"]["excess_exact_match_rate"] for r in recs])),
            "full_flagged": sum(r["full"]["level"] != "low" for r in recs),
            "full_suggestive": sum(bool(r["full"]["exact_match_suggestive"]) for r in recs),
            "full_flagged_at_earlier_level": sum(
                (r["full"]["exact_match_z"] or 0.0) > EARLIER_Z for r in recs),
            "full_z_mean": float(np.mean([r["full"]["exact_match_z"] for r in recs])),
            "full_estimate_mean": float(np.mean(est)),
            "train_match_mean": float(np.mean([r["full"]["train_match_count"] for r in recs])),
            "expected_mean": float(np.mean([r["full"]["train_match_expected"] for r in recs])),
            "detectable_rate": float(np.mean(
                [r["full"]["exact_match_detectable_rate"] for r in recs])),
        })
    return out


def null_simulation(n_runs: int, out: Path) -> None:
    """The test under its null, with a given number of chance matches (see the module text)."""
    from ectype.privacy.attacks import exact_match_test
    from ectype.privacy.report import DCRResult

    rows = []
    pool = np.arange(N_TRAIN + N_HOLDOUT, dtype=np.uint64)
    outside = np.arange(10**9, 10**9 + N_TRAIN, dtype=np.uint64)
    for matches in (10, 100, 1_000, 10_000):
        rng = np.random.default_rng([6_000_000, matches])
        flagged = suggestive = 0
        for _ in range(n_runs):
            perm = rng.permutation(pool)
            h_tr, h_ho = perm[:N_TRAIN], perm[N_TRAIN:]
            h_syn = np.concatenate([rng.choice(pool, matches, replace=False),
                                    outside[: N_TRAIN - matches]])
            r = exact_match_test(h_syn, h_tr, h_ho)
            d = DCRResult(median_ratio=1.0, closer_to_train_share=0.5, exact_match_rate=0.0,
                          holdout_exact_match_rate=0.0, median_dcr_train=1.0,
                          median_dcr_holdout=1.0, n_reference=N_HOLDOUT, n_synthetic=N_TRAIN,
                          **r)
            flagged += d.exact_match_beyond_chance is not None
            suggestive += bool(d.exact_match_suggestive)
        rows.append({"chance_matches": matches, "runs": n_runs, "flagged": flagged,
                     "suggestive": suggestive})
        print(json.dumps(rows[-1]), flush=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def null_sweep(n_runs: int, out: Path) -> None:
    """Copy-nothing runs only: the share flagged, in the suggestive band and within chance."""
    rng = np.random.default_rng(200)
    train = with_ids(population(N_TRAIN, rng, "high"), 0)
    holdout = with_ids(population(N_HOLDOUT, rng, "high"), N_TRAIN)
    counts = {"flagged": 0, "suggestive": 0, "within": 0}
    with out.open("w", encoding="utf-8") as f:
        for rep in range(n_runs):
            r = np.random.default_rng([5_000_000, rep])
            rec = score(train, holdout, with_ids(population(N_TRAIN, r, "high"), 10**7))
            full = rec["full"]
            band = ("flagged" if full["level"] != "low" else
                    "suggestive" if full["exact_match_suggestive"] else "within")
            counts[band] += 1
            f.write(json.dumps({"table": "high", "source": "fresh", "rate": 0.0, "rep": rep,
                                "n_synthetic": N_TRAIN, "z": full["exact_match_z"],
                                "band": band}) + "\n")
    print(json.dumps({"runs": n_runs, **counts}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, help="per-group summary (JSON lines)")
    ap.add_argument("--reps", type=int, default=5, help="repetitions per injected rate")
    ap.add_argument("--null-reps", type=int, default=0,
                    help="extra runs of fresh rows (copying nothing) per table and size")
    ap.add_argument("--no-ectype", action="store_true", help="skip the Ectype fit")
    ap.add_argument("--null-sim", type=int, default=0,
                    help="only simulate the test under its null, N runs per match count")
    ap.add_argument("--null-sweep", type=int, default=0,
                    help="only N copy-nothing runs (high table, 40,000 synthetic rows)")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[dict] = []
    if args.null_sim:
        null_simulation(args.null_sim, args.out)
        return
    if args.null_sweep:
        null_sweep(args.null_sweep, args.out)
        return

    def emit(rec: dict) -> None:
        lines.append(rec)
        f = rec["full"]
        print(rec["table"], rec["n_synthetic"], rec["source"], rec["rate"], rec["rep"],
              "| size-matched", rec["size_matched"]["level"],
              f"| full {f['train_match_count']} vs {f['train_match_expected']:.1f}"
              f" z={f['exact_match_z']:.2f} {f['level']}", flush=True)

    for variety, mults in (("low", (1, 10)), ("high", (1, 10, 25))):
        rng = np.random.default_rng(100 if variety == "low" else 200)
        train = with_ids(population(N_TRAIN, rng, variety), 0)
        holdout = with_ids(population(N_HOLDOUT, rng, variety), N_TRAIN)
        base = {"table": variety, "n_train": N_TRAIN, "n_holdout": N_HOLDOUT}
        gen = None
        if not args.no_ectype:
            t0 = time.perf_counter()
            gen = ectype_generator(train)
            base_fit = round(time.perf_counter() - t0, 1)
        for mult in mults:
            n_syn = mult * N_TRAIN
            for rep in range(args.reps):
                r = np.random.default_rng(1000 * mult + rep + (0 if variety == "low" else 7))
                fresh = with_ids(population(n_syn, r, variety), 10**7)
                emit({**base, "source": "fresh", "rate": 0.0, "rep": rep,
                      **score(train, holdout, fresh)})
                for rate in RATES:
                    emit({**base, "source": "fresh+copies", "rate": rate, "rep": rep,
                          **score(train, holdout, inject(fresh, train, rate, r))})
            for rep in range(args.reps, args.reps + args.null_reps):
                r = np.random.default_rng(1000 * mult + rep + (0 if variety == "low" else 7))
                fresh = with_ids(population(n_syn, r, variety), 10**7)
                emit({**base, "source": "fresh", "rate": 0.0, "rep": rep,
                      **score(train, holdout, fresh)})
            if gen is not None:
                syn = gen.generate(n_syn, seed=0)
                emit({**base, "source": "ectype", "rate": 0.0, "rep": 0, "fit_s": base_fit,
                      **score(train, holdout, syn)})
    with args.out.open("w", encoding="utf-8") as f:
        for rec in lines:
            f.write(json.dumps(rec) + "\n")
    summary = summarise(lines)
    if args.summary:
        with args.summary.open("w", encoding="utf-8") as f:
            for row in summary:
                f.write(json.dumps(row) + "\n")
    for row in summary:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
