"""A fabricated customer table for identifier and stand-in shapes (ADR-0019).

Every name, address, domain and number is made up; the words are random syllables. The table
reproduces three findings of a first-time-user test of 0.1.0:

* ``customer_id`` is a key with a constant prefix (``CUST-004127``);
* ``email`` holds one e-mail address per row, at common providers, at employers with many
  addresses and at small domains with one to three addresses each;
* ``company_name`` and ``company_phone`` (one phone per company) and ``sales_rep_name`` are
  personal columns whose values repeat; the companies follow a power law, so about a third
  of the rows name a company seen fewer than ten times.

``region``, ``plan`` and ``annual_spend`` depend on the company. ``make_table`` is
deterministic for a given ``n`` and ``seed``.
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = ["COMMON_PROVIDERS", "make_table", "population"]

_SYL = ["ba", "ce", "di", "fo", "gu", "ha", "ke", "li", "mo", "nu", "pa", "re", "si", "to",
        "vu", "wa", "ze", "lor", "ten", "mar", "vin", "sol", "dar", "kel"]
_ORG_SUFFIX = ["Ltd", "Group", "Partners", "Holdings", "Labs", "Works", "Trading", "& Co"]
#: (domain, share of all addresses): providers that hold mail for many unrelated people
COMMON_PROVIDERS = (("gmail.com", 0.30), ("yahoo.com", 0.12), ("outlook.com", 0.08),
                    ("hotmail.com", 0.06), ("icloud.com", 0.04))
_REGIONS = np.array(["north", "south", "east", "west", "central"])
_PLANS = np.array(["basic", "pro", "enterprise"])


def _word(r: np.random.Generator, lo: int = 2, hi: int = 4) -> str:
    return "".join(_SYL[i] for i in r.integers(0, len(_SYL), r.integers(lo, hi)))


def population(k_companies: int = 9000, k_reps: int = 300, k_employers: int = 40,
               k_small: int = 6000) -> dict[str, list[str]]:
    """The fabricated companies, phones, sales reps and e-mail domains (fixed, whatever the
    sample)."""
    r = np.random.default_rng(20261127)
    companies: list[str] = []
    seen: set[str] = set()
    while len(companies) < k_companies:
        c = f"{_word(r).capitalize()} {_ORG_SUFFIX[r.integers(0, len(_ORG_SUFFIX))]}"
        if c not in seen:
            seen.add(c)
            companies.append(c)
    phones = [f"({r.integers(201, 989)}) {r.integers(200, 999)}-{i:04d}"
              for i in range(k_companies)]
    reps = sorted({f"{_word(r, 2, 3).capitalize()} {_word(r).capitalize()}"
                   for _ in range(k_reps * 2)})[:k_reps]
    employers = sorted({f"{_word(r, 2, 3)}corp.com" for _ in range(k_employers * 2)}
                       )[:k_employers]
    small = sorted({f"{_word(r, 2, 4)}.{['net', 'org', 'io', 'co.uk'][r.integers(0, 4)]}"
                    for _ in range(k_small * 2)})[:k_small]
    return {"companies": companies, "phones": phones, "reps": reps, "employers": employers,
            "small_domains": small}


def _emails(n: int, r: np.random.Generator, pop: dict[str, list[str]]) -> list[str]:
    providers = [d for d, _ in COMMON_PROVIDERS]
    p_common = np.array([s for _, s in COMMON_PROVIDERS])
    share_common, share_employer = float(p_common.sum()), 0.25
    kind = r.choice(3, n, p=[share_common, share_employer, 1 - share_common - share_employer])
    employer_w = 1.0 / np.arange(1, len(pop["employers"]) + 1) ** 0.5
    small = pop["small_domains"]
    out: list[str] = []
    used: set[str] = set()
    for k in kind:
        if k == 0:
            domain = providers[r.choice(len(providers), p=p_common / share_common)]
        elif k == 1:
            domain = pop["employers"][r.choice(len(employer_w), p=employer_w / employer_w.sum())]
        else:
            domain = small[int(r.integers(0, len(small)))]
        first, last = _word(r, 2, 3), _word(r, 2, 4)
        style = r.integers(0, 4)
        local = (f"{first}.{last}" if style == 0 else f"{first}{last}" if style == 1
                 else f"{first[0]}{last}" if style == 2 else f"{first}_{last}")
        if r.random() < 0.3:
            local += str(r.integers(1, 99))
        address = f"{local}@{domain}"
        while address in used:
            address = f"{local}{r.integers(100, 999)}@{domain}"
        used.add(address)
        out.append(address)
    return out


def make_table(n: int = 40_000, seed: int = 7) -> pl.DataFrame:
    """``n`` fabricated customers (at most 60,000)."""
    if n > 60_000:
        raise ValueError("the fixture is meant for tables of at most 60,000 rows")
    pop = population()
    r = np.random.default_rng(seed)
    k = len(pop["companies"])
    w = 1.0 / np.arange(1, k + 1) ** 1.05
    who = r.choice(k, n, p=w / w.sum())
    home = np.random.default_rng(99).integers(0, len(_REGIONS), k)
    region = np.where(r.random(n) < 0.8, home[who], r.integers(0, len(_REGIONS), n))
    size_rank = np.argsort(np.argsort(-np.bincount(who, minlength=k)))
    plan_p = np.where(size_rank[who] < 50, 2, np.where(size_rank[who] < 600, 1, 0))
    plan = np.where(r.random(n) < 0.7, plan_p, r.integers(0, 3, n))
    spend = np.round(r.lognormal(6.5 + 0.8 * plan, 0.6), 2)
    rep_w = 1.0 / np.arange(1, len(pop["reps"]) + 1) ** 0.8
    rep = r.choice(len(pop["reps"]), n, p=rep_w / rep_w.sum())
    ids = np.sort(r.choice(np.arange(100, 100 + int(n * 1.15)), n, replace=False))
    return pl.DataFrame({
        "customer_id": [f"CUST-{i:06d}" for i in ids],
        "email": _emails(n, r, pop),
        "company_name": [pop["companies"][i] for i in who],
        "company_phone": [pop["phones"][i] for i in who],
        "sales_rep_name": [pop["reps"][i] for i in rep],
        "region": _REGIONS[region],
        "plan": _PLANS[plan],
        "annual_spend": spend,
    })
