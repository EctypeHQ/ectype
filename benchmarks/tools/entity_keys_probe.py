"""ADR-0031, reading 127: the count of inconsistent keys through ``stored_count``,
end to end (public ``Profiler``, fit and 200 generated rows). A firm -> phone relationship
of 12,000 fabricated rows with a leak confined to ``bad`` of ``k`` firms (each leaky firm
about 3% of its rows off, so each is inconsistent on its own and the exceptions lie between
the stray and the dirty limit). Prints, per policy: kept firms, leaky firms, rows off,
whether ``firm_phone`` is an entity attribute with its stored ``consistent_keys``, tier and
rate, or the reason it was refused.

    python -u benchmarks/tools/entity_keys_probe.py
"""

from __future__ import annotations

import numpy as np
import polars as pl

import ectype

print("#", ectype.__file__, flush=True)


def table(k: int, bad: int, n: int = 12_000, leak: float = 0.03, seed: int = 0):
    rng = np.random.default_rng(seed)
    firm = rng.integers(0, k, n)
    phone = firm.copy()
    off = (firm < bad) & (rng.random(n) < leak)
    phone = np.where(off, (firm + 1 + rng.integers(0, k - 1, n)) % k, phone)
    return pl.DataFrame({"firm": [f"{f:05d}" for f in firm],
                         "firm_phone": [f"555-{p:04d}" for p in phone],
                         "x": rng.normal(size=n)}), int(off.sum())


def look(policy: str, df: pl.DataFrame):
    fp = ectype.Profiler(policy, seed=0, overrides={
        "firm_phone": {"logical_type": "categorical", "role": "feature"}}).fit(df)
    ectype.Generator(fp).generate(200, seed=1)
    d = fp.manifest.diagnostics.get("entities", {})
    for t in d.get("applied", []):
        for a in [*t.get("attributes", []), *([t["anchor"]] if t.get("anchor") else [])]:
            if a["attribute"] in ("firm_phone", "firm"):
                return ("GROUP", t.get("key"), a["attribute"], a["consistent_keys"],
                        a.get("tolerance"), a["exception_rate"])
    for r in d.get("not_selected", []):
        if (r.get("key"), r.get("attribute")) == ("firm", "firm_phone"):
            return ("refused", r.get("exception_rate"), r.get("reason", "")[:90])
    return ("none",)


for k, bads in ((32, (0, 9, 10, 19, 20)), (40, (0, 9, 10, 19, 20)), (150, (8, 9, 10))):
    for bad in bads:
        df, off = table(k, bad)
        for policy in ("research", "standard", "strict"):
            print(f"k={k} bad={bad} off_rows={off} {policy}:", look(policy, df), flush=True)
