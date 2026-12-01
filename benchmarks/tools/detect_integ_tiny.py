"""A review probe (integ_tiny.py, a tracked copy for a remote machine): what a small table's fractional column becomes. Fabricated."""
import warnings

import numpy as np
import polars as pl

import ectype

warnings.simplefilter("ignore")
print(ectype.__file__)
for n in (8, 15, 30, 200):
    for policy in ("standard", "strict"):
        r = np.random.default_rng(n)
        price = np.round(r.lognormal(3, 0.5, n), 2)
        df = pl.DataFrame({"price": price, "qty": r.poisson(4, n).astype(np.int64)})
        try:
            fp = ectype.Profiler(policy, seed=0).fit(df)
        except Exception as exc:  # noqa: BLE001
            print(n, policy, "FIT ERROR", type(exc).__name__, str(exc)[:80])
            continue
        man = fp.manifest.model_dump(mode="json")
        col = [c for c in man["columns"] if c["name"] == "price"][0]
        m = man["model"]["marginals"].get("price", {})
        out = ectype.Generator(fp).generate(2000, seed=1)["price"].to_numpy()
        frac = float(np.mean(out != np.round(out)))
        print(n, policy, col["logical_type"], "integer_valued", col.get("integer_valued"),
              "kind", m.get("kind"), {k: v for k, v in m.get("params", {}).items()
                                      if not isinstance(v, (dict, list))},
              "generated with a fraction", round(frac, 3),
              "mean", round(float(np.mean(out)), 2), "source mean", round(float(price.mean()), 2))
# a mostly-zero amount: 995 zeros and 5 fractional values
r = np.random.default_rng(1)
v = np.zeros(1000)
v[:5] = [12.5, 3.25, 7.75, 100.1, 55.5]
df = pl.DataFrame({"fee": v, "x": r.normal(0, 1, 1000)})
for policy in ("standard", "strict"):
    fp = ectype.Profiler(policy, seed=0).fit(df)
    man = fp.manifest.model_dump(mode="json")
    col = [c for c in man["columns"] if c["name"] == "fee"][0]
    print("fee", policy, col["logical_type"], col.get("integer_valued"),
          man["model"]["marginals"].get("fee", {}).get("kind"))
