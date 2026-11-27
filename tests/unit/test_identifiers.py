

def test_identifier_column_keeps_its_share_of_empty_cells():
    import numpy as np
    import polars as pl

    import ectype

    rng = np.random.default_rng(3)
    n = 6000
    ref = [None if rng.random() < 0.4 else f"REF-{i:07d}" for i in range(n)]
    df = pl.DataFrame({"parent_ref": ref, "x": rng.normal(size=n)})
    fp = ectype.Profiler(overrides={"parent_ref": {"role": "identifier"}}).fit(df)
    out = ectype.Generator(fp).generate(n, seed=5)
    share = out["parent_ref"].null_count() / n
    assert abs(share - 0.4) < 0.03
    filled = out["parent_ref"].drop_nulls()
    assert filled.n_unique() == filled.len()                      # still unique where present
    assert not set(filled.to_list()) & {r for r in ref if r}      # and never a real value
    checks = {c.name: c.passed for c in ectype.validate(fp, out).structural}
    assert checks["identifiers"]                                  # the validator accepts it
    full = out.with_columns(pl.col("parent_ref").fill_null("REF-x"))
    assert not {c.name: c.passed for c in ectype.validate(fp, full).structural}["identifiers"]
    again = ectype.Generator(fp).generate(n, seed=5)
    assert out.equals(again)                                      # deterministic for a seed
