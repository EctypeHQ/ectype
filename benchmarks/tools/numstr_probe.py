"""The numeric-strings table of tests/unit/test_review_fixes_remaining.py: stored kinds, the
encoding mark, and the failing calibration targets of 500 generated rows, as fitted and with
the inward mark stripped (item 3(b) of the fix branch; for the rented machine)."""
import warnings

import numpy as np
import polars as pl

warnings.simplefilter("ignore")
import ectype  # noqa: E402
from ectype.generation.generator import Generator  # noqa: E402
from ectype.profiler import Profiler  # noqa: E402
from ectype.validation.validator import validate  # noqa: E402

print(ectype.__file__, flush=True)
rng = np.random.default_rng(0)
n = 400
a = rng.integers(0, 100, n)
b = np.round(rng.normal(50, 10, n), 1)
c = np.round(rng.uniform(1, 99, n), 1)
df = pl.DataFrame({"a": [None if i % 37 == 0 else str(v) for i, v in enumerate(a)],
                   "b": [str(v) for v in b],
                   "c": ["N/A" if i % 25 == 0 else f"{v}%" for i, v in enumerate(c)]})
fp = Profiler(seed=0).fit(df)
for col in ("a", "b", "c"):
    s = fp.manifest.model.marginals[col]
    print(col, s.kind, {k: v for k, v in s.params.items() if "bound" in k}, fp.manifest.model.encodings[col].params.get("inward"))
def run(f, label):
    out = Generator(f).generate(500, seed=1)
    rep = validate(f, out)
    print(label, rep.calibration.n_passed, "of", rep.calibration.n)
    for r in rep.calibration.results:
        if not r.passed:
            print("   FAIL", r.id, getattr(r, "observed", None), getattr(r, "expected", None))
run(fp, "as fitted")
g = fp.copy()
for s in g.manifest.model.encodings.values():
    s.params.pop("inward", None)
run(g, "without inward")
