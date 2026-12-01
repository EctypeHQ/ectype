"""Detectors part B (ADR-0031, 0.3.2), place 5: the probe of a sum's ``fallback`` weights.

For every plant of ``tests/unit/test_below_minimum_sums.py`` (both policies, k = 1 and
k = m - 1) against its control, one line: the sums' ``fallback`` of plant and control and
whether the sums' records are equal with the ``fallback`` field INCLUDED in the comparison
(``shuffled_hold_rate`` still left out). The question of 2026-11-30: after the
rows that are none for a sum leave the fallback's fit, is the field identical?

    python benchmarks/tools/detectors_b_fallback.py OUT.txt
"""

from __future__ import annotations

import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "unit"))
warnings.simplefilter("ignore")

import ectype  # noqa: E402


def records(fp, leave_out=("shuffled_hold_rate",)):
    m = fp.manifest.model_dump(mode="json")
    sums = [{k: v for k, v in s.items() if k not in leave_out}
            for s in m["model"].get("sums", []) if s.get("mode") != "ratio"]
    diag = dict((m.get("diagnostics") or {}).get("sums") or {})
    for key in ("applied", "not_selected", "rejected"):
        if key in diag:
            diag[key] = [{k: v for k, v in r.items() if k not in leave_out}
                         for r in diag[key]]
    return sums, diag


def main(argv: list[str]) -> int:
    import test_below_minimum_sums as t
    out_path = argv[0]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    same_all = True
    with open(out_path, "w", encoding="utf-8") as out:
        print("engine", ectype.__file__, file=out, flush=True)
        for kind, make in t.TABLES.items():
            for policy in t.POLICIES:
                for k in t.ks(policy):
                    fp, fc = t.fit(policy, make(k, True)), t.fit(policy, make(k, False))
                    rp, rc = records(fp), records(fc)
                    fbp = [s.get("fallback") for s in rp[0]]
                    fbc = [s.get("fallback") for s in rc[0]]
                    same = rp == rc
                    same_fb = fbp == fbc
                    same_all &= same
                    print(f"{kind} {policy} k={k} records_equal={same} fallback_equal="
                          f"{same_fb} plant={fbp} control={fbc}", file=out, flush=True)
        print("all_equal", same_all, file=out, flush=True)
    print("all_equal", same_all)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
