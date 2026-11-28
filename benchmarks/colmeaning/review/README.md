# The 2026-11 review of the column-meaning labels: the independent check

This folder holds the independent reviewer's record, copied unchanged from the branch
`column-meaning-check`, so that the provenance of the labels sits in one place.

The review had two analysts working one after the other:

1. The first analyst proposed a resolution for each of the 90 items of the review list, with
   evidence (`../REVIEW-PROPOSALS.md`, `../review_proposals.tsv`, `../results/review-stats.md`).
2. The second analyst then worked in two phases. First, without opening the proposals, they
   formed their own verdict on every item from the README rules, the publishers' definitions
   and their own statistics, and committed it as `check_verdicts.tsv` (commit 76fa506,
   `76fa506ecd084fd6e5eb63ea4ae5b1a0aa97fa2b`). Only after that commit did they read the
   proposals. Every disagreement was recomputed, and the final ruling per proposal row was
   written to `check_rulings.tsv` (commit 3ae86e6).
3. The coordinator, acting for the owner, approved the 90 rulings with the reviewer's
   amendments. The approved rulings were then applied to `../labels_src.tsv`. The confidence
   of each ruled field is the lower of the two analysts': `sure` only where both were high.

| File | What it is |
|---|---|
| `CHECK.md` | The reviewer's report: order of work, agreements and disagreements, rules, spot-check of the figures, the sample of unreviewed labels |
| `check_verdicts.tsv` | Phase 1: the blind verdicts, one row per item and field (97 rows, 90 items) |
| `check_rulings.tsv` | Phase 2: the final ruling per proposal row (99) plus one amendment (U12+); `final_value` and `final_conf` are what was applied |

The reviewer's scripts (`check/facts.py`, `spot.py`, `sample40.py`, `rulings.py`) are on the
`column-meaning-check` branch and are not copied here. Paths in `CHECK.md` are relative to
that branch's `benchmarks/colmeaning/` folder.
