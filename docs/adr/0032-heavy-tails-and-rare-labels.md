# ADR-0032: Heavy tails keep their total, and trees see the rarer labels

Status: accepted (2026-12-23).

## Context

In a table of sales by store, product and week, the number of rows per channel was right and
the money per channel was not. On a fabricated table (301,500 rows, 201 stores, one channel
with two stores, 1% of the rows and about a quarter of the money; `standard`) two causes were
separated by reading the generated ranks through the real distribution and the reverse:

1. **The value distribution.** Beyond the policy's clip level (the top 0.5% of the rows under
   `standard`) a quantile grid had an exponential tail. Sales fall off more slowly: the large
   store's money came out at 0.37 of the real amount although its ranks were right (0.98).
2. **The joint model.** While the trees of a text column are grown, a column with more than 16
   labels is reduced to its 15 most frequent labels and one class "other". With 201 stores, 186
   shared that class, so no split could see that the small channel has a store of its own. The
   generated rows of that store came with the other channel's sales; the channel's label was
   corrected afterwards. Its money came out at about 0.3 of the real amount.

## Decision

### 1. A power tail where the rows ask for one

Beyond the clip level the tail is a generalised Pareto tail with a scale and a shape,
`P(X - q > d) = (1 + shape * d / scale) ** (-1 / shape)`, instead of an exponential one, when

- at least ten times the policy's minimum of rows (`min_category_support`) are used for the
  fit, and they are at most 2% of the column's rows;
- twice the gain in log-likelihood over the exponential is at least 12, and the shape is at
  least 0.1 (it is held at 0.8 at most).

The fit is by maximum likelihood with the largest rows, as many as the policy's minimum,
censored: they count, but how far they lie is not read, so fewer rows than the minimum decide
nothing (ADR-0031). No extreme value is stored. The tail ends where less than one row of a
table of the source's size is expected.

Columns without such a tail store what they stored before. A file with a power tail names
`power_tail` in `requires` (ADR-0028): a reader without the shape would draw an exponential
tail. `FORMAT_VERSION` is unchanged. Dates are as before.

`research` clips nothing: its grid ran in a straight line from the 99.9% point to the largest
value, which holds far too many large values (the table above came out at 1.6 times its total).
Where the rows ask for a power tail by the same test, that stretch is one, and it still ends at
the largest value. The smallest values are treated alike.

### 2. The rarer labels are dealt over eight classes

The labels beyond the 15 most frequent are dealt by position over eight classes instead of one
while the tree is grown and pruned, under every policy. The leaves store what they always did.
Fits under `research` of a table with such a column therefore differ from those of 0.3.3.

### 3. A small group that differs clearly is split off while it is whole

A greedy tree first takes the splits that gain most over all rows. A group of 1% of the rows is
cut along them, and pruning then finds its pieces too small to keep. Before the tree of a
continuous column is grown, a group of at most 5% of the rows and at least ten times the leaf
minimum is split off when the split gains at least 0.25 per row of the group, the most distinct group first; at most eight
times. Pruning judges these splits like any other.

## What was measured

Error of the generated total against the distribution's own (fabricated columns, `standard`,
median of 6 fits of 300,000 rows): log-normal with a sigma of 2 from 8.8% to 1.8%, Pareto with
an exponent of 2 from 4.2% to 0.4%. Of 26 exponential, 26 normal, 26 uniform and 26 gamma
columns (30,000 and 300,000 rows) none got a power tail.

The table above, three seeds, generated amount over the real one:

| | before | after |
| --- | --- | --- |
| whole table | 0.83 to 0.86 | 0.98 to 1.04 |
| the large store of the small channel | 0.35 to 0.39 | 0.87 to 1.03 |
| its small store | 0.24 to 0.35 | 1.21 to 1.32 |

Without the third decision the small store came out at 1.16 to 2.10. Its amount still tends to
be too high.

The whole table under `research`, three seeds: 0.98 (1.62 before, one seed).

On the 30 public development tables (first split, `standard`), 11 give the same readings as
0.3.3. A classifier tells the rows apart less well on BTS on-time (0.723 to 0.680), San Francisco
fire calls (0.921 to 0.897) and CMS inpatient (0.922 to 0.914), and on the columns it can
judge of EPA PM2.5 (0.746 to 0.693) and San Francisco 311 (0.675 to 0.633). The largest rise,
0.789 to 0.802 on the Connecticut nursing registry, did not repeat on four further splits. No
membership reading rose by more than 0.0022.

**A price.** On CMS physician services two payment columns that are nearly equal agree less in
their most extreme rows (Pearson 0.89 to 0.91, real 0.997), and the sealed checks that fail
rise by 2 to 4 on each of five splits, while the means and spreads of the service counts,
which failed before, pass. Over all checks 26 failures became 18 on one split and stayed 19 on
another.

**Where privacy units are counted** (ADR-0029: `entity`, `strict`, a panel's fill) no power tail
is fitted. The fit sets the most extreme rows aside by number, and one unit can own most of the
rows of a tail.

## The whole of 0.4 on the development tables (2026-12-24)

The release candidate against 0.3.3, 30 tables, one split and one generation each: detection on the
feature columns 0.6929 against 0.6992, membership AUC 0.5048 against 0.5052, sealed checks failed
33.8 against 33.7 a table. Three tables are equal in every number.

One table is worse beyond the noise of generation: the hospital cost reports (4,888 rows, 117
columns) fail about 80 of 917 sealed checks against 72, on five of five splits; its detection is within
one standard deviation. Two causes were found by fitting the 0.4 repairs one at a time:

- the choice which of two nearly equal amounts is stored as the difference to the other falls the
  other way on two splits (in opposite directions);
- the finer trees need up to 5% more work, and on one split that crosses the fixed work limit: 35
  columns are then fitted with fewer predictors. 0.3.3 meets the limit on another split.

Accepted. The limit was not raised, because it bounds the time of every fit.

**The panel model** (`temporal=`, under `research` and `standard`) draws its period-to-period shocks
from a marginal of the same kind, so a power tail can be fitted to them as well, where they are
heavy: the fabricated retail panel of `tests/panels` stores one. On seven public panels, three
seeds each, 0.4 against 0.3.3: none of the 18 quality and exposure measures compared by the panel protocol's
rule is better or worse on any table.
