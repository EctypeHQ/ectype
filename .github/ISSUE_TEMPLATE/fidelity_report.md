---
name: Fidelity report
about: Synthetic data that does not match the source well enough
labels: fidelity
---

**What does not match**

Which columns, relationships or patterns look wrong in the synthetic data.

**Evidence**

The summary printed by `ectype validate` (or `report.summary()`), and the worst failing targets.

**About the data**

Rows, columns, and the kinds of columns involved (for example heavily tied codes, heavy-tailed
amounts, dates, near-duplicate columns). Do not attach real personal data.

**Settings**

Disclosure policy, `joint=` and `structure=` settings, and the Ectype version.
