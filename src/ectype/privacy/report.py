"""Privacy attack results and the :class:`PrivacyReport`.

Every number in this report is an **empirical attack result**: the measured success of a
specific set of attacks (distance-to-closest-record, distance-based membership inference and
nearest-neighbour attribute inference) against one synthetic sample. These are evidence about
disclosure risk, **not formal privacy guarantees**. A "low" risk level means these particular
attacks did not succeed; stronger attacks may. Formal guarantees require differential privacy
with a stated adjacency model, mechanism and budget (see :mod:`ectype.privacy.dp`).

Risk levels
-----------
:data:`RISK_THRESHOLDS` holds the documented cut-offs. The overall level is the worst level
triggered by any single indicator:

======================================  ==============  ==========
indicator                               elevated if     high if
======================================  ==============  ==========
MIA AUC (and its 95% CI low > 0.5)      >= 0.60         >= 0.70
MIA advantage (max TPR - FPR)           >= 0.15         >= 0.30
excess exact-match rate (train-holdout) >= 0.01         >= 0.05
exact matches beyond chance (full)      any (z > 3.090) >= 0.01
DCR closer-to-train share               >= 0.60         >= 0.75
DCR median ratio (train / holdout)      <= 0.85         <= 0.50
attribute-inference accuracy gap        >= 0.10         >= 0.25
======================================  ==============  ==========

Each of the four MIA/DCR indicators only triggers when it lies beyond the ``NULL_QUANTILE``
(``1 - 0.05 / 4``, a Bonferroni split of 5% over the four) of a permutation null: the MIA AUC
and advantage under shuffled member labels (the AUC also needs its bootstrap CI to exclude
0.5), the closer-to-train share and the DCR median ratio under random re-splits of the pooled
train and holdout rows. Small-sample noise on tiny leak-free tables therefore raises the level
in about 5% of draws at most, not in every fourth. Exact-match rates are measured against
size-matched train and holdout references; when the sizes differ, the excess only counts
when it exceeds the subsampling noise bound.

The size-matched comparison subsamples the larger reference, which hides most copies of rare
training rows. ``exact_match_beyond_chance`` therefore compares every synthetic row with the
full train and holdout frames: its value is the share of synthetic rows equal to a training row
beyond the number a permutation null expects (see
:func:`ectype.privacy.attacks.exact_match_test`), counted only when that excess is significant
at one-sided 0.1% (``EXACT_MATCH_Z``). Any significant excess is "elevated"; 1% of synthetic rows
or more is "high". The level is strict because the report is run often: at 1% a generator that
copies nothing would be rated "elevated" in about one report in a hundred. An excess
significant at 1% but not at 0.1% (``exact_match_suggestive``) raises nothing; the statement
says so and suggests a larger sample (``exact_match_suggested_n_synthetic``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ectype.validation.report import (
    ReportShell,
    _fmt,
    esc,
    html_table,
    meta_list,
    stats_row,
)

DISCLAIMER = ("These are empirical attack results against one synthetic sample, not formal "
              "privacy guarantees: a distance-based membership test against a holdout, checks "
              "for copied rows and an attribute-inference test, each with a detection limit. "
              "They can show a problem and cannot prove its absence: a low risk level means "
              "that these attacks found none. Only a differential-privacy mechanism with "
              "stated adjacency, budget and accounting gives a formal guarantee.")

RISK_LEVELS = ("low", "elevated", "high")

#: indicator -> (elevated threshold, high threshold, direction). ``">="`` means larger values
#: are riskier; ``"<="`` means smaller values are riskier.
RISK_THRESHOLDS: dict[str, tuple[float, float, str]] = {
    "mia_auc": (0.60, 0.70, ">="),
    "mia_advantage": (0.15, 0.30, ">="),
    "excess_exact_match_rate": (0.01, 0.05, ">="),
    "closer_to_train_share": (0.60, 0.75, ">="),
    "dcr_median_ratio": (0.85, 0.50, "<="),
    "attribute_gap": (0.10, 0.25, ">="),
    "exact_match_beyond_chance": (0.0, 0.01, ">="),
}


#: one-sided quantile of the permutation nulls gating the MIA AUC, MIA advantage, DCR
#: closer-to-train share and DCR median ratio: each test at 5% / 4 keeps the chance that *any*
#: of the four fires on leak-free data at about 5% or less.
NULL_QUANTILE = 1.0 - 0.05 / 4

#: one-sided significance level of the full-frame exact-match test, and its normal quantile: the
#: test counts copies beyond chance only when the train-match count exceeds its expectation by
#: more than ``EXACT_MATCH_Z`` standard deviations (a false "elevated" in about one report in a
#: thousand for a generator that copies nothing; the variance is conservative, so fewer)
EXACT_MATCH_P = 0.001
EXACT_MATCH_Z = 3.090

#: the "suggestive" band below that level: an excess significant at one-sided 1% but not at
#: ``EXACT_MATCH_P`` raises no indicator and leaves the risk level alone; the statement says so
#: and suggests a sample size at which the estimated excess would be detectable
EXACT_MATCH_SUGGESTIVE_P = 0.01
EXACT_MATCH_SUGGESTIVE_Z = 2.326

#: normal quantile of 90% power, for the detectable rate and the suggested sample size
EXACT_MATCH_POWER_Z = 1.2816

#: the largest sample size the statement suggests (synthetic rows); a larger need is named, not
#: suggested
EXACT_MATCH_MAX_SUGGESTED = 10_000_000


def _level(name: str, value: float | None) -> str:
    if value is None:
        return "low"
    elevated, high, direction = RISK_THRESHOLDS[name]
    if direction == ">=":
        return "high" if value >= high else "elevated" if value >= elevated else "low"
    return "high" if value <= high else "elevated" if value <= elevated else "low"


# ---------------------------------------------------------------------------------------------
# Attack results
# ---------------------------------------------------------------------------------------------


@dataclass
class DCRResult:
    """Distance to closest record from synthetic rows to train versus to holdout."""

    median_ratio: float                 # median of DCR_train / DCR_holdout (1: no difference)
    closer_to_train_share: float        # share with DCR_train < DCR_holdout (ties count 1/2)
    exact_match_rate: float             # synthetic rows identical to some train row
    holdout_exact_match_rate: float     # same against holdout: the "natural" duplicate rate
    median_dcr_train: float
    median_dcr_holdout: float
    n_reference: int                    # rows per side (train and holdout, equal)
    n_synthetic: int
    #: one-sided 95% noise bound of the excess exact-match rate when train and holdout sizes
    #: differ (0 when they are equal and no subsampling noise exists)
    exact_match_noise: float = 0.0
    #: ``NULL_QUANTILE`` upper quantile of the closer-to-train share and lower quantile of the
    #: median ratio under the permutation null (None: not computed)
    closer_share_null: float | None = None
    median_ratio_null: float | None = None
    #: full-frame exact-match test (see ``attacks.exact_match_test``); None: not computed
    n_synthetic_exact: int | None = None        # synthetic rows compared (all of them)
    n_train_exact: int | None = None            # train rows compared (all of them)
    n_holdout_exact: int | None = None          # holdout rows compared (all of them)
    train_match_count: int | None = None        # of those, equal to some train row
    holdout_match_count: int | None = None      # of those, equal to some holdout row
    train_match_expected: float | None = None   # expected train matches without copying
    train_match_sd: float | None = None         # its standard deviation (conservative)
    exact_match_detectable_rate: float | None = None  # copy rate found ~90% of the time

    @property
    def exact_match_z(self) -> float | None:
        """(train matches - expected) / sd; None when not computed. 0 when sd is 0 and the
        count equals its expectation, +/- inf when it differs."""
        if self.train_match_count is None or self.train_match_expected is None:
            return None
        diff = self.train_match_count - self.train_match_expected
        sd = self.train_match_sd or 0.0
        if sd > 0:
            return diff / sd
        return 0.0 if abs(diff) < 1e-9 else float(np.copysign(np.inf, diff))

    @property
    def exact_match_beyond_chance(self) -> float | None:
        """Estimated share of synthetic rows that copy a training row, when the train-match
        count is significantly above chance (None otherwise).

        Under the null a copy of a row that occurs once among the pooled real rows would have
        been a train row anyway with probability ``n_train / (n_train + n_holdout)``, so each
        such copy raises the count above its expectation by ``q = n_holdout / (n_train +
        n_holdout)`` only; the excess is divided by ``q``. The estimate is exact for copies of
        rows that occur once among the real rows and an under-estimate for copies of rows that
        recur (those are not distinguishable from chance and disclose little).
        """
        z = self.exact_match_z
        if z is None or z <= EXACT_MATCH_Z or not self.n_synthetic_exact:
            return None
        return self._estimated_copy_share()

    def _holdout_share(self) -> float:
        n_tr, n_ho = self.n_train_exact or 0, self.n_holdout_exact or 0
        return n_ho / (n_tr + n_ho) if n_tr + n_ho > 0 else 1.0

    def _estimated_copy_share(self) -> float:
        """The excess of train matches per synthetic row, divided by ``q`` (see above)."""
        assert self.train_match_count is not None and self.train_match_expected is not None
        q = self._holdout_share()
        excess = (self.train_match_count - self.train_match_expected) / (
            self.n_synthetic_exact or 1)
        return float(min(1.0, excess / q)) if q > 0 else float(excess)

    @property
    def exact_match_suggestive(self) -> bool | None:
        """True when the train-match excess is significant at one-sided ``EXACT_MATCH_SUGGESTIVE_P``
        (1%) but not at ``EXACT_MATCH_P``: more than chance would usually give, not enough to
        call. It raises no indicator and does not change the risk level. None when not
        computed."""
        z = self.exact_match_z
        if z is None or not self.n_synthetic_exact:
            return None
        return bool(EXACT_MATCH_SUGGESTIVE_Z < z <= EXACT_MATCH_Z)

    @property
    def exact_match_suggested_n_synthetic(self) -> int | None:
        """In the suggestive band, the number of synthetic rows at which the estimated copy
        share would be detected at ``EXACT_MATCH_P`` with about 90% probability (the formula of
        the detectable rate, solved for the sample size, with the variance per synthetic row of
        this sample), rounded up to two significant digits and capped at
        ``EXACT_MATCH_MAX_SUGGESTED``. None outside the band."""
        n_needed = self._needed_n_synthetic()
        return None if n_needed is None else min(n_needed, EXACT_MATCH_MAX_SUGGESTED)

    def _needed_n_synthetic(self) -> int | None:
        if not self.exact_match_suggestive:
            return None
        n = self.n_synthetic_exact or 0
        r, q = self._estimated_copy_share(), self._holdout_share()
        if n <= 0 or r <= 0 or q <= 0:
            return None
        v = (self.train_match_sd or 0.0) ** 2 / n           # chance variance per synthetic row
        b = (EXACT_MATCH_Z + EXACT_MATCH_POWER_Z) ** 2
        # r n q = sqrt(b (v n + r n q (1 - q)))  =>  n = b (v + r q (1 - q)) / (r q)^2
        need = max(b * (v + r * q * (1 - q)) / (r * q) ** 2, 2.0 * n)
        digits = max(0, len(str(int(need))) - 2)
        step = 10 ** digits
        return int(-(-need // step) * step)

    def exact_match_statement(self) -> str:
        """One plain sentence on the full-frame exact matches and whether chance explains them."""
        if self.train_match_count is None or self.n_synthetic_exact is None:
            return "Full-frame exact matches were not computed."
        n, t = self.n_synthetic_exact, self.train_match_count
        h, e = self.holdout_match_count or 0, self.train_match_expected or 0.0
        z = self.exact_match_z
        if t == 0:
            head = f"None of the {n:,} synthetic rows equals a training row on the compared columns."
        else:
            head = (f"{t:,} of {n:,} synthetic rows ({t / n:.4%}) equal a training row on the "
                    f"compared columns, and {h:,} equal a holdout row the fit never saw. Without "
                    f"any copying about {e:,.1f} training-row matches are expected, given how "
                    f"often these rows occur among all real rows.")
        if self.exact_match_beyond_chance is not None:
            tail = (f" That is beyond chance (z = {z:.1f}, one-sided p < {EXACT_MATCH_P:g}): "
                    f"an estimated "
                    f"{self.exact_match_beyond_chance:.3%} of synthetic rows copy a training "
                    f"row.")
        elif self.exact_match_suggestive and z is not None:
            tail = (f" That is more than chance would usually give (z = {z:.1f}, one-sided "
                    f"p < {EXACT_MATCH_SUGGESTIVE_P:g}) but not enough to call at p < "
                    f"{EXACT_MATCH_P:g}, so no risk is raised")
            need = self._needed_n_synthetic()
            if need is not None and need <= EXACT_MATCH_MAX_SUGGESTED:
                tail += (f": check again with more synthetic rows (n_synthetic={need:,}), at "
                         f"which copies of about {self._estimated_copy_share():.3%} of "
                         f"synthetic rows, as estimated here, would be found nine times in ten.")
            elif need is not None:
                tail += (f": copies of about {self._estimated_copy_share():.3%} of synthetic "
                         f"rows, as estimated here, would need about {need:,} synthetic rows to "
                         f"be found nine times in ten, more than the "
                         f"{EXACT_MATCH_MAX_SUGGESTED:,} this report suggests; check again "
                         f"with n_synthetic={EXACT_MATCH_MAX_SUGGESTED:,}.")
            else:
                tail += "."
        elif t == 0:
            tail = ""
        else:
            tail = f" That is within chance (z = {_fmt(z)})."
        if self.exact_match_detectable_rate is not None:
            tail += (f" At this sample size, copies of rare training rows would be detected at "
                     f"a rate of about {self.exact_match_detectable_rate:.3%} of synthetic rows "
                     f"or more.")
        return head + tail

    @property
    def closer_share_significant(self) -> bool:
        """The closer-to-train share exceeds its permutation null (True when not computed)."""
        return self.closer_share_null is None             or self.closer_to_train_share > self.closer_share_null

    @property
    def median_ratio_significant(self) -> bool:
        """The median ratio lies below its permutation null (True when not computed)."""
        return self.median_ratio_null is None or self.median_ratio < self.median_ratio_null

    @property
    def excess_exact_match_rate(self) -> float:
        return max(0.0, self.exact_match_rate - self.holdout_exact_match_rate)

    def to_dict(self) -> dict[str, Any]:
        return {
            "median_ratio": self.median_ratio,
            "closer_to_train_share": self.closer_to_train_share,
            "exact_match_rate": self.exact_match_rate,
            "holdout_exact_match_rate": self.holdout_exact_match_rate,
            "excess_exact_match_rate": self.excess_exact_match_rate,
            "exact_match_noise": self.exact_match_noise,
            "closer_share_null": self.closer_share_null,
            "median_ratio_null": self.median_ratio_null,
            "median_dcr_train": self.median_dcr_train,
            "median_dcr_holdout": self.median_dcr_holdout,
            "n_reference": self.n_reference,
            "n_synthetic": self.n_synthetic,
            "n_synthetic_exact": self.n_synthetic_exact,
            "n_train_exact": self.n_train_exact,
            "n_holdout_exact": self.n_holdout_exact,
            "train_match_count": self.train_match_count,
            "holdout_match_count": self.holdout_match_count,
            "train_match_expected": self.train_match_expected,
            "train_match_sd": self.train_match_sd,
            "exact_match_z": self.exact_match_z,
            "exact_match_beyond_chance": self.exact_match_beyond_chance,
            "exact_match_suggestive": self.exact_match_suggestive,
            "exact_match_suggested_n_synthetic": self.exact_match_suggested_n_synthetic,
            "exact_match_detectable_rate": self.exact_match_detectable_rate,
            "exact_match_statement": self.exact_match_statement(),
        }


@dataclass
class MIAResult:
    """Distance-based membership inference: score = -DCR(candidate, synthetic)."""

    auc: float
    advantage: float                    # max over thresholds of TPR - FPR
    auc_ci: tuple[float, float]         # bootstrap 95% percentile interval
    n_members: int
    n_nonmembers: int
    n_bootstrap: int
    #: 95th percentile of the advantage under a label-permutation null (None: not computed)
    advantage_null_q95: float | None = None
    #: ``NULL_QUANTILE`` quantiles of the advantage and the AUC under the same null; these
    #: gate the indicators (None: not computed)
    advantage_null: float | None = None
    auc_null: float | None = None

    @property
    def advantage_significant(self) -> bool:
        """The advantage exceeds what label noise alone produces (always True when the
        permutation null was not computed)."""
        gate = self.advantage_null if self.advantage_null is not None             else self.advantage_null_q95
        return gate is None or self.advantage > gate

    @property
    def auc_significant(self) -> bool:
        """The bootstrap CI excludes 0.5 and the AUC exceeds its permutation null (the latter
        always holds when the null was not computed)."""
        return self.auc_ci[0] > 0.5 and (self.auc_null is None or self.auc > self.auc_null)

    def to_dict(self) -> dict[str, Any]:
        return {"auc": self.auc, "advantage": self.advantage, "auc_ci": list(self.auc_ci),
                "advantage_null_q95": self.advantage_null_q95,
                "advantage_null": self.advantage_null, "auc_null": self.auc_null,
                "n_members": self.n_members, "n_nonmembers": self.n_nonmembers,
                "n_bootstrap": self.n_bootstrap}


@dataclass
class AttributeResult:
    """Nearest-neighbour attribute inference of one sensitive column."""

    column: str
    kind: str                           # "categorical" or "numeric"
    quasi_ids: list[str]
    member_accuracy: float
    nonmember_accuracy: float
    baseline_accuracy: float            # majority class / synthetic mean, on non-members
    n_members: int
    n_nonmembers: int
    tolerance: float | None = None      # numeric hit tolerance (0.1 x train std)

    @property
    def gap(self) -> float:
        return self.member_accuracy - self.nonmember_accuracy

    def to_dict(self) -> dict[str, Any]:
        return {"column": self.column, "kind": self.kind, "quasi_ids": list(self.quasi_ids),
                "member_accuracy": self.member_accuracy,
                "nonmember_accuracy": self.nonmember_accuracy,
                "baseline_accuracy": self.baseline_accuracy, "gap": self.gap,
                "tolerance": self.tolerance, "n_members": self.n_members,
                "n_nonmembers": self.n_nonmembers}


@dataclass
class AttributeInferenceResult:
    results: list[AttributeResult] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)

    @property
    def max_gap(self) -> float | None:
        return max((r.gap for r in self.results), default=None)

    def to_dict(self) -> dict[str, Any]:
        return {"max_gap": self.max_gap, "columns": [r.to_dict() for r in self.results],
                "skipped": dict(self.skipped)}


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


@dataclass
class PrivacyReport(ReportShell):
    """Results of :func:`ectype.privacy.attacks.run_privacy_suite`."""

    dcr: DCRResult
    mia: MIAResult
    attribute: AttributeInferenceResult | None = None
    seed: int = 0
    n_train: int = 0
    n_holdout: int = 0
    n_synthetic: int = 0
    columns: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    title: str = "Privacy attack report"

    # -- risk ------------------------------------------------------------------------------
    def indicators(self) -> dict[str, float | None]:
        auc = self.mia.auc if self.mia.auc_significant else None
        adv = self.mia.advantage if self.mia.advantage_significant else None
        excess = self.dcr.excess_exact_match_rate
        exact = excess if excess > self.dcr.exact_match_noise or excess == 0 else None
        return {
            "mia_auc": auc,
            "mia_advantage": adv,
            "excess_exact_match_rate": exact,
            "closer_to_train_share": (self.dcr.closer_to_train_share
                                      if self.dcr.closer_share_significant else None),
            "dcr_median_ratio": (self.dcr.median_ratio
                                 if self.dcr.median_ratio_significant else None),
            "attribute_gap": self.attribute.max_gap if self.attribute else None,
            "exact_match_beyond_chance": self.dcr.exact_match_beyond_chance,
        }

    def indicator_levels(self) -> dict[str, str]:
        return {k: _level(k, v) for k, v in self.indicators().items()}

    @property
    def risk_level(self) -> str:
        levels = self.indicator_levels().values()
        return max(levels, key=RISK_LEVELS.index, default="low")

    @property
    def risk_reasons(self) -> list[str]:
        """One line per indicator above ``low``: its value, the threshold it crossed, its level."""
        out = []
        ind = self.indicators()
        for k, lvl in self.indicator_levels().items():
            if lvl != "low":
                elevated, high, direction = RISK_THRESHOLDS[k]
                thr = high if lvl == "high" else elevated
                out.append(f"{k} = {_fmt(ind[k])} ({direction} {thr}: {lvl})")
        return out

    # -- serialization ---------------------------------------------------------------------
    def to_dict(self, verbose: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": "privacy_report",
            "disclaimer": DISCLAIMER,
            "formal_guarantee": False,
            "risk_level": self.risk_level,
            "risk_reasons": self.risk_reasons,
            "thresholds": {k: {"elevated": e, "high": h, "direction": dr}
                           for k, (e, h, dr) in RISK_THRESHOLDS.items()},
            "seed": self.seed,
            "n_train": self.n_train,
            "n_holdout": self.n_holdout,
            "n_synthetic": self.n_synthetic,
            "columns": list(self.columns),
            "nn_distance_ratio": self.dcr.to_dict(),
            "membership_inference": self.mia.to_dict(),
            "attribute_inference": self.attribute.to_dict() if self.attribute else None,
            "notes": list(self.notes),
        }
        if verbose:
            d["indicators"] = self.indicators()
            d["indicator_levels"] = self.indicator_levels()
        return d

    def summary(self) -> str:
        m, c = self.mia, self.dcr
        lines = [
            f"Privacy attack report: risk {self.risk_level.upper()} "
            f"(train={self.n_train}, holdout={self.n_holdout}, synthetic={self.n_synthetic})",
            f"  membership inference: AUC {m.auc:.3f} [{m.auc_ci[0]:.3f}, {m.auc_ci[1]:.3f}], "
            f"advantage {m.advantage:.3f}",
            f"  DCR: median train/holdout ratio {c.median_ratio:.3f}, closer-to-train share "
            f"{c.closer_to_train_share:.3f}, exact matches {c.exact_match_rate:.2%} "
            f"(holdout baseline {c.holdout_exact_match_rate:.2%})",
            f"  exact matches, full frames: {c.exact_match_statement()}",
        ]
        if self.attribute is not None:
            for r in self.attribute.results:
                lines.append(f"  attribute '{r.column}': member acc {r.member_accuracy:.3f}, "
                             f"non-member {r.nonmember_accuracy:.3f}, baseline "
                             f"{r.baseline_accuracy:.3f}, gap {r.gap:+.3f}")
            for col, why in self.attribute.skipped.items():
                lines.append(f"  attribute '{col}': skipped ({why})")
        for reason in self.risk_reasons:
            lines.append(f"  ! {reason}")
        lines.append(f"  Note: {DISCLAIMER}")
        return "\n".join(lines)

    def _html_body(self) -> tuple[str, str]:
        lvl = self.risk_level
        cls = {"low": "ok", "elevated": "warn", "high": "bad"}[lvl]
        m, c = self.mia, self.dcr
        parts = [
            f'<p><span class="pill {cls}">risk: {esc(lvl)}</span></p>',
            f'<p class="muted"><strong>{esc(DISCLAIMER)}</strong></p>',
            stats_row({"MIA AUC": f"{m.auc:.3f}", "MIA advantage": f"{m.advantage:.3f}",
                       "exact matches": f"{c.exact_match_rate:.2%}",
                       "DCR ratio": f"{c.median_ratio:.3f}"}),
            "<h2>Risk indicators</h2>",
        ]
        ind, levels = self.indicators(), self.indicator_levels()
        rows = []
        for k, (e, h, dr) in RISK_THRESHOLDS.items():
            lc = {"low": "ok", "elevated": "warn", "high": "bad"}[levels[k]]
            rows.append([f"<code>{esc(k)}</code>", _fmt(ind[k]), esc(f"{dr} {e}"),
                         esc(f"{dr} {h}"), f'<span class="pill {lc}">{esc(levels[k])}</span>'])
        parts.append(html_table(["indicator", "value", "elevated", "high", "level"], rows,
                                numeric={1}))
        parts.append("<h2>Membership inference (distance-based)</h2>")
        parts.append(meta_list({k: v for k, v in m.to_dict().items()}))
        parts.append("<h2>Distance to closest record</h2>")
        parts.append(f"<p>{esc(c.exact_match_statement())}</p>")
        parts.append(meta_list({k: _fmt(v) if isinstance(v, float) else v
                                for k, v in c.to_dict().items()}))
        if self.attribute is not None:
            parts.append("<h2>Attribute inference (nearest neighbour)</h2>")
            arows = [[esc(r.column), esc(r.kind), _fmt(r.member_accuracy),
                      _fmt(r.nonmember_accuracy), _fmt(r.baseline_accuracy), _fmt(r.gap)]
                     for r in self.attribute.results]
            parts.append(html_table(["column", "kind", "member acc", "non-member acc",
                                     "baseline", "gap"], arows, numeric={2, 3, 4, 5},
                                    empty="No sensitive columns evaluated."))
            for col, why in self.attribute.skipped.items():
                parts.append(f'<p class="muted">{esc(col)}: skipped ({esc(why)})</p>')
        if self.notes:
            parts.append("<h2>Notes</h2><ul>" + "".join(f"<li>{esc(n)}</li>"
                                                        for n in self.notes) + "</ul>")
        sub = (f"seed {self.seed} · train {self.n_train} · holdout {self.n_holdout} · "
               f"synthetic {self.n_synthetic} · empirical attacks, not a formal guarantee")
        return sub, "".join(parts)
