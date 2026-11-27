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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ectype.validation.report import (
    ReportShell,
    _fmt,
    esc,
    html_table,
    meta_list,
    stats_row,
)

DISCLAIMER = ("These are empirical attack results against one synthetic sample, not formal "
              "privacy guarantees. A low risk level means these specific attacks did not "
              "succeed; it does not prove the data is anonymous. Only a differential-privacy "
              "mechanism with stated adjacency, budget and accounting gives a formal guarantee.")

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
}


#: one-sided quantile of the permutation nulls gating the MIA AUC, MIA advantage, DCR
#: closer-to-train share and DCR median ratio: each test at 5% / 4 keeps the chance that *any*
#: of the four fires on leak-free data at about 5% or less.
NULL_QUANTILE = 1.0 - 0.05 / 4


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

    median_ratio: float                 # median of DCR_train / DCR_holdout (1 = no leakage)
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
