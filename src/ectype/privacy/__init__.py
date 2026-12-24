"""Privacy evaluation (empirical attacks) and differential-privacy building blocks (M29).

The attack suite measures disclosure risk empirically; it is not a formal guarantee. The DP
functions in :mod:`.dp` are building blocks and are not yet wired into the Profiler.
"""

from ectype.privacy.attacks import (
    RowEncoder,
    attribute_inference,
    membership_inference,
    nn_distance_ratio,
    run_privacy_suite,
)
from ectype.privacy.audit import SupportAudit, audit_support
from ectype.privacy.dp import (
    BudgetExceededError,
    PrivacyAccountant,
    dp_categorical,
    dp_correlation,
    dp_quantiles,
)
from ectype.privacy.report import (
    DISCLAIMER,
    RISK_THRESHOLDS,
    AttributeInferenceResult,
    AttributeResult,
    DCRResult,
    MIAResult,
    PrivacyReport,
)

__all__ = [
    "DISCLAIMER",
    "RISK_THRESHOLDS",
    "AttributeInferenceResult",
    "AttributeResult",
    "BudgetExceededError",
    "DCRResult",
    "MIAResult",
    "PrivacyAccountant",
    "PrivacyReport",
    "RowEncoder",
    "SupportAudit",
    "attribute_inference",
    "audit_support",
    "dp_categorical",
    "dp_correlation",
    "dp_quantiles",
    "membership_inference",
    "nn_distance_ratio",
    "run_privacy_suite",
]
