"""Post-processing distortion calibration (design §6.2, M25).

Importing this package registers the ``"calibrated"`` marginal kind in ``MARGINALS``.
"""

from ectype.calibration.adjustments import (
    KIND_CALIBRATED,
    Adjustment,
    CalibratedMarginal,
)
from ectype.calibration.calibrator import (
    CalibrationResult,
    IterationRecord,
    TargetEval,
    calibrate,
)

__all__ = [
    "KIND_CALIBRATED",
    "Adjustment",
    "CalibratedMarginal",
    "CalibrationResult",
    "IterationRecord",
    "TargetEval",
    "calibrate",
]
