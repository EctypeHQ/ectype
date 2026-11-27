# ADR-0003: Sealed targets separate evidence from objective

**Status:** Accepted (2026-11-25)

## Decision
At fit time, targets are partitioned by metric family and column group into calibration targets and sealed targets. The sealed set is stored as committed bytes, and its SHA-256 (`seal_hash`) is recorded in the manifest. Only `Fingerprint.open_seal()` decodes it. The calibrator receives a `CalibrationView` without sealed targets. Validation reports calibration, sealed and holdout results in separate sections and never merges them.

## Consequences
Only sealed or holdout results may be presented as evidence of fidelity.
