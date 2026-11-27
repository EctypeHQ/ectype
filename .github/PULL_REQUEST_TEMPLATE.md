**What this changes**

**Why**

**Checklist**

- [ ] Tests added or updated, and `uv run pytest -m "not slow"` passes.
- [ ] `uv run ruff check src tests benchmarks` and `uv run mypy` are clean.
- [ ] If the fingerprint format changed: ADR added, schema regenerated, `FORMAT_VERSION` bumped.
- [ ] If generated output changed on purpose: golden file re-recorded, with the reason stated above.
- [ ] Fidelity claims are backed by sealed targets or a real holdout, not calibration targets.
- [ ] No pickle, `eval` or `exec`; no new runtime dependency without discussion.
- [ ] I have signed the [CLA](../CLA.md).
