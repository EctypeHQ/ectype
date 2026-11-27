# ADR-0005: Format 0.3.0 (structural transforms)

**Status:** Accepted (2026-11-25). The detection rules for orderings (items 7, 9 and 10) are amended by [ADR-0009](0009-orderings-by-dependence.md) (format 0.4.0): a difference is used only when it does not distort its target, an ordering with a few out-of-order rows is modeled as a signed difference, and an ordering that holds but gets no difference is enforced by a truncated redraw.

## Context
Real tables are full of relationships such as `end = start + duration`, `last_order >= signup` and `total = qty * price`. Up to format 0.2 Ectype modeled every column separately and enforced a confirmed rule by **rejecting** the generated rows that broke it. Rejection distorts the columns it acts on (design section 6.2): with `start <= end` the copula draws many `start > end` rows, and throwing them away thins one tail of `end` and loses the duration's dependence on the other columns. In a simple signup/last example (`last = signup + U(0, 50)`, 4000 rows, `signup <= last`) the sealed `univariate.tail:last` target failed for that reason, and an exact identity could not be generated at all, since a joint model essentially never hits it by chance.

## Decision
`FORMAT_VERSION` is now **0.3.0**. Relationships are modeled in value space by a transform layer recorded in the manifest, so they hold by construction.

### Schema (`manifest.schema.json`)
1. **`ModelSection.transforms`** (new, default `[]`): a list of `TransformSpec {kind, target, inputs, params}` in topological order (inputs before the targets computed from them). There is at most one transform per target, and the graph is acyclic.
2. **`difference`**: `target = inputs[0] + sign * delta` with `delta >= 0`.
   - The latent `delta` is a hidden column named `params.latent` (`__delta__<target>`). It is modeled *in place of* the target: it has the marginal, the encoding, the missingness indicator and the slot in the joint model, while the target has none.
   - `sign` is `+1` when the target is the larger side and `-1` when it is the smaller one, so the latent's support always starts at 0.
   - `unit` is `num`, or the epoch unit of `io.values` for datetimes (`d` for dates, `us` otherwise).
   - `latent_type` is `continuous` or `discrete`, and `decimals` is the latent's precision.
   - `strict`, `source` and `constraint` are informational: they record the strictness of the ordering and the confirmed constraint or suggestion the transform came from.
   - The latent's `ColumnSchema` is not stored: it is rebuilt from these parameters, as a `Float64` feature with `min_value = 0`. `manifest.columns` keeps describing source columns only.
3. **`identity`**: `target = inputs[0] op inputs[1]`, with `op` in `+ - *`. The target is derived, not modeled, and is rounded to `decimals`, the source precision.
4. **The parameters of each kind are closed.** A reader rejects, at compile time, a transform with an unknown kind, a missing or unknown parameter, the wrong arity, unknown or incompatible columns, a latent name that collides with a column, or a cycle. It never generates something other than what the writer meant.
5. **`ModelSection.generation_order`** now lists `"transforms"` after `"joint"`. The field is descriptive only.
6. **A manifest that declares a version below 0.3.0 may not carry transforms.** A reader of that version would reject the field, so such a file is mislabeled, and the 0.3 reader raises a `FingerprintError`.

### Detection (`profiling/structure.py`, `Profiler(structure=...)`)
7. **`difference` is always applied for a confirmed hard ordering** between two numeric or two datetime feature columns (`a <= b`, `a < b`, `b - a >= 0` and the mirrored forms), whether user-declared or a confirmed suggestion.
8. **`identity` is applied for a confirmed hard identity**: `c == a op b`, or the tolerance form of the suggestions, `abs(c - a op b) <= tol`. Declare identities on rounded values with a tolerance, as the suggestions do. A tolerance of 0 makes the safety net below reject the rows where rounding changed the value.
9. **`structure="auto"` (the default) also uses suggestions.**
   - An ordering qualifies with confidence >= 0.99, no violations and |Spearman| >= 0.3.
   - It must also overlap: `P(lo > hi) >= 0.1` for independent draws of the two columns. Otherwise it is nearly implied by the marginals, so separate models rarely break it, and a transform would only cost the target its own marginal. An example is `debt <= income` with debt a quarter of income.
   - An identity qualifies with no violations and confidence >= 0.99.
   - `"confirmed"` uses confirmed constraints only, and `"off"` applies nothing (every column modeled separately, as in 0.2). With `suggest_constraints=False`, `auto` has no suggestions to act on.
10. **Planning order.**
    - Identities are planned first, since an exact formula is the stronger structure, and confirmed candidates before suggested ones.
    - Orderings are planned shortest span first, the transitive reduction of the ordering graph. A chain `a <= b <= c` therefore becomes `b = a + d1`, `c = b + d2`, and `a <= c` is recorded as implied.
    - When a target is already taken, the reverse direction (`lo = hi - delta`) is tried.
    - A candidate is skipped with a diagnostic when it would create a cycle, when its columns are not modeled features (identifiers, constants, user-derived, excluded and internal `__*` columns never take part), when their value domains differ, or when the null patterns are incompatible. The null check fails when more than 1% of rows have a null base (input) but a present target, or, for an identity, a null target with every input present.
11. **Diagnostics.** `manifest.diagnostics["structure"]` records the mode, the thresholds, and what was `applied` (with the reason, Spearman, overlap, clamped rows), `implied`, `skipped` and `not_selected`, in each case with the reason.

### Fit and generation
12. **Fit.** The marginals, encoder and joint model are fitted on a working frame in which each difference target is replaced by its latent, `delta = sign * (target - base)`, and identity targets are left out.
    - Source rows that violate a confirmed ordering are clamped to `delta = 0`, a minimal repair that is counted in the diagnostics.
    - Where the base is null, the latent's value carries no information, so the encoder sees a value drawn from the latent's observed values. Its missingness indicator then means "target missing although its base is present", and the target's null rate is reproduced.
    - Targets and validation are computed on the **original** columns, unchanged, so validation measures the real output.
13. **Generation.** Right after decoding, the generator applies the inverse transforms in topological order. A difference target is computed as `base + sign * delta` and converted back through `values_to_column` with the target's schema (dtype, time zone, string format, rounding). Identities follow, rounded to their decimals.
    - `Generator.encoder` is a `StructuredEncoder` whose `decode` and `encode` speak source columns, so the relational child sampler, `rejection_mask` and other consumers never see a hidden latent.
    - Every hard constraint is still checked on every row as a safety net. For a constraint a transform implies, that rejects ~0 rows.
14. **Compatibility.** User `derived=` columns, explicit constraints, identifiers, constants and excluded columns are unaffected, and derived expressions and constraints may reference transform targets, but never the latents.

### Compatibility between format versions
- **A 0.3 reader loads 0.2 files unchanged.** `model.transforms` defaults to `[]` and nothing else differs.
- **A 0.2 reader** treats 0.3 as a newer minor version. It strips `model.transforms` with a `UserWarning`, and inspecting, comparing and validating then work, because targets are on source columns. Generation fails when the file uses a difference transform, because the hidden latent has no column schema in 0.2. A file with only identity transforms generates the identity targets as nulls, with a plan note. Regenerate such files with 0.3, or fit with `structure="off"` for 0.2 consumers.
- **A newer minor version** that adds transform semantics must do so through new kinds or parameters. A 0.3 reader then refuses to compile the file rather than ignore them.

## Consequences
- Constraints a transform implies hold by construction. In the signup/last example, the acceptance rate under rejection was 64–96% depending on the data; it is now 100%, and `univariate.tail:last` and the whole validation pass. With `start <= end` dates, the KS distance of the synthetic durations to the real ones falls from about 0.25 to about 0.01, and the duration's Spearman correlation with a dependent column goes from 0.29 back to 0.91 (real: 0.91).
- On the benchmark tables, auto detects no transform, and the fitted model is identical to `structure="off"`. Protocol: 80/20 split with seed 0, `Profiler(seed=1)`, validation with the holdout.

  | Dataset | Sealed passes (before → after) | Holdout passes (before → after) |
  | --- | --- | --- |
  | adult | 118/129 → 118/129 | 219/230 → 219/230 |
  | credit_default | 298/421 → 298/421 | 610/731 → 610/731 |

- A target has no marginal of its own. `mutate` and `calibrate` therefore act on the hidden `__delta__` column on the target's behalf: a shift, scale or mean change requested for the target is solved on δ, and infeasible requests (for example one that would make δ negative) raise `ScenarioError`. Mutating the base moves the target with it, which preserves durations. `identity` targets are derived, so they are changed through their inputs. `scenarios.merge` applies each component's transforms inside that component's sampling.
- A constraint confirmed *after* fitting is enforced by rejection. Fit again with it to model it structurally.
- The temporal pipeline models its value columns with its own temporal models, so transforms apply to cross-sectional generation only.
- Fingerprint content hashes change (format version, the `transforms` field, the profiler's `structure` setting, the diagnostics). Generated bytes are unchanged wherever no transform applies: the golden Parquet/CSV hashes are identical, and only the golden fingerprint hash was re-recorded.
