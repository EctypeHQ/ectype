"""Every place that reads the support thresholds is reviewed (ADR-0029, section 3).

The scan parses ``src/ectype`` with ``ast`` and lists, per function, every read of
``min_category_support`` or ``rare_cell_min`` and every call of a row-counting primitive.
Each place must be in :data:`ALLOWED` with its status and the reason it is safe under a
privacy unit; a new place fails the test until it is reviewed, and an entry whose place is
gone fails too, so the list stays the inventory of the ADR.

Statuses: ``layer`` the row case of the primitives the support layer wraps; ``exact`` the row
rule plus the layer's unit count (the component takes a ``Support``); ``bounded`` the
component receives ``Support.bounded_policy()`` from the profiler under a unit; ``entities``
already counts entities; ``measure`` measurement only, nothing stored from it; ``words`` not
data-derived (names the minimum in a message or on a page); ``unused`` not reached by a fit
with a unit.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "ectype"
#: the support layer itself, which may read the thresholds anywhere
LAYER = "fingerprint/support.py"
ATTRS = {"min_category_support", "rare_cell_min"}
PRIMITIVES = {"pool_categories", "clip_bounds", "quantile_levels", "suppress_counts",
              "needs_coarse_summary", "support_clip_levels", "_clip_stat", "leaf_min_for",
              "cell_min_for", "differing_floor"}

E_MARG = "the row rule, then the privacy units of the values through the Support it is given"
B_PROF = "the profiler passes Support.bounded_policy() under a unit"

B_PANEL = ("ADR-0031's guards over entities (temporal._counting) when the panel's entity is the "
           "only unit; Support.bounded_policy() from the profiler otherwise")

ALLOWED: dict[tuple[str, str], tuple[str, str]] = {
    # the row primitives
    ("fingerprint/disclosure.py", "_clip_stat"): ("layer", "row clip bound"),
    ("fingerprint/disclosure.py", "clip_bounds"): ("layer", "row clip bounds"),
    ("fingerprint/disclosure.py", "needs_coarse_summary"): ("layer", "row summary rule"),
    ("fingerprint/disclosure.py", "pool_categories_where"): ("layer", "row label rule"),
    ("fingerprint/disclosure.py", "quantile_levels"): ("layer", "row quantile grid"),
    ("fingerprint/disclosure.py", "support_clip_levels"): ("layer", "row clip levels"),
    ("fingerprint/disclosure.py", "suppress_counts"): ("layer", "row cell rule"),
    # targets and the metrics that store target values
    ("fingerprint/disclosure.py", "count_minimum"): ("layer", "the minimum of the count rules"),
    ("fingerprint/comparison.py", "compare"): (
        "measure", "compares two stored label sets; nothing stored"),
    ("fingerprint/targets.py", "_held_values"): (
        "exact", "point masses of a target need rows and units in the table as given"),
    ("fingerprint/targets.py", "_has_unit_bounds"): (
        "exact", "a tail target only where unit clip bounds exist on both sides"),
    ("validation/metrics/univariate.py", "category_codes_from_data"): (
        "exact", "labels pooled by units when the frame's support counts them"),
    ("validation/metrics/univariate.py", "_quantile_summary"): (
        "exact", "grid levels thinned by the frame's support"),
    ("validation/metrics/univariate.py", "Granularity.measure"): (
        "exact", "point masses need units; round-value shares the bounded minimum"),
    ("validation/metrics/univariate.py", "Granularity._summary"): (
        "exact", "the summary of values already merged under units (measure), or of a "
        "candidate merged into a unit-counted reference's values (measure_under)"),
    ("validation/metrics/univariate.py", "Tail.measure"): (
        "exact", "tail quantiles inside the unit clip bounds"),
    ("validation/metrics/bivariate.py", "Contingency._cells"): (
        "exact", "cells need units (measure); a candidate without units coded with the "
        "reference's label sets (measure_under)"),
    ("validation/metrics/temporal.py", "TransitionMetric.from_sequences"): (
        "unused", "temporal metrics apply only with a time column; build_targets sets none"),
    # marginals
    ("models/marginals.py", "CategoricalMarginal.fit"): ("exact", E_MARG),
    ("models/marginals.py", "DiscreteEmpiricalMarginal._fit_support"): ("exact", E_MARG),
    ("models/marginals.py", "DiscreteEmpiricalMarginal.fit"): ("exact", E_MARG),
    ("models/marginals.py", "DiscreteEmpiricalMarginal.fit_exact"): ("exact", E_MARG),
    ("models/marginals.py", "EmpiricalMarginal._fit_grid"): ("exact", E_MARG),
    ("models/marginals.py", "EmpiricalMarginal.fit"): ("exact", E_MARG),
    ("models/marginals.py", "_power_tail"): (
        "exact", "not fitted where units are counted (EmpiricalMarginal._fit_grid, ADR-0032)"),
    ("models/marginals.py", "MixedMarginal.fit"): (
        "exact", "atoms need units; lattice and level bands under the bounded minimum"),
    ("models/marginals.py", "UniformMarginal.fit"): ("exact", E_MARG),
    ("models/marginals.py", "_count_grid"): ("exact", E_MARG),
    ("models/encoding.py", "_kept_cells"): (
        "exact", "withheld cells need rows and units (conditional.stored_level, level_units)"),
    ("models/marginals.py", "_fit_slab"): ("exact", E_MARG),
    ("models/marginals.py", "_shift_grid"): ("exact", E_MARG),
    ("profiling/univariate.py", "few_valued_times"): ("exact", E_MARG),
    ("profiling/univariate.py", "fit_categorical"): ("exact", E_MARG),
    ("profiling/univariate.py", "_fit_marginal"): (
        "exact", "selection decisions by rows; every stored fit gets the Support"),
    ("profiling/univariate.py", "few_times_reason"): ("words", "names the minimum in a note"),
    ("profiling/univariate.py", "marginal_note"): ("words", "names the minimum in a note"),
    # the profiler
    ("profiler.py", "_unit_messages"): ("words", "the messages of ADR-0029, section 8"),
    ("profiler.py", "_unit_schema"): ("exact", "schema bounds moved to the unit clip bounds"),
    ("profiler.py", "merged_values_note"): (
        "exact", "a note on merged values; none where fewer than the minimum of units hold them"),
    ("profiler.py", "lone_columns"): (
        "exact", "the row rule; _lone_in_units asks the same of the units"),
    ("profiler.py", "_numbers_to_placeholder"): (
        "measure", "before the units are known: rows only (open, reported)"),
    ("profiler.py", "Profiler.fit"): ("words", "names the minimum in an error message"),
    ("profiler.py", "_warn_lone_columns"): ("words", "names the minimum in a warning"),
    ("profiler.py", "_quality_stored"): ("words", "whether the level stores the record"),
    # schema, pseudonyms, reference keys, conditional tables, the chain
    ("profiling/structural.py", "_bounds"): (
        "exact", "row bounds; moved inward by profiler._unit_schema under a unit"),
    ("profiling/structural.py", "_constant"): ("words", "names the minimum in a note"),
    ("profiling/structural.py", "_profile_column"): (
        "measure", "a type decision before the units are known: rows only (open, reported)"),
    ("profiling/structural.py", "written_form"): (
        "bounded", "recomputed by profiler._unit_schema under the bounded policy"),
    ("profiling/structural.py", "_coarse_n_unique"): (
        "measure", "a coarsened count of distinct values (count rules: ADR-0031)"),
    ("profiling/structural.py", "_personal_default"): ("measure", "a role decision"),
    ("profiling/structural.py", "_reference_default"): ("measure", "a role decision"),
    ("profiling/pseudonym.py", "_pseudonymise_column"): ("exact", "levels need units"),
    ("profiling/pseudonym.py", "_stored_parts"): ("exact", "levels need units"),
    ("profiling/pseudonym.py", "repeat_share"): ("measure", "a role decision"),
    ("profiling/reference.py", "_rewrite"): (
        "exact", "group-size bounds moved by profiler._unit_schema; sizes via the marginals"),
    ("profiling/conditional.py", "fit_cpt"): (
        "exact", "cells and parent levels need units; a remainder below them is dropped"),
    ("profiling/conditional.py", "stored_level"): (
        "exact", "receives which cells few units hold (small) and whether the pool has enough"),
    ("models/chain.py", "ChainCopula.fit"): (
        "exact", "leaves collapsed to units; cells, blocks and fallbacks need units"),
    ("models/forest.py", "leaf_min_for"): ("words", "a floor derived from the policy"),
    ("models/forest.py", "ForestCopula.fit"): ("bounded", B_PROF),
    ("models/mixtures.py", "GaussianMixtureCopula.fit"): ("bounded", B_PROF),
    # structure detectors and other secondary stores
    ("profiling/structure.py", "working_frame"): ("bounded", B_PROF),
    ("profiling/calendar.py", "_profile"): ("bounded", B_PROF + " (detect_calendars)"),
    ("profiling/intraday.py", "_bins"): ("bounded", B_PROF + " (detect_intraday)"),
    ("profiling/intraday.py", "_profile"): ("bounded", B_PROF + " (detect_intraday)"),
    ("profiling/intraday.py", "detect_column"): ("bounded", B_PROF + " (detect_intraday)"),
    ("profiling/coordinates.py", "cell_min_for"): ("bounded", B_PROF + " (plan_coordinates)"),
    ("profiling/coordinates.py", "fit_cells"): ("bounded", B_PROF + " (plan_coordinates)"),
    ("profiling/coordinates.py", "min_rows_for"): ("bounded", B_PROF + " (plan_coordinates)"),
    ("profiling/entity.py", "_Detector.__init__"): ("bounded", B_PROF + " (plan_entities)"),
    ("profiling/entity.py", "plan_entities"): ("bounded", B_PROF),
    ("profiling/functional.py", "_Detector.__init__"): ("bounded", B_PROF + " (functions)"),
    ("profiling/shapes.py", "email_spec"): ("bounded", B_PROF + " (identifiers)"),
    ("profiling/shapes.py", "identifier_spec"): ("bounded", B_PROF + " (identifiers)"),
    ("profiling/shapes.py", "learn_formats"): ("bounded", B_PROF + " (identifiers)"),
    ("profiling/constraints.py", "_tasks"): ("bounded", B_PROF + " (suggest_constraints)"),
    ("profiling/copies.py", "detect_copies"): (
        "measure", "whether a near-copy is modelled; its rows are a hidden column"),
    ("profiling/copies.py", "differing_floor"): ("measure", "a detection floor"),
    ("profiling/sums.py", "_Planner.accept"): ("measure", "which parts a sum has"),
    ("profiling/sums.py", "_Planner.complete"): ("measure", "which parts a sum has"),
    ("profiling/multivariate.py", "_n_bins"): ("measure", "bins of the association screen"),
    ("quality/checks.py", "_timeliness"): ("bounded", B_PROF + " (the quality record)"),
    ("quality/checks.py", "analyse"): ("bounded", B_PROF + " (the quality record)"),
    # temporal
    ("temporal/suggest.py", "suggest_temporal"): ("entities", "suggestions count entities"),
    ("temporal/panel.py", "PanelModel.fit"): ("entities", B_PANEL),
    ("temporal/panel_parts.py", "choose_scale"): ("entities", B_PANEL),
    ("temporal/panel_parts.py", "discrete_state"): ("entities", B_PANEL),
    ("temporal/panel_parts.py", "guard_bounds"): ("entities", B_PANEL),
    ("temporal/panel_parts.py", "hard_bounds"): ("entities", B_PANEL),
    ("temporal/panel_parts.py", "entity_clip_bounds"): ("entities", B_PANEL),
    ("temporal/panel_parts.py", "_lifetime_summary_counted"): (
        "unused", "the row form of the lifetimes; with entities counted lifetime_summary's own"),
    ("temporal/panel_parts.py", "lifetime_summary"): ("entities", "counts entities (ADR-0026)"),
    ("temporal/events.py", "EventModel._fit_numeric"): ("bounded", B_PROF + " (events)"),
    ("temporal/events.py", "EventModel.fit"): ("bounded", B_PROF + " (events)"),
    ("temporal/events.py", "_fit_categorical"): ("bounded", B_PROF + " (events)"),
    ("temporal/events.py", "fit_calendar"): ("bounded", B_PROF + " (events)"),
    # the fill (ADR-0030): it counts the panel's entities at every level except research;
    # the entity table has one row per entity (entities with 3 or more periods)
    ("temporal/fill.py", "FillModel.fit"): (
        "entities", "m (and rare_cell_min) read for three things only: the section's word "
        "'counted' (entities, or rows when both minima are 1); the gate m > 1 of "
        "_between_units; and shrunk_levels' minimum, compared with the number of entity "
        "levels (one per entity of the entity table), below which no spread is used (the "
        "stored phi, tau2, factor are coarsened over all those entities). Every stored "
        "object of the fit comes from the support layer with the entity codes as units "
        "(plan_row_columns and Profiler._fit(units=)) or from the entity table, whose rows "
        "are entities; the call of discrete_state stores only a column name, and that "
        "decision does not depend on m"),
    ("temporal/fill.py", "_between_units"): (
        "entities", "counts the entity table's rows (one per entity) per distinct value of "
        "a level or continuous attribute; a stored number at a value held by fewer than m "
        "entities is moved to the midpoint of two neighbouring entities' values (ruling of "
        "2026-11-28; a stopgap, not extended)"),
    ("temporal/fill.py", "_withdraw_bounds"): (
        "entities", "counts the entity table's rows (one per entity) at or beyond each "
        "column bound of the entity component; a bound with fewer than m entities is "
        "withdrawn (stopgap for ADR-0031's rule for stored bounds, not extended)"),
    ("temporal/fill.py", "atoms_of"): (
        "entities", "values are one column of the entity table (one row per entity): "
        "needs_coarse_summary on the number of entities; an atom is kept only when m "
        "entities hold it, the rest summarised only when m entities are at no atom "
        "(review point 4)"),
    ("temporal/skeleton.py", "column_windows"): (
        "entities", "a bound is kept only when m entities have a value in some column on "
        "each side of it (present[:, a:b].any(axis=1).sum() counts entities, not rows); the "
        "stored bound is a date of the dataset's calendar (ruling 6); called by the fill "
        "only, not by format 2"),
    ("temporal/skeleton.py", "lifetimes_and_gaps"): (
        "exact", "the gap rate needs m missing periods (rows of the grid, not entities); "
        "format 2 (PanelModel.fit) calls it under Support.bounded_policy() under a unit; "
        "the fill keeps the rate only when its missing periods come from m distinct "
        "entities, counted by the support layer (fill._gap_rate_in_entities). The lifetimes "
        "come from lifetime_summary, which counts entities"),
    ("validation/panel.py", "season_targets"): (
        "entities", "the minimum of entities; with entities counted its values rank over them"),
    ("validation/panel.py", "_peak"): (
        "bounded", B_PROF + " (format 2's panel targets, through entity_measures); format "
        "3: the support layer's clip bound with the panel's entity as the unit (m entities "
        "at or beyond it; ruling 3 of 2026-11-28 on plan step 5)"),
    ("validation/panel.py", "stored_entity_share"): (
        "entities", "a format-3 share: its denominator and numerator counted in entities by "
        "Support.unit_count (fewer than m: left out, or stored as 0; the complement fewer than "
        "m: 1), and the m - 1 largest entities holding at most half of the numerator's rows "
        "(ruling 1 of 2026-11-28 on plan step 5)"),
    ("validation/panel.py", "period_totals"): (
        "entities", "a period enters a stored total with m entities with a value and its "
        "m - 1 largest holding at most half of the absolute total (ruling 2)"),
    ("validation/panel.py", "fill_panel_targets"): (
        "entities", "the entity metrics with m entities of 3+ periods; zero-run targets only "
        "where m entities hold a zero (Support.unit_count); every share through "
        "stored_entity_share; 'rows' under research only"),
    ("validation/panel.py", "panel_targets"): ("entities", "counts entities (ADR-0026)"),
    # not reached by a unit fit, or not data-derived
    ("profiling/sketches.py", "ColumnSketch.summary"): ("unused", "not called by Profiler.fit"),
    ("profiling/sketches.py", "empirical_spec_from_sketch"): (
        "unused", "not called by Profiler.fit"),
    ("relational/fit.py", "RelationalProfiler._count_strata"): (
        "unused", "RelationalProfiler has no privacy_unit option"),
    ("relational/fit.py", "RelationalProfiler._relationship_fit"): (
        "unused", "RelationalProfiler has no privacy_unit option"),
    ("relational/fit.py", "association"): ("unused", "RelationalProfiler has no unit option"),
    ("reporting/render.py", "_privacy"): ("words", "the policy shown on the report page"),
    ("privacy/audit.py", "audit_support"): (
        "measure", "the independent audit reads the minimum it checks the fingerprint against"),
}


def scan() -> dict[tuple[str, str], set[str]]:
    out: dict[tuple[str, str], set[str]] = {}
    for p in sorted(SRC.rglob("*.py")):
        mod = p.relative_to(SRC).as_posix()
        if mod == LAYER:
            continue
        stack: list[str] = []

        class V(ast.NodeVisitor):
            def visit_FunctionDef(self, n: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                stack.append(n.name)
                self.generic_visit(n)
                stack.pop()

            visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

            def visit_ClassDef(self, n: ast.ClassDef) -> None:
                stack.append(n.name)
                self.generic_visit(n)
                stack.pop()

            def visit_Attribute(self, n: ast.Attribute) -> None:
                if n.attr in ATTRS and isinstance(n.ctx, ast.Load):
                    out.setdefault((mod, ".".join(stack) or "<module>"), set()).add(n.attr)
                self.generic_visit(n)

            def visit_Call(self, n: ast.Call) -> None:
                f = n.func
                name = f.id if isinstance(f, ast.Name) else (
                    f.attr if isinstance(f, ast.Attribute) else None)
                if name in PRIMITIVES:
                    out.setdefault((mod, ".".join(stack) or "<module>"), set()).add(name)
                self.generic_visit(n)

        V().visit(ast.parse(p.read_text(encoding="utf-8")))
    return out


def test_every_threshold_read_is_reviewed() -> None:
    found = scan()
    new = sorted(set(found) - set(ALLOWED))
    assert not new, ("places that read min_category_support or rare_cell_min (or call a row "
                     "primitive) outside fingerprint/support.py without a reviewed entry in "
                     f"ALLOWED (ADR-0029): {new}")


def test_no_stale_entries() -> None:
    gone = sorted(set(ALLOWED) - set(scan()))
    assert not gone, f"ALLOWED lists places that no longer read a threshold: {gone}"


def test_every_entry_has_a_status_and_a_reason() -> None:
    statuses = {"layer", "exact", "bounded", "entities", "measure", "words", "unused"}
    for place, (status, reason) in ALLOWED.items():
        assert status in statuses and reason.strip(), place


def test_layer_is_the_only_unit_counter() -> None:
    """Distinct units are counted in the layer only: no other module builds unit codes."""
    for p in sorted(SRC.rglob("*.py")):
        mod = p.relative_to(SRC).as_posix()
        if mod in (LAYER, "privacy/audit.py"):
            continue
        assert "unit_codes(" not in p.read_text(encoding="utf-8"), mod
