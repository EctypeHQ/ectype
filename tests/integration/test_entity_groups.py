"""Entity groups end to end (ADR-0013), on a fabricated loans table.

Every loan repeats its bank: a code (the key, 2,000 banks with power-law frequencies) and five
attributes of the bank, among them an officer's name and a phone number, which are personal
data and therefore pseudonymised (ADR-0010). A few rows carry another bank's city (dirt). The
borrower's region and the amount depend on the bank. Every name and number is made up.
"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import polars as pl
import pytest

from ectype.fingerprint.comparison import compare
from ectype.fingerprint.core import Fingerprint
from ectype.fingerprint.disclosure import resolve_policy
from ectype.generation.generator import Generator
from ectype.generation.parallel import generate_parallel
from ectype.profiler import Profiler
from ectype.profiling.entity import plan_entities
from ectype.profiling.pseudonym import pseudonymise
from ectype.profiling.structural import profile_structure
from ectype.scenarios import merge, mutate
from ectype.types import Role
from ectype.validation.metrics.base import METRICS
from ectype.validation.metrics.univariate import rank_profiles
from ectype.validation.validator import pseudonym_labels, validate

N = 20_000
N_BANKS = 2000
KEY = "bank_code"
ATTRIBUTES = ["bank_city", "bank_state", "bank_kind", "bank_officer_name", "bank_phone"]
ANCHOR = "bank_state"                      # the attribute with few values: the key follows it
LOOKED_UP = [a for a in ATTRIBUTES if a != ANCHOR]
PERSONAL = ["bank_officer_name", "bank_phone"]
STANDARD = resolve_policy("standard")
SUPPORT = STANDARD.min_category_support


def population() -> pl.DataFrame:
    """The banks: the same ones whatever the size of the table drawn from them."""
    rng = np.random.default_rng(12345)
    state = rng.integers(0, 40, N_BANKS)
    first = rng.choice(["Ann", "Bob", "Cy", "Dee", "Eve", "Flo", "Gus", "Hal"], N_BANKS)
    return pl.DataFrame({
        KEY: [f"{7 * i + 13:07d}" for i in range(N_BANKS)],
        "bank_city": [f"City{rng.integers(0, 600):03d}" for _ in range(N_BANKS)],
        "bank_state": [f"S{s:02d}" for s in state],
        "bank_kind": rng.choice(["commercial", "savings", "credit union"], N_BANKS,
                                p=[0.6, 0.3, 0.1]),
        "bank_officer_name": [f"{a} Mc{rng.integers(0, 10**6):06d}" for a in first],
        "bank_phone": [f"({rng.integers(200, 999)}) {rng.integers(200, 999)}-"
                       f"{rng.integers(0, 9999):04d}" for _ in range(N_BANKS)],
        "state_no": state,
    })


def loans(n: int, seed: int = 0, dirty: float = 0.002) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    pop = population()
    w = 1.0 / np.arange(1, N_BANKS + 1) ** 1.05
    bank = rng.choice(N_BANKS, n, p=w / w.sum())
    state = pop["state_no"].to_numpy()[bank]
    region = np.where(rng.random(n) < 0.85, state % 8, rng.integers(0, 8, n))
    amount = np.round(np.exp(rng.normal(10 + 0.6 * (state % 5), 0.7)), 2)
    df = pop.drop("state_no")[bank].with_columns(
        pl.Series("region", [f"R{r}" for r in region]),
        pl.Series("amount", amount),
        pl.Series("term", rng.choice([60, 84, 120, 240, 300], n)),
    )
    wrong = pl.Series(rng.random(n) < dirty)
    other = pop["bank_city"][rng.integers(0, N_BANKS, n)]
    return df.with_columns(pl.when(wrong).then(other).otherwise(pl.col("bank_city"))
                           .alias("bank_city"))


def archive_strings(path) -> set[str]:
    """Every string a ``.dfp`` holds: each JSON key and string value of every JSON member, each
    element of every text array, the lines of the checksum list and the member names."""
    out: set[str] = set()

    def walk(o) -> None:
        if isinstance(o, dict):
            for key, v in o.items():
                out.add(str(key))
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            out.add(o)

    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            data = zf.read(name)
            out.add(name)
            if name.endswith(".json"):
                walk(json.loads(data))
            elif name.endswith(".npy"):
                arr = np.load(io.BytesIO(data), allow_pickle=False)
                if arr.dtype.kind in "US":
                    out.update(str(x) for x in arr.ravel().tolist())
            else:
                out.update(data.decode("utf-8").split())
    return out


def leaked(strings: set[str], real: set[str]) -> list[str]:
    """Real values that occur in ``strings``, as a whole string or inside one."""
    blob = "\x00".join(strings)
    return [v for v in real if v in blob]


def _measure(fp: Fingerprint, frame: pl.DataFrame, kind: str, *cols: str):
    schemas = {c.name: c for c in fp.manifest.columns}
    return METRICS.get(kind)().measure(frame, [schemas[c] for c in cols], STANDARD)


@pytest.fixture(scope="module")
def source() -> pl.DataFrame:
    return loans(N, seed=0)


@pytest.fixture(scope="module")
def fp(source) -> Fingerprint:
    return Profiler(seed=1).fit(source)


@pytest.fixture(scope="module")
def plain(source) -> Fingerprint:
    """The same fit with every column modeled separately."""
    return Profiler(seed=1, structure="off").fit(source)


@pytest.fixture(scope="module")
def synthetic(fp) -> pl.DataFrame:
    return Generator(fp).generate(N, seed=3)


def _inconsistent(frame: pl.DataFrame, mapping: pl.DataFrame, columns: list[str]) -> float:
    """Share of the rows with a kept key whose ``columns`` are not those of the key's bank
    (a pooled ``__other__`` value matches anything)."""
    rows = frame.filter(pl.col(KEY).is_not_null() & (pl.col(KEY) != "__other__"))
    joined = rows.join(mapping, on=KEY, how="left", suffix="_true")
    bad = pl.any_horizontal([(pl.col(c) != pl.col(f"{c}_true")) & (pl.col(c) != "__other__")
                             | pl.col(f"{c}_true").is_null() for c in columns])
    return float(joined.select(bad.mean()).item())


# -- detection -------------------------------------------------------------------------------


def test_the_group_is_found_and_nothing_else(fp):
    groups = {g.key: g for g in fp.manifest.model.entities}
    assert set(groups) == {KEY}
    group = groups[KEY]
    assert [a.column for a in group.attributes] == LOOKED_UP
    assert group.anchor is not None and group.anchor.column == ANCHOR
    assert group.source == "detected"
    schemas = {c.name: c for c in fp.manifest.columns}
    for a in LOOKED_UP:
        # (a pooled categorical also notes its pooled labels, ADR-0026)
        assert any("attribute of 'bank_code'" in n for n in schemas[a].notes)
    assert any(n.startswith("anchor of the detected entity group")
               for n in schemas[ANCHOR].notes)
    assert " ".join(schemas["bank_city"].notes).count("not reproduced") == 1  # the dirty rows
    for a in PERSONAL:
        assert schemas[a].role == Role.PSEUDONYM
    assert schemas[KEY].role == Role.FEATURE
    # every column of the group is modeled as without it: the group is a step after decoding
    assert {KEY, *ATTRIBUTES} <= set(fp.manifest.model.marginals)
    diag = fp.manifest.diagnostics["entities"]
    assert diag["applied"][0]["key"] == KEY and diag["applied"][0]["anchor"]


def test_the_decision_is_the_same_at_20_000_and_200_000_rows():
    found = {}
    for n in (20_000, 200_000):
        df = loans(n, seed=4)
        cols = profile_structure(df, policy="standard")
        df, cols, _ = pseudonymise(df, cols, STANDARD, 0)
        plan = plan_entities(df, cols, STANDARD, seed=0)
        found[n] = ({t.key: [a.column for a in t.attributes] for t in plan.tables},
                    plan.anchors, {c.name: (c.role, c.logical_type) for c in cols})
    assert found[20_000] == found[200_000]
    assert found[20_000][:2] == ({KEY: LOOKED_UP}, {KEY: ANCHOR})


def test_off_disables_it_and_confirmed_needs_a_declaration(source, plain):
    assert plain.manifest.model.entities == []
    assert "entities" not in plain.manifest.diagnostics
    quiet = Profiler(seed=1, structure="confirmed").fit(source)
    assert quiet.manifest.model.entities == []
    said = Profiler(seed=1, structure="confirmed",
                    entities={KEY: ["bank_city", "bank_kind"]}).fit(source)
    group = said.manifest.model.entities[0]
    assert group.key == KEY and group.source == "declared"
    assert [a.column for a in group.attributes] == ["bank_city"]
    assert group.anchor is not None and group.anchor.column == "bank_kind"
    out = Generator(said).generate(4000, seed=1)
    mapping = population().select(KEY, "bank_city", "bank_kind", "bank_state")
    assert _inconsistent(out, mapping, ["bank_kind"]) == 0.0
    assert _inconsistent(out, mapping, ["bank_city"]) < 0.002
    # not declared: not tied (0.019 after ADR-0031, 0.02 before: the threshold is the order
    # of magnitude, the tied ones are below 0.002)
    assert _inconsistent(out, mapping, ["bank_state"]) > 0.01
    with pytest.raises(ValueError, match="structure='off'"):
        Profiler(structure="off", entities={KEY: ["bank_city"]})


# -- what is generated -----------------------------------------------------------------------


def test_synthetic_rows_carry_one_bank_per_code(fp, plain, synthetic, source):
    mapping = population().select(KEY, "bank_city", "bank_state", "bank_kind")
    real = ["bank_city", "bank_state", "bank_kind"]
    assert 0.0 < _inconsistent(source, mapping, real) < 0.004    # the dirty rows
    assert _inconsistent(synthetic, mapping, ["bank_state", "bank_kind"]) == 0.0
    # (two banks have no entry for the city: their dirty rows left no value with the support)
    assert _inconsistent(synthetic, mapping, ["bank_city"]) < 0.002
    # without the group: 12% of the rows mix two banks with the default chain copula (it was
    # more than half with the Gaussian copula, the default before ADR-0015)
    before = _inconsistent(Generator(plain).generate(N, seed=3), mapping, real)
    assert before > 0.05
    # the pseudonymised attributes: one token of each per bank, on every row
    keyed = synthetic.filter(pl.col(KEY) != "__other__")
    per_bank = keyed.group_by(KEY).agg([pl.col(a).n_unique() for a in ATTRIBUTES])
    for a in ATTRIBUTES:
        if a == "bank_city":
            assert (per_bank[a] > 1).sum() <= 3, a
        else:
            assert per_bank[a].max() == 1, a
    for a in PERSONAL:
        tokens = keyed.group_by(a).agg(pl.col(KEY).n_unique().alias("banks"))
        assert tokens["banks"].max() == 1, a                     # and one bank per token


def test_columns_and_dtypes_are_those_of_the_source(fp, synthetic, source):
    assert synthetic.columns == source.columns
    assert synthetic.schema == source.schema
    for a in ATTRIBUTES:
        assert synthetic[a].null_count() == 0


def test_entity_frequencies_and_the_pooled_bucket(fp, plain, synthetic, source):
    a = _measure(fp, source, "univariate.frequencies", KEY)
    b = _measure(fp, synthetic, "univariate.frequencies", KEY)
    ref, got = rank_profiles(a, b)
    metric = METRICS.get("univariate.frequencies")()
    assert metric.distance(ref, got) < 0.04
    counts = source.group_by(KEY).len()
    pooled = counts.filter(pl.col("len") < SUPPORT)["len"].sum() / N
    assert abs((synthetic[KEY] == "__other__").mean() - pooled) < 0.02
    # a pooled bank has no entry: its attributes look like those of the pooled source rows
    rare = source.join(counts.filter(pl.col("len") < SUPPORT), on=KEY, how="semi")
    out = synthetic.filter(pl.col(KEY) == "__other__")
    for col in ("bank_state", "bank_kind"):
        want = rare[col].value_counts(normalize=True).rename({"proportion": "p"})
        have = out[col].value_counts(normalize=True).rename({"proportion": "q"})
        both = want.join(have, on=col, how="full", coalesce=True).fill_null(0.0)
        assert 0.5 * (both["p"] - both["q"]).abs().sum() < 0.12, col
    # their personal attributes are all below the support minimum: pooled, like the key, and
    # written as fresh stand-ins of their own pools (ADR-0019), never as a kept token
    for a in PERSONAL:
        kept_a = set(fp.arrays.get(fp.manifest.model.marginals[a].arrays["labels"]).tolist())
        assert (~out[a].is_in(sorted(kept_a))).mean() > 0.95


def test_the_key_depends_on_other_columns_about_as_a_plain_categorical(fp, plain, synthetic,
                                                                      source):
    other = Generator(plain).generate(N, seed=3)
    for kind, col in (("bivariate.cramers_v", "region"),
                      ("bivariate.correlation_ratio", "amount")):
        real = float(_measure(fp, source, kind, KEY, col))
        grouped = float(_measure(fp, synthetic, kind, KEY, col))
        separate = float(_measure(plain, other, kind, KEY, col))
        assert abs(grouped - real) <= abs(separate - real) + 0.05, (kind, real, grouped,
                                                                    separate)
    # the anchor keeps the dependence the model gave it: it is not overwritten
    real = float(_measure(fp, source, "bivariate.cramers_v", "bank_state", "region"))
    grouped = float(_measure(fp, synthetic, "bivariate.cramers_v", "bank_state", "region"))
    assert abs(grouped - real) < 0.1


def test_validation_passes_more_sealed_targets_than_separate_columns(fp, plain, synthetic):
    report = validate(fp, synthetic)
    other = validate(plain, Generator(plain).generate(N, seed=3))
    assert report.structural_passed
    assert report.sealed.n == other.sealed.n
    assert report.sealed.n_passed >= other.sealed.n_passed + 8
    pairs = [r for r in report.sealed.results
             if set(r.columns) <= {KEY, *ATTRIBUTES} and len(r.columns) == 2]
    assert pairs and all(r.passed for r in pairs), [r.id for r in pairs if not r.passed]


# -- disclosure ------------------------------------------------------------------------------


def test_no_real_personal_value_in_the_fingerprint_or_the_output(fp, synthetic, tmp_path):
    pop = population()
    real = set(pop["bank_officer_name"].to_list()) | set(pop["bank_phone"].to_list())
    strings = archive_strings(fp.save(tmp_path / "loans.dfp"))
    assert leaked(strings, real) == []
    cells = set()
    for a in PERSONAL:
        cells |= set(synthetic[a].drop_nulls().to_list())
    assert not cells & real
    assert leaked(cells, real) == []
    # the search works: the plain columns of the group are found
    assert leaked(strings, set(pop["bank_state"].to_list()))


def test_every_table_entry_is_backed_by_the_support_minimum(fp, source):
    group = fp.manifest.model.entities[0]
    keys = fp.arrays.get(group.keys).tolist()
    counts = dict(source.group_by(KEY).len().iter_rows())
    assert keys and all(counts[k] >= SUPPORT for k in keys)
    assert len(keys) < source[KEY].n_unique()                    # rare banks have no entry
    # an attribute that is not pseudonymised: the stored pair occurs that often in the source
    for attr in group.attributes:
        if attr.column in PERSONAL:
            continue
        values = fp.arrays.get(attr.values).tolist()
        state = fp.arrays.get(attr.state).tolist()
        pairs = dict(((k, v), c) for k, v, c in source.group_by([KEY, attr.column]).len()
                     .iter_rows())
        for k, v, s in zip(keys, values, state):
            if s == 1:
                assert pairs[(k, v)] >= SUPPORT, (attr.column, k)


# -- the rest of the engine -------------------------------------------------------------------


def test_save_load_determinism_and_parallel_generation(fp, synthetic, tmp_path):
    path = fp.save(tmp_path / "loans.dfp")
    loaded = Fingerprint.load(path)
    assert loaded.content_hash() == fp.content_hash()
    again = Generator(loaded).generate(N, seed=3)
    assert again.equals(synthetic)
    assert not Generator(fp).generate(2000, seed=4).equals(synthetic.head(2000))
    sequential = Generator(fp).generate(9000, seed=5, chunk_size=2500)
    out = tmp_path / "parallel.parquet"
    generate_parallel(path, 9000, 5, chunk_size=2500, workers=2, path=out)
    assert pl.read_parquet(out).equals(sequential)
    refit = Profiler(seed=1).fit(loans(N, seed=0))
    assert refit.content_hash() == fp.content_hash()


def test_holdout_validation_and_drift_run_on_grouped_columns(fp, synthetic):
    holdout = loans(6000, seed=9)
    report = validate(fp, synthetic, holdout=holdout)
    assert report.holdout is not None and report.holdout.n > 0
    assert not [r for r in report.holdout.results if r.error and "missing" in r.error]
    other = Profiler(seed=2).fit(loans(N, seed=7))
    drift = compare(fp, other)
    assert not drift.errors
    assert not drift.schema["type_changes"] and not drift.schema["role_changes"]
    group = {KEY, *ATTRIBUTES}
    assert not [r.id for r in drift.drifted_targets if set(r.columns) <= group], drift.summary()


def test_scenarios_keep_the_group_or_say_why_not(fp):
    moved = mutate(fp, shift={"amount": 1000.0}).fingerprint
    assert [g.key for g in moved.manifest.model.entities] == [KEY]
    out = Generator(moved).generate(3000, seed=1)
    mapping = population().select(KEY, "bank_kind", "bank_state")
    assert _inconsistent(out, mapping, ["bank_kind", "bank_state"]) == 0.0
    # a merge of inputs that hold the same group keeps it (ADR-0025)
    both = merge([fp, moved], [0.5, 0.5], n_sample=2000)
    assert [g.key for g in both.manifest.model.entities] == [KEY]
    out = Generator(both).generate(3000, seed=1)
    assert _inconsistent(out, mapping, ["bank_kind", "bank_state"]) == 0.0


def test_tokens_of_the_personal_attributes_are_those_of_their_marginals(fp, synthetic):
    labels = pseudonym_labels(fp)
    assert set(labels) == set(PERSONAL)
    group = fp.manifest.model.entities[0]
    for attr in group.attributes:
        if attr.column in PERSONAL:
            stored = {v for v, s in zip(fp.arrays.get(attr.values).tolist(),
                                        fp.arrays.get(attr.state).tolist()) if s == 1}
            assert stored and stored <= labels[attr.column]
            assert set(synthetic[attr.column].drop_nulls().to_list()) <= labels[attr.column]
