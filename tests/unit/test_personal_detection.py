"""Detection of columns that look like personal data (profiling.personal, ADR-0010).

All values are fabricated.
"""

from __future__ import annotations

import polars as pl
import pytest

from ectype.profiling.personal import WEAK_MIN_LEVELS, detect_personal, name_tokens

MANY = WEAK_MIN_LEVELS + 30

NAMES = [f"Person {i} Surname{i % 37}" for i in range(200)]
FIRMS = [f"Firm {i} Builders" for i in range(200)]
PHONES = [f"({200 + i % 700}) {300 + i % 600}-{i:04d}" for i in range(200)]
DASHED = [f"{200 + i % 700}-{300 + i % 600}-{i:04d}" for i in range(200)]
INTL = [f"+44 20 7946 {i:04d}" for i in range(200)]
EMAILS = [f"user{i}@mail{i % 5}.example.org" for i in range(200)]
SSNS = [f"{100 + i:03d}-{10 + i % 80:02d}-{1000 + i:04d}" for i in range(200)]
ADDRESSES = [f"{100 + i} Sample Street Apt {i % 9}" for i in range(200)]
LICENCES = [f"C10-{100000 + 7 * i}" for i in range(200)]


def _hint(name: str, values: list[str], levels: int | None = None, **kw):
    s = pl.Series(name, values, dtype=pl.String)
    return detect_personal(name, s, s.n_unique() if levels is None else levels, **kw)


# ---------------------------------------------------------------------------------------------
# tokens
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, tokens", [
    ("contactPhone", ["contact", "phone"]),
    ("CONTACT_1_NAME", ["contact", "1", "name"]),
    ("Contractor's Business Name", ["contractor", "business", "name"]),
    ("e_mail", ["email"]),
    ("E-Mail Address", ["email", "address"]),
    ("firstname", ["first", "name"]),
    ("DOB", ["birth", "date"]),
    ("owners", ["owner"]),
    ("address1", ["address", "1"]),
    ("filename", ["filename"]),
    ("HTTPStatus", ["http", "status"]),
])
def test_name_tokens(name, tokens):
    assert name_tokens(name) == tokens


# ---------------------------------------------------------------------------------------------
# what is caught
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, values, kind", [
    # value patterns, whatever the column is called
    ("col_17", EMAILS, "e-mail address"),
    ("col_17", PHONES, "phone number"),
    ("col_17", DASHED, "phone number"),
    ("col_17", INTL, "phone number"),
    ("col_17", SSNS, "social security number"),
    # name tokens confirmed by the values
    ("contact_email", [e.replace(".example.org", "") for e in EMAILS], "e-mail address"),
    ("Phone #", [p.replace("(", "").replace(") ", "") for p in PHONES], "phone number"),
    ("mobile", [f"07{i:09d}" for i in range(200)], "phone number"),
    ("License #", LICENCES, "licence number"),
    ("licence_no", LICENCES, "licence number"),
    ("passport", [f"X{1000000 + i}" for i in range(200)], "passport number"),
    ("ssn", [f"{100000000 + i}" for i in range(200)], "social security number"),
    # person names by qualifier
    ("first_name", NAMES, "person name"),
    ("LastName", NAMES, "person name"),
    ("applicant_name", NAMES, "person name"),
    ("CONTACT_1_NAME", NAMES, "person name"),
    ("Contractor's Business Name", FIRMS, "person name"),
    ("employee_name", NAMES[:8], "person name"),          # few levels: still a name
    ("dob", [f"{1 + i % 28:02d}/{1 + i % 12:02d}/19{50 + i % 40}" for i in range(200)],
     "date of birth"),
    # name tokens alone, with many levels
    ("name", NAMES, "name"),
    ("company_name", FIRMS, "organisation name"),
    ("mailing_address", ADDRESSES, "address"),
    ("Applicant Address 1", ADDRESSES, "address"),
    ("street", ADDRESSES, "address"),
    ("address_line_1", ADDRESSES, "address"),
    ("StreetAddress", ADDRESSES, "address"),
    ("property_owner", NAMES, "person or organisation"),
    ("contact_person", NAMES, "person or organisation"),
    ("owner", NAMES, "person or organisation"),
    ("contractor_company", FIRMS, "person or organisation"),
    ("applicant", NAMES, "person or organisation"),
])
def test_personal_columns_are_caught(name, values, kind):
    hint = _hint(name, values)
    assert hint is not None, name
    assert hint.kind == kind
    # the evidence never quotes a value of the column
    assert not any(v in hint.describe() for v in values)


# ---------------------------------------------------------------------------------------------
# what is not
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, values", [
    ("filename", [f"report_{i}.csv" for i in range(200)]),
    ("file_name", [f"report_{i}.csv" for i in range(200)]),
    ("product_name", [f"Widget {i}" for i in range(200)]),
    ("city_name", [f"Town {i}" for i in range(200)]),
    ("address_zip", [f"{10000 + 13 * i:05d}" for i in range(200)]),
    ("address_state", [f"S{i}" for i in range(MANY)]),
    ("address_city", [f"Town {i}" for i in range(200)]),
    ("zip", [f"{10000 + 13 * i:05d}-{i:04d}" for i in range(200)]),       # ZIP+4: 9 digits
    ("owner_type", ["individual", "company", "trust"] * 50),
    ("owner", ["city", "state", "private"] * 50),                         # a classification
    ("contact", ["cellular", "telephone", "unknown"] * 50),
    ("contact_method", [f"method {i}" for i in range(MANY)]),
    ("name", ["alpha", "beta", "gamma"] * 50),                            # few levels
    ("phone_type", ["mobile", "landline", "fax"] * 50),
    ("phone_model", [f"Model {chr(65 + i % 26)}{chr(65 + i % 7)}" for i in range(200)]),
    ("email_opt_in", ["yes", "no"] * 100),
    ("email_domain", [f"mail{i}.example.org" for i in range(MANY)]),
    ("license_type", [f"Class {chr(65 + i % 26)}" for i in range(200)]),
    ("license_status", [f"status {i}" for i in range(MANY)]),
    ("applicant_id", [f"A{i:06d}" for i in range(200)]),
    ("street_number", [str(100 + i) for i in range(200)]),
    ("birth_country", [f"Country {i}" for i in range(MANY)]),
    ("trade_code", [f"EL-{100 + i}" for i in range(200)]),
    ("part_number", [f"{1000 + i}-{i % 97:02d}" for i in range(200)]),
    ("isbn", [f"978-3-16-{148410 + i}-{i % 10}" for i in range(200)]),
    ("event_date", [f"{1 + i % 28:02d}-{1 + i % 12:02d}-20{10 + i % 12}" for i in range(200)]),
    ("account_digits", [f"{5550000000 + i}" for i in range(200)]),         # bare digits
    ("comment", [f"called the customer about order {i}" for i in range(200)]),
    # the role or address word is not the head of the name
    ("patient_diagnosis", [f"diagnosis {i}" for i in range(MANY)]),
    ("customer_feedback", [f"feedback {i}" for i in range(MANY)]),
    ("employee_department", [f"department {i}" for i in range(MANY)]),
    ("owner_occupancy", [f"occupancy {i}" for i in range(MANY)]),
    ("address_notes", [f"note {i}" for i in range(MANY)]),
    ("street_lighting", [f"lamp {i}" for i in range(MANY)]),
])
def test_non_personal_columns_are_not_caught(name, values):
    assert _hint(name, values) is None, name


def test_weak_name_evidence_needs_more_than_a_handful_of_levels():
    few = FIRMS[:WEAK_MIN_LEVELS]
    assert _hint("company_name", few) is None
    assert _hint("company_name", FIRMS[:WEAK_MIN_LEVELS + 1]) is not None
    assert _hint("mailing_address", ADDRESSES[:WEAK_MIN_LEVELS]) is None
    # a person qualifier does not need the level count
    assert _hint("owner_name", NAMES[:3]) is not None


def test_numeric_columns_need_a_contact_token_and_long_values():
    phones = [str(5550000000 + 7 * i) for i in range(200)]
    assert _hint("phone", phones, numeric=True).kind == "phone number"
    assert _hint("ssn", [str(100000000 + i) for i in range(200)], numeric=True) is not None
    assert _hint("phone_count", ["1", "2", "3"] * 50, numeric=True) is None
    assert _hint("phone", ["1", "2", "3"] * 50, numeric=True) is None      # short values
    assert _hint("phone_code", phones, numeric=True) is None               # an attribute
    assert _hint("owner", phones, numeric=True) is None                    # not a contact token
    assert _hint("amount", phones, numeric=True) is None


def test_blank_and_null_values_are_ignored():
    values = [*PHONES, "", "  ", None]
    assert _hint("col", values).kind == "phone number"
    assert detect_personal("phone", pl.Series("phone", [None, ""], dtype=pl.String), 0) is None
