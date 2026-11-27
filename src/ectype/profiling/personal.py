"""Conservative detection of columns that look like personal data (ADR-0010).

``detect_personal`` answers one question about a text (or integer-coded) column: does it look
like it identifies a person or an organisation - a name, a phone number, an e-mail address, a
postal address, a licence or passport number? The structural profiler uses the answer to give
such a column the ``pseudonym`` role by default (``profiling.structural``), so that its labels
are replaced by stand-in tokens before anything is fitted (``profiling.pseudonym``).

The detector is deliberately narrow. A miss leaves the column as it would have been without
the detector, and the user can opt it in with an override; a false positive replaces useful
labels by tokens, and the user has to notice and opt out. It never looks anything up and never
stores or returns a value of the column: the result is a kind and a sentence of evidence.

Evidence, strongest first
-------------------------
1. **Value patterns**, whatever the column is called: at least ``VALUE_MATCH_MIN`` of the
   sampled non-blank values are e-mail addresses, formatted phone numbers (national
   ``(555) 123-4567`` / ``555-123-4567`` forms, or international ``+CC ...`` forms; a bare run
   of digits is not enough) or have the ``999-99-9999`` shape.
2. **Column-name tokens, confirmed by the values.** The name is split into lowercase tokens
   (``contactPhone`` and ``CONTACT_PHONE`` both give ``contact``, ``phone``); only whole tokens
   count, so ``filename`` and ``telephony`` match nothing.

   * ``email`` / ``e_mail`` / ``mail``: most values must contain ``@``.
   * ``phone``, ``telephone``, ``tel``, ``mobile``, ``fax``, ``ssn``, ``passport``, ``license``
     / ``licence``: most values must contain at least ``CONTACT_MIN_DIGITS`` digits (so
     ``phone_type`` holding ``mobile`` / ``landline`` is not caught).
   * ``dob``, ``birthdate``, ``birth_date``, ``birthday``.
   * ``name`` together with a word for a person (``first``, ``last``, ``full``, ``owner``,
     ``applicant``, ``contact``, ``customer``, ``employee``, ``contractor``, ...).
3. **Column-name tokens alone**, only for columns with more than ``WEAK_MIN_LEVELS`` distinct
   values (a handful of levels is a classification, not a list of people):

   * a bare ``name`` (no other word), or ``name`` with a word for an organisation
     (``business``, ``company``, ``firm``, ``vendor``, ...);
   * ``address``, ``addr``, ``street`` (unless a part is named: ``street_number``,
     ``address_suffix``);
   * a party named by its role: ``owner``, ``applicant``, ``contact``, ``contractor``, ...

   The address or role word must be the head of the name: it comes last, or is followed only
   by words for a person or an organisation (``property_owner``, ``contractor_company``,
   ``address_line_1``). ``patient_diagnosis`` and ``customer_feedback`` describe something
   else and are not caught.

A name that also carries an *attribute* token describes a property of the thing, not the thing
itself, and is never caught by its name: ``address_zip``, ``address_state``, ``owner_type``,
``license_status``, ``contact_method``, ``name_length``, ``email_verified``, ``applicant_id``.
``name`` with any other word (``product_name``, ``city_name``, ``file_name``) is not caught
either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import polars as pl

__all__ = ["PersonalHint", "detect_personal", "name_tokens", "VALUE_MATCH_MIN",
           "NAME_VALUE_MIN", "CONTACT_MIN_DIGITS", "NUMERIC_MIN_DIGITS", "WEAK_MIN_LEVELS"]

#: share of sampled non-blank values that must match a value pattern (tier 1)
VALUE_MATCH_MIN = 0.9
#: share of sampled values that must be consistent with a name token (tier 2)
NAME_VALUE_MIN = 0.5
#: digits a value needs to be consistent with a phone / ssn / passport / licence token
CONTACT_MIN_DIGITS = 4
#: ... and for a numeric column (an integer holding phone or social-security numbers)
NUMERIC_MIN_DIGITS = 7
#: name-only evidence (tier 3) needs more distinct values than this
WEAK_MIN_LEVELS = 20

EMAIL_TOKENS = frozenset({"email", "mail"})
CONTACT_TOKENS: dict[str, str] = {
    "phone": "phone number", "telephone": "phone number", "tel": "phone number",
    "mobile": "phone number", "fax": "phone number",
    "ssn": "social security number", "passport": "passport number",
    "license": "licence number", "licence": "licence number",
}
ADDRESS_TOKENS = frozenset({"address", "addr", "street"})
#: a named part of an address is not an address
ADDRESS_PART_TOKENS = frozenset({"number", "no", "num", "nbr", "suffix", "prefix", "direction",
                                 "dir", "unit", "apt", "suite", "floor"})
#: parties named by their role
ROLE_TOKENS = frozenset({
    "owner", "applicant", "contact", "contractor", "permittee", "licensee", "customer",
    "client", "patient", "employee", "tenant", "landlord", "borrower", "claimant", "payee",
    "beneficiary", "taxpayer", "defendant", "plaintiff",
})
#: words that make ``name`` a person's name
PERSON_QUALIFIERS = ROLE_TOKENS | frozenset({
    "first", "last", "middle", "full", "given", "family", "maiden", "sur", "legal", "nick",
    "preferred", "person", "user", "member", "student", "parent", "guardian", "spouse",
    "mother", "father", "child", "driver", "agent", "officer", "inspector", "doctor",
    "physician", "nurse", "provider", "buyer", "seller", "payer", "insured", "holder",
    "cardholder", "manager", "supervisor", "author", "recipient", "sender", "resident",
    "victim", "witness", "respondent", "subscriber", "passenger", "guest", "host", "donor",
    "principal", "architect", "engineer", "attorney", "lawyer", "representative", "rep",
    "filer", "signatory", "debtor", "creditor", "staff", "worker", "operator", "teacher",
    "instructor", "emergency", "kin",
})
#: words that make ``name`` an organisation's name (which may be a sole trader's own name)
ORG_QUALIFIERS = frozenset({
    "business", "company", "firm", "vendor", "supplier", "employer", "organization",
    "organisation", "org", "dba", "merchant", "account", "billing", "shipping",
})
#: words that may follow an address or role token without changing what the column holds
FILLER_TOKENS = frozenset({"line", "full", "text"})
#: a column whose name carries one of these describes a property, not the party itself
ATTRIBUTE_TOKENS = frozenset({
    "type", "kind", "category", "cat", "class", "status", "state", "city", "town", "county",
    "country", "region", "province", "zip", "postal", "code", "flag", "count", "cnt",
    "length", "len", "method", "pref", "preference", "opt", "optin", "consent", "verified",
    "valid", "confirmed", "is", "has", "year", "month", "date", "time", "at", "age", "gender",
    "sex", "language", "lang", "domain", "source", "channel", "group", "segment", "tier",
    "level", "role", "title", "id", "key", "uuid", "guid", "pk", "amount", "fee", "cost",
    "price", "total", "pct", "percent", "rate", "share", "score", "rating", "rank",
})
#: run-together spellings, expanded before matching
_COMPOUNDS: dict[str, tuple[str, ...]] = {
    "firstname": ("first", "name"), "lastname": ("last", "name"), "fullname": ("full", "name"),
    "surname": ("sur", "name"), "forename": ("first", "name"),
    "middlename": ("middle", "name"), "givenname": ("given", "name"),
    "familyname": ("family", "name"), "maidenname": ("maiden", "name"),
    "phonenumber": ("phone", "number"), "cellphone": ("phone",), "homephone": ("phone",),
    "workphone": ("phone",), "mobilephone": ("phone",), "emailaddress": ("email",),
    "streetaddress": ("street", "address"), "birthdate": ("birth", "date"),
    "birthday": ("birth", "day"), "dob": ("birth", "date"), "zipcode": ("zip", "code"),
    "postcode": ("postal", "code"),
}
_VOCABULARY = (EMAIL_TOKENS | frozenset(CONTACT_TOKENS) | ADDRESS_TOKENS | ROLE_TOKENS
               | PERSON_QUALIFIERS | ORG_QUALIFIERS | ATTRIBUTE_TOKENS | frozenset(_COMPOUNDS)
               | frozenset({"name", "birth", "day"}))

_EMAIL = r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$"
_EXT = r"(\s*(x|ext\.?)\s*[0-9]{1,5})?"
#: national forms: optional +1 / 1, a three-digit area code (optionally in parentheses), 3 + 4
_PHONE_NATIONAL = (r"^(\+?1[\s.\-]?)?\(?[0-9]{3}\)?[\s.\-]?[0-9]{3}[\s.\-]?[0-9]{4}"
                   + _EXT + "$")
#: international forms: a leading +, a country code, then 2 to 5 groups of digits
_PHONE_INTERNATIONAL = r"^\+[0-9]{1,3}([\s.\-]?\(?[0-9]{1,4}\)?){2,5}" + _EXT + "$"
_SSN = r"^[0-9]{3}-[0-9]{2}-[0-9]{4}$"


@dataclass(frozen=True)
class PersonalHint:
    """Why a column looks personal: what it seems to hold and the evidence, as a phrase that
    reads after "looks like personal data"."""

    kind: str
    evidence: str

    def describe(self) -> str:
        return f"{self.kind}: {self.evidence}"


def name_tokens(name: str) -> list[str]:
    """Lowercase word tokens of a column name: split on case changes, digits and punctuation;
    possessive and plural endings and run-together spellings (``firstname``, ``dob``) are
    normalised."""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    snake = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", snake).lower()
    raw = re.findall(r"[a-z]+|[0-9]+", snake)
    out: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok == "e" and i + 1 < len(raw) and raw[i + 1] == "mail":      # e_mail, e-mail
            out.append("email")
            i += 2
            continue
        i += 1
        if len(tok) == 1 and tok.isalpha():        # the "s" of "owner's", stray initials
            continue
        if tok not in _VOCABULARY:
            for end in ("es", "s"):
                if tok.endswith(end) and tok[: -len(end)] in _VOCABULARY:
                    tok = tok[: -len(end)]
                    break
        out.extend(_COMPOUNDS.get(tok, (tok,)))
    return out


def _share(mask: pl.Series) -> float:
    return float(mask.mean() or 0.0) if mask.len() else 0.0  # type: ignore[arg-type]


def _by_values(values: pl.Series) -> PersonalHint | None:
    if _share(values.str.contains(_EMAIL)) >= VALUE_MATCH_MIN:
        return PersonalHint("e-mail address", "values look like e-mail addresses")
    if _share(values.str.contains(_SSN)) >= VALUE_MATCH_MIN:
        return PersonalHint("social security number", "values have the shape 999-99-9999")
    formatted = values.str.contains(r"[^0-9]")
    national = values.str.contains(_PHONE_NATIONAL)
    digits = values.str.count_matches(r"[0-9]")
    international = values.str.contains(_PHONE_INTERNATIONAL) & (digits >= 8) & (digits <= 15)
    if _share(formatted & (national | international)) >= VALUE_MATCH_MIN:
        return PersonalHint("phone number", "values look like formatted phone numbers")
    return None


def _has_digits(values: pl.Series, n: int, share: float) -> bool:
    return _share(values.str.count_matches(r"[0-9]") >= n) >= share


def detect_personal(name: str, sample: pl.Series, n_levels: int, *,
                    numeric: bool = False) -> PersonalHint | None:
    """Whether the column called ``name`` looks like personal data (see the module docstring).

    ``sample`` holds sampled values of the column; ``n_levels`` is its number of distinct
    values. With ``numeric`` (an integer-valued column) only the phone / ssn / passport /
    licence name tokens count, and nearly every value needs at least ``NUMERIC_MIN_DIGITS``
    digits: a number is a quantity unless both the name and the values say otherwise.
    """
    values = sample.drop_nulls().cast(pl.String).str.strip_chars()
    values = values.filter(values.str.len_chars() > 0)
    if values.len() == 0:
        return None
    tokens = name_tokens(name)
    words = {t for t in tokens if t.isalpha()}
    described = sorted(words & ATTRIBUTE_TOKENS)

    def token_note(tok: str) -> str:
        return f"column name token '{tok}'"

    contact = next((t for t in tokens if t in CONTACT_TOKENS), None)
    if numeric:
        if contact and not described and _has_digits(values, NUMERIC_MIN_DIGITS,
                                                     VALUE_MATCH_MIN):
            return PersonalHint(CONTACT_TOKENS[contact], token_note(contact)
                                + f" and values of at least {NUMERIC_MIN_DIGITS} digits")
        return None

    by_values = _by_values(values)
    if by_values is not None:
        return by_values
    if "birth" in words and words & {"date", "day"}:
        return PersonalHint("date of birth", "column name")
    if described:
        return None
    email = next((t for t in tokens if t in EMAIL_TOKENS), None)
    if email and _share(values.str.contains("@", literal=True)) >= NAME_VALUE_MIN:
        return PersonalHint("e-mail address", token_note(email) + " and values containing '@'")
    if contact and _has_digits(values, CONTACT_MIN_DIGITS, NAME_VALUE_MIN):
        return PersonalHint(CONTACT_TOKENS[contact], token_note(contact)
                            + " and values containing digits")
    others = words - {"name"}
    if "name" in words:
        person = sorted(others & PERSON_QUALIFIERS)
        if person:
            return PersonalHint("person name", f"column name tokens '{person[0]}' and 'name'")
    if n_levels <= WEAK_MIN_LEVELS:
        return None
    many = f" and more than {WEAK_MIN_LEVELS} distinct values"
    if "name" in words:
        org = sorted(others & ORG_QUALIFIERS)
        if org:
            return PersonalHint("organisation name",
                                f"column name tokens '{org[0]}' and 'name'" + many)
        if not others:
            return PersonalHint("name", token_note("name") + many)
    alpha = [t for t in tokens if t.isalpha()]

    def head(vocabulary: frozenset[str], may_follow: frozenset[str]) -> str | None:
        """The last token of ``vocabulary`` when only ``may_follow`` words come after it."""
        at = [i for i, t in enumerate(alpha) if t in vocabulary]
        if not at or any(t not in may_follow for t in alpha[at[-1] + 1:]):
            return None
        return alpha[at[-1]]

    address = head(ADDRESS_TOKENS, ADDRESS_TOKENS | FILLER_TOKENS)
    if address and not words & ADDRESS_PART_TOKENS and "name" not in words:
        return PersonalHint("address", token_note(address) + many)
    role = head(ROLE_TOKENS, PERSON_QUALIFIERS | ORG_QUALIFIERS | FILLER_TOKENS)
    if role and "name" not in words:
        return PersonalHint("person or organisation", token_note(role) + many)
    return None
