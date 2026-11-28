"""The label scheme's closed answer lists (see README.md in this folder)."""

from __future__ import annotations

#: what a column is
KINDS = (
    "person_name", "organisation_name", "other_name", "email", "phone", "street_address",
    "city", "postal_code", "region", "coordinate", "datetime", "money", "measure", "category",
    "code_description", "free_text", "record_id", "reference", "bookkeeping", "other",
)
#: whether it holds personal information
PERSONAL = ("yes", "no", "depends")
#: whether it is a key
KEYS = ("row_id", "reference", "neither")
CONFIDENCE = ("sure", "likely", "unsure")

#: kinds of a key column: a key is a record identifier or a reference, nothing else
KEY_KINDS = {"row_id": {"record_id", "other"}, "reference": {"reference"}}


def check_consistent(kind: str, key: str) -> str | None:
    """A reason the pair is inconsistent, or None."""
    if key in KEY_KINDS and kind not in KEY_KINDS[key]:
        return f"key {key!r} needs kind in {sorted(KEY_KINDS[key])}, got {kind!r}"
    if key == "neither" and kind in ("record_id", "reference"):
        return f"kind {kind!r} needs a key answer"
    return None
