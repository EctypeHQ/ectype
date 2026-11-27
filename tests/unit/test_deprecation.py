"""The deprecation helper (ectype._deprecation): what the release process promises."""

from __future__ import annotations

import warnings

import pytest

from ectype._deprecation import (
    EctypeDeprecationWarning,
    deprecated,
    renamed_parameter,
    warn_deprecated,
    warn_renamed_option,
)


def test_warning_is_shown_by_default():
    # a FutureWarning, not a DeprecationWarning, which Python hides outside __main__
    assert issubclass(EctypeDeprecationWarning, FutureWarning)
    with warnings.catch_warnings(record=True) as seen:
        warnings.resetwarnings()
        warn_deprecated("thing", since="0.2", removed_in="0.3")
    assert len(seen) == 1 and seen[0].category is EctypeDeprecationWarning


def test_decorated_function_warns_and_still_works():
    @deprecated(since="0.2", removed_in="0.3", instead="new_function")
    def old_function(x, y=1):
        """Add."""
        return x + y

    with pytest.warns(EctypeDeprecationWarning) as rec:
        assert old_function(2, y=3) == 5
    msg = str(rec[0].message)
    assert "old_function is deprecated since ectype 0.2" in msg
    assert "will be removed in 0.3" in msg and "use new_function instead" in msg
    assert rec[0].filename == __file__          # points at the caller, not at the helper
    assert old_function.__name__ == "old_function"
    assert "deprecated:: 0.2" in (old_function.__doc__ or "")


def test_decorated_class_warns_on_instantiation():
    @deprecated(since="0.2.1", removed_in="0.4", name="ectype.OldThing")
    class OldThing:
        def __init__(self, v):
            self.v = v

    with pytest.warns(EctypeDeprecationWarning, match=r"ectype\.OldThing is deprecated"):
        assert OldThing(4).v == 4


def test_renamed_parameter_moves_the_value_and_warns():
    def fit(data, **kwargs):
        renamed_parameter(kwargs, "dataset_name", "name", since="0.2", removed_in="0.3",
                          where="ectype.fit")
        return kwargs

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fit(1, name="a") == {"name": "a"}          # the new name: no warning
    with pytest.warns(EctypeDeprecationWarning, match=r"dataset_name= parameter of "
                                                      r"ectype\.fit\(\).*use name= instead"
                      ) as rec:
        assert fit(1, dataset_name="a") == {"name": "a"}
    assert rec[0].filename == __file__
    with pytest.raises(TypeError, match="both dataset_name="):
        fit(1, dataset_name="a", name="b")


def test_renamed_option_names_the_command():
    with pytest.warns(EctypeDeprecationWarning,
                      match=r"option --rows-per-chunk of ectype generate.*use --chunk-size"):
        warn_renamed_option("--rows-per-chunk", "--chunk-size", since="0.2", removed_in="0.3",
                            command="generate")


@pytest.mark.parametrize("since,removed_in", [("0.2", "0.2"), ("0.2", "0.2.5"), ("0.3", "0.2"),
                                              ("0.2", "soon"), ("v0.2", "0.3")])
def test_removal_must_be_at_least_one_minor_release_later(since, removed_in):
    with pytest.raises(ValueError):
        warn_deprecated("x", since=since, removed_in=removed_in)
    with pytest.raises(ValueError):
        deprecated(since=since, removed_in=removed_in)

