"""Deprecation warnings, so that anything removed or renamed warns before it goes.

The release process promises that a public name, parameter or command-line option that is
removed or renamed keeps working, with a warning, for at least one minor release first. This
module is the one way to issue that warning (internal; nothing uses it yet):

* :func:`deprecated` -- a decorator for a function, method or class that will be removed;
* :func:`renamed_parameter` -- for a keyword parameter that has a new name: it moves the old
  keyword's value to the new one and warns;
* :func:`warn_renamed_option` -- for a command-line option that has a new spelling;
* :func:`warn_deprecated` -- the warning itself, for any other case.

Every call states ``since`` (the release whose users first see the warning) and
``removed_in`` (the planned release that removes the old form), and the helper refuses a
``removed_in`` that is not at least one minor release after ``since``. The warning is an
:class:`EctypeDeprecationWarning`, a :class:`FutureWarning`, so Python shows it to users by
default (a plain :class:`DeprecationWarning` is hidden outside ``__main__``).
"""

from __future__ import annotations

import functools
import re
import warnings
from collections.abc import Callable, MutableMapping
from typing import Any, TypeVar

__all__ = [
    "EctypeDeprecationWarning",
    "deprecated",
    "renamed_parameter",
    "warn_deprecated",
    "warn_renamed_option",
]

F = TypeVar("F", bound=Callable[..., Any])

_VERSION = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?$")


class EctypeDeprecationWarning(FutureWarning):
    """Something used here is deprecated: it still works, and will be removed or renamed in
    the release the message names."""


def _parse(version: str, what: str) -> tuple[int, int]:
    m = _VERSION.match(version)
    if m is None:
        raise ValueError(f"{what} must be a release number such as '0.2' or '0.2.0', "
                         f"got {version!r}")
    return int(m.group(1)), int(m.group(2))


def _check_versions(since: str, removed_in: str) -> None:
    """``removed_in`` must be at least one minor release after ``since`` (the promise)."""
    a, b = _parse(since, "since"), _parse(removed_in, "removed_in")
    if b <= a:
        raise ValueError(f"removed_in ({removed_in}) must be at least one minor release after "
                         f"since ({since}): a deprecation warns for a whole minor release first")


def _message(what: str, since: str, removed_in: str, instead: str | None) -> str:
    text = f"{what} is deprecated since ectype {since} and will be removed in {removed_in}"
    return text + (f"; use {instead} instead" if instead else "")


def warn_deprecated(what: str, *, since: str, removed_in: str, instead: str | None = None,
                    stacklevel: int = 2) -> None:
    """Issue the deprecation warning for ``what`` (a name, a parameter, an option).

    ``stacklevel`` counts as for :func:`warnings.warn` from the caller of this function: the
    default 2 points the warning at the code that called the deprecated thing."""
    _check_versions(since, removed_in)
    warnings.warn(_message(what, since, removed_in, instead), EctypeDeprecationWarning,
                  stacklevel=stacklevel + 1)


def deprecated(*, since: str, removed_in: str, instead: str | None = None,
               name: str | None = None) -> Callable[[F], F]:
    """Mark a function, method or class as deprecated.

    Each call (for a class, each instantiation) warns. The docstring gets a note. ``name``
    overrides the name shown in the warning (default: the qualified name)::

        @deprecated(since="0.2", removed_in="0.3", instead="ectype.report")
        def old_report(fp): ...
    """
    _check_versions(since, removed_in)

    def wrap(obj: F) -> F:
        label = name or f"{obj.__module__}.{obj.__qualname__}"
        note = (f"\n\n.. deprecated:: {since}\n   Will be removed in {removed_in}."
                + (f" Use {instead} instead." if instead else ""))
        if isinstance(obj, type):
            cls: Any = obj
            original_init = cls.__init__

            @functools.wraps(original_init)
            def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
                warn_deprecated(label, since=since, removed_in=removed_in, instead=instead)
                original_init(self, *args, **kwargs)

            cls.__init__ = __init__
            cls.__doc__ = (cls.__doc__ or "") + note
            return obj

        @functools.wraps(obj)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            warn_deprecated(label, since=since, removed_in=removed_in, instead=instead)
            return obj(*args, **kwargs)

        wrapper.__doc__ = (obj.__doc__ or "") + note
        return wrapper  # type: ignore[return-value]

    return wrap


def renamed_parameter(kwargs: MutableMapping[str, Any], old: str, new: str, *, since: str,
                      removed_in: str, where: str, stacklevel: int = 2) -> MutableMapping[str, Any]:
    """Accept a keyword under its old name: move ``kwargs[old]`` to ``kwargs[new]`` and warn.

    Call it at the top of a function that takes ``**kwargs`` (or from a wrapper of it).
    ``where`` names the function in the message (``"ectype.fit"``). Giving both names is a
    :class:`TypeError`, as for any keyword given twice. Returns ``kwargs`` (changed in place).
    """
    _check_versions(since, removed_in)
    if old not in kwargs:
        return kwargs
    if new in kwargs:
        raise TypeError(f"{where}() got both {old}= (deprecated) and {new}=; pass {new}= only")
    kwargs[new] = kwargs.pop(old)
    warn_deprecated(f"the {old}= parameter of {where}()", since=since, removed_in=removed_in,
                    instead=f"{new}=", stacklevel=stacklevel + 1)
    return kwargs


def warn_renamed_option(old: str, new: str, *, since: str, removed_in: str,
                        command: str | None = None) -> None:
    """Warn that the command-line option ``old`` (``--rows-per-chunk``) is now ``new``.

    The command keeps accepting ``old`` (as an alias in its parser) and calls this when the
    old spelling was used."""
    where = f"ectype {command} " if command else "ectype "
    warn_deprecated(f"the option {old} of {where.rstrip()}", since=since,
                    removed_in=removed_in, instead=new, stacklevel=2)
