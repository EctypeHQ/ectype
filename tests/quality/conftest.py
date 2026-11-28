"""Most tests here measure the analysis and its stored form under every policy. Under
``standard`` and ``strict`` the record is not written to a fingerprint (ADR-0027, section 4),
so they ask the profiler to keep it, as the internal design of the next step does. A module
that sets ``REAL_STORAGE = True`` sees the released behaviour."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True, scope="module")
def _store_the_record_under_any_policy(request):
    # (module scope, so that module-scoped fixtures that fit see it too)
    if getattr(request.module, "REAL_STORAGE", False):
        yield
        return
    import ectype.profiler as profiler

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(profiler, "_quality_stored", lambda policy: True)
        yield
