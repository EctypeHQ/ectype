"""Head-to-head benchmark harness (see ``benchmarks/compete/run.py``).

Nothing in this package is part of ectype. Modules import their heavy dependencies lazily:
``common``, ``specs`` and ``methods`` must stay importable from the separate synthcity venv,
which has neither polars nor ectype.
"""
