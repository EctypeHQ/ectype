"""LLM providers for spec authoring (M35, design doc 8.2).

A :class:`Provider` turns a :class:`PromptRequest` into a text completion that should contain
one JSON object. Providers never see source rows: the request carries only the manifest
summary built by :func:`ectype.llm.authoring.manifest_summary` (column names,
types, roles, stored category labels and constraint expressions).

* :class:`AnthropicProvider` calls Claude through the optional ``anthropic`` SDK
  (``pip install 'ectype-data[llm]'``), imported lazily. The API key is read from the
  ``ANTHROPIC_API_KEY`` environment variable only and is never logged or echoed.
* :class:`RuleBasedProvider` is a deterministic, offline fallback that understands a few
  simple phrasings. It is used in tests and whenever no LLM is configured.

:func:`extract_json` pulls the first JSON object out of a completion (code fences, prose
before/after) so providers can be lenient about formatting.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ectype.errors import EctypeError

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
ANTHROPIC_INSTALL_HINT = ("the Anthropic provider needs the anthropic SDK: "
                          "pip install 'ectype-data[llm]'")


class ProviderError(EctypeError):
    """A provider could not produce a usable completion."""


@dataclass(frozen=True)
class PromptRequest:
    """Everything a provider may see. ``context`` is the manifest summary (no rows)."""

    text: str                                  # the user's natural-language request
    target: str                                # "mutate", "spec" or "auto"
    context: dict[str, Any]                    # manifest summary; never rows or targets
    system: str                                # instructions incl. the output JSON schema
    schema: dict[str, Any] = field(default_factory=dict)

    def user_message(self) -> str:
        return json.dumps({"request": self.text, "target": self.target,
                           "fingerprint": self.context}, indent=2, sort_keys=True,
                          default=str)


@runtime_checkable
class Provider(Protocol):
    name: str

    def complete(self, request: PromptRequest) -> str:
        """Return the model's reply; it should contain one JSON object."""
        ...


# ---------------------------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def _balanced_objects(text: str) -> list[str]:
    out: list[str] = []
    depth, start, in_str, esc = 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                out.append(text[start:i + 1])
    return out


def extract_json(text: str) -> dict[str, Any]:
    """The first JSON object in ``text`` (tolerates code fences and surrounding prose)."""
    if not isinstance(text, str) or not text.strip():
        raise ProviderError("the provider returned an empty reply")
    candidates = [text.strip(), *(m.strip() for m in _FENCE.findall(text)),
                  *_balanced_objects(text)]
    for c in candidates:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            return obj
    raise ProviderError("the provider's reply contains no JSON object")


# ---------------------------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------------------------


class AnthropicProvider:
    """Claude via the ``anthropic`` SDK. The key comes from ``ANTHROPIC_API_KEY`` only."""

    name = "anthropic"

    def __init__(self, model: str | None = None, *, max_tokens: int = 4096,
                 timeout: float = 120.0, client: Any = None) -> None:
        self.model = model or os.environ.get("ECTYPE_LLM_MODEL") or DEFAULT_ANTHROPIC_MODEL
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self._client = client

    def __repr__(self) -> str:                 # never include credentials
        return f"AnthropicProvider(model={self.model!r})"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(ANTHROPIC_INSTALL_HINT) from exc
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError("ANTHROPIC_API_KEY is not set; the Anthropic provider reads "
                                "the key from that environment variable only")
        self._client = anthropic.Anthropic(api_key=key, timeout=self.timeout)
        return self._client

    def complete(self, request: PromptRequest) -> str:
        client = self._get_client()
        try:
            resp = client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=request.system,
                messages=[{"role": "user", "content": request.user_message()}])
        except Exception as exc:  # noqa: BLE001 - report the type only, never request data
            raise ProviderError(f"Anthropic request failed ({type(exc).__name__})") from None
        if getattr(resp, "stop_reason", None) == "refusal":
            raise ProviderError("the model declined the request")
        parts = [getattr(b, "text", "") for b in getattr(resp, "content", [])
                 if getattr(b, "type", None) == "text"]
        return "".join(parts)


# ---------------------------------------------------------------------------------------------
# rule-based offline fallback
# ---------------------------------------------------------------------------------------------

_NUM = r"([-+]?\d+(?:\.\d+)?)"
_COL = r"[`'\"]?([A-Za-z_][\w.\-]*)[`'\"]?"


def _pct(num: str, has_pct: bool) -> float:
    v = float(num)
    return v / 100.0 if has_pct else v


class RuleBasedProvider:
    """Deterministic, offline parser for simple phrasings (no network, no model).

    Understood (case-insensitive; several clauses may be joined by "and", ";" or ","):

    * ``increase|raise|decrease|reduce|lower <col> by <n>%`` -> ``mean_multiplier``
    * ``increase|decrease <col> by <n>`` (no %) -> ``shift``
    * ``shift <col> by <n>`` -> ``shift``; ``scale|widen|narrow <col> by <f>`` -> ``scale``
      (``by 20%`` means factor 1.2 / 0.8)
    * ``set (the) missing rate of <col> to <n>%`` / ``<col> missing rate to <n>%``
    * ``(set) (the) correlation between <a> and <b> to <rho>``
    * ``set (the) share|probability|proportion of <label> in <col> to <n>%``

    Unrecognised text yields ``{"target": "mutate", "mutate": {}, "unparsed": [...]}``,
    which validation rejects with a reason.
    """

    name = "rule_based"

    def complete(self, request: PromptRequest) -> str:
        out: dict[str, dict[str, Any]] = {}
        unparsed: list[str] = []
        text = request.text.strip().rstrip(".")
        corr_re = re.compile(rf"^(?:set\s+)?(?:the\s+)?correlation\s+(?:between\s+)?{_COL}\s+"
                             rf"(?:and|,|with)\s+{_COL}\s+(?:to|=|at)\s+{_NUM}$", re.I)
        # split clauses on ";" / "," / " and " except inside "between a and b"
        protected = re.sub(r"(between\s+\S+)\s+and\s+", r"\1 &&& ", text, flags=re.I)
        clauses = [c.strip().replace("&&&", "and")
                   for c in re.split(r";|,(?!\d)|\band\b", protected, flags=re.I) if c.strip()]
        for clause in clauses:
            if not self._clause(clause, out, corr_re):
                unparsed.append(clause)
        payload: dict[str, Any] = {"target": "mutate", "mutate": {k: v for k, v in out.items()
                                                                if v}}
        if unparsed:
            payload["unparsed"] = unparsed
        payload["explanation"] = "rule-based parse of the request"
        return json.dumps(payload)

    @staticmethod
    def _clause(c: str, out: dict[str, dict[str, Any]], corr_re: re.Pattern[str]) -> bool:
        m = corr_re.match(c)
        if m:
            out.setdefault("correlation", {})
            out["correlation"] = {**out["correlation"], f"{m.group(1)},{m.group(2)}":
                                  float(m.group(3))}
            return True
        m = re.match(rf"^(?:set\s+)?(?:the\s+)?(?:missing(?:ness)?|null)\s+rate\s+(?:of|for)\s+"
                     rf"{_COL}\s+(?:to|=|at)\s+{_NUM}\s*(%?)$", c, re.I) or \
            re.match(rf"^(?:set\s+)?{_COL}\s+(?:missing(?:ness)?|null)\s+rate\s+(?:to|=|at)\s+"
                     rf"{_NUM}\s*(%?)$", c, re.I)
        if m:
            out.setdefault("missing_rate", {})[m.group(1)] = _pct(m.group(2), bool(m.group(3)))
            return True
        m = re.match(rf"^(?:set\s+)?(?:the\s+)?(?:share|probability|proportion|frequency)\s+of\s+"
                     rf"{_COL}\s+in\s+{_COL}\s+(?:to|=|at)\s+{_NUM}\s*(%?)$", c, re.I)
        if m:
            out.setdefault("category_probs", {}).setdefault(m.group(2), {})[m.group(1)] = \
                _pct(m.group(3), bool(m.group(4)))
            return True
        m = re.match(rf"^(increase|raise|grow|decrease|reduce|lower|cut)\s+(?:the\s+)?"
                     rf"(?:mean\s+(?:of\s+)?)?{_COL}\s+by\s+{_NUM}\s*(%?)$", c, re.I)
        if m:
            sign = 1.0 if m.group(1).lower() in ("increase", "raise", "grow") else -1.0
            col, v, pct = m.group(2), float(m.group(3)), bool(m.group(4))
            if pct:
                out.setdefault("mean_multiplier", {})[col] = round(1.0 + sign * v / 100.0, 12)
            else:
                out.setdefault("shift", {})[col] = sign * v
            return True
        m = re.match(rf"^shift\s+{_COL}\s+by\s+{_NUM}$", c, re.I)
        if m:
            out.setdefault("shift", {})[m.group(1)] = float(m.group(2))
            return True
        m = re.match(rf"^(scale|widen|narrow)\s+(?:the\s+)?(?:spread\s+of\s+)?{_COL}\s+by\s+"
                     rf"{_NUM}\s*(%?)$", c, re.I)
        if m:
            v, pct = float(m.group(3)), bool(m.group(4))
            if pct:
                v = 1.0 + (-1.0 if m.group(1).lower() == "narrow" else 1.0) * v / 100.0
            out.setdefault("scale", {})[m.group(2)] = v
            return True
        return False


def provider_from_env(env: Mapping[str, str] | None = None) -> Provider:
    """``ECTYPE_LLM_PROVIDER=anthropic`` selects :class:`AnthropicProvider` (model from
    ``ECTYPE_LLM_MODEL``); anything else gives :class:`RuleBasedProvider`."""
    env = os.environ if env is None else env
    if str(env.get("ECTYPE_LLM_PROVIDER", "")).strip().lower() == "anthropic":
        return AnthropicProvider(model=env.get("ECTYPE_LLM_MODEL") or None)
    return RuleBasedProvider()


__all__ = ["ANTHROPIC_INSTALL_HINT", "DEFAULT_ANTHROPIC_MODEL", "AnthropicProvider",
           "PromptRequest", "Provider", "ProviderError", "RuleBasedProvider", "extract_json",
           "provider_from_env"]
