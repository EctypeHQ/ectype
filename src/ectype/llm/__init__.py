"""LLM-assisted specification authoring (M35, design doc 8.2).

An LLM authors *specifications* (``mutate`` keyword arguments or ``build_from_spec`` dicts),
never rows. It sees only the fingerprint's schema summary, its output passes the same
validation as hand-written requests, and nothing runs until ``draft.apply(...)``.
"""

from ectype.llm.authoring import (
    ScenarioDraft,
    draft_scenario,
    manifest_summary,
    validate_mutate,
    validate_spec,
)
from ectype.llm.providers import (
    AnthropicProvider,
    PromptRequest,
    Provider,
    ProviderError,
    RuleBasedProvider,
    extract_json,
    provider_from_env,
)

__all__ = ["AnthropicProvider", "PromptRequest", "Provider", "ProviderError",
           "RuleBasedProvider", "ScenarioDraft", "draft_scenario", "extract_json",
           "manifest_summary", "provider_from_env", "validate_mutate", "validate_spec"]
