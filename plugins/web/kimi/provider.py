"""Capability marker for Kimi's server-executed ``$web_search`` tool.

The provider is intentionally not an HTTP search client.  When the active
inference transport is Kimi/Moonshot, ``ChatCompletionsTransport`` replaces
Hermes' client ``web_search`` function with Kimi's ``builtin_function``
declaration.  Kimi executes the search after Hermes echoes the generated tool
arguments back to it.
"""

from __future__ import annotations

from typing import Any, Dict

from agent.web_search_provider import WebSearchProvider, get_provider_env


class KimiNativeWebSearchProvider(WebSearchProvider):
    @property
    def name(self) -> str:
        return "kimi"

    @property
    def display_name(self) -> str:
        return "Kimi Native Web Search"

    def is_available(self) -> bool:
        return bool(
            get_provider_env("KIMI_CODING_API_KEY")
            or get_provider_env("KIMI_API_KEY")
            or get_provider_env("MOONSHOT_API_KEY")
        )

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return False

    def search(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """Reject direct dispatch; this provider must be transport-executed."""
        return {
            "success": False,
            "error": (
                "Kimi Native Web Search can only run when the active inference "
                "provider is Kimi/Moonshot. Select web.search_backend: kimi "
                "only for a Kimi profile."
            ),
        }
