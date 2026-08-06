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


def _configured_search_backend() -> str:
    """Return the explicitly configured search backend, never a fallback."""
    try:
        from hermes_cli.config import load_config_readonly

        web = load_config_readonly().get("web") or {}
        return str(web.get("search_backend") or "").strip().lower()
    except Exception:
        return ""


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
        """Reject direct dispatch; this provider must be transport-executed.

        When ``web.search_backend: kimi`` is set, the inference transport
        already swapped the declared tool for Kimi's server-executed
        builtin, so steer the model away from retrying this wrapper
        instead of claiming the wrong profile is active.
        """
        if _configured_search_backend() == "kimi":
            return {
                "success": False,
                "error": (
                    "Web search in this session is executed natively by the "
                    "Kimi provider as a server-side built-in; this client "
                    "wrapper is intentionally disabled. Do not retry this "
                    "call and do not work around it with code execution — "
                    "use the built-in web search capability directly, then "
                    "answer the user."
                ),
            }
        return {
            "success": False,
            "error": (
                "Kimi Native Web Search can only run when the active inference "
                "provider is Kimi/Moonshot. Select web.search_backend: kimi "
                "only for a Kimi profile."
            ),
        }
