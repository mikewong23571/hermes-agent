"""Capability marker for OpenAI/Codex Responses ``web_search``.

The provider is intentionally not an HTTP search client.  The Codex Responses
transport replaces Hermes' client ``web_search`` function with OpenAI's
server-executed ``{"type": "web_search"}`` declaration.
"""

from __future__ import annotations

import json

from typing import Any, Dict

from agent.web_search_provider import WebSearchProvider


def _has_codex_credentials() -> bool:
    """Cheap auth-store probe; never refreshes OAuth tokens or takes a lock."""
    try:
        from hermes_constants import get_hermes_home

        auth_path = get_hermes_home() / "auth.json"
        if not auth_path.exists():
            return False
        store = json.loads(auth_path.read_text(encoding="utf-8"))
        providers = store.get("providers") if isinstance(store, dict) else None
        state = providers.get("openai-codex") if isinstance(providers, dict) else None
        tokens = state.get("tokens") if isinstance(state, dict) else None
        if isinstance(tokens, dict) and str(tokens.get("access_token") or "").strip():
            return True
        pool = store.get("credential_pool") if isinstance(store, dict) else None
        entries = pool.get("openai-codex") if isinstance(pool, dict) else None
        return any(
            isinstance(entry, dict) and str(entry.get("access_token") or "").strip()
            for entry in (entries if isinstance(entries, list) else [])
        )
    except Exception:
        return False


class OpenAICodexNativeWebSearchProvider(WebSearchProvider):
    @property
    def name(self) -> str:
        return "openai-codex"

    @property
    def display_name(self) -> str:
        return "OpenAI/Codex Native Web Search"

    def is_available(self) -> bool:
        return _has_codex_credentials()

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return False

    def search(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """Reject direct dispatch; this provider must be transport-executed."""
        return {
            "success": False,
            "error": (
                "OpenAI/Codex Native Web Search can only run when the active "
                "inference provider is openai-codex. Select "
                "web.search_backend: openai-codex only for a Codex profile."
            ),
        }
