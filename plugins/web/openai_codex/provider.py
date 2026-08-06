"""Capability marker for OpenAI/Codex Responses ``web_search``.

The provider is intentionally not an HTTP search client.  The Codex Responses
transport replaces Hermes' client ``web_search`` function with OpenAI's
server-executed ``{"type": "web_search"}`` declaration.
"""

from __future__ import annotations

import json

from typing import Any, Dict

from agent.web_search_provider import WebSearchProvider


def _store_has_codex_credentials(store: Any) -> bool:
    """True when an auth-store dict holds an openai-codex access token."""
    if not isinstance(store, dict):
        return False
    providers = store.get("providers")
    state = providers.get("openai-codex") if isinstance(providers, dict) else None
    tokens = state.get("tokens") if isinstance(state, dict) else None
    if isinstance(tokens, dict) and str(tokens.get("access_token") or "").strip():
        return True
    pool = store.get("credential_pool")
    entries = pool.get("openai-codex") if isinstance(pool, dict) else None
    return any(
        isinstance(entry, dict) and str(entry.get("access_token") or "").strip()
        for entry in (entries if isinstance(entries, list) else [])
    )


def _has_codex_credentials() -> bool:
    """Cheap auth-store probe; never refreshes OAuth tokens or takes a lock.

    Profiles may authenticate openai-codex at the global root instead of
    locally (see ``hermes_cli.auth._load_global_auth_store``), so probe the
    profile-local store first, then the global-root fallback.
    """
    try:
        from hermes_constants import get_hermes_home

        auth_path = get_hermes_home() / "auth.json"
        if auth_path.exists():
            store = json.loads(auth_path.read_text(encoding="utf-8"))
            if _store_has_codex_credentials(store):
                return True
        from hermes_cli.auth import _load_global_auth_store

        return _store_has_codex_credentials(_load_global_auth_store())
    except Exception:
        return False


def _configured_search_backend() -> str:
    """Return the explicitly configured search backend, never a fallback."""
    try:
        from hermes_cli.config import load_config_readonly

        web = load_config_readonly().get("web") or {}
        return str(web.get("search_backend") or "").strip().lower()
    except Exception:
        return ""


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
        """Reject direct dispatch; this provider must be transport-executed.

        When ``web.search_backend: openai-codex`` is set, the Codex
        Responses transport already swapped the declared tool for the
        server-side builtin, so steer the model away from retrying this
        wrapper instead of claiming the wrong profile is active.
        """
        if _configured_search_backend() == "openai-codex":
            return {
                "success": False,
                "error": (
                    "Web search in this session is executed natively by the "
                    "OpenAI/Codex provider as a server-side built-in; this "
                    "client wrapper is intentionally disabled. Do not retry "
                    "this call and do not work around it with code execution "
                    "— use the built-in web search capability directly, then "
                    "answer the user."
                ),
            }
        return {
            "success": False,
            "error": (
                "OpenAI/Codex Native Web Search can only run when the active "
                "inference provider is openai-codex. Select "
                "web.search_backend: openai-codex only for a Codex profile."
            ),
        }
