"""OpenAI Codex native Web Search plugin — bundled and auto-loaded."""

from __future__ import annotations

from plugins.web.openai_codex.provider import OpenAICodexNativeWebSearchProvider


def register(ctx) -> None:
    """Register the OpenAI/Codex native web-search capability marker."""
    ctx.register_web_search_provider(OpenAICodexNativeWebSearchProvider())
