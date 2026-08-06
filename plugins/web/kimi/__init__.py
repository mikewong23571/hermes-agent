"""Kimi native Web Search plugin — bundled and auto-loaded."""

from __future__ import annotations

from plugins.web.kimi.provider import KimiNativeWebSearchProvider


def register(ctx) -> None:
    """Register the Kimi native web-search capability marker."""
    ctx.register_web_search_provider(KimiNativeWebSearchProvider())
