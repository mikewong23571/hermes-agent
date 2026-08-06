"""Regression coverage for explicitly selected provider-native web search."""

from __future__ import annotations

import json

from agent.transports import get_transport
from model_tools import handle_function_call


def _client_web_search_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }


def _read_file_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }


def test_kimi_native_search_replaces_only_granted_client_tool(monkeypatch):
    import agent.transports.chat_completions as module

    transport = get_transport("chat_completions")
    monkeypatch.setattr(module, "_kimi_prefers_native_web_search", lambda **_: True)
    kwargs = transport.build_kwargs(
        model="kimi-k3",
        messages=[{"role": "user", "content": "Search current news."}],
        tools=[_read_file_tool(), _client_web_search_tool()],
        base_url="https://api.kimi.com/coding",
        is_kimi=True,
    )

    tools = kwargs["tools"]
    assert any(
        tool.get("type") == "builtin_function"
        and tool.get("function", {}).get("name") == "$web_search"
        for tool in tools
    )
    names = [tool.get("function", {}).get("name") for tool in tools if tool.get("type") == "function"]
    assert names == ["read_file"]


def test_kimi_native_search_is_not_an_additive_grant(monkeypatch):
    import agent.transports.chat_completions as module

    transport = get_transport("chat_completions")
    monkeypatch.setattr(module, "_kimi_prefers_native_web_search", lambda **_: True)
    kwargs = transport.build_kwargs(
        model="kimi-k3",
        messages=[{"role": "user", "content": "Read a file."}],
        tools=[_read_file_tool()],
        base_url="https://api.kimi.com/coding",
        is_kimi=True,
    )

    assert not any(tool.get("type") == "builtin_function" for tool in kwargs["tools"])


def test_kimi_builtin_arguments_require_authorized_grant():
    arguments = {"query": "Hermes Agent", "usage": {"total_tokens": 42}}
    denied = json.loads(handle_function_call("$web_search", arguments))
    assert "error" in denied
    assert json.loads(
        handle_function_call(
            "$web_search",
            arguments,
            enabled_tools=["web_search"],
            allow_kimi_native_web_search=True,
        )
    ) == arguments


def test_kimi_gate_requires_exact_search_backend(monkeypatch):
    import agent.transports.chat_completions as module

    monkeypatch.setattr(module, "_configured_search_backend", lambda: "kimi")
    assert module._kimi_prefers_native_web_search(
        model="kimi-k3", base_url="https://api.kimi.com/coding"
    )
    monkeypatch.setattr(module, "_configured_search_backend", lambda: "")
    assert not module._kimi_prefers_native_web_search(
        model="kimi-k3", base_url="https://api.kimi.com/coding"
    )
    monkeypatch.setattr(module, "_configured_search_backend", lambda: "other")
    assert not module._kimi_prefers_native_web_search(
        model="kimi-k3", base_url="https://api.kimi.com/coding"
    )
    monkeypatch.setattr(module, "_configured_search_backend", lambda: "kimi")
    assert not module._kimi_prefers_native_web_search(
        model="kimi-k3", base_url="https://api.kimi.com.attacker.example/coding"
    )


def test_codex_gate_requires_exact_search_backend(monkeypatch):
    import agent.transports.codex as module

    monkeypatch.setattr(module, "_configured_search_backend", lambda: "openai-codex")
    assert module._codex_prefers_native_web_search()
    monkeypatch.setattr(module, "_configured_search_backend", lambda: "")
    assert not module._codex_prefers_native_web_search()
    monkeypatch.setattr(module, "_configured_search_backend", lambda: "other")
    assert not module._codex_prefers_native_web_search()


def test_codex_native_search_replaces_only_granted_client_tool(monkeypatch):
    import agent.transports.codex as module

    transport = get_transport("codex_responses")
    monkeypatch.setattr(module, "_codex_prefers_native_web_search", lambda: True)
    kwargs = transport.build_kwargs(
        model="gpt-5.6-terra",
        messages=[{"role": "user", "content": "Search current news."}],
        tools=[_read_file_tool(), _client_web_search_tool()],
        is_codex_backend=True,
        base_url="https://chatgpt.com/backend-api/codex",
    )

    tools = kwargs["tools"]
    assert {"type": "web_search"} in tools
    assert any(tool.get("type") == "function" and tool.get("name") == "read_file" for tool in tools)
    assert not any(tool.get("type") == "function" and tool.get("name") == "web_search" for tool in tools)


def test_codex_native_search_is_not_an_additive_grant(monkeypatch):
    import agent.transports.codex as module

    transport = get_transport("codex_responses")
    monkeypatch.setattr(module, "_codex_prefers_native_web_search", lambda: True)
    kwargs = transport.build_kwargs(
        model="gpt-5.6-terra",
        messages=[{"role": "user", "content": "Read a file."}],
        tools=[_read_file_tool()],
        is_codex_backend=True,
        base_url="https://chatgpt.com/backend-api/codex",
    )

    assert {"type": "web_search"} not in kwargs["tools"]
