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



# ── Anthropic Messages route (kimi-coding / api.kimi.com/coding) ────────
#
# The kimi-coding profile runs over the Anthropic Messages transport, so the
# chat-completions ``builtin_function`` swap never fires there.  Kimi's
# Anthropic-compatible endpoint natively executes the Anthropic server tool
# ``web_search_20250305`` instead: the adapter swaps the granted client
# ``web_search`` for the server declaration under the same opt-in gate.


def _server_tool_use_block() -> dict:
    return {
        "type": "server_tool_use",
        "id": "srvtoolu_01ABC",
        "name": "web_search",
        "input": {"query": "current news"},
    }


def _web_search_tool_result_block() -> dict:
    return {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_01ABC",
        "content": [
            {
                "type": "web_search_result",
                "title": "Example",
                "url": "https://example.com",
                "encrypted_content": "enc-payload",
            }
        ],
    }


def test_kimi_anthropic_native_search_replaces_only_granted_client_tool(monkeypatch):
    import agent.anthropic_adapter as module

    monkeypatch.setattr(
        module, "_kimi_anthropic_prefers_native_web_search", lambda **_: True
    )
    kwargs = module.build_anthropic_kwargs(
        model="k3-256k",
        messages=[{"role": "user", "content": "Search current news."}],
        tools=[_read_file_tool(), _client_web_search_tool()],
        max_tokens=4096,
        reasoning_config=None,
        base_url="https://api.kimi.com/coding",
    )

    tools = kwargs["tools"]
    assert {"type": "web_search_20250305", "name": "web_search"} in tools
    names = [tool.get("name") for tool in tools if "input_schema" in tool]
    assert names == ["read_file"]


def test_kimi_anthropic_native_search_is_not_an_additive_grant(monkeypatch):
    import agent.anthropic_adapter as module

    monkeypatch.setattr(
        module, "_kimi_anthropic_prefers_native_web_search", lambda **_: True
    )
    kwargs = module.build_anthropic_kwargs(
        model="k3-256k",
        messages=[{"role": "user", "content": "Read a file."}],
        tools=[_read_file_tool()],
        max_tokens=4096,
        reasoning_config=None,
        base_url="https://api.kimi.com/coding",
    )

    assert not any(
        tool.get("type") == "web_search_20250305" for tool in kwargs["tools"]
    )


def test_kimi_anthropic_native_search_no_swap_when_gate_fails(monkeypatch):
    import agent.anthropic_adapter as module

    monkeypatch.setattr(
        module, "_kimi_anthropic_prefers_native_web_search", lambda **_: False
    )
    kwargs = module.build_anthropic_kwargs(
        model="k3-256k",
        messages=[{"role": "user", "content": "Search current news."}],
        tools=[_client_web_search_tool()],
        max_tokens=4096,
        reasoning_config=None,
        base_url="https://api.kimi.com/coding",
    )

    assert not any(
        tool.get("type") == "web_search_20250305" for tool in kwargs["tools"]
    )
    assert any(tool.get("name") == "web_search" for tool in kwargs["tools"])


def test_kimi_anthropic_gate_delegates_to_chat_completions_gate(monkeypatch):
    import agent.transports.chat_completions as cc_module
    from agent.anthropic_adapter import _kimi_anthropic_prefers_native_web_search

    monkeypatch.setattr(cc_module, "_configured_search_backend", lambda: "kimi")
    assert _kimi_anthropic_prefers_native_web_search(
        model="k3-256k", base_url="https://api.kimi.com/coding"
    )
    assert not _kimi_anthropic_prefers_native_web_search(
        model="k3-256k", base_url="https://api.kimi.com.attacker.example/coding"
    )
    assert not _kimi_anthropic_prefers_native_web_search(
        model="claude-sonnet-4-20250514", base_url="https://api.kimi.com/coding"
    )
    monkeypatch.setattr(cc_module, "_configured_search_backend", lambda: "")
    assert not _kimi_anthropic_prefers_native_web_search(
        model="k3-256k", base_url="https://api.kimi.com/coding"
    )


def test_sanitize_replay_block_round_trips_kimi_server_blocks():
    from agent.anthropic_adapter import _sanitize_replay_block

    server_tool_use = {
        **_server_tool_use_block(),
        "cache_control": {"type": "ephemeral"},
        "caller": None,  # output-only SDK field — must be stripped
    }
    assert _sanitize_replay_block(server_tool_use) == {
        **_server_tool_use_block(),
        "cache_control": {"type": "ephemeral"},
    }

    result_block = {
        **_web_search_tool_result_block(),
        "parsed_output": None,  # output-only SDK field — must be stripped
    }
    cleaned = _sanitize_replay_block(result_block)
    assert cleaned == _web_search_tool_result_block()
    # Encrypted payloads pass through untouched.
    assert cleaned["content"][0]["encrypted_content"] == "enc-payload"

    # Unknown block types are still dropped.
    assert _sanitize_replay_block({"type": "mystery_block", "data": 1}) is None


def test_anthropic_normalize_response_never_executes_server_tool_blocks():
    """server_tool_use / web_search_tool_result produce NO client tool calls."""
    from types import SimpleNamespace

    from agent.transports import get_transport

    response = SimpleNamespace(
        content=[
            SimpleNamespace(**_server_tool_use_block()),
            SimpleNamespace(**_web_search_tool_result_block()),
            SimpleNamespace(type="text", text="Here is what I found."),
        ],
        stop_reason="end_turn",
        usage=None,
    )
    normalized = get_transport("anthropic_messages").normalize_response(response)

    assert normalized.tool_calls is None
    assert normalized.content == "Here is what I found."
    assert normalized.finish_reason == "stop"

    # The verbatim ordered-blocks channel preserves the server blocks for
    # replay even though the turn has no signed thinking / client tool_use.
    ordered = (normalized.provider_data or {}).get("anthropic_content_blocks")
    assert ordered is not None
    assert [block["type"] for block in ordered] == [
        "server_tool_use",
        "web_search_tool_result",
        "text",
    ]

    # And the preserved blocks replay through the adapter unchanged.
    from agent.anthropic_adapter import convert_messages_to_anthropic

    _, messages = convert_messages_to_anthropic(
        [
            {"role": "user", "content": "Search current news."},
            {"role": "assistant", "content": "Here is what I found.", "anthropic_content_blocks": ordered},
        ]
    )
    assistant_blocks = messages[-1]["content"]
    assert _server_tool_use_block() in assistant_blocks
    assert _web_search_tool_result_block() in assistant_blocks


# ---------------------------------------------------------------------------
# Codex Responses native search — server-side ``web_search_call`` items.
# The provider executes the search; Hermes must capture the output item for
# replay (store=False backend) and never dispatch it client-side.
# ---------------------------------------------------------------------------


def _codex_ws_response():
    from types import SimpleNamespace

    return SimpleNamespace(
        status="completed",
        output=[
            SimpleNamespace(
                type="web_search_call",
                id="ws_abc123",
                status="completed",
                action={"type": "search", "query": "hermes agent"},
            ),
            SimpleNamespace(
                type="message",
                role="assistant",
                status="completed",
                content=[SimpleNamespace(type="output_text", text="Here is what I found.")],
            ),
        ],
    )


def test_codex_normalize_response_exposes_web_search_items_in_provider_data():
    transport = get_transport("codex_responses")

    normalized = transport.normalize_response(_codex_ws_response())

    assert normalized.finish_reason == "stop"
    assert not normalized.tool_calls
    assert normalized.provider_data["codex_web_search_items"] == [
        {
            "type": "web_search_call",
            "id": "ws_abc123",
            "status": "completed",
            "action": {"type": "search", "query": "hermes agent"},
        }
    ]


def test_codex_build_kwargs_replays_history_web_search_items():
    transport = get_transport("codex_responses")

    kwargs = transport.build_kwargs(
        model="gpt-5.6-terra",
        messages=[
            {"role": "user", "content": "Search current news."},
            {
                "role": "assistant",
                "content": "Here is what I found.",
                "codex_web_search_items": [
                    {
                        "type": "web_search_call",
                        "id": "ws_abc123",
                        "status": "completed",
                        "action": {"type": "search", "query": "news"},
                    }
                ],
            },
            {"role": "user", "content": "Summarize that in one line."},
        ],
        tools=[_read_file_tool()],
        is_codex_backend=True,
        base_url="https://chatgpt.com/backend-api/codex",
    )

    ws_items = [item for item in kwargs["input"] if item.get("type") == "web_search_call"]
    assert ws_items == [
        {
            "type": "web_search_call",
            "id": "ws_abc123",
            "status": "completed",
            "action": {"type": "search", "query": "news"},
        }
    ]


def test_chat_completions_transport_strips_web_search_items_for_foreign_providers():
    transport = get_transport("chat_completions")

    converted = transport.convert_messages(
        [
            {"role": "user", "content": "Search current news."},
            {
                "role": "assistant",
                "content": "Here is what I found.",
                "codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "blob"}],
                "codex_message_items": [{"type": "message", "role": "assistant"}],
                "codex_web_search_items": [{"type": "web_search_call", "id": "ws_abc123"}],
            },
        ]
    )

    assistant = converted[1]
    assert "codex_reasoning_items" not in assistant
    assert "codex_message_items" not in assistant
    assert "codex_web_search_items" not in assistant


def test_anthropic_normalize_repairs_kimi_streaming_server_tool_id_mismatch():
    """Kimi SSE emits server_tool_use.id as tool_* while the paired result
    keeps the canonical srvtoolu_* id; normalize must re-pair them or the
    replay 400s with "tool_call_id is not found"."""
    from types import SimpleNamespace

    from agent.transports import get_transport

    mismatched_use = {**_server_tool_use_block(), "id": "tool_KIMI_STREAM"}
    response = SimpleNamespace(
        content=[
            SimpleNamespace(**mismatched_use),
            SimpleNamespace(**_web_search_tool_result_block()),
            SimpleNamespace(type="text", text="Here is what I found."),
        ],
        stop_reason="end_turn",
        usage=None,
    )
    normalized = get_transport("anthropic_messages").normalize_response(response)

    ordered = (normalized.provider_data or {}).get("anthropic_content_blocks")
    assert ordered is not None
    assert ordered[0]["type"] == "server_tool_use"
    assert ordered[0]["id"] == "srvtoolu_01ABC"  # repaired to the result's ref
    assert ordered[1]["tool_use_id"] == "srvtoolu_01ABC"


def test_anthropic_normalize_leaves_matching_server_tool_ids_untouched():
    """Real Anthropic traffic (ids already paired) passes through verbatim."""
    from types import SimpleNamespace

    from agent.transports import get_transport

    response = SimpleNamespace(
        content=[
            SimpleNamespace(**_server_tool_use_block()),
            SimpleNamespace(**_web_search_tool_result_block()),
            SimpleNamespace(type="text", text="Here is what I found."),
        ],
        stop_reason="end_turn",
        usage=None,
    )
    normalized = get_transport("anthropic_messages").normalize_response(response)

    ordered = (normalized.provider_data or {}).get("anthropic_content_blocks")
    assert ordered is not None
    assert ordered[0] == _server_tool_use_block()
