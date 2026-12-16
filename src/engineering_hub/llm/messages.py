"""Message-shape helpers for the LLM backends (no third-party imports)."""

from __future__ import annotations

from typing import Any


def to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate AgentWorker's Anthropic-shaped turns into Ollama chat messages.

    - an assistant turn holding ``text``/``tool_use`` blocks becomes one assistant
      message with ``content`` and ``tool_calls``;
    - a user turn holding ``tool_result`` blocks becomes one ``tool`` message per
      result, named after the call it answers;
    - plain string content passes through unchanged.
    """
    out: list[dict[str, Any]] = []
    call_names: dict[str, str] = {}
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if not isinstance(content, list):
            out.append({"role": role, "content": content if content is not None else ""})
            continue
        if role == "assistant":
            texts: list[str] = []
            calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    texts.append(str(block.get("text") or ""))
                elif block.get("type") == "tool_use":
                    name = str(block.get("name") or "")
                    call_names[str(block.get("id") or "")] = name
                    calls.append(
                        {"function": {"name": name, "arguments": block.get("input") or {}}}
                    )
            item: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(t for t in texts if t),
            }
            if calls:
                item["tool_calls"] = calls
            out.append(item)
            continue
        plain: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                result = block.get("content")
                if isinstance(result, list):
                    result = "\n".join(
                        str(b.get("text") or "") for b in result if isinstance(b, dict)
                    )
                out.append(
                    {
                        "role": "tool",
                        "content": str(result if result is not None else ""),
                        "tool_name": call_names.get(str(block.get("tool_use_id") or ""), ""),
                    }
                )
            elif isinstance(block, dict) and block.get("type") == "text":
                plain.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                plain.append(block)
        if plain:
            out.append({"role": role, "content": "\n".join(plain)})
    return out


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate AgentWorker's Anthropic-shaped turns into OpenAI chat messages.

    Used for OpenAI-compatible local servers (llama-server, oMLX, LM Studio):

    - an assistant turn holding ``text``/``tool_use`` blocks becomes one assistant
      message with ``content`` and ``tool_calls`` (arguments as a JSON string);
    - a user turn holding ``tool_result`` blocks becomes one ``tool`` message per
      result, carrying the ``tool_call_id`` it answers;
    - plain string content passes through unchanged.
    """
    import json

    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if not isinstance(content, list):
            out.append({"role": role, "content": content if content is not None else ""})
            continue
        if role == "assistant":
            texts: list[str] = []
            calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    texts.append(str(block.get("text") or ""))
                elif block.get("type") == "tool_use":
                    calls.append(
                        {
                            "id": str(block.get("id") or f"call_{len(calls)}"),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name") or ""),
                                "arguments": json.dumps(block.get("input") or {}),
                            },
                        }
                    )
            item: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(t for t in texts if t) or None,
            }
            if calls:
                item["tool_calls"] = calls
            out.append(item)
            continue
        plain: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                result = block.get("content")
                if isinstance(result, list):
                    result = "\n".join(
                        str(b.get("text") or "") for b in result if isinstance(b, dict)
                    )
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id") or ""),
                        "content": str(result if result is not None else ""),
                    }
                )
            elif isinstance(block, dict) and block.get("type") == "text":
                plain.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                plain.append(block)
        if plain:
            out.append({"role": role, "content": "\n".join(plain)})
    return out
