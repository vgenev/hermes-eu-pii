"""Provider payloads, synthetic refusals, and the local-chat mapping."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .gate import Decision, RouteLocalError, is_local_endpoint

_REDACTED = "[eu-pii]"

# These keys carry protocol ids. The same spellings in user text are still scanned.
_PROTOCOL_ID_KEYS = frozenset({
    "tool_call_id",
    "id",
    "call_id",
    "item_id",
    "response_item_id",
    "previous_response_id",
    "tool_use_id",
    "toolUseId",
})
_TEXT_KEYS = frozenset({
    "content",
    "text",
    "system",
    "instructions",
    "input",
    "arguments",
    "output",
    "thinking",
    "reasoning_content",
    "reasoning",
    "json",
})
# Object values here are payload, not envelopes: every string leaf is scanned.
_DEEP_KEYS = frozenset({"arguments", "input", "json"})
_SYSTEM_ROLES = frozenset({"system", "developer"})
_SYSTEM_ROOT_KEYS = frozenset({"system", "instructions"})
_MESSAGE_LIST_KEYS = frozenset({"messages", "input"})
_COMPACTION_PREFIXES = (
    "[CONTEXT COMPACTION",
    "[PRIOR CONTEXT — for reference only",
)
_ANTHROPIC_STOP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}
_BEDROCK_STOP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "content_filtered",
}


def _refusal_text(rule_id: str) -> str:
    rule = " ".join(str(rule_id or "eu_pii.model_error.fail_closed").split())
    return f"eu-pii blocked this request ({rule})."


@dataclass
class _TextBlock:
    type: str
    text: str


@dataclass
class _ToolUseBlock:
    type: str
    id: str
    name: str
    input: Any


@dataclass
class _FunctionBody:
    name: str | None
    arguments: str | None = None


@dataclass
class _ToolCall:
    id: str | None
    type: str | None
    function: _FunctionBody


@dataclass
class _ChatMessage:
    role: str
    content: str | None
    tool_calls: Any = None
    refusal: Any = None


@dataclass
class _ChatChoice:
    index: int
    finish_reason: str | None
    message: _ChatMessage


@dataclass
class _ChatCompletion:
    choices: list[Any]
    usage: Any = None
    model: str = "eu-pii"


@dataclass
class _AnthropicMessage:
    content: list[Any]
    stop_reason: str
    stop_sequence: Any = None
    usage: Any = None
    model: str = "eu-pii"


@dataclass
class _CodexPart:
    type: str
    text: str


@dataclass
class _CodexItem:
    type: str
    role: str
    status: str
    content: list[Any]


@dataclass
class _CodexFunctionCall:
    type: str
    call_id: str
    name: str
    arguments: str
    status: str


@dataclass
class _CodexResponse:
    output: list[Any]
    status: str
    output_text: str
    incomplete_details: Any = None
    error: Any = None


def synthetic_refusal(api_mode: str | None, rule_id: str) -> Any:
    """Transport-valid refusal. The text names ``rule_id`` and never contains payload text.

    Chat, Anthropic, and Codex shapes are dataclasses so the plugin host's
    ``decode(encode(x))`` restores attribute access (``Record``). ``SimpleNamespace``
    becomes ``Opaque`` and fails ``validate_response``. Bedrock stays a plain dict.
    """
    text = _refusal_text(rule_id)
    mode = api_mode or "chat_completions"
    if mode == "anthropic_messages":
        return _AnthropicMessage(
            content=[_TextBlock(type="text", text=text)],
            stop_reason="end_turn",
            stop_sequence=None,
            usage=None,
            model="eu-pii",
        )
    if mode == "codex_responses":
        return _CodexResponse(
            output=[
                _CodexItem(
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[_CodexPart(type="output_text", text=text)],
                )
            ],
            status="completed",
            output_text=text,
            incomplete_details=None,
            error=None,
        )
    if mode == "bedrock_converse":
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
            "stopReason": "end_turn",
        }
    return _ChatCompletion(
        choices=[
            _ChatChoice(
                index=0,
                finish_reason="stop",
                message=_ChatMessage(
                    role="assistant",
                    content=text,
                    tool_calls=None,
                    refusal=None,
                ),
            )
        ],
        usage=None,
        model="eu-pii",
    )


def _walk_strings(value: Any, prefix: tuple[Any, ...] = ()) -> list[tuple[tuple[Any, ...], str]]:
    """String leaves of JSON-like containers, addressed by a path of dict keys / list indexes.

    Tuples are walked like lists. Odd shapes (sets, bytes, custom objects) are skipped
    and never raise.
    """
    if isinstance(value, str):
        return [(prefix, value)]
    found: list[tuple[tuple[Any, ...], str]] = []
    try:
        if isinstance(value, Mapping):
            pairs: list[tuple[Any, Any]] = list(value.items())
        elif isinstance(value, (list, tuple)):
            pairs = list(enumerate(value))
        else:
            return []
    except (TypeError, ValueError, AttributeError):
        return []
    for key, item in pairs:
        try:
            found.extend(_walk_strings(item, prefix + (key,)))
        except (TypeError, ValueError, AttributeError):
            continue
    return found

_ID_VALUE_PREFIXES = ("call_", "toolu_", "fc_", "msg_", "resp_", "rs_", "ws_")


def _is_protocol_id_value(text: str) -> bool:
    """True only for a whole string shaped like a provider protocol id."""
    return text.startswith(_ID_VALUE_PREFIXES) and len(text) >= 12 and not any(ch.isspace() for ch in text)


def _payload_strings(value: Any, path: tuple[Any, ...]) -> list[tuple[tuple[Any, ...], str]]:
    """Every string leaf under a payload object.

    A key named like a protocol id is skipped only when its VALUE is actually id-shaped, so a tool
    result such as ``{"id": "8001010008"}`` is still scanned.
    """
    found: list[tuple[tuple[Any, ...], str]] = []
    for leaf, text in _walk_strings(value, path):
        key = leaf[-1] if leaf else None
        if isinstance(key, str) and key in _PROTOCOL_ID_KEYS and _is_protocol_id_value(text):
            continue
        found.append((leaf, text))
    return found


def _skip_system_prompt(value: Any, path: tuple[Any, ...]) -> bool:
    """System-prompt text that ``scan_system_prompt=false`` must not send to the gate.

    Top-level ``system`` and ``instructions`` are skipped whole. A chat message is
    skipped only as a direct child of ``messages`` or ``input`` (or of a bare message
    list) when its role is ``system`` or ``developer``. A nested tool payload keeps
    its ``role`` field, so a caller cannot hide a secret behind a fake system message.
    """
    if path and path[0] in _SYSTEM_ROOT_KEYS:
        return True
    if not isinstance(value, Mapping):
        return False
    try:
        role = value.get("role")
    except (TypeError, ValueError, AttributeError):
        return False
    if role not in _SYSTEM_ROLES:
        return False
    if len(path) == 1 and isinstance(path[0], int):
        return True
    return len(path) == 2 and path[0] in _MESSAGE_LIST_KEYS and isinstance(path[1], int)


def _llm_text_leaves(
    value: Any,
    path: tuple[Any, ...] = (),
    *,
    scan_system_prompt: bool = False,
) -> list[tuple[tuple[Any, ...], str]]:
    """Text-bearing strings of an outbound LLM request.

    Protocol-id keys (``id``, ``tool_call_id``, ``call_id``, …) are not scanned.
    ``signature`` and ``encrypted_content`` are opaque and stay out. ``thinking``,
    ``reasoning_content``, ``reasoning``, and ``json`` are scanned. A user string is
    scanned even when it is shaped like ``call_*``, ``toolu_*``, ``fc_*``, or ``ws_*``.

    When ``scan_system_prompt`` is false, system and developer messages and the
    top-level ``system`` and ``instructions`` keys are left out. Those strings are
    stable across turns; scanning them every call re-runs NER over the whole prompt
    and can fail closed on an example token that never changes.
    """
    try:
        if not scan_system_prompt and _skip_system_prompt(value, path):
            return []
        if isinstance(value, str):
            return [(path, value)]
        if isinstance(value, (list, tuple)):
            found: list[tuple[tuple[Any, ...], str]] = []
            for index, item in enumerate(value):
                child = path + (index,)
                try:
                    if not scan_system_prompt and _skip_system_prompt(item, child):
                        continue
                    if isinstance(item, str):
                        found.append((child, item))
                    elif isinstance(item, (list, tuple, Mapping)):
                        found.extend(_llm_text_leaves(item, child, scan_system_prompt=scan_system_prompt))
                except (TypeError, ValueError, AttributeError):
                    continue
            return found
        if isinstance(value, Mapping):
            found = []
            try:
                items = list(value.items())
            except (TypeError, ValueError, AttributeError):
                return []
            for key, item in items:
                if not isinstance(key, str) or key in _PROTOCOL_ID_KEYS:
                    continue
                child = path + (key,)
                try:
                    if isinstance(item, str):
                        if key in _TEXT_KEYS:
                            found.append((child, item))
                    elif key in _DEEP_KEYS and isinstance(item, (Mapping, list, tuple)):
                        found.extend(_payload_strings(item, child))
                    elif isinstance(item, (list, tuple, Mapping)):
                        found.extend(_llm_text_leaves(item, child, scan_system_prompt=scan_system_prompt))
                except (TypeError, ValueError, AttributeError):
                    continue
            return found
    except (TypeError, ValueError, AttributeError):
        return []
    return []


def _is_compaction_item(item: Any) -> bool:
    """True for Hermes synthetic context-compaction summary user blocks."""
    if not isinstance(item, Mapping):
        return False
    try:
        if item.get("role") != "user":
            return False
        text = _flatten_text(item.get("content")).lstrip()
    except (TypeError, ValueError, AttributeError):
        return False
    return text.startswith(_COMPACTION_PREFIXES)


def _is_prior_turn_marker(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    if _is_compaction_item(item):
        return True
    try:
        role = item.get("role")
        kind = item.get("type")
    except (TypeError, ValueError, AttributeError):
        return False
    return role in {"assistant", "tool"} or kind in {"function_call", "function_call_output"}


def _llm_leaf_entries(
    current: Mapping[str, Any],
    *,
    scan_system_prompt: bool = False,
    keys: tuple[str, ...] = ("messages", "system", "input", "instructions"),
) -> list[tuple[tuple[Any, ...], str, bool]]:
    """Return ``(path, text, is_historical)`` for outbound LLM payload leaves.

    Leaves from turns prior to the latest non-compaction ``user`` turn (when at least
    one assistant/tool/compaction turn precedes it), plus synthetic compaction summary
    blocks themselves, are tagged ``is_historical=True``. Current-turn user messages,
    assistant tool-call args, and tool results stay ``is_historical=False``.
    """
    entries: list[tuple[tuple[Any, ...], str, bool]] = []
    for key in keys:
        if key not in current:
            continue
        value = current[key]
        if key in _MESSAGE_LIST_KEYS and isinstance(value, (list, tuple)):
            items = list(value)
            last_user_idx: int | None = None
            for idx, item in enumerate(items):
                if isinstance(item, Mapping) and item.get("role") == "user" and not _is_compaction_item(item):
                    last_user_idx = idx
            if last_user_idx is not None:
                has_prior = any(_is_prior_turn_marker(items[j]) for j in range(last_user_idx))
                active_start = last_user_idx if has_prior else 0
            elif any(_is_compaction_item(item) for item in items):
                last_asst = max(
                    (
                        idx
                        for idx, item in enumerate(items)
                        if isinstance(item, Mapping)
                        and (item.get("role") == "assistant" or item.get("type") == "function_call")
                    ),
                    default=len(items),
                )
                active_start = last_asst
            else:
                active_start = 0
            for idx, item in enumerate(items):
                child = (key, idx)
                if not scan_system_prompt and _skip_system_prompt(item, child):
                    continue
                is_hist = _is_compaction_item(item) or (idx < active_start)
                for leaf_path, leaf_text in _llm_text_leaves(
                    item, child, scan_system_prompt=scan_system_prompt
                ):
                    entries.append((leaf_path, leaf_text, is_hist))
            continue
        for leaf_path, leaf_text in _llm_text_leaves(
            value, (key,), scan_system_prompt=scan_system_prompt
        ):
            entries.append((leaf_path, leaf_text, False))
    return entries


def _masked_json_text(document: str, decision: Decision) -> tuple[str, bool]:
    """Masked document and whether any span was actually replaced.

    An allow whose ``masked_text`` equals ``document`` did not change the payload.
    The caller keeps the original ``\\u`` encoding in that case.
    """
    masked = decision.masked_text
    if isinstance(masked, str) and masked != document:
        return masked, True
    if not isinstance(masked, str) and (decision.fail_closed or decision.verdict != "allow"):
        return _REDACTED, True
    return document, False


def _json_unicode_container(text: str) -> Any | None:
    """Decoded JSON object/array when ``text`` is JSON-shaped and contains a ``\\u`` escape.

    ``json.dumps`` defaults to ``ensure_ascii=True``, so a Cyrillic tool result arrives
    as ASCII ``\\uXXXX`` and the NER never sees the letters. ``None`` means "scan the
    raw string": not JSON-shaped, no ``\\u``, or ``json.loads`` failed.
    """
    if "\\u" not in text:
        return None
    stripped = text.lstrip()
    if not stripped.startswith(("{", "[")):
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
        return None
    if isinstance(parsed, (dict, list)):
        return parsed
    return None


def _json_default(obj: Any) -> str:
    return type(obj).__name__


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """A local chat hop must not bounce the unmasked payload off this machine."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise RouteLocalError("local endpoint redirected")


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value if value is not None else {}, ensure_ascii=False, default=_json_default)
    except (TypeError, ValueError):
        return ""


def _flatten_text(value: Any) -> str:
    """Text from a string, a ``{text}`` / ``{json}`` block, or a list of those."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        text = value.get("text")
        if isinstance(text, str):
            return text
        if "json" in value:
            return _json_text(value.get("json"))
        if value.get("type") in {"text", "input_text", "output_text", "thinking"}:
            for key in ("text", "thinking"):
                item = value.get(key)
                if isinstance(item, str):
                    return item
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(part for part in (_flatten_text(item) for item in value) if part)
    return ""


def _text_part(block: Mapping[str, Any]) -> dict[str, Any] | None:
    kind = block.get("type")
    if kind in {"text", "input_text", "output_text"} and isinstance(block.get("text"), str):
        return {"type": "text", "text": block["text"]}
    if kind == "thinking" and isinstance(block.get("thinking"), str):
        return {"type": "text", "text": block["thinking"]}
    if not kind and isinstance(block.get("text"), str) and "toolUse" not in block and "toolResult" not in block:
        return {"type": "text", "text": block["text"]}
    return None


def _openai_tool_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    encoded = arguments if isinstance(arguments, str) else _json_text(arguments if arguments is not None else {})
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": encoded}}


def _function_tool(name: str, description: Any = None, parameters: Any = None) -> dict[str, Any]:
    function: dict[str, Any] = {"name": name}
    if isinstance(description, str) and description:
        function["description"] = description
    if isinstance(parameters, Mapping):
        function["parameters"] = dict(parameters)
    return {"type": "function", "function": function}


def _system_message(source: Mapping[str, Any]) -> dict[str, str] | None:
    chunks: list[str] = []
    for key in ("system", "instructions"):
        text = _flatten_text(source.get(key)).strip()
        if text:
            chunks.append(text)
    if not chunks:
        return None
    return {"role": "system", "content": "\n".join(chunks)}


def _messages_from_chat(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list):
        return []
    kept: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping) or not isinstance(msg.get("role"), str):
            continue
        copied: dict[str, Any] = {"role": msg["role"]}
        if "content" in msg:
            copied["content"] = msg["content"]
        for key in ("name", "tool_calls", "tool_call_id"):
            if key in msg:
                copied[key] = msg[key]
        kept.append(copied)
    return kept


def _take_message(role: str, parts: list[dict[str, Any]], calls: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not parts and not calls:
        return None
    message: dict[str, Any] = {"role": "assistant" if calls else role, "content": list(parts) if parts else ""}
    if calls:
        message["tool_calls"] = list(calls)
    parts.clear()
    calls.clear()
    return message


def _tool_message(call_id: str, content: Any) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": _flatten_text(content)}


def _messages_from_blocks(messages: Any, *, bedrock: bool) -> list[dict[str, Any]]:
    """Anthropic content blocks, or Bedrock ``text`` / ``toolUse`` / ``toolResult``, as OpenAI messages."""
    if not isinstance(messages, list):
        return []
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role") if isinstance(msg.get("role"), str) else "user"
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue
        parts: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, str):
                parts.append({"type": "text", "text": block})
                continue
            if not isinstance(block, Mapping):
                continue
            if bedrock and isinstance(block.get("toolUse"), Mapping):
                tool = block["toolUse"]
                call_id = tool.get("toolUseId") if isinstance(tool.get("toolUseId"), str) else ""
                name = tool.get("name") if isinstance(tool.get("name"), str) else ""
                calls.append(_openai_tool_call(call_id, name, tool.get("input")))
                continue
            if bedrock and isinstance(block.get("toolResult"), Mapping):
                pending = _take_message(role, parts, calls)
                if pending is not None:
                    out.append(pending)
                tool = block["toolResult"]
                call_id = tool.get("toolUseId") if isinstance(tool.get("toolUseId"), str) else ""
                out.append(_tool_message(call_id, tool.get("content")))
                continue
            kind = block.get("type")
            if not bedrock and kind == "tool_use":
                call_id = block.get("id") if isinstance(block.get("id"), str) else ""
                name = block.get("name") if isinstance(block.get("name"), str) else ""
                calls.append(_openai_tool_call(call_id, name, block.get("input")))
                continue
            if not bedrock and kind == "tool_result":
                pending = _take_message(role, parts, calls)
                if pending is not None:
                    out.append(pending)
                call_id = block.get("tool_use_id") if isinstance(block.get("tool_use_id"), str) else ""
                out.append(_tool_message(call_id, block.get("content")))
                continue
            part = _text_part(block)
            if part is not None:
                parts.append(part)
        pending = _take_message(role, parts, calls)
        if pending is not None:
            out.append(pending)
    return out


def _messages_from_codex(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []

    def flush_calls() -> None:
        if not calls:
            return
        out.append({"role": "assistant", "content": "", "tool_calls": list(calls)})
        calls.clear()

    for item in items:
        if not isinstance(item, Mapping):
            continue
        kind = item.get("type")
        if kind == "function_call":
            call_id = item.get("call_id") if isinstance(item.get("call_id"), str) else ""
            if not call_id and isinstance(item.get("id"), str):
                call_id = item["id"]
            name = item.get("name") if isinstance(item.get("name"), str) else ""
            calls.append(_openai_tool_call(call_id, name, item.get("arguments")))
            continue
        if kind == "function_call_output":
            flush_calls()
            call_id = item.get("call_id") if isinstance(item.get("call_id"), str) else ""
            out.append(_tool_message(call_id, item.get("output")))
            continue
        if kind not in {None, "message"} or not isinstance(item.get("role"), str):
            continue
        flush_calls()
        content = item.get("content")
        if isinstance(content, str):
            out.append({"role": item["role"], "content": content})
            continue
        if not isinstance(content, list):
            continue
        parts: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, str):
                parts.append({"type": "text", "text": block})
            elif isinstance(block, Mapping):
                part = _text_part(block)
                if part is not None:
                    parts.append(part)
        if parts:
            out.append({"role": item["role"], "content": parts})
    flush_calls()
    return out


def _tools_from_openai(raw: list[Any]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        function = item.get("function")
        if item.get("type") == "function" and isinstance(function, Mapping) and isinstance(function.get("name"), str):
            tools.append({"type": "function", "function": dict(function)})
            continue
        name = item.get("name")
        if isinstance(name, str) and name:
            tools.append(_function_tool(name, item.get("description"), item.get("parameters")))
    return tools


def _tools_from_anthropic(raw: list[Any]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, Mapping) and isinstance(item.get("name"), str):
            tools.append(_function_tool(item["name"], item.get("description"), item.get("input_schema")))
    return tools


def _tools_from_bedrock(raw: Any) -> list[dict[str, Any]]:
    """Map ``toolSpec`` entries. Cache points and any other shape are left out."""
    if not isinstance(raw, list):
        return []
    tools: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        spec = item.get("toolSpec")
        if not isinstance(spec, Mapping) or not isinstance(spec.get("name"), str):
            continue
        schema = spec.get("inputSchema")
        parameters = schema.get("json") if isinstance(schema, Mapping) else None
        tools.append(
            _function_tool(
                spec["name"],
                spec.get("description"),
                parameters if isinstance(parameters, Mapping) else None,
            )
        )
    return tools


def _openai_tools(source: Mapping[str, Any], mode: str) -> list[dict[str, Any]]:
    if mode == "bedrock_converse":
        config = source.get("toolConfig")
        raw = config.get("tools") if isinstance(config, Mapping) else None
        return _tools_from_bedrock(raw)
    raw = source.get("tools")
    if not isinstance(raw, list):
        return []
    if mode == "anthropic_messages":
        return _tools_from_anthropic(raw)
    return _tools_from_openai(raw)


def _openai_messages(source: Mapping[str, Any], mode: str) -> list[dict[str, Any]]:
    if mode == "codex_responses":
        converted = _messages_from_codex(source.get("input"))
    elif mode == "bedrock_converse":
        converted = _messages_from_blocks(source.get("messages"), bedrock=True)
    elif mode == "anthropic_messages":
        converted = _messages_from_blocks(source.get("messages"), bedrock=False)
    else:
        converted = _messages_from_chat(source.get("messages"))
    system = _system_message(source)
    if system is None:
        return converted
    if converted and converted[0].get("role") == "system" and converted[0].get("content") == system["content"]:
        return converted
    return [system, *converted]


def _local_chat_body(source: Mapping[str, Any], model: str, mode: str = "chat_completions") -> dict[str, Any]:
    """OpenAI chat body. System and instructions are a system message, not top-level fields."""
    messages = _openai_messages(source, mode)
    if not messages:
        raise RouteLocalError("local route has no messages")
    body: dict[str, Any] = {"model": model, "stream": False, "messages": messages}
    tools = _openai_tools(source, mode)
    if tools:
        body["tools"] = tools
    return body


def _post_local_chat(
    source: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    timeout_s: float,
    mode: str = "chat_completions",
) -> dict[str, Any]:
    """POST the original payload to a loopback OpenAI-compatible ``/chat/completions``."""
    if not is_local_endpoint(base_url):
        raise RouteLocalError("refusing non-local endpoint")
    payload = json.dumps(_local_chat_body(source, model, mode), ensure_ascii=False).encode("utf-8")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _RefuseRedirect)
    try:
        with opener.open(request, timeout=timeout_s) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            raw = response.read()
    except RouteLocalError:
        raise
    except Exception as exc:
        raise RouteLocalError("local endpoint request failed") from exc
    if not isinstance(status, int) or status < 200 or status >= 300:
        raise RouteLocalError("local endpoint HTTP error")
    try:
        parsed = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RouteLocalError("local endpoint returned non-JSON") from exc
    if not isinstance(parsed, dict):
        raise RouteLocalError("local endpoint returned no choices")
    return parsed


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _parse_arguments(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw} if raw else {}
        return parsed if isinstance(parsed, dict) else {"raw": parsed}
    if isinstance(raw, Mapping):
        return dict(raw)
    return {}


def _chat_tool_calls(raw: list[Any]) -> list[_ToolCall] | None:
    calls: list[_ToolCall] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        function = item.get("function")
        function = function if isinstance(function, Mapping) else {}
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        calls.append(
            _ToolCall(
                id=item.get("id") if isinstance(item.get("id"), str) else None,
                type=item.get("type") if isinstance(item.get("type"), str) else "function",
                function=_FunctionBody(name=name if isinstance(name, str) else None, arguments=arguments),
            )
        )
    return calls or None


def _anthropic_blocks(text: str, tool_calls: list[Any]) -> list[Any]:
    blocks: list[Any] = []
    if text or not tool_calls:
        blocks.append(_TextBlock(type="text", text=text))
    for item in tool_calls:
        if not isinstance(item, Mapping):
            continue
        function = item.get("function")
        function = function if isinstance(function, Mapping) else {}
        name = function.get("name")
        blocks.append(
            _ToolUseBlock(
                type="tool_use",
                id=item.get("id") if isinstance(item.get("id"), str) else "",
                name=name if isinstance(name, str) else "",
                input=_parse_arguments(function.get("arguments")),
            )
        )
    return blocks


def _choice_parts(payload: Mapping[str, Any]) -> tuple[str, str, list[Any], str]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise RouteLocalError("local endpoint returned no choices")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise RouteLocalError("local endpoint returned no choices")
    finish = choice.get("finish_reason") or "stop"
    if not isinstance(finish, str) or not finish:
        finish = "stop"
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        tool_calls = []
    model = payload.get("model")
    return _message_text(message.get("content")), finish, tool_calls, model if isinstance(model, str) else "eu-pii"


def _codex_output(text: str, tool_calls: list[Any]) -> list[Any]:
    """Codex output items: assistant text, plus one ``function_call`` per OpenAI tool call."""
    output: list[Any] = []
    if text or not tool_calls:
        output.append(
            _CodexItem(
                type="message",
                role="assistant",
                status="completed",
                content=[_CodexPart(type="output_text", text=text)],
            )
        )
    for item in tool_calls:
        if not isinstance(item, Mapping):
            continue
        function = item.get("function")
        function = function if isinstance(function, Mapping) else {}
        name = function.get("name") if isinstance(function.get("name"), str) else ""
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = _json_text(arguments if arguments is not None else {})
        call_id = item.get("call_id") if isinstance(item.get("call_id"), str) else ""
        if not call_id and isinstance(item.get("id"), str):
            call_id = item["id"]
        output.append(
            _CodexFunctionCall(
                type="function_call",
                call_id=call_id,
                name=name,
                arguments=arguments,
                status="completed",
            )
        )
    return output


def _completion_for_mode(payload: Mapping[str, Any], mode: str) -> Any:
    """ChatCompletion JSON → the response shape ``api_mode``'s transport validates."""
    text, finish, tool_calls, model = _choice_parts(payload)
    if mode == "anthropic_messages":
        return _AnthropicMessage(
            content=_anthropic_blocks(text, tool_calls),
            stop_reason=_ANTHROPIC_STOP.get(finish, "end_turn"),
            stop_sequence=None,
            usage=None,
            model=model,
        )
    if mode == "codex_responses":
        return _CodexResponse(
            output=_codex_output(text, tool_calls),
            status="completed",
            output_text=text,
            incomplete_details=None,
            error=None,
        )
    if mode == "bedrock_converse":
        content: list[dict[str, Any]] = []
        if text or not tool_calls:
            content.append({"text": text})
        for item in tool_calls:
            if not isinstance(item, Mapping):
                continue
            function = item.get("function")
            function = function if isinstance(function, Mapping) else {}
            name = function.get("name")
            content.append(
                {
                    "toolUse": {
                        "toolUseId": item.get("id") if isinstance(item.get("id"), str) else "",
                        "name": name if isinstance(name, str) else "",
                        "input": _parse_arguments(function.get("arguments")),
                    }
                }
            )
        return {
            "output": {"message": {"role": "assistant", "content": content}},
            "stopReason": _BEDROCK_STOP.get(finish, "end_turn"),
        }
    return _ChatCompletion(
        choices=[
            _ChatChoice(
                index=0,
                finish_reason=finish,
                message=_ChatMessage(
                    role="assistant",
                    content=text,
                    tool_calls=_chat_tool_calls(tool_calls),
                    refusal=None,
                ),
            )
        ],
        usage=None,
        model=model,
    )
