"""eu-pii — Hermes Agent privacy & secret egress gate.

Wiring (docs/DESIGN-v0.1.md §1.3) — all callbacks live in this module:

    ctx.register_hook("pre_tool_call", ...)                 scan tool args; None | modify | block
    ctx.register_middleware("llm_request", ...)             rewrite wire api_kwargs before send
    ctx.register_middleware("llm_execution", ...)           wrap next_call(request): block / route_local
    ctx.register_hook("transform_llm_output", ..., hold_stream=<rehydrate on>)   re-hydrate [CLASS_N] in replies
    ctx.register_hook("pre_auxiliary_call", ...)            observer: aux-call bypass receipt
    ctx.register_hook("on_session_end", ...)                refresh session vault TTL
    ctx.register_hook("on_session_reset", ...)              evict session vault
    ctx.register_hook("on_session_delete", ...)             evict session vault
    ctx.register_cli_command("eu-pii", ..., setup_fn=cli.setup_cli, handler_fn=cli.handle_cli)
    ctx.on_unload(cleanup)

CRITICAL: Hermes' middleware runner is fail-OPEN — an exception escaping an ``llm_request`` or
``llm_execution`` callback makes Hermes forward the unmodified payload to the provider. Every
callback below MUST catch ``BaseException`` internally and never raise; on internal failure
``llm_execution`` skips ``next_call()`` and returns a transport-valid synthetic refusal object.

A provider exception raised *by* ``next_call`` is re-raised. Hermes only fail-opens when the
callback itself raises before ``next_call``; once the provider has been invoked, the provider
error must stay visible. ``KeyboardInterrupt`` / ``SystemExit`` / ``GeneratorExit`` propagate.
"""

from __future__ import annotations

import importlib.machinery
import sys
from pathlib import Path

# Pytest collects this directory as a test package. Its name is not an identifier
# (hyphen), so pytest imports this file as the top-level module ``__init__`` and
# relative imports fail before any test starts. Give that import a package spec.
if __name__ == "__init__" and not __package__:
    _loader = __spec__.loader if __spec__ is not None else None
    _spec = importlib.machinery.ModuleSpec("eu_pii", _loader, origin=__file__, is_package=True)
    _spec.submodule_search_locations = [str(Path(__file__).resolve().parent)]
    __spec__ = _spec
    __package__ = "eu_pii"
    __path__ = list(_spec.submodule_search_locations)
    if "eu_pii" not in sys.modules:
        sys.modules["eu_pii"] = sys.modules[__name__]
    del _loader, _spec

import copy
import hashlib
import inspect
import json
import logging
import os
import threading
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from . import cli
from . import receipts as _receipts
from .gate import Decision, Policy, PrivacyGate, RouteLocalError, SessionVault, is_local_endpoint
from .onnx_ner import OnnxNerDetector, model_dir
from .receipts import ReceiptWriter, receipt_problems

__all__ = ["register"]

logger = logging.getLogger("eu_pii")

_SOURCE = "eu-pii"
_REDACTED = "[eu-pii]"
_MAX_DECISIONS = 256
_MAX_LEAF_DECISIONS = 512
_SCAN_KEYS = ("messages", "system", "input", "instructions")
_UNCAUGHT = (KeyboardInterrupt, SystemExit, GeneratorExit)
_VERDICT_RANK = {"allow": 0, "mask_and_forward": 1, "route_local": 2, "block": 3}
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
# A string under one of these keys may itself be JSON. ``json.dumps`` escapes
# non-ASCII as ``\uXXXX``, which hides Cyrillic from the NER unless we decode first.
_JSON_TEXT_KEYS = frozenset({"content", "arguments", "output", "text"})
_SYSTEM_ROLES = frozenset({"system", "developer"})
_SYSTEM_ROOT_KEYS = frozenset({"system", "instructions"})
_MESSAGE_LIST_KEYS = frozenset({"messages", "input"})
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

_STATE: "_Plugin | None" = None


def _rank(verdict: str) -> int:
    return _VERDICT_RANK.get(verdict, _VERDICT_RANK["block"])


def _propagate(exc: BaseException, *, forwarded: bool = False) -> bool:
    return forwarded or isinstance(exc, _UNCAUGHT)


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


def _tool_block_message(tool_name: str, rule_id: str) -> str:
    rule = " ".join(str(rule_id or "eu_pii.model_error.fail_closed").split())
    name = " ".join(str(tool_name or "tool").split()) or "tool"
    return f"eu-pii blocked tool {name} ({rule})."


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


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _decide_accepts_mint_vault(decide: Callable[..., Any]) -> bool:
    """True when ``decide`` can take ``mint_vault`` (the sibling gate adds it)."""
    try:
        parameters = inspect.signature(decide).parameters
    except (TypeError, ValueError):
        return False
    if "mint_vault" in parameters:
        return True
    return any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values())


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


def _profile_from_data_path(path: Path) -> str:
    """``.../profiles/<name>/plugin-data/...`` → ``<name>``, else ``""``."""
    parts = path.parts
    for index, part in enumerate(parts[:-2]):
        if part == "profiles" and parts[index + 2] == "plugin-data":
            name = parts[index + 1]
            if name and name not in {".", ".."}:
                return name
    return ""


def _active_profile() -> str:
    """Profile stamped on receipts: ``HERMES_PROFILE``, else the data-path name, else ``default``."""
    raw = os.environ.get("HERMES_PROFILE", "")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    try:
        data_path = Path(_receipts._default_data_dir())
    except Exception:
        return "default"
    return _profile_from_data_path(data_path) or "default"


def _assign(root: Any, path: tuple[Any, ...], value: str) -> None:
    cursor = root
    for key in path[:-1]:
        nxt = cursor[key]
        if isinstance(nxt, tuple):
            nxt = list(nxt)
            cursor[key] = nxt
        cursor = nxt
    cursor[path[-1]] = value


def _copy_with(root: Any, replacements: list[tuple[tuple[Any, ...], str]]) -> Any:
    copied = copy.deepcopy(root)
    for path, new in replacements:
        if path:
            _assign(copied, path, new)
    return copied


def _json_default(obj: Any) -> str:
    return type(obj).__name__


def _canonical(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        )
        return encoded.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError):
        return b""


def _tie_key(decision: Decision) -> tuple[int, str]:
    tiers = [span.tier for span in decision.spans]
    return (min(tiers) if tiers else 99, decision.rule_id or "")


def _combine(decisions: list[Decision], *, session_id: str) -> Decision:
    if not decisions:
        return Decision(verdict="allow", rule_id="", session_id=session_id)
    best = max(_rank(decision.verdict) for decision in decisions)
    winners = [decision for decision in decisions if _rank(decision.verdict) == best]
    winners.sort(key=_tie_key)
    winner = winners[0]
    classes: dict[str, int] = {}
    spans: list[Any] = []
    latency = 0.0
    model_rev = ""
    fail_closed = False
    for decision in decisions:
        latency += float(decision.latency_ms or 0.0)
        fail_closed = fail_closed or bool(decision.fail_closed)
        if decision.model_rev and not model_rev:
            model_rev = decision.model_rev
        for name, count in decision.entity_classes.items():
            if isinstance(name, str) and isinstance(count, int) and not isinstance(count, bool):
                classes[name] = classes.get(name, 0) + count
        spans.extend(decision.spans)
    return Decision(
        verdict="allow" if best == 0 else winner.verdict,
        rule_id="" if best == 0 else winner.rule_id,
        entity_classes=classes,
        spans=tuple(spans),
        masked_text=None,
        latency_ms=latency,
        session_id=session_id,
        model_rev=model_rev,
        fail_closed=fail_closed,
    )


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


class _Leaf:
    __slots__ = ("path", "text", "scanned", "decision")

    def __init__(self, path: tuple[Any, ...], text: str, scanned: str, decision: Decision) -> None:
        self.path = path
        self.text = text
        self.scanned = scanned
        self.decision = decision


class _DecisionCache:
    """Bounded LRU of in-flight decisions, keyed by ``api_request_id``.

    Values may hold the pristine request (so ``route_local`` can send it). The cache is the only
    place that request lives, and ``pop`` / ``clear`` / session eviction drop it.
    """

    def __init__(self, max_entries: int = _MAX_DECISIONS) -> None:
        self._max = max_entries
        self._lock = threading.Lock()
        self._items: OrderedDict[str, Decision] = OrderedDict()

    def put(self, key: str, decision: Decision) -> None:
        with self._lock:
            self._items[key] = decision
            self._items.move_to_end(key)
            while len(self._items) > self._max > 0:
                self._items.popitem(last=False)

    def pop(self, key: str) -> Decision | None:
        with self._lock:
            return self._items.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def drop_session(self, session_id: str) -> None:
        with self._lock:
            stale = [key for key, decision in self._items.items() if decision.session_id == session_id]
            for key in stale:
                self._items.pop(key, None)


class _LeafDecisionCache:
    """Per-session LRU of leaf decisions. A hit does not call ``gate.decide``.

    Placeholder numbers belong to one session, so the key is ``(session_id, sha256(text))``
    and the bucket is dropped with the session. ``512`` entries, oldest evicted first.
    ``fail_closed`` results are not stored: a timeout must be allowed to try again.
    """

    def __init__(self, max_entries: int = _MAX_LEAF_DECISIONS) -> None:
        self._max = max_entries
        self._lock = threading.Lock()
        self._sessions: dict[str, OrderedDict[str, Decision]] = {}

    def get(self, session_id: str, key: str) -> Decision | None:
        with self._lock:
            bucket = self._sessions.get(session_id)
            if bucket is None:
                return None
            decision = bucket.get(key)
            if decision is None:
                return None
            bucket.move_to_end(key)
            return decision

    def put(self, session_id: str, key: str, decision: Decision) -> None:
        if decision.fail_closed:
            return
        with self._lock:
            bucket = self._sessions.get(session_id)
            if bucket is None:
                bucket = OrderedDict()
                self._sessions[session_id] = bucket
            bucket[key] = decision
            bucket.move_to_end(key)
            while len(bucket) > self._max > 0:
                bucket.popitem(last=False)

    def drop_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


class _Plugin:
    def __init__(
        self,
        *,
        settings: dict[str, Any],
        gate: PrivacyGate,
        vault: SessionVault,
        receipts: ReceiptWriter,
    ) -> None:
        self.settings = settings
        self.gate = gate
        self.vault = vault
        self.receipts = receipts
        self.decisions = _DecisionCache()
        self.leaf_cache = _LeafDecisionCache()

    def _enabled(self) -> bool:
        return bool(self.settings.get("enabled_gate", True))

    def _allowlist(self) -> list[str]:
        raw = self.settings.get("rehydrate_allowlist_tools") or []
        return [str(item) for item in raw] if isinstance(raw, (list, tuple)) else []

    def _model_rev(self) -> str:
        detector = getattr(self.gate, "detector", None)
        rev = getattr(detector, "model_rev", "")
        try:
            if callable(rev):
                rev = rev()
        except Exception:
            return ""
        return rev if isinstance(rev, str) else ""

    def _failure(self, session_id: str, rule_id: str = "eu_pii.model_error.fail_closed") -> Decision:
        return Decision(
            verdict="block",
            rule_id=rule_id,
            entity_classes={},
            spans=(),
            masked_text=None,
            latency_ms=0.0,
            session_id=session_id or "",
            model_rev=self._model_rev(),
            fail_closed=True,
        )

    def _receipt(self, decision: Decision, payload: bytes, tool_name: str, *, force: bool = False) -> None:
        if decision.verdict == "allow" and not self.gate.log_allows and not force:
            return
        verdict = decision.verdict if decision.verdict in _VERDICT_RANK else "block"
        try:
            self.receipts.write(
                verdict=verdict,
                rule_id=str(decision.rule_id or ""),
                entity_classes=dict(decision.entity_classes),
                payload=payload if isinstance(payload, bytes) else b"",
                tool_name=str(tool_name or ""),
                model_rev=str(decision.model_rev or ""),
                policy_version=self.gate.policy.version_string,
                latency_ms=float(decision.latency_ms or 0.0),
            )
        except Exception:
            logger.warning("eu-pii receipt write failed (%s)", type(tool_name).__name__ if False else tool_name)

    def _receipt_aux_bypass(self, decision: Decision, payload: bytes, tool_name: str) -> None:
        """Write ``observed_aux_bypass`` when the receipt schema accepts it.

        The observer cannot block. A schema that only allows
        ``allow | mask_and_forward | route_local | block`` must not receive a fake ``block``.
        """
        if not _observed_aux_schema_ok():
            logger.warning(
                "eu-pii auxiliary bypass of %s was not written: receipts schema does not accept observed_aux_bypass",
                tool_name,
            )
            return
        try:
            self.receipts.write(
                verdict="observed_aux_bypass",
                rule_id=str(decision.rule_id or ""),
                entity_classes=dict(decision.entity_classes),
                payload=payload if isinstance(payload, bytes) else b"",
                tool_name=str(tool_name or ""),
                model_rev=str(decision.model_rev or ""),
                policy_version=self.gate.policy.version_string,
                latency_ms=float(decision.latency_ms or 0.0),
            )
        except Exception:
            logger.warning("eu-pii auxiliary receipt write failed")

    def _cleared(self, session_id: str, source: Decision) -> Decision:
        """Allow-receipt for a rehydrated allowlisted tool. The raw value was sent; nothing was masked."""
        return Decision(
            verdict="allow",
            rule_id="",
            entity_classes=dict(source.entity_classes),
            spans=(),
            masked_text=None,
            latency_ms=float(source.latency_ms or 0.0),
            session_id=session_id,
            model_rev=str(source.model_rev or ""),
            fail_closed=False,
        )

    def _scan_system_prompt(self) -> bool:
        return bool(self.settings.get("scan_system_prompt", False))

    def _call_decide(self, text: str, *, session_id: str, mint_vault: bool) -> Decision:
        kwargs: dict[str, Any] = {"session_id": session_id, "tool_name": ""}
        # The observer must not mint placeholders for text it only watches. Older gates
        # have no ``mint_vault`` parameter; passing it there would raise and fail closed.
        if mint_vault is False and _decide_accepts_mint_vault(self.gate.decide):
            kwargs["mint_vault"] = False
        return self.gate.decide(text, **kwargs)

    def _cached_decide(self, text: str, *, session_id: str, mint_vault: bool) -> Decision:
        key = _sha256_text(text)
        if mint_vault:
            cached = self.leaf_cache.get(session_id, key)
            if cached is not None:
                return cached
        decision = self._call_decide(text, session_id=session_id, mint_vault=mint_vault)
        if mint_vault:
            self.leaf_cache.put(session_id, key, decision)
        return decision

    def _decode_nested_json(
        self,
        node: Any,
        *,
        session_id: str,
        mint_vault: bool,
    ) -> tuple[Any, list[Decision]]:
        """Mask nested ``\\u`` JSON strings. Plain strings stay for the parent document scan.

        A diagnosis value on its own is not Art. 9 to this NER; the same letters inside
        the decoded object are. Nested documents are scanned on their own so their keys
        stay in view, then folded back as strings.
        """
        if isinstance(node, str):
            nested = _json_unicode_container(node)
            if nested is None:
                return node, []
            prepared, decisions = self._decode_nested_json(nested, session_id=session_id, mint_vault=mint_vault)
            try:
                encoded = json.dumps(prepared, ensure_ascii=False)
            except (TypeError, ValueError):
                return node, decisions
            decision = self._cached_decide(encoded, session_id=session_id, mint_vault=mint_vault)
            decisions.append(decision)
            replacement, changed = _masked_json_text(encoded, decision)
            if changed:
                return replacement, decisions
            return node, decisions
        if isinstance(node, list):
            decisions: list[Decision] = []
            rewritten: list[Any] = []
            for item in node:
                new_item, item_decisions = self._decode_nested_json(
                    item,
                    session_id=session_id,
                    mint_vault=mint_vault,
                )
                rewritten.append(new_item)
                decisions.extend(item_decisions)
            return rewritten, decisions
        if isinstance(node, dict):
            decisions = []
            rewritten_dict: dict[Any, Any] = {}
            for key, item in node.items():
                new_item, item_decisions = self._decode_nested_json(
                    item,
                    session_id=session_id,
                    mint_vault=mint_vault,
                )
                rewritten_dict[key] = new_item
                decisions.extend(item_decisions)
            return rewritten_dict, decisions
        return node, []

    def _leaf_from_json_unicode(
        self,
        path: tuple[Any, ...],
        text: str,
        scanned: str,
        *,
        session_id: str,
        mint_vault: bool,
    ) -> _Leaf | None:
        """One leaf for a ``\\u``-escaped JSON string, or ``None`` to scan ``scanned`` raw."""
        key = path[-1] if path else None
        if not isinstance(key, str) or key not in _JSON_TEXT_KEYS:
            return None
        parsed = _json_unicode_container(scanned)
        if parsed is None:
            return None
        # Distinct from the raw-text cache: an allow of the escaped ASCII must not
        # satisfy a later decoded scan of the same bytes.
        cache_key = "json:" + _sha256_text(scanned)
        if mint_vault:
            cached = self.leaf_cache.get(session_id, cache_key)
            if cached is not None:
                return _Leaf(path, text, scanned, cached)
        prepared, decisions = self._decode_nested_json(parsed, session_id=session_id, mint_vault=mint_vault)
        try:
            document = json.dumps(prepared, ensure_ascii=False)
        except (TypeError, ValueError):
            return None
        # One scan of the decoded document, not of each value. Isolated values drop
        # the key context the NER uses for Art. 9 (a bare diagnosis string is an allow).
        decision = self._cached_decide(document, session_id=session_id, mint_vault=mint_vault)
        decisions.append(decision)
        combined = _combine(decisions, session_id=session_id)
        replacement, changed = _masked_json_text(document, decision)
        if changed:
            combined.masked_text = replacement
        elif prepared != parsed:
            combined.masked_text = document
        else:
            combined.masked_text = text
        if mint_vault:
            self.leaf_cache.put(session_id, cache_key, combined)
        return _Leaf(path, text, scanned, combined)

    def _leaves(
        self,
        pairs: list[tuple[tuple[Any, ...], str]],
        *,
        session_id: str,
        rehydrate: bool,
        mint_vault: bool = True,
    ) -> list[_Leaf]:
        leaves: list[_Leaf] = []
        for path, text in pairs:
            scanned = self.vault.rehydrate(session_id, text) if rehydrate else text
            json_leaf = self._leaf_from_json_unicode(
                path,
                text,
                scanned,
                session_id=session_id,
                mint_vault=mint_vault,
            )
            if json_leaf is not None:
                leaves.append(json_leaf)
                continue
            decision = self._cached_decide(scanned, session_id=session_id, mint_vault=mint_vault)
            leaves.append(_Leaf(path, text, scanned, decision))
        return leaves

    def _llm_pairs(self, current: Mapping[str, Any]) -> list[tuple[tuple[Any, ...], str]]:
        scan_system = self._scan_system_prompt()
        pairs: list[tuple[tuple[Any, ...], str]] = []
        for key in _SCAN_KEYS:
            if key not in current:
                continue
            pairs.extend(_llm_text_leaves(current[key], (key,), scan_system_prompt=scan_system))
        return pairs

    def _judge_llm(self, current: Mapping[str, Any], session_id: str) -> tuple[list[_Leaf], Decision]:
        leaves = self._leaves(self._llm_pairs(current), session_id=session_id, rehydrate=False)
        return leaves, _combine([leaf.decision for leaf in leaves], session_id=session_id)

    def on_pre_tool_call(
        self,
        tool_name: str = "",
        args: dict[str, Any] | None = None,
        session_id: str = "",
        **_: Any,
    ) -> dict[str, Any] | None:
        """Scan string leaves of ``args``. Block wins over modify. Re-hydrate only allowlisted tools."""
        name = str(tool_name or "")
        try:
            if not self._enabled():
                return None
            payload = args if isinstance(args, dict) else {}
            session = str(session_id or "")
            allowlisted = name in self._allowlist()
            leaves = self._leaves(
                _walk_strings(payload),
                session_id=session,
                rehydrate=allowlisted,
            )
            combined = _combine([leaf.decision for leaf in leaves], session_id=session)
            will_block = bool(combined.fail_closed) or _rank(combined.verdict) >= _rank("route_local")
            rehydrated = allowlisted and any(leaf.scanned != leaf.text for leaf in leaves)
            # Allowlisted tools are not masked. A rehydrated leaf, or a scan that would have
            # masked, is an allow: the raw value is what actually leaves.
            if allowlisted and not will_block and (rehydrated or combined.verdict != "allow"):
                self._receipt(self._cleared(session, combined), _canonical(payload), f"tool:{name}", force=True)
            elif combined.verdict != "allow":
                receipt = combined
                if will_block and combined.verdict != "block":
                    # Tools cannot route local; the receipt records what actually happened.
                    receipt = replace(combined, verdict="block")
                self._receipt(receipt, _canonical(payload), f"tool:{name}")
            elif self.gate.log_allows:
                self._receipt(combined, _canonical(payload), f"tool:{name}")
            if will_block:
                return {"action": "block", "message": _tool_block_message(name, combined.rule_id)}
            replacements: list[tuple[tuple[Any, ...], str]] = []
            for leaf in leaves:
                if allowlisted:
                    # Allowlisted local tools receive the raw value. A cloud model must not be
                    # able to expand [CLASS_N] through any other tool.
                    if leaf.scanned != leaf.text:
                        replacements.append((leaf.path, leaf.scanned))
                    continue
                masked = leaf.decision.masked_text
                if leaf.decision.verdict == "mask_and_forward" and isinstance(masked, str) and masked != leaf.text:
                    replacements.append((leaf.path, masked))
            if not replacements:
                return None
            return {"action": "modify", "args": _copy_with(payload, replacements)}
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii pre_tool_call failed closed (%s)", type(exc).__name__)
            rule = "eu_pii.model_error.fail_closed"
            self._receipt(self._failure(str(session_id or ""), rule), b"", f"tool:{name}")
            return {"action": "block", "message": _tool_block_message(name, rule)}

    def _store_failure(self, request_id: str, session_id: str, api_mode: str | None, original: Any) -> None:
        decision = self._failure(session_id, "eu_pii.model_error.fail_closed")
        if isinstance(original, dict):
            decision.original_request = original
        # An empty id is the collision key. Execution re-judges instead of reading it.
        if request_id:
            self.decisions.put(request_id, decision)
        mode = api_mode or "chat_completions"
        self._receipt(decision, b"", f"llm:{mode}")

    def on_llm_request(
        self,
        request: dict[str, Any] | None = None,
        original_request: dict[str, Any] | None = None,
        api_request_id: str = "",
        session_id: str = "",
        api_mode: str = "",
        base_url: str = "",
        **_: Any,
    ) -> dict[str, Any] | None:
        """Evaluate outbound text. Store the decision; mask, or scrub on block / route_local.

        ``base_url`` is the primary endpoint Hermes is about to call. ``on_llm_execution``
        uses it to skip a local hop when that endpoint is already local. An empty
        ``api_request_id`` is not cached: concurrent calls would share the key ``""``.
        """
        del base_url  # execution reads the same kwarg Hermes passes to both middleware hooks
        request_id = str(api_request_id or "")
        session = str(session_id or "")
        mode = api_mode or "chat_completions"
        try:
            if not self._enabled():
                return None
            current = request if isinstance(request, dict) else {}
            original = original_request if isinstance(original_request, dict) else current
            leaves, combined = self._judge_llm(current, session)
            combined.original_request = original
            if request_id:
                self.decisions.put(request_id, combined)
            if combined.verdict == "allow":
                if self.gate.log_allows:
                    self._receipt(combined, _canonical(original), f"llm:{mode}")
                return None
            # route_local is receipted after the hop, so a failed hop is not logged as routed.
            if combined.verdict != "route_local":
                self._receipt(combined, _canonical(original), f"llm:{mode}")
            replacements: list[tuple[tuple[Any, ...], str]] = []
            for leaf in leaves:
                if leaf.decision.verdict == "allow" and not leaf.decision.fail_closed:
                    continue
                replacement = leaf.decision.masked_text
                if not isinstance(replacement, str):
                    replacement = _REDACTED
                if replacement != leaf.text:
                    replacements.append((leaf.path, replacement))
            scrubbed = _copy_with(current, replacements) if replacements else copy.deepcopy(current)
            return {"request": scrubbed, "source": _SOURCE, "reason": combined.rule_id}
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii llm_request failed closed (%s)", type(exc).__name__)
            original = original_request if isinstance(original_request, dict) else None
            self._store_failure(request_id, session, mode, original)
            return None

    def _route_local(
        self,
        decision: Decision,
        original_request: dict[str, Any] | None,
        mode: str,
        session_id: str,
    ) -> Any:
        rule = "eu_pii.route_local_unavailable.fail_closed"
        base = str(self.settings.get("local_base_url") or "").strip()
        model = str(self.settings.get("local_model") or "")
        try:
            timeout = float(self.settings.get("local_timeout_s") or 60)
        except (TypeError, ValueError):
            timeout = 60.0
        source = decision.original_request if isinstance(decision.original_request, dict) else original_request
        if not isinstance(source, dict):
            source = {}

        def _unavailable() -> Any:
            failure = self._failure(session_id, rule)
            self._receipt(failure, _canonical(source), f"llm:{mode}")
            return synthetic_refusal(mode, rule)

        if not base:
            return _unavailable()
        try:
            payload = _post_local_chat(source, base_url=base, model=model, timeout_s=timeout, mode=mode)
            response = _completion_for_mode(payload, mode)
        except RouteLocalError:
            return _unavailable()
        except Exception:
            logger.warning("eu-pii route_local failed closed")
            return _unavailable()
        self._receipt(decision, _canonical(source), f"llm:{mode}")
        return response

    def on_llm_execution(
        self,
        request: dict[str, Any] | None = None,
        original_request: dict[str, Any] | None = None,
        next_call: Callable[..., Any] | None = None,
        api_request_id: str = "",
        session_id: str = "",
        api_mode: str = "",
        base_url: str = "",
        **_: Any,
    ) -> Any:
        """Forward allow / mask once. Block refuses. ``route_local`` posts the pristine request.

        When Hermes's primary ``base_url`` is already local, ``route_local`` calls
        ``next_call(original_request)`` instead of opening a second local HTTP hop.
        An empty ``api_request_id`` is judged here: the request cache cannot key it.
        """
        forwarded = False
        mode = api_mode or "chat_completions"
        session = str(session_id or "")
        request_id = str(api_request_id or "")
        primary = base_url if isinstance(base_url, str) else ""
        try:
            if not self._enabled():
                forwarded = True
                return next_call(request) if callable(next_call) else synthetic_refusal(mode, "eu_pii.model_error.fail_closed")
            if not request_id:
                source = original_request if isinstance(original_request, dict) else None
                if source is None and isinstance(request, dict):
                    source = request
                if not isinstance(source, dict):
                    source = {}
                decision = self._judge_llm(source, session)[1]
                decision.original_request = source
            else:
                decision = self.decisions.pop(request_id)
                if decision is None:
                    missing = self._failure(session, "eu_pii.model_error.fail_closed")
                    self._receipt(missing, b"", f"llm:{mode}")
                    return synthetic_refusal(mode, missing.rule_id)
            if decision.verdict in {"allow", "mask_and_forward"} and not decision.fail_closed:
                forwarded = True
                if not callable(next_call):
                    raise RuntimeError("next_call missing")
                return next_call(request)
            if decision.verdict == "route_local" and is_local_endpoint(primary):
                # Flag before next_call so a provider exception stays a provider exception.
                forwarded = True
                if not callable(next_call):
                    raise RuntimeError("next_call missing")
                if isinstance(original_request, dict):
                    payload: Any = original_request
                elif isinstance(decision.original_request, dict):
                    payload = decision.original_request
                else:
                    payload = request
                result = next_call(payload)
                source = payload if isinstance(payload, dict) else {}
                self._receipt(decision, _canonical(source), f"llm:{mode}")
                return result
            if decision.verdict == "route_local":
                return self._route_local(decision, original_request, mode, session)
            rule = decision.rule_id or "eu_pii.model_error.fail_closed"
            return synthetic_refusal(mode, rule)
        except BaseException as exc:
            if _propagate(exc, forwarded=forwarded):
                raise
            logger.warning("eu-pii llm_execution failed closed (%s)", type(exc).__name__)
            rule = "eu_pii.model_error.fail_closed"
            self._receipt(self._failure(session, rule), b"", f"llm:{mode}")
            return synthetic_refusal(mode, rule)

    def on_transform_llm_output(
        self,
        response_text: str = "",
        session_id: str = "",
        **_: Any,
    ) -> str | None:
        """Re-hydrate ``[CLASS_N]`` in the final reply when ``rehydrate_responses`` is on."""
        try:
            if not self._enabled() or not self.settings.get("rehydrate_responses", True):
                return None
            if not isinstance(response_text, str):
                return None
            updated = self.vault.rehydrate(str(session_id or ""), response_text)
            if updated == response_text:
                return None
            return updated
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii transform_llm_output failed (%s)", type(exc).__name__)
            return None

    def on_pre_auxiliary_call(
        self,
        aux_task: str = "",
        session_id: str = "",
        base_url: str = "",
        request_messages: list[Any] | None = None,
        system_prompt: str = "",
        **_: Any,
    ) -> None:
        """Observer only. A non-local aux host that sees PII gets a receipt and a warning."""
        task = str(aux_task or "aux")
        try:
            if not self._enabled():
                return None
            if is_local_endpoint(base_url or ""):
                return None
            session = str(session_id or "")
            pairs = (
                _llm_text_leaves(request_messages, scan_system_prompt=self._scan_system_prompt())
                if request_messages is not None
                else []
            )
            if isinstance(system_prompt, str) and system_prompt:
                pairs.append((("system_prompt",), system_prompt))
            # Watch only. mint_vault=False (when the gate accepts it) so an aux preview
            # does not create SessionVault entries for text this hook cannot block.
            leaves = self._leaves(pairs, session_id=session, rehydrate=False, mint_vault=False)
            if not leaves:
                return None
            combined = _combine([leaf.decision for leaf in leaves], session_id=session)
            if combined.fail_closed:
                logger.warning(
                    "eu-pii could not scan auxiliary task %s (%s)",
                    task,
                    combined.rule_id,
                )
                return None
            if combined.verdict == "allow":
                return None
            texts = [leaf.text for leaf in leaves]
            self._receipt_aux_bypass(combined, _canonical(texts), f"aux:{task}")
            logger.warning(
                "eu-pii observed auxiliary bypass of %s (verdict=%s rule_id=%s)",
                task,
                combined.verdict,
                combined.rule_id,
            )
            return None
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii auxiliary observer failed (%s)", type(exc).__name__)
            return None

    def on_session_end(self, session_id: str = "", **_: Any) -> None:
        """Refresh the sliding TTL. Hermes fires this hook per turn on some gateway surfaces."""
        try:
            if self._enabled() and session_id:
                self.vault.rehydrate(str(session_id), "")
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii on_session_end failed (%s)", type(exc).__name__)

    def on_session_reset(self, session_id: str = "", **_: Any) -> None:
        self._evict(session_id)

    def on_session_delete(self, session_id: str = "", **_: Any) -> None:
        self._evict(session_id)

    def _evict(self, session_id: str) -> None:
        try:
            if not session_id:
                return
            session = str(session_id)
            self.vault.evict(session)
            self.decisions.drop_session(session)
            self.leaf_cache.drop_session(session)
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii session eviction failed (%s)", type(exc).__name__)

    def on_unload(self) -> None:
        try:
            self.vault.clear()
            self.decisions.clear()
            self.leaf_cache.clear()
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii unload failed (%s)", type(exc).__name__)

    def attach(self, ctx: Any) -> None:
        ctx.register_hook("pre_tool_call", self.on_pre_tool_call)
        ctx.register_middleware("llm_request", self.on_llm_request)
        ctx.register_middleware("llm_execution", self.on_llm_execution)
        # Holding the stream is only useful while replies are rehydrated. A disabled
        # gate, or rehydrate_responses=false, must leave token streaming alone.
        hold_stream = bool(self._enabled() and self.settings.get("rehydrate_responses", True))
        ctx.register_hook("transform_llm_output", self.on_transform_llm_output, hold_stream=hold_stream)
        ctx.register_hook("pre_auxiliary_call", self.on_pre_auxiliary_call)
        ctx.register_hook("on_session_end", self.on_session_end)
        ctx.register_hook("on_session_reset", self.on_session_reset)
        ctx.register_hook("on_session_delete", self.on_session_delete)
        ctx.register_cli_command(
            "eu-pii",
            help="EU PII privacy gate",
            setup_fn=cli.setup_cli,
            handler_fn=cli.handle_cli,
            description="Local EU PII and secret egress gate",
        )
        ctx.on_unload(self.on_unload)


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if value is None:
        return default
    return bool(value)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _settings_from_ctx(ctx: Any) -> dict[str, Any]:
    defaults = cli.SETTINGS_DEFAULTS

    def cfg(key: str, default: Any) -> Any:
        try:
            return ctx.get_config(key, default)
        except Exception:
            return default

    fail_mode = str(cfg("fail_mode", defaults["fail_mode"]) or defaults["fail_mode"])
    if fail_mode not in {"block", "route_local"}:
        fail_mode = "block"
    timeout = _as_int(cfg("ner_timeout_ms", defaults["ner_timeout_ms"]), int(defaults["ner_timeout_ms"]))
    if timeout <= 0:
        timeout = int(defaults["ner_timeout_ms"])
    local_timeout = _as_int(cfg("local_timeout_s", defaults["local_timeout_s"]), int(defaults["local_timeout_s"]))
    if local_timeout <= 0:
        local_timeout = int(defaults["local_timeout_s"])
    max_mb = _as_int(cfg("receipts_max_mb", defaults["receipts_max_mb"]), int(defaults["receipts_max_mb"]))
    return {
        "enabled_gate": _as_bool(cfg("enabled_gate", defaults["enabled_gate"]), True),
        "policy_path": str(cfg("policy_path", defaults["policy_path"]) or ""),
        "fail_mode": fail_mode,
        "model_preset": str(cfg("model_preset", defaults["model_preset"]) or defaults["model_preset"]),
        "ner_timeout_ms": timeout,
        "local_base_url": str(cfg("local_base_url", defaults["local_base_url"]) or ""),
        "local_model": str(cfg("local_model", defaults["local_model"]) or ""),
        "local_timeout_s": local_timeout,
        "scan_system_prompt": _as_bool(cfg("scan_system_prompt", False), False),
        "rehydrate_responses": _as_bool(cfg("rehydrate_responses", defaults["rehydrate_responses"]), True),
        "rehydrate_allowlist_tools": _as_str_list(cfg("rehydrate_allowlist_tools", [])),
        "receipts_max_mb": max_mb if max_mb > 0 else int(defaults["receipts_max_mb"]),
    }


class _UnloadedPolicy:
    """Stand-in so receipts still have a ``policy_version`` when the file could not be loaded."""

    version_string = "eu-pii-unloaded"


class _FailClosedGate:
    """Every scanned call blocks. Installed when ``register`` cannot load a policy."""

    def __init__(self) -> None:
        self.log_allows = False
        self.policy = _UnloadedPolicy()
        self.detector = None

    def decide(
        self,
        text: str,
        *,
        session_id: str = "",
        tool_name: str = "",
        model_rev: str = "",
    ) -> Decision:
        del text, tool_name
        return Decision(
            verdict="block",
            rule_id="eu_pii.model_error.fail_closed",
            entity_classes={},
            spans=(),
            masked_text=None,
            latency_ms=0.0,
            session_id=session_id or "",
            model_rev=model_rev if isinstance(model_rev, str) else "",
            fail_closed=True,
        )


def _observed_aux_schema_ok() -> bool:
    """True when ``receipt_problems`` accepts ``verdict="observed_aux_bypass"``."""
    sample = {
        "ts": "2026-01-01T00:00:00.000Z",
        "receipt_id": "rcpt_" + ("ab" * 14),
        "rule_id": "eu_pii.secret_key.detected",
        "verdict": "observed_aux_bypass",
        "entity_classes": {},
        "payload_sha256": "ab" * 32,
        "model_rev": "",
        "policy_version": "v",
        "profile": "",
        "tool_name": "aux:titling",
        "latency_ms": 0.0,
    }
    return receipt_problems(sample) == []


def _fallback_settings() -> dict[str, Any]:
    defaults = cli.SETTINGS_DEFAULTS
    return {
        "enabled_gate": True,
        "policy_path": "",
        "fail_mode": "block",
        "model_preset": defaults["model_preset"],
        "ner_timeout_ms": defaults["ner_timeout_ms"],
        "local_base_url": "",
        "local_model": "",
        "local_timeout_s": defaults["local_timeout_s"],
        "scan_system_prompt": False,
        "rehydrate_responses": False,
        "rehydrate_allowlist_tools": [],
        "receipts_max_mb": defaults["receipts_max_mb"],
    }


def _install_fail_closed(ctx: Any, settings: dict[str, Any]) -> None:
    """Register the hooks with a gate that blocks every scanned call. Never raises."""
    global _STATE
    armed = dict(settings)
    armed["enabled_gate"] = True
    try:
        cli.bind_settings(armed)
    except Exception:
        logger.warning("eu-pii could not bind settings")
    try:
        max_mb = int(armed.get("receipts_max_mb") or cli.SETTINGS_DEFAULTS["receipts_max_mb"])
    except (TypeError, ValueError):
        max_mb = int(cli.SETTINGS_DEFAULTS["receipts_max_mb"])
    receipts = ReceiptWriter(max_mb=max_mb, profile=_active_profile())
    plugin = _Plugin(settings=armed, gate=_FailClosedGate(), vault=SessionVault(), receipts=receipts)
    _STATE = plugin
    plugin.attach(ctx)


def register(ctx: Any) -> None:
    """Register eu-pii hooks, middleware, CLI subcommand and unload cleanup with *ctx*.

    Never raises. A bad ``policy_path`` logs a warning and installs a fail-closed gate so
    Hermes does not end up with no gate at all.
    """
    global _STATE
    try:
        settings = _settings_from_ctx(ctx)
        cli.bind_settings(settings)
        policy_path = str(settings.get("policy_path") or "").strip()
        try:
            policy = Policy.load(policy_path or None)
        except Exception as exc:
            logger.warning(
                "eu-pii policy %s failed to load (%s); scans will fail closed",
                policy_path or "(default)",
                type(exc).__name__,
            )
            _install_fail_closed(ctx, settings)
            return
        preset = settings["model_preset"]
        try:
            directory: Path = model_dir(preset)
        except Exception:
            logger.warning("eu-pii model preset %s is unknown; scans will fail closed", preset)
            directory = Path("/nonexistent/eu-pii-model")
            preset = "bardsai-v1"
        detector = OnnxNerDetector(directory, timeout_ms=int(settings["ner_timeout_ms"]), preset=preset)
        vault = SessionVault()
        gate = PrivacyGate(
            policy=policy,
            detector=detector,
            vault=vault,
            fail_mode=settings["fail_mode"],
        )
        receipts = ReceiptWriter(max_mb=settings["receipts_max_mb"], profile=_active_profile())
        plugin = _Plugin(settings=settings, gate=gate, vault=vault, receipts=receipts)
        _STATE = plugin
        plugin.attach(ctx)
    except Exception as exc:
        logger.warning("eu-pii register failed (%s); scans will fail closed", type(exc).__name__)
        if _STATE is None:
            try:
                _install_fail_closed(ctx, _fallback_settings())
            except Exception as inner:
                logger.warning("eu-pii fail-closed install failed (%s)", type(inner).__name__)
