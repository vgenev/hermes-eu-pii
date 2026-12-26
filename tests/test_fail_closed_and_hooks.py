"""Fail-closed wiring, hook/middleware paths, transport refusals, and CLI smoke."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import eu_pii
from eu_pii import cli, synthetic_refusal
from eu_pii.gate import Decision
from eu_pii.onnx_ner import PINNED_MODELS, OnnxNerDetector
from eu_pii.vocab import DetectedSpan

ART9 = (
    "Пациентът Иван Георгиев (ЕГН 8001010008), ул. Шипка 14, София — "
    "диагноза инсулинозависим захарен диабет."
)
CLEAN = "The weather in Lisbon is mild today."
EGN_QUERY = "мой ЕГН е 8001010008"
SECRET = "sk-live-wdXzk5n9XdFxSeEATaNWhWIcFr6Kzz"
RAW_IBAN = "BG80BNBG96611020345678"
def _payload_root() -> Path | None:
    """Hermes payload root (env HERMES_PAYLOAD, macOS app bundle, or $HERMES_HOME/hermes-agent)."""
    env = os.environ.get("HERMES_PAYLOAD", "").strip()
    candidates = [Path(env)] if env else []
    candidates += [
        Path("/Applications") / "Hermes Agent.app" / "Contents" / "Resources" / "agent-payload",
        Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "hermes-agent",
    ]
    for cand in candidates:
        if (cand / "hermes-agent" / "hermes_cli" / "plugin_host_wire.py").is_file():
            return cand
        if (cand / "hermes_cli" / "plugin_host_wire.py").is_file():
            return cand.parent
    return None
_FAIL_CLOSED = {
    "missing_model": "eu_pii.model_missing.fail_closed",
    "checksum": "eu_pii.model_checksum_mismatch.fail_closed",
    "timeout": "eu_pii.model_timeout.fail_closed",
    "runtime": "eu_pii.model_error.fail_closed",
    "route_local": "eu_pii.route_local_unavailable.fail_closed",
}

_TRANSPORT_VALIDATOR = """
import json
import sys

from agent.transports.anthropic import AnthropicTransport
from agent.transports.bedrock import BedrockTransport
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.transports.codex import ResponsesApiTransport
from hermes_cli.plugin_host_wire import decode

blob = json.load(open(sys.argv[1], encoding="utf-8"))
text = blob["text"]
tool = blob.get("tool")
transports = {
    "chat": ChatCompletionsTransport(),
    "anthropic": AnthropicTransport(),
    "codex": ResponsesApiTransport(),
    "bedrock": BedrockTransport(),
}
errors = []
for name, transport in transports.items():
    response = decode(blob[name])
    if transport.validate_response(response) is not True:
        errors.append(f"{name}: validate_response is not True ({type(response).__name__})")
        continue
    normalized = transport.normalize_response(response)
    if normalized.content != text:
        errors.append(f"{name}: content {normalized.content!r} != {text!r}")
    if not tool:
        continue
    calls = normalized.tool_calls or []
    if not calls or calls[0].name != tool:
        errors.append(f"{name}: tool_calls {calls!r}")
    if name == "codex" and normalized.finish_reason != "tool_calls":
        errors.append(f"{name}: finish_reason {normalized.finish_reason!r}")
if errors:
    print("\\n".join(errors), file=sys.stderr)
    sys.exit(1)
print("ok")
"""


class FakeCtx:
    """Hermes plugin context stand-in. ``get_config`` returns the stored value or the default."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})
        self.hooks: dict[str, Any] = {}
        self.hook_kwargs: dict[str, dict[str, Any]] = {}
        self.middleware: dict[str, Any] = {}
        self.cli_commands: dict[str, dict[str, Any]] = {}
        self.unloads: list[Any] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

    def register_hook(self, name: str, callback: Any, **kwargs: Any) -> None:
        self.hooks[name] = callback
        self.hook_kwargs[name] = kwargs

    def register_middleware(self, name: str, callback: Any, **kwargs: Any) -> None:
        self.middleware[name] = callback

    def register_cli_command(self, name: str, **kwargs: Any) -> None:
        self.cli_commands[name] = kwargs

    def on_unload(self, callback: Any) -> None:
        self.unloads.append(callback)


def _release(plugin: Any) -> None:
    try:
        plugin.on_unload()
    except Exception:
        pass
    detector = getattr(getattr(plugin, "gate", None), "detector", None)
    if detector is not None:
        detector._session = None
        detector._tokenizer = None
        detector._labels = None
    if eu_pii._STATE is plugin:
        eu_pii._STATE = None


@pytest.fixture
def boot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_dir: Path, request: pytest.FixtureRequest):
    """Register a fresh plugin whose receipts stay under ``tmp_path``."""
    data = tmp_path / "plugin-data"
    monkeypatch.setenv("EU_PII_MODEL_BASE", str(model_dir.parent))
    monkeypatch.setattr(eu_pii.receipts, "_default_data_dir", lambda: data)
    plugins: list[Any] = []

    def _make(config: dict[str, Any] | None = None) -> tuple[FakeCtx, Any]:
        ctx = FakeCtx(config)
        eu_pii.register(ctx)
        plugin = eu_pii._STATE
        assert plugin is not None
        assert plugin.receipts.path.is_relative_to(tmp_path.resolve())
        plugins.append(plugin)
        return ctx, plugin

    yield _make
    for plugin in plugins:
        _release(plugin)


def _need_model(has_model: bool) -> None:
    if not has_model:
        pytest.skip("bardsai-v1 artifacts are not on disk")


def _corrupt_tree(root: Path) -> Path:
    pinned = PINNED_MODELS["bardsai-v1"]
    for rel in pinned.files:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"not-a-real-model")
    return root


def _config_for(case: str) -> dict[str, Any]:
    if case == "timeout":
        return {"ner_timeout_ms": 1}
    if case == "route_local":
        return {
            "local_base_url": "http://127.0.0.1:9",
            "local_model": "eu-pii-test",
            "local_timeout_s": 2,
        }
    return {}


def _arm(case: str, plugin: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    detector = plugin.gate.detector
    if case == "missing_model":
        detector.model_dir = tmp_path / "missing-model"
        return "ping"
    if case == "checksum":
        detector.model_dir = _corrupt_tree(tmp_path / "corrupt-model")
        return "ping"
    if case == "runtime":
        def _explode(self: Any, text: str) -> list[Any]:
            raise RuntimeError("injected detector failure")

        monkeypatch.setattr(OnnxNerDetector, "detect", _explode)
        return "ping"
    if case == "timeout":
        assert detector.timeout_ms == 1
        return "alpha beta gamma delta. " * 120
    assert plugin.settings["local_base_url"] == "http://127.0.0.1:9"
    return ART9


def _llm(
    ctx: FakeCtx,
    *,
    text: str,
    session_id: str,
    request_id: str,
    api_mode: str = "chat_completions",
    request: dict[str, Any] | None = None,
    base_url: str = "",
) -> tuple[Any, list[Any], Any]:
    request = dict(request) if request is not None else {"messages": [{"role": "user", "content": text}]}
    seen: list[Any] = []

    def next_call(payload: Any) -> dict[str, bool]:
        seen.append(payload)
        return {"forwarded": True}

    rewritten = ctx.middleware["llm_request"](
        request=request,
        original_request=dict(request),
        api_request_id=request_id,
        session_id=session_id,
        api_mode=api_mode,
        base_url=base_url,
    )
    result = ctx.middleware["llm_execution"](
        request=rewritten["request"] if isinstance(rewritten, dict) and "request" in rewritten else request,
        original_request=request,
        next_call=next_call,
        api_request_id=request_id,
        session_id=session_id,
        api_mode=api_mode,
        base_url=base_url,
    )
    return rewritten, seen, result


def test_register_installs_callbacks(boot) -> None:
    ctx, _plugin = boot()
    assert set(ctx.hooks) == {
        "pre_tool_call",
        "transform_llm_output",
        "pre_auxiliary_call",
        "on_session_end",
        "on_session_reset",
        "on_session_delete",
    }
    assert set(ctx.middleware) == {"llm_request", "llm_execution"}
    assert "eu-pii" in ctx.cli_commands
    command = ctx.cli_commands["eu-pii"]
    assert command["setup_fn"] is cli.setup_cli
    assert command["handler_fn"] is cli.handle_cli
    assert ctx.unloads
    assert ctx.hook_kwargs["transform_llm_output"]["hold_stream"] is True


@pytest.mark.parametrize("case", ["missing_model", "checksum", "timeout", "runtime", "route_local"])
def test_fail_closed_blocks_tool_and_llm(
    case: str,
    boot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_model: bool,
) -> None:
    if case in {"timeout", "route_local"}:
        _need_model(has_model)
    rule = _FAIL_CLOSED[case]
    ctx, plugin = boot(_config_for(case))
    text = _arm(case, plugin, tmp_path, monkeypatch)
    blocked = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": text},
        session_id=f"tool-{case}",
    )
    assert blocked["action"] == "block"
    assert isinstance(blocked["message"], str) and blocked["message"]

    _rewritten, seen, result = _llm(
        ctx,
        text=text,
        session_id=f"llm-{case}",
        request_id=f"req-{case}",
    )
    assert seen == []
    assert rule in result.choices[0].message.content
    rules = [row["rule_id"] for row in plugin.receipts.read()]
    assert rule in rules
    assert plugin.receipts.path.is_file()


def test_allow_passes_clean_text_and_tool_args(boot, has_model: bool) -> None:
    _need_model(has_model)
    ctx, _plugin = boot()
    assert ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": CLEAN},
        session_id="allow",
    ) is None
    rewritten, seen, result = _llm(ctx, text=CLEAN, session_id="allow", request_id="allow-1")
    assert rewritten is None
    assert len(seen) == 1
    assert result == {"forwarded": True}


def test_mask_egn_in_tool_args_and_llm_request(boot, has_model: bool) -> None:
    _need_model(has_model)
    ctx, plugin = boot()
    modified = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": EGN_QUERY},
        session_id="s1",
    )
    assert modified == {"action": "modify", "args": {"query": "мой ЕГН е [EGN_1]"}}

    rewritten, seen, result = _llm(ctx, text=EGN_QUERY, session_id="s1", request_id="mask-1")
    assert rewritten["source"] == "eu-pii"
    assert rewritten["reason"] == "eu_pii.bg_egn.detected"
    masked = rewritten["request"]["messages"][0]["content"]
    assert "8001010008" not in masked
    assert "[EGN_1]" in masked
    assert len(seen) == 1
    assert result == {"forwarded": True}
    rows = plugin.receipts.read()
    assert rows
    assert {row["verdict"] for row in rows} == {"mask_and_forward"}
    assert any(row["rule_id"] == "eu_pii.bg_egn.detected" for row in rows)


def _seed_iban(plugin: Any, session_id: str = "s-iban") -> str:
    token = plugin.vault.get_or_mint(session_id, "IBAN", RAW_IBAN)
    assert token == "[IBAN_1]"
    return token


def _silence_ner(plugin: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plugin.gate.detector, "detect", lambda _text: [])


def test_placeholder_is_not_expanded_for_ordinary_tools(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    token = _seed_iban(plugin)
    result = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": token},
        session_id="s-iban",
    )
    assert result is None or result.get("args", {}).get("query") == token
    assert RAW_IBAN not in json.dumps(result, ensure_ascii=False)


def test_allowlisted_tool_receives_rehydrated_iban(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot({"rehydrate_allowlist_tools": ["web_search"]})
    _silence_ner(plugin, monkeypatch)
    token = _seed_iban(plugin)
    result = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": token},
        session_id="s-iban",
    )
    assert result == {"action": "modify", "args": {"query": RAW_IBAN}}
    rows = plugin.receipts.read()
    assert [row["verdict"] for row in rows] == ["allow"]
    assert rows[0]["tool_name"] == "tool:web_search"
    assert rows[0]["rule_id"] == ""
    blob = plugin.receipts.path.read_text(encoding="utf-8")
    assert "mask_and_forward" not in blob
    assert RAW_IBAN not in blob


def test_middleware_swallows_gate_exception(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()

    def _explode(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("gate exploded")

    monkeypatch.setattr(plugin.gate, "decide", _explode)
    rewritten, seen, result = _llm(ctx, text="hello", session_id="boom", request_id="boom-1")
    assert rewritten is None or isinstance(rewritten, dict)
    assert seen == []
    assert "eu_pii.model_error.fail_closed" in result.choices[0].message.content


def test_transform_llm_output_rehydrates_when_enabled(boot) -> None:
    ctx, plugin = boot()
    assert plugin.settings["rehydrate_responses"] is True
    person = plugin.vault.get_or_mint("s1", "PERSON", "Иван Георгиев")
    egn = plugin.vault.get_or_mint("s1", "EGN", "8001010008")
    assert person == "[PERSON_1]"
    assert egn == "[EGN_1]"
    hook = ctx.hooks["transform_llm_output"]
    source = f"Здравей {person}, ЕГН {egn}."
    assert hook(response_text=source, session_id="s1") == "Здравей Иван Георгиев, ЕГН 8001010008."
    assert hook(response_text="nothing to restore", session_id="s1") is None
    plugin.settings["rehydrate_responses"] = False
    assert hook(response_text=source, session_id="s1") is None


def test_block_receipt_has_secret_rule_and_no_raw_secret(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    # A separate session: a leaf first seen in a tool call is history for a later
    # llm_request on the SAME session and would be masked instead of blocked.
    blocked = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": f"paste {SECRET}"},
        session_id="secret-hook",
    )
    assert blocked["action"] == "block"
    _rewritten, seen, result = _llm(ctx, text=f"paste {SECRET}", session_id="secret", request_id="secret-1")
    assert seen == []
    assert "eu_pii.secret_key.detected" in result.choices[0].message.content
    path = plugin.receipts.path
    assert path.is_file()
    blob = path.read_bytes()
    text = blob.decode("utf-8")
    assert "eu_pii.secret_key.detected" in text
    assert SECRET.encode("utf-8") not in blob
    assert SECRET not in text


def _hermes_python() -> Path | None:
    root = _payload_root()
    if root is None:
        return None
    found = sorted(root.glob("tools/python-*/bin/python3"))
    return found[-1] if found else None


def _plugin_host_wire() -> Any | None:
    root = _payload_root()
    if root is None:
        return None
    path = root / "hermes-agent" / "hermes_cli" / "plugin_host_wire.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("eu_pii_plugin_host_wire", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_wire_transports(
    tmp_path: Path,
    text: str,
    responses: dict[str, Any],
    *,
    tool: str | None = None,
) -> None:
    """``decode(encode(response))`` must validate and normalize on the real Hermes transports."""
    wire = _plugin_host_wire()
    python = _hermes_python()
    if wire is None or python is None:
        pytest.skip("Hermes agent python is not installed")
    restored = {name: wire.decode(wire.encode(response)) for name, response in responses.items()}
    assert restored["chat"].choices[0].message.content == text
    assert restored["anthropic"].content[0].text == text
    assert restored["codex"].output_text == text
    assert restored["bedrock"]["output"]["message"]["content"][0]["text"] == text
    blob = tmp_path / "wire-responses.json"
    payload: dict[str, Any] = {"text": text, **{name: wire.encode(response) for name, response in responses.items()}}
    if tool:
        payload["tool"] = tool
    blob.write_text(json.dumps(payload), encoding="utf-8")
    script = tmp_path / "validate_responses.py"
    script.write_text(_TRANSPORT_VALIDATOR, encoding="utf-8")
    root = _payload_root()
    assert root is not None
    sites = (
        sorted(root.glob("venv/lib/python*/site-packages"))
        or sorted(root.glob("hermes-agent/.venv/lib/python*/site-packages"))
        or sorted(root.glob("tools/python-*/lib/python*/site-packages"))
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(root / "hermes-agent"), *[str(p) for p in sites]])
    proc = subprocess.run(
        [str(python), str(script), str(blob)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (proc.stderr or proc.stdout)[-4000:]


def test_synthetic_refusals_validate_on_hermes_transports(tmp_path: Path) -> None:
    rule = "eu_pii.model_error.fail_closed"
    chat = synthetic_refusal("chat_completions", rule)
    anthropic = synthetic_refusal("anthropic_messages", rule)
    codex = synthetic_refusal("codex_responses", rule)
    bedrock = synthetic_refusal("bedrock_converse", rule)
    text = chat.choices[0].message.content
    assert text == f"eu-pii blocked this request ({rule})."
    assert chat.usage is None and chat.model == "eu-pii"
    assert chat.choices[0].index == 0
    assert chat.choices[0].finish_reason == "stop"
    message = chat.choices[0].message
    assert message.role == "assistant" and message.content == text
    assert message.tool_calls is None and message.refusal is None
    assert anthropic.stop_reason == "end_turn"
    assert anthropic.stop_sequence is None and anthropic.usage is None and anthropic.model == "eu-pii"
    assert anthropic.content[0].type == "text" and anthropic.content[0].text == text
    item = codex.output[0]
    assert codex.status == "completed" and codex.output_text == text
    assert codex.incomplete_details is None and codex.error is None
    assert item.type == "message" and item.role == "assistant" and item.status == "completed"
    assert item.content[0].type == "output_text" and item.content[0].text == text
    assert bedrock == {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
    }
    _assert_wire_transports(
        tmp_path,
        text,
        {"chat": chat, "anthropic": anthropic, "codex": codex, "bedrock": bedrock},
    )


def test_cli_status_json_and_test_writes_no_receipts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "hermes"
    monkeypatch.delenv("EU_PII_MODEL_BASE", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    cli.bind_settings(None)
    assert cli.main(["status", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)
    assert cli.main(["test", "--text", ART9]) == 0
    assert list(home.rglob("receipts.jsonl")) == []


_CALL_ID = "call_aBcDeFgHiJkLmNoPqRsTuVwX"
_TOOLU_ID = "toolu_01A09q90qw90lq917835lq9"
_FC_ID = "fc_67c9a8b123456789abcdef01"
_PROTOCOL_NEEDLES = (_CALL_ID, _TOOLU_ID, _FC_ID, "msg_", "resp_", "rs_", "ws_")


def test_tool_loop_protocol_ids_pass_and_arguments_are_scanned(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    scanned: list[str] = []

    def _detect(text: str) -> list[DetectedSpan]:
        scanned.append(text)
        if any(needle in text for needle in _PROTOCOL_NEEDLES):
            return [DetectedSpan(0, len(text), "AUTH_SECRET", 0.97, 2)]
        return []

    monkeypatch.setattr(plugin.gate.detector, "detect", _detect)
    request = {
        "previous_response_id": "resp_67c9a8b123456789abcdef01",
        "messages": [
            {"role": "user", "id": "msg_01ABCDEFGHijKLMNOPQRSTU", "content": CLEAN},
            {
                "role": "assistant",
                "content": CLEAN,
                "item_id": "rs_1234567890abcdef",
                "response_item_id": "ws_1234567890abcdef",
                "tool_calls": [
                    {
                        "id": _CALL_ID,
                        "call_id": _FC_ID,
                        "type": "function",
                        "function": {"name": "lookup", "arguments": json.dumps({"q": CLEAN})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": _CALL_ID, "content": CLEAN},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": _TOOLU_ID, "name": "lookup", "input": {"q": CLEAN}},
                    {"type": "text", "text": CLEAN},
                ],
            },
        ],
    }
    rewritten, seen, result = _llm(
        ctx,
        text=CLEAN,
        session_id="ids",
        request_id="ids-1",
        request=request,
    )
    assert rewritten is None
    assert len(seen) == 1
    assert result == {"forwarded": True}
    forwarded = json.dumps(seen[0])
    assert _CALL_ID in forwarded and _TOOLU_ID in forwarded and _FC_ID in forwarded
    assert scanned
    assert not any(any(needle in text for needle in _PROTOCOL_NEEDLES) for text in scanned)

    egn_request = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": _CALL_ID,
                        "type": "function",
                        "function": {"name": "lookup", "arguments": json.dumps({"q": EGN_QUERY})},
                    }
                ],
            }
        ]
    }
    rewritten, seen, result = _llm(
        ctx,
        text=EGN_QUERY,
        session_id="ids",
        request_id="ids-egn",
        request=egn_request,
    )
    assert rewritten["source"] == "eu-pii"
    assert "8001010008" not in json.dumps(rewritten["request"])
    assert len(seen) == 1
    assert result == {"forwarded": True}


def test_tuple_and_odd_tool_args_do_not_raise(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    modified = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"q": ("мой ЕГН е 8001010008",), "nested": [{"q": ("8001010008",)}]},
        session_id="tup",
    )
    assert modified["action"] == "modify"
    assert modified["args"]["q"] == ["мой ЕГН е [EGN_1]"]
    assert "8001010008" not in json.dumps(modified["args"])
    assert ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"q": (CLEAN,), "raw": b"\x00\x01", "n": None, "bag": {CLEAN}, "items": [b"abc", CLEAN]},
        session_id="tup-clean",
    ) is None


def _policy_with_log_allows(tmp_path: Path) -> Path:
    source = Path(__file__).resolve().parents[1] / "policy.example.yaml"
    text = source.read_text(encoding="utf-8").replace("log_allows: false", "log_allows: true", 1)
    dest = tmp_path / "policy-log-allows.yaml"
    dest.write_text(text, encoding="utf-8")
    return dest


def test_log_allows_writes_allow_receipts(boot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    assert plugin.gate.log_allows is False
    assert ctx.hooks["pre_tool_call"](tool_name="web_search", args={"query": CLEAN}, session_id="quiet") is None
    rewritten, seen, _result = _llm(ctx, text=CLEAN, session_id="quiet", request_id="quiet-1")
    assert rewritten is None and len(seen) == 1
    assert plugin.receipts.read() == []

    ctx, plugin = boot({"policy_path": str(_policy_with_log_allows(tmp_path))})
    _silence_ner(plugin, monkeypatch)
    assert plugin.gate.log_allows is True
    assert ctx.hooks["pre_tool_call"](tool_name="web_search", args={"query": CLEAN}, session_id="loud") is None
    rewritten, seen, _result = _llm(ctx, text=CLEAN, session_id="loud", request_id="loud-1")
    assert rewritten is None and len(seen) == 1
    rows = plugin.receipts.read()
    assert {row["verdict"] for row in rows} == {"allow"}
    assert {row["rule_id"] for row in rows} == {""}
    assert {row["tool_name"] for row in rows} == {"tool:web_search", "llm:chat_completions"}


def test_auxiliary_bypass_is_not_recorded_as_block(boot, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("WARNING")
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    ctx.hooks["pre_auxiliary_call"](
        aux_task="titling",
        session_id="aux",
        base_url="https://api.openai.com/v1",
        request_messages=[{"role": "user", "content": f"paste {SECRET}"}],
        system_prompt="",
    )
    rows = plugin.receipts.read()
    aux = [row for row in rows if row.get("tool_name") == "aux:titling"]
    if aux:
        from eu_pii.receipts import receipt_problems

        assert aux[0]["verdict"] == "observed_aux_bypass"
        assert receipt_problems(aux[0]) == []
    else:
        assert "observed_aux_bypass" in caplog.text
        assert all(row.get("verdict") != "block" for row in rows)
    if plugin.receipts.path.is_file():
        assert SECRET not in plugin.receipts.path.read_text(encoding="utf-8")


def test_bad_policy_path_fails_closed_without_raising(boot, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("WARNING")
    ctx, plugin = boot({"policy_path": str(tmp_path / "missing-policy.yaml")})
    assert "fail closed" in caplog.text
    blocked = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": CLEAN},
        session_id="bad-policy",
    )
    assert blocked["action"] == "block"
    assert "eu_pii.model_error.fail_closed" in blocked["message"]
    _rewritten, seen, result = _llm(ctx, text=CLEAN, session_id="bad-policy", request_id="bad-policy")
    assert seen == []
    assert "eu_pii.model_error.fail_closed" in result.choices[0].message.content
    assert "eu_pii.model_error.fail_closed" in {row["rule_id"] for row in plugin.receipts.read()}


_LOCAL_OK = {
    "id": "chatcmpl-local",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "local-ok",
                "tool_calls": [
                    {
                        "id": "call_local_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"q\":\"local\"}"},
                    }
                ],
            },
        }
    ],
    "usage": None,
    "model": "eu-pii-test",
}


class _CaptureHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length)
        self.server.captured.append({"path": self.path, "body": json.loads(raw)})  # type: ignore[attr-defined]
        payload = json.dumps(_LOCAL_OK).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        return


def test_route_local_keeps_system_and_matches_api_mode(boot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
    server.captured = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        ctx, plugin = boot(
            {
                "local_base_url": f"http://127.0.0.1:{port}/v1",
                "local_model": "eu-pii-test",
                "local_timeout_s": 5,
            }
        )

        def _always_route(
            text: str,
            *,
            session_id: str = "",
            tool_name: str = "",
            model_rev: str = "",
        ) -> Decision:
            del text, tool_name, model_rev
            return Decision(
                verdict="route_local",
                rule_id="eu_pii.art9_health.detected",
                session_id=session_id,
                masked_text="[eu-pii]",
                fail_closed=False,
            )

        monkeypatch.setattr(plugin.gate, "decide", _always_route)
        requests = {
            "chat_completions": {
                "messages": [{"role": "user", "content": "hello from chat"}],
                "system": "chat-system-marker",
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
            },
            "anthropic_messages": {
                "system": "anthropic-system-marker",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "hello from anthropic"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "using lookup"},
                            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "a"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "found"}],
                    },
                ],
                "tools": [{"name": "lookup"}],
            },
            "codex_responses": {
                "instructions": "codex-instructions-marker",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hello from codex"}],
                    },
                    {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":\"a\"}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": "found"},
                ],
                "tools": [{"type": "function", "name": "lookup"}],
            },
            "bedrock_converse": {
                "system": [{"text": "bedrock-system-marker"}],
                "messages": [
                    {"role": "user", "content": [{"text": "hello from bedrock"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"text": "using lookup"},
                            {"toolUse": {"toolUseId": "tu_1", "name": "lookup", "input": {"q": "a"}}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "toolResult": {
                                    "toolUseId": "tu_1",
                                    "content": [{"text": "found"}, {"json": {"ok": True}}],
                                }
                            }
                        ],
                    },
                ],
                "toolConfig": {
                    "tools": [
                        {
                            "toolSpec": {
                                "name": "lookup",
                                "description": "Look up",
                                "inputSchema": {"json": {"type": "object"}},
                            }
                        },
                        {"cachePoint": {"type": "default"}},
                    ]
                },
            },
        }
        results: dict[str, Any] = {}
        for mode, request in requests.items():
            _rewritten, seen, result = _llm(
                ctx,
                text="hello",
                session_id=f"local-{mode}",
                request_id=f"local-{mode}",
                api_mode=mode,
                request=request,
            )
            assert seen == [], mode
            results[mode] = result
        bodies = [item["body"] for item in server.captured]
        paths = [item["path"] for item in server.captured]
        assert len(bodies) == 4
        assert all(path.endswith("/chat/completions") for path in paths)
        for body, marker in zip(
            bodies,
            (
                "chat-system-marker",
                "anthropic-system-marker",
                "codex-instructions-marker",
                "bedrock-system-marker",
            ),
        ):
            assert set(body) <= {"model", "stream", "messages", "tools"}
            assert body["stream"] is False
            assert body["messages"][0] == {"role": "system", "content": marker}
            assert "system" not in body and "instructions" not in body
        assert bodies[0]["messages"][1] == {"role": "user", "content": "hello from chat"}
        assert bodies[0]["tools"] == [{"type": "function", "function": {"name": "lookup"}}]
        anthropic_body = bodies[1]["messages"]
        assert {"type": "text", "text": "hello from anthropic"} in anthropic_body[1]["content"]
        assert anthropic_body[2]["tool_calls"][0]["function"]["name"] == "lookup"
        assert anthropic_body[2]["tool_calls"][0]["id"] == "toolu_1"
        assert anthropic_body[3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "found"}
        assert bodies[1]["tools"] == [{"type": "function", "function": {"name": "lookup"}}]
        codex_body = bodies[2]["messages"]
        assert {"type": "text", "text": "hello from codex"} in codex_body[1]["content"]
        assert codex_body[2]["tool_calls"][0]["id"] == "call_1"
        assert codex_body[2]["tool_calls"][0]["function"]["arguments"] == "{\"q\":\"a\"}"
        assert codex_body[3] == {"role": "tool", "tool_call_id": "call_1", "content": "found"}
        assert bodies[2]["tools"] == [{"type": "function", "function": {"name": "lookup"}}]
        bedrock_body = bodies[3]["messages"]
        assert {"type": "text", "text": "hello from bedrock"} in bedrock_body[1]["content"]
        assert bedrock_body[2]["tool_calls"][0]["id"] == "tu_1"
        assert bedrock_body[3]["role"] == "tool" and bedrock_body[3]["tool_call_id"] == "tu_1"
        assert "found" in bedrock_body[3]["content"]
        assert bodies[3]["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up",
                    "parameters": {"type": "object"},
                },
            }
        ]

        chat = results["chat_completions"]
        anthropic = results["anthropic_messages"]
        codex = results["codex_responses"]
        bedrock = results["bedrock_converse"]
        assert chat.choices[0].message.content == "local-ok"
        assert chat.choices[0].message.tool_calls[0].function.name == "lookup"
        assert anthropic.content[0].type == "text" and anthropic.content[0].text == "local-ok"
        assert anthropic.content[1].type == "tool_use" and anthropic.content[1].name == "lookup"
        assert anthropic.stop_reason == "end_turn"
        assert codex.status == "completed" and codex.output_text == "local-ok"
        assert codex.output[0].content[0].type == "output_text"
        function_call = codex.output[1]
        assert function_call.type == "function_call" and function_call.status == "completed"
        assert function_call.call_id == "call_local_1" and function_call.name == "lookup"
        assert function_call.arguments == "{\"q\":\"local\"}"
        assert bedrock["output"]["message"]["content"][0]["text"] == "local-ok"
        assert bedrock["output"]["message"]["content"][1]["toolUse"]["name"] == "lookup"
        assert bedrock["stopReason"] == "end_turn"
        _assert_wire_transports(
            tmp_path,
            "local-ok",
            {"chat": chat, "anthropic": anthropic, "codex": codex, "bedrock": bedrock},
            tool="lookup",
        )
    finally:
        server.shutdown()
        server.server_close()


def test_provider_text_fields_are_scanned_and_id_shaped_user_text_is_not(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)

    thinking = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"plan {SECRET}", "signature": "opaque-signature"},
                    {"type": "text", "text": CLEAN},
                ],
            }
        ]
    }
    _rewritten, seen, result = _llm(
        ctx,
        text=CLEAN,
        session_id="think",
        request_id="think",
        api_mode="anthropic_messages",
        request=thinking,
    )
    assert seen == []
    assert "eu_pii.secret_key.detected" in result.content[0].text

    for key in ("reasoning_content", "reasoning"):
        _rewritten, seen, result = _llm(
            ctx,
            text=CLEAN,
            session_id=f"reason-{key}",
            request_id=f"reason-{key}",
            request={"messages": [{"role": "assistant", "content": CLEAN, key: SECRET}]},
        )
        assert seen == [], key
        assert "eu_pii.secret_key.detected" in result.choices[0].message.content

    opaque = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": CLEAN,
                        "signature": SECRET,
                        "encrypted_content": SECRET,
                    }
                ],
            }
        ]
    }
    rewritten, seen, result = _llm(
        ctx,
        text=CLEAN,
        session_id="opaque",
        request_id="opaque",
        api_mode="anthropic_messages",
        request=opaque,
    )
    assert rewritten is None
    assert len(seen) == 1
    assert result == {"forwarded": True}

    bedrock = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "tooluse_abc",
                            "content": [
                                {"json": {"patient": EGN_QUERY}},
                                {"json": "8001010008"},
                            ],
                        }
                    }
                ],
            }
        ]
    }
    rewritten, seen, result = _llm(
        ctx,
        text=EGN_QUERY,
        session_id="bedrock-json",
        request_id="bedrock-json",
        api_mode="bedrock_converse",
        request=bedrock,
    )
    blob = json.dumps(rewritten["request"], ensure_ascii=False)
    assert "8001010008" not in blob
    assert "[EGN_1]" in blob
    assert len(seen) == 1
    assert result == {"forwarded": True}

    for text in ("ws_8001010008", "call_ 8001010008"):
        rewritten, seen, result = _llm(
            ctx,
            text=text,
            session_id=f"user-{text.split()[0]}",
            request_id=f"user-{text.split()[0]}",
            request={"messages": [{"role": "user", "content": text}]},
        )
        blob = json.dumps(rewritten["request"], ensure_ascii=False)
        assert "8001010008" not in blob, text
        assert "[EGN_1]" in blob
        assert len(seen) == 1
        assert result == {"forwarded": True}


def _llm_rows(plugin: Any) -> list[dict[str, Any]]:
    return [row for row in plugin.receipts.read() if str(row.get("tool_name", "")).startswith("llm:")]


def test_fail_mode_route_local_missing_model_uses_reachable_local(boot, tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
    server.captured = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        ctx, plugin = boot(
            {
                "fail_mode": "route_local",
                "local_base_url": f"http://127.0.0.1:{port}/v1",
                "local_model": "eu-pii-test",
                "local_timeout_s": 5,
            }
        )
        assert plugin.gate.fail_mode == "route_local"
        plugin.gate.detector.model_dir = tmp_path / "missing-model"
        _rewritten, seen, result = _llm(
            ctx,
            text=EGN_QUERY,
            session_id="route-up",
            request_id="route-up",
        )
        assert seen == []
        assert result.choices[0].message.content == "local-ok"
        assert server.captured  # type: ignore[attr-defined]
        posted = json.dumps(server.captured[0]["body"], ensure_ascii=False)  # type: ignore[attr-defined]
        assert "8001010008" in posted
        rows = _llm_rows(plugin)
        assert len(rows) == 1
        assert rows[0]["verdict"] == "route_local"
        assert rows[0]["rule_id"] == "eu_pii.model_missing.fail_closed"
    finally:
        server.shutdown()
        server.server_close()


def test_fail_mode_route_local_missing_model_blocks_when_local_is_dead(boot, tmp_path: Path) -> None:
    ctx, plugin = boot(
        {
            "fail_mode": "route_local",
            "local_base_url": "http://127.0.0.1:9",
            "local_model": "eu-pii-test",
            "local_timeout_s": 2,
        }
    )
    assert plugin.gate.fail_mode == "route_local"
    plugin.gate.detector.model_dir = tmp_path / "missing-model"
    _rewritten, seen, result = _llm(
        ctx,
        text=EGN_QUERY,
        session_id="route-down",
        request_id="route-down",
    )
    assert seen == []
    assert "eu_pii.route_local_unavailable.fail_closed" in result.choices[0].message.content
    rows = _llm_rows(plugin)
    assert rows
    assert {row["verdict"] for row in rows} == {"block"}
    assert {row["rule_id"] for row in rows} == {"eu_pii.route_local_unavailable.fail_closed"}


def test_protocol_id_key_with_real_value_is_still_scanned(boot) -> None:
    """A tool payload key named ``id`` is skipped only when its value is a protocol id."""
    ctx, _plugin = boot()
    request = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": _TOOLU_ID, "name": "lookup", "input": {"id": "8001010008"}},
                ],
            }
        ]
    }
    rewritten, seen, result = _llm(
        ctx,
        text="x",
        session_id="idkey",
        request_id="idkey-1",
        request=request,
        api_mode="anthropic_messages",
    )
    assert rewritten is not None
    assert rewritten["source"] == "eu-pii"
    assert "8001010008" not in json.dumps(rewritten["request"])
    assert len(seen) == 1
    assert result == {"forwarded": True}


def test_tool_block_on_route_local_verdict_logs_block_receipt(boot, tmp_path: Path) -> None:
    """Tools cannot route local: a blocked tool call records verdict ``block``, not ``route_local``."""
    ctx, plugin = boot(
        {
            "fail_mode": "route_local",
            "local_base_url": "http://127.0.0.1:9",
            "local_model": "eu-pii-test",
            "local_timeout_s": 2,
        }
    )
    plugin.gate.detector.model_dir = tmp_path / "missing-model"
    blocked = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": "hello"},
        session_id="tool-route",
    )
    assert blocked is not None and blocked["action"] == "block"
    rows = [row for row in plugin.receipts.read() if row.get("tool_name") == "tool:web_search"]
    assert rows
    assert rows[-1]["verdict"] == "block"


_SYSTEM_TOKEN = "sk-live-v1oNMoJfHrYRXbBD2T6kFFjgSFiOjC"
_SYSTEM_BEARER = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.x.y"


def _system_prompt_request() -> dict[str, Any]:
    leaked = f"{_SYSTEM_TOKEN}\n{_SYSTEM_BEARER}"
    return {
        "system": _SYSTEM_BEARER,
        "instructions": _SYSTEM_TOKEN,
        "messages": [
            {"role": "system", "content": leaked},
            {"role": "developer", "content": _SYSTEM_TOKEN},
            {"role": "user", "content": "hi"},
        ],
    }


def test_system_prompt_tokens_are_allowed_unless_scan_is_on(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Example tokens in the static prompt must not fail-close a turn that only says hi."""
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    assert plugin.settings["scan_system_prompt"] is False
    rewritten, seen, result = _llm(
        ctx,
        text="hi",
        session_id="sys-off",
        request_id="sys-off",
        request=_system_prompt_request(),
    )
    assert rewritten is None
    assert len(seen) == 1
    assert result == {"forwarded": True}

    ctx, plugin = boot({"scan_system_prompt": True})
    _silence_ner(plugin, monkeypatch)
    assert plugin.settings["scan_system_prompt"] is True
    _rewritten, seen, result = _llm(
        ctx,
        text="hi",
        session_id="sys-on",
        request_id="sys-on",
        request=_system_prompt_request(),
    )
    assert seen == []
    assert "eu_pii.secret_key.detected" in result.choices[0].message.content


def test_leaf_cache_skips_unchanged_leaves_and_rescans_the_changed_one(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    scanned: list[str] = []

    def _detect(text: str) -> list[Any]:
        scanned.append(text)
        return []

    monkeypatch.setattr(plugin.gate.detector, "detect", _detect)
    request = {
        "messages": [
            {"role": "user", "content": "alpha one"},
            {"role": "assistant", "content": "beta two"},
        ]
    }
    rewritten, seen, result = _llm(ctx, text="alpha one", session_id="cache", request_id="cache-1", request=request)
    assert rewritten is None and len(seen) == 1 and result == {"forwarded": True}
    assert scanned == ["alpha one", "beta two"]

    scanned.clear()
    _llm(ctx, text="alpha one", session_id="cache", request_id="cache-2", request=request)
    assert scanned == []

    changed = {
        "messages": [
            {"role": "user", "content": "alpha one"},
            {"role": "assistant", "content": "beta CHANGED"},
        ]
    }
    _llm(ctx, text="alpha one", session_id="cache", request_id="cache-3", request=changed)
    assert scanned == ["beta CHANGED"]

    scanned.clear()
    _llm(ctx, text="alpha one", session_id="other-session", request_id="cache-4", request=request)
    assert scanned == ["alpha one", "beta two"]

    ctx.hooks["on_session_reset"](session_id="cache")
    scanned.clear()
    _llm(ctx, text="alpha one", session_id="cache", request_id="cache-5", request=request)
    assert scanned == ["alpha one", "beta two"]


def test_unicode_escaped_json_tool_content_is_not_allowed(boot, has_model: bool) -> None:
    _need_model(has_model)
    ctx, plugin = boot()
    payload = json.dumps({"patient": "Иван Георгиев", "diagnosis": "инсулинозависим захарен диабет"})
    assert "\\u" in payload
    request = {"messages": [{"role": "tool", "tool_call_id": _CALL_ID, "content": payload}]}
    rewritten, seen, result = _llm(
        ctx,
        text="x",
        session_id="json-u",
        request_id="json-u",
        request=request,
    )
    assert seen == []
    assert rewritten is not None
    content = rewritten["request"]["messages"][0]["content"]
    assert "Иван Георгиев" not in content
    assert "[PERSON_" in content
    assert rewritten["reason"] == "eu_pii.art9_health.detected"
    refusal = result.choices[0].message.content
    assert "eu_pii.route_local_unavailable.fail_closed" in refusal or "eu_pii.art9_health.detected" in refusal
    blob = plugin.receipts.path.read_text(encoding="utf-8") if plugin.receipts.path.is_file() else ""
    assert "Иван Георгиев" not in blob
    assert "инсулинозависим захарен диабет" not in blob


def test_receipt_profile_after_register_is_default(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    blocked = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": f"paste {SECRET}"},
        session_id="profile",
    )
    assert blocked["action"] == "block"
    rows = plugin.receipts.read()
    assert rows
    assert rows[0]["profile"] == "default"


def test_profile_name_prefers_env_then_data_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    data = tmp_path / "profiles" / "ward" / "plugin-data" / "eu-pii"
    monkeypatch.setattr(eu_pii.receipts, "_default_data_dir", lambda: data)
    assert eu_pii._active_profile() == "ward"
    monkeypatch.setenv("HERMES_PROFILE", "clinic")
    assert eu_pii._active_profile() == "clinic"
    monkeypatch.delenv("HERMES_PROFILE")
    monkeypatch.setattr(eu_pii.receipts, "_default_data_dir", lambda: tmp_path / "plugin-data")
    assert eu_pii._active_profile() == "default"


def test_route_local_forwards_when_primary_endpoint_is_already_local(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()

    def _always_route(
        text: str,
        *,
        session_id: str = "",
        tool_name: str = "",
        model_rev: str = "",
    ) -> Decision:
        del text, tool_name, model_rev
        return Decision(
            verdict="route_local",
            rule_id="eu_pii.art9_health.detected",
            session_id=session_id,
            masked_text="[eu-pii]",
            fail_closed=False,
        )

    monkeypatch.setattr(plugin.gate, "decide", _always_route)
    request = {"messages": [{"role": "user", "content": "hello local primary"}]}
    _rewritten, seen, result = _llm(
        ctx,
        text="hello local primary",
        session_id="local-primary",
        request_id="local-primary",
        request=request,
        base_url="http://127.0.0.1:8080/v1",
    )
    assert len(seen) == 1
    assert seen[0] == request
    assert result == {"forwarded": True}
    rows = _llm_rows(plugin)
    assert len(rows) == 1
    assert rows[0]["verdict"] == "route_local"
    assert rows[0]["rule_id"] == "eu_pii.art9_health.detected"


def test_empty_api_request_id_is_judged_from_its_own_payload(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    secret_req = {"messages": [{"role": "user", "content": f"paste {SECRET}"}]}
    clean_req = {"messages": [{"role": "user", "content": CLEAN}]}
    ctx.middleware["llm_request"](
        request=secret_req,
        original_request=dict(secret_req),
        api_request_id="",
        session_id="blank",
        api_mode="chat_completions",
    )
    ctx.middleware["llm_request"](
        request=clean_req,
        original_request=dict(clean_req),
        api_request_id="",
        session_id="blank",
        api_mode="chat_completions",
    )
    seen: list[Any] = []

    def next_call(payload: Any) -> dict[str, bool]:
        seen.append(payload)
        return {"forwarded": True}

    result = ctx.middleware["llm_execution"](
        request=secret_req,
        original_request=secret_req,
        next_call=next_call,
        api_request_id="",
        session_id="blank",
        api_mode="chat_completions",
    )
    assert seen == []
    assert "eu_pii.secret_key.detected" in result.choices[0].message.content


def test_auxiliary_observer_passes_mint_vault_false(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    seen: list[bool] = []

    def _decide(
        text: str,
        *,
        session_id: str = "",
        tool_name: str = "",
        model_rev: str = "",
        mint_vault: bool = True,
    ) -> Decision:
        del text, tool_name, model_rev
        seen.append(mint_vault)
        return Decision(verdict="allow", rule_id="", session_id=session_id)

    monkeypatch.setattr(plugin.gate, "decide", _decide)
    ctx.hooks["pre_auxiliary_call"](
        aux_task="titling",
        session_id="aux-mint",
        base_url="https://api.openai.com/v1",
        request_messages=[{"role": "user", "content": "hello aux"}],
        system_prompt="system text",
    )
    assert seen
    assert all(flag is False for flag in seen)


def test_hold_stream_follows_rehydrate_responses(boot) -> None:
    ctx, _plugin = boot({"rehydrate_responses": False})
    assert ctx.hook_kwargs["transform_llm_output"]["hold_stream"] is False
    # Live mode switches from off/observe to enforce must not flash raw placeholders.
    ctx, _plugin = boot({"enabled_gate": False})
    assert ctx.hook_kwargs["transform_llm_output"]["hold_stream"] is True
    ctx, _plugin = boot({"gate_mode": "observe"})
    assert ctx.hook_kwargs["transform_llm_output"]["hold_stream"] is True
