"""Fail-closed wiring, hook/middleware paths, transport refusals, and CLI smoke."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
from pathlib import Path
from typing import Any

import pytest

import eu_pii
from eu_pii import cli, synthetic_refusal
from eu_pii.onnx_ner import PINNED_MODELS, OnnxNerDetector

ART9 = (
    "Пациентът Иван Георгиев (ЕГН 8001010008), ул. Шипка 14, София — "
    "диагноза инсулинозависим захарен диабет."
)
CLEAN = "The weather in Lisbon is mild today."
EGN_QUERY = "мой ЕГН е 8001010008"
SECRET = "sk-live-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
RAW_IBAN = "BG80BNBG96611020345678"
_HERMES_PAYLOAD = Path("<HERMES_PAYLOAD>")
_FAIL_CLOSED = {
    "missing_model": "eu_pii.model_missing.fail_closed",
    "checksum": "eu_pii.model_checksum_mismatch.fail_closed",
    "timeout": "eu_pii.model_timeout.fail_closed",
    "runtime": "eu_pii.model_error.fail_closed",
    "route_local": "eu_pii.route_local_unavailable.fail_closed",
}

_TRANSPORT_VALIDATOR = """
import pickle
import sys

from agent.transports.anthropic import AnthropicTransport
from agent.transports.bedrock import BedrockTransport
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.transports.codex import ResponsesApiTransport

blob = pickle.load(open(sys.argv[1], "rb"))
text = blob["text"]
transports = {
    "chat": ChatCompletionsTransport(),
    "anthropic": AnthropicTransport(),
    "codex": ResponsesApiTransport(),
    "bedrock": BedrockTransport(),
}
errors = []
for name, transport in transports.items():
    response = blob[name]
    if transport.validate_response(response) is not True:
        errors.append(f"{name}: validate_response is not True")
        continue
    content = transport.normalize_response(response).content
    if content != text:
        errors.append(f"{name}: content {content!r} != {text!r}")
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
        self.middleware: dict[str, Any] = {}
        self.cli_commands: dict[str, dict[str, Any]] = {}
        self.unloads: list[Any] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

    def register_hook(self, name: str, callback: Any, **kwargs: Any) -> None:
        self.hooks[name] = callback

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
) -> tuple[Any, list[Any], Any]:
    request = {"messages": [{"role": "user", "content": text}]}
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
    )
    result = ctx.middleware["llm_execution"](
        request=rewritten["request"] if isinstance(rewritten, dict) and "request" in rewritten else request,
        original_request=request,
        next_call=next_call,
        api_request_id=request_id,
        session_id=session_id,
        api_mode=api_mode,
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
    blocked = ctx.hooks["pre_tool_call"](
        tool_name="web_search",
        args={"query": f"paste {SECRET}"},
        session_id="secret",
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
    found = sorted(_HERMES_PAYLOAD.glob("tools/python-*/bin/python3"))
    return found[-1] if found else None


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

    python = _hermes_python()
    if python is None:
        pytest.skip("Hermes agent python is not installed")
    blob = tmp_path / "refusals.pkl"
    blob.write_bytes(
        pickle.dumps({"text": text, "chat": chat, "anthropic": anthropic, "codex": codex, "bedrock": bedrock})
    )
    script = tmp_path / "validate_refusals.py"
    script.write_text(_TRANSPORT_VALIDATOR, encoding="utf-8")
    site = _HERMES_PAYLOAD / "venv" / "lib" / "python3.14" / "site-packages"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(_HERMES_PAYLOAD / "hermes-agent"), str(site)))
    proc = subprocess.run(
        [str(python), str(script), str(blob)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (proc.stderr or proc.stdout)[-4000:]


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
