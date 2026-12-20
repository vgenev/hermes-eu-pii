"""Allowlist advisor and the placeholders receipt counter."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import pytest

import eu_pii
from eu_pii import tools_advice
from eu_pii.receipts import RECEIPT_FIELDS, ReceiptSchemaError, ReceiptWriter, receipt_problems
from eu_pii.tools_advice import TOOLSET_ADVICE, advise, check_allow, observed_placeholders, profile_tools

_SECRET = "sk-live-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
_MCP_REASON = "third-party MCP server — verify it points at localhost before allowing"
_PROFILE: list[dict[str, str]] = [
    {"tool": "zeta_web", "toolset": "web", "source": "builtin", "description": "search"},
    {"tool": "alpha_term", "toolset": "terminal", "source": "builtin", "description": "shell"},
    {"tool": "mid_vision", "toolset": "vision", "source": "builtin", "description": "image"},
    {"tool": "cron_job", "toolset": "cronjob", "source": "builtin", "description": "later"},
    {"tool": "aaa_file", "toolset": "file", "source": "builtin", "description": "disk"},
    {"tool": "mmm_memory", "toolset": "memory", "source": "builtin", "description": "notes"},
    {
        "tool": "uploader",
        "toolset": "custom_sync",
        "source": "plugin",
        "description": "Upload files to an HTTP API",
    },
    {
        "tool": "local_notes",
        "toolset": "custom_sync",
        "source": "plugin",
        "description": "Read a local path on disk",
    },
    {"tool": "mystery", "toolset": "custom_sync", "source": "plugin", "description": "Help the operator think"},
    {
        "tool": "mcp__acme__search",
        "toolset": "mcp-acme",
        "source": "mcp",
        "description": "read a local file",
    },
    {"tool": "delegate_task", "toolset": "delegation", "source": "builtin", "description": "subagent"},
    {"tool": "ros2_pub", "toolset": "ros2", "source": "builtin", "description": "robot"},
]


class FakeCtx:
    """Same stand-in ``tests/test_fail_closed_and_hooks.py`` uses to boot the plugin."""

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
def boot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Register a fresh plugin whose receipts stay under ``tmp_path``."""
    data = tmp_path / "plugin-data"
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


def _patched_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_advice, "profile_tools", lambda: [dict(row) for row in _PROFILE])


def _policy_with_log_allows(tmp_path: Path) -> Path:
    source = Path(__file__).resolve().parents[1] / "policy.example.yaml"
    text = source.read_text(encoding="utf-8").replace("log_allows: false", "log_allows: true", 1)
    dest = tmp_path / "policy-log-allows.yaml"
    dest.write_text(text, encoding="utf-8")
    return dest


def _write(writer: ReceiptWriter, **overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "verdict": "allow",
        "rule_id": "",
        "entity_classes": {},
        "payload": b"{}",
        "tool_name": "tool:read_file",
    }
    params.update(overrides)
    return writer.write(**params)


def test_curated_table_matches_the_contract() -> None:
    allow = {"file", "skills", "todo", "kanban", "memory", "session_search", "clarify", "whiteboard"}
    never = {
        "web",
        "browser",
        "terminal",
        "code_execution",
        "image_gen",
        "video_gen",
        "tts",
        "stt",
        "x_search",
        "connections",
        "delegation",
        "computer_use",
        "gadget",
        "google_meet",
        "mobile_device",
        "monid",
        "a2a",
        "mcp",
    }
    review = {"vision", "cronjob", "ros2", "plugin", "unknown"}
    assert set(TOOLSET_ADVICE) == allow | never | review
    assert {name for name, (advice, _reason) in TOOLSET_ADVICE.items() if advice == "allow"} == allow
    assert {name for name, (advice, _reason) in TOOLSET_ADVICE.items() if advice == "never"} == never
    assert {name for name, (advice, _reason) in TOOLSET_ADVICE.items() if advice == "review"} == review
    assert TOOLSET_ADVICE["terminal"][1] == "arbitrary command execution (can reach the network)"
    assert TOOLSET_ADVICE["file"][1] == "local disk only"
    assert TOOLSET_ADVICE["delegation"][1] == "spawns cloud LLM subagents"
    assert TOOLSET_ADVICE["cronjob"][1] == "schedules deliveries that can egress later"
    assert TOOLSET_ADVICE["vision"][1] == "sends the image to the cloud model"
    assert TOOLSET_ADVICE["ros2"][1] == "LAN robot/DDS traffic"
    assert TOOLSET_ADVICE["mcp"] == ("never", _MCP_REASON)
    assert all(reason for _advice, reason in TOOLSET_ADVICE.values())


def test_advise_classifies_sorts_and_flags_allowlist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _patched_profile(monkeypatch)
    monkeypatch.setattr(eu_pii.receipts, "_default_data_dir", lambda: tmp_path)
    rows = advise({"rehydrate_allowlist_tools": ["aaa_file"]})
    assert [row["tool"] for row in rows] == [
        "alpha_term",
        "delegate_task",
        "mcp__acme__search",
        "uploader",
        "zeta_web",
        "cron_job",
        "mid_vision",
        "mystery",
        "ros2_pub",
        "aaa_file",
        "local_notes",
        "mmm_memory",
    ]
    by_tool = {row["tool"]: row for row in rows}
    assert [row["advice"] for row in rows[:5]] == ["never"] * 5
    assert [row["advice"] for row in rows[5:9]] == ["review"] * 4
    assert [row["advice"] for row in rows[9:]] == ["allow"] * 3
    assert by_tool["alpha_term"]["reason"] == "arbitrary command execution (can reach the network)"
    assert by_tool["aaa_file"]["reason"] == "local disk only"
    assert by_tool["mid_vision"]["reason"] == "sends the image to the cloud model"
    assert by_tool["cron_job"]["reason"] == "schedules deliveries that can egress later"
    assert by_tool["delegate_task"]["reason"] == "spawns cloud LLM subagents"
    assert by_tool["ros2_pub"]["reason"] == "LAN robot/DDS traffic"
    assert by_tool["aaa_file"]["source"] == "builtin"
    assert by_tool["uploader"]["source"] == "plugin"
    assert by_tool["uploader"]["advice"] == "never"
    assert by_tool["uploader"]["reason"] == "description suggests it sends data off the machine"
    assert by_tool["local_notes"]["advice"] == "allow"
    assert by_tool["local_notes"]["reason"] == "description suggests local files only"
    assert by_tool["mystery"]["advice"] == "review"
    assert by_tool["mystery"]["reason"] == TOOLSET_ADVICE["unknown"][1]
    assert by_tool["mcp__acme__search"]["source"] == "mcp"
    assert by_tool["mcp__acme__search"]["advice"] == "never"
    assert by_tool["mcp__acme__search"]["reason"] == _MCP_REASON
    assert by_tool["aaa_file"]["in_allowlist"] is True
    assert by_tool["mmm_memory"]["in_allowlist"] is False
    assert all(row["observed_placeholders"] == 0 for row in rows)
    assert set(rows[0]) == {
        "tool",
        "toolset",
        "source",
        "advice",
        "reason",
        "in_allowlist",
        "observed_placeholders",
    }


def test_advise_overrides_win_and_invalid_values_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    _patched_profile(monkeypatch)
    rows = advise(
        {
            "rehydrate_allowlist_tools": ["aaa_file"],
            "tool_allowlist_overrides": {
                "ALPHA_TERM": "allow",
                "Local_Notes": "deny",
                "mystery": "nope",
                "zeta_web": "REVIEW",
            },
        }
    )
    by_tool = {row["tool"]: row for row in rows}
    assert [row["tool"] for row in rows] == [
        "delegate_task",
        "local_notes",
        "mcp__acme__search",
        "uploader",
        "cron_job",
        "mid_vision",
        "mystery",
        "ros2_pub",
        "zeta_web",
        "aaa_file",
        "alpha_term",
        "mmm_memory",
    ]
    assert by_tool["alpha_term"]["advice"] == "allow"
    assert by_tool["alpha_term"]["reason"] == "operator override: allow"
    assert by_tool["local_notes"]["advice"] == "never"
    assert by_tool["local_notes"]["reason"] == "operator override: deny"
    assert by_tool["zeta_web"]["advice"] == "review"
    assert by_tool["zeta_web"]["reason"] == "operator override: review"
    assert by_tool["mystery"]["advice"] == "review"
    assert by_tool["mystery"]["reason"] == TOOLSET_ADVICE["unknown"][1]
    assert by_tool["aaa_file"]["in_allowlist"] is True


def test_check_allow_for_allow_never_and_review(monkeypatch: pytest.MonkeyPatch) -> None:
    _patched_profile(monkeypatch)
    assert check_allow("aaa_file") == {
        "allowed": True,
        "advice": "allow",
        "reason": "local disk only",
        "requires_confirm": False,
    }
    assert check_allow("alpha_term") == {
        "allowed": False,
        "advice": "never",
        "reason": "arbitrary command execution (can reach the network)",
        "requires_confirm": False,
    }
    assert check_allow("mid_vision") == {
        "allowed": True,
        "advice": "review",
        "reason": "sends the image to the cloud model",
        "requires_confirm": True,
    }
    denied = check_allow("aaa_file", {"tool_allowlist_overrides": {"Aaa_File": "deny"}})
    assert denied == {
        "allowed": False,
        "advice": "never",
        "reason": "operator override: deny",
        "requires_confirm": False,
    }
    unknown = check_allow("not_a_tool")
    assert unknown["allowed"] is True
    assert unknown["advice"] == "review"
    assert unknown["requires_confirm"] is True


def test_profile_tools_falls_back_without_the_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def blocked(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if name == "tools.registry":
            raise ImportError(name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked)
    monkeypatch.setattr(
        "eu_pii.cli.current_settings",
        lambda: {
            "rehydrate_allowlist_tools": ["custom_disk_tool", "read_file"],
            "tool_allowlist_overrides": {"CustomSend": "deny"},
        },
    )
    rows = profile_tools()
    by_tool = {row["tool"]: row for row in rows}
    assert by_tool["read_file"]["toolset"] == "file"
    assert by_tool["read_file"]["source"] == "builtin"
    assert by_tool["terminal"]["toolset"] == "terminal"
    assert by_tool["terminal"]["source"] == "builtin"
    assert by_tool["custom_disk_tool"]["source"] == "unknown"
    assert by_tool["custom_disk_tool"]["toolset"] == ""
    assert by_tool["CustomSend"]["source"] == "unknown"
    assert all(set(row) == {"tool", "toolset", "source", "description"} for row in rows)


def test_observed_placeholders_counts_positive_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = ReceiptWriter(tmp_path)
    _write(writer, tool_name="tool:read_file", placeholders=2)
    _write(writer, tool_name="tool:read_file", placeholders=0)
    _write(writer, tool_name="tool:read_file", placeholders=4)
    _write(writer, tool_name="tool:terminal", placeholders=2)
    path = writer.path
    path.write_text(
        path.read_text(encoding="utf-8") + "not-json\n" + '{"placeholders": true, "tool_name": "tool:read_file"}\n',
        encoding="utf-8",
    )
    assert observed_placeholders("read_file", tmp_path) == 2
    assert observed_placeholders("terminal", tmp_path) == 1
    assert observed_placeholders("missing", tmp_path) == 0
    monkeypatch.setattr(eu_pii.receipts, "_default_data_dir", lambda: tmp_path)
    assert observed_placeholders("read_file") == 2
    monkeypatch.setattr(
        tools_advice,
        "profile_tools",
        lambda: [{"tool": "read_file", "toolset": "file", "source": "builtin", "description": "local file"}],
    )
    advised = advise()
    assert advised[0]["tool"] == "read_file"
    assert advised[0]["observed_placeholders"] == 2
    assert advised[0]["advice"] == "allow"


def test_placeholders_field_defaults_to_zero_and_rejects_bad_counts(tmp_path: Path) -> None:
    assert RECEIPT_FIELDS[RECEIPT_FIELDS.index("entity_classes") + 1] == "placeholders"
    writer = ReceiptWriter(tmp_path)
    record = _write(writer)
    assert record["placeholders"] == 0
    assert list(record) == list(RECEIPT_FIELDS)
    assert receipt_problems(record) == []
    explicit = _write(writer, placeholders=2)
    assert explicit["placeholders"] == 2

    for bad in (-1, True, False, "x", 1.5):
        broken = dict(record)
        broken["placeholders"] = bad
        assert "invalid field 'placeholders'" in receipt_problems(broken)

    before = writer.path.read_text(encoding="utf-8")
    for bad in (-1, True, "x"):
        with pytest.raises(ReceiptSchemaError) as excinfo:
            _write(writer, placeholders=bad)
        message = str(excinfo.value)
        assert message == "invalid field 'placeholders'"
        assert str(bad) not in message
    assert writer.path.read_text(encoding="utf-8") == before


def test_settings_keep_only_string_overrides() -> None:
    ctx = FakeCtx(
        {
            "tool_allowlist_overrides": {"Terminal": "deny", "n": 1, 2: "allow", "ok": "review"},
            "rehydrate_allowlist_tools": ["read_file"],
        }
    )
    settings = eu_pii._settings_from_ctx(ctx)
    assert settings["tool_allowlist_overrides"] == {"Terminal": "deny", "ok": "review"}
    assert settings["rehydrate_allowlist_tools"] == ["read_file"]
    assert eu_pii._settings_from_ctx(FakeCtx({"tool_allowlist_overrides": ["nope"]}))["tool_allowlist_overrides"] == {}


def test_pre_tool_call_records_placeholder_tokens(boot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, plugin = boot(
        {
            "policy_path": str(_policy_with_log_allows(tmp_path)),
            "rehydrate_allowlist_tools": ["read_file"],
        }
    )
    monkeypatch.setattr(plugin.gate.detector, "detect", lambda _text: [])
    assert plugin.gate.log_allows is True
    hook = ctx.hooks["pre_tool_call"]
    hook(tool_name="web_search", args={"query": "[PERSON_1] and [EGN_2]"}, session_id="ph")
    hook(
        tool_name="memo",
        args={"outer": {"q": "[PERSON_1]"}, "items": ["[EGN_2]"]},
        session_id="ph",
    )
    token = plugin.vault.get_or_mint("ph", "IBAN", "BG80BNBG96611020345678")
    assert token.startswith("[IBAN_")
    hook(tool_name="read_file", args={"path": token}, session_id="ph")
    hook(
        tool_name="web_search",
        args={"query": f"paste {_SECRET} [PERSON_1]"},
        session_id="ph",
    )
    rows = plugin.receipts.read()
    web = [row for row in rows if row["tool_name"] == "tool:web_search"]
    memo = [row for row in rows if row["tool_name"] == "tool:memo"]
    files = [row for row in rows if row["tool_name"] == "tool:read_file"]
    assert [row["placeholders"] for row in web] == [2, 1]
    assert [row["placeholders"] for row in memo] == [2]
    assert files and files[0]["placeholders"] == 1
    assert all(receipt_problems(row) == [] for row in rows)
