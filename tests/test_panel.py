"""Pure tests for the desktop panel adapters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from eu_pii import cli, panel, ui
from eu_pii.receipts import ReceiptWriter

_RAW = "Aa0123456789"


@pytest.fixture(autouse=True)
def hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cli.bind_settings(None)
    yield home
    cli.bind_settings(None)


def _write_receipt(writer: ReceiptWriter, **overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "verdict": "allow",
        "rule_id": "eu_pii.allow",
        "entity_classes": {"PERSON": 1},
        "payload": b'{"text":"ok"}',
        "tool_name": "llm:chat_completions",
        "model_rev": "rev",
        "policy_version": "v",
        "latency_ms": 1.5,
        "placeholders": 0,
    }
    params.update(overrides)
    return writer.write(**params)


def _install_writer(monkeypatch: pytest.MonkeyPatch, home: Path) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []
    path = home / "config.yaml"

    def write(key: str, value: Any) -> None:
        calls.append((key, value))
        data: dict[str, Any] = {}
        if path.is_file():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        plugins = data.setdefault("plugins", {})
        entries = plugins.setdefault("entries", {})
        eu = entries.setdefault("eu-pii", {})
        settings = eu.setdefault("settings", {})
        settings[key] = value
        path.write_text(yaml.safe_dump(data), encoding="utf-8")

    monkeypatch.setattr(cli, "write_config_value", write)
    return calls


class _Vault:
    def __init__(self) -> None:
        self.persisted = False
        self.purged: list[Any] = []

    def list_sessions(self) -> list[dict[str, Any]]:
        return [{"session_id": "s1", "entries": 1, "last_used_at": "2026-01-01T00:00:00Z", "raw": _RAW}]

    def entries(self, session_id: str) -> list[tuple[str, str]]:
        assert session_id == "s1"
        return [("[PERSON_1]", _RAW)]

    def purge(self, session_id: str | None) -> int:
        self.purged.append(session_id)
        return 2 if session_id is None else 1


def _advice(monkeypatch: pytest.MonkeyPatch) -> None:
    module = sys_module()

    def advise(settings: Any) -> list[dict[str, Any]]:
        allow = []
        if isinstance(settings, dict) and isinstance(settings.get("rehydrate_allowlist_tools"), list):
            allow = settings["rehydrate_allowlist_tools"]
        return [
            {
                "tool": "allow_tool",
                "source": "stub",
                "advice": "allow",
                "reason": "local",
                "in_allowlist": "allow_tool" in allow,
                "observed_placeholders": 2,
            }
        ]

    def check_allow(tool: str, settings: Any) -> dict[str, Any]:
        del settings
        if tool == "never_tool":
            return {"allowed": False, "advice": "never", "reason": "leaves the machine", "requires_confirm": False}
        if tool == "review_tool":
            return {"allowed": True, "advice": "review", "reason": "needs a look", "requires_confirm": True}
        if tool == "allow_tool":
            return {"allowed": True, "advice": "allow", "reason": "local", "requires_confirm": False}
        return {"allowed": False, "advice": "never", "reason": "unknown", "requires_confirm": False}

    module.advise = advise
    module.check_allow = check_allow
    monkeypatch.setattr(cli, "load_tools_advice", lambda: module)


def sys_module() -> Any:
    import types

    return types.ModuleType("eu_pii.tools_advice_stub")


def test_status_uses_cli_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli,
        "status_dict",
        lambda **_kwargs: {
            "model_ok": True,
            "policy_version": "eu-pii-default-0.1.0",
            "fail_mode": "block",
            "persisted_vault": False,
            "receipts_path": "/tmp/receipts.jsonl",
            "extra": "ignored",
        },
    )
    assert panel.status() == {
        "model_ok": True,
        "policy_version": "eu-pii-default-0.1.0",
        "fail_mode": "block",
        "persisted_vault": False,
        "receipts_path": "/tmp/receipts.jsonl",
    }


def test_receipts_newest_last_and_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ui, "receipts_data_dir", lambda: tmp_path)
    assert panel.receipts() == []
    writer = ReceiptWriter(tmp_path)
    _write_receipt(writer, verdict="allow")
    _write_receipt(writer, verdict="block", rule_id="eu_pii.block", placeholders=3)
    _write_receipt(writer, verdict="mask_and_forward", rule_id="eu_pii.mask")

    rows = panel.receipts()
    assert [row["verdict"] for row in rows] == ["allow", "block", "mask_and_forward"]
    assert rows[-1]["verdict"] == "mask_and_forward"
    assert panel.receipts(limit=1)[0]["verdict"] == "mask_and_forward"
    assert [row["verdict"] for row in panel.receipts(verdict="block")] == ["block"]
    assert panel.receipts(verdict="block")[0]["placeholders"] == 3
    assert panel.receipts(limit=0) == []


def test_receipts_bad_line_has_no_payload_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ui, "receipts_data_dir", lambda: tmp_path)
    writer = ReceiptWriter(tmp_path)
    _write_receipt(writer, verdict="allow")
    secret = "LEAK-raw-value"
    writer.path.write_text(writer.path.read_text(encoding="utf-8") + "{" + secret + "\n", encoding="utf-8")
    with pytest.raises(panel.PanelError) as caught:
        panel.receipts()
    blob = json.dumps(caught.value.payload)
    assert caught.value.status == 500
    assert secret not in blob
    assert caught.value.payload == {"error": "receipts unavailable"}


def test_receipt_query_validation() -> None:
    with pytest.raises(panel.PanelError) as caught:
        panel.receipts(limit=True)  # type: ignore[arg-type]
    assert caught.value.status == 400
    assert caught.value.payload["error"] == "limit must be an integer"
    with pytest.raises(panel.PanelError) as caught:
        panel.receipts(limit=panel.MAX_RECEIPTS + 1)
    assert caught.value.payload["error"] == "limit is too large"
    with pytest.raises(panel.PanelError) as caught:
        panel.receipts(verdict="x" * 65)
    assert caught.value.payload["error"] == "verdict is too long"


def test_vault_masks_and_purge(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _Vault()
    monkeypatch.setattr(ui, "build_vault", lambda: stub)
    overview = panel.vault_sessions()
    assert overview["persisted"] is False
    assert overview["sessions"] == [{"session_id": "s1", "entries": 1, "last_used_at": "2026-01-01T00:00:00Z"}]
    assert _RAW not in json.dumps(overview)

    masked = panel.vault_entries("s1", reveal=False)
    assert masked == {"entries": [["[PERSON_1]", ui.mask_secret(_RAW)]]}
    assert _RAW not in json.dumps(masked)
    assert panel.vault_entries("s1", reveal=True) == {"entries": [["[PERSON_1]", _RAW]]}

    assert panel.vault_purge("s1") == {"removed": 1}
    assert panel.vault_purge(None) == {"removed": 2}
    assert stub.purged == ["s1", None]

    with pytest.raises(panel.PanelError) as caught:
        panel.vault_entries("a/b")
    assert caught.value.status == 400
    assert caught.value.payload["error"] == "invalid session id"
    with pytest.raises(panel.PanelError) as caught:
        panel.vault_purge(3)  # type: ignore[arg-type]
    assert caught.value.payload["error"] == "session must be a string or null"


def test_tools_and_settings(hermes_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_tools_advice", lambda: None)
    assert panel.tools_list() == {"error": "tools_advice unavailable"}

    broken = sys_module()

    def explode(_settings: Any) -> list[dict[str, Any]]:
        raise RuntimeError("SECRET-VALUE")

    broken.advise = explode
    monkeypatch.setattr(cli, "load_tools_advice", lambda: broken)
    assert panel.tools_list() == {"error": "tools_advice unavailable"}

    _advice(monkeypatch)
    listed = panel.tools_list()
    assert listed["tools"][0]["tool"] == "allow_tool"
    assert listed["tools"][0]["observed_placeholders"] == 2

    status, body = panel.tools_allow("never_tool", True, True)
    assert status == 409
    assert body["advice"] == "never"
    assert body["reason"] == "leaves the machine"
    assert "SECRET" not in json.dumps(body)

    status, body = panel.tools_allow("review_tool", True, False)
    assert status == 409
    assert body == {"requires_confirm": True, "reason": "needs a look"}

    status, body = panel.tools_allow(1, True, False)  # type: ignore[arg-type]
    assert status == 400
    assert body["error"] == "tool must be a string"

    calls = _install_writer(monkeypatch, hermes_home)
    status, body = panel.tools_allow("review_tool", True, True)
    assert status == 200
    assert body["rehydrate_allowlist_tools"] == ["review_tool"]
    assert calls[-1][0] == "rehydrate_allowlist_tools"

    view = panel.get_settings()
    assert "current" in view and "defs" in view and "defaults" in view
    assert view["current"]["rehydrate_allowlist_tools"] == ["review_tool"]

    status, saved = panel.set_setting("enabled_gate", False)
    assert status == 200
    assert saved["current"]["enabled_gate"] is False

    status, rejected = panel.set_setting("enabled_gate", "yes")
    assert status == 400
    assert "enabled_gate" in rejected["error"]
    assert "yes" not in rejected["error"]

    status, rejected = panel.set_setting("not_a_setting", 1)
    assert status == 400
    assert "unknown setting" in rejected["error"]
