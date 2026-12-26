"""HTTP tests for the loopback UI and the CLI commands that share its writer."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from eu_pii import cli, ui
from eu_pii.cli import main
from eu_pii.receipts import ReceiptWriter
from eu_pii.ui import make_server

_RAW = "Aa0123456789"


@pytest.fixture(autouse=True)
def hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cli.bind_settings({"local_base_url": "", "fail_mode": "block", "enabled_gate": True})
    yield home
    cli.bind_settings(None)


@pytest.fixture
def ui_server():
    server, token, url = make_server(port=0, token="test-token-value")
    thread = threading.Thread(target=server.serve_forever, name="eu-pii-ui-test", daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    deadline = time.time() + 3
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.02)
    else:
        server.shutdown()
        server.server_close()
        raise RuntimeError("ui server did not start")
    try:
        yield server, token, url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(
    server: Any,
    method: str,
    path: str,
    *,
    token: str | None = None,
    body: Any = None,
    header: bool = True,
) -> tuple[int, bytes]:
    host, port = server.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=5)
    headers: dict[str, str] = {}
    payload = None
    if token and header:
        headers["X-EuPii-Token"] = token
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=payload, headers=headers)
    response = conn.getresponse()
    raw = response.read()
    status = response.status
    conn.close()
    return status, raw


def _json(server: Any, method: str, path: str, **kwargs: Any) -> tuple[int, Any]:
    status, raw = _request(server, method, path, **kwargs)
    return status, json.loads(raw.decode("utf-8"))


def _write_receipt(writer: ReceiptWriter, **overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "verdict": "allow",
        "rule_id": "eu_pii.allow",
        "entity_classes": {},
        "payload": b'{"text":"ok"}',
        "tool_name": "llm:chat_completions",
        "model_rev": "rev",
        "policy_version": "v",
        "latency_ms": 1.0,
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
        self.persisted = True
        self.purged: list[Any] = []

    def list_sessions(self) -> list[dict[str, Any]]:
        return [{"session_id": "s1", "entries": 1, "last_used_at": "2026-01-01T00:00:00Z"}]

    def entries(self, session_id: str) -> list[tuple[str, str]]:
        assert session_id == "s1"
        return [("[PERSON_1]", _RAW)]

    def purge(self, session_id: str | None) -> int:
        self.purged.append(session_id)
        return 2 if session_id is None else 1


def _advice_module() -> types.ModuleType:
    module = types.ModuleType("eu_pii.tools_advice")

    def profile_tools() -> list[dict[str, str]]:
        return [{"tool": "allow_tool", "toolset": "files", "source": "stub", "description": "reads"}]

    def advise(settings: Any) -> list[dict[str, Any]]:
        allow = []
        if isinstance(settings, dict):
            raw = settings.get("rehydrate_allowlist_tools")
            if isinstance(raw, list):
                allow = raw
        return [
            {
                "tool": "allow_tool",
                "toolset": "files",
                "source": "stub",
                "advice": "allow",
                "reason": "local",
                "in_allowlist": "allow_tool" in allow,
                "observed_placeholders": [],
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

    module.profile_tools = profile_tools
    module.advise = advise
    module.check_allow = check_allow
    return module


def test_refuses_any_host_but_loopback() -> None:
    with pytest.raises(ValueError):
        make_server(host="0.0.0.0")
    with pytest.raises(ValueError):
        make_server(host="localhost")


def test_token_gates_page_and_api(ui_server: tuple[Any, str, str]) -> None:
    server, token, url = ui_server
    host, port = server.server_address[:2]
    assert host == "127.0.0.1"
    assert url == f"http://127.0.0.1:{port}/?t={token}"

    status, body = _request(server, "GET", "/")
    assert status == 403
    assert json.loads(body) == {"error": "forbidden"}

    status, body = _request(server, "GET", "/api/status")
    assert status == 403
    assert json.loads(body) == {"error": "forbidden"}

    status, body = _request(server, "POST", "/api/settings", body={"key": "enabled_gate", "value": False})
    assert status == 403

    status, body = _request(server, "GET", "/", token="wrong-token")
    assert status == 403

    status, body = _request(server, "GET", f"/?t={token}", header=False)
    assert status == 200
    assert b"Settings" in body and b"Receipts" in body and b"Vault" in body and b"Tools" in body
    assert b"X-EuPii-Token" in body
    assert token.encode("ascii") not in body
    assert b"http://" not in body and b"https://" not in body
    assert b"<script src" not in body and b"<link " not in body

    status, payload = _json(server, "GET", "/api/status", token=token)
    assert status == 200
    assert isinstance(payload["model_ok"], bool)
    assert isinstance(payload["policy_version"], str)
    assert payload["fail_mode"] == "block"
    assert payload["persisted_vault"] is False
    assert str(payload["receipts_path"]).endswith("receipts.jsonl")

    status, payload = _json(server, "GET", f"/api/status?t={token}", header=False)
    assert status == 200
    assert "model_ok" in payload


def test_settings_round_trip_and_rejection(
    ui_server: tuple[Any, str, str], hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, token, _url = ui_server
    calls = _install_writer(monkeypatch, hermes_home)

    status, payload = _json(server, "GET", "/api/settings", token=token)
    assert status == 200
    current = payload["current"]
    for key in ("enabled_gate", "scan_system_prompt", "persist_vault", "tool_allowlist_overrides"):
        assert key in current
    assert current["persist_vault"] is False
    assert current["tool_allowlist_overrides"] == {}
    defs = {item["key"]: item for item in payload["defs"]}
    assert defs["enabled_gate"]["type"] == "boolean"
    assert {"key", "type", "default", "description"} <= set(defs["enabled_gate"])
    assert payload["config_path"] == str(hermes_home / "config.yaml")

    status, payload = _json(
        server, "POST", "/api/settings", token=token, body={"key": "not_a_setting", "value": 1}
    )
    assert status == 400
    assert "unknown" in payload["error"]
    assert calls == []

    status, payload = _json(
        server, "POST", "/api/settings", token=token, body={"key": "enabled_gate", "value": 1}
    )
    assert status == 400
    assert "expects" in payload["error"]
    assert calls == []

    status, payload = _json(
        server, "POST", "/api/settings", token=token, body={"key": "enabled_gate", "value": False}
    )
    assert status == 200
    assert payload["current"]["enabled_gate"] is False
    assert calls == [("enabled_gate", False)]


def test_receipts_skip_bad_lines_and_filter(
    ui_server: tuple[Any, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, token, _url = ui_server
    monkeypatch.setattr(ui, "receipts_data_dir", lambda: tmp_path)
    writer = ReceiptWriter(tmp_path)
    _write_receipt(writer, verdict="allow")
    _write_receipt(writer, verdict="block", rule_id="eu_pii.block")
    _write_receipt(writer, verdict="mask_and_forward", rule_id="eu_pii.mask")
    lines = writer.path.read_text(encoding="utf-8").splitlines()
    lines.insert(1, "{not-json")
    lines.insert(2, "[1, 2]")
    writer.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    status, payload = _json(server, "GET", "/api/receipts", token=token)
    assert status == 200
    verdicts = [row["verdict"] for row in payload["receipts"]]
    assert verdicts == ["allow", "block", "mask_and_forward"]

    status, payload = _json(server, "GET", "/api/receipts?verdict=block", token=token)
    assert status == 200
    assert [row["verdict"] for row in payload["receipts"]] == ["block"]

    status, payload = _json(server, "GET", "/api/receipts?limit=1", token=token)
    assert status == 200
    assert [row["verdict"] for row in payload["receipts"]] == ["mask_and_forward"]


def test_vault_masks_by_default_and_purge_calls_vault(
    ui_server: tuple[Any, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, token, _url = ui_server
    stub = _Vault()
    monkeypatch.setattr(ui, "build_vault", lambda: stub)

    status, payload = _json(server, "GET", "/api/vault", token=token)
    assert status == 200
    assert payload["persisted"] is True
    assert payload["sessions"] == [
        {"session_id": "s1", "entries": 1, "last_used_at": "2026-01-01T00:00:00Z"}
    ]

    status, raw = _request(server, "GET", "/api/vault/s1", token=token)
    assert status == 200
    masked = json.loads(raw)
    assert masked == {"entries": [["[PERSON_1]", "Aa***(len 12)"]]}
    assert _RAW.encode("ascii") not in raw

    status, payload = _json(server, "GET", "/api/vault/s1?reveal=1", token=token)
    assert status == 200
    assert payload == {"entries": [["[PERSON_1]", _RAW]]}

    status, payload = _json(server, "POST", "/api/vault/purge", token=token, body={"session": "s1"})
    assert status == 200
    assert payload == {"removed": 1}
    status, payload = _json(server, "POST", "/api/vault/purge", token=token, body={"session": None})
    assert status == 200
    assert payload == {"removed": 2}
    assert stub.purged == ["s1", None]


def test_tools_advice_gates_the_allowlist(
    ui_server: tuple[Any, str, str], hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, token, _url = ui_server
    _install_writer(monkeypatch, hermes_home)
    real_loader = cli.load_tools_advice
    monkeypatch.setattr(cli, "load_tools_advice", lambda: None)
    status, payload = _json(server, "GET", "/api/tools", token=token)
    assert status == 200
    assert payload == {"error": "tools_advice unavailable"}
    monkeypatch.setattr(cli, "load_tools_advice", real_loader)

    module = _advice_module()
    monkeypatch.setitem(sys.modules, "eu_pii.tools_advice", module)
    try:
        status, payload = _json(server, "GET", "/api/tools", token=token)
        assert status == 200
        assert payload["tools"][0]["tool"] == "allow_tool"
        assert payload["tools"][0]["advice"] == "allow"

        status, payload = _json(
            server,
            "POST",
            "/api/tools/allow",
            token=token,
            body={"tool": "never_tool", "add": True, "confirm": True},
        )
        assert status == 409
        assert payload["advice"] == "never"
        assert payload["error"]
        assert payload["reason"]

        status, payload = _json(
            server,
            "POST",
            "/api/tools/allow",
            token=token,
            body={"tool": "review_tool", "add": True, "confirm": False},
        )
        assert status == 409
        assert payload["requires_confirm"] is True
        assert payload["reason"]

        status, payload = _json(
            server,
            "POST",
            "/api/tools/allow",
            token=token,
            body={"tool": "review_tool", "add": True, "confirm": True},
        )
        assert status == 200
        assert payload["rehydrate_allowlist_tools"] == ["review_tool"]

        status, payload = _json(
            server,
            "POST",
            "/api/tools/allow",
            token=token,
            body={"tool": "allow_tool", "add": True, "confirm": False},
        )
        assert status == 200
        assert payload["rehydrate_allowlist_tools"] == ["review_tool", "allow_tool"]
    finally:
        sys.modules.pop("eu_pii.tools_advice", None)


def test_cli_help_and_new_commands(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="eu-pii")
    cli.setup_cli(parser)
    allow = parser.parse_args(["tools", "allow", "web_search", "--confirm"])
    assert allow.command == "tools"
    assert allow.tools_command == "allow"
    assert allow.name == "web_search"
    assert allow.confirm is True
    listed = parser.parse_args(["tools"])
    assert listed.tools_command in {None, "list"}
    opened = parser.parse_args(["ui", "--port", "9", "--open"])
    assert opened.port == 9
    assert opened.open_browser is True

    assert main(["--help"]) == 0
    help_text = capsys.readouterr().out
    for name in ("ui", "config", "vault", "tools", "status", "receipts"):
        assert name in help_text
    assert "Serve the local web UI" in help_text

    assert main(["config", "--help"]) == 0
    config_help = capsys.readouterr().out
    assert "show" in config_help and "set" in config_help

    assert main(["vault", "--help"]) == 0
    assert "purge" in capsys.readouterr().out
    assert main(["tools", "allow", "--help"]) == 0
    assert "confirm" in capsys.readouterr().out

    def explode(key: str, value: Any) -> None:
        raise AssertionError(f"writer called for {key}")

    monkeypatch.setattr(cli, "write_config_value", explode)
    assert main(["config", "set", "not_a_setting", "1"]) == 2
    assert "unknown" in capsys.readouterr().err
    assert main(["config", "set", "enabled_gate", "maybe"]) == 2
    assert "expects" in capsys.readouterr().err

    monkeypatch.setattr(cli, "load_tools_advice", lambda: None)
    assert main(["tools"]) == 1
    assert "tools_advice unavailable" in capsys.readouterr().err

    stub = _Vault()
    monkeypatch.setattr(ui, "build_vault", lambda: stub)
    assert main(["vault", "list"]) == 0
    assert "session_id=s1" in capsys.readouterr().out
    assert main(["vault", "purge"]) == 0
    assert stub.purged == [None]
    assert _RAW not in capsys.readouterr().out


def test_build_vault_prefers_the_live_gate_vault(monkeypatch: pytest.MonkeyPatch) -> None:
    """The dashboard API runs in the gateway process: show the vault the gate mints into."""
    import eu_pii

    class _LiveVault:
        persisted = False

        def list_sessions(self) -> list[dict[str, Any]]:
            return [{"session_id": "live-s1", "entries": 2, "last_used_at": 1.0}]

    monkeypatch.setattr(eu_pii, "_STATE", types.SimpleNamespace(vault=_LiveVault()), raising=False)
    assert ui.build_vault().list_sessions() == [{"session_id": "live-s1", "entries": 2, "last_used_at": 1.0}]
