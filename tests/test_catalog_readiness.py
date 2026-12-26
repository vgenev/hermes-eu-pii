"""Regression tests for catalog-readiness P0/P1/P2 fixes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

import eu_pii
from eu_pii import cli, gate, ui
from eu_pii.onnx_ner import ModelVerificationError
from eu_pii.transports import _refusal_text

PLUGIN_JS = Path(__file__).resolve().parent.parent / "desktop" / "plugin.js"


def test_gate_mode_yaml_off_boolean_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "hermes"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.yaml"
    monkeypatch.setenv("HERMES_HOME", str(cfg_dir))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)

    # Simulate unquoted `gate_mode: off` parsed as Python False by PyYAML 6 (YAML 1.1).
    cfg_path.write_text(
        "plugins:\n  entries:\n    eu-pii:\n      settings:\n        gate_mode: off\n",
        encoding="utf-8",
    )
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["plugins"]["entries"]["eu-pii"]["settings"]["gate_mode"] is False

    assert cli.persisted_settings()["gate_mode"] == "off"
    assert cli._coerce_stored("gate_mode", False) == "off"
    assert cli._normalize_settings({"gate_mode": False})["gate_mode"] == "off"
    assert eu_pii._normalize_gate_mode(False) == "off"

    # Full apply_setting("gate_mode", "off") round-trip through real PyYAML dump/load.
    def _write_unquoted(key: str, value: Any) -> None:
        cfg_path.write_text(
            f"plugins:\n  entries:\n    eu-pii:\n      settings:\n        {key}: {value}\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(cli, "write_config_value", _write_unquoted)
    saved = cli.apply_setting("gate_mode", "off")
    assert saved["gate_mode"] == "off"


def test_named_profile_config_file_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))

    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    assert cli.config_file() == home / "config.yaml"

    monkeypatch.setenv("HERMES_PROFILE", "default")
    assert cli.config_file() == home / "config.yaml"

    monkeypatch.setenv("HERMES_PROFILE", "work")
    assert cli.config_file() == home / "profiles" / "work" / "config.yaml"

    # Reject path traversal in HERMES_PROFILE.
    monkeypatch.setenv("HERMES_PROFILE", "../escape")
    assert cli.config_file() == home / "config.yaml"


def test_settings_from_ctx_and_mode_treat_false_as_off(tmp_path: Path) -> None:
    class _Ctx:
        def __init__(self, values: dict[str, Any]) -> None:
            self.values = values

        def get_config(self, key: str, default: Any = None) -> Any:
            return self.values.get(key, default)

    ctx = _Ctx({"gate_mode": False})
    assert eu_pii._settings_from_ctx(ctx)["gate_mode"] == "off"

    vault = gate.SessionVault()
    plugin = eu_pii._Plugin(
        gate=gate.PrivacyGate(vault=vault),
        vault=vault,
        receipts=eu_pii.ReceiptWriter(tmp_path / "receipts"),
        settings={"enabled_gate": True, "gate_mode": False},
    )
    plugin.ctx = ctx
    assert plugin._mode() == "off"
    ctx.values["gate_mode"] = "enforce"
    assert plugin._mode() == "enforce"
    ctx.values["gate_mode"] = False
    assert plugin._mode() == "off"


def test_on_unload_preserves_persisted_vault_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    vault1 = gate.SessionVault(db_path=db_path)
    token = vault1.get_or_mint("sess-persist", "PERSON", "Иван Георгиев")

    plugin = eu_pii._Plugin(
        gate=gate.PrivacyGate(vault=vault1),
        vault=vault1,
        receipts=eu_pii.ReceiptWriter(tmp_path / "receipts"),
        settings={"persist_vault": True},
    )
    plugin.on_unload()

    # In-memory dicts were dropped, but SQLite rows remain intact.
    assert vault1._sessions == {}
    assert vault1.persisted is False

    vault2 = gate.SessionVault(db_path=db_path)
    try:
        assert vault2.rehydrate("sess-persist", token) == "Иван Георгиев"
    finally:
        vault2.close()


def test_leaves_breaks_early_on_corrupt_model_and_memory_error(tmp_path: Path) -> None:
    calls = {"count": 0}

    class _CorruptDetector:
        timeout_ms = 5000
        model_rev = "corrupt"

        def detect(self, text: str, *, deadline: float | None = None) -> list[Any]:
            calls["count"] += 1
            raise ModelVerificationError("bad sha", reason="checksum")

    vault = gate.SessionVault()
    plugin = eu_pii._Plugin(
        gate=gate.PrivacyGate(vault=vault, detector=_CorruptDetector()),
        vault=vault,
        receipts=eu_pii.ReceiptWriter(tmp_path / "receipts"),
        settings={"enabled_gate": True, "gate_mode": "enforce", "ner_timeout_ms": 5000},
    )
    pairs = [
        (("messages", 0, "content"), "first historical leaf", True),
        (("messages", 1, "content"), "second leaf", False),
        (("messages", 2, "content"), "third leaf", False),
    ]
    leaves = plugin._leaves(pairs, session_id="corrupt-s", rehydrate=False)
    assert calls["count"] == 1
    assert len(leaves) == 1
    assert leaves[0].decision.fail_closed is True
    assert leaves[0].decision.rule_id == "eu_pii.model_checksum_mismatch.fail_closed"

    calls["count"] = 0

    class _OomDetector:
        timeout_ms = 5000
        model_rev = "oom"

        def detect(self, text: str, *, deadline: float | None = None) -> list[Any]:
            calls["count"] += 1
            raise MemoryError("out of memory")

    plugin.gate.detector = _OomDetector()
    leaves_oom = plugin._leaves(pairs, session_id="oom-s", rehydrate=False)
    assert calls["count"] == 1
    assert len(leaves_oom) == 1
    assert leaves_oom[0].decision.fail_closed is True
    assert leaves_oom[0].decision.rule_id == "eu_pii.model_error.fail_closed"


def test_privacy_gate_decide_reraises_keyboard_interrupt() -> None:
    class _InterruptDetector:
        timeout_ms = 5000
        model_rev = "int"

        def detect(self, text: str, *, deadline: float | None = None) -> list[Any]:
            raise KeyboardInterrupt

    pg = gate.PrivacyGate(detector=_InterruptDetector())
    with pytest.raises(KeyboardInterrupt):
        pg.decide("hello world", session_id="kb-int")


def test_model_missing_refusal_includes_fetch_model_hint() -> None:
    msg = _refusal_text("eu_pii.model_missing.fail_closed")
    assert "hermes eu-pii fetch-model" in msg
    tool_msg = eu_pii._tool_block_message("write_file", "eu_pii.model_missing.fail_closed")
    assert "hermes eu-pii fetch-model" in tool_msg
    other = _refusal_text("eu_pii.secret_key.detected")
    assert "fetch-model" not in other


def test_mask_secret_hides_short_values() -> None:
    assert ui.mask_secret("") == "***(len 0)"
    assert ui.mask_secret("A") == "***(len 1)"
    assert ui.mask_secret("Jo") == "***(len 2)"
    assert ui.mask_secret("Abc") == "***(len 3)"
    assert ui.mask_secret("Abcd") == "Ab***(len 4)"


def test_vault_session_closes_temp_vault_but_not_live(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = {"temp": 0, "live": 0}

    class _TempVault:
        persisted = True

        def list_sessions(self) -> list[dict[str, Any]]:
            return []

        def close(self) -> None:
            closed["temp"] += 1

    class _LiveVault:
        persisted = False

        def list_sessions(self) -> list[dict[str, Any]]:
            return []

        def close(self) -> None:
            closed["live"] += 1

    temp = _TempVault()
    monkeypatch.setattr(ui, "_live_vault", lambda: None)
    monkeypatch.setattr(ui, "build_vault", lambda: temp)
    with ui._vault_session() as v:
        assert v is temp
    assert closed["temp"] == 1

    live = _LiveVault()
    monkeypatch.setattr(ui, "_live_vault", lambda: live)
    monkeypatch.setattr(ui, "build_vault", lambda: live)
    with ui._vault_session() as v:
        assert v is live
    assert closed["live"] == 0


def test_plugin_api_sets_no_store_and_catches_panel_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    api_path = Path(__file__).resolve().parent.parent / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("eu_pii_api_test", api_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        client = TestClient(mod.router)

        monkeypatch.setattr(mod.panel, "vault_entries", lambda sid, reveal=False: {"entries": [["[PERSON_1]", "raw"]]})
        resp = client.get("/vault/s1?reveal=1")
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-store"

        def _boom_settings(*args: Any, **kwargs: Any) -> Any:
            raise mod.panel.PanelError(503, {"error": "settings down"})

        monkeypatch.setattr(mod.panel, "set_setting", _boom_settings)
        resp_s = client.post("/settings", json={"key": "gate_mode", "value": "off"})
        assert resp_s.status_code == 503
        assert resp_s.json() == {"error": "settings down"}
        assert resp_s.headers.get("cache-control") == "no-store"

        def _boom_tools(*args: Any, **kwargs: Any) -> Any:
            raise mod.panel.PanelError(502, {"error": "tools down"})

        monkeypatch.setattr(mod.panel, "tools_allow", _boom_tools)
        resp_t = client.post("/tools/allow", json={"tool": "write_file", "add": True, "confirm": False})
        assert resp_t.status_code == 502
        assert resp_t.json() == {"error": "tools down"}
        assert resp_t.headers.get("cache-control") == "no-store"
    finally:
        sys.modules.pop(spec.name, None)


def test_desktop_plugin_catalog_readiness_guards() -> None:
    source = PLUGIN_JS.read_text(encoding="utf-8")
    # Preserve unstaged pane flags.
    assert "collapsible: true" in source
    assert "hideOnly: true" in source
    assert "tabTitleText: () => 'EU PII'" in source
    # P0 #4: palette must not hardcode { enabled_gate: true }.
    assert "applyGateMode('enforce', { enabled_gate: true })" not in source
    assert "applyGateMode('observe', { enabled_gate: true })" not in source
    assert "currentSettings.enabled_gate !== true" in source
    # P1 #8: unconditional useValue in isolated component, ConfirmDialog in inspector, Cmd/Ctrl+R, 404 stop.
    assert "function EuPiiInspectorWithStore" in source
    assert "title: 'Purge this session?'" in source
    assert "Cmd/Ctrl+R" in source
    assert "function pollInterval" in source
    # P1 #10: setup banner when model_ok is false.
    assert "function ModelSetupBanner" in source
    assert "hermes eu-pii fetch-model" in source
    # P2 #13: SettingsTab deletes saved draft key.
    assert "delete next[field.key]" in source
