"""HTTP tests for the desktop plugin router.

Skipped cleanly when FastAPI is not installed. When FastAPI is present but
``httpx`` is not, the route functions are called directly.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from eu_pii import panel

ROOT = Path(__file__).resolve().parent.parent
_API: Any = None
_CLIENT: Any = None
_CLIENT_FAILED = False


def _load_api() -> Any:
    global _API
    if _API is not None:
        return _API
    name = "eu_pii_dashboard_plugin_api"
    path = ROOT / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _API = module
    return module


def test_plugin_api_imports_without_fastapi() -> None:
    module = _load_api()
    if importlib.util.find_spec("fastapi") is None:
        assert not hasattr(module, "router")
    else:
        assert module.router is not None


def _client(module: Any) -> Any:
    global _CLIENT, _CLIENT_FAILED
    if _CLIENT_FAILED:
        return None
    if _CLIENT is not None:
        return _CLIENT
    if importlib.util.find_spec("httpx") is None:
        _CLIENT_FAILED = True
        return None
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(module.router)
    try:
        _CLIENT = TestClient(app)
    except Exception:
        _CLIENT_FAILED = True
        return None
    return _CLIENT


def _unwrap(result: Any) -> tuple[int, Any]:
    status = getattr(result, "status_code", None)
    body = getattr(result, "body", None)
    if isinstance(status, int) and body is not None:
        if isinstance(body, memoryview):
            body = body.tobytes()
        if isinstance(body, bytes):
            return status, json.loads(body.decode("utf-8"))
    return 200, result


def _direct(module: Any, method: str, path: str, params: dict[str, str], body: Any) -> tuple[int, Any]:
    if method == "GET" and path == "/status":
        return _unwrap(module.get_status())
    if method == "GET" and path == "/receipts":
        return _unwrap(module.get_receipts(limit=params.get("limit"), verdict=params.get("verdict")))
    if method == "GET" and path == "/vault":
        return _unwrap(module.get_vault())
    if method == "GET" and path.startswith("/vault/"):
        session_id = path[len("/vault/") :]
        return _unwrap(module.get_vault_session(session_id, reveal=params.get("reveal")))
    if method == "POST" and path == "/vault/purge":
        return _unwrap(module.post_vault_purge(body if isinstance(body, dict) else {}))
    if method == "GET" and path == "/tools":
        return _unwrap(module.get_tools())
    if method == "POST" and path == "/tools/allow":
        return _unwrap(module.post_tools_allow(body if isinstance(body, dict) else {}))
    if method == "GET" and path == "/settings":
        return _unwrap(module.get_settings())
    if method == "POST" and path == "/settings":
        return _unwrap(module.post_settings(body if isinstance(body, dict) else {}))
    raise AssertionError(f"unmapped {method} {path}")


def _request(
    method: str,
    path: str,
    *,
    params: dict[str, str] | None = None,
    json_body: Any = None,
) -> tuple[int, Any]:
    module = _load_api()
    query = params or {}
    client = _client(module)
    if client is not None:
        response = client.request(method, path, params=query, json=json_body)
        return response.status_code, response.json()
    return _direct(module, method, path, query, json_body)


@pytest.fixture
def api() -> Any:
    pytest.importorskip("fastapi")
    module = _load_api()
    assert hasattr(module, "router")
    return module


def test_status_and_receipts_routes(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    del api
    monkeypatch.setattr(
        panel,
        "status",
        lambda: {
            "model_ok": True,
            "policy_version": "v",
            "fail_mode": "block",
            "persisted_vault": False,
            "receipts_path": "/tmp/receipts.jsonl",
        },
    )
    seen: dict[str, Any] = {}

    def grab(limit: int = 200, verdict: str | None = None) -> list[dict[str, Any]]:
        seen["limit"] = limit
        seen["verdict"] = verdict
        return [{"verdict": "block", "ts": "t", "placeholders": 1}]

    monkeypatch.setattr(panel, "receipts", grab)
    status, payload = _request("GET", "/status")
    assert status == 200
    assert payload["model_ok"] is True
    assert "detail" not in payload

    status, payload = _request("GET", "/receipts", params={"limit": "1", "verdict": "block"})
    assert status == 200
    assert seen == {"limit": 1, "verdict": "block"}
    assert payload == {"receipts": [{"verdict": "block", "ts": "t", "placeholders": 1}]}

    status, payload = _request("GET", "/receipts", params={"limit": "nope"})
    assert status == 400
    assert payload == {"error": "limit must be an integer"}
    assert "detail" not in payload

    status, payload = _request("GET", "/receipts", params={"verdict": "x" * 65})
    assert status == 400
    assert payload["error"] == "verdict is too long"


def test_vault_routes(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    del api
    monkeypatch.setattr(panel, "vault_sessions", lambda: {"persisted": False, "sessions": []})

    def entries(session_id: str, reveal: bool = False) -> dict[str, Any]:
        if session_id == "bad id":
            raise panel.PanelError(400, {"error": "invalid session id"})
        return {"entries": [[session_id, "raw" if reveal else "masked"]]}

    monkeypatch.setattr(panel, "vault_entries", entries)
    purged: list[Any] = []

    def purge(session: str | None) -> dict[str, int]:
        purged.append(session)
        return {"removed": 4 if session is None else 1}

    monkeypatch.setattr(panel, "vault_purge", purge)

    status, payload = _request("GET", "/vault")
    assert status == 200
    assert payload == {"persisted": False, "sessions": []}

    status, payload = _request("GET", "/vault/s1")
    assert payload == {"entries": [["s1", "masked"]]}
    status, payload = _request("GET", "/vault/s1", params={"reveal": "1"})
    assert status == 200
    assert payload == {"entries": [["s1", "raw"]]}

    status, payload = _request("GET", "/vault/" + "bad%20id")
    assert status == 400
    assert payload["error"] == "invalid session id"

    status, payload = _request("POST", "/vault/purge", json_body={})
    assert status == 400
    assert payload == {"error": "session is required"}

    status, payload = _request("POST", "/vault/purge", json_body={"session": "s1"})
    assert status == 200
    assert payload == {"removed": 1}
    status, payload = _request("POST", "/vault/purge", json_body={"session": None})
    assert payload == {"removed": 4}
    assert purged == ["s1", None]


def test_tools_and_settings_routes(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    del api
    monkeypatch.setattr(panel, "tools_list", lambda: {"error": "tools_advice unavailable"})
    status, payload = _request("GET", "/tools")
    assert status == 200
    assert payload == {"error": "tools_advice unavailable"}

    def allow(tool: str, add: bool, confirm: bool) -> tuple[int, dict[str, Any]]:
        if tool == "review_tool" and not confirm:
            return 409, {"requires_confirm": True, "reason": "needs a look"}
        if tool == "never_tool":
            return 409, {"error": "never", "advice": "never", "reason": "leaves the machine"}
        return 200, {"rehydrate_allowlist_tools": [tool] if add else []}

    monkeypatch.setattr(panel, "tools_allow", allow)
    status, payload = _request(
        "POST",
        "/tools/allow",
        json_body={"tool": "review_tool", "add": True, "confirm": False},
    )
    assert status == 409
    assert payload == {"requires_confirm": True, "reason": "needs a look"}
    assert "detail" not in payload

    status, payload = _request(
        "POST",
        "/tools/allow",
        json_body={"tool": "never_tool", "add": True, "confirm": True},
    )
    assert status == 409
    assert payload["reason"] == "leaves the machine"
    assert payload["error"] == "never"

    monkeypatch.setattr(panel, "get_settings", lambda: {"current": {"fail_mode": "block"}})
    status, payload = _request("GET", "/settings")
    assert status == 200
    assert payload["current"]["fail_mode"] == "block"

    monkeypatch.setattr(panel, "set_setting", lambda key, value: (200, {"current": {key: value}}))
    status, payload = _request("POST", "/settings", json_body={"value": False})
    assert status == 400
    assert payload == {"error": "key and value are required"}

    status, payload = _request("POST", "/settings", json_body={"key": "enabled_gate", "value": False})
    assert status == 200
    assert payload == {"current": {"enabled_gate": False}}
