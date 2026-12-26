"""JSON adapters shared by the desktop plugin API.

The loopback UI and the CLI keep their own handlers. This module calls those
helpers and returns plain JSON. It does not import FastAPI or ``http.server``,
and it does not log vault values or receipt lines.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from . import cli, ui
from .onnx_ner import ModelVerificationError, fetch_model as _onnx_fetch_model
from .receipts import ReceiptSchemaError, ReceiptWriter

__all__ = [
    "DEFAULT_RECEIPT_LIMIT",
    "MAX_RECEIPTS",
    "PanelError",
    "fetch_model",
    "get_settings",
    "receipts",
    "set_setting",
    "status",
    "tools_allow",
    "tools_list",
    "vault_entries",
    "vault_purge",
    "vault_sessions",
]

_FETCH_LOCK = threading.Lock()

DEFAULT_RECEIPT_LIMIT = 200
MAX_RECEIPTS = 100_000

_STATUS_KEYS = ("model_ok", "policy_version", "fail_mode", "persisted_vault", "receipts_path")


class PanelError(Exception):
    """A request the adapters refused. ``payload`` is JSON and has no raw PII."""

    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        self.status = status
        self.payload = payload
        super().__init__(str(payload.get("error") or status))


def _from_ui(fn: Any) -> Any:
    try:
        return fn()
    except ui._RequestError as exc:
        raise PanelError(exc.status, dict(exc.payload)) from None


def _receipt_limit(limit: Any) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise PanelError(400, {"error": "limit must be an integer"})
    if limit > MAX_RECEIPTS:
        raise PanelError(400, {"error": "limit is too large"})
    return limit


def _receipt_verdict(verdict: Any) -> str | None:
    if verdict is None or verdict == "":
        return None
    if not isinstance(verdict, str) or len(verdict) > 64:
        raise PanelError(400, {"error": "verdict is too long"})
    return verdict


def status() -> dict[str, Any]:
    """``model_ok``, ``policy_version``, ``fail_mode``, ``persisted_vault``, ``receipts_path``."""
    report = cli.status_dict()
    if not isinstance(report, dict):
        raise PanelError(500, {"error": "status unavailable"})
    return {key: report.get(key) for key in _STATUS_KEYS}


def receipts(limit: int = DEFAULT_RECEIPT_LIMIT, verdict: str | None = None) -> list[dict[str, Any]]:
    """Receipts oldest-first (newest last), via :meth:`ReceiptWriter.read`."""
    checked = _receipt_limit(limit)
    chosen = _receipt_verdict(verdict)
    directory = Path(ui.receipts_data_dir())
    if not (directory / "receipts.jsonl").is_file():
        return []
    try:
        rows = ReceiptWriter(directory).read(tail=checked, verdict=chosen)
    except (OSError, ReceiptSchemaError):
        raise PanelError(500, {"error": "receipts unavailable"}) from None
    if not isinstance(rows, list):
        raise PanelError(500, {"error": "receipts unavailable"})
    return [row for row in rows if isinstance(row, dict)]


def vault_sessions() -> dict[str, Any]:
    """``{"persisted": bool, "sessions": [...]}``."""
    payload = _from_ui(ui._vault_overview)
    if not isinstance(payload, dict):
        raise PanelError(500, {"error": "vault unavailable"})
    return payload


def vault_entries(session_id: str, reveal: bool = False) -> dict[str, Any]:
    """``{"entries": [[token, masked or raw]]}``. Raw values only when ``reveal`` is true."""
    if not isinstance(session_id, str) or not ui._valid_session_id(session_id):
        raise PanelError(400, {"error": "invalid session id"})
    payload = _from_ui(lambda: ui._vault_entries(session_id, reveal=bool(reveal)))
    if not isinstance(payload, dict):
        raise PanelError(500, {"error": "vault unavailable"})
    return payload


def vault_purge(session: str | None) -> dict[str, Any]:
    """``{"removed": n}``. ``None`` purges every session."""
    if session is not None and not isinstance(session, str):
        raise PanelError(400, {"error": "session must be a string or null"})
    payload = _from_ui(lambda: ui._purge_vault({"session": session}))
    if not isinstance(payload, dict):
        raise PanelError(500, {"error": "vault unavailable"})
    return payload


def tools_list() -> dict[str, Any]:
    """``{"tools": [...]}`` or ``{"error": "tools_advice unavailable"}``."""
    module = cli.load_tools_advice()
    advise = getattr(module, "advise", None) if module is not None else None
    if not callable(advise):
        return {"error": "tools_advice unavailable"}
    try:
        rows = advise(cli.persisted_settings())
    except Exception:
        return {"error": "tools_advice unavailable"}
    if not isinstance(rows, list):
        return {"error": "tools_advice unavailable"}
    return {"tools": rows}


def tools_allow(tool: Any, add: Any, confirm: Any) -> tuple[int, dict[str, Any]]:
    """Add or remove a tool. ``409`` is the guardrail body from :class:`cli.AllowlistRejected`."""
    if not isinstance(tool, str):
        return 400, {"error": "tool must be a string"}
    if not isinstance(add, bool) or not isinstance(confirm, bool):
        return 400, {"error": "add and confirm must be boolean"}
    try:
        current = cli.change_allowlist(tool, add=add, confirm=confirm)
    except cli.AllowlistRejected as exc:
        return 409, dict(exc.status_body)
    except cli.SettingsError as exc:
        return 400, {"error": str(exc)}
    allow = current.get("rehydrate_allowlist_tools") if isinstance(current, dict) else None
    listed = [item for item in allow if isinstance(item, str)] if isinstance(allow, list) else []
    return 200, {"rehydrate_allowlist_tools": listed}


def get_settings() -> dict[str, Any]:
    """The ``GET /settings`` body from :func:`cli.settings_view`."""
    view = cli.settings_view()
    if not isinstance(view, dict):
        raise PanelError(500, {"error": "settings unavailable"})
    return view


def set_setting(key: Any, value: Any) -> tuple[int, dict[str, Any]]:
    """Validate and write one setting. ``400`` carries ``{"error": ...}``."""
    try:
        cli.apply_setting(key, value)
    except cli.SettingsError as exc:
        return 400, {"error": str(exc)}
    return 200, get_settings()


def fetch_model() -> tuple[int, dict[str, Any]]:
    """Download and SHA-256 verify the configured model preset (single-flight)."""
    if not _FETCH_LOCK.acquire(blocking=False):
        return 409, {"error": "model download already in progress"}
    try:
        settings = cli.persisted_settings()
        preset = str(settings.get("model_preset") or "bardsai-v1")
        root = _onnx_fetch_model(preset)
        return 200, {"ok": True, "model_preset": preset, "model_dir": str(root)}
    except ModelVerificationError as exc:
        return 500, {"error": f"model verification failed ({exc.reason})"}
    except Exception as exc:
        return 500, {"error": f"model download failed ({type(exc).__name__})"}
    finally:
        _FETCH_LOCK.release()
