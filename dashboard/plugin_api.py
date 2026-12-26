"""Desktop plugin API mounted at ``/api/plugins/eu-pii``.

The host loads this module and serves ``router``. JSON matches the loopback UI.
Importing this file does not require FastAPI: when it is missing, no router is defined.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

try:
    from fastapi import APIRouter, Body
    from fastapi.responses import JSONResponse
except ImportError:
    pass
else:
    def _load_panel() -> Any:
        root = Path(__file__).resolve().parents[1]
        pkg_name = "eu_pii"
        pkg = sys.modules.get(pkg_name)
        if pkg is None:
            init_path = (root / "__init__.py").resolve()
            for mod in list(sys.modules.values()):
                mod_file = getattr(mod, "__file__", None)
                if not mod_file:
                    continue
                try:
                    if Path(mod_file).resolve() == init_path:
                        pkg = mod
                        pkg_name = mod.__name__
                        break
                except OSError:
                    continue
        if pkg is None:
            spec = importlib.util.spec_from_file_location(
                pkg_name,
                root / "__init__.py",
                submodule_search_locations=[str(root)],
            )
            if spec is None or spec.loader is None:
                raise ImportError("eu-pii package is not loadable")
            pkg = importlib.util.module_from_spec(spec)
            sys.modules[pkg_name] = pkg
            spec.loader.exec_module(pkg)
        panel_name = pkg_name + ".panel"
        loaded = sys.modules.get(panel_name)
        if loaded is not None:
            return loaded
        spec = importlib.util.spec_from_file_location(panel_name, root / "panel.py")
        if spec is None or spec.loader is None:
            raise ImportError("panel.py is not loadable")
        module = importlib.util.module_from_spec(spec)
        module.__package__ = pkg_name
        sys.modules[panel_name] = module
        spec.loader.exec_module(module)
        return module

    router = APIRouter()
    panel = _load_panel()

    def _json(status: int, payload: dict[str, Any]) -> Any:
        return JSONResponse(status_code=status, content=payload, headers={"Cache-Control": "no-store"})

    def _limit(raw: Any) -> int:
        if raw is None or raw == "":
            return panel.DEFAULT_RECEIPT_LIMIT
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        if isinstance(raw, str) and raw.isdigit():
            return int(raw)
        raise panel.PanelError(400, {"error": "limit must be an integer"})

    def _verdict(raw: Any) -> str | None:
        if raw is None or raw == "":
            return None
        if not isinstance(raw, str) or len(raw) > 64:
            raise panel.PanelError(400, {"error": "verdict is too long"})
        return raw

    def _call(fn: Any) -> Any:
        try:
            result = fn()
        except panel.PanelError as exc:
            return _json(exc.status, dict(exc.payload))
        if isinstance(result, JSONResponse):
            result.headers["Cache-Control"] = "no-store"
            return result
        return _json(200, result)

    @router.get("/status")
    def get_status() -> Any:
        return _call(panel.status)

    @router.get("/receipts")
    def get_receipts(limit: str | None = None, verdict: str | None = None) -> Any:
        def run() -> dict[str, Any]:
            return {"receipts": panel.receipts(_limit(limit), _verdict(verdict))}

        return _call(run)

    @router.get("/vault")
    def get_vault() -> Any:
        return _call(panel.vault_sessions)

    @router.get("/vault/{session_id}")
    def get_vault_session(session_id: str, reveal: str | None = None) -> Any:
        return _call(lambda: panel.vault_entries(session_id, reveal=(reveal == "1")))

    @router.post("/vault/purge")
    def post_vault_purge(body: dict[str, Any] = Body()) -> Any:
        if "session" not in body:
            return _json(400, {"error": "session is required"})
        return _call(lambda: panel.vault_purge(body.get("session")))

    @router.get("/tools")
    def get_tools() -> Any:
        return _call(panel.tools_list)

    @router.post("/tools/allow")
    def post_tools_allow(body: dict[str, Any] = Body()) -> Any:
        def run() -> Any:
            status, payload = panel.tools_allow(body.get("tool"), body.get("add"), body.get("confirm", False))
            return _json(status, payload)

        return _call(run)

    @router.get("/settings")
    def get_settings() -> Any:
        return _call(panel.get_settings)

    @router.post("/settings")
    def post_settings(body: dict[str, Any] = Body()) -> Any:
        if "key" not in body or "value" not in body:
            return _json(400, {"error": "key and value are required"})

        def run() -> Any:
            status, payload = panel.set_setting(body.get("key"), body.get("value"))
            return _json(status, payload)

        return _call(run)

    @router.post("/fetch-model")
    def post_fetch_model() -> Any:
        def run() -> Any:
            status, payload = panel.fetch_model()
            return _json(status, payload)

        return _call(run)
