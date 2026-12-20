"""The desktop page exposes Settings and posts one key at a time.

GET ``/settings`` (and a successful POST) is ``cli.settings_view``:

``{"current": {...}, "defaults": {...}, "defs": [{key, type, default, description}], "config_path": "..."}``

POST ``/settings`` body is ``{"key": "<name>", "value": <typed>}``.
Errors are ``{"error": "..."}`` with HTTP 400. A 200 body is the view above
(no ``ok`` field). The page still reads ``error`` and ``ok`` when a body has them.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "desktop" / "plugin.js"


def _source() -> str:
    return PLUGIN.read_text(encoding="utf-8")


def test_settings_tab_is_first() -> None:
    source = _source()
    start = source.index("jsxs(TabsList")
    end = source.index("tab === ", start)
    triggers = re.findall(r"value: '([^']+)'", source[start:end])
    assert triggers == ["settings", "receipts", "vault", "tools"]
    assert "tab === 'settings'" in source
    assert "jsx(SettingsTab" in source


def test_settings_posts_one_key() -> None:
    source = _source()
    assert "queryFn: () => api('/settings')" in source
    assert (
        "api('/settings', { method: 'POST', body: { key: vars.key, value: vars.value } })" in source
    )
    assert "saved.error" in source
    assert "saved.ok" in source


def test_settings_fields_follow_the_payload() -> None:
    source = _source()
    assert "payload.defs" in source
    assert "payload.current" in source
    assert "bardsai-v1" not in source
    assert "tool_allowlist_overrides" not in source
