"""Loopback web UI for eu-pii settings, receipts, the session vault, and tool advice.

``serve`` blocks on ``127.0.0.1`` only. Every request must present the per-run token as
``?t=`` or ``X-EuPii-Token``. The page is one HTML document with inline CSS and JS; it
does not load anything off this machine.

Vault and tools-advice imports stay inside the functions that need them so this module
still runs before those sibling pieces exist.
"""

from __future__ import annotations

import hmac
import json
import re
import secrets
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit
import webbrowser

from . import cli

_LOOPBACK = "127.0.0.1"
_MAX_BODY = 1_048_576
_MAX_RECEIPTS = 100_000
_DEFAULT_RECEIPT_LIMIT = 200
_SESSION_ID = re.compile(r"^[^\s/\\]{1,200}$")
_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>eu-pii</title>
<style>
:root {
  color-scheme: dark;
  --bg: #12110f;
  --panel: #1d1a16;
  --ink: #f4f0e6;
  --muted: #a79d90;
  --line: #3a342c;
  --accent: #e0a15a;
  --danger: #e07a68;
  --ok: #8fbf8a;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.45 "Avenir Next", "Segoe UI", sans-serif;
}
header, main { padding: 1.25rem 1.5rem; }
header {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  border-bottom: 1px solid var(--line);
}
h1 { font-family: Palatino, "Iowan Old Style", Georgia, serif; font-weight: 500; margin: 0; font-size: 1.8rem; }
.kicker {
  margin: 0 0 0.2rem;
  color: var(--muted);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  font-size: 0.72rem;
}
#status-line { margin: 0; color: var(--muted); max-width: 36rem; text-align: right; }
nav { display: flex; gap: 0.4rem; padding: 0.8rem 1.5rem 0; }
nav button, button, input, textarea, select {
  font: inherit;
  color: var(--ink);
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 6px;
}
nav button { padding: 0.45rem 0.8rem; cursor: pointer; }
nav button.active { border-color: var(--accent); color: var(--accent); }
main { display: grid; gap: 0.8rem; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 0.9rem 1rem; }
label { display: block; color: var(--muted); font-size: 0.82rem; margin-bottom: 0.25rem; }
.row { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; }
input, textarea, select { padding: 0.35rem 0.5rem; }
textarea { width: 100%; min-height: 4.5rem; }
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; padding: 0.35rem 0.4rem; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 500; }
button.action { cursor: pointer; padding: 0.35rem 0.7rem; }
button.danger { border-color: var(--danger); color: var(--danger); }
.err { color: var(--danger); }
.ok { color: var(--ok); }
.muted { color: var(--muted); }
</style>
</head>
<body>
<header>
  <div>
    <p class="kicker">127.0.0.1 only</p>
    <h1>eu-pii</h1>
  </div>
  <p id="status-line">Loading status…</p>
</header>
<nav>
  <button type="button" data-tab="settings" class="active">Settings</button>
  <button type="button" data-tab="receipts">Receipts</button>
  <button type="button" data-tab="vault">Vault</button>
  <button type="button" data-tab="tools">Tools</button>
</nav>
<main id="main"></main>
<script>
const token = new URLSearchParams(location.search).get("t") || "";
const main = document.getElementById("main");
const statusLine = document.getElementById("status-line");

function el(tag, attrs, children) {
  const node = document.createElement(tag);
  const fields = attrs || {};
  Object.keys(fields).forEach((key) => {
    if (key === "text") node.textContent = fields[key];
    else if (key === "class") node.className = fields[key];
    else node.setAttribute(key, fields[key]);
  });
  (children || []).forEach((child) => { if (child) node.appendChild(child); });
  return node;
}

function note(text, bad) {
  return el("p", {class: bad ? "err" : "ok", text: text || ""});
}

async function call(method, path, body) {
  const headers = {"X-EuPii-Token": token};
  const options = {method: method, headers: headers};
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  let data = {};
  try { data = await response.json(); } catch (err) { data = {}; }
  return {ok: response.ok, status: response.status, data: data};
}

async function loadStatus() {
  const result = await call("GET", "/api/status");
  if (!result.ok) {
    statusLine.textContent = "Status unavailable";
    return;
  }
  const data = result.data;
  statusLine.textContent = "model " + (data.model_ok ? "ok" : "not ready")
    + " · policy " + (data.policy_version || "unknown")
    + " · fail " + (data.fail_mode || "")
    + " · vault " + (data.persisted_vault ? "on disk" : "memory");
}

function show(node) {
  main.replaceChildren(node);
}

async function showSettings() {
  const result = await call("GET", "/api/settings");
  const wrap = el("div");
  if (!result.ok) {
    wrap.appendChild(note(result.data.error || "Could not load settings", true));
    show(wrap);
    return;
  }
  const current = result.data.current || {};
  (result.data.defs || []).forEach((spec) => {
    const key = spec.key;
    const kind = String(spec.type || "string").toLowerCase();
    const card = el("section", {class: "card"});
    card.appendChild(el("label", {text: key}));
    if (spec.description) card.appendChild(el("p", {class: "muted", text: spec.description}));
    let control;
    if (kind === "boolean" || kind === "bool") {
      control = el("input", {type: "checkbox"});
      control.checked = current[key] === true;
    } else if (kind === "list" || kind === "array" || kind === "dict" || kind === "object" || kind === "mapping") {
      control = el("textarea");
      control.value = JSON.stringify(current[key] === undefined ? spec.default : current[key]);
    } else {
      control = el("input", {type: "text"});
      const value = current[key] === undefined ? spec.default : current[key];
      control.value = value === undefined || value === null ? "" : String(value);
    }
    const message = el("p", {class: "muted", text: ""});
    const save = el("button", {class: "action", type: "button", text: "Save"});
    save.addEventListener("click", async () => {
      let value;
      if (kind === "boolean" || kind === "bool") value = control.checked;
      else if (kind === "integer" || kind === "int" || kind === "number") {
        if (!/^[-]?[0-9]+$/.test(control.value.trim())) {
          message.className = "err";
          message.textContent = "Enter an integer";
          return;
        }
        value = Number(control.value.trim());
      } else if (kind === "list" || kind === "array" || kind === "dict" || kind === "object" || kind === "mapping") {
        try { value = JSON.parse(control.value); }
        catch (err) {
          message.className = "err";
          message.textContent = "Enter JSON";
          return;
        }
      } else value = control.value;
      const saved = await call("POST", "/api/settings", {key: key, value: value});
      message.className = saved.ok ? "ok" : "err";
      message.textContent = saved.ok ? "Saved" : (saved.data.error || "Not saved");
    });
    card.appendChild(control);
    card.appendChild(el("div", {class: "row"}, [save, message]));
    wrap.appendChild(card);
  });
  show(wrap);
}

async function showReceipts() {
  const wrap = el("div");
  const verdict = el("input", {type: "text", placeholder: "verdict"});
  const limit = el("input", {type: "text", value: "200"});
  const table = el("table");
  const message = el("p", {class: "muted", text: ""});
  async function reload() {
    const params = new URLSearchParams();
    if (limit.value.trim()) params.set("limit", limit.value.trim());
    if (verdict.value.trim()) params.set("verdict", verdict.value.trim());
    const result = await call("GET", "/api/receipts?" + params.toString());
    table.replaceChildren();
    if (!result.ok) {
      message.className = "err";
      message.textContent = result.data.error || "Could not load receipts";
      return;
    }
    const rows = result.data.receipts || [];
    message.className = "muted";
    message.textContent = rows.length + " receipt" + (rows.length === 1 ? "" : "s");
    const head = el("tr");
    ["ts", "verdict", "rule_id", "tool_name", "latency_ms"].forEach((name) => {
      head.appendChild(el("th", {text: name}));
    });
    table.appendChild(head);
    rows.forEach((row) => {
      const line = el("tr");
      ["ts", "verdict", "rule_id", "tool_name", "latency_ms"].forEach((name) => {
        const value = row[name];
        line.appendChild(el("td", {text: value === undefined || value === null ? "" : String(value)}));
      });
      table.appendChild(line);
    });
  }
  const button = el("button", {class: "action", type: "button", text: "Load"});
  button.addEventListener("click", reload);
  wrap.appendChild(el("div", {class: "row"}, [verdict, limit, button]));
  wrap.appendChild(message);
  wrap.appendChild(el("div", {class: "card"}, [table]));
  show(wrap);
  reload();
}

function entryTable(entries) {
  const table = el("table");
  const head = el("tr");
  head.appendChild(el("th", {text: "token"}));
  head.appendChild(el("th", {text: "value"}));
  table.appendChild(head);
  (entries || []).forEach((pair) => {
    const line = el("tr");
    line.appendChild(el("td", {text: pair && pair[0] ? String(pair[0]) : ""}));
    line.appendChild(el("td", {text: pair && pair.length > 1 ? String(pair[1]) : ""}));
    table.appendChild(line);
  });
  return table;
}

async function showVault() {
  const wrap = el("div");
  const message = el("p", {class: "muted", text: ""});
  const detail = el("div", {class: "card"});
  const result = await call("GET", "/api/vault");
  if (!result.ok) {
    wrap.appendChild(note(result.data.error || "Vault unavailable", true));
    show(wrap);
    return;
  }
  const persisted = result.data.persisted ? "persisted" : "memory";
  wrap.appendChild(el("p", {
    class: "muted",
    text: "Vault is " + persisted + ". Reveal shows raw values on this machine."
  }));
  const sessions = result.data.sessions || [];
  if (!sessions.length) wrap.appendChild(el("p", {text: "No sessions."}));
  sessions.forEach((session) => {
    const sid = session.session_id || "";
    const card = el("section", {class: "card"});
    card.appendChild(el("p", {
      text: sid + " · " + (session.entries || 0) + " entries · " + (session.last_used_at || "")
    }));
    const reveal = el("input", {type: "checkbox"});
    const load = el("button", {class: "action", type: "button", text: "Entries"});
    const purge = el("button", {class: "action danger", type: "button", text: "Purge"});
    load.addEventListener("click", async () => {
      const path = "/api/vault/" + encodeURIComponent(sid) + (reveal.checked ? "?reveal=1" : "");
      const loaded = await call("GET", path);
      const fallback = note(loaded.data.error || "Could not load entries", true);
      const body = loaded.ok ? entryTable(loaded.data.entries) : fallback;
      detail.replaceChildren(body);
    });
    purge.addEventListener("click", async () => {
      const purged = await call("POST", "/api/vault/purge", {session: sid});
      message.className = purged.ok ? "ok" : "err";
      message.textContent = purged.ok ? ("Removed " + purged.data.removed) : (purged.data.error || "Purge failed");
      if (purged.ok) showVault();
    });
    card.appendChild(el("div", {class: "row"}, [el("label", {text: "Reveal"}), reveal, load, purge]));
    wrap.appendChild(card);
  });
  const purgeAll = el("button", {class: "action danger", type: "button", text: "Purge all"});
  purgeAll.addEventListener("click", async () => {
    if (!window.confirm("Purge every session?")) return;
    const purged = await call("POST", "/api/vault/purge", {session: null});
    message.className = purged.ok ? "ok" : "err";
    message.textContent = purged.ok ? ("Removed " + purged.data.removed) : (purged.data.error || "Purge failed");
    if (purged.ok) showVault();
  });
  wrap.appendChild(el("div", {class: "row"}, [purgeAll, message]));
  wrap.appendChild(detail);
  show(wrap);
}

async function showTools() {
  const wrap = el("div");
  const result = await call("GET", "/api/tools");
  if (result.data && result.data.error) {
    wrap.appendChild(note(result.data.error, true));
    show(wrap);
    return;
  }
  if (!result.ok) {
    wrap.appendChild(note(result.data.error || "Could not load tools", true));
    show(wrap);
    return;
  }
  const table = el("table");
  const head = el("tr");
  ["tool", "toolset", "advice", "reason", ""].forEach((name) => head.appendChild(el("th", {text: name})));
  table.appendChild(head);
  (result.data.tools || []).forEach((row) => {
    const line = el("tr");
    ["tool", "toolset", "advice", "reason"].forEach((name) => {
      const value = row[name];
      line.appendChild(el("td", {text: value === undefined || value === null ? "" : String(value)}));
    });
    const listed = row.in_allowlist === true;
    const button = el("button", {
      class: listed ? "action danger" : "action",
      type: "button",
      text: listed ? "Disallow" : "Allow"
    });
    button.addEventListener("click", async () => {
      const tool = row.tool || "";
      let response = await call("POST", "/api/tools/allow", {tool: tool, add: !listed, confirm: false});
      if (response.status === 409 && response.data.requires_confirm) {
        if (!window.confirm(response.data.reason || "Confirm this tool?")) return;
        response = await call("POST", "/api/tools/allow", {tool: tool, add: true, confirm: true});
      }
      if (!response.ok) {
        window.alert(response.data.reason || response.data.error || "Not changed");
        return;
      }
      showTools();
    });
    const cell = el("td");
    cell.appendChild(button);
    line.appendChild(cell);
    table.appendChild(line);
  });
  wrap.appendChild(el("div", {class: "card"}, [table]));
  show(wrap);
}

const panels = {settings: showSettings, receipts: showReceipts, vault: showVault, tools: showTools};
document.querySelectorAll("nav button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    panels[button.getAttribute("data-tab")]();
  });
});
loadStatus();
showSettings();
</script>
</body>
</html>
"""


class _RequestError(Exception):
    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        self.status = status
        self.payload = payload
        super().__init__(payload.get("error") or str(status))


class _Response:
    def __init__(self, status: int, payload: Any, content_type: str = "application/json") -> None:
        self.status = status
        self.payload = payload
        self.content_type = content_type


class _LoopbackServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


def _require_loopback(host: str) -> str:
    if host != _LOOPBACK:
        raise ValueError("eu-pii ui only binds to 127.0.0.1")
    return host


def _require_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int):
        raise ValueError("port must be an integer")
    if port < 0 or port > 65535:
        raise ValueError("port must be between 0 and 65535")
    return port


def _new_token(token: str | None) -> str:
    if token is None:
        return secrets.token_urlsafe(16)
    if not isinstance(token, str) or not token:
        raise ValueError("token must be a non-empty string")
    return token


def mask_secret(value: object) -> str:
    """Mask a secret string; values of length <= 3 hide all characters."""
    if not isinstance(value, str):
        return "***(unavailable)"
    if len(value) <= 3:
        return f"***(len {len(value)})"
    return f"{value[:2]}***(len {len(value)})"


def _valid_session_id(value: str) -> bool:
    return bool(_SESSION_ID.fullmatch(value)) and value not in {".", ".."}


def receipts_data_dir() -> Path:
    """Directory that holds ``receipts.jsonl``. Tests replace this."""
    from .receipts import _default_data_dir

    return Path(_default_data_dir())


def _live_vault() -> Any:
    pkg = sys.modules.get("eu_pii")
    state = getattr(pkg, "_STATE", None) if pkg is not None else None
    if state is None:
        init_path = (Path(__file__).resolve().parent / "__init__.py").resolve()
        for mod in list(sys.modules.values()):
            mod_file = getattr(mod, "__file__", None)
            if not mod_file:
                continue
            try:
                if Path(mod_file).resolve() == init_path:
                    state = getattr(mod, "_STATE", None)
                    if state is not None:
                        break
            except OSError:
                continue
    live = getattr(state, "vault", None) if state is not None else None
    if live is not None and callable(getattr(live, "list_sessions", None)):
        return live
    return None


@contextmanager
def _vault_session() -> Iterator[Any]:
    """Yield ``build_vault()`` and close it on exit only if it is not the live gate vault."""
    live = _live_vault()
    vault = build_vault()
    try:
        yield vault
    finally:
        if vault is not None and vault is not live:
            close = getattr(vault, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


def build_vault() -> Any:
    """The live gate vault when this process runs the gate, else the persisted vault or a
    RAM ``SessionVault``.

    The dashboard API runs inside the gateway process: the vault the gate mints into is the
    in-memory one, and a fresh RAM vault here would always read as empty. Missing ``gate``
    attributes degrade to ``None`` so the UI can answer before the vault worker lands.
    """
    live = _live_vault()
    if live is not None:
        return live
    try:
        from . import gate
    except ImportError:
        return None
    vault_cls = getattr(gate, "SessionVault", None)
    if vault_cls is None:
        return None
    path_fn = getattr(gate, "vault_db_path", None)
    db_path = None
    if callable(path_fn):
        try:
            db_path = path_fn()
        except Exception:
            db_path = None
    if db_path is not None and Path(db_path).is_file():
        try:
            return vault_cls(db_path=db_path)
        except TypeError:
            pass
        except Exception:
            return None
    try:
        return vault_cls()
    except Exception:
        return None


def _query_one(query: Mapping[str, list[str]], name: str) -> str:
    values = query.get(name) or []
    if not values or not isinstance(values[0], str):
        return ""
    return values[0]


def _receipt_limit(query: Mapping[str, list[str]]) -> int:
    raw = _query_one(query, "limit")
    if raw == "":
        return _DEFAULT_RECEIPT_LIMIT
    if not raw.isdigit():
        raise _RequestError(400, {"error": "limit must be an integer"})
    value = int(raw)
    if value > _MAX_RECEIPTS:
        raise _RequestError(400, {"error": "limit is too large"})
    return value


def _receipt_verdict(query: Mapping[str, list[str]]) -> str | None:
    raw = _query_one(query, "verdict")
    if raw == "":
        return None
    if len(raw) > 64:
        raise _RequestError(400, {"error": "verdict is too long"})
    return raw


def read_receipts(*, limit: int, verdict: str | None) -> list[dict[str, Any]]:
    """Receipts oldest-first (newest last). Unreadable lines are skipped and not logged."""
    path = receipts_data_dir() / "receipts.jsonl"
    try:
        data = path.read_bytes()
    except (FileNotFoundError, OSError):
        return []
    records: list[dict[str, Any]] = []
    for line in data.splitlines():
        if not line.strip():
            continue
        try:
            parsed = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(parsed, dict):
            continue
        if verdict is not None and parsed.get("verdict") != verdict:
            continue
        records.append(parsed)
    if limit <= 0:
        return []
    return records[-limit:]


def _public_session(row: Mapping[str, Any]) -> dict[str, Any]:
    entries = row.get("entries")
    count = entries if isinstance(entries, int) and not isinstance(entries, bool) else 0
    last = row.get("last_used_at")
    if isinstance(last, bool) or not isinstance(last, (str, int, float)):
        shown: Any = None
    else:
        shown = last
    session_id = row.get("session_id")
    return {
        "session_id": session_id if isinstance(session_id, str) else "",
        "entries": count,
        "last_used_at": shown,
    }


def _vault_overview() -> dict[str, Any]:
    with _vault_session() as vault:
        persisted = bool(getattr(vault, "persisted", False)) if vault is not None else False
        method = getattr(vault, "list_sessions", None) if vault is not None else None
        if not callable(method):
            return {"persisted": persisted, "sessions": []}
        try:
            rows = method()
        except Exception as exc:
            raise _RequestError(500, {"error": "vault unavailable"}) from exc
        sessions: list[dict[str, Any]] = []
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, Mapping):
                    sessions.append(_public_session(row))
        return {"persisted": persisted, "sessions": sessions}


def _vault_entries(session_id: str, *, reveal: bool) -> dict[str, Any]:
    with _vault_session() as vault:
        method = getattr(vault, "entries", None) if vault is not None else None
        if not callable(method):
            return {"entries": []}
        try:
            rows = method(session_id)
        except Exception as exc:
            raise _RequestError(500, {"error": "vault unavailable"}) from exc
        entries: list[list[str]] = []
        if not isinstance(rows, list):
            return {"entries": []}
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) < 2:
                continue
            token = row[0] if isinstance(row[0], str) else ""
            raw = row[1]
            shown = raw if reveal and isinstance(raw, str) else mask_secret(raw)
            entries.append([token, shown])
        return {"entries": entries}


def _purge_vault(body: Mapping[str, Any]) -> dict[str, Any]:
    if "session" not in body:
        raise _RequestError(400, {"error": "session is required"})
    session = body.get("session")
    if session is not None and not isinstance(session, str):
        raise _RequestError(400, {"error": "session must be a string or null"})
    if isinstance(session, str) and not _valid_session_id(session):
        raise _RequestError(400, {"error": "invalid session id"})
    with _vault_session() as vault:
        method = getattr(vault, "purge", None) if vault is not None else None
        if not callable(method):
            return {"removed": 0}
        try:
            removed = method(session)
        except Exception as exc:
            raise _RequestError(500, {"error": "vault unavailable"}) from exc
        if isinstance(removed, bool) or not isinstance(removed, int):
            raise _RequestError(500, {"error": "vault unavailable"})
        return {"removed": removed}


def _tools_index() -> _Response:
    module = cli.load_tools_advice()
    advise = getattr(module, "advise", None) if module is not None else None
    if not callable(advise):
        return _Response(200, {"error": "tools_advice unavailable"})
    try:
        rows = advise(cli.persisted_settings())
    except Exception as exc:
        raise _RequestError(200, {"error": "tools_advice unavailable"}) from exc
    if not isinstance(rows, list):
        return _Response(200, {"error": "tools_advice unavailable"})
    return _Response(200, {"tools": rows})


def _tools_allow(body: Mapping[str, Any]) -> dict[str, Any]:
    tool = body.get("tool")
    add = body.get("add")
    confirm = body.get("confirm", False)
    if not isinstance(tool, str):
        raise _RequestError(400, {"error": "tool must be a string"})
    if not isinstance(add, bool) or not isinstance(confirm, bool):
        raise _RequestError(400, {"error": "add and confirm must be boolean"})
    try:
        current = cli.change_allowlist(tool, add=add, confirm=confirm)
    except cli.AllowlistRejected as exc:
        raise _RequestError(409, dict(exc.status_body)) from exc
    except cli.SettingsError as exc:
        raise _RequestError(400, {"error": str(exc)}) from exc
    allow = current.get("rehydrate_allowlist_tools")
    return {"rehydrate_allowlist_tools": list(allow) if isinstance(allow, list) else []}


def _save_setting(body: Mapping[str, Any]) -> dict[str, Any]:
    if "key" not in body or "value" not in body:
        raise _RequestError(400, {"error": "key and value are required"})
    try:
        cli.apply_setting(body.get("key"), body.get("value"))
    except cli.SettingsError as exc:
        raise _RequestError(400, {"error": str(exc)}) from exc
    return cli.settings_view()


def _route_get(path: str, query: Mapping[str, list[str]]) -> _Response:
    if path == "/":
        return _Response(200, _PAGE, "text/html; charset=utf-8")
    if path == "/api/status":
        return _Response(200, cli.status_dict())
    if path == "/api/settings":
        return _Response(200, cli.settings_view())
    if path == "/api/receipts":
        payload = {"receipts": read_receipts(limit=_receipt_limit(query), verdict=_receipt_verdict(query))}
        return _Response(200, payload)
    if path == "/api/vault":
        return _Response(200, _vault_overview())
    if path == "/api/tools":
        return _tools_index()
    prefix = "/api/vault/"
    if path.startswith(prefix):
        session_id = path[len(prefix) :]
        if not _valid_session_id(session_id):
            raise _RequestError(400, {"error": "invalid session id"})
        reveal = _query_one(query, "reveal") == "1"
        return _Response(200, _vault_entries(session_id, reveal=reveal))
    raise _RequestError(404, {"error": "not found"})


def _route_post(path: str, body: Mapping[str, Any]) -> _Response:
    if path == "/api/settings":
        return _Response(200, _save_setting(body))
    if path == "/api/vault/purge":
        return _Response(200, _purge_vault(body))
    if path == "/api/tools/allow":
        return _Response(200, _tools_allow(body))
    raise _RequestError(404, {"error": "not found"})


def _presented_token(headers: Any, query: Mapping[str, list[str]]) -> str:
    header = headers.get("X-EuPii-Token")
    if isinstance(header, str) and header:
        return header
    presented = _query_one(query, "t")
    return presented


def _token_ok(presented: str, expected: str) -> bool:
    if not presented or not expected or len(presented) > 256:
        return False
    try:
        return hmac.compare_digest(presented, expected)
    except (TypeError, ValueError):
        return False


class _UiHandler(BaseHTTPRequestHandler):
    expected_token = ""
    protocol_version = "HTTP/1.1"
    server_version = "eu-pii"
    sys_version = ""

    def version_string(self) -> str:
        return "eu-pii"

    def log_message(self, fmt: str, *args: Any) -> None:
        """Drop access logs. The request line can carry the token and vault paths."""
        return

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def _dispatch(self, method: str) -> None:
        self._responded = False
        try:
            parsed = urlsplit(self.path)
            path = unquote(parsed.path or "/")
            if path != "/" and path.endswith("/"):
                path = path[:-1]
            query = parse_qs(parsed.query, keep_blank_values=False)
            if not _token_ok(_presented_token(self.headers, query), self.expected_token):
                self._send_json(403, {"error": "forbidden"})
                return
            if method == "GET":
                result = _route_get(path, query)
                self._send_result(result)
                return
            if method == "POST":
                result = _route_post(path, self._read_json())
                self._send_result(result)
                return
            self._send_json(405, {"error": "method not allowed"})
        except _RequestError as exc:
            if exc.status == 200:
                self._send_json(200, exc.payload)
            else:
                self._send_json(exc.status, exc.payload)
        except Exception:
            self._send_json(500, {"error": "internal error"})

    def _read_json(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise _RequestError(400, {"error": "expected a JSON object"})
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise _RequestError(400, {"error": "invalid content length"}) from exc
        if length < 0 or length > _MAX_BODY:
            raise _RequestError(400, {"error": "body is too large"})
        try:
            raw = self.rfile.read(length)
        except Exception as exc:
            raise _RequestError(400, {"error": "expected a JSON object"}) from exc
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _RequestError(400, {"error": "expected a JSON object"}) from exc
        if not isinstance(parsed, dict):
            raise _RequestError(400, {"error": "expected a JSON object"})
        return parsed

    def _send_result(self, result: _Response) -> None:
        if result.content_type.startswith("text/html"):
            body = result.payload if isinstance(result.payload, str) else ""
            self._send_bytes(result.status, body.encode("utf-8"), result.content_type)
            return
        self._send_json(result.status, result.payload)

    def _send_json(self, status: int, payload: Any) -> None:
        if self._responded:
            return
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            status = 500
            body = b'{"error":"internal error"}'
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        if self._responded:
            return
        self._responded = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'none'; base-uri 'none'; form-action 'self'",
        )
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


def _handler_class(token: str) -> type[_UiHandler]:
    class Handler(_UiHandler):
        expected_token = token

    return Handler


def make_server(
    *,
    host: str = _LOOPBACK,
    port: int = 0,
    token: str | None = None,
) -> tuple[_LoopbackServer, str, str]:
    """Bind ``host`` (must be ``127.0.0.1``) and return ``(server, token, url)``."""
    bound_host = _require_loopback(host)
    bound_port = _require_port(port)
    auth = _new_token(token)
    server = _LoopbackServer((bound_host, bound_port), _handler_class(auth))
    actual_port = int(server.server_address[1])
    url = f"http://127.0.0.1:{actual_port}/?t={quote(auth, safe='')}"
    return server, auth, url


def serve(
    *,
    host: str = _LOOPBACK,
    port: int = 0,
    token: str | None = None,
    open_browser: bool = False,
) -> int:
    """Print the UI URL and serve until Ctrl-C. Returns ``0``."""
    server, _auth, url = make_server(host=host, port=port, token=token)
    print(url, flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0
