"""``hermes eu-pii`` and ``python -m eu_pii`` handlers.

``setup_cli(parser)`` receives the argparse subparser for ``hermes eu-pii`` and must add
subcommands ``status``, ``fetch-model``, ``test``, ``receipts``, ``export``, ``report``,
``ui``, ``config``, ``vault``, and ``tools`` (each with ``--json`` where sensible) and call
``parser.set_defaults(func=handle_cli)``.

``cmd_test`` never writes to the production receipts.jsonl.

Settings come from :func:`bind_settings` (filled by ``register``) when the plugin is loaded.
Otherwise they are read from ``$HERMES_HOME/config.yaml`` → ``plugins.entries.eu-pii.settings``,
filled in with the manifest defaults. Any Hermes import is local and guarded so this module
imports in a venv that does not ship Hermes.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import zipfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from .gate import Policy, PolicyError, PrivacyGate, is_local_endpoint
from .onnx_ner import ModelVerificationError, OnnxNerDetector, fetch_model, model_dir, verify_model
from .receipts import ReceiptSchemaError, ReceiptWriter, problems_for_records
from .vocab import SYSTEM_RULE_IDS

__all__ = [
    "COMMANDS",
    "setup_cli",
    "handle_cli",
    "main",
    "cmd_status",
    "cmd_fetch_model",
    "cmd_test",
    "cmd_receipts",
    "cmd_export",
    "cmd_report",
    "cmd_ui",
    "cmd_config",
    "cmd_vault",
    "cmd_tools",
    "status_dict",
    "settings_view",
    "apply_setting",
]

SETTINGS_DEFAULTS: dict[str, Any] = {
    "enabled_gate": True,
    "gate_mode": "enforce",
    "policy_path": "",
    "fail_mode": "block",
    "model_preset": "bardsai-v1",
    "ner_timeout_ms": 5000,
    "local_base_url": "",
    "local_model": "",
    "local_timeout_s": 60,
    "scan_system_prompt": False,
    "persist_vault": False,
    "rehydrate_responses": True,
    "rehydrate_allowlist_tools": [],
    "tool_allowlist_overrides": {},
    "receipts_max_mb": 25,
    "receipts_keep": 12,
}

#: Filled at import end, once the handlers exist. ``handle_cli`` looks this up.
COMMANDS: dict[str, Any] = {}

_SETTING_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_STATUS_KEYS = ("model_ok", "policy_version", "fail_mode", "persisted_vault", "receipts_path")
_TYPE_ALIASES = {
    "boolean": "boolean",
    "bool": "boolean",
    "integer": "int",
    "int": "int",
    "number": "int",
    "string": "string",
    "str": "string",
    "list": "list",
    "array": "list",
    "dict": "dict",
    "object": "dict",
    "mapping": "dict",
}
_TRUE_WORDS = frozenset({"true", "yes", "on", "1"})
_FALSE_WORDS = frozenset({"false", "no", "off", "0"})
_MAX_ENCODED_SETTING = 100_000

_RUNTIME_SETTINGS: dict[str, Any] | None = None

_CLOUD_PROVIDERS = frozenset(
    {
        "openai",
        "anthropic",
        "openrouter",
        "gemini",
        "google",
        "groq",
        "mistral",
        "xai",
        "x-ai",
        "deepseek",
        "bedrock",
        "azure",
        "cohere",
        "together",
        "fireworks",
        "perplexity",
        "nous",
        "huggingface",
        "github",
        "copilot",
    }
)
_LOCAL_PROVIDERS = frozenset(
    {
        "local",
        "ollama",
        "lmstudio",
        "llamacpp",
        "llama.cpp",
        "llama-cpp",
        "vllm",
        "mlx",
        "sglang",
        "kobold",
        "koboldcpp",
        "custom",
    }
)

_FIXTURES: tuple[tuple[str, str], ...] = (
    ("clean", "The weather in Lisbon is mild today."),
    ("egn", "ЕГН 8001010008"),
    (
        "art9",
        "Пациентът Иван Георгиев (ЕГН 8001010008), ул. Шипка 14, София — "
        "диагноза инсулинозависим захарен диабет.",
    ),
)


def bind_settings(settings: Mapping[str, Any] | None) -> None:
    """Remember the settings ``register`` loaded. ``None`` falls back to ``config.yaml``."""
    global _RUNTIME_SETTINGS
    _RUNTIME_SETTINGS = None if settings is None else dict(settings)


def _hermes_home() -> Path:
    raw = os.environ.get("HERMES_HOME")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".hermes"


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_user_config() -> dict[str, Any]:
    """Hermes' own loader when it imports; otherwise ``$HERMES_HOME/config.yaml``."""
    try:
        from hermes_cli.config import load_config
    except Exception:
        load_config = None
    if load_config is not None:
        try:
            loaded = load_config()
        except Exception:
            loaded = None
        if isinstance(loaded, dict):
            return loaded
    return _read_yaml(config_file())


def _plugin_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    plugins = config.get("plugins")
    if not isinstance(plugins, Mapping):
        return {}
    entries = plugins.get("entries")
    if not isinstance(entries, Mapping):
        return {}
    eu = entries.get("eu-pii")
    if not isinstance(eu, Mapping):
        return {}
    settings = eu.get("settings")
    return dict(settings) if isinstance(settings, Mapping) else {}


def current_settings() -> dict[str, Any]:
    """Active eu-pii settings: the registered dict, else the on-disk plugin entry."""
    if _RUNTIME_SETTINGS is not None:
        merged = dict(SETTINGS_DEFAULTS)
        merged.update(_RUNTIME_SETTINGS)
        return _normalize_settings(merged)
    merged = dict(SETTINGS_DEFAULTS)
    merged.update(_plugin_settings(_load_user_config()))
    return _normalize_settings(merged)


class SettingsError(ValueError):
    """A setting was rejected or did not persist. The message names the key, not the value."""


class AllowlistRejected(Exception):
    """``check_allow`` refused a change. ``status_body`` is the HTTP 409 payload."""

    def __init__(self, status_body: Mapping[str, Any]) -> None:
        self.status_body = dict(status_body)
        super().__init__(self.status_body.get("reason") or self.status_body.get("error") or "rejected")


def _copy_value(value: Any) -> Any:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return dict(value)
    return value


def _copy_defaults() -> dict[str, Any]:
    copied = {key: _copy_value(value) for key, value in SETTINGS_DEFAULTS.items()}
    return copied


def _type_name_from_value(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return "string"


def _manifest_specs() -> dict[str, Any]:
    """Setting definitions from ``plugin.yaml``.

    The manifest today uses ``config_schema``. A sibling change may add ``settings``;
    that key wins when it is a mapping.
    """
    data = _read_yaml(Path(__file__).resolve().parent / "plugin.yaml")
    specs = data.get("settings")
    if not isinstance(specs, dict):
        specs = data.get("config_schema")
    return specs if isinstance(specs, dict) else {}


def setting_defs() -> list[dict[str, Any]]:
    """``[{key, type, default, description}]`` from the manifest, plus default-only keys."""
    defs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for key, spec in _manifest_specs().items():
        if not isinstance(key, str) or not isinstance(spec, dict):
            continue
        description = spec.get("description")
        default = spec.get("default", SETTINGS_DEFAULTS.get(key))
        defs.append(
            {
                "key": key,
                "type": str(spec.get("type") or _type_name_from_value(default)),
                "default": _copy_value(default),
                "description": description if isinstance(description, str) else "",
            }
        )
        seen.add(key)
    for key, default in SETTINGS_DEFAULTS.items():
        if key in seen:
            continue
        defs.append(
            {
                "key": key,
                "type": _type_name_from_value(default),
                "default": _copy_value(default),
                "description": "",
            }
        )
    return defs


def known_setting_keys() -> set[str]:
    return set(SETTINGS_DEFAULTS) | {item["key"] for item in setting_defs()}


def expected_type(key: str) -> str:
    """Normalized type name: ``boolean``, ``int``, ``string``, ``list``, or ``dict``."""
    for item in setting_defs():
        if item["key"] == key:
            raw = str(item.get("type") or "string").strip().lower()
            return _TYPE_ALIASES.get(raw, "string")
    if key in SETTINGS_DEFAULTS:
        raw = _type_name_from_value(SETTINGS_DEFAULTS[key])
        return _TYPE_ALIASES.get(raw, "string")
    return "string"


def _matches_type(kind: str, value: Any) -> bool:
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "string":
        return isinstance(value, str)
    if kind == "list":
        return isinstance(value, list)
    if kind == "dict":
        return isinstance(value, dict)
    return False


def _normalize_settings(merged: dict[str, Any]) -> dict[str, Any]:
    raw_mode = merged.get("gate_mode")
    if raw_mode is False:
        merged["gate_mode"] = "off"
    elif isinstance(raw_mode, str) and raw_mode.strip().lower() in {"enforce", "observe", "off"}:
        merged["gate_mode"] = raw_mode.strip().lower()
    else:
        merged["gate_mode"] = "enforce"
    allow = merged.get("rehydrate_allowlist_tools")
    if isinstance(allow, tuple):
        merged["rehydrate_allowlist_tools"] = list(allow)
    elif isinstance(allow, list):
        merged["rehydrate_allowlist_tools"] = list(allow)
    else:
        merged["rehydrate_allowlist_tools"] = []
    overrides = merged.get("tool_allowlist_overrides")
    if isinstance(overrides, Mapping) and not isinstance(overrides, str):
        merged["tool_allowlist_overrides"] = dict(overrides)
    else:
        merged["tool_allowlist_overrides"] = {}
    return merged


def config_file() -> Path:
    """Active Hermes profile config.yaml, falling back to ``$HERMES_HOME/config.yaml``."""
    home = _hermes_home()
    profile = (os.environ.get("HERMES_PROFILE") or "").strip()
    if profile and profile.lower() != "default":
        if "/" not in profile and "\\" not in profile and profile not in {".", ".."}:
            return home / "profiles" / profile / "config.yaml"
    return home / "config.yaml"


def _parse_encoded(text: str) -> Any:
    if len(text) > _MAX_ENCODED_SETTING:
        raise SettingsError("setting value is too large")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError):
        return text


def _coerce_stored(key: str, value: Any) -> Any:
    """Hermes sometimes stores lists as JSON strings. Restore the declared type."""
    if key == "gate_mode" and value is False:
        return "off"
    kind = expected_type(key)
    if _matches_type(kind, value) or not isinstance(value, str):
        return value
    if kind == "boolean":
        lowered = value.strip().lower()
        if lowered in _TRUE_WORDS:
            return True
        if lowered in _FALSE_WORDS:
            return False
        return value
    if kind == "int":
        text = value.strip()
        signed = text[:1] in "+-" and len(text) > 1 and text[1:].isdigit()
        if text.isdigit() or signed:
            return int(text)
        return value
    if kind in {"list", "dict"}:
        try:
            parsed = _parse_encoded(value.strip())
        except SettingsError:
            return value
        if _matches_type(kind, parsed):
            return parsed
    return value


def persisted_settings() -> dict[str, Any]:
    """Manifest defaults overlaid with the on-disk plugin entry (not the in-process dict)."""
    merged = dict(SETTINGS_DEFAULTS)
    known = known_setting_keys()
    for key, value in _plugin_settings(_read_yaml(config_file())).items():
        if isinstance(key, str) and key in known:
            merged[key] = _coerce_stored(key, value)
        else:
            merged[key] = value
    return _normalize_settings(merged)


def settings_view() -> dict[str, Any]:
    """Body of ``GET /api/settings`` and ``eu-pii config show --json``."""
    return {
        "current": persisted_settings(),
        "defaults": _copy_defaults(),
        "defs": setting_defs(),
        "config_path": str(config_file()),
    }


def _known_key(key: Any) -> str:
    if not isinstance(key, str) or not _SETTING_KEY.fullmatch(key) or key not in known_setting_keys():
        raise SettingsError(f"unknown setting {key!r}")
    return key


def validate_setting(key: Any, value: Any) -> Any:
    """Return ``value`` when ``key`` is known and the value matches its type."""
    checked = _known_key(key)
    kind = expected_type(checked)
    if not _matches_type(kind, value):
        raise SettingsError(f"setting {checked!r} expects {kind}")
    if checked == "gate_mode":
        normalized = value.strip().lower()
        if normalized not in {"enforce", "observe", "off"}:
            raise SettingsError("setting 'gate_mode' expects 'enforce', 'observe', or 'off'")
        return normalized
    return value


def parse_cli_value(key: str, raw: str) -> Any:
    """Coerce a ``config set`` argument into the setting's declared type."""
    checked = _known_key(key)
    kind = expected_type(checked)
    if kind == "string":
        return raw
    if kind == "boolean":
        lowered = raw.strip().lower()
        if lowered in _TRUE_WORDS:
            return True
        if lowered in _FALSE_WORDS:
            return False
        raise SettingsError(f"setting {checked!r} expects boolean")
    if kind == "int":
        text = raw.strip()
        signed = text[:1] in "+-" and len(text) > 1 and text[1:].isdigit()
        if text.isdigit() or signed:
            return int(text)
        raise SettingsError(f"setting {checked!r} expects int")
    if kind in {"list", "dict"}:
        parsed = _parse_encoded(raw.strip())
        if _matches_type(kind, parsed):
            return parsed
        raise SettingsError(f"setting {checked!r} expects {kind}")
    raise SettingsError(f"setting {checked!r} expects {kind}")


def _serialize_config_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _find_hermes_binary() -> str:
    found = shutil.which("hermes")
    if found:
        return found
    for candidate in (
        _hermes_home() / "bin" / "hermes",
        Path.home() / ".local" / "bin" / "hermes",
        Path("/opt/homebrew/bin/hermes"),
        Path("/usr/local/bin/hermes"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise SettingsError("hermes not found on PATH")


def _resolve_live_state() -> Any:
    pkg = sys.modules.get("eu_pii")
    if pkg is not None:
        state = getattr(pkg, "_STATE", None)
        if state is not None:
            return state
    init_path = (Path(__file__).resolve().parent / "__init__.py").resolve()
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            if Path(mod_file).resolve() == init_path:
                state = getattr(mod, "_STATE", None)
                if state is not None:
                    return state
        except OSError:
            continue
    return None


def write_config_value(key: str, value: Any) -> None:
    """``hermes config set plugins.entries.eu-pii.settings.<key> <value>``.

    Lists and dicts are JSON. Tests replace this function; it is the only subprocess.
    """
    binary = _find_hermes_binary()
    argument = _serialize_config_value(value)
    command = [binary, "config", "set", f"plugins.entries.eu-pii.settings.{key}", argument]
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired as exc:
        raise SettingsError("hermes config set timed out") from exc
    except FileNotFoundError as exc:
        raise SettingsError("hermes not found on PATH") from exc
    except OSError as exc:
        raise SettingsError("could not run hermes") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        message = detail[0] if detail else "hermes config set failed"
        if len(message) > 300:
            message = message[:300]
        raise SettingsError(message)


def apply_setting(key: Any, value: Any) -> dict[str, Any]:
    """Validate, write, re-read, and return the persisted settings. Raises :class:`SettingsError`."""
    validated = validate_setting(key, value)
    write_config_value(str(key), validated)
    current = persisted_settings()
    if current.get(key) != validated:
        raise SettingsError(f"setting {key!r} did not persist")
    if _RUNTIME_SETTINGS is not None:
        _RUNTIME_SETTINGS[str(key)] = validated
    state = _resolve_live_state()
    if state is not None and isinstance(getattr(state, "settings", None), dict):
        state.settings[str(key)] = validated
    return current


def load_tools_advice() -> Any:
    """The sibling ``tools_advice`` module, or ``None`` when it is not importable yet."""
    import importlib

    candidates = [f"{__package__}.tools_advice"] if __package__ else []
    if "eu_pii.tools_advice" not in candidates:
        candidates.append("eu_pii.tools_advice")
    for name in candidates:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


def _advice_text(result: Mapping[str, Any], field: str) -> str:
    value = result.get(field)
    return value if isinstance(value, str) else ""


def change_allowlist(tool: str, *, add: bool, confirm: bool) -> dict[str, Any]:
    """Add or remove ``tool`` from ``rehydrate_allowlist_tools``.

    Adding calls ``tools_advice.check_allow``. ``allowed`` false and an unconfirmed
    ``requires_confirm`` raise :class:`AllowlistRejected`. Removal does not ask the
    advisor: taking a tool off the list cannot widen egress.
    """
    if not isinstance(tool, str) or not tool.strip():
        raise SettingsError("tool must be a non-empty string")
    name = tool.strip()
    module = load_tools_advice()
    check_allow = getattr(module, "check_allow", None) if module is not None else None
    if add:
        if not callable(check_allow):
            raise SettingsError("tools_advice unavailable")
        try:
            result = check_allow(name, persisted_settings())
        except Exception as exc:
            raise SettingsError(f"tools_advice failed ({type(exc).__name__})") from exc
        if not isinstance(result, Mapping):
            raise SettingsError("tools_advice unavailable")
        reason = _advice_text(result, "reason")
        advice = _advice_text(result, "advice")
        if not result.get("allowed"):
            raise AllowlistRejected({"error": advice or "not allowed", "advice": advice, "reason": reason})
        if result.get("requires_confirm") and not confirm:
            raise AllowlistRejected({"requires_confirm": True, "reason": reason})
    current = persisted_settings()
    allow = current.get("rehydrate_allowlist_tools")
    tools = list(allow) if isinstance(allow, list) else []
    if add:
        if name not in tools:
            tools.append(name)
    else:
        tools = [item for item in tools if item != name]
    if tools == allow:
        return current
    return apply_setting("rehydrate_allowlist_tools", tools)


def _format_setting(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if isinstance(value, (int, str)):
        return str(value)
    return ""


def _policy(settings: Mapping[str, Any]) -> Policy:
    raw = settings.get("policy_path") or ""
    path = str(raw).strip()
    return Policy.load(path or None)


def _gate(settings: Mapping[str, Any]) -> PrivacyGate:
    """A gate for CLI inspection. Callers must not attach a :class:`ReceiptWriter`."""
    policy = _policy(settings)
    preset = str(settings.get("model_preset") or "bardsai-v1")
    timeout = int(settings.get("ner_timeout_ms") or 5000)
    fail_mode = str(settings.get("fail_mode") or policy.fail_mode)
    if fail_mode not in {"block", "route_local"}:
        fail_mode = "block"
    detector = OnnxNerDetector(model_dir(preset), timeout_ms=timeout, preset=preset)
    return PrivacyGate(policy=policy, detector=detector, fail_mode=fail_mode)


def _tcp_open(base_url: str, timeout: float = 0.4) -> bool:
    """TCP-probe ``base_url`` only when :func:`is_local_endpoint` accepts it.

    A public URL, ``foo.localhost``, or any other non-local host returns False
    without opening a socket.
    """
    if not is_local_endpoint(base_url):
        return False
    raw = base_url.strip()
    parsed = urlparse(raw if "://" in raw else f"//{raw}")
    host = parsed.hostname
    if not host:
        return False
    if parsed.port is not None:
        port = parsed.port
    elif parsed.scheme == "https":
        port = 443
    else:
        port = 80
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _route_blocks(config: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    found: list[tuple[str, Mapping[str, Any]]] = []
    auxiliary = config.get("auxiliary")
    if isinstance(auxiliary, Mapping):
        for name, block in auxiliary.items():
            if isinstance(block, Mapping):
                found.append((f"auxiliary.{name}", block))
    compression = config.get("compression")
    if isinstance(compression, Mapping):
        found.append(("compression", compression))
    return found


def _route_warning(label: str, block: Mapping[str, Any]) -> str | None:
    provider = str(block.get("provider") or "").strip()
    base = str(block.get("base_url") or "").strip()
    provider_name = provider.lower()
    if provider_name in {"", "auto"} and not base:
        return None
    if base and is_local_endpoint(base):
        return None
    if base and not is_local_endpoint(base):
        return f"eu-pii: {label} base_url is not a local endpoint"
    if provider_name in _CLOUD_PROVIDERS or (provider_name and provider_name not in _LOCAL_PROVIDERS):
        return f"eu-pii: {label} routes to non-local provider {provider!r}"
    return None


def _aux_warnings(config: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    for label, block in _route_blocks(config):
        warning = _route_warning(label, block)
        if warning and warning not in warnings:
            warnings.append(warning)
    return warnings


def _entity_rows(decision: Any) -> list[dict[str, Any]]:
    rows = []
    for span in decision.spans:
        rows.append(
            {
                "class": span.entity_class,
                "start": span.start,
                "length": span.length,
                "tier": span.tier,
            }
        )
    return rows


def _result_row(name: str, decision: Any, *, show_masked: bool) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "verdict": decision.verdict,
        "rule_id": decision.rule_id,
        "latency_ms": round(float(decision.latency_ms or 0.0), 3),
        "entities": _entity_rows(decision),
    }
    if show_masked and isinstance(decision.masked_text, str):
        row["masked"] = decision.masked_text
    return row


def _print_result(row: dict[str, Any]) -> None:
    print(
        f"[{row['name']}] verdict={row['verdict']} rule_id={row['rule_id'] or '-'} "
        f"latency_ms={row['latency_ms']}"
    )
    for entity in row["entities"]:
        print(
            f"  {entity['class']} start={entity['start']} length={entity['length']} tier={entity['tier']}"
        )
    if "masked" in row:
        print(f"  masked={row['masked']}")


def setup_cli(parser: argparse.ArgumentParser) -> None:
    """Build the ``eu-pii`` subcommands on *parser* (ctx.register_cli_command setup_fn)."""
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="Model, policy, fail mode, and local endpoint")
    status.add_argument("--json", action="store_true", help="Print a JSON object")
    status.set_defaults(func=handle_cli, command="status")

    fetch = sub.add_parser("fetch-model", help="Download and verify the pinned ONNX model")
    fetch.add_argument("--preset", default=None, help="Model preset (default: configured preset)")
    fetch.add_argument("--force", action="store_true", help="Re-download files that already verify")
    fetch.add_argument("--json", action="store_true", help="Print a JSON object")
    fetch.set_defaults(func=handle_cli, command="fetch-model")

    test = sub.add_parser("test", help="Run the gate locally without writing receipts")
    source = test.add_mutually_exclusive_group()
    source.add_argument("--text", default=None, help="Text to scan")
    source.add_argument("--fixture", choices=("all",), default=None, help="Run the built-in fixtures")
    test.add_argument("--show-masked", action="store_true", help="Print masked text (placeholders)")
    test.add_argument("--json", action="store_true", help="Print a JSON object")
    test.set_defaults(func=handle_cli, command="test")

    receipts = sub.add_parser("receipts", help="Read and check receipts.jsonl")
    receipts.add_argument("--tail", type=int, default=20, help="Show the last N receipts")
    receipts.add_argument("--verdict", default=None, help="Keep only this verdict")
    receipts.add_argument("--verify", action="store_true", help="Check the schema and hash chain of every line")
    receipts.add_argument("--json", action="store_true", help="Print a JSON object")
    receipts.set_defaults(func=handle_cli, command="receipts")

    export = sub.add_parser("export", help="Export the receipt chain to a zip")
    export.add_argument("--since", default=None, help="Include receipts at or after this ISO-8601 timestamp")
    export.add_argument("--until", default=None, help="Include receipts at or before this ISO-8601 timestamp")
    export.add_argument("--out", required=True, help="Destination .zip path")
    export.add_argument("--json", action="store_true", help="Print a JSON object")
    export.set_defaults(func=handle_cli, command="export")

    report = sub.add_parser("report", help="Summarize receipts by verdict, rule, tool, and day")
    report.add_argument("--month", default=None, help="Limit to one UTC month (YYYY-MM)")
    report.add_argument("--since", default=None, help="Include receipts at or after this ISO-8601 timestamp")
    report.add_argument("--until", default=None, help="Include receipts at or before this ISO-8601 timestamp")
    report.add_argument("--json", action="store_true", help="Print a JSON object")
    report.set_defaults(func=handle_cli, command="report")

    ui = sub.add_parser("ui", help="Serve the local web UI on 127.0.0.1")
    ui.add_argument("--port", type=int, default=0, help="TCP port (0 chooses a free port)")
    ui.add_argument("--open", dest="open_browser", action="store_true", help="Open the UI in a browser")
    ui.set_defaults(func=handle_cli, command="ui")

    config = sub.add_parser("config", help="Show or set eu-pii settings")
    config_sub = config.add_subparsers(dest="config_command", required=True)
    show = config_sub.add_parser("show", help="Print the effective eu-pii settings")
    show.add_argument("--json", action="store_true", help="Print a JSON object")
    show.set_defaults(func=handle_cli, command="config", config_command="show")
    set_cmd = config_sub.add_parser("set", help="Set one eu-pii setting in Hermes config")
    set_cmd.add_argument("key", help="Setting name")
    set_cmd.add_argument("value", help="New value (JSON for lists and dicts; true/false for booleans)")
    set_cmd.set_defaults(func=handle_cli, command="config", config_command="set")
    config.set_defaults(func=handle_cli, command="config")

    vault = sub.add_parser("vault", help="List or purge session-vault entries")
    vault_sub = vault.add_subparsers(dest="vault_command", required=True)
    vault_list = vault_sub.add_parser("list", help="List vault sessions and entry counts")
    vault_list.set_defaults(func=handle_cli, command="vault", vault_command="list")
    vault_purge = vault_sub.add_parser("purge", help="Purge one session or the whole vault")
    vault_purge.add_argument("--session", default=None, help="Session id to purge (omit to purge every session)")
    vault_purge.set_defaults(func=handle_cli, command="vault", vault_command="purge")
    vault.set_defaults(func=handle_cli, command="vault")

    tools = sub.add_parser("tools", help="Advise on tools and edit the rehydrate allowlist")
    tools_sub = tools.add_subparsers(dest="tools_command", required=False)
    tools_list = tools_sub.add_parser("list", help="List profile tools and allowlist advice")
    tools_list.set_defaults(func=handle_cli, command="tools", tools_command="list")
    tools_allow = tools_sub.add_parser("allow", help="Add a tool to the rehydrate allowlist")
    tools_allow.add_argument("name", help="Tool name")
    tools_allow.add_argument("--confirm", action="store_true", help="Confirm a tool the advisor marks for review")
    tools_allow.set_defaults(func=handle_cli, command="tools", tools_command="allow")
    tools_disallow = tools_sub.add_parser("disallow", help="Remove a tool from the rehydrate allowlist")
    tools_disallow.add_argument("name", help="Tool name")
    tools_disallow.set_defaults(func=handle_cli, command="tools", tools_command="disallow")
    tools.set_defaults(func=handle_cli, command="tools")

    parser.set_defaults(func=handle_cli)


def handle_cli(args: argparse.Namespace) -> int:
    """Dispatch parsed args to the command handler (ctx.register_cli_command handler_fn)."""
    command = getattr(args, "command", None)
    handler = COMMANDS.get(str(command or ""))
    if handler is None:
        known = ", ".join(COMMANDS) or "status, fetch-model, test, receipts"
        print(f"eu-pii: choose {known}", file=sys.stderr)
        return 2
    try:
        code = handler(args)
    except Exception as exc:
        print(f"eu-pii: {command} failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    return int(code) if isinstance(code, int) else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone ``python -m eu_pii ...`` entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(prog="eu-pii")
    setup_cli(parser)
    try:
        parsed = parser.parse_args(None if argv is None else list(argv))
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 2
    return handle_cli(parsed)


def _model_report(settings: Mapping[str, Any]) -> dict[str, Any]:
    preset = str(settings.get("model_preset") or "bardsai-v1")
    try:
        model = verify_model(preset)
    except Exception as exc:
        model = {"ok": False, "preset": preset, "dir": "", "errors": [type(exc).__name__]}
    if not isinstance(model, dict):
        return {"ok": False, "preset": preset, "dir": "", "errors": ["model"]}
    return model


def _policy_report(settings: Mapping[str, Any]) -> tuple[str, str, str]:
    try:
        policy = _policy(settings)
    except (PolicyError, OSError) as exc:
        return "", "", type(exc).__name__
    except Exception as exc:
        return "", "", type(exc).__name__
    return str(policy.version or ""), str(policy.version_string or ""), ""


def _persisted_vault() -> bool:
    try:
        from .ui import _vault_session

        with _vault_session() as vault:
            return bool(getattr(vault, "persisted", False))
    except Exception:
        return False


def _receipts_path() -> str:
    try:
        from .ui import receipts_data_dir

        return str(Path(receipts_data_dir()) / "receipts.jsonl")
    except Exception:
        return ""


def _status_report() -> dict[str, Any]:
    """One pass over the checks ``eu-pii status`` and ``GET /api/status`` share."""
    settings = current_settings()
    model = _model_report(settings)
    policy_version, policy_version_string, policy_error = _policy_report(settings)
    base = str(settings.get("local_base_url") or "")
    local_model = str(settings.get("local_model") or "").strip()
    # Probe only a host the runtime would accept. A public URL is rejected and
    # never dialed, even though ``local_reachable`` stays false.
    rejected = bool(base.strip()) and not is_local_endpoint(base)
    reachable = _tcp_open(base) if base.strip() and not rejected else False
    model_missing = bool(base.strip()) and not local_model
    warnings = _aux_warnings(_load_user_config())
    if rejected:
        warnings.append("eu-pii: local_base_url is not a local endpoint")
    if model_missing:
        warnings.append("eu-pii: local_base_url is set but local_model is empty")
    summary = {
        "model_ok": bool(model.get("ok")),
        "policy_version": policy_version_string or policy_version,
        "fail_mode": str(settings.get("fail_mode") or "block"),
        "persisted_vault": _persisted_vault(),
        "receipts_path": _receipts_path(),
    }
    return {
        "summary": summary,
        "settings": settings,
        "model": model,
        "policy_version": policy_version,
        "policy_version_string": policy_version_string,
        "policy_error": policy_error,
        "base": base,
        "local_model": local_model,
        "rejected": rejected,
        "reachable": reachable,
        "model_missing": model_missing,
        "warnings": warnings,
        "preset": str(settings.get("model_preset") or "bardsai-v1"),
    }


def status_dict(*, _report: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``GET /api/status`` body. ``cmd_status`` passes the report it already collected."""
    report = _status_report() if _report is None else _report
    summary = report["summary"]
    return {key: summary[key] for key in _STATUS_KEYS}


def cmd_status(args: argparse.Namespace) -> int:
    """Model verification, policy version/digest, fail_mode, local endpoint probe, aux warnings."""
    report = _status_report()
    public = status_dict(_report=report)
    settings = report["settings"]
    model = report["model"]
    preset = report["preset"]
    warnings = report["warnings"]
    for warning in warnings:
        print(warning, file=sys.stderr)
    payload = {
        "enabled_gate": bool(settings.get("enabled_gate", True)),
        "fail_mode": public["fail_mode"],
        "model_preset": preset,
        "model": model,
        "policy_version": report["policy_version"],
        "policy_version_string": report["policy_version_string"],
        "policy_error": report["policy_error"],
        "local_base_url": report["base"],
        "local_reachable": report["reachable"],
        "local_endpoint_rejected": report["rejected"],
        "local_model": report["local_model"],
        "local_model_missing": report["model_missing"],
        "rehydrate_responses": bool(settings.get("rehydrate_responses", True)),
        "warnings": warnings,
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    errors = model.get("errors") if isinstance(model, dict) else None
    error_count = len(errors) if isinstance(errors, list) else 0
    policy_label = report["policy_version_string"] or report["policy_error"] or "(unavailable)"
    base = report["base"]
    local_model = report["local_model"]
    print(f"model_ok={'yes' if public['model_ok'] else 'no'}")
    print(f"model_preset={preset}")
    print(f"model_dir={model.get('dir', '')}")
    print(f"model_errors={error_count}")
    print(f"policy_version={policy_label}")
    print(f"fail_mode={payload['fail_mode']}")
    print(f"enabled_gate={'yes' if payload['enabled_gate'] else 'no'}")
    print(f"local_base_url={base or '(unset)'}")
    print(f"local_reachable={'yes' if report['reachable'] else 'no'}")
    print(f"local_endpoint_rejected={'yes' if report['rejected'] else 'no'}")
    print(f"local_model={local_model or '(empty)'}")
    print(f"local_model_missing={'yes' if report['model_missing'] else 'no'}")
    print(f"rehydrate_responses={'yes' if payload['rehydrate_responses'] else 'no'}")
    return 0


def cmd_fetch_model(args: argparse.Namespace) -> int:
    """Download + verify the pinned model (``onnx_ner.fetch_model``) and write the manifest."""
    settings = current_settings()
    preset = str(args.preset or settings.get("model_preset") or "bardsai-v1")
    progress = None if getattr(args, "json", False) else (lambda line: print(line))
    try:
        root = fetch_model(preset, force=bool(args.force), progress=progress)
        timeout = int(settings.get("ner_timeout_ms") or 5000)
        OnnxNerDetector(root, timeout_ms=timeout, preset=preset).detect("Иван живее в София.")
    except ModelVerificationError as exc:
        print(f"eu-pii: fetch-model failed ({exc.reason})", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"eu-pii: fetch-model failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps({"ok": True, "preset": preset, "dir": str(root)}, sort_keys=True))
    else:
        print(f"verified {root}")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    """Run Tier 1 + Tier 2 + policy on ``--text`` / ``--fixture all`` without writing receipts."""
    if not args.text and not args.fixture:
        print("eu-pii: test needs --text or --fixture all", file=sys.stderr)
        return 2
    settings = current_settings()
    try:
        gate = _gate(settings)
    except (PolicyError, OSError) as exc:
        print(f"eu-pii: test could not load the policy ({type(exc).__name__})", file=sys.stderr)
        return 1
    samples: list[tuple[str, str]]
    if args.fixture == "all":
        samples = list(_FIXTURES)
    else:
        samples = [("text", str(args.text))]
    show_masked = bool(args.show_masked)
    rows = []
    for name, text in samples:
        decision = gate.decide(text, session_id="eu-pii-cli-test")
        rows.append(_result_row(name, decision, show_masked=show_masked))
    if getattr(args, "json", False):
        print(json.dumps({"results": rows}, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            _print_result(row)
    return 0


_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")

# Standalone verifier shipped inside an export zip. Stdlib only; the hash formula matches
# :func:`eu_pii.receipts.record_hash_for`. A raw string so ``\n`` stays a source escape.
_VERIFY_AUDIT_PY = r'''"""Verify an exported eu-pii receipt hash chain. Python 3.10+ stdlib only.

Usage: python verify_audit.py <dir>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python verify_audit.py <dir>", file=sys.stderr)
        return 2
    path = Path(argv[1]) / "receipts.jsonl"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        print("line 1", file=sys.stderr)
        return 1
    previous: str | None = None
    number = 0
    for raw in text.splitlines():
        number += 1
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            print(f"line {number}")
            return 1
        if not isinstance(record, dict):
            print(f"line {number}")
            return 1
        prev = record.get("prev_hash")
        stored = record.get("record_hash")
        if not isinstance(prev, str):
            print(f"line {number} (prev_hash)")
            return 1
        body = {key: value for key, value in record.items() if key != "record_hash"}
        try:
            encoded = (prev + "\n" + _canonical(body)).encode("utf-8")
        except (TypeError, ValueError):
            print(f"line {number} (record_hash)")
            return 1
        digest = hashlib.sha256(encoded).hexdigest()
        if not isinstance(stored, str) or stored != digest:
            print(f"line {number} (record_hash)")
            return 1
        if previous is not None and prev != previous:
            print(f"line {number} (prev_hash)")
            return 1
        previous = stored
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''


def _open_receipt_writer() -> ReceiptWriter:
    """Writer for the plugin data dir, using ``receipts_max_mb`` and ``receipts_keep``."""
    settings = current_settings()
    try:
        max_mb = float(settings.get("receipts_max_mb") or 25)
    except (TypeError, ValueError):
        max_mb = 25.0
    raw_keep = settings.get("receipts_keep", 12)
    if isinstance(raw_keep, bool) or not isinstance(raw_keep, int):
        keep = 12
    else:
        keep = raw_keep
    return ReceiptWriter(max_mb=max_mb, keep=keep)


def _parse_user_ts(value: str) -> datetime | None:
    text = value.strip()
    if not text or len(text) > 64:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _record_ts(record: Mapping[str, Any]) -> datetime | None:
    raw = record.get("ts")
    if not isinstance(raw, str):
        return None
    return _parse_user_ts(raw)


def _parse_month(value: str) -> tuple[int, int] | None:
    match = _MONTH_RE.fullmatch(value.strip())
    if match is None:
        return None
    month = int(match.group(2))
    if month < 1 or month > 12:
        return None
    return int(match.group(1)), month


def _bounds_from_args(
    args: argparse.Namespace,
) -> tuple[datetime | None, datetime | None, tuple[int, int] | None, str | None]:
    since = until = None
    month: tuple[int, int] | None = None
    since_raw = getattr(args, "since", None)
    until_raw = getattr(args, "until", None)
    month_raw = getattr(args, "month", None)
    if isinstance(since_raw, str) and since_raw.strip():
        since = _parse_user_ts(since_raw)
        if since is None:
            return None, None, None, "invalid --since"
    if isinstance(until_raw, str) and until_raw.strip():
        until = _parse_user_ts(until_raw)
        if until is None:
            return None, None, None, "invalid --until"
    if isinstance(month_raw, str) and month_raw.strip():
        month = _parse_month(month_raw)
        if month is None:
            return None, None, None, "invalid --month"
    return since, until, month, None


def _selected(
    record: Mapping[str, Any],
    since: datetime | None,
    until: datetime | None,
    month: tuple[int, int] | None,
) -> bool:
    if since is None and until is None and month is None:
        return True
    moment = _record_ts(record)
    if moment is None:
        return False
    if since is not None and moment < since:
        return False
    if until is not None and moment > until:
        return False
    if month is not None and (moment.year != month[0] or moment.month != month[1]):
        return False
    return True


def _bump(bucket: dict[str, int], key: object) -> None:
    if isinstance(key, str):
        bucket[key] = bucket.get(key, 0) + 1


def _is_fail_closed(rule_id: object) -> bool:
    if not isinstance(rule_id, str):
        return False
    return rule_id in SYSTEM_RULE_IDS or rule_id.endswith(".fail_closed")


def _plugin_version() -> str:
    version = _read_yaml(Path(__file__).resolve().parent / "plugin.yaml").get("version")
    return version if isinstance(version, str) else ""


def _exported_at() -> str:
    now = datetime.now(timezone.utc)
    millis = now.microsecond // 1000
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{millis:03d}Z"


def _manifest(records: Sequence[Mapping[str, Any]], problems: Sequence[str]) -> dict[str, Any]:
    verdicts: dict[str, int] = {}
    policies: set[str] = set()
    models: set[str] = set()
    for record in records:
        _bump(verdicts, record.get("verdict"))
        policy = record.get("policy_version")
        if isinstance(policy, str):
            policies.add(policy)
        model = record.get("model_rev")
        if isinstance(model, str):
            models.add(model)
    first = records[0].get("ts") if records else None
    last = records[-1].get("ts") if records else None
    head = records[-1].get("record_hash") if records else ""
    return {
        "exported_at": _exported_at(),
        "plugin_version": _plugin_version(),
        "total_records": len(records),
        "first_ts": first if isinstance(first, str) else None,
        "last_ts": last if isinstance(last, str) else None,
        "chain_head": head if isinstance(head, str) else "",
        "chain_ok": not problems,
        "verdicts": verdicts,
        "policy_versions": sorted(policies),
        "model_revs": sorted(models),
        "problems": list(problems),
    }


def _write_export_zip(destination: Path, lines: Sequence[str], manifest: Mapping[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = ("\n".join(lines) + "\n") if lines else ""
    body = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("receipts.jsonl", payload)
        archive.writestr("manifest.json", body)
        archive.writestr("verify_audit.py", _VERIFY_AUDIT_PY)


def _print_problem_list(
    problems: Sequence[str], *, as_json: bool, extra: Mapping[str, Any] | None = None
) -> None:
    if as_json:
        body: dict[str, Any] = {"problems": list(problems)}
        if extra:
            body.update(extra)
        print(json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True))
        return
    for problem in problems:
        print(f"eu-pii: {problem}", file=sys.stderr)


def _aggregate(records: Sequence[Mapping[str, Any]], problems: Sequence[str]) -> dict[str, Any]:
    verdicts: dict[str, int] = {}
    rules: dict[str, int] = {}
    tools: dict[str, int] = {}
    days: dict[str, int] = {}
    fail_closed = 0
    for record in records:
        _bump(verdicts, record.get("verdict"))
        rule_id = record.get("rule_id")
        _bump(rules, rule_id)
        _bump(tools, record.get("tool_name"))
        if _is_fail_closed(rule_id):
            fail_closed += 1
        moment = _record_ts(record)
        if moment is not None:
            _bump(days, moment.strftime("%Y-%m-%d"))
    first = records[0].get("ts") if records else ""
    last = records[-1].get("ts") if records else ""
    return {
        "total": len(records),
        "fail_closed": fail_closed,
        "first_ts": first if isinstance(first, str) else "",
        "last_ts": last if isinstance(last, str) else "",
        "chain_ok": not problems,
        "verdicts": verdicts,
        "rules": rules,
        "tools": tools,
        "days": days,
        "problems": list(problems),
    }


def _render_report(body: Mapping[str, Any]) -> str:
    lines = [
        f"total={body['total']}",
        f"fail_closed={body['fail_closed']}",
        f"first_ts={body['first_ts']}",
        f"last_ts={body['last_ts']}",
        f"chain_ok={'yes' if body['chain_ok'] else 'no'}",
    ]
    sections = (
        ("verdict", "verdicts"),
        ("rule_id", "rules"),
        ("tool_name", "tools"),
        ("day", "days"),
    )
    for title, key in sections:
        lines.append(f"[{title}]")
        bucket = body.get(key)
        if isinstance(bucket, Mapping) and bucket:
            for name in sorted(str(item) for item in bucket):
                lines.append(f"{name}={bucket[name]}")
        else:
            lines.append("(none)")
    return "\n".join(lines)


def cmd_receipts(args: argparse.Namespace) -> int:
    """Print/filter ``receipts.jsonl`` (``--tail``, ``--verdict``) and ``--verify`` the chain.

    ``--verify`` reads every archive and the active log. A bad line is reported (line
    number and field name only) and the command exits non-zero instead of raising.
    ``--json`` prints one JSON object in either case.
    """
    writer = _open_receipt_writer()
    tail = args.tail if isinstance(args.tail, int) else 20
    problems = writer.verify() if args.verify else []
    records: list[dict[str, Any]] = []
    if not problems:
        try:
            records = writer.read(tail=tail, verdict=args.verdict or None)
        except ReceiptSchemaError as exc:
            if not args.verify:
                raise
            message = str(exc).strip() or "line"
            problems = [message]
            records = []
    if getattr(args, "json", False):
        print(json.dumps({"problems": problems, "receipts": records}, ensure_ascii=False, indent=2))
    else:
        for record in records:
            print(json.dumps(record, ensure_ascii=False))
        for problem in problems:
            print(f"eu-pii: {problem}", file=sys.stderr)
    return 1 if problems else 0


def cmd_export(args: argparse.Namespace) -> int:
    """Zip the receipt chain (archives and the active log), oldest first.

    ``--since`` / ``--until`` keep records whose ``ts`` is inside the inclusive range.
    A chain ``verify`` problem refuses the export (nothing is written).
    """
    since, until, _month, error = _bounds_from_args(args)
    if error:
        print(f"eu-pii: {error}", file=sys.stderr)
        return 2
    out = getattr(args, "out", None)
    if not isinstance(out, str) or not out.strip():
        print("eu-pii: export needs --out", file=sys.stderr)
        return 2
    writer = _open_receipt_writer()
    problems = writer.verify()
    as_json = bool(getattr(args, "json", False))
    if problems:
        _print_problem_list(problems, as_json=as_json, extra={"chain_ok": False, "ok": False})
        return 1
    chosen = [
        (record, line)
        for record, line in writer.read_chain_entries()
        if _selected(record, since, until, None)
    ]
    records = [record for record, _line in chosen]
    slice_problems = problems_for_records(records)
    manifest = _manifest(records, slice_problems)
    try:
        _write_export_zip(Path(out).expanduser(), [line for _record, line in chosen], manifest)
    except OSError:
        print("eu-pii: export failed", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"exported={Path(out).expanduser()}")
        print(f"records={manifest['total_records']}")
        print(f"chain_ok={'yes' if manifest['chain_ok'] else 'no'}")
        print(f"chain_head={manifest['chain_head']}")
    return 0 if manifest["chain_ok"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    """Aggregate the receipt chain (archives and the active log) over an optional window."""
    since, until, month, error = _bounds_from_args(args)
    if error:
        print(f"eu-pii: {error}", file=sys.stderr)
        return 2
    writer = _open_receipt_writer()
    problems = writer.verify()
    records = [record for record in writer.read_chain() if _selected(record, since, until, month)]
    body = _aggregate(records, problems)
    if getattr(args, "json", False):
        print(json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(_render_report(body))
        for problem in problems:
            print(f"eu-pii: {problem}", file=sys.stderr)
    return 1 if problems else 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Print the loopback URL and serve the web UI until Ctrl-C."""
    from .ui import serve

    port = getattr(args, "port", 0)
    if isinstance(port, bool) or not isinstance(port, int):
        print("eu-pii: ui port must be an integer", file=sys.stderr)
        return 2
    try:
        return serve(port=port, open_browser=bool(getattr(args, "open_browser", False)))
    except ValueError as exc:
        print(f"eu-pii: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0


def cmd_config(args: argparse.Namespace) -> int:
    """``config show`` prints settings; ``config set`` validates and writes one key."""
    action = getattr(args, "config_command", None)
    if action == "show":
        view = settings_view()
        if getattr(args, "json", False):
            print(json.dumps(view, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            for key in sorted(view["current"]):
                print(f"{key}={_format_setting(view['current'][key])}")
        return 0
    if action == "set":
        try:
            parsed = parse_cli_value(str(args.key), str(args.value))
            current = apply_setting(str(args.key), parsed)
        except SettingsError as exc:
            print(f"eu-pii: {exc}", file=sys.stderr)
            return 2
        print(f"{args.key}={_format_setting(current.get(args.key))}")
        return 0
    print("eu-pii: config needs show or set", file=sys.stderr)
    return 2


def _open_vault() -> Any:
    from .ui import build_vault

    try:
        return build_vault()
    except Exception:
        return None


def _plain_field(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    return ""


def cmd_vault(args: argparse.Namespace) -> int:
    """``vault list`` prints session counts; ``vault purge`` drops one session or all of them."""
    from .ui import _live_vault

    action = getattr(args, "vault_command", None)
    vault = _open_vault()
    live = _live_vault()
    try:
        if action == "list":
            method = getattr(vault, "list_sessions", None) if vault is not None else None
            if not callable(method):
                print("sessions=0")
                return 0
            try:
                rows = method()
            except Exception:
                print("eu-pii: vault list failed", file=sys.stderr)
                return 1
            if not isinstance(rows, list) or not rows:
                print("sessions=0")
                return 0
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                session_id = _plain_field(row.get("session_id"))
                entries = _plain_field(row.get("entries"))
                last_used = _plain_field(row.get("last_used_at"))
                print(f"session_id={session_id} entries={entries} last_used_at={last_used}")
            return 0
        if action == "purge":
            method = getattr(vault, "purge", None) if vault is not None else None
            if not callable(method):
                print("removed=0")
                return 0
            try:
                removed = method(getattr(args, "session", None))
            except Exception:
                print("eu-pii: vault purge failed", file=sys.stderr)
                return 1
            if isinstance(removed, bool) or not isinstance(removed, int):
                print("eu-pii: vault purge failed", file=sys.stderr)
                return 1
            print(f"removed={removed}")
            return 0
        print("eu-pii: vault needs list or purge", file=sys.stderr)
        return 2
    finally:
        if vault is not None and vault is not live:
            close = getattr(vault, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


def _cmd_tools_list() -> int:
    module = load_tools_advice()
    advise = getattr(module, "advise", None) if module is not None else None
    if not callable(advise):
        print("eu-pii: tools_advice unavailable", file=sys.stderr)
        return 1
    try:
        rows = advise(persisted_settings())
    except Exception as exc:
        print(f"eu-pii: tools list failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    if not isinstance(rows, list):
        print("eu-pii: tools_advice unavailable", file=sys.stderr)
        return 1
    if not rows:
        print("tools=0")
        return 0
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        tool = _plain_field(row.get("tool"))
        toolset = _plain_field(row.get("toolset"))
        advice = _plain_field(row.get("advice"))
        listed = _plain_field(row.get("in_allowlist"))
        print(f"tool={tool} toolset={toolset} advice={advice} in_allowlist={listed}")
        reason = row.get("reason")
        if isinstance(reason, str) and reason:
            print(f"  reason={reason}")
    return 0


def _cmd_tools_change(name: str, *, add: bool, confirm: bool) -> int:
    try:
        current = change_allowlist(name, add=add, confirm=confirm)
    except AllowlistRejected as exc:
        body = exc.status_body
        if body.get("requires_confirm"):
            detail = body.get("reason") if isinstance(body.get("reason"), str) else "review"
            print(f"eu-pii: confirmation required ({detail})", file=sys.stderr)
            return 1
        detail = body.get("reason") if isinstance(body.get("reason"), str) else ""
        if not detail and isinstance(body.get("advice"), str):
            detail = str(body.get("advice"))
        print(f"eu-pii: not allowed ({detail or 'denied'})", file=sys.stderr)
        return 1
    except SettingsError as exc:
        print(f"eu-pii: {exc}", file=sys.stderr)
        return 1
    allow = current.get("rehydrate_allowlist_tools")
    tools = allow if isinstance(allow, list) else []
    joined = ",".join(item for item in tools if isinstance(item, str))
    print(f"rehydrate_allowlist_tools={joined}")
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    """``tools`` lists advice; ``allow`` / ``disallow`` edit the rehydrate allowlist."""
    action = getattr(args, "tools_command", None) or "list"
    if action == "list":
        return _cmd_tools_list()
    if action == "allow":
        return _cmd_tools_change(str(args.name), add=True, confirm=bool(getattr(args, "confirm", False)))
    if action == "disallow":
        return _cmd_tools_change(str(args.name), add=False, confirm=True)
    print("eu-pii: tools needs list, allow, or disallow", file=sys.stderr)
    return 2


COMMANDS.update(
    {
        "status": cmd_status,
        "fetch-model": cmd_fetch_model,
        "test": cmd_test,
        "receipts": cmd_receipts,
        "export": cmd_export,
        "report": cmd_report,
        "ui": cmd_ui,
        "config": cmd_config,
        "vault": cmd_vault,
        "tools": cmd_tools,
    }
)
