"""``hermes eu-pii {status,fetch-model,test,receipts}`` and ``python -m eu_pii`` handlers.

``setup_cli(parser)`` receives the argparse subparser for ``hermes eu-pii`` and must add
subcommands ``status``, ``fetch-model``, ``test``, ``receipts`` (each with ``--json`` where
sensible) and call ``parser.set_defaults(func=handle_cli)``.

``cmd_test`` never writes to the production receipts.jsonl.

Settings come from :func:`bind_settings` (filled by ``register``) when the plugin is loaded.
Otherwise they are read from ``$HERMES_HOME/config.yaml`` → ``plugins.entries.eu-pii.settings``,
filled in with the manifest defaults. Any Hermes import is local and guarded so this module
imports in a venv that does not ship Hermes.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from .gate import Policy, PolicyError, PrivacyGate, is_local_endpoint
from .onnx_ner import ModelVerificationError, OnnxNerDetector, fetch_model, model_dir, verify_model
from .receipts import ReceiptSchemaError, ReceiptWriter

__all__ = [
    "setup_cli",
    "handle_cli",
    "main",
    "cmd_status",
    "cmd_fetch_model",
    "cmd_test",
    "cmd_receipts",
]

SETTINGS_DEFAULTS: dict[str, Any] = {
    "enabled_gate": True,
    "policy_path": "",
    "fail_mode": "block",
    "model_preset": "bardsai-v1",
    "ner_timeout_ms": 1500,
    "local_base_url": "",
    "local_model": "",
    "local_timeout_s": 60,
    "rehydrate_responses": True,
    "rehydrate_allowlist_tools": [],
    "receipts_max_mb": 25,
}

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
    return _read_yaml(_hermes_home() / "config.yaml")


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
        return merged
    merged = dict(SETTINGS_DEFAULTS)
    merged.update(_plugin_settings(_load_user_config()))
    allow = merged.get("rehydrate_allowlist_tools")
    if isinstance(allow, tuple):
        merged["rehydrate_allowlist_tools"] = list(allow)
    elif not isinstance(allow, list):
        merged["rehydrate_allowlist_tools"] = []
    return merged


def _policy(settings: Mapping[str, Any]) -> Policy:
    raw = settings.get("policy_path") or ""
    path = str(raw).strip()
    return Policy.load(path or None)


def _gate(settings: Mapping[str, Any]) -> PrivacyGate:
    """A gate for CLI inspection. Callers must not attach a :class:`ReceiptWriter`."""
    policy = _policy(settings)
    preset = str(settings.get("model_preset") or "bardsai-v1")
    timeout = int(settings.get("ner_timeout_ms") or 1500)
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
    receipts.add_argument("--verify", action="store_true", help="Check the schema of every line")
    receipts.add_argument("--json", action="store_true", help="Print a JSON object")
    receipts.set_defaults(func=handle_cli, command="receipts")

    parser.set_defaults(func=handle_cli)


def handle_cli(args: argparse.Namespace) -> int:
    """Dispatch parsed args to the command handler (ctx.register_cli_command handler_fn)."""
    command = getattr(args, "command", None)
    handler = {
        "status": cmd_status,
        "fetch-model": cmd_fetch_model,
        "test": cmd_test,
        "receipts": cmd_receipts,
    }.get(str(command or ""))
    if handler is None:
        print("eu-pii: choose status, fetch-model, test, or receipts", file=sys.stderr)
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


def cmd_status(args: argparse.Namespace) -> int:
    """Model verification, policy version/digest, fail_mode, local endpoint probe, aux warnings."""
    settings = current_settings()
    preset = str(settings.get("model_preset") or "bardsai-v1")
    try:
        model = verify_model(preset)
    except Exception as exc:
        model = {"ok": False, "preset": preset, "dir": "", "errors": [type(exc).__name__]}
    policy_version = ""
    policy_version_string = ""
    policy_error = ""
    try:
        policy = _policy(settings)
        policy_version = policy.version
        policy_version_string = policy.version_string
    except (PolicyError, OSError) as exc:
        policy_error = type(exc).__name__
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
    for warning in warnings:
        print(warning, file=sys.stderr)
    payload = {
        "enabled_gate": bool(settings.get("enabled_gate", True)),
        "fail_mode": str(settings.get("fail_mode") or "block"),
        "model_preset": preset,
        "model": model,
        "policy_version": policy_version,
        "policy_version_string": policy_version_string,
        "policy_error": policy_error,
        "local_base_url": base,
        "local_reachable": reachable,
        "local_endpoint_rejected": rejected,
        "local_model": local_model,
        "local_model_missing": model_missing,
        "rehydrate_responses": bool(settings.get("rehydrate_responses", True)),
        "warnings": warnings,
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    errors = model.get("errors") if isinstance(model, dict) else None
    error_count = len(errors) if isinstance(errors, list) else 0
    print(f"model_ok={'yes' if model.get('ok') else 'no'}")
    print(f"model_preset={preset}")
    print(f"model_dir={model.get('dir', '')}")
    print(f"model_errors={error_count}")
    print(f"policy_version={policy_version_string or policy_error or '(unavailable)'}")
    print(f"fail_mode={payload['fail_mode']}")
    print(f"enabled_gate={'yes' if payload['enabled_gate'] else 'no'}")
    print(f"local_base_url={base or '(unset)'}")
    print(f"local_reachable={'yes' if reachable else 'no'}")
    print(f"local_endpoint_rejected={'yes' if rejected else 'no'}")
    print(f"local_model={local_model or '(empty)'}")
    print(f"local_model_missing={'yes' if model_missing else 'no'}")
    print(f"rehydrate_responses={'yes' if payload['rehydrate_responses'] else 'no'}")
    return 0


def cmd_fetch_model(args: argparse.Namespace) -> int:
    """Download + verify the pinned model (``onnx_ner.fetch_model``) and write the manifest."""
    settings = current_settings()
    preset = str(args.preset or settings.get("model_preset") or "bardsai-v1")
    progress = None if getattr(args, "json", False) else (lambda line: print(line))
    try:
        root = fetch_model(preset, force=bool(args.force), progress=progress)
        timeout = int(settings.get("ner_timeout_ms") or 1500)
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


def cmd_receipts(args: argparse.Namespace) -> int:
    """Print/filter ``receipts.jsonl`` (``--tail``, ``--verdict``) and ``--verify`` the schema.

    ``--verify`` reads the log as raw lines. A malformed line is reported (line number
    and field name only) and the command exits non-zero instead of raising.
    ``--json`` prints one JSON object in either case.
    """
    settings = current_settings()
    writer = ReceiptWriter(max_mb=float(settings.get("receipts_max_mb") or 25))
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
