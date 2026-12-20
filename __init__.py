"""eu-pii — Hermes Agent privacy & secret egress gate.

Wiring (docs/DESIGN-v0.1.md §1.3) — all callbacks live in this module:

    ctx.register_hook("pre_tool_call", ...)                 scan tool args; None | modify | block
    ctx.register_middleware("llm_request", ...)             rewrite wire api_kwargs before send
    ctx.register_middleware("llm_execution", ...)           wrap next_call(request): block / route_local
    ctx.register_hook("transform_llm_output", ..., hold_stream=True)   re-hydrate [CLASS_N] in replies
    ctx.register_hook("pre_auxiliary_call", ...)            observer: aux-call bypass receipt
    ctx.register_hook("on_session_end", ...)                refresh session vault TTL
    ctx.register_hook("on_session_reset", ...)              evict session vault
    ctx.register_hook("on_session_delete", ...)             evict session vault
    ctx.register_cli_command("eu-pii", ..., setup_fn=cli.setup_cli, handler_fn=cli.handle_cli)
    ctx.on_unload(cleanup)

CRITICAL: Hermes' middleware runner is fail-OPEN — an exception escaping an ``llm_request`` or
``llm_execution`` callback makes Hermes forward the unmodified payload to the provider. Every
callback below MUST catch ``BaseException`` internally and never raise; on internal failure
``llm_execution`` skips ``next_call()`` and returns a transport-valid synthetic refusal object.

A provider exception raised *by* ``next_call`` is re-raised. Hermes only fail-opens when the
callback itself raises before ``next_call``; once the provider has been invoked, the provider
error must stay visible. ``KeyboardInterrupt`` / ``SystemExit`` / ``GeneratorExit`` propagate.
"""

from __future__ import annotations

import importlib.machinery
import sys
from pathlib import Path

# Pytest collects this directory as a test package. Its name is not an identifier
# (hyphen), so pytest imports this file as the top-level module ``__init__`` and
# relative imports fail before any test starts. Give that import a package spec.
if __name__ == "__init__" and not __package__:
    _loader = __spec__.loader if __spec__ is not None else None
    _spec = importlib.machinery.ModuleSpec("eu_pii", _loader, origin=__file__, is_package=True)
    _spec.submodule_search_locations = [str(Path(__file__).resolve().parent)]
    __spec__ = _spec
    __package__ = "eu_pii"
    __path__ = list(_spec.submodule_search_locations)
    if "eu_pii" not in sys.modules:
        sys.modules["eu_pii"] = sys.modules[__name__]
    del _loader, _spec

import copy
import json
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

from . import cli
from .gate import Decision, Policy, PrivacyGate, RouteLocalError, SessionVault, is_local_endpoint, route_local_chat
from .onnx_ner import OnnxNerDetector, model_dir
from .receipts import ReceiptWriter

__all__ = ["register"]

logger = logging.getLogger("eu_pii")

_SOURCE = "eu-pii"
_REDACTED = "[eu-pii]"
_MAX_DECISIONS = 256
_SCAN_KEYS = ("messages", "system", "input", "instructions")
_UNCAUGHT = (KeyboardInterrupt, SystemExit, GeneratorExit)
_VERDICT_RANK = {"allow": 0, "mask_and_forward": 1, "route_local": 2, "block": 3}

_STATE: "_Plugin | None" = None


def _rank(verdict: str) -> int:
    return _VERDICT_RANK.get(verdict, _VERDICT_RANK["block"])


def _propagate(exc: BaseException, *, forwarded: bool = False) -> bool:
    return forwarded or isinstance(exc, _UNCAUGHT)


def _refusal_text(rule_id: str) -> str:
    rule = " ".join(str(rule_id or "eu_pii.model_error.fail_closed").split())
    return f"eu-pii blocked this request ({rule})."


def synthetic_refusal(api_mode: str | None, rule_id: str) -> Any:
    """Transport-valid refusal. The text names ``rule_id`` and never contains payload text."""
    text = _refusal_text(rule_id)
    mode = api_mode or "chat_completions"
    if mode == "anthropic_messages":
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            stop_sequence=None,
            usage=None,
            model="eu-pii",
        )
    if mode == "codex_responses":
        return SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[SimpleNamespace(type="output_text", text=text)],
                )
            ],
            status="completed",
            output_text=text,
            incomplete_details=None,
            error=None,
        )
    if mode == "bedrock_converse":
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
            "stopReason": "end_turn",
        }
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                index=0,
                finish_reason="stop",
                message=SimpleNamespace(
                    role="assistant",
                    content=text,
                    tool_calls=None,
                    refusal=None,
                ),
            )
        ],
        usage=None,
        model="eu-pii",
    )


def _tool_block_message(tool_name: str, rule_id: str) -> str:
    rule = " ".join(str(rule_id or "eu_pii.model_error.fail_closed").split())
    name = " ".join(str(tool_name or "tool").split()) or "tool"
    return f"eu-pii blocked tool {name} ({rule})."


def _walk_strings(value: Any, prefix: tuple[Any, ...] = ()) -> list[tuple[tuple[Any, ...], str]]:
    """String leaves of JSON-like containers, addressed by a path of dict keys / list indexes."""
    if isinstance(value, str):
        return [(prefix, value)]
    found: list[tuple[tuple[Any, ...], str]] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            found.extend(_walk_strings(item, prefix + (key,)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(_walk_strings(item, prefix + (index,)))
    return found


def _assign(root: Any, path: tuple[Any, ...], value: str) -> None:
    cursor = root
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


def _copy_with(root: Any, replacements: list[tuple[tuple[Any, ...], str]]) -> Any:
    copied = copy.deepcopy(root)
    for path, new in replacements:
        if path:
            _assign(copied, path, new)
    return copied


def _json_default(obj: Any) -> str:
    return type(obj).__name__


def _canonical(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        )
        return encoded.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError):
        return b""


def _tie_key(decision: Decision) -> tuple[int, str]:
    tiers = [span.tier for span in decision.spans]
    return (min(tiers) if tiers else 99, decision.rule_id or "")


def _combine(decisions: list[Decision], *, session_id: str) -> Decision:
    if not decisions:
        return Decision(verdict="allow", rule_id="", session_id=session_id)
    best = max(_rank(decision.verdict) for decision in decisions)
    winners = [decision for decision in decisions if _rank(decision.verdict) == best]
    winners.sort(key=_tie_key)
    winner = winners[0]
    classes: dict[str, int] = {}
    spans: list[Any] = []
    latency = 0.0
    model_rev = ""
    fail_closed = False
    for decision in decisions:
        latency += float(decision.latency_ms or 0.0)
        fail_closed = fail_closed or bool(decision.fail_closed)
        if decision.model_rev and not model_rev:
            model_rev = decision.model_rev
        for name, count in decision.entity_classes.items():
            if isinstance(name, str) and isinstance(count, int) and not isinstance(count, bool):
                classes[name] = classes.get(name, 0) + count
        spans.extend(decision.spans)
    return Decision(
        verdict="allow" if best == 0 else winner.verdict,
        rule_id="" if best == 0 else winner.rule_id,
        entity_classes=classes,
        spans=tuple(spans),
        masked_text=None,
        latency_ms=latency,
        session_id=session_id,
        model_rev=model_rev,
        fail_closed=fail_closed,
    )


def _as_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{str(key): _as_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_as_namespace(item) for item in value]
    return value


def _chat_completion(payload: Mapping[str, Any]) -> SimpleNamespace:
    """OpenAI ChatCompletion JSON → the attribute shape ``ChatCompletionsTransport`` accepts."""
    converted = _as_namespace(dict(payload))
    choices = getattr(converted, "choices", None)
    if not isinstance(choices, list) or not choices:
        raise RouteLocalError("local endpoint returned no choices")
    return converted


class _Leaf:
    __slots__ = ("path", "text", "scanned", "decision")

    def __init__(self, path: tuple[Any, ...], text: str, scanned: str, decision: Decision) -> None:
        self.path = path
        self.text = text
        self.scanned = scanned
        self.decision = decision


class _DecisionCache:
    """Bounded LRU of in-flight decisions, keyed by ``api_request_id``.

    Values may hold the pristine request (so ``route_local`` can send it). The cache is the only
    place that request lives, and ``pop`` / ``clear`` / session eviction drop it.
    """

    def __init__(self, max_entries: int = _MAX_DECISIONS) -> None:
        self._max = max_entries
        self._lock = threading.Lock()
        self._items: OrderedDict[str, Decision] = OrderedDict()

    def put(self, key: str, decision: Decision) -> None:
        with self._lock:
            self._items[key] = decision
            self._items.move_to_end(key)
            while len(self._items) > self._max > 0:
                self._items.popitem(last=False)

    def pop(self, key: str) -> Decision | None:
        with self._lock:
            return self._items.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def drop_session(self, session_id: str) -> None:
        with self._lock:
            stale = [key for key, decision in self._items.items() if decision.session_id == session_id]
            for key in stale:
                self._items.pop(key, None)


class _Plugin:
    def __init__(
        self,
        *,
        settings: dict[str, Any],
        gate: PrivacyGate,
        vault: SessionVault,
        receipts: ReceiptWriter,
    ) -> None:
        self.settings = settings
        self.gate = gate
        self.vault = vault
        self.receipts = receipts
        self.decisions = _DecisionCache()

    def _enabled(self) -> bool:
        return bool(self.settings.get("enabled_gate", True))

    def _allowlist(self) -> list[str]:
        raw = self.settings.get("rehydrate_allowlist_tools") or []
        return [str(item) for item in raw] if isinstance(raw, (list, tuple)) else []

    def _model_rev(self) -> str:
        detector = getattr(self.gate, "detector", None)
        rev = getattr(detector, "model_rev", "")
        try:
            if callable(rev):
                rev = rev()
        except Exception:
            return ""
        return rev if isinstance(rev, str) else ""

    def _failure(self, session_id: str, rule_id: str = "eu_pii.model_error.fail_closed") -> Decision:
        return Decision(
            verdict="block",
            rule_id=rule_id,
            entity_classes={},
            spans=(),
            masked_text=None,
            latency_ms=0.0,
            session_id=session_id or "",
            model_rev=self._model_rev(),
            fail_closed=True,
        )

    def _receipt(self, decision: Decision, payload: bytes, tool_name: str) -> None:
        if decision.verdict == "allow" and not self.gate.log_allows:
            return
        verdict = decision.verdict if decision.verdict in _VERDICT_RANK else "block"
        try:
            self.receipts.write(
                verdict=verdict,
                rule_id=str(decision.rule_id or ""),
                entity_classes=dict(decision.entity_classes),
                payload=payload if isinstance(payload, bytes) else b"",
                tool_name=str(tool_name or ""),
                model_rev=str(decision.model_rev or ""),
                policy_version=self.gate.policy.version_string,
                latency_ms=float(decision.latency_ms or 0.0),
            )
        except Exception:
            logger.warning("eu-pii receipt write failed (%s)", type(tool_name).__name__ if False else tool_name)

    def _leaves(self, pairs: list[tuple[tuple[Any, ...], str]], *, session_id: str, rehydrate: bool) -> list[_Leaf]:
        leaves: list[_Leaf] = []
        for path, text in pairs:
            scanned = self.vault.rehydrate(session_id, text) if rehydrate else text
            decision = self.gate.decide(scanned, session_id=session_id, tool_name="")
            leaves.append(_Leaf(path, text, scanned, decision))
        return leaves

    def on_pre_tool_call(
        self,
        tool_name: str = "",
        args: dict[str, Any] | None = None,
        session_id: str = "",
        **_: Any,
    ) -> dict[str, Any] | None:
        """Scan string leaves of ``args``. Block wins over modify. Re-hydrate only allowlisted tools."""
        name = str(tool_name or "")
        try:
            if not self._enabled():
                return None
            payload = args if isinstance(args, dict) else {}
            session = str(session_id or "")
            allowlisted = name in self._allowlist()
            leaves = self._leaves(
                _walk_strings(payload),
                session_id=session,
                rehydrate=allowlisted,
            )
            combined = _combine([leaf.decision for leaf in leaves], session_id=session)
            if combined.verdict != "allow":
                self._receipt(combined, _canonical(payload), f"tool:{name}")
            if combined.fail_closed or _rank(combined.verdict) >= _rank("route_local"):
                return {"action": "block", "message": _tool_block_message(name, combined.rule_id)}
            replacements: list[tuple[tuple[Any, ...], str]] = []
            for leaf in leaves:
                if allowlisted:
                    # Allowlisted local tools receive the raw value. A cloud model must not be
                    # able to expand [CLASS_N] through any other tool.
                    if leaf.scanned != leaf.text:
                        replacements.append((leaf.path, leaf.scanned))
                    continue
                masked = leaf.decision.masked_text
                if leaf.decision.verdict == "mask_and_forward" and isinstance(masked, str) and masked != leaf.text:
                    replacements.append((leaf.path, masked))
            if not replacements:
                return None
            return {"action": "modify", "args": _copy_with(payload, replacements)}
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii pre_tool_call failed closed (%s)", type(exc).__name__)
            rule = "eu_pii.model_error.fail_closed"
            self._receipt(self._failure(str(session_id or ""), rule), b"", f"tool:{name}")
            return {"action": "block", "message": _tool_block_message(name, rule)}

    def _store_failure(self, request_id: str, session_id: str, api_mode: str | None, original: Any) -> None:
        decision = self._failure(session_id, "eu_pii.model_error.fail_closed")
        if isinstance(original, dict):
            decision.original_request = original
        self.decisions.put(request_id, decision)
        mode = api_mode or "chat_completions"
        self._receipt(decision, b"", f"llm:{mode}")

    def on_llm_request(
        self,
        request: dict[str, Any] | None = None,
        original_request: dict[str, Any] | None = None,
        api_request_id: str = "",
        session_id: str = "",
        api_mode: str = "",
        **_: Any,
    ) -> dict[str, Any] | None:
        """Evaluate outbound text. Store the decision; mask, or scrub on block / route_local."""
        request_id = str(api_request_id or "")
        session = str(session_id or "")
        mode = api_mode or "chat_completions"
        try:
            if not self._enabled():
                return None
            current = request if isinstance(request, dict) else {}
            original = original_request if isinstance(original_request, dict) else current
            pairs: list[tuple[tuple[Any, ...], str]] = []
            for key in _SCAN_KEYS:
                if key in current:
                    pairs.extend(_walk_strings(current[key], (key,)))
            leaves = self._leaves(pairs, session_id=session, rehydrate=False)
            combined = _combine([leaf.decision for leaf in leaves], session_id=session)
            combined.original_request = original
            self.decisions.put(request_id, combined)
            if combined.verdict == "allow":
                return None
            self._receipt(combined, _canonical(original), f"llm:{mode}")
            replacements: list[tuple[tuple[Any, ...], str]] = []
            for leaf in leaves:
                if leaf.decision.verdict == "allow" and not leaf.decision.fail_closed:
                    continue
                replacement = leaf.decision.masked_text
                if not isinstance(replacement, str):
                    replacement = _REDACTED
                if replacement != leaf.text:
                    replacements.append((leaf.path, replacement))
            scrubbed = _copy_with(current, replacements) if replacements else copy.deepcopy(current)
            return {"request": scrubbed, "source": _SOURCE, "reason": combined.rule_id}
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii llm_request failed closed (%s)", type(exc).__name__)
            original = original_request if isinstance(original_request, dict) else None
            self._store_failure(request_id, session, mode, original)
            return None

    def _route_local(
        self,
        decision: Decision,
        original_request: dict[str, Any] | None,
        mode: str,
        session_id: str,
    ) -> Any:
        rule = "eu_pii.route_local_unavailable.fail_closed"
        base = str(self.settings.get("local_base_url") or "").strip()
        model = str(self.settings.get("local_model") or "")
        try:
            timeout = float(self.settings.get("local_timeout_s") or 60)
        except (TypeError, ValueError):
            timeout = 60.0
        source = decision.original_request if isinstance(decision.original_request, dict) else original_request
        if not isinstance(source, dict):
            source = {}

        def _unavailable() -> Any:
            failure = self._failure(session_id, rule)
            self._receipt(failure, _canonical(source), f"llm:{mode}")
            return synthetic_refusal(mode, rule)

        if not base:
            return _unavailable()
        try:
            payload = route_local_chat(source, base_url=base, model=model, timeout_s=timeout)
            return _chat_completion(payload)
        except RouteLocalError:
            return _unavailable()
        except Exception:
            logger.warning("eu-pii route_local failed closed")
            return _unavailable()

    def on_llm_execution(
        self,
        request: dict[str, Any] | None = None,
        original_request: dict[str, Any] | None = None,
        next_call: Callable[..., Any] | None = None,
        api_request_id: str = "",
        session_id: str = "",
        api_mode: str = "",
        **_: Any,
    ) -> Any:
        """Forward allow / mask once. Block refuses. ``route_local`` posts the pristine request."""
        forwarded = False
        mode = api_mode or "chat_completions"
        session = str(session_id or "")
        try:
            if not self._enabled():
                forwarded = True
                return next_call(request) if callable(next_call) else synthetic_refusal(mode, "eu_pii.model_error.fail_closed")
            decision = self.decisions.pop(str(api_request_id or ""))
            if decision is None:
                missing = self._failure(session, "eu_pii.model_error.fail_closed")
                self._receipt(missing, b"", f"llm:{mode}")
                return synthetic_refusal(mode, missing.rule_id)
            if decision.verdict in {"allow", "mask_and_forward"} and not decision.fail_closed:
                forwarded = True
                if not callable(next_call):
                    raise RuntimeError("next_call missing")
                return next_call(request)
            if decision.verdict == "route_local" and not decision.fail_closed:
                return self._route_local(decision, original_request, mode, session)
            rule = decision.rule_id or "eu_pii.model_error.fail_closed"
            return synthetic_refusal(mode, rule)
        except BaseException as exc:
            if _propagate(exc, forwarded=forwarded):
                raise
            logger.warning("eu-pii llm_execution failed closed (%s)", type(exc).__name__)
            rule = "eu_pii.model_error.fail_closed"
            self._receipt(self._failure(session, rule), b"", f"llm:{mode}")
            return synthetic_refusal(mode, rule)

    def on_transform_llm_output(
        self,
        response_text: str = "",
        session_id: str = "",
        **_: Any,
    ) -> str | None:
        """Re-hydrate ``[CLASS_N]`` in the final reply when ``rehydrate_responses`` is on."""
        try:
            if not self._enabled() or not self.settings.get("rehydrate_responses", True):
                return None
            if not isinstance(response_text, str):
                return None
            updated = self.vault.rehydrate(str(session_id or ""), response_text)
            if updated == response_text:
                return None
            return updated
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii transform_llm_output failed (%s)", type(exc).__name__)
            return None

    def on_pre_auxiliary_call(
        self,
        aux_task: str = "",
        session_id: str = "",
        base_url: str = "",
        request_messages: list[Any] | None = None,
        system_prompt: str = "",
        **_: Any,
    ) -> None:
        """Observer only. A non-local aux host that sees PII gets a receipt and a warning."""
        task = str(aux_task or "aux")
        try:
            if not self._enabled():
                return None
            if is_local_endpoint(base_url or ""):
                return None
            session = str(session_id or "")
            pairs = _walk_strings(request_messages) if request_messages is not None else []
            if isinstance(system_prompt, str) and system_prompt:
                pairs.append(((), system_prompt))
            leaves = self._leaves(pairs, session_id=session, rehydrate=False)
            if not leaves:
                return None
            combined = _combine([leaf.decision for leaf in leaves], session_id=session)
            if combined.fail_closed:
                logger.warning(
                    "eu-pii could not scan auxiliary task %s (%s)",
                    task,
                    combined.rule_id,
                )
                return None
            if combined.verdict == "allow":
                return None
            texts = [leaf.text for leaf in leaves]
            self._receipt(combined, _canonical(texts), f"aux:{task}")
            logger.warning(
                "eu-pii observed auxiliary bypass of %s (verdict=%s rule_id=%s)",
                task,
                combined.verdict,
                combined.rule_id,
            )
            return None
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii auxiliary observer failed (%s)", type(exc).__name__)
            return None

    def on_session_end(self, session_id: str = "", **_: Any) -> None:
        """Refresh the sliding TTL. Hermes fires this hook per turn on some gateway surfaces."""
        try:
            if self._enabled() and session_id:
                self.vault.rehydrate(str(session_id), "")
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii on_session_end failed (%s)", type(exc).__name__)

    def on_session_reset(self, session_id: str = "", **_: Any) -> None:
        self._evict(session_id)

    def on_session_delete(self, session_id: str = "", **_: Any) -> None:
        self._evict(session_id)

    def _evict(self, session_id: str) -> None:
        try:
            if not session_id:
                return
            session = str(session_id)
            self.vault.evict(session)
            self.decisions.drop_session(session)
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii session eviction failed (%s)", type(exc).__name__)

    def on_unload(self) -> None:
        try:
            self.vault.clear()
            self.decisions.clear()
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii unload failed (%s)", type(exc).__name__)

    def attach(self, ctx: Any) -> None:
        ctx.register_hook("pre_tool_call", self.on_pre_tool_call)
        ctx.register_middleware("llm_request", self.on_llm_request)
        ctx.register_middleware("llm_execution", self.on_llm_execution)
        ctx.register_hook("transform_llm_output", self.on_transform_llm_output, hold_stream=True)
        ctx.register_hook("pre_auxiliary_call", self.on_pre_auxiliary_call)
        ctx.register_hook("on_session_end", self.on_session_end)
        ctx.register_hook("on_session_reset", self.on_session_reset)
        ctx.register_hook("on_session_delete", self.on_session_delete)
        ctx.register_cli_command(
            "eu-pii",
            help="EU PII privacy gate",
            setup_fn=cli.setup_cli,
            handler_fn=cli.handle_cli,
            description="Local EU PII and secret egress gate",
        )
        ctx.on_unload(self.on_unload)


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if value is None:
        return default
    return bool(value)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _settings_from_ctx(ctx: Any) -> dict[str, Any]:
    defaults = cli.SETTINGS_DEFAULTS

    def cfg(key: str, default: Any) -> Any:
        try:
            return ctx.get_config(key, default)
        except Exception:
            return default

    fail_mode = str(cfg("fail_mode", defaults["fail_mode"]) or defaults["fail_mode"])
    if fail_mode not in {"block", "route_local"}:
        fail_mode = "block"
    timeout = _as_int(cfg("ner_timeout_ms", defaults["ner_timeout_ms"]), int(defaults["ner_timeout_ms"]))
    if timeout <= 0:
        timeout = int(defaults["ner_timeout_ms"])
    local_timeout = _as_int(cfg("local_timeout_s", defaults["local_timeout_s"]), int(defaults["local_timeout_s"]))
    if local_timeout <= 0:
        local_timeout = int(defaults["local_timeout_s"])
    max_mb = _as_int(cfg("receipts_max_mb", defaults["receipts_max_mb"]), int(defaults["receipts_max_mb"]))
    return {
        "enabled_gate": _as_bool(cfg("enabled_gate", defaults["enabled_gate"]), True),
        "policy_path": str(cfg("policy_path", defaults["policy_path"]) or ""),
        "fail_mode": fail_mode,
        "model_preset": str(cfg("model_preset", defaults["model_preset"]) or defaults["model_preset"]),
        "ner_timeout_ms": timeout,
        "local_base_url": str(cfg("local_base_url", defaults["local_base_url"]) or ""),
        "local_model": str(cfg("local_model", defaults["local_model"]) or ""),
        "local_timeout_s": local_timeout,
        "rehydrate_responses": _as_bool(cfg("rehydrate_responses", defaults["rehydrate_responses"]), True),
        "rehydrate_allowlist_tools": _as_str_list(cfg("rehydrate_allowlist_tools", [])),
        "receipts_max_mb": max_mb if max_mb > 0 else int(defaults["receipts_max_mb"]),
    }


def register(ctx: Any) -> None:
    """Register eu-pii hooks, middleware, CLI subcommand and unload cleanup with *ctx*."""
    global _STATE
    settings = _settings_from_ctx(ctx)
    cli.bind_settings(settings)
    policy_path = settings["policy_path"].strip()
    policy = Policy.load(policy_path or None)
    preset = settings["model_preset"]
    try:
        directory: Path = model_dir(preset)
    except Exception:
        logger.warning("eu-pii model preset %s is unknown; scans will fail closed", preset)
        directory = Path("/nonexistent/eu-pii-model")
        preset = "bardsai-v1"
    detector = OnnxNerDetector(directory, timeout_ms=int(settings["ner_timeout_ms"]), preset=preset)
    vault = SessionVault()
    gate = PrivacyGate(
        policy=policy,
        detector=detector,
        vault=vault,
        fail_mode=settings["fail_mode"],
    )
    receipts = ReceiptWriter(max_mb=settings["receipts_max_mb"])
    plugin = _Plugin(settings=settings, gate=gate, vault=vault, receipts=receipts)
    _STATE = plugin
    plugin.attach(ctx)
