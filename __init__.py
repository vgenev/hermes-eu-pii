"""eu-pii — Hermes Agent privacy & secret egress gate.

Wiring (docs/DESIGN-v0.1.md §1.3) — all callbacks live in this module:

    ctx.register_hook("pre_tool_call", ...)                 scan tool args; None | modify | block
    ctx.register_middleware("llm_request", ...)             rewrite wire api_kwargs before send
    ctx.register_middleware("llm_execution", ...)           wrap next_call(request): block / route_local
    ctx.register_hook("transform_llm_output", ..., hold_stream=<rehydrate on>)   re-hydrate [CLASS_N] in replies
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
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from . import cli
from . import receipts as _receipts
from .gate import (
    Decision,
    Policy,
    PrivacyGate,
    RouteLocalError,
    SessionVault,
    is_local_endpoint,
    vault_db_path,
)
from .onnx_ner import OnnxNerDetector, model_dir
from .receipts import ReceiptWriter, receipt_problems
from .vocab import Action
# Provider payloads, synthetic refusals, and the local-chat mapping.
from .transports import (
    synthetic_refusal,
    _walk_strings,
    _llm_text_leaves,
    _llm_leaf_entries,
    _masked_json_text,
    _json_unicode_container,
    _post_local_chat,
    _completion_for_mode,
)

__all__ = ["register"]

logger = logging.getLogger("eu_pii")

_SOURCE = "eu-pii"
_REDACTED = "[eu-pii]"
_MAX_DECISIONS = 256
# Per session, not per request. A long chat walks every leaf from the start of the
# transcript; a 512-entry LRU evicts the tail before that tail is read and the next
# turn decides the whole history again. The cap only drops leaves that are no longer
# in the current request.
_MAX_LEAF_DECISIONS = 65536
_SCAN_KEYS = ("messages", "system", "input", "instructions")
_UNCAUGHT = (KeyboardInterrupt, SystemExit, GeneratorExit)
_VERDICT_RANK = {"allow": 0, "mask_and_forward": 1, "route_local": 2, "block": 3}
_GATE_MODES = frozenset({"enforce", "observe", "off"})
_PLACEHOLDER_RE = re.compile(r"\[[A-Z][A-Z0-9_]*_\d+\]")

# A string under one of these keys may itself be JSON. ``json.dumps`` escapes
# non-ASCII as ``\uXXXX``, which hides Cyrillic from the NER unless we decode first.
_JSON_TEXT_KEYS = frozenset({"content", "arguments", "output", "text"})

_STATE: "_Plugin | None" = None


def _rank(verdict: str) -> int:
    return _VERDICT_RANK.get(verdict, _VERDICT_RANK["block"])


def _propagate(exc: BaseException, *, forwarded: bool = False) -> bool:
    return forwarded or isinstance(exc, _UNCAUGHT)


def _tool_block_message(tool_name: str, rule_id: str) -> str:
    rule = " ".join(str(rule_id or "eu_pii.model_error.fail_closed").split())
    name = " ".join(str(tool_name or "tool").split()) or "tool"
    return f"eu-pii blocked tool {name} ({rule})."


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _callable_accepts(fn: Callable[..., Any], name: str) -> bool:
    """True when ``fn`` can take keyword ``name`` (or ``**kwargs``)."""
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in parameters:
        return True
    return any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values())


def _decide_accepts_mint_vault(decide: Callable[..., Any]) -> bool:
    """True when ``decide`` can take ``mint_vault`` (the sibling gate adds it)."""
    return _callable_accepts(decide, "mint_vault")


def _profile_from_data_path(path: Path) -> str:
    """``.../profiles/<name>/plugin-data/...`` → ``<name>``, else ``""``."""
    parts = path.parts
    for index, part in enumerate(parts[:-2]):
        if part == "profiles" and parts[index + 2] == "plugin-data":
            name = parts[index + 1]
            if name and name not in {".", ".."}:
                return name
    return ""


def _active_profile() -> str:
    """Profile stamped on receipts: ``HERMES_PROFILE``, else the data-path name, else ``default``."""
    raw = os.environ.get("HERMES_PROFILE", "")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    try:
        data_path = Path(_receipts._default_data_dir())
    except Exception:
        return "default"
    return _profile_from_data_path(data_path) or "default"


def _assign(root: Any, path: tuple[Any, ...], value: str) -> None:
    cursor = root
    for key in path[:-1]:
        nxt = cursor[key]
        if isinstance(nxt, tuple):
            nxt = list(nxt)
            cursor[key] = nxt
        cursor = nxt
    cursor[path[-1]] = value


def _copy_with(root: Any, replacements: list[tuple[tuple[Any, ...], str]]) -> Any:
    copied = copy.deepcopy(root)
    for path, new in replacements:
        if path:
            _assign(copied, path, new)
    return copied


def _json_default(obj: Any) -> str:
    return type(obj).__name__


def _placeholder_count(payload: Any) -> int:
    """Count ``[CLASS_N]`` tokens in the string leaves of a tool-args payload."""
    total = 0
    try:
        leaves = _walk_strings(payload)
    except Exception:
        return 0
    for item in leaves:
        try:
            text = item[1]
        except Exception:
            continue
        if isinstance(text, str):
            total += len(_PLACEHOLDER_RE.findall(text))
    return total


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


class _LeafDecisionCache:
    """Per-session table of leaf decisions. A hit does not call ``gate.decide``.

    Placeholder numbers belong to one session, so the key is ``(session_id, sha256(text))``
    and the bucket is dropped with the session. Leaves in the current request are
    protected: a ``put`` may evict a leaf that has fallen out of the prompt, and it
    does not evict one this request still has to read. That is what kept a 512-entry
    LRU from thrashing a long transcript (walking oldest-first evicted the cached
    tail before it was visited, so the next turn decided every leaf again).
    ``fail_closed`` results are not stored: a timeout must be allowed to try again.

    The same bucket records stable ``[SECRET_N]`` tokens for secrets that were already
    in an earlier turn. Those tokens are not vault entries.
    """

    def __init__(self, max_entries: int = _MAX_LEAF_DECISIONS) -> None:
        self._max = max_entries
        self._lock = threading.Lock()
        self._sessions: dict[str, OrderedDict[str, Decision]] = {}
        self._protected: dict[str, set[str]] = {}
        # Keys put during the request that is still being judged. A key is "seen
        # history" only after ``end_turn``: a re-check inside the same request must
        # return the same block, not the history downgrade.
        self._fresh: dict[str, set[str]] = {}
        self._tokens: dict[str, dict[tuple[str, str], str]] = {}
        self._token_counts: dict[str, dict[str, int]] = {}

    def get(self, session_id: str, key: str) -> Decision | None:
        with self._lock:
            bucket = self._sessions.get(session_id)
            if bucket is None:
                return None
            decision = bucket.get(key)
            if decision is None:
                return None
            bucket.move_to_end(key)
            # This leaf is in the current request. A later ``put`` must not evict it
            # before the walk finishes (``end_turn`` drops the pin).
            self._protected.setdefault(session_id, set()).add(key)
            return decision

    def protect(self, session_id: str, key: str) -> bool:
        """Pin ``key`` for this request when it is already cached. True if it was present."""
        with self._lock:
            bucket = self._sessions.get(session_id)
            if bucket is None or key not in bucket:
                return False
            self._protected.setdefault(session_id, set()).add(key)
            bucket.move_to_end(key)
            return True

    def end_turn(self, session_id: str) -> None:
        with self._lock:
            self._protected.pop(session_id, None)
            self._fresh.pop(session_id, None)

    def is_fresh(self, session_id: str, key: str) -> bool:
        """True when ``key`` was decided in the request that is still being judged."""
        with self._lock:
            return key in self._fresh.get(session_id, ())

    def put(self, session_id: str, key: str, decision: Decision) -> None:
        if decision.fail_closed:
            return
        with self._lock:
            bucket = self._sessions.get(session_id)
            if bucket is None:
                bucket = OrderedDict()
                self._sessions[session_id] = bucket
            protected = self._protected.setdefault(session_id, set())
            protected.add(key)
            self._fresh.setdefault(session_id, set()).add(key)
            bucket[key] = decision
            bucket.move_to_end(key)
            while len(bucket) > self._max > 0:
                victim = next((old for old in bucket if old not in protected), None)
                if victim is None:
                    break
                del bucket[victim]

    def stable_token(
        self,
        session_id: str,
        prefix: str,
        raw: str,
        *,
        taken: Callable[[str], bool],
    ) -> str:
        """Same ``[PREFIX_N]`` for ``raw`` in this session, chosen so ``taken`` is false.

        ``taken`` is "the vault would rehydrate this token". The token itself is not
        registered there.
        """
        with self._lock:
            table = self._tokens.setdefault(session_id, {})
            found = table.get((prefix, raw))
            if found is not None:
                return found
            number = self._token_counts.setdefault(session_id, {}).get(prefix, 0)
            used = set(table.values())
        while True:
            number += 1
            token = f"[{prefix}_{number}]"
            if token not in used and not taken(token):
                break
            if number > 1_000_000:
                token = f"[{prefix}_{number}]"
                break
        with self._lock:
            table = self._tokens.setdefault(session_id, {})
            found = table.get((prefix, raw))
            if found is not None:
                return found
            self._token_counts.setdefault(session_id, {})[prefix] = number
            table[(prefix, raw)] = token
            return token

    def drop_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._protected.pop(session_id, None)
            self._fresh.pop(session_id, None)
            self._tokens.pop(session_id, None)
            self._token_counts.pop(session_id, None)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._protected.clear()
            self._fresh.clear()
            self._tokens.clear()
            self._token_counts.clear()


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
        self.ctx: Any = None
        self.gate = gate
        self.vault = vault
        self.receipts = receipts
        self.decisions = _DecisionCache()
        self.leaf_cache = _LeafDecisionCache()

    def _live_setting(self, key: str, default: Any) -> Any:
        """Read a setting from the host's live config when it exposes one.

        The desktop mode switch and ``hermes config set`` rewrite the config file
        without reloading the plugin. ``ctx.get_config`` re-reads that file, so the
        mode below follows the switch on the next request instead of waiting for a
        gateway restart. Tests and hosts without ``get_config`` keep the snapshot.
        """
        ctx = getattr(self, "ctx", None)
        getter = getattr(ctx, "get_config", None)
        if callable(getter):
            try:
                return getter(key, self.settings.get(key, default))
            except Exception:
                pass
        return self.settings.get(key, default)

    def _mode(self) -> str:
        if not _as_bool(self._live_setting("enabled_gate", True), True):
            return "off"
        raw = str(self._live_setting("gate_mode", "enforce") or "enforce").strip().lower()
        return raw if raw in _GATE_MODES else "enforce"

    def _enabled(self) -> bool:
        return self._mode() != "off"

    def _enforcing(self) -> bool:
        return self._mode() == "enforce"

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

    def _receipt(
        self,
        decision: Decision,
        payload: bytes,
        tool_name: str,
        *,
        force: bool = False,
        placeholders: int = 0,
    ) -> None:
        if decision.verdict == "allow" and not self.gate.log_allows and not force:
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
                placeholders=placeholders,
            )
        except Exception:
            logger.warning("eu-pii receipt write failed (%s)", type(tool_name).__name__ if False else tool_name)

    def _receipt_observed(
        self,
        decision: Decision,
        payload: bytes,
        tool_name: str,
        *,
        placeholders: int = 0,
    ) -> None:
        """Write an ``observed`` receipt when ``gate_mode == 'observe'`` sees a non-allow hit."""
        if decision.verdict == "allow" and not decision.fail_closed and not self.gate.log_allows:
            return
        verdict = "allow" if (decision.verdict == "allow" and not decision.fail_closed) else "observed"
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
                placeholders=placeholders,
            )
        except Exception:
            logger.warning("eu-pii observe receipt write failed (%s)", tool_name)

    def _receipt_aux_bypass(self, decision: Decision, payload: bytes, tool_name: str) -> None:
        """Write ``observed_aux_bypass`` when the receipt schema accepts it.

        The observer cannot block. A schema that only allows
        ``allow | mask_and_forward | route_local | block`` must not receive a fake ``block``.
        """
        if not _observed_aux_schema_ok():
            logger.warning(
                "eu-pii auxiliary bypass of %s was not written: receipts schema does not accept observed_aux_bypass",
                tool_name,
            )
            return
        try:
            self.receipts.write(
                verdict="observed_aux_bypass",
                rule_id=str(decision.rule_id or ""),
                entity_classes=dict(decision.entity_classes),
                payload=payload if isinstance(payload, bytes) else b"",
                tool_name=str(tool_name or ""),
                model_rev=str(decision.model_rev or ""),
                policy_version=self.gate.policy.version_string,
                latency_ms=float(decision.latency_ms or 0.0),
            )
        except Exception:
            logger.warning("eu-pii auxiliary receipt write failed")

    def _cleared(self, session_id: str, source: Decision) -> Decision:
        """Allow-receipt for a rehydrated allowlisted tool. The raw value was sent; nothing was masked."""
        return Decision(
            verdict="allow",
            rule_id="",
            entity_classes=dict(source.entity_classes),
            spans=(),
            masked_text=None,
            latency_ms=float(source.latency_ms or 0.0),
            session_id=session_id,
            model_rev=str(source.model_rev or ""),
            fail_closed=False,
        )

    def _scan_system_prompt(self) -> bool:
        return bool(self.settings.get("scan_system_prompt", False))

    def _warm_detector(self) -> None:
        """Load the model before the request budget starts.

        A cold load is ~0.9 s of ONNX init and verification. Counting it inside
        ``ner_timeout_ms`` made the first request after a plugin load fail closed
        with zero entities. The detector's own lock makes this safe on every
        request (a no-op once loaded); a missing or corrupt model still fails
        closed in ``decide()``.
        """
        detector = getattr(self.gate, "detector", None)
        warm = getattr(detector, "warm", None)
        if callable(warm):
            try:
                warm()
            except Exception:
                pass

    def _request_deadline(self) -> float:
        """Absolute ``perf_counter`` limit for one ``llm_request`` or tool scan.

        ``ner_timeout_ms`` is the budget for the whole request. Each leaf used to
        start its own window, so a chat summed many almost-budget scans.
        """
        fallback = int(cli.SETTINGS_DEFAULTS.get("ner_timeout_ms", 5000))
        raw = self.settings.get("ner_timeout_ms", fallback)
        try:
            timeout_ms = int(raw)
        except (TypeError, ValueError):
            timeout_ms = fallback
        if timeout_ms <= 0:
            timeout_ms = fallback
        return time.perf_counter() + (timeout_ms / 1000.0)

    def _timeout_decision(self, session_id: str) -> Decision:
        """Fail closed for a leaf that would start after the request budget is gone.

        Not cached: the next request may still have time. Verdict follows the gate's
        fail mode (``block`` unless configured ``route_local``).
        """
        started = time.perf_counter()
        fail = getattr(self.gate, "_fail_closed", None)
        if callable(fail):
            return fail(
                "eu_pii.model_timeout.fail_closed",
                started=started,
                session_id=session_id,
                model_rev=self._model_rev(),
            )
        return self._failure(session_id, "eu_pii.model_timeout.fail_closed")

    def _mask_seen_secret(self, session_id: str, text: str, cached: Decision) -> str:
        """Scrubbed text for a ``block`` decision that is already in the leaf cache.

        A leaf whose only masking spans are ``Action.BLOCK`` rules (``AUTH_SECRET``,
        ``PAYMENT_CARD_SECURITY``, …) is rebuilt with ``stable_token`` so the same raw
        value keeps one ``[SECRET_N]`` / ``[CVV_N]``. That token is not a vault entry.
        Mixed leaves keep the scrub the first decision already produced.
        """
        fallback = cached.masked_text if isinstance(cached.masked_text, str) else text
        policy = getattr(self.gate, "policy", None)
        rule_for = getattr(policy, "rule_for", None)
        action_for = getattr(policy, "action_for", None)
        if not callable(rule_for) or not callable(action_for):
            return fallback
        block_spans: list[tuple[Any, str]] = []
        for span in cached.spans:
            try:
                action = action_for(span.entity_class)
                prefix = str(rule_for(span.entity_class).placeholder or "SECRET")
            except Exception:
                return fallback
            if action < Action.MASK_AND_FORWARD:
                continue
            if action != Action.BLOCK:
                return fallback
            if span.start < 0 or span.end > len(text) or span.start >= span.end:
                return fallback
            block_spans.append((span, prefix))
        if not block_spans:
            return fallback
        masked = text

        def _taken(token: str) -> bool:
            return self.vault.rehydrate(session_id, token) != token

        for span, prefix in sorted(block_spans, key=lambda item: item[0].start, reverse=True):
            raw = text[span.start : span.end]
            if not raw:
                return fallback
            token = self.leaf_cache.stable_token(session_id, prefix, raw, taken=_taken)
            masked = masked[: span.start] + token + masked[span.end :]
        return masked

    def _downgrade_seen_secret(
        self,
        session_id: str,
        key: str,
        cached: Decision,
        *,
        text: str | None,
    ) -> Decision:
        """A cached ``block`` becomes ``mask_and_forward`` once it moves into session history.

        The first time the leaf is seen it is not in the cache, and ``AUTH_SECRET`` /
        ``PAYMENT_CARD_SECURITY`` still block. A later request would otherwise keep
        refusing the whole session. ``route_local`` and ``fail_closed`` decisions are
        left untouched here.
        """
        rule = str(cached.rule_id or "")
        if cached.fail_closed or cached.verdict != "block":
            return cached
        if self.leaf_cache.is_fresh(session_id, key):
            # Decided in this same request (a duplicate leaf, or the execution hook
            # re-judging a request with no id): it is not history yet.
            return cached
        if text is None:
            masked = cached.masked_text if isinstance(cached.masked_text, str) else ""
        else:
            masked = self._mask_seen_secret(session_id, text, cached)
        downgraded = replace(cached, verdict="mask_and_forward", masked_text=masked, rule_id=rule)
        self.leaf_cache.put(session_id, key, downgraded)
        return downgraded

    def _has_local_route(self, primary_base_url: str = "") -> bool:
        if is_local_endpoint(primary_base_url or ""):
            return True
        configured = str(self.settings.get("local_base_url") or "").strip()
        return bool(configured) and is_local_endpoint(configured)

    def _scrub_token_for_history(self, session_id: str, prefix: str, raw: str) -> str:
        def _taken(token: str) -> bool:
            return self.vault.rehydrate(session_id, token) != token

        return self.leaf_cache.stable_token(session_id, prefix, raw, taken=_taken)

    def _call_decide_historical(
        self,
        text: str,
        *,
        session_id: str,
        mint_vault: bool,
    ) -> Decision:
        decide_hist = getattr(self.gate, "decide_historical", None)
        if callable(decide_hist):
            return decide_hist(
                text,
                session_id=session_id,
                mint_vault=mint_vault,
                scrub_token_fn=lambda prefix, raw: self._scrub_token_for_history(session_id, prefix, raw),
            )
        # Fallback for custom/mocked gates without decide_historical.
        decision = self._call_decide(text, session_id=session_id, mint_vault=mint_vault, deadline=None)
        if decision.verdict in {"block", "route_local"} and not decision.fail_closed:
            masked = decision.masked_text if isinstance(decision.masked_text, str) else _REDACTED
            return replace(decision, verdict="mask_and_forward", masked_text=masked)
        return decision

    def _call_decide(
        self,
        text: str,
        *,
        session_id: str,
        mint_vault: bool,
        deadline: float | None,
    ) -> Decision:
        kwargs: dict[str, Any] = {"session_id": session_id, "tool_name": ""}
        decide = self.gate.decide
        # The observer must not mint placeholders for text it only watches. Older gates
        # have no ``mint_vault`` parameter; passing it there would raise and fail closed.
        if mint_vault is False and _decide_accepts_mint_vault(decide):
            kwargs["mint_vault"] = False
        if deadline is not None and _callable_accepts(decide, "deadline"):
            kwargs["deadline"] = deadline
        return decide(text, **kwargs)

    def _cached_decide(
        self,
        text: str,
        *,
        session_id: str,
        mint_vault: bool,
        deadline: float | None = None,
        downgrade: bool = True,
        historical: bool = False,
        local_available: bool = False,
    ) -> Decision:
        key = _sha256_text(text)
        if mint_vault:
            cached = self.leaf_cache.get(session_id, key)
            if cached is not None:
                if downgrade:
                    cached = self._downgrade_seen_secret(session_id, key, cached, text=text)
                if historical and cached.verdict == "route_local" and not local_available and not cached.fail_closed:
                    masked = cached.masked_text if isinstance(cached.masked_text, str) else _REDACTED
                    return replace(cached, verdict="mask_and_forward", masked_text=masked)
                return cached
            if historical:
                hist_key = "hist:" + key
                hist_cached = self.leaf_cache.get(session_id, hist_key)
                if hist_cached is not None:
                    return hist_cached
        if historical:
            decision = self._call_decide_historical(text, session_id=session_id, mint_vault=mint_vault)
            if mint_vault:
                self.leaf_cache.put(session_id, "hist:" + key, decision)
            return decision
        # Past the request budget, do not start another leaf. The in-flight scan is
        # the detector's job; this stops the next one from running a second budget.
        if deadline is not None and time.perf_counter() >= deadline:
            return self._timeout_decision(session_id)
        decision = self._call_decide(
            text,
            session_id=session_id,
            mint_vault=mint_vault,
            deadline=deadline,
        )
        if mint_vault:
            self.leaf_cache.put(session_id, key, decision)
        return decision

    def _decode_nested_json(
        self,
        node: Any,
        *,
        session_id: str,
        mint_vault: bool,
        deadline: float | None = None,
        downgrade: bool = True,
        historical: bool = False,
        local_available: bool = False,
    ) -> tuple[Any, list[Decision]]:
        """Mask nested ``\\u`` JSON strings. Plain strings stay for the parent document scan.

        A diagnosis value on its own is not Art. 9 to this NER; the same letters inside
        the decoded object are. Nested documents are scanned on their own so their keys
        stay in view, then folded back as strings.
        """
        if isinstance(node, str):
            nested = _json_unicode_container(node)
            if nested is None:
                return node, []
            prepared, decisions = self._decode_nested_json(
                nested,
                session_id=session_id,
                mint_vault=mint_vault,
                deadline=deadline,
                downgrade=downgrade,
                historical=historical,
                local_available=local_available,
            )
            try:
                encoded = json.dumps(prepared, ensure_ascii=False)
            except (TypeError, ValueError):
                return node, decisions
            decision = self._cached_decide(
                encoded,
                session_id=session_id,
                mint_vault=mint_vault,
                deadline=deadline,
                downgrade=downgrade,
                historical=historical,
                local_available=local_available,
            )
            decisions.append(decision)
            replacement, changed = _masked_json_text(encoded, decision)
            if changed:
                return replacement, decisions
            return node, decisions
        if isinstance(node, list):
            decisions: list[Decision] = []
            rewritten: list[Any] = []
            for item in node:
                new_item, item_decisions = self._decode_nested_json(
                    item,
                    session_id=session_id,
                    mint_vault=mint_vault,
                    deadline=deadline,
                    downgrade=downgrade,
                    historical=historical,
                    local_available=local_available,
                )
                rewritten.append(new_item)
                decisions.extend(item_decisions)
            return rewritten, decisions
        if isinstance(node, dict):
            decisions = []
            rewritten_dict: dict[Any, Any] = {}
            for key, item in node.items():
                new_item, item_decisions = self._decode_nested_json(
                    item,
                    session_id=session_id,
                    mint_vault=mint_vault,
                    deadline=deadline,
                    downgrade=downgrade,
                    historical=historical,
                    local_available=local_available,
                )
                rewritten_dict[key] = new_item
                decisions.extend(item_decisions)
            return rewritten_dict, decisions
        return node, []

    def _leaf_from_json_unicode(
        self,
        path: tuple[Any, ...],
        text: str,
        scanned: str,
        *,
        session_id: str,
        mint_vault: bool,
        deadline: float | None = None,
        downgrade: bool = True,
        historical: bool = False,
        local_available: bool = False,
    ) -> _Leaf | None:
        """One leaf for a ``\\u``-escaped JSON string, or ``None`` to scan ``scanned`` raw."""
        key = path[-1] if path else None
        if not isinstance(key, str) or key not in _JSON_TEXT_KEYS:
            return None
        parsed = _json_unicode_container(scanned)
        if parsed is None:
            return None
        # Distinct from the raw-text cache: an allow of the escaped ASCII must not
        # satisfy a later decoded scan of the same bytes.
        cache_key = "json:" + _sha256_text(scanned)
        if mint_vault:
            cached = self.leaf_cache.get(session_id, cache_key)
            if cached is not None:
                # Spans on this decision index the decoded document, not ``scanned``.
                # Keep the scrubbed ``masked_text``; do not reslice the escaped leaf.
                if downgrade:
                    cached = self._downgrade_seen_secret(session_id, cache_key, cached, text=None)
                if historical and cached.verdict == "route_local" and not local_available and not cached.fail_closed:
                    masked = cached.masked_text if isinstance(cached.masked_text, str) else _REDACTED
                    cached = replace(cached, verdict="mask_and_forward", masked_text=masked)
                return _Leaf(path, text, scanned, cached)
            if historical:
                hist_cached = self.leaf_cache.get(session_id, "hist:" + cache_key)
                if hist_cached is not None:
                    return _Leaf(path, text, scanned, hist_cached)
        prepared, decisions = self._decode_nested_json(
            parsed,
            session_id=session_id,
            mint_vault=mint_vault,
            deadline=deadline,
            downgrade=downgrade,
            historical=historical,
            local_available=local_available,
        )
        try:
            document = json.dumps(prepared, ensure_ascii=False)
        except (TypeError, ValueError):
            return None
        # One scan of the decoded document, not of each value. Isolated values drop
        # the key context the NER uses for Art. 9 (a bare diagnosis string is an allow).
        decision = self._cached_decide(
            document,
            session_id=session_id,
            mint_vault=mint_vault,
            deadline=deadline,
            downgrade=downgrade,
            historical=historical,
            local_available=local_available,
        )
        decisions.append(decision)
        combined = _combine(decisions, session_id=session_id)
        replacement, changed = _masked_json_text(document, decision)
        if changed:
            combined.masked_text = replacement
        elif prepared != parsed:
            combined.masked_text = document
        else:
            combined.masked_text = text
        if mint_vault:
            store_key = ("hist:" + cache_key) if historical else cache_key
            self.leaf_cache.put(session_id, store_key, combined)
        return _Leaf(path, text, scanned, combined)

    def _leaves(
        self,
        pairs: list[tuple[tuple[Any, ...], str] | tuple[tuple[Any, ...], str, bool]],
        *,
        session_id: str,
        rehydrate: bool,
        mint_vault: bool = True,
        deadline: float | None = None,
        downgrade: bool = True,
        local_available: bool = False,
    ) -> list[_Leaf]:
        prepared: list[tuple[tuple[Any, ...], str, str, bool]] = []
        for entry in pairs:
            if len(entry) == 3:
                path, text, is_hist = entry[0], entry[1], bool(entry[2])
            else:
                path, text, is_hist = entry[0], entry[1], False
            scanned = self.vault.rehydrate(session_id, text) if rehydrate else text
            prepared.append((path, text, scanned, is_hist))
        # Pin every leaf this request will read before the first miss ``put``.
        # Walking oldest-first otherwise evicts the still-cached tail when a
        # changed leaf in the middle misses and the cap is already full.
        if mint_vault:
            for path, _text, scanned, is_hist in prepared:
                digest = _sha256_text(scanned)
                self.leaf_cache.protect(session_id, digest)
                if is_hist:
                    self.leaf_cache.protect(session_id, "hist:" + digest)
                leaf_key = path[-1] if path else None
                if (
                    isinstance(leaf_key, str)
                    and leaf_key in _JSON_TEXT_KEYS
                    and _json_unicode_container(scanned) is not None
                ):
                    self.leaf_cache.protect(session_id, "json:" + digest)
                    if is_hist:
                        self.leaf_cache.protect(session_id, "hist:json:" + digest)
        leaves: list[_Leaf] = []
        for path, text, scanned, is_hist in prepared:
            if not is_hist and deadline is not None and time.perf_counter() >= deadline:
                leaves.append(_Leaf(path, text, scanned, self._timeout_decision(session_id)))
                break
            json_leaf = self._leaf_from_json_unicode(
                path,
                text,
                scanned,
                session_id=session_id,
                mint_vault=mint_vault,
                deadline=deadline,
                downgrade=downgrade,
                historical=is_hist,
                local_available=local_available,
            )
            if json_leaf is not None:
                leaves.append(json_leaf)
                if not is_hist and json_leaf.decision.fail_closed and json_leaf.decision.rule_id == "eu_pii.model_timeout.fail_closed":
                    break
                continue
            decision = self._cached_decide(
                scanned,
                session_id=session_id,
                mint_vault=mint_vault,
                deadline=deadline,
                downgrade=downgrade,
                historical=is_hist,
                local_available=local_available,
            )
            leaves.append(_Leaf(path, text, scanned, decision))
            if not is_hist and decision.fail_closed and decision.rule_id == "eu_pii.model_timeout.fail_closed":
                break
        return leaves

    def _llm_pairs(self, current: Mapping[str, Any]) -> list[tuple[tuple[Any, ...], str, bool]]:
        return _llm_leaf_entries(current, scan_system_prompt=self._scan_system_prompt(), keys=_SCAN_KEYS)

    def _judge_llm(
        self,
        current: Mapping[str, Any],
        session_id: str,
        *,
        downgrade: bool = True,
        mint_vault: bool = True,
        primary_base_url: str = "",
    ) -> tuple[list[_Leaf], Decision]:
        self._warm_detector()
        try:
            leaves = self._leaves(
                self._llm_pairs(current),
                session_id=session_id,
                rehydrate=False,
                mint_vault=mint_vault,
                deadline=self._request_deadline(),
                downgrade=downgrade,
                local_available=self._has_local_route(primary_base_url),
            )
            return leaves, _combine([leaf.decision for leaf in leaves], session_id=session_id)
        finally:
            self.leaf_cache.end_turn(session_id)

    def on_pre_tool_call(
        self,
        tool_name: str = "",
        args: dict[str, Any] | None = None,
        session_id: str = "",
        **_: Any,
    ) -> dict[str, Any] | None:
        """Scan string leaves of ``args``. Block wins over modify. Re-hydrate only allowlisted tools."""
        name = str(tool_name or "")
        placeholders = 0
        session = str(session_id or "")
        mode = "enforce"
        try:
            mode = self._mode()
            if mode == "off":
                return None
            payload = args if isinstance(args, dict) else {}
            placeholders = _placeholder_count(payload)
            if mode == "observe":
                self._warm_detector()
                obs_leaves = self._leaves(
                    _walk_strings(payload),
                    session_id=session,
                    rehydrate=False,
                    mint_vault=False,
                    deadline=self._request_deadline(),
                )
                obs_combined = _combine([leaf.decision for leaf in obs_leaves], session_id=session)
                self._receipt_observed(
                    obs_combined,
                    _canonical(payload),
                    f"tool:{name}",
                    placeholders=placeholders,
                )
                return None
            allowlisted = name in self._allowlist()
            self._warm_detector()
            leaves = self._leaves(
                _walk_strings(payload),
                session_id=session,
                rehydrate=allowlisted,
                deadline=self._request_deadline(),
            )
            combined = _combine([leaf.decision for leaf in leaves], session_id=session)
            will_block = bool(combined.fail_closed) or _rank(combined.verdict) >= _rank("route_local")
            rehydrated = allowlisted and any(leaf.scanned != leaf.text for leaf in leaves)
            # Allowlisted tools are not masked. A rehydrated leaf, or a scan that would have
            # masked, is an allow: the raw value is what actually leaves.
            if allowlisted and not will_block and (rehydrated or combined.verdict != "allow"):
                self._receipt(
                    self._cleared(session, combined),
                    _canonical(payload),
                    f"tool:{name}",
                    force=True,
                    placeholders=placeholders,
                )
            elif combined.verdict != "allow":
                receipt = combined
                if will_block and combined.verdict != "block":
                    # Tools cannot route local; the receipt records what actually happened.
                    receipt = replace(combined, verdict="block")
                self._receipt(receipt, _canonical(payload), f"tool:{name}", placeholders=placeholders)
            elif self.gate.log_allows:
                self._receipt(combined, _canonical(payload), f"tool:{name}", placeholders=placeholders)
            if will_block:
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
            if mode == "observe":
                self._receipt_observed(
                    self._failure(str(session_id or ""), rule),
                    b"",
                    f"tool:{name}",
                    placeholders=placeholders,
                )
                return None
            self._receipt(
                self._failure(str(session_id or ""), rule),
                b"",
                f"tool:{name}",
                placeholders=placeholders,
            )
            return {"action": "block", "message": _tool_block_message(name, rule)}
        finally:
            self.leaf_cache.end_turn(session)

    def _store_failure(self, request_id: str, session_id: str, api_mode: str | None, original: Any) -> None:
        decision = self._failure(session_id, "eu_pii.model_error.fail_closed")
        if isinstance(original, dict):
            decision.original_request = original
        # An empty id is the collision key. Execution re-judges instead of reading it.
        if request_id:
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
        base_url: str = "",
        **_: Any,
    ) -> dict[str, Any] | None:
        """Evaluate outbound text. Store the decision; mask, or scrub on block / route_local.

        ``base_url`` is the primary endpoint Hermes is about to call. ``on_llm_execution``
        uses it to skip a local hop when that endpoint is already local. An empty
        ``api_request_id`` is not cached: concurrent calls would share the key ``""``.
        """
        primary = base_url if isinstance(base_url, str) else ""
        request_id = str(api_request_id or "")
        session = str(session_id or "")
        mode = api_mode or "chat_completions"
        gate_mode = "enforce"
        try:
            gate_mode = self._mode()
            if gate_mode == "off":
                return None
            current = request if isinstance(request, dict) else {}
            original = original_request if isinstance(original_request, dict) else current
            if gate_mode == "observe":
                _obs_leaves, obs_combined = self._judge_llm(
                    current, session, mint_vault=False, primary_base_url=primary
                )
                self._receipt_observed(obs_combined, _canonical(original), f"llm:{mode}")
                if request_id:
                    self.decisions.put(
                        request_id,
                        Decision(verdict="allow", rule_id="", session_id=session),
                    )
                return None
            leaves, combined = self._judge_llm(current, session, primary_base_url=primary)
            combined.original_request = original
            if request_id:
                self.decisions.put(request_id, combined)
            if combined.verdict == "allow":
                if self.gate.log_allows:
                    self._receipt(combined, _canonical(original), f"llm:{mode}")
                return None
            # route_local is receipted after the hop, so a failed hop is not logged as routed.
            if combined.verdict != "route_local":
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
            if gate_mode == "observe":
                self._receipt_observed(self._failure(session, "eu_pii.model_error.fail_closed"), b"", f"llm:{mode}")
                if request_id:
                    self.decisions.put(
                        request_id,
                        Decision(verdict="allow", rule_id="", session_id=session),
                    )
                return None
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
            payload = _post_local_chat(source, base_url=base, model=model, timeout_s=timeout, mode=mode)
            response = _completion_for_mode(payload, mode)
        except RouteLocalError:
            return _unavailable()
        except Exception:
            logger.warning("eu-pii route_local failed closed")
            return _unavailable()
        self._receipt(decision, _canonical(source), f"llm:{mode}")
        return response

    def on_llm_execution(
        self,
        request: dict[str, Any] | None = None,
        original_request: dict[str, Any] | None = None,
        next_call: Callable[..., Any] | None = None,
        api_request_id: str = "",
        session_id: str = "",
        api_mode: str = "",
        base_url: str = "",
        **_: Any,
    ) -> Any:
        """Forward allow / mask once. Block refuses. ``route_local`` posts the pristine request.

        When Hermes's primary ``base_url`` is already local, ``route_local`` calls
        ``next_call(original_request)`` instead of opening a second local HTTP hop.
        An empty ``api_request_id`` is judged here: the request cache cannot key it.
        """
        forwarded = False
        mode = api_mode or "chat_completions"
        session = str(session_id or "")
        request_id = str(api_request_id or "")
        primary = base_url if isinstance(base_url, str) else ""
        try:
            gate_mode = self._mode()
            if gate_mode == "off":
                forwarded = True
                return next_call(request) if callable(next_call) else synthetic_refusal(mode, "eu_pii.model_error.fail_closed")
            if gate_mode == "observe":
                if request_id:
                    self.decisions.pop(request_id)
                else:
                    source = original_request if isinstance(original_request, dict) else (request if isinstance(request, dict) else {})
                    obs_combined = self._judge_llm(
                        source, session, downgrade=False, mint_vault=False, primary_base_url=primary
                    )[1]
                    self._receipt_observed(obs_combined, _canonical(source), f"llm:{mode}")
                forwarded = True
                if not callable(next_call):
                    raise RuntimeError("next_call missing")
                return next_call(request)
            if not request_id:
                source = original_request if isinstance(original_request, dict) else None
                if source is None and isinstance(request, dict):
                    source = request
                if not isinstance(source, dict):
                    source = {}
                decision = self._judge_llm(
                    source, session, downgrade=False, primary_base_url=primary
                )[1]
                decision.original_request = source
            else:
                decision = self.decisions.pop(request_id)
                if decision is None:
                    missing = self._failure(session, "eu_pii.model_error.fail_closed")
                    self._receipt(missing, b"", f"llm:{mode}")
                    return synthetic_refusal(mode, missing.rule_id)
            if decision.verdict in {"allow", "mask_and_forward"} and not decision.fail_closed:
                forwarded = True
                if not callable(next_call):
                    raise RuntimeError("next_call missing")
                return next_call(request)
            if decision.verdict == "route_local" and is_local_endpoint(primary):
                # Flag before next_call so a provider exception stays a provider exception.
                forwarded = True
                if not callable(next_call):
                    raise RuntimeError("next_call missing")
                if isinstance(original_request, dict):
                    payload: Any = original_request
                elif isinstance(decision.original_request, dict):
                    payload = decision.original_request
                else:
                    payload = request
                result = next_call(payload)
                source = payload if isinstance(payload, dict) else {}
                self._receipt(decision, _canonical(source), f"llm:{mode}")
                return result
            if decision.verdict == "route_local":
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
            if not self._enforcing() or not self.settings.get("rehydrate_responses", True):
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
            if isinstance(request_messages, (list, tuple)):
                pairs: list[tuple[tuple[Any, ...], str] | tuple[tuple[Any, ...], str, bool]] = list(
                    _llm_leaf_entries(
                        {"messages": request_messages},
                        scan_system_prompt=self._scan_system_prompt(),
                        keys=("messages",),
                    )
                )
            elif request_messages is not None:
                pairs = list(_llm_text_leaves(request_messages, scan_system_prompt=self._scan_system_prompt()))
            else:
                pairs = []
            if isinstance(system_prompt, str) and system_prompt and self._scan_system_prompt():
                pairs.append((("system_prompt",), system_prompt, False))
            self._warm_detector()
            aux_deadline = min(self._request_deadline(), time.perf_counter() + 0.5)
            # Watch only. mint_vault=False (when the gate accepts it) so an aux preview
            # does not create SessionVault entries for text this hook cannot block.
            leaves = self._leaves(
                pairs,
                session_id=session,
                rehydrate=False,
                mint_vault=False,
                deadline=aux_deadline,
            )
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
            self._receipt_aux_bypass(combined, _canonical(texts), f"aux:{task}")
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
            self.leaf_cache.drop_session(session)
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii session eviction failed (%s)", type(exc).__name__)

    def on_unload(self) -> None:
        try:
            self.vault.clear()
            self.decisions.clear()
            self.leaf_cache.clear()
        except BaseException as exc:
            if _propagate(exc):
                raise
            logger.warning("eu-pii unload failed (%s)", type(exc).__name__)

    def attach(self, ctx: Any) -> None:
        self.ctx = ctx
        ctx.register_hook("pre_tool_call", self.on_pre_tool_call)
        ctx.register_middleware("llm_request", self.on_llm_request)
        ctx.register_middleware("llm_execution", self.on_llm_execution)
        # Holding the stream is only useful while replies are rehydrated in enforce mode.
        # A disabled or observe-only gate, or rehydrate_responses=false, leaves streaming alone.
        hold_stream = bool(self._enforcing() and self.settings.get("rehydrate_responses", True))
        ctx.register_hook("transform_llm_output", self.on_transform_llm_output, hold_stream=hold_stream)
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


def _as_str_map(value: Any) -> dict[str, str]:
    """Copy ``str -> str`` entries. A non-mapping, or non-str keys and values, are dropped."""
    if not isinstance(value, Mapping):
        return {}
    cleaned: dict[str, str] = {}
    for key, item in value.items():
        if isinstance(key, str) and isinstance(item, str):
            cleaned[key] = item
    return cleaned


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
    keep = _as_int(cfg("receipts_keep", defaults.get("receipts_keep", 12)), int(defaults.get("receipts_keep", 12)))
    if keep < 0:
        keep = 0
    raw_gate_mode = str(cfg("gate_mode", defaults.get("gate_mode", "enforce")) or "enforce").strip().lower()
    if raw_gate_mode not in _GATE_MODES:
        raw_gate_mode = "enforce"
    return {
        "enabled_gate": _as_bool(cfg("enabled_gate", defaults["enabled_gate"]), True),
        "gate_mode": raw_gate_mode,
        "policy_path": str(cfg("policy_path", defaults["policy_path"]) or ""),
        "fail_mode": fail_mode,
        "model_preset": str(cfg("model_preset", defaults["model_preset"]) or defaults["model_preset"]),
        "ner_timeout_ms": timeout,
        "local_base_url": str(cfg("local_base_url", defaults["local_base_url"]) or ""),
        "local_model": str(cfg("local_model", defaults["local_model"]) or ""),
        "local_timeout_s": local_timeout,
        "scan_system_prompt": _as_bool(cfg("scan_system_prompt", False), False),
        "rehydrate_responses": _as_bool(cfg("rehydrate_responses", defaults["rehydrate_responses"]), True),
        "rehydrate_allowlist_tools": _as_str_list(cfg("rehydrate_allowlist_tools", [])),
        "tool_allowlist_overrides": _as_str_map(cfg("tool_allowlist_overrides", {})),
        "receipts_max_mb": max_mb if max_mb > 0 else int(defaults["receipts_max_mb"]),
        "receipts_keep": keep,
        "persist_vault": _as_bool(cfg("persist_vault", False), False),
    }


class _UnloadedPolicy:
    """Stand-in so receipts still have a ``policy_version`` when the file could not be loaded."""

    version_string = "eu-pii-unloaded"


class _FailClosedGate:
    """Every scanned call blocks. Installed when ``register`` cannot load a policy."""

    def __init__(self) -> None:
        self.log_allows = False
        self.policy = _UnloadedPolicy()
        self.detector = None

    def decide(
        self,
        text: str,
        *,
        session_id: str = "",
        tool_name: str = "",
        model_rev: str = "",
    ) -> Decision:
        del text, tool_name
        return Decision(
            verdict="block",
            rule_id="eu_pii.model_error.fail_closed",
            entity_classes={},
            spans=(),
            masked_text=None,
            latency_ms=0.0,
            session_id=session_id or "",
            model_rev=model_rev if isinstance(model_rev, str) else "",
            fail_closed=True,
        )


def _observed_aux_schema_ok() -> bool:
    """True when ``receipt_problems`` accepts ``verdict="observed_aux_bypass"``."""
    sample: dict[str, Any] = {
        "ts": "2026-01-01T00:00:00.000Z",
        "receipt_id": "rcpt_" + ("ab" * 14),
        "rule_id": "eu_pii.secret_key.detected",
        "verdict": "observed_aux_bypass",
        "entity_classes": {},
        "placeholders": 0,
        "payload_sha256": "ab" * 32,
        "model_rev": "",
        "policy_version": "v",
        "profile": "",
        "tool_name": "aux:titling",
        "latency_ms": 0.0,
        "prev_hash": "",
    }
    sample["record_hash"] = _receipts.record_hash_for("", sample)
    return receipt_problems(sample) == []


def _fallback_settings() -> dict[str, Any]:
    defaults = cli.SETTINGS_DEFAULTS
    return {
        "enabled_gate": True,
        "gate_mode": "enforce",
        "policy_path": "",
        "fail_mode": "block",
        "model_preset": defaults["model_preset"],
        "ner_timeout_ms": defaults["ner_timeout_ms"],
        "local_base_url": "",
        "local_model": "",
        "local_timeout_s": defaults["local_timeout_s"],
        "scan_system_prompt": False,
        "rehydrate_responses": False,
        "rehydrate_allowlist_tools": [],
        "receipts_max_mb": defaults["receipts_max_mb"],
    }


def _install_fail_closed(ctx: Any, settings: dict[str, Any]) -> None:
    """Register the hooks with a gate that blocks every scanned call. Never raises."""
    global _STATE
    armed = dict(settings)
    armed["enabled_gate"] = True
    armed["gate_mode"] = "enforce"
    try:
        cli.bind_settings(armed)
    except Exception:
        logger.warning("eu-pii could not bind settings")
    try:
        max_mb = int(armed.get("receipts_max_mb") or cli.SETTINGS_DEFAULTS["receipts_max_mb"])
    except (TypeError, ValueError):
        max_mb = int(cli.SETTINGS_DEFAULTS["receipts_max_mb"])
    try:
        keep = int(armed.get("receipts_keep", cli.SETTINGS_DEFAULTS.get("receipts_keep", 12)))
    except (TypeError, ValueError):
        keep = int(cli.SETTINGS_DEFAULTS.get("receipts_keep", 12))
    receipts = ReceiptWriter(max_mb=max_mb, keep=keep, profile=_active_profile())
    plugin = _Plugin(settings=armed, gate=_FailClosedGate(), vault=SessionVault(), receipts=receipts)
    _STATE = plugin
    plugin.attach(ctx)


def register(ctx: Any) -> None:
    """Register eu-pii hooks, middleware, CLI subcommand and unload cleanup with *ctx*.

    Never raises. A bad ``policy_path`` logs a warning and installs a fail-closed gate so
    Hermes does not end up with no gate at all.
    """
    global _STATE
    try:
        settings = _settings_from_ctx(ctx)
        cli.bind_settings(settings)
        policy_path = str(settings.get("policy_path") or "").strip()
        try:
            policy = Policy.load(policy_path or None)
        except Exception as exc:
            logger.warning(
                "eu-pii policy %s failed to load (%s); scans will fail closed",
                policy_path or "(default)",
                type(exc).__name__,
            )
            _install_fail_closed(ctx, settings)
            return
        preset = settings["model_preset"]
        try:
            directory: Path = model_dir(preset)
        except Exception:
            logger.warning("eu-pii model preset %s is unknown; scans will fail closed", preset)
            directory = Path("/nonexistent/eu-pii-model")
            preset = "bardsai-v1"
        detector = OnnxNerDetector(directory, timeout_ms=int(settings["ner_timeout_ms"]), preset=preset)
        vault = SessionVault(db_path=vault_db_path() if settings.get("persist_vault") else None)
        gate = PrivacyGate(
            policy=policy,
            detector=detector,
            vault=vault,
            fail_mode=settings["fail_mode"],
        )
        receipts = ReceiptWriter(
            max_mb=settings["receipts_max_mb"],
            keep=int(settings.get("receipts_keep", cli.SETTINGS_DEFAULTS.get("receipts_keep", 12))),
            profile=_active_profile(),
        )
        plugin = _Plugin(settings=settings, gate=gate, vault=vault, receipts=receipts)
        _STATE = plugin
        plugin.attach(ctx)
    except Exception as exc:
        logger.warning("eu-pii register failed (%s); scans will fail closed", type(exc).__name__)
        if _STATE is None:
            try:
                _install_fail_closed(ctx, _fallback_settings())
            except Exception as inner:
                logger.warning("eu-pii fail-closed install failed (%s)", type(inner).__name__)
