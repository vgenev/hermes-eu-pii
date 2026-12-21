"""Policy loading, span merge, fixpoint masking, SessionVault, local router.

Dependency direction: ``__init__.py`` / ``cli.py`` -> ``gate.py`` -> (``tier1.py``,
``onnx_ner.py``, ``receipts.py``) -> ``types.py``.
"""

from __future__ import annotations

import hashlib
import inspect
import ipaddress
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.request
from base64 import urlsafe_b64encode
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

import yaml

from .onnx_ner import ModelTimeoutError, ModelVerificationError
from .tier1 import find_spans
from .vocab import PLACEHOLDER_RE, Action, DetectedSpan

__all__ = [
    "PolicyError",
    "Rule",
    "Policy",
    "SessionVault",
    "Decision",
    "PrivacyGate",
    "resolve_overlaps",
    "RouteLocalError",
    "is_local_endpoint",
    "route_local_chat",
    "vault_db_path",
]

logger = logging.getLogger("eu_pii.gate")

DEFAULT_POLICY_PATH = Path(__file__).with_name("policy.example.yaml")

_LOOPBACK_V4 = ipaddress.ip_network("127.0.0.0/8")
_RFC1918 = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
_V6_LOOPBACK = ipaddress.ip_address("::1")
_PREFIX_RE = re.compile(r"[A-Z][A-Z0-9_]{1,31}")
_DEFAULT_KEYS = (
    "unmapped_class_action",
    "unmapped_rule_id",
    "fail_mode",
    "log_allows",
    "thresholds",
)
_VERIFICATION_RULES = {
    "missing": "eu_pii.model_missing.fail_closed",
    "checksum": "eu_pii.model_checksum_mismatch.fail_closed",
}


class PolicyError(ValueError):
    """The policy YAML is missing, malformed, or references an unknown action."""


@dataclass(frozen=True)
class Rule:
    """One entity-class policy rule."""

    entity_class: str
    action: Action
    placeholder: str
    rule_id: str
    threshold_group: str = "default"


_PLACEHOLDER_SECRET_WORDS = (
    "example",
    "not-a-real",
    "notareal",
    "not_real",
    "placeholder",
    "dummy",
    "fake",
    "sample",
    "canary",
    "changeme",
)


def looks_like_placeholder_secret(raw: str) -> bool:
    """True for an obviously fake example token (``sk-liv…-key``, a doc ``Bearer …``).

    ``AUTH_SECRET`` is a shape-only regex and cannot tell a test fixture or a doc snippet
    from a live credential. A token carrying a placeholder marker, a literal ellipsis, a
    long sequential alphabet run, or a run of one repeated character is still scrubbed to
    ``[PREFIX_N]`` (it never leaves in the clear) but does not ``block`` the request. A
    real-looking key keeps the hard block.
    """
    if "..." in raw or "…" in raw:
        return True
    lowered = raw.lower()
    if any(word in lowered for word in _PLACEHOLDER_SECRET_WORDS):
        return True
    if re.search(r"abcdefgh", lowered) or re.search(r"(.)\1{5,}", raw):
        return True
    parts = raw.split(".")
    if len(parts) == 3 and len(parts[1]) < 4:
        return True  # JWT-shaped with an empty/short payload ("…NiJ9.x.y")
    if "." in raw and raw.islower() and raw.replace(".", "").isalpha():
        return True  # a hand-typed dummy like "abc.def.ghi"
    return False


def _placeholder_prefix(entity_class: str) -> str:
    """Placeholder stem: starts with a letter, then only ``A-Z0-9_``, length 2..32."""
    cleaned = re.sub(r"[^A-Z0-9]+", "_", entity_class.upper()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "X" + cleaned
    cleaned = cleaned[:32]
    if len(cleaned) < 2:
        cleaned = f"{cleaned}X"
    if _PREFIX_RE.fullmatch(cleaned) is None:
        return "ENTITY"
    return cleaned


def _parse_action(value: object, *, where: str) -> Action:
    try:
        return Action.from_str(str(value))
    except ValueError as exc:
        raise PolicyError(f"unknown policy action {value!r} ({where})") from exc


class Policy:
    """Parsed ``policy.example.yaml`` / user policy.

    ``version_string`` is ``"<policy_version>@sha256:<digest[:8]>"`` (digest = sha256 of the
    policy file bytes) and is what receipts record as ``policy_version``.
    """

    version: str
    digest: str
    rules: Mapping[str, Rule]
    defaults: Mapping[str, Any]
    thresholds: Mapping[str, float]

    def __init__(
        self,
        version: str,
        digest: str,
        rules: Mapping[str, Rule],
        defaults: Mapping[str, Any],
        thresholds: Mapping[str, float],
    ) -> None:
        self.version = version
        self.digest = digest
        self.rules = rules
        self.defaults = defaults
        self.thresholds = thresholds

    @classmethod
    def load(cls, path: str | Path | None = None) -> Policy:
        """Load a policy file; ``None`` loads the bundled ``policy.example.yaml``.

        Raises :class:`PolicyError` on a missing file, invalid YAML, an unknown action name,
        or a missing ``rules`` mapping.
        """
        policy_path = DEFAULT_POLICY_PATH if path is None else Path(path)
        if not policy_path.is_file():
            raise PolicyError(f"policy file not found: {policy_path}")
        try:
            file_bytes = policy_path.read_bytes()
        except OSError as exc:
            raise PolicyError(f"policy file not found: {policy_path}") from exc
        digest = hashlib.sha256(file_bytes).hexdigest()
        try:
            data = yaml.safe_load(file_bytes)
        except yaml.YAMLError as exc:
            raise PolicyError(f"policy YAML is invalid: {policy_path}") from exc
        if not isinstance(data, dict):
            raise PolicyError(f"policy YAML is invalid: {policy_path}")
        version = data.get("policy_version")
        if not isinstance(version, str) or not version.strip():
            raise PolicyError("policy_version is missing")
        defaults = data.get("defaults")
        if not isinstance(defaults, dict):
            raise PolicyError("policy defaults are missing")
        missing = [key for key in _DEFAULT_KEYS if key not in defaults]
        if missing:
            raise PolicyError("policy defaults missing " + ", ".join(missing))
        fail_mode = defaults["fail_mode"]
        if fail_mode not in ("block", "route_local"):
            raise PolicyError(f"defaults.fail_mode must be block or route_local, got {fail_mode!r}")
        log_allows = defaults["log_allows"]
        if not isinstance(log_allows, bool):
            raise PolicyError("defaults.log_allows must be a boolean")
        unmapped_rule = defaults["unmapped_rule_id"]
        if not isinstance(unmapped_rule, str) or not unmapped_rule.strip():
            raise PolicyError("defaults.unmapped_rule_id is missing")
        _parse_action(defaults["unmapped_class_action"], where="defaults.unmapped_class_action")
        raw_thresholds = defaults["thresholds"]
        if not isinstance(raw_thresholds, dict) or "default" not in raw_thresholds:
            raise PolicyError("defaults.thresholds must contain 'default'")
        thresholds: dict[str, float] = {}
        for key, value in raw_thresholds.items():
            try:
                thresholds[str(key)] = float(value)
            except (TypeError, ValueError) as exc:
                raise PolicyError(f"threshold {key!r} is not a number") from exc
        raw_rules = data.get("rules")
        if not isinstance(raw_rules, dict) or not raw_rules:
            raise PolicyError("policy rules are missing or empty")
        rules: dict[str, Rule] = {}
        for entity_class, spec in raw_rules.items():
            if not isinstance(entity_class, str) or not isinstance(spec, dict):
                raise PolicyError("policy rules are missing or empty")
            if spec.get("action") in (None, ""):
                raise PolicyError(f"rule {entity_class} is missing action")
            action = _parse_action(spec["action"], where=entity_class)
            placeholder = spec.get("placeholder")
            rule_id = spec.get("rule_id")
            if not isinstance(placeholder, str) or not placeholder.strip():
                raise PolicyError(f"rule {entity_class} is missing placeholder")
            if not isinstance(rule_id, str) or not rule_id.strip():
                raise PolicyError(f"rule {entity_class} is missing rule_id")
            group = spec.get("threshold_group", "default")
            if group in (None, ""):
                group = "default"
            if not isinstance(group, str):
                raise PolicyError(f"rule {entity_class} has a non-string threshold_group")
            rules[entity_class] = Rule(entity_class, action, placeholder, rule_id, group)
        normalized = {
            "unmapped_class_action": str(defaults["unmapped_class_action"]).strip(),
            "unmapped_rule_id": unmapped_rule,
            "fail_mode": fail_mode,
            "log_allows": log_allows,
            "thresholds": thresholds,
        }
        return cls(version.strip(), digest, rules, normalized, thresholds)

    def rule_for(self, entity_class: str) -> Rule:
        """Rule for ``entity_class``; unmapped classes get ``defaults.unmapped_class_action``."""
        found = self.rules.get(entity_class)
        if found is not None:
            return found
        return Rule(
            entity_class=entity_class,
            action=_parse_action(
                self.defaults["unmapped_class_action"],
                where="defaults.unmapped_class_action",
            ),
            placeholder=_placeholder_prefix(entity_class),
            rule_id=str(self.defaults["unmapped_rule_id"]),
            threshold_group="default",
        )

    def action_for(self, entity_class: str) -> Action:
        return self.rule_for(entity_class).action

    def threshold_for(self, entity_class: str) -> float:
        """Confidence threshold for ``entity_class`` (``threshold_group`` default/art9)."""
        group = self.rule_for(entity_class).threshold_group
        if group in self.thresholds:
            return self.thresholds[group]
        return self.thresholds["default"]

    @property
    def fail_mode(self) -> str:
        """``"block"`` or ``"route_local"`` from ``defaults.fail_mode``."""
        return str(self.defaults["fail_mode"])

    @property
    def log_allows(self) -> bool:
        return bool(self.defaults["log_allows"])

    @property
    def version_string(self) -> str:
        return f"{self.version}@sha256:{self.digest[:8]}"


class _Session:
    """One session's placeholder tables. Values stay in RAM and never reach ``__repr__``."""

    __slots__ = ("forward", "reverse", "counters", "last_used")

    def __init__(self) -> None:
        self.forward: OrderedDict[tuple[str, str], str] = OrderedDict()
        self.reverse: dict[str, str] = {}
        self.counters: dict[str, int] = {}
        self.last_used: float = 0.0


def _token_order(token: str) -> tuple[str, int]:
    """``(prefix, number)`` from ``[PREFIX_N]``. Prefix may itself contain underscores."""
    body = token[1:-1] if len(token) >= 2 and token.startswith("[") and token.endswith("]") else token
    prefix, sep, number_text = body.rpartition("_")
    if not sep:
        return body, 0
    try:
        return prefix, int(number_text)
    except ValueError:
        return body, 0


def _write_new_file(path: Path, data: bytes) -> None:
    """Create ``path`` with mode ``0o600`` and write ``data``. Removes the file on failure."""
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("vault file write failed")
            view = view[written:]
    except Exception:
        os.close(fd)
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    os.close(fd)
    os.chmod(path, 0o600)


def vault_db_path() -> Path:
    """SQLite file for the opt-in session vault: ``<plugin data dir>/vault.db``.

    The directory is the one receipts already resolve (``plugin_data_dir("eu-pii")``
    or ``$HERMES_HOME/plugin-data/eu-pii``).
    """
    from .receipts import _default_data_dir

    return _default_data_dir() / "vault.db"


class SessionVault:
    """Bounded LRU map of session placeholders <-> raw values.

    ``db_path=None`` (the default) is RAM-only: no file, no key, no serializer.
    A path stores each new mapping in SQLite. The raw span is Fernet-encrypted
    before it is written; the key file and the database are mode ``0o600`` and
    the parent directory is mode ``0o700``. Values never appear in ``__repr__``
    or in log records.

    Structure per session: ``forward[(placeholder_prefix, raw)] -> "[PERSON_1]"`` and
    ``reverse["[PERSON_1]"] -> raw``. ``max_sessions=128``, ``max_entries_per_session=2048``,
    ``idle_ttl_s=3600``. In-process expiry uses ``time.monotonic``; rows on disk expire
    by wall-clock ``last_used_at`` when that session is next loaded.
    """

    def __init__(
        self,
        *,
        max_sessions: int = 128,
        max_entries_per_session: int = 2048,
        idle_ttl_s: float = 3600.0,
        db_path: Path | str | None = None,
    ) -> None:
        """Open ``db_path`` when given. A failure logs once and keeps the RAM map."""
        self.max_sessions = max_sessions
        self.max_entries_per_session = max_entries_per_session
        self.idle_ttl_s = idle_ttl_s
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._conn: sqlite3.Connection | None = None
        self._fernet: Any = None
        self._loaded: set[str] = set()
        self._touched: dict[str, float] = {}
        self._warned = False
        self._unreadable_warned = False
        if db_path is not None:
            try:
                self._open(Path(db_path))
            except Exception as exc:
                self._degrade(exc)

    @property
    def persisted(self) -> bool:
        """True when ``db_path`` was set and the database is still open."""
        return self._conn is not None

    def close(self) -> None:
        """Close the SQLite connection. Later calls on this instance stay in memory."""
        with self._lock:
            conn = self._conn
            self._conn = None
            self._fernet = None
            if conn is None:
                return
            try:
                conn.close()
            except Exception as exc:
                self._warn_once(exc)

    def _warn_once(self, exc: Exception) -> None:
        if self._warned:
            return
        self._warned = True
        logger.warning(
            "eu-pii session vault persistence unavailable (%s); continuing in memory",
            type(exc).__name__,
        )

    def _degrade(self, exc: Exception) -> None:
        """Drop the database after a sqlite, key, or Fernet failure. Never raises."""
        conn = self._conn
        self._conn = None
        self._fernet = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._warn_once(exc)

    def _note_unreadable(self, exc: Exception) -> None:
        if self._unreadable_warned:
            return
        self._unreadable_warned = True
        logger.warning("eu-pii session vault skipped an unreadable entry (%s)", type(exc).__name__)

    def _open(self, path: Path) -> None:
        if path.exists() and not path.is_file():
            raise IsADirectoryError(path)
        parent = path.parent
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(parent, 0o700)
        key = self._load_key(parent / "vault.key")
        self._fernet = self._build_fernet(key)
        fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(path, 0o600)
        conn = sqlite3.connect(str(path), check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=DELETE").fetchall()
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_entries (
                    session_id TEXT NOT NULL,
                    token TEXT NOT NULL,
                    value BLOB NOT NULL,
                    prefix TEXT NOT NULL,
                    number INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    last_used_at REAL NOT NULL,
                    PRIMARY KEY (session_id, token)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS session_entries_session_id ON session_entries(session_id)"
            )
            conn.commit()
            os.chmod(path, 0o600)
        except Exception:
            conn.close()
            raise
        self._conn = conn

    def _load_key(self, path: Path) -> bytes:
        try:
            existing = path.read_bytes()
        except FileNotFoundError:
            existing = None
        if existing is not None:
            if len(existing) != 32:
                raise OSError("vault key has an unexpected length")
            os.chmod(path, 0o600)
            return existing
        key = secrets.token_bytes(32)
        try:
            _write_new_file(path, key)
        except FileExistsError:
            existing = path.read_bytes()
            if len(existing) != 32:
                raise OSError("vault key has an unexpected length") from None
            os.chmod(path, 0o600)
            return existing
        return key

    def _build_fernet(self, key_bytes: bytes) -> Any:
        from cryptography.fernet import Fernet

        # The on-disk key stays 32 random bytes. Fernet wants the urlsafe form of a digest.
        return Fernet(urlsafe_b64encode(hashlib.sha256(key_bytes).digest()))

    def _persist_mint(
        self,
        session_id: str,
        token: str,
        prefix: str,
        number: int,
        raw_text: str,
    ) -> None:
        conn = self._conn
        fernet = self._fernet
        if conn is None or fernet is None:
            return
        try:
            blob = fernet.encrypt(raw_text.encode("utf-8"))
            now = time.time()
            conn.execute(
                """
                INSERT OR REPLACE INTO session_entries (
                    session_id, token, value, prefix, number, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, token, blob, prefix, number, now, now),
            )
            conn.commit()
        except Exception as exc:
            self._degrade(exc)

    def _delete_session_rows(self, session_id: str) -> None:
        conn = self._conn
        if conn is None:
            return
        try:
            conn.execute("DELETE FROM session_entries WHERE session_id = ?", (session_id,))
            conn.commit()
        except Exception as exc:
            self._degrade(exc)

    def _delete_token_row(self, session_id: str, token: str) -> None:
        conn = self._conn
        if conn is None:
            return
        try:
            conn.execute(
                "DELETE FROM session_entries WHERE session_id = ? AND token = ?",
                (session_id, token),
            )
            conn.commit()
        except Exception as exc:
            self._degrade(exc)

    def _delete_all_rows(self) -> None:
        conn = self._conn
        if conn is None:
            return
        try:
            conn.execute("DELETE FROM session_entries")
            conn.commit()
        except Exception as exc:
            self._degrade(exc)

    def _forget(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._loaded.discard(session_id)
        self._touched.pop(session_id, None)
        self._delete_session_rows(session_id)

    def _purge_expired(self, now: float) -> None:
        stale = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session.last_used >= self.idle_ttl_s
        ]
        for session_id in stale:
            self._forget(session_id)

    def _load_session(self, session: _Session, session_id: str) -> None:
        """Pull one session's rows into RAM. Expired rows are deleted; ciphertext stays encrypted."""
        conn = self._conn
        fernet = self._fernet
        if conn is None or fernet is None:
            return
        try:
            rows = conn.execute(
                """
                SELECT token, value, prefix, number, last_used_at
                FROM session_entries WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()
        except Exception as exc:
            self._degrade(exc)
            return
        now = time.time()
        stale: list[str] = []
        for token, blob, prefix, number, last_used_at in rows:
            token_s = str(token)
            try:
                used = float(last_used_at)
            except (TypeError, ValueError):
                stale.append(token_s)
                continue
            # Wall clock, unlike the monotonic clock used for the in-process LRU.
            if now - used >= self.idle_ttl_s:
                stale.append(token_s)
                continue
            try:
                prefix_s = str(prefix)
                number_i = int(number)
            except (TypeError, ValueError):
                stale.append(token_s)
                continue
            current = session.counters.get(prefix_s, 0)
            if number_i > current:
                session.counters[prefix_s] = number_i
            try:
                raw = fernet.decrypt(bytes(blob)).decode("utf-8")
            except Exception as exc:
                self._note_unreadable(exc)
                continue
            key = (prefix_s, raw)
            if key not in session.forward:
                session.forward[key] = token_s
            session.reverse.setdefault(token_s, raw)
        if not stale or self._conn is None:
            return
        try:
            self._conn.executemany(
                "DELETE FROM session_entries WHERE session_id = ? AND token = ?",
                [(session_id, token) for token in stale],
            )
            self._conn.commit()
        except Exception as exc:
            self._degrade(exc)

    def _get_session(self, session_id: str, now: float, *, create: bool) -> _Session | None:
        self._purge_expired(now)
        session = self._sessions.get(session_id)
        if session is None:
            if self._conn is not None and session_id not in self._loaded:
                session = _Session()
                self._load_session(session, session_id)
                self._loaded.add(session_id)
                if not session.forward and not create:
                    return None
                self._sessions[session_id] = session
            elif not create:
                return None
            else:
                session = _Session()
                self._sessions[session_id] = session
                self._loaded.add(session_id)
        elif session_id not in self._loaded and self._conn is not None:
            self._load_session(session, session_id)
            self._loaded.add(session_id)
        session.last_used = now
        self._touched[session_id] = time.time()
        self._sessions.move_to_end(session_id)
        while len(self._sessions) > self.max_sessions > 0:
            dropped_id, _dropped = self._sessions.popitem(last=False)
            self._loaded.discard(dropped_id)
            self._touched.pop(dropped_id, None)
            self._delete_session_rows(dropped_id)
        return self._sessions.get(session_id)

    def _mint(self, session_id: str, session: _Session, prefix: str, raw_text: str) -> str:
        key = (prefix, raw_text)
        existing = session.forward.get(key)
        if existing is not None:
            session.forward.move_to_end(key)
            return existing
        while session.forward and len(session.forward) >= self.max_entries_per_session:
            _old_key, dropped = session.forward.popitem(last=False)
            session.reverse.pop(dropped, None)
            self._delete_token_row(session_id, dropped)
        number = session.counters.get(prefix, 0) + 1
        token = f"[{prefix}_{number}]"
        while token in session.reverse:
            number += 1
            token = f"[{prefix}_{number}]"
        session.counters[prefix] = number
        session.forward[key] = token
        session.reverse[token] = raw_text
        self._persist_mint(session_id, token, prefix, number, raw_text)
        return token

    def get_or_mint(self, session_id: str, placeholder_prefix: str, raw_text: str) -> str:
        """Return the stable placeholder for ``raw_text`` in ``session_id`` (mint it on first sight)."""
        with self._lock:
            session = self._get_session(session_id, time.monotonic(), create=True)
            if session is None:
                raise RuntimeError("session vault cannot store a session")
            return self._mint(session_id, session, placeholder_prefix, raw_text)

    def scrub_token(self, session_id: str, placeholder_prefix: str) -> str:
        """A ``[PREFIX_N]`` token that is not mapped to any raw value.

        Block and ``route_local`` spans still need a placeholder-shaped token in
        ``masked_text`` (the defensive scrub). The token is not stored, so
        :meth:`rehydrate` leaves it unchanged and cannot restore the secret.
        """
        with self._lock:
            session = self._get_session(session_id, time.monotonic(), create=True)
            if session is None:
                raise RuntimeError("session vault cannot store a session")
            number = session.counters.get(placeholder_prefix, 0)
            while True:
                number += 1
                token = f"[{placeholder_prefix}_{number}]"
                if token not in session.reverse:
                    session.counters[placeholder_prefix] = number
                    return token

    def rehydrate(self, session_id: str, text: str) -> str:
        """Replace every known ``[CLASS_N]`` placeholder in ``text`` with its raw value."""
        with self._lock:
            session = self._get_session(session_id, time.monotonic(), create=False)
            if session is None or not session.reverse:
                return text
            # Longest token first so ``[PERSON_10]`` is not clipped by ``[PERSON_1]``.
            # One alternation pass: replacements are not scanned again.
            tokens = sorted(session.reverse, key=len, reverse=True)
            pattern = re.compile("|".join(re.escape(token) for token in tokens))
            return pattern.sub(lambda match: session.reverse[match.group(0)], text)

    def evict(self, session_id: str) -> None:
        """Drop one session immediately (``on_session_reset`` / ``on_session_delete``)."""
        with self._lock:
            self._forget(session_id)

    def clear(self) -> None:
        """Drop every session from RAM and from the database."""
        with self._lock:
            self._sessions.clear()
            self._loaded.clear()
            self._touched.clear()
            self._delete_all_rows()

    def list_sessions(self) -> list[dict[str, Any]]:
        """Sessions in RAM and on disk, newest ``last_used_at`` first.

        Each dict is ``{"session_id", "entries", "last_used_at"}``. ``entries`` counts
        live mappings. A session that has not been touched in this process reports the
        newest stored ``last_used_at``.
        """
        with self._lock:
            found: dict[str, dict[str, Any]] = {}
            conn = self._conn
            if conn is not None:
                try:
                    rows = conn.execute(
                        """
                        SELECT session_id, COUNT(*), MAX(last_used_at)
                        FROM session_entries GROUP BY session_id
                        """
                    ).fetchall()
                except Exception as exc:
                    self._degrade(exc)
                    rows = []
                for session_id, count, last_used in rows:
                    found[str(session_id)] = {
                        "session_id": str(session_id),
                        "entries": int(count),
                        "last_used_at": float(last_used),
                    }
            for session_id, session in self._sessions.items():
                live = len(session.forward)
                item = found.get(session_id)
                if item is None:
                    found[session_id] = {
                        "session_id": session_id,
                        "entries": live,
                        "last_used_at": self._touched.get(session_id, session.last_used),
                    }
                    continue
                # Persisted sessions keep the stored wall-clock stamp. RAM is the
                # live entry count once this process has loaded the session.
                if session_id in self._loaded:
                    item["entries"] = live
            listed = list(found.values())
            listed.sort(key=lambda item: item["last_used_at"], reverse=True)
            return listed

    def entries(self, session_id: str) -> list[tuple[str, str]]:
        """``(token, raw_value)`` pairs for one session, sorted by prefix then number.

        Values are raw. Callers that show them must mask first.
        """
        with self._lock:
            session = self._get_session(session_id, time.monotonic(), create=False)
            if session is None:
                return []
            ranked = [
                (*_token_order(token), token, raw) for token, raw in session.reverse.items()
            ]
            ranked.sort(key=lambda item: (item[0], item[1], item[2]))
            return [(token, raw) for _prefix, _number, token, raw in ranked]

    def forward_items(self, session_id: str) -> list[tuple[str, str, str]]:
        """Known ``(prefix, raw_value, token)`` triples for ``session_id``, longest raw first."""
        if not session_id:
            return []
        with self._lock:
            session = self._get_session(session_id, time.monotonic(), create=False)
            if session is None or not session.forward:
                return []
            items = [
                (prefix, raw, token)
                for (prefix, raw), token in session.forward.items()
                if raw
            ]
        items.sort(key=lambda item: len(item[1]), reverse=True)
        return items

    def purge(self, session_id: str | None = None) -> int:
        """Delete one session, or every session when ``session_id`` is ``None``.

        Returns how many stored entries were removed.
        """
        with self._lock:
            if session_id is None:
                count = self._entry_count(None)
                self._sessions.clear()
                self._loaded.clear()
                self._touched.clear()
                self._delete_all_rows()
                return count
            count = self._entry_count(session_id)
            self._forget(session_id)
            return count

    def _entry_count(self, session_id: str | None) -> int:
        conn = self._conn
        disk = 0
        if conn is not None:
            try:
                if session_id is None:
                    row = conn.execute("SELECT COUNT(*) FROM session_entries").fetchone()
                else:
                    row = conn.execute(
                        "SELECT COUNT(*) FROM session_entries WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()
                disk = int(row[0]) if row else 0
            except Exception as exc:
                self._degrade(exc)
                disk = 0
        if session_id is None:
            ram = sum(len(session.forward) for session in self._sessions.values())
        else:
            session = self._sessions.get(session_id)
            ram = len(session.forward) if session is not None else 0
        if self._conn is None:
            return ram
        return max(ram, disk)

    def __len__(self) -> int:
        """Number of live sessions (``forgets`` expired sessions first)."""
        with self._lock:
            self._purge_expired(time.monotonic())
            return len(self._sessions)

    def __repr__(self) -> str:
        return f"<SessionVault sessions={len(self)}>"

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError("SessionVault cannot be serialized")


@dataclass
class _Piece:
    """One original span inside an equal-severity merge, in acceptance order."""

    span: DetectedSpan
    accept_index: int


@dataclass(eq=False)
class _Cluster:
    """Accepted span or the envelope of several equal-severity spans."""

    start: int
    end: int
    severity: int
    pieces: list[_Piece]


def _units(text: str, start: int, end: int) -> int:
    """Non-space characters in ``text[start:end]``, or the raw length when ``text`` is absent."""
    if end <= start:
        return 0
    if text and 0 <= start and end <= len(text):
        return sum(1 for char in text[start:end] if not char.isspace())
    return end - start


def _sort_key(span: DetectedSpan, policy: Policy, text: str) -> tuple[Any, ...]:
    return (
        -int(policy.action_for(span.entity_class)),
        -_units(text, span.start, span.end),
        span.tier,
        -float(span.confidence),
        span.start,
    )


def _overlaps(left: _Cluster, right: _Cluster) -> bool:
    return left.start < right.end and right.start < left.end


def _merge(left: _Cluster, right: _Cluster) -> _Cluster:
    return _Cluster(
        start=min(left.start, right.start),
        end=max(left.end, right.end),
        severity=left.severity,
        pieces=left.pieces + right.pieces,
    )


def _class_of(pieces: list[_Piece], start: int, end: int, text: str) -> str:
    """Tier-1 class when it covers >= 80% of the envelope; otherwise the first-accepted class."""
    merged = _units(text, start, end)
    best: tuple[int, int, str] | None = None
    for piece in pieces:
        span = piece.span
        if span.tier != 1:
            continue
        covered = _units(text, max(span.start, start), min(span.end, end))
        ratio = 1.0 if merged <= 0 and covered == merged else (covered / merged if merged else 0.0)
        if ratio + 1e-12 < 0.80:
            continue
        rank = (covered, -piece.accept_index)
        if best is None or rank > (best[0], best[1]):
            best = (covered, -piece.accept_index, span.entity_class)
    if best is not None:
        return best[2]
    first = min(pieces, key=lambda piece: piece.accept_index)
    return first.span.entity_class


def _cluster_span(cluster: _Cluster, text: str) -> DetectedSpan:
    return DetectedSpan(
        cluster.start,
        cluster.end,
        _class_of(cluster.pieces, cluster.start, cluster.end, text),
        confidence=max(piece.span.confidence for piece in cluster.pieces),
        tier=min(piece.span.tier for piece in cluster.pieces),
    )


def _absorb(clusters: list[_Cluster], cluster: _Cluster) -> _Cluster | None:
    """Merge ``cluster`` into equal-severity overlaps, or drop it when a higher one wins.

    Higher-severity spans are processed first, so a lower span that grows into one is
    rejected and the higher span stays. The loop re-checks after every envelope merge.
    """
    while True:
        overlapping = [acc for acc in clusters if _overlaps(cluster, acc)]
        if any(acc.severity > cluster.severity for acc in overlapping):
            return None
        lowers = [acc for acc in overlapping if acc.severity < cluster.severity]
        equals = [acc for acc in overlapping if acc.severity == cluster.severity]
        for low in lowers:
            clusters.remove(low)
        if not equals:
            return cluster
        for equal in equals:
            clusters.remove(equal)
            cluster = _merge(cluster, equal)


def resolve_overlaps(
    spans: list[DetectedSpan],
    policy: Policy,
    text: str = "",
) -> list[DetectedSpan]:
    """Severity-dominant, equal-severity envelope merge.

    Sort key: ``(-severity, -coverage, tier, -confidence)``. A span that overlaps an
    already accepted span of higher severity is skipped (Rule A). Equal-severity overlaps
    expand to ``[min(start), max(end))`` (Rule B): the tier-1 class wins when that span
    covers at least 80% of the merged non-space characters, otherwise the class is the
    one accepted first. Merged spans keep the max confidence and the min tier.

    ``text`` supplies the non-space counts. Without it, coverage is the character length.
    """
    usable = [span for span in spans if span.start < span.end]
    if not usable:
        return []
    clusters: list[_Cluster] = []
    ordered = sorted(usable, key=lambda span: _sort_key(span, policy, text))
    for accept_index, span in enumerate(ordered):
        cluster = _Cluster(
            start=span.start,
            end=span.end,
            severity=int(policy.action_for(span.entity_class)),
            pieces=[_Piece(span, accept_index)],
        )
        kept = _absorb(clusters, cluster)
        if kept is not None:
            clusters.append(kept)
    resolved = [_cluster_span(cluster, text) for cluster in clusters]
    resolved.sort(key=lambda span: (span.start, span.end))
    return resolved


def _overlaps_protected(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start < stop and pos < end for pos, stop in ranges)


def _accepts_keyword(fn: Any, name: str) -> bool:
    """True when ``fn`` can take keyword ``name`` (or ``**kwargs``)."""
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in parameters:
        return True
    return any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values())


def _call_detect(detector: Any, text: str, deadline: float | None) -> list[DetectedSpan]:
    """Run ``detector.detect``. Pass ``deadline`` only when that callable accepts it."""
    detect = detector.detect
    if deadline is not None and _accepts_keyword(detect, "deadline"):
        return detect(text, deadline=deadline)
    return detect(text)


@dataclass
class Decision:
    """Result of evaluating one payload against the gate."""

    verdict: str
    rule_id: str
    entity_classes: dict[str, int] = field(default_factory=dict)
    spans: tuple[DetectedSpan, ...] = ()
    masked_text: str | None = None
    latency_ms: float = 0.0
    session_id: str = ""
    model_rev: str = ""
    fail_closed: bool = False
    original_request: Any = None


class PrivacyGate:
    """Policy evaluation + fixpoint masking for outbound text payloads."""

    def __init__(
        self,
        *,
        policy: Policy | None = None,
        detector: Any = None,
        vault: SessionVault | None = None,
        fail_mode: str | None = None,
        log_allows: bool | None = None,
    ) -> None:
        """``detector`` is an :class:`onnx_ner.OnnxNerDetector` (or ``None`` -> model missing)."""
        self._policy = policy if policy is not None else Policy.load()
        self.detector = detector
        self.vault = vault if vault is not None else SessionVault()
        self.fail_mode = fail_mode if fail_mode is not None else self._policy.fail_mode
        self.log_allows = self._policy.log_allows if log_allows is None else bool(log_allows)

    @property
    def policy(self) -> Policy:
        return self._policy

    def scan(self, text: str, *, deadline: float | None = None) -> list[DetectedSpan]:
        """Tier 1 + Tier 2 + protected-span filter + threshold filter + overlap resolution.

        Raises the detector's ``ModelVerificationError`` / ``ModelTimeoutError`` /
        ``RuntimeError`` — :meth:`decide` is the fail-closed wrapper around this.
        ``deadline`` is an absolute ``time.perf_counter`` limit. Past it, the scan
        raises :class:`ModelTimeoutError` before the detector runs. When the
        detector accepts ``deadline``, the remaining budget is that limit (still
        capped by the detector's own ``timeout_ms``).
        """
        if deadline is not None and time.perf_counter() >= deadline:
            timeout_ms = getattr(self.detector, "timeout_ms", 0)
            raise ModelTimeoutError(f"NER scan exceeded timeout_ms={timeout_ms}")
        spans = list(find_spans(text))
        if self.detector is None:
            raise ModelVerificationError("NER detector is not loaded", reason="missing")
        if deadline is not None and time.perf_counter() >= deadline:
            timeout_ms = getattr(self.detector, "timeout_ms", 0)
            raise ModelTimeoutError(f"NER scan exceeded timeout_ms={timeout_ms}")
        spans.extend(_call_detect(self.detector, text, deadline))
        if deadline is not None and time.perf_counter() >= deadline:
            timeout_ms = getattr(self.detector, "timeout_ms", 0)
            raise ModelTimeoutError(f"NER scan exceeded timeout_ms={timeout_ms}")
        spans = [span for span in spans if 0 <= span.start < span.end <= len(text)]
        protected = [(match.start(), match.end()) for match in PLACEHOLDER_RE.finditer(text)]
        if protected:
            spans = [
                span
                for span in spans
                if not _overlaps_protected(span.start, span.end, protected)
            ]
        kept: list[DetectedSpan] = []
        for span in spans:
            if span.tier == 1 or span.confidence >= self.policy.threshold_for(span.entity_class):
                kept.append(span)
        return resolve_overlaps(kept, self.policy, text)

    def _model_rev(self, explicit: str) -> str:
        if explicit:
            return explicit
        detector = self.detector
        if detector is None:
            return ""
        try:
            rev = getattr(detector, "model_rev", "")
            if callable(rev):
                rev = rev()
        except Exception:
            return ""
        return rev if isinstance(rev, str) else ""

    def _failure_verdict(self) -> str:
        """``route_local`` only when the gate was configured that way; otherwise ``block``."""
        if self.fail_mode == "route_local":
            return "route_local"
        return "block"

    def _fail_closed(
        self,
        rule_id: str,
        *,
        started: float,
        session_id: str,
        model_rev: str,
    ) -> Decision:
        return Decision(
            verdict=self._failure_verdict(),
            rule_id=rule_id,
            entity_classes={},
            spans=(),
            masked_text=None,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            session_id=session_id,
            model_rev=model_rev,
            fail_closed=True,
        )

    def _from_spans(
        self,
        text: str,
        spans: list[DetectedSpan],
        *,
        session_id: str,
        model_rev: str,
        started: float,
        mint_vault: bool = True,
    ) -> Decision:
        actions: list[Action] = []
        downgraded: list[bool] = []
        for span in spans:
            action = self.policy.action_for(span.entity_class)
            placeholder = action == Action.BLOCK and looks_like_placeholder_secret(
                text[span.start : span.end]
            )
            actions.append(Action.MASK_AND_FORWARD if placeholder else action)
            downgraded.append(placeholder)
        if spans:
            verdict_action = max(actions)
        else:
            verdict_action = Action.ALLOW
        if verdict_action == Action.ALLOW:
            rule_id = ""
        else:
            winners = [
                span
                for span, action in zip(spans, actions)
                if action == verdict_action
            ]
            winners.sort(
                key=lambda span: (
                    span.tier,
                    self.policy.rule_for(span.entity_class).rule_id,
                    span.start,
                )
            )
            rule_id = self.policy.rule_for(winners[0].entity_class).rule_id
        counts: dict[str, int] = {}
        for span in spans:
            counts[span.entity_class] = counts.get(span.entity_class, 0) + 1
        masked = text
        # Dry-run tokens stay in this call. They are not written to the vault and
        # do not advance its counters.
        staged: dict[tuple[str, str], str] = {}
        staged_counts: dict[str, int] = {}

        def dry_token(prefix: str, raw: str, *, stable: bool) -> str:
            if stable:
                found = staged.get((prefix, raw))
                if found is not None:
                    return found
            number = staged_counts.get(prefix, 0) + 1
            token = f"[{prefix}_{number}]"
            staged_counts[prefix] = number
            if stable:
                staged[(prefix, raw)] = token
            return token

        order = sorted(range(len(spans)), key=lambda index: spans[index].start, reverse=True)
        for index in order:
            span = spans[index]
            action = actions[index]
            if action < Action.MASK_AND_FORWARD:
                continue
            raw = text[span.start : span.end]
            prefix = self.policy.rule_for(span.entity_class).placeholder
            # Only mask_and_forward values are recoverable. Block and route_local
            # still scrub to a placeholder so the raw span never leaves in the clear,
            # but the token is not a vault key. mint_vault=False builds the same
            # placeholder shape without creating a session or storing the raw value.
            # A placeholder-downgraded secret was a block on shape alone; it is
            # scrubbed like a block would be, never minted back to the raw value.
            recoverable = action == Action.MASK_AND_FORWARD and not downgraded[index]
            if not mint_vault:
                token = dry_token(prefix, raw, stable=recoverable)
            elif recoverable:
                token = self.vault.get_or_mint(session_id, prefix, raw)
            else:
                token = self.vault.scrub_token(session_id, prefix)
            masked = masked[: span.start] + token + masked[span.end :]
        return Decision(
            verdict=verdict_action.verdict,
            rule_id=rule_id,
            entity_classes=counts,
            spans=tuple(spans),
            masked_text=masked,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            session_id=session_id,
            model_rev=model_rev,
            fail_closed=False,
        )

    def decide(
        self,
        text: Any,
        *,
        session_id: str = "",
        tool_name: str = "",
        model_rev: str = "",
        mint_vault: bool = True,
        deadline: float | None = None,
    ) -> Decision:
        """Evaluate plain text: verdict lattice, ``rule_id`` tie-break, masked text, vault mint.

        Empty text (and a non-``str`` that coerces to empty) is an allow and does not
        touch the model. Must never raise: a missing model, checksum failure, timeout,
        or any other error becomes
        ``Decision(rule_id="eu_pii.<reason>.fail_closed", fail_closed=True)`` whose
        ``verdict`` is ``"route_local"`` when this gate's ``fail_mode`` is
        ``"route_local"`` and ``"block"`` otherwise.
        Rule-id mapping: ModelVerificationError(reason="missing") ->
        ``eu_pii.model_missing.fail_closed``; ModelVerificationError(reason="checksum") ->
        ``eu_pii.model_checksum_mismatch.fail_closed``; ModelTimeoutError ->
        ``eu_pii.model_timeout.fail_closed``; any other Exception ->
        ``eu_pii.model_error.fail_closed``. ``Decision.rule_id`` is ``""`` when the
        verdict is ``"allow"``. Only ``mask_and_forward`` spans are minted into the vault.
        ``mint_vault=False`` still replaces those spans (and block / route_local scrubs)
        with ``[PREFIX_N]`` tokens, but it does not create a session or store a raw value.
        The default ``True`` keeps today's vault behaviour. Auxiliary observation and
        other dry-runs pass ``False`` so the raw text cannot be rehydrated later.
        ``deadline``, when set, is an absolute ``time.perf_counter`` budget shared
        by every leaf of one request. Past it, this call is
        ``eu_pii.model_timeout.fail_closed`` and does not start another scan.
        """
        del tool_name  # receipt label; the hook layer records it, the decision does not
        started = time.perf_counter()
        text = _coerce_text(text)
        if text == "":
            return Decision(
                verdict="allow",
                rule_id="",
                entity_classes={},
                spans=(),
                masked_text="",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                session_id=session_id,
                model_rev=self._model_rev(model_rev),
                fail_closed=False,
            )
        if deadline is not None and time.perf_counter() >= deadline:
            return self._fail_closed(
                "eu_pii.model_timeout.fail_closed",
                started=started,
                session_id=session_id,
                model_rev=self._model_rev(model_rev),
            )
        try:
            spans = self.scan(text, deadline=deadline)
            return self._from_spans(
                text,
                spans,
                session_id=session_id,
                model_rev=self._model_rev(model_rev),
                started=started,
                mint_vault=mint_vault,
            )
        except ModelVerificationError as exc:
            reason = getattr(exc, "reason", "missing")
            rule_id = _VERIFICATION_RULES.get(reason, "eu_pii.model_missing.fail_closed")
        except ModelTimeoutError:
            rule_id = "eu_pii.model_timeout.fail_closed"
        except BaseException:
            rule_id = "eu_pii.model_error.fail_closed"
        return self._fail_closed(
            rule_id,
            started=started,
            session_id=session_id,
            model_rev=self._model_rev(model_rev),
        )

    def decide_historical(
        self,
        text: Any,
        *,
        session_id: str = "",
        model_rev: str = "",
        mint_vault: bool = True,
        scrub_token_fn: Any = None,
    ) -> Decision:
        """Deterministic O(len(text)) wire scrub for already-persisted historical leaves.

        Runs Tier-1 deterministic spans + existing :class:`SessionVault` literal replay
        without invoking ONNX. ``mask_and_forward`` spans keep reversible placeholders;
        any ``block`` or ``route_local`` span in historical text is scrubbed on the wire
        with a non-vault ``[PREFIX_N]`` token and capped at ``verdict="mask_and_forward"``
        so stale transcript history never deadlocks a new turn.
        """
        started = time.perf_counter()
        text = _coerce_text(text)
        if text == "":
            return Decision(
                verdict="allow",
                rule_id="",
                entity_classes={},
                spans=(),
                masked_text="",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                session_id=session_id,
                model_rev=self._model_rev(model_rev),
                fail_closed=False,
            )
        protected = [(match.start(), match.end()) for match in PLACEHOLDER_RE.finditer(text)]
        raw_spans = [
            span
            for span in find_spans(text)
            if 0 <= span.start < span.end <= len(text)
            and not _overlaps_protected(span.start, span.end, protected)
        ]
        spans = resolve_overlaps(raw_spans, self.policy, text)

        occupied = list(protected) + [(span.start, span.end) for span in spans]
        vault_splices: list[tuple[int, int, str]] = []
        for _prefix, raw_val, existing_token in self.vault.forward_items(session_id):
            pos = text.find(raw_val)
            while pos != -1:
                end = pos + len(raw_val)
                if not _overlaps_protected(pos, end, occupied):
                    vault_splices.append((pos, end, existing_token))
                    occupied.append((pos, end))
                pos = text.find(raw_val, end)

        counts: dict[str, int] = {}
        for span in spans:
            counts[span.entity_class] = counts.get(span.entity_class, 0) + 1

        staged: dict[tuple[str, str], str] = {}
        staged_counts: dict[str, int] = {}

        def dry_token(prefix: str, raw: str, *, stable: bool) -> str:
            if stable:
                found = staged.get((prefix, raw))
                if found is not None:
                    return found
            number = staged_counts.get(prefix, 0) + 1
            token = f"[{prefix}_{number}]"
            staged_counts[prefix] = number
            if stable:
                staged[(prefix, raw)] = token
            return token

        edits: list[tuple[int, int, str]] = list(vault_splices)
        active_spans: list[DetectedSpan] = []
        for span in spans:
            action = self.policy.action_for(span.entity_class)
            if action < Action.MASK_AND_FORWARD:
                continue
            active_spans.append(span)
            raw = text[span.start : span.end]
            prefix = self.policy.rule_for(span.entity_class).placeholder
            if not mint_vault:
                token = dry_token(prefix, raw, stable=(action == Action.MASK_AND_FORWARD))
            elif action == Action.MASK_AND_FORWARD:
                token = self.vault.get_or_mint(session_id, prefix, raw)
            elif callable(scrub_token_fn):
                token = scrub_token_fn(prefix, raw)
            else:
                token = self.vault.scrub_token(session_id, prefix)
            edits.append((span.start, span.end, token))

        if not edits:
            return Decision(
                verdict="allow",
                rule_id="",
                entity_classes=counts,
                spans=tuple(spans),
                masked_text=text,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                session_id=session_id,
                model_rev=self._model_rev(model_rev),
                fail_closed=False,
            )

        masked = text
        for start_i, end_i, token in sorted(edits, key=lambda item: item[0], reverse=True):
            masked = masked[:start_i] + token + masked[end_i:]

        if active_spans:
            top_action = max(self.policy.action_for(span.entity_class) for span in active_spans)
            winners = [
                span for span in active_spans if self.policy.action_for(span.entity_class) == top_action
            ]
            winners.sort(
                key=lambda span: (
                    span.tier,
                    self.policy.rule_for(span.entity_class).rule_id,
                    span.start,
                )
            )
            rule_id = self.policy.rule_for(winners[0].entity_class).rule_id
        else:
            rule_id = "eu_pii.person_name.detected"

        return Decision(
            verdict="mask_and_forward",
            rule_id=rule_id,
            entity_classes=counts,
            spans=tuple(spans),
            masked_text=masked,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            session_id=session_id,
            model_rev=self._model_rev(model_rev),
            fail_closed=False,
        )

    def mask(self, text: str, session_id: str = "") -> str:
        """Return ``text`` with every non-allow span replaced by a stable placeholder.

        Fixpoint: ``mask(mask(x, sid), sid) == mask(x, sid)``.
        """
        masked = self.decide(text, session_id=session_id).masked_text
        if masked is None:
            return text
        return masked


class RouteLocalError(RuntimeError):
    """``route_local`` could not be honoured (no config, non-local host, transport error)."""


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """A local chat hop must not bounce the unmasked payload off this machine."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise RouteLocalError("local endpoint redirected")


def _hostname(base_url: str) -> str | None:
    raw = base_url.strip()
    if not raw:
        return None
    try:
        parsed = urlparse(raw)
    except ValueError:
        return None
    host = parsed.hostname
    if host is None and "://" not in raw:
        try:
            host = urlparse("//" + raw).hostname
        except ValueError:
            return None
    if not host:
        return None
    return host.lower().rstrip(".")


def _ip_is_local(value: str) -> bool:
    try:
        parsed: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if isinstance(parsed, ipaddress.IPv6Address):
        mapped = parsed.ipv4_mapped
        if mapped is not None:
            parsed = mapped
        elif parsed == _V6_LOOPBACK:
            return True
        else:
            return False
    return parsed in _LOOPBACK_V4 or any(parsed in network for network in _RFC1918)


def _coerce_text(value: Any) -> str:
    """Text to scan. ``None`` and empty bytes are empty; other values are decoded or ``str``'d."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return bytes(value).decode("utf-8", errors="replace")
    try:
        rendered = str(value)
    except Exception:
        return ""
    return rendered if isinstance(rendered, str) else ""


def is_local_endpoint(base_url: str) -> bool:
    """True when ``base_url`` is http(s) and its host is local, with no DNS lookup.

    Accepted hosts are exactly ``localhost``, an IPv4 literal in ``127.0.0.0/8``,
    ``::1``, or an RFC1918 literal (``10/8``, ``172.16/12``, ``192.168/16``).
    ``foo.localhost`` and every other name are rejected. Any other scheme
    (``file:``, ``ftp:``, or none) is not local. A ``file://localhost`` path must
    not count as a loopback chat endpoint.
    """
    if not isinstance(base_url, str):
        return False
    raw = base_url.strip()
    if not raw:
        return False
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = _hostname(base_url)
    if host is None:
        return False
    if host == "localhost":
        return True
    return _ip_is_local(host)


def _chat_messages(request: Mapping[str, Any]) -> Any:
    if not isinstance(request, Mapping):
        return None
    messages = request.get("messages")
    if messages:
        return messages
    alternate = request.get("input")
    if alternate:
        return alternate
    return None


def route_local_chat(
    request: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """POST the original (unmasked) chat payload to a local OpenAI-compatible endpoint.

    * ``base_url`` must pass :func:`is_local_endpoint` (else :class:`RouteLocalError`)
    * sends ``POST <base_url>/chat/completions`` with ``model`` (the configured local model),
      the payload's ``messages`` (or ``input``), ``stream: false``
    * returns the parsed JSON response dict
    * raises :class:`RouteLocalError` on any transport/timeout/non-200/parse error
    """
    if not is_local_endpoint(base_url):
        raise RouteLocalError("refusing non-local endpoint")
    messages = _chat_messages(request)
    if not messages:
        raise RouteLocalError("local route has no messages")
    payload = json.dumps(
        {"model": model, "messages": messages, "stream": False},
    ).encode("utf-8")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # Empty ProxyHandler: never honour HTTP_PROXY for an unmasked local hop.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _RefuseRedirect)
    try:
        with opener.open(req, timeout=timeout_s) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            body = response.read()
    except RouteLocalError:
        raise
    except Exception as exc:
        raise RouteLocalError("local endpoint request failed") from exc
    if not isinstance(status, int) or status < 200 or status >= 300:
        raise RouteLocalError(f"local endpoint HTTP {status}")
    try:
        parsed = json.loads(body)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RouteLocalError("local endpoint returned non-JSON") from exc
    if not isinstance(parsed, dict) or not parsed.get("choices"):
        raise RouteLocalError("local endpoint returned no choices")
    return parsed
