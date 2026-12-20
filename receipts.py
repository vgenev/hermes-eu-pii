"""Privacy-safe append-only JSONL receipts (DESIGN-v0.1.md §6.1).

A receipt never contains raw text: only the allowlisted scalar fields in
:data:`RECEIPT_FIELDS`. ``payload_sha256`` is an HMAC-SHA256 of the canonical
outbound payload keyed with a per-install random 32-byte key.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "RECEIPT_FIELDS",
    "ReceiptSchemaError",
    "receipt_problems",
    "ReceiptWriter",
]

#: The only keys a receipt record may carry, in the order they are written.
RECEIPT_FIELDS: tuple[str, ...] = (
    "ts",
    "receipt_id",
    "rule_id",
    "verdict",
    "entity_classes",
    "placeholders",
    "payload_sha256",
    "model_rev",
    "policy_version",
    "profile",
    "tool_name",
    "latency_ms",
)

_ALLOWED_FIELDS = frozenset(RECEIPT_FIELDS)
_VERDICTS = frozenset(
    {"allow", "mask_and_forward", "route_local", "block", "observed_aux_bypass"}
)
_STRING_FIELDS = (
    "ts",
    "receipt_id",
    "rule_id",
    "payload_sha256",
    "model_rev",
    "policy_version",
    "profile",
    "tool_name",
)
_RECEIPTS_NAME = "receipts.jsonl"
_KEY_NAME = "receipt_hmac.key"
_KEY_LEN = 32
_APPEND_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
_EXCL_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)


class ReceiptSchemaError(ValueError):
    """Raised when a record would violate the zero-PII receipt schema."""


def _field(name: object) -> str:
    """Quote a field name. Non-strings stay unnamed so a value cannot leak via ``repr``."""
    if isinstance(name, str):
        return f"field {name!r}"
    return "field"


def _valid_entity_classes(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for key, count in value.items():
        if not isinstance(key, str):
            return False
        # ``bool`` is an ``int`` subclass; counts are non-negative integers only.
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return False
    return True


def receipt_problems(record: Mapping[str, Any]) -> list[str]:
    """Return the list of schema violations for one receipt record (``[]`` == valid).

    Rules: only :data:`RECEIPT_FIELDS` keys; ``entity_classes`` maps ``str -> int``
    (counts only); ``placeholders`` is a non-negative ``int`` (not a ``bool`` or
    ``float``); ``verdict`` is one of
    ``allow | mask_and_forward | route_local | block | observed_aux_bypass``;
    ``latency_ms`` is a finite number greater than or equal to zero; no value anywhere
    may be a non-scalar other than ``entity_classes``.
    """
    if not isinstance(record, Mapping):
        return ["invalid field 'record'"]

    problems: list[str] = []
    present = set(record)
    for field in RECEIPT_FIELDS:
        if field not in present:
            problems.append(f"missing {_field(field)}")
    for key in record:
        if key not in _ALLOWED_FIELDS:
            problems.append(f"unexpected {_field(key)}")

    for field in _STRING_FIELDS:
        if field in present and not isinstance(record[field], str):
            problems.append(f"invalid {_field(field)}")

    if "verdict" in present:
        verdict = record["verdict"]
        if not isinstance(verdict, str) or verdict not in _VERDICTS:
            problems.append("invalid field 'verdict'")

    if "latency_ms" in present:
        latency = record["latency_ms"]
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or not math.isfinite(latency)
            or latency < 0
        ):
            problems.append("invalid field 'latency_ms'")

    if "entity_classes" in present and not _valid_entity_classes(record["entity_classes"]):
        problems.append("invalid field 'entity_classes'")

    if "placeholders" in present:
        count = record["placeholders"]
        # ``bool`` is an ``int`` subclass; a placeholder tally is a non-negative integer.
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            problems.append("invalid field 'placeholders'")

    return problems


def _default_data_dir() -> Path:
    """Plugin data dir: ``plugin_data_dir("eu-pii")`` or ``$HERMES_HOME/plugin-data/eu-pii``."""
    try:
        from plugins.plugin_storage import plugin_data_dir
    except ImportError:
        raw_home = os.environ.get("HERMES_HOME")
        home = Path(raw_home).expanduser() if raw_home else Path.home() / ".hermes"
        return home / "plugin-data" / "eu-pii"
    return Path(plugin_data_dir("eu-pii"))


def _utc_timestamp() -> str:
    now = datetime.now(timezone.utc)
    millis = now.microsecond // 1000
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{millis:03d}Z"


def _write_full(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("failed to write receipt")
        view = view[written:]


def _read_installed_key(path: Path) -> bytes | None:
    """Return ``path`` when it already holds a full 32-byte key, else ``None``."""
    try:
        key = path.read_bytes()
    except FileNotFoundError:
        return None
    if len(key) != _KEY_LEN:
        return None
    return key


def _install_key(path: Path) -> None:
    """Publish a new 32-byte key with ``os.replace`` (mode ``0o600``).

    The bytes hit disk in a temp file first. A crash before the replace leaves the
    destination absent or untouched, and a short file from an older in-place write
    is replaced. A key that is already 32 bytes is not overwritten.
    """
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp, _EXCL_FLAGS, 0o600)
    try:
        _write_full(fd, secrets.token_bytes(_KEY_LEN))
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.chmod(tmp, 0o600)
        if _read_installed_key(path) is not None:
            return
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
    os.chmod(path, 0o600)


class ReceiptWriter:
    """Append-only JSONL writer: ``0o700`` dir, ``0o600`` file, rotate at ``max_mb``.

    ``data_dir`` defaults to the plugin data dir (same resolution as
    ``onnx_ner.model_dir`` — ``<plugin data dir>/eu-pii``); files are
    ``receipts.jsonl`` and ``receipt_hmac.key`` (32 random bytes, ``0o600``, created once,
    never logged). ``payload_sha256`` = ``hmac.new(key, payload, sha256).hexdigest()``.
    Rotation renames ``receipts.jsonl`` to ``receipts.jsonl.1`` (replacing an older one).
    """

    def __init__(
        self,
        data_dir: Path | str | None = None,
        *,
        max_mb: float = 25,
        profile: str = "",
    ) -> None:
        directory = _default_data_dir() if data_dir is None else Path(data_dir)
        self._data_dir = directory.expanduser().resolve()
        self._data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self._data_dir, 0o700)
        self._path = self._data_dir / _RECEIPTS_NAME
        self._max_bytes = float(max_mb) * 1024 * 1024
        self._profile = profile
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        """Absolute path of the active ``receipts.jsonl``."""
        return self._path

    def _key_path(self) -> Path:
        return self._data_dir / _KEY_NAME

    def _load_key(self) -> bytes:
        """Return the 32-byte HMAC key, creating it once. The key is never logged.

        The key is written to a temp file and published with ``os.replace``, so a crash
        cannot leave a short ``receipt_hmac.key`` that later loads refuse forever. An
        existing file of the wrong length is replaced the same way; the length error is
        raised only when that publish does not yield a 32-byte key.
        """
        path = self._key_path()
        key = _read_installed_key(path)
        if key is None:
            _install_key(path)
            key = _read_installed_key(path)
        if key is None:
            raise OSError("receipt hmac key has an unexpected length")
        os.chmod(path, 0o600)
        return key

    def _rotate_if_needed(self) -> None:
        try:
            size = self._path.stat().st_size
        except FileNotFoundError:
            return
        if size <= self._max_bytes:
            return
        archive = self._data_dir / f"{_RECEIPTS_NAME}.1"
        try:
            os.replace(self._path, archive)
        except FileNotFoundError:
            return
        os.chmod(archive, 0o600)

    def _append_line(self, line: bytes) -> None:
        self._rotate_if_needed()
        fd = os.open(self._path, _APPEND_FLAGS, 0o600)
        try:
            os.chmod(self._path, 0o600)
            _write_full(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)

    def _payload_bytes(self, payload: bytes | str) -> bytes:
        if isinstance(payload, str):
            try:
                return payload.encode("utf-8")
            except UnicodeEncodeError:
                raise ReceiptSchemaError("invalid field 'payload'") from None
        if isinstance(payload, bytes):
            return payload
        raise ReceiptSchemaError("invalid field 'payload'")

    def write(
        self,
        *,
        verdict: str,
        rule_id: str,
        entity_classes: Mapping[str, int],
        payload: bytes,
        tool_name: str,
        model_rev: str = "",
        policy_version: str = "",
        latency_ms: float = 0.0,
        profile: str | None = None,
        placeholders: int = 0,
    ) -> dict[str, Any]:
        """Append one receipt line and return the record that was written.

        Raises :class:`ReceiptSchemaError` when the record would violate the schema
        (it never writes a bad line, and the exception message never contains raw PII).
        """
        payload_bytes = self._payload_bytes(payload)
        classes: Any = dict(entity_classes) if isinstance(entity_classes, Mapping) else entity_classes
        chosen_profile = self._profile if profile is None else profile
        with self._lock:
            digest = hmac.new(self._load_key(), payload_bytes, hashlib.sha256).hexdigest()
            record: dict[str, Any] = {
                "ts": _utc_timestamp(),
                "receipt_id": "rcpt_" + secrets.token_hex(14),
                "rule_id": rule_id,
                "verdict": verdict,
                "entity_classes": classes,
                "placeholders": placeholders,
                "payload_sha256": digest,
                "model_rev": model_rev,
                "policy_version": policy_version,
                "profile": chosen_profile,
                "tool_name": tool_name,
                "latency_ms": latency_ms,
            }
            record = {field: record[field] for field in RECEIPT_FIELDS}
            problems = receipt_problems(record)
            if problems:
                raise ReceiptSchemaError("; ".join(problems))
            try:
                encoded = json.dumps(
                    record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode("utf-8")
            except (TypeError, ValueError):
                raise ReceiptSchemaError("invalid field") from None
            self._append_line(encoded + b"\n")
            return record

    def _read_text(self) -> str | None:
        try:
            return self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError:
            raise ReceiptSchemaError("line 1") from None

    def _records(self) -> list[dict[str, Any]]:
        text = self._read_text()
        if not text:
            return []
        records: list[dict[str, Any]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                raise ReceiptSchemaError(f"line {lineno}") from None
            if not isinstance(parsed, dict):
                raise ReceiptSchemaError(f"line {lineno}")
            records.append(parsed)
        return records

    def read(self, *, tail: int | None = None, verdict: str | None = None) -> list[dict[str, Any]]:
        """Read receipts oldest-first, optionally filtered by ``verdict`` and limited to the last ``tail``."""
        with self._lock:
            records = self._records()
        if verdict is not None:
            records = [record for record in records if record.get("verdict") == verdict]
        if tail is None:
            return records
        if tail <= 0:
            return []
        return records[-tail:]

    def _verify_path(self, path: Path, label: str) -> list[str]:
        """Schema problems for one receipt file. ``label`` is empty for the active log."""
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except UnicodeDecodeError:
            return [f"{label}line 1"]
        problems: list[str] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            prefix = f"{label}line {lineno}"
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                problems.append(prefix)
                continue
            if not isinstance(parsed, dict):
                problems.append(prefix)
                continue
            for problem in receipt_problems(parsed):
                problems.append(f"{prefix}: {problem}")
        return problems

    def verify(self) -> list[str]:
        """Validate every receipt on disk against the schema; return the problems found (``[]`` == clean)."""
        with self._lock:
            # Active log keeps an unprefixed ``line N`` so callers can quote a line number.
            # The rotated generation is named so the two files are not mixed up.
            problems = self._verify_path(self._path, "")
            archive = self._data_dir / f"{_RECEIPTS_NAME}.1"
            problems.extend(self._verify_path(archive, f"{_RECEIPTS_NAME}.1 "))
            return problems
