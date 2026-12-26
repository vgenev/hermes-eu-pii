"""Privacy-safe append-only JSONL receipts (DESIGN-v0.1.md §6.1).

A receipt never contains raw text: only the allowlisted scalar fields in
:data:`RECEIPT_FIELDS`. ``payload_sha256`` is an HMAC-SHA256 of the canonical
outbound payload keyed with a per-install random 32-byte key.

``prev_hash`` and ``record_hash`` are a separate unkeyed SHA-256 chain over the
canonical record so anyone can recompute it offline with the stdlib. The chain
continues across rotated archives and process restarts.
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
from typing import Any, Mapping, Sequence

__all__ = [
    "RECEIPT_FIELDS",
    "ReceiptSchemaError",
    "canonical_json",
    "receipt_problems",
    "record_hash_for",
    "problems_for_records",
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
    "prev_hash",
    "record_hash",
)

_ALLOWED_FIELDS = frozenset(RECEIPT_FIELDS)
_VERDICTS = frozenset(
    {"allow", "mask_and_forward", "route_local", "block", "observed_aux_bypass", "observed"}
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
    "prev_hash",
    "record_hash",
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


def canonical_json(obj: object) -> str:
    """JSON with sorted keys and no extra whitespace, used by the unkeyed chain."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def record_hash_for(prev_hash: str, record: Mapping[str, Any]) -> str:
    """SHA-256 of ``prev_hash``, a newline, and the record without ``record_hash``.

    ``prev_hash`` is also inside the canonical object. The hash is unkeyed on purpose.
    """
    body = {key: value for key, value in record.items() if key != "record_hash"}
    payload = prev_hash + "\n" + canonical_json(body)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _link_problems(record: Mapping[str, Any], expected: str | None) -> tuple[list[str], str | None]:
    """Field names that break the chain, and the next expected ``record_hash``.

    ``expected`` is the previous surviving record's stored hash, or ``None`` for the
    oldest record still on disk. Retention may drop the genesis record; that record's
    hash stays inside the oldest survivor's ``record_hash`` and is not reported as a gap.
    """
    names: list[str] = []
    prev = record.get("prev_hash")
    stored = record.get("record_hash")
    if not isinstance(prev, str):
        names.append("prev_hash")
    elif expected is not None and prev != expected:
        names.append("prev_hash")
    computed: str | None = None
    if isinstance(prev, str):
        try:
            computed = record_hash_for(prev, record)
        except (TypeError, ValueError):
            computed = None
    if not isinstance(stored, str) or computed is None or stored != computed:
        names.append("record_hash")
    nxt = stored if isinstance(stored, str) else expected
    return names, nxt


def problems_for_records(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Schema and hash-chain problems for one in-memory slice, oldest first.

    Line numbers start at 1. The first record may point at a predecessor that is not
    in the slice (a time filter, or an archive dropped by retention). Problems name
    ``line N`` or ``line N (field)`` and never include values.
    """
    problems: list[str] = []
    expected: str | None = None
    for index, record in enumerate(records, start=1):
        prefix = f"line {index}"
        if not isinstance(record, Mapping):
            problems.append(prefix)
            continue
        for problem in receipt_problems(record):
            problems.append(f"{prefix}: {problem}")
        names, expected = _link_problems(record, expected)
        for name in names:
            problems.append(f"{prefix} ({name})")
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

    Rotation shifts ``receipts.jsonl`` → ``.1``, ``.1`` → ``.2``, and so on, keeping at
    most ``keep`` archives (default 12) and dropping the oldest. ``max_mb <= 0`` disables
    rotation. Each record's ``prev_hash`` is the previous record's ``record_hash`` across
    that whole chain (``""`` only when nothing is on disk yet).
    """

    def __init__(
        self,
        data_dir: Path | str | None = None,
        *,
        max_mb: float = 25,
        profile: str = "",
        keep: int = 12,
    ) -> None:
        directory = _default_data_dir() if data_dir is None else Path(data_dir)
        self._data_dir = directory.expanduser().resolve()
        self._data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self._data_dir, 0o700)
        self._path = self._data_dir / _RECEIPTS_NAME
        self._max_bytes = float(max_mb) * 1024 * 1024
        if isinstance(keep, bool) or not isinstance(keep, int):
            keep = 12
        self._keep = keep if keep > 0 else 0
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
        if self._max_bytes <= 0:
            return
        try:
            size = self._path.stat().st_size
        except FileNotFoundError:
            return
        if size <= self._max_bytes:
            return
        keep = self._keep
        if keep < 1:
            try:
                os.unlink(self._path)
            except FileNotFoundError:
                return
            return
        oldest = self._data_dir / f"{_RECEIPTS_NAME}.{keep}"
        try:
            os.unlink(oldest)
        except FileNotFoundError:
            pass
        for index in range(keep - 1, 0, -1):
            src = self._data_dir / f"{_RECEIPTS_NAME}.{index}"
            dst = self._data_dir / f"{_RECEIPTS_NAME}.{index + 1}"
            try:
                os.replace(src, dst)
            except FileNotFoundError:
                continue
            os.chmod(dst, 0o600)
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
            prev_hash = self._discover_chain_head()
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
                "prev_hash": prev_hash,
            }
            try:
                record["record_hash"] = record_hash_for(prev_hash, record)
            except (TypeError, ValueError):
                raise ReceiptSchemaError("invalid field") from None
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

    def _archive_entries(self) -> list[tuple[int, Path]]:
        """``(N, path)`` for ``receipts.jsonl.N``, ascending. ``.1`` is the newest archive."""
        entries: list[tuple[int, Path]] = []
        prefix = _RECEIPTS_NAME + "."
        try:
            children = list(self._data_dir.iterdir())
        except FileNotFoundError:
            return []
        for path in children:
            if not path.is_file():
                continue
            name = path.name
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix) :]
            if not suffix.isdigit():
                continue
            try:
                index = int(suffix)
            except ValueError:
                continue
            if str(index) != suffix:
                continue
            entries.append((index, path))
        entries.sort()
        return entries

    def _chain_paths(self) -> list[tuple[Path, str]]:
        """Oldest archive first, then the active log. The label prefixes verify messages."""
        paths: list[tuple[Path, str]] = []
        for index, path in reversed(self._archive_entries()):
            paths.append((path, f"{_RECEIPTS_NAME}.{index} "))
        paths.append((self._path, ""))
        return paths

    def _tip_hash(self, path: Path) -> str | None:
        """Last stored ``record_hash``.

        ``None`` when the file is missing or has no JSON object (try an older file).
        ``""`` when a record is present but its tip has no string ``record_hash``.
        """
        try:
            text = path.read_text(encoding="utf-8")
        except (FileNotFoundError, UnicodeDecodeError):
            return None
        found: str | None = None
        saw = False
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            saw = True
            stored = parsed.get("record_hash")
            found = stored if isinstance(stored, str) else ""
        if not saw or found is None:
            return None
        return found

    def _discover_chain_head(self) -> str:
        """``record_hash`` of the newest file that holds a record, else ``""``."""
        candidates = [self._path]
        candidates.extend(path for _index, path in self._archive_entries())
        for path in candidates:
            tip = self._tip_hash(path)
            if tip is not None:
                return tip
        return ""

    def chain_head(self) -> str:
        """Last ``record_hash`` on disk, or ``""`` when the chain has no record yet."""
        with self._lock:
            return self._discover_chain_head()

    def _chain_entries_unlocked(self) -> list[tuple[dict[str, Any], str]]:
        rows: list[tuple[dict[str, Any], str]] = []
        for path, _label in self._chain_paths():
            try:
                text = path.read_text(encoding="utf-8")
            except (FileNotFoundError, UnicodeDecodeError):
                continue
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    rows.append((parsed, line))
        return rows

    def read_chain(self) -> list[dict[str, Any]]:
        """Every parsed receipt, oldest archive first, then the active log.

        ``read`` stays on the active file. Corrupt lines are skipped; ``verify`` reports them.
        """
        with self._lock:
            return [record for record, _line in self._chain_entries_unlocked()]

    def read_chain_entries(self) -> list[tuple[dict[str, Any], str]]:
        """``(record, original_line)`` in chain order. Corrupt lines are skipped."""
        with self._lock:
            return self._chain_entries_unlocked()

    def _verify_path(
        self, path: Path, label: str, expected: str | None
    ) -> tuple[list[str], str | None]:
        """Schema and chain problems for one file. ``label`` is empty for the active log."""
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return [], expected
        except UnicodeDecodeError:
            return [f"{label}line 1"], expected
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
            names, expected = _link_problems(parsed, expected)
            for name in names:
                problems.append(f"{prefix} ({name})")
        return problems, expected

    def verify(self) -> list[str]:
        """Schema and hash-chain problems, oldest archive first (``[]`` == clean).

        Each problem is ``line N``, ``line N: ...``, or ``line N (field)``, with an
        archive prefix such as ``receipts.jsonl.1`` when the line is not in the active
        log. Values are never included. A line written before ``prev_hash`` and
        ``record_hash`` existed is schema-invalid: ``missing field 'prev_hash'`` and
        ``missing field 'record_hash'``.
        """
        with self._lock:
            problems: list[str] = []
            expected: str | None = None
            for path, label in self._chain_paths():
                found, expected = self._verify_path(path, label, expected)
                problems.extend(found)
            return problems
