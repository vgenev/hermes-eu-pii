"""Privacy-safe append-only JSONL receipts (DESIGN-v0.1.md §6.1).

A receipt never contains raw text: only the allowlisted scalar fields in
:data:`RECEIPT_FIELDS`. ``payload_sha256`` is an HMAC-SHA256 of the canonical
outbound payload keyed with a per-install random 32-byte key.
"""

from __future__ import annotations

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
    "payload_sha256",
    "model_rev",
    "policy_version",
    "profile",
    "tool_name",
    "latency_ms",
)


class ReceiptSchemaError(ValueError):
    """Raised when a record would violate the zero-PII receipt schema."""


def receipt_problems(record: Mapping[str, Any]) -> list[str]:
    """Return the list of schema violations for one receipt record (``[]`` == valid).

    Rules: only :data:`RECEIPT_FIELDS` keys; ``entity_classes`` maps ``str -> int``
    (counts only); ``verdict`` is one of ``allow | mask_and_forward | route_local | block``;
    ``latency_ms`` is numeric; no value anywhere may be a non-scalar other than
    ``entity_classes``.
    """
    raise NotImplementedError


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
        raise NotImplementedError

    @property
    def path(self) -> Path:
        """Absolute path of the active ``receipts.jsonl``."""
        raise NotImplementedError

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
    ) -> dict[str, Any]:
        """Append one receipt line and return the record that was written.

        Raises :class:`ReceiptSchemaError` when the record would violate the schema
        (it never writes a bad line, and the exception message never contains raw PII).
        """
        raise NotImplementedError

    def read(self, *, tail: int | None = None, verdict: str | None = None) -> list[dict[str, Any]]:
        """Read receipts oldest-first, optionally filtered by ``verdict`` and limited to the last ``tail``."""
        raise NotImplementedError

    def verify(self) -> list[str]:
        """Validate every receipt on disk against the schema; return the problems found (``[]`` == clean)."""
        raise NotImplementedError
