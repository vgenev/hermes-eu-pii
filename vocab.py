"""Shared vocabulary for the eu-pii privacy gate.

This module is imported by every other module and imports none of them.
It holds pure constants + the two dataclasses every tier exchanges.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "Action",
    "VERDICT_ORDER",
    "verdict_name",
    "action_from_str",
    "PLACEHOLDER_RE",
    "SYSTEM_RULE_IDS",
    "DetectedSpan",
]


class Action(IntEnum):
    """Policy verdict lattice: ``allow < mask_and_forward < route_local < block``."""

    ALLOW = 0
    MASK_AND_FORWARD = 1
    ROUTE_LOCAL = 2
    BLOCK = 3

    @property
    def verdict(self) -> str:
        """Wire name used in decisions, receipts and ``policy.example.yaml``."""
        return self.name.lower()

    @classmethod
    def from_str(cls, value: str) -> "Action":
        try:
            return cls[str(value).strip().upper()]
        except KeyError as exc:  # unknown action name
            raise ValueError(f"unknown policy action {value!r}") from exc


VERDICT_ORDER: tuple[str, ...] = tuple(a.verdict for a in Action)


def verdict_name(action: Action) -> str:
    """Return the wire name of *action* (``Action.ROUTE_LOCAL`` -> ``"route_local"``)."""
    return Action(action).verdict


def action_from_str(value: str) -> Action:
    """Parse a policy action string; raises ``ValueError`` on anything unknown."""
    return Action.from_str(value)


#: A placeholder that is already present in the text: ``[CLASS_N]``.
#: Spans overlapping one of these are discarded, which makes masking a fixpoint.
PLACEHOLDER_RE = re.compile(r"\[[A-Z][A-Z0-9_]{1,31}_[1-9]\d{0,5}\]")

#: Reserved rule_ids the gate emits automatically when it fails closed.
SYSTEM_RULE_IDS: tuple[str, ...] = (
    "eu_pii.model_missing.fail_closed",
    "eu_pii.model_checksum_mismatch.fail_closed",
    "eu_pii.model_timeout.fail_closed",
    "eu_pii.model_error.fail_closed",
    "eu_pii.route_local_unavailable.fail_closed",
)


@dataclass(frozen=True)
class DetectedSpan:
    """One candidate entity: character offsets into the exact scanned Python ``str``.

    ``tier`` is 1 for deterministic regex/checksum hits, 2 for the ONNX NER model.
    No raw text is stored here — the caller always slices it from the source string.
    """

    start: int
    end: int
    entity_class: str
    confidence: float = 1.0
    tier: int = 1

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlaps(self, other: "DetectedSpan") -> bool:
        return self.start < other.end and other.start < self.end
